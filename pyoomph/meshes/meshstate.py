from __future__ import annotations
#  @file
#  @author Christian Diddens
#  @author Duarte Rocha
#  @author Maxim de Wildt
#
#  @section LICENSE
#
#  pyoomph - a multi-physics finite element framework based on oomph-lib and GiNaC
#  Copyright (C) 2021-2027  Christian Diddens, Duarte Rocha & Maxim de Wildt
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
#  The main author may be contacted at c.diddens@utwente.nl
#
# ========================================================================

"""The mesh part of a state file, addressed structurally instead of by position.

A state file must not contain anything rank-local, or it can only be read back by the very run that
wrote it. Everything here is therefore addressed by keys a process can compute from the mesh structure
alone and that a serial run computes identically:

* an **element** by ``(index of its root in the undistributed base mesh, path through the refinement
  tree)`` - see ``Mesh.assign_global_base_element_indices`` and ``Mesh.get_element_structural_keys``.
  The path is packed into as many int64 words as the deepest element needs, 15 levels each, so a key
  is ``(root, word_0, ..., word_{W-1})``; W is the same for all records of one mesh and is implied by
  the shape of the key arrays in the file. Up to 15 levels, W is 1 and the file is that of format 0.1.7;
* a **node** by the smallest ``(element key, local node index)`` among the elements holding it;
* the **refinement** of a root by the shape of its tree (preorder son counts) rather than by
  oomph-lib's level-wise element numbers, which are relative to whatever the local mesh contains.

The records are then sorted by key before being written, so the file depends neither on the number of
processes nor on how METIS happened to cut the mesh: serial and distributed runs produce the same
file, and either can read the other's.

Writing gathers to rank 0 (``DumpFile`` is a sequential stream, so no two processes can write into it
at once). Reading is done by every process independently, which needs no communication at all and
fills the halo nodes on the way, since they are in the file like any other node.

See dev_docs/distributed_state_files.md.
"""

from ..typings import *
import numpy

from ..generic.mpi import get_mpi_nproc, get_mpi_rank, get_mpi_world_comm, mpi_share_any_failure

if TYPE_CHECKING:
    from .mesh import AnySpatialMesh, BulkTemplateMesh, InterfaceMesh
    from ..output.states import DumpFile


# The packing of a refinement path, as BulkElementBase::TREE_PATH_BASE in elements.hpp: the son s of path p
# is p*_PATH_BASE+(s+1), the root being 1. Base 16 (4 bits per level) since format 0.1.7, because a pyramid
# has ten sons; before that it was base 8, which _rebase_paths converts on load.
_PATH_BASE = 16
_PATH_MAX_SONS = _PATH_BASE - 1
_LEGACY_PATH_BASE = 8
# BulkElementBase::TREE_PATH_LEVELS_PER_WORD: levels per key word. A word is 1 followed by its digits,
# so a word without digits is 1, and a key is widened by appending words of 1.
_PATH_LEVELS_PER_WORD = 15


def _key_width(depth: int) -> int:
    """Key words a refinement path of `depth` levels needs (Mesh::structural_key_width)."""
    return max(1, -(-int(depth) // _PATH_LEVELS_PER_WORD))


def _agreed_key_width(depth: int, distributed: bool) -> int:
    """_key_width of the deepest path on any rank. Collective on a distributed mesh: every record
    gathered into one file must have the same number of words."""
    width = _key_width(depth)
    if distributed and get_mpi_nproc() > 1:
        from mpi4py import MPI  # type:ignore # only reached on a distributed mesh, so mpi4py is there
        comm = get_mpi_world_comm()
        assert comm is not None
        width = int(comm.allreduce(width, op=MPI.MAX))
    return width


def _widen_keys(keys: "NPAnyIntArray", first_word: int, width: int, new_width: int) -> "NPAnyIntArray":
    """Pad the `width` path words starting at column `first_word` to `new_width` words with empty ones."""
    keys = numpy.asarray(keys, dtype=numpy.int64)
    if new_width <= width:
        return keys
    pad = numpy.ones((keys.shape[0], new_width - width), dtype=numpy.int64)
    cut = first_word + width
    return numpy.concatenate((keys[:, :cut], pad, keys[:, cut:]), axis=1)


def _path_words_to_int(words: "Sequence[int]") -> int:
    """The key words of one path -> the single unbounded packed path (1, then one digit s+1 per level)."""
    path = int(words[0])
    for w in words[1:]:
        w = int(w)
        ndigits = (w.bit_length() - 1) // 4  # a word is 1 followed by ndigits base-16 digits
        path = path * _PATH_BASE ** ndigits + (w - _PATH_BASE ** ndigits)
    return path


def _rebase_path(path: int, old_base: int, new_base: int) -> int:
    """One packed path from old_base to new_base. Negative (unaddressable) paths are kept."""
    if path < 1:
        return path
    digits = []
    while path > 1:
        d = (path - 1) % old_base + 1  # the digits run 1..old_base
        digits.append(d)
        path = (path - d) // old_base
    out = 1
    for d in reversed(digits):
        out = out * new_base + d
    return out


def _rebase_paths(keys: "NPAnyIntArray", column: int, state: "DumpFile") -> "NPAnyIntArray":
    """Re-encode the path column of a key array read from a state file written before format 0.1.7."""
    if state.version_at_least(0, 1, 7) or keys.size == 0:
        return keys
    keys = numpy.array(keys, dtype=numpy.int64, copy=True)
    keys[:, column] = [_rebase_path(int(p), _LEGACY_PATH_BASE, _PATH_BASE) for p in keys[:, column]]
    return keys


class StateFileInconsistency(RuntimeError):
    """Raised when the processes disagree about something they must agree on for the file to make sense."""


def _mesh_is_distributed(mesh: "AnySpatialMesh") -> bool:
    return bool(mesh.is_mesh_distributed()) and get_mpi_nproc() > 1


def _row_view(a: NPAnyIntArray) -> NPAnyArray:
    """View a 2D int array as 1D, so that sorting and searching compare rows lexicographically."""
    a = numpy.ascontiguousarray(a)
    return a.view([("f" + str(i), a.dtype) for i in range(a.shape[1])]).ravel()  # type:ignore


def _gather_blocks(*arrays: NPAnyArray) -> list[NPAnyArray] | None:
    """Concatenate the given arrays across all ranks (rank order) onto rank 0, None elsewhere."""
    comm = get_mpi_world_comm()
    assert comm is not None
    gathered = comm.gather([numpy.asarray(a) for a in arrays], root=0)
    if get_mpi_rank() != 0:
        return None
    assert gathered is not None
    return [numpy.concatenate([g[i] for g in gathered], axis=0) for i in range(len(arrays))]


def _block_gather(data: NPFloatArray, lengths: NPAnyIntArray, take: NPAnyIntArray) -> tuple[NPFloatArray, NPAnyIntArray]:
    """Pick the variable-length blocks `take` out of (data, lengths), keeping their order."""
    offsets = numpy.concatenate(([0], numpy.cumsum(lengths))).astype(numpy.int64)
    lens = numpy.asarray(lengths, dtype=numpy.int64)[take]
    if len(lens) == 0:
        return numpy.zeros((0,), dtype=numpy.float64), lens.astype(numpy.int32)
    starts = offsets[take]
    # index gymnastics instead of a Python loop: repeat each block's start, then add a running offset
    out_starts = numpy.concatenate(([0], numpy.cumsum(lens)[:-1]))
    idx = numpy.repeat(starts - out_starts, lens) + numpy.arange(int(lens.sum()))
    return numpy.asarray(data, dtype=numpy.float64)[idx], lens.astype(numpy.int32)


def _node_keys(mesh: "AnySpatialMesh", elem_keys: NPAnyIntArray, elem_nodes: NPAnyIntArray) -> NPAnyIntArray:
    """For every node of the mesh, the smallest (root, path words..., local index) among its elements."""
    nnode = mesh.nnode()
    nelem, stride = elem_nodes.shape
    ncol = elem_keys.shape[1]  # root and the path words
    node_of = elem_nodes.reshape(-1)
    valid = node_of >= 0
    node_of = node_of[valid]
    cols = [numpy.repeat(elem_keys[:, c], stride)[valid] for c in range(ncol)]
    local_of = numpy.tile(numpy.arange(stride, dtype=numpy.int64), nelem)[valid]
    # lexsort: the LAST key is the primary one
    order = numpy.lexsort(tuple([local_of] + cols[::-1] + [node_of]))
    node_sorted = node_of[order]
    first = numpy.concatenate(([True], node_sorted[1:] != node_sorted[:-1]))
    sel = order[first]
    keys = numpy.zeros((nnode, ncol + 1), dtype=numpy.int64)
    keys[node_of[sel]] = numpy.column_stack([c[sel] for c in cols] + [local_of[sel]])
    return keys


def _lexicographically_smaller(b: NPAnyIntArray, a: NPAnyIntArray) -> NPBoolArray:
    """Row-wise b < a, comparing the columns in order."""
    smaller = numpy.zeros(len(a), dtype=bool)
    equal = numpy.ones(len(a), dtype=bool)
    for c in range(a.shape[1]):
        smaller |= equal & (b[:, c] < a[:, c])
        equal &= b[:, c] == a[:, c]
    return smaller


def _agree_or_raise(error: "BaseException | None", distributed: bool, context: str) -> None:
    """Turn a rank-local failure into a collective one: every rank raises here, or none does.

    Everything in this module is written in collectives - gathers, alltoalls, allreduces - and a
    `raise` that only one rank reaches desynchronises them. That is not a theoretical hazard: the
    consistency check in _sorted_records used to run on rank 0 alone (the others return right after
    the gather), so rank 0 unwound out of Problem._define_state_file and ended up in save_state's
    mpi_share_any_failure while ranks 1..n-1 were still calling save_interface_state's gather - one
    round of the four interface meshes further on. Depending on the payload sizes that gave either a
    silent, unbounded hang at 100% CPU on every rank or an MPI_ERR_TRUNCATE, and save_state's rescue
    could not catch it: it wraps the section, while the section itself contains the collectives.

    So the rule this enforces is that **the decision to fail is collective**. Call it at a point every
    rank reaches, after the same number of collectives on each of them; the rank that saw the failure
    re-raises its own exception, so its traceback survives, and the others raise a RuntimeError naming
    it. See dev_docs/distributed_tutorial_failures.md.
    """
    if distributed and get_mpi_nproc() > 1:
        mpi_share_any_failure(error, context=context)
    elif error is not None:
        raise error


def _any_rank(flag: bool, distributed: bool) -> bool:
    """True if any rank says so. For loop conditions that gate a collective."""
    if not distributed or get_mpi_nproc() <= 1:
        return flag
    from ..generic.mpi import get_mpi_any
    return bool(get_mpi_any(flag))


def _reconcile_node_keys(mesh: "AnySpatialMesh", keys: NPAnyIntArray) -> NPAnyIntArray:
    """Reduce every shared node's key to the smallest one any process computed for it.

    A node's key is the smallest address among the elements holding it, and a process can only look at
    the elements it has. That is not the whole star: the halo layer covers the face neighbours of the
    owned elements, but an element touching a node only diagonally can be missing, and then this
    process' minimum is larger than the one a serial run computes - the record would be written under
    one key and looked up under another.

    So the candidates are exchanged along oomph-lib's shared node scheme (the same index-matched
    correspondence the mesh data merge uses) and reduced to the minimum. Every element of the star is
    owned by *some* process, and that process holds the node, so the minimum over the processes is the
    minimum over the whole star - which is exactly what a serial run gets. Repeated until nothing
    changes anywhere, so that nodes shared by more than two processes converge as well."""
    if not _mesh_is_distributed(mesh):
        return keys
    comm = get_mpi_world_comm()
    assert comm is not None
    rank, nproc = get_mpi_rank(), get_mpi_nproc()
    shared = {p: numpy.asarray(mesh.get_shared_node_numpy_indices(p), dtype=numpy.int64)
              for p in range(nproc) if p != rank}
    absent = numpy.iinfo(numpy.int64).max
    for _round in range(nproc):
        payload: list[Any] = []
        for p in range(nproc):
            if p == rank:
                payload.append(None)
                continue
            idx = shared[p]
            mine = numpy.full((len(idx), keys.shape[1]), absent, dtype=numpy.int64)
            here = idx >= 0
            mine[here] = keys[idx[here]]
            payload.append(mine)
        received = comm.alltoall(payload)
        changed = False
        failure: BaseException | None = None
        for p in range(nproc):
            if p == rank or received[p] is None or len(received[p]) == 0:
                continue
            idx = shared[p]
            if len(received[p]) != len(idx):
                # Recorded rather than raised: the rounds below are collective, so a rank that left
                # here on its own would strand the others in the next alltoall. See _agree_or_raise.
                failure = StateFileInconsistency(
                    "Shared node scheme mismatch between rank " + str(rank) + " and rank " + str(p) +
                    " while reconciling the state file keys")
                break
            here = idx >= 0
            theirs = numpy.asarray(received[p])[here]
            mine = keys[idx[here]]
            better = _lexicographically_smaller(theirs, mine)
            if numpy.any(better):
                target = idx[here][better]
                keys[target] = theirs[better]
                changed = True
        from mpi4py import MPI  # type:ignore # only reached on a distributed mesh, so mpi4py is there
        more = comm.allreduce(bool(changed), op=MPI.LOR)
        _agree_or_raise(failure, True, "reconciling the state file node keys")
        if not more:
            break
    return keys


def _owned_elements(mesh: "AnySpatialMesh") -> NPBoolArray:
    """Which elements this process owns. Halo copies belong to their owner, which writes them."""
    if not _mesh_is_distributed(mesh):
        return numpy.ones((mesh.nelement(),), dtype=bool)
    return numpy.array([mesh.element_pt(i).non_halo_proc_ID() < 0 for i in range(mesh.nelement())], dtype=bool)


def _local_contribution(mesh: "AnySpatialMesh") -> dict[str, NPAnyArray]:
    """Everything this process contributes to the file, already reduced to what it owns."""
    nelem = mesh.nelement()
    # First, before anything that could raise on one rank only: the width is agreed collectively.
    width = _agreed_key_width(mesh.get_structural_path_depth(), _mesh_is_distributed(mesh))
    elem_keys = numpy.asarray(mesh.get_element_structural_keys(width), dtype=numpy.int64).reshape(nelem, 1 + width)
    flat, stride = mesh.get_element_node_indices()
    elem_nodes = numpy.asarray(flat, dtype=numpy.int64).reshape(nelem, int(stride)) if nelem else numpy.zeros((0, 1), dtype=numpy.int64)
    unaddressable: BaseException | None = None
    if numpy.any(elem_keys[:, 0] < 0):
        # Naming the mesh and the count: which mesh it is decides where the missing call belongs, and
        # "all of them" versus "a handful" separates a mesh that was never numbered from one whose
        # elements lost their tree root.
        bad = int(numpy.count_nonzero(elem_keys[:, 0] < 0))
        try:
            where = mesh.get_full_name()
        except Exception:
            where = repr(mesh)
        unaddressable = StateFileInconsistency(
            "The mesh '" + where + "' has " + str(bad) + " of " + str(nelem) + " elements without a global base "
            "index. assign_global_base_element_indices() must run before the problem is distributed - a state "
            "file written from rank-local element numbers could only be read back by the very run that wrote it")
    # Agreed BEFORE the reconciliation, which is collective: one rank raising while the others enter
    # its alltoall is the desynchronisation _agree_or_raise exists for.
    _agree_or_raise(unaddressable, _mesh_is_distributed(mesh), "addressing the mesh for the state file")

    node_keys = _reconcile_node_keys(mesh, _node_keys(mesh, elem_keys, elem_nodes))
    owned = _owned_elements(mesh)

    # Nodes we speak for: those held by an element we own. After the reconciliation above their keys
    # are the ones a serial run computes, so the records of the different processes line up and the
    # duplicates collapse in _dedup.
    used = numpy.unique(elem_nodes[owned])
    used = used[used >= 0]

    node_data, node_lens = mesh.save_nodal_state()
    elem_data, elem_lens = mesh.save_elemental_state()
    my_node_data, my_node_lens = _block_gather(node_data, node_lens, used)
    my_elem_data, my_elem_lens = _block_gather(elem_data, elem_lens, numpy.flatnonzero(owned))

    roots, sig_lens, sig_data = mesh.get_all_refinement_signatures()
    roots = numpy.asarray(roots, dtype=numpy.int64)
    sig_lens = numpy.asarray(sig_lens, dtype=numpy.int32)
    sig_data = numpy.asarray(sig_data, dtype=numpy.int32)

    return {"roots": roots, "sig_lens": sig_lens, "sig_data": sig_data,
            "node_keys": node_keys[used], "node_lens": my_node_lens, "node_data": my_node_data,
            "elem_keys": elem_keys[owned], "elem_lens": my_elem_lens, "elem_data": my_elem_data}


def _dedup(keys: NPAnyIntArray, lengths: NPAnyIntArray, data: NPFloatArray, what: str,
           check: bool) -> tuple[NPAnyIntArray, NPAnyIntArray, NPFloatArray]:
    """Sort records by key and drop duplicates, checking that duplicates actually agree."""
    if len(keys) == 0:
        return keys, lengths, data
    order = numpy.argsort(_row_view(keys), kind="stable")
    keys = keys[order]
    data, lengths = _block_gather(data, lengths, order)  # blocks follow their keys
    view = _row_view(keys)
    unique = numpy.concatenate(([True], view[1:] != view[:-1]))
    if check and not numpy.all(unique):
        _check_duplicates_agree(keys, lengths, data, unique, what)
    take = numpy.flatnonzero(unique)
    data, lengths = _block_gather(data, lengths, take)
    return keys[take], lengths, data


def _check_duplicates_agree(keys: NPAnyIntArray, lengths: NPAnyIntArray, data: NPFloatArray,
                            unique: NPBoolArray, what: str) -> None:
    """Two processes reporting the same record must report the same values.

    They are the same node or element, so the only way the values can differ is that the halo copies
    were not in sync when the state was written - which would otherwise end up in the file as
    whichever process happened to come first."""
    offsets = numpy.concatenate(([0], numpy.cumsum(numpy.asarray(lengths, dtype=numpy.int64))))
    group = numpy.cumsum(unique) - 1
    for g in numpy.flatnonzero(numpy.bincount(group) > 1):
        members = numpy.flatnonzero(group == g)
        ref = data[offsets[members[0]]:offsets[members[0] + 1]]
        for m in members[1:]:
            other = data[offsets[m]:offsets[m + 1]]
            if len(other) != len(ref) or not numpy.array_equal(other, ref):
                # How far apart, not just "different". A handful of entries off by round-off is a halo
                # that drifted; a value that is simply unrelated means the two records are not the same
                # entity at all and the KEY is wrong - which is what it turned out to be when
                # Problem::distribute() re-rooted the refinement tree and 240 of 256 addresses
                # collided. The message used to name the halo as the cause and sent the reader the
                # wrong way, so it now reports what was measured and leaves the diagnosis open.
                if len(other) == len(ref):
                    diff = numpy.abs(numpy.asarray(other) - numpy.asarray(ref))
                    worst = int(numpy.argmax(diff))
                    detail = (": %d of %d entries differ, worst |a-b|=%.3e at index %d (%r vs %r)" %
                              (int((diff > 0).sum()), len(diff), float(diff[worst]), worst,
                               ref[worst], other[worst]))
                else:
                    detail = ": one reports %d entries, the other %d" % (len(ref), len(other))
                raise StateFileInconsistency(
                    "Two processes report different values for the same " + what + " " + str(keys[members[0]]) +
                    " while writing the state file" + detail + ". Either their halo copies were out of sync, or "
                    "the two records are different " + what + "s that were given the same key")


def _signature_to_paths(signature: NPAnyIntArray) -> set[int]:
    """Preorder son counts -> the packed path of every node of the tree, the root's being 1.

    The inverse of _paths_to_signature, and of what Mesh::get_all_refinement_signatures emits. A path
    set is the form the signatures can be MERGED in: two processes describing overlapping parts of one
    tree have nothing to reconcile once both are sets of paths."""
    out: set[int] = set()
    position = 0
    stack = [1]
    while stack:
        path = stack.pop()
        nsons = int(signature[position])
        position += 1
        out.add(path)
        # Pushed in reverse so that son 0 and its whole subtree come off the stack before son 1, which
        # is the order the preorder walk wrote them in.
        for s in range(nsons - 1, -1, -1):
            stack.append(path * _PATH_BASE + s + 1)
    return out


def _paths_to_signature(paths: set[int]) -> list[int]:
    """... and back: the preorder son counts of the tree spanned by `paths`."""
    out: list[int] = []
    stack = [1]
    while stack:
        path = stack.pop()
        # Son s of path is path*_PATH_BASE+(s+1); 4 bits per level, so at most 15 sons.
        nsons = 0
        for s in range(_PATH_MAX_SONS):
            if path * _PATH_BASE + s + 1 in paths:
                nsons = s + 1
        out.append(nsons)
        for s in range(nsons - 1, -1, -1):
            stack.append(path * _PATH_BASE + s + 1)
    return out


def _sorted_records(local: dict[str, NPAnyArray], distributed: bool, check: bool) -> dict[str, NPAnyArray] | None:
    """Gather every process' contribution and reduce it to one sorted, duplicate-free set."""
    if not distributed:
        merged = dict(local)
    else:
        gathered = _gather_blocks(local["roots"], local["sig_lens"], local["sig_data"],
                                  local["node_keys"], local["node_lens"], local["node_data"],
                                  local["elem_keys"], local["elem_lens"], local["elem_data"])
        if gathered is None:
            return None
        merged = dict(zip(["roots", "sig_lens", "sig_data", "node_keys", "node_lens", "node_data",
                           "elem_keys", "elem_lens", "elem_data"], gathered))

    # Refinement signatures: one per root, UNIONED over the processes that reported it.
    #
    # Not compared for equality, which is what this used to do. A process holds the part of a tree its
    # own elements (and their halo copies) sit in, and that need not be the whole tree: the check then
    # refused to write a perfectly describable state file. Taking the union instead is correct by
    # construction - every leaf of the tree is held by some process, as an owned element or as a halo
    # copy, so the union of the reported paths is exactly the set of paths a serial run walks - and it
    # cannot disagree with itself, so there is nothing left to be inconsistent about. `check` therefore
    # no longer applies here; the node and element records below still use it.
    roots, sig_lens, sig_data = merged["roots"], merged["sig_lens"], merged["sig_data"]
    paths_by_root: dict[int, set[int]] = {}
    offs = numpy.concatenate(([0], numpy.cumsum(numpy.asarray(sig_lens, dtype=numpy.int64))))
    for i, r in enumerate(roots):
        paths_by_root.setdefault(int(r), set()).update(_signature_to_paths(sig_data[offs[i]:offs[i + 1]]))
    sorted_roots = numpy.array(sorted(paths_by_root.keys()), dtype=numpy.int64)
    per_root = [_paths_to_signature(paths_by_root[int(r)]) for r in sorted_roots]
    out_lens = numpy.array([len(p) for p in per_root], dtype=numpy.int32)
    out_sigs = (numpy.concatenate([numpy.asarray(p, dtype=numpy.int32) for p in per_root])
                if len(sorted_roots) else numpy.zeros((0,), dtype=numpy.int32))

    node_keys, node_lens, node_data = _dedup(merged["node_keys"], merged["node_lens"], merged["node_data"], "node", check)
    elem_keys, elem_lens, elem_data = _dedup(merged["elem_keys"], merged["elem_lens"], merged["elem_data"], "element", check)
    return {"roots": sorted_roots, "sig_lens": out_lens, "sig_data": out_sigs,
            "node_keys": node_keys, "node_lens": node_lens, "node_data": node_data,
            "elem_keys": elem_keys, "elem_lens": elem_lens, "elem_data": elem_data}


def save_interface_state(mesh: "InterfaceMesh", state: "DumpFile", check_consistency: bool = True) -> None:
    """Write one interface mesh's element-internal data.

    Interface elements carry all of a facet field's degrees of freedom - DL/D0 and the nodal DG spaces
    alike - in their own internal Data, and nothing else in the file holds them: the bulk record covers
    bulk elements and nodes only. Without this block a state file cannot reproduce the state it was
    written at, it can only reproduce the bulk part and refit whatever the loading process happened to
    be holding on the facets.

    Addressed by (root element index, packed refinement path, face index) rather than by element
    number, so the record survives a different partition - the same key the interior-facet halo scheme
    pairs facets across ranks with. Halo copies are skipped: their owner writes them."""
    distributed = _mesh_is_distributed(mesh)
    nelem = mesh.nelement()
    width = _agreed_key_width(mesh.get_structural_path_depth(), distributed)
    keys = numpy.asarray(mesh.get_interface_element_structural_keys(width), dtype=numpy.int64).reshape(nelem, 2 + width)
    unaddressable: BaseException | None = None
    if nelem and numpy.any(keys[:, 0] < 0):
        unaddressable = StateFileInconsistency(
            "Interface mesh elements without a global base index; assign_global_base_element_indices() "
            "must run before the problem is distributed")
    # Agreed before the gather below, for the reason _agree_or_raise gives.
    _agree_or_raise(unaddressable, distributed, "addressing an interface mesh for the state file")
    owned = _owned_elements(mesh)
    data, lens = mesh.save_elemental_state()
    my_data, my_lens = _block_gather(data, lens, numpy.flatnonzero(owned))
    my_keys: NPAnyIntArray = keys[owned]
    gathered = None
    if distributed:
        gathered = _gather_blocks(my_keys, my_lens, my_data)
    error: BaseException | None = None
    try:
        if not distributed or gathered is not None:
            if gathered is not None:
                my_keys, my_lens, my_data = gathered[0], gathered[1], gathered[2]
            my_keys, my_lens, my_data = _dedup(my_keys, my_lens, my_data, "interface element", check_consistency)
    except BaseException as e:
        error = e
    # _dedup only runs on rank 0 here, so its failures are exactly the one-sided kind: every rank has
    # to reach this point, which is why the non-root ranks no longer return straight after the gather.
    _agree_or_raise(error, distributed, "writing an interface mesh's part of the state file")
    if distributed and get_mpi_rank() != 0:
        return
    for value in (my_keys, my_lens, my_data):
        state.numpy_data(lambda value=value: value, lambda v: v)  # type:ignore


def read_interface_state(state: "DumpFile") -> "tuple[NPAnyIntArray, NPAnyIntArray, NPFloatArray]":
    """Read back what save_interface_state wrote, without applying it.

    Applying is a separate step because the interface elements do not exist in their final form at the
    point the file is read: Problem._load_state rebuilds them from the loaded bulk mesh afterwards, in
    actions_after_adapt(). See Problem._apply_interface_states."""
    keys = state.numpy_data(lambda: numpy.zeros((0, 3), dtype=numpy.int64), lambda v: v)  # type:ignore
    lens = state.numpy_data(lambda: numpy.zeros((0,), dtype=numpy.int32), lambda v: v)  # type:ignore
    data = state.numpy_data(lambda: numpy.zeros((0,), dtype=numpy.float64), lambda v: v)  # type:ignore
    return _rebase_paths(keys, 1, state), lens, data


def apply_interface_state(mesh: "InterfaceMesh", keys: "NPAnyIntArray", lens: "NPAnyIntArray",
                          data: "NPFloatArray") -> int:
    """Push a read interface record onto a rebuilt interface mesh. Returns how many elements it filled.

    Every element this process holds - halo copies included, so that a halo and its owner agree without
    a synchronisation - is looked up by its own key. An element whose key is not in the file keeps
    whatever the rebuild left it with (the refit, or the recovery expression), which is the right answer
    for a mesh that has been refined since the file was written."""
    nelem = mesh.nelement()
    if not nelem or not len(keys):
        return 0
    keys = numpy.asarray(keys, dtype=numpy.int64)
    file_width = keys.shape[1] - 2
    width = max(file_width, _key_width(mesh.get_structural_path_depth()))
    keys = _widen_keys(keys, 1, file_width, width)
    mine = numpy.asarray(mesh.get_interface_element_structural_keys(width), dtype=numpy.int64).reshape(nelem, 2 + width)
    index = {tuple(int(c) for c in k): i for i, k in enumerate(numpy.asarray(keys, dtype=numpy.int64))}
    offsets = numpy.concatenate(([0], numpy.cumsum(numpy.asarray(lens, dtype=numpy.int64))))
    # Start from what the mesh currently holds and substitute the blocks the file speaks for.
    # load_elemental_state() consumes one block per element in element order and uses `lengths` only
    # as a count check, so a "leave this one alone" entry has to be the element's OWN current block,
    # not an empty one.
    cur_data, cur_lens = mesh.save_elemental_state()
    cur_data = numpy.asarray(cur_data, dtype=numpy.float64)
    cur_lens = numpy.asarray(cur_lens, dtype=numpy.int64)
    cur_off = numpy.concatenate(([0], numpy.cumsum(cur_lens)))
    out_data: list[float] = []
    nfound = 0
    for ie in range(nelem):
        rec = index.get(tuple(int(c) for c in mine[ie]))
        block = (data[offsets[rec]:offsets[rec + 1]] if rec is not None
                 else cur_data[cur_off[ie]:cur_off[ie + 1]])
        if rec is not None:
            if len(block) != int(cur_lens[ie]):
                raise StateFileInconsistency(
                    "Interface element " + str(tuple(int(c) for c in mine[ie])) + " has " + str(int(cur_lens[ie])) +
                    " values but the state file holds " + str(len(block)) + " for it. The facet fields of this "
                    "interface differ from the ones the file was written with")
            nfound += 1
        out_data.extend(float(v) for v in block)
    mesh.load_elemental_state(out_data, [int(v) for v in cur_lens])
    return nfound


def save_mesh_state(mesh: "AnySpatialMesh", state: "DumpFile", check_consistency: bool = True) -> None:
    """Write the mesh part of a state file.

    Collective on a distributed mesh, where the contributions are gathered onto rank 0 and only rank
    0 has anything to write. On a mesh that is NOT distributed every rank holds the whole thing and
    _sorted_records hands each of them the complete set, so each writes its own copy - which matters
    for an in-memory snapshot (Problem._snapshot_state), where the streams are per-rank private and a
    rank that wrote nothing would be left unable to restore. It does not matter when writing a file,
    because save_state drops the redundant writers before reaching here."""
    distributed = _mesh_is_distributed(mesh)
    records: dict[str, NPAnyArray] | None = None
    error: BaseException | None = None
    try:
        local = _local_contribution(mesh)
        records = _sorted_records(local, distributed, check_consistency)
    except BaseException as e:
        error = e
    # The consistency checks inside _sorted_records see the merged records, so they run on rank 0
    # alone and can only ever raise there. Agreeing here - at a point every rank reaches, with the
    # same collectives behind it on each of them - is what keeps rank 0 from unwinding out of
    # Problem._define_state_file while the others march into the next gather. See _agree_or_raise.
    _agree_or_raise(error, distributed, "writing the mesh part of the state file")
    if distributed and get_mpi_rank() != 0:
        return
    assert records is not None
    for name in ("roots", "sig_lens", "sig_data", "node_keys", "node_lens", "node_data",
                 "elem_keys", "elem_lens", "elem_data"):
        state.numpy_data(lambda name=name: records[name], lambda v: v)  # type:ignore


def _decode_signature(root: int, signature: NPAnyIntArray) -> dict[tuple[int, int], int]:
    """Preorder son counts -> {(root, path): number of sons}."""
    out: dict[tuple[int, int], int] = {}
    position = 0

    def walk(path: int) -> None:
        nonlocal position
        nsons = int(signature[position])
        position += 1
        out[(root, path)] = nsons
        for s in range(nsons):
            walk(path * _PATH_BASE + s + 1)

    walk(1)
    return out


def _replay_refinement(mesh: "AnySpatialMesh", roots: NPAnyIntArray, sig_lens: NPAnyIntArray, sig_data: NPAnyIntArray) -> None:
    """Refine the local elements until their trees have the shape the file describes."""
    offs = numpy.concatenate(([0], numpy.cumsum(numpy.asarray(sig_lens, dtype=numpy.int64))))
    nsons: dict[tuple[int, int], int] = {}
    for i, r in enumerate(roots):
        nsons.update(_decode_signature(int(r), sig_data[offs[i]:offs[i + 1]]))
    distributed = _mesh_is_distributed(mesh)
    while True:
        width = _key_width(mesh.get_structural_path_depth())
        keys = numpy.asarray(mesh.get_element_structural_keys(width), dtype=numpy.int64).reshape(mesh.nelement(), 1 + width)
        # Every element of the mesh is a leaf, so anything the file describes as having sons must be split.
        # Halo elements are refined along with the owned ones, which is what keeps the local trees whole.
        to_refine = [i for i, k in enumerate(keys) if nsons.get((int(k[0]), _path_words_to_int(k[1:])), 0) > 0]
        # The number of rounds is agreed, not decided locally: the refinement is collective, and the
        # partitions do not run out of work at the same time - a process whose own share is already at
        # its final depth would otherwise leave the loop while the others call into the next round.
        if not _any_rank(bool(to_refine), distributed):
            break
        mesh.refine_selected_elements_by_index(to_refine)


def _lookup(file_keys: NPAnyIntArray, my_keys: NPAnyIntArray, what: str) -> NPAnyIntArray:
    if len(my_keys) == 0:
        return numpy.zeros((0,), dtype=numpy.int64)
    if len(file_keys) == 0:
        raise StateFileInconsistency("The state file contains no " + what + " records, but the mesh has " + str(len(my_keys)))
    have, want = _row_view(file_keys), _row_view(my_keys)
    idx = numpy.searchsorted(have, want)
    idx = numpy.clip(idx, 0, len(have) - 1)
    missing = have[idx] != want
    if numpy.any(missing):
        first = int(numpy.flatnonzero(missing)[0])
        raise StateFileInconsistency(
            "The state file has no entry for " + what + " " + str(my_keys[first]) + " (" + str(int(numpy.sum(missing))) +
            " of " + str(len(my_keys)) + " missing). The mesh this state is being loaded into is not the one it was "
            "written from")
    return idx


def load_mesh_state(mesh: "BulkTemplateMesh", state: "DumpFile") -> None:
    """Read the mesh part of a state file. Every process reads all of it and picks what it holds.

    A bulk mesh rather than any spatial one: the replay below rewinds the refinement, which an
    interface mesh cannot do - it is rebuilt from its bulk instead."""
    read = {}
    for name in ("roots", "sig_lens", "sig_data", "node_keys", "node_lens", "node_data",
                 "elem_keys", "elem_lens", "elem_data"):
        read[name] = state.numpy_data(lambda: 0, lambda v: v)  # type:ignore
    # The signature is son counts and needs nothing; the keys carry packed paths.
    for name in ("node_keys", "elem_keys"):
        read[name] = _rebase_paths(read[name], 1, state)

    # Down to the base mesh, then replay. The end of the loop is agreed, like the rounds of the replay:
    # unrefine_uniformly is collective on a distributed mesh, and a rank whose share is shallower reaches
    # the base first. Left on its own it went on into the replay's collectives while the others were
    # still unrefining - a deadlock, e.g. when loading into a mesh that had been adapted beforehand.
    distributed = _mesh_is_distributed(mesh)
    while _any_rank(not mesh.unrefine_uniformly(), distributed):
        pass
    _replay_refinement(mesh, read["roots"], read["sig_lens"], read["sig_data"])
    # The replay bypasses adapt_finalise(), so the nodes it created carry no interface topological id
    # yet - and the interface meshes rebuilt below are matched on those ids.
    mesh._assign_interface_topological_ids()

    # Interface meshes must exist before the nodal values are written, so that the additional
    # interface dofs are allocated on the nodes (same reason as in the pre-existing loader)
    for _, im in mesh._interfacemeshes.items():  # type:ignore
        im.rebuild_after_adapt()

    nelem = mesh.nelement()
    # The file's key width is the shape of its key arrays. After the replay this mesh has the same depth,
    # so the widths agree; widening covers the case that they do not rather than failing on the shape.
    file_width = read["elem_keys"].shape[1] - 1 if numpy.ndim(read["elem_keys"]) == 2 else 1
    width = max(file_width, _key_width(mesh.get_structural_path_depth()))
    read["elem_keys"] = _widen_keys(read["elem_keys"], 1, file_width, width)
    read["node_keys"] = _widen_keys(read["node_keys"], 1, file_width, width)
    elem_keys = numpy.asarray(mesh.get_element_structural_keys(width), dtype=numpy.int64).reshape(nelem, 1 + width)
    flat, stride = mesh.get_element_node_indices()
    elem_nodes = numpy.asarray(flat, dtype=numpy.int64).reshape(nelem, int(stride)) if nelem else numpy.zeros((0, 1), dtype=numpy.int64)
    my_node_keys = _reconcile_node_keys(mesh, _node_keys(mesh, elem_keys, elem_nodes))

    idx = _lookup(read["node_keys"], my_node_keys, "node")
    data, lens = _block_gather(read["node_data"], read["node_lens"], idx)
    # cast: the generated stubs say Sequence[float]/Sequence[int], but nanobind's std::vector caster
    # takes these arrays as they are, and converting them to lists would copy the whole state.
    mesh.load_nodal_state(cast(Sequence[float], data), cast(Sequence[int], lens))

    idx = _lookup(read["elem_keys"], elem_keys, "element")
    data, lens = _block_gather(read["elem_data"], read["elem_lens"], idx)
    mesh.load_elemental_state(cast(Sequence[float], data), cast(Sequence[int], lens))


from ..typings import _set_public_api
_set_public_api(globals())  # keep the typing helpers (Callable, List, ...) out of "from ... import *"
