#  @file
#  @author Christian Diddens <c.diddens@utwente.nl>
#  @author Duarte Rocha <d.rocha@utwente.nl>
#
#  @section LICENSE
#
#  pyoomph - a multi-physics finite element framework based on oomph-lib and GiNaC
#  Copyright (C) 2021-2026  Christian Diddens, Duarte Rocha & Maxim de Wildt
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
#  The authors may be contacted at c.diddens@utwente.nl and d.rocha@utwente.nl
#
# ========================================================================
"""Interface topological ids on every 3d element shape, and the 4-bit refinement path.

Two things changed together and are pinned here.

1. Every refineable shape reports where its nodes sit in its father
   (BulkElementBase::get_nodal_s_in_father): wedges, pyramids and the four tet sons of a pyramid now do
   too, through BulkElementBase::mixed_split_nodal_s_in_father. Mesh::assign_interface_topological_ids
   composes the cross-domain node identity from that map, and a coincident interface is matched on those
   ids only - never on positions. A node without an id is an error that names the node.

2. A pyramid has ten sons, which the old 3-bit packing of a refinement path (son s of p is p*8+s+1)
   could not encode: son 7 of p aliased son -1 of p+1 and so on. The packing is 4 bits per level since
   state format 0.1.7 (BulkElementBase::TREE_PATH_BASE); older files are rebased on load.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import two_domain_cases
from box_mesh_3d import ALL_LAYOUTS

_WORKER = os.path.join(_HERE, "mpi_topological_ids_worker.py")


# --- the packing itself -----------------------------------------------------------------------------

def test_rebase_path_keeps_the_son_sequence():
    from pyoomph.meshes.meshstate import _rebase_path, _PATH_BASE, _LEGACY_PATH_BASE

    def pack(sons, base):
        p = 1
        for s in sons:
            p = p * base + s + 1
        return p

    for sons in ([], [0], [7], [3, 0], [7, 7], [1, 6, 2, 5], [0, 0, 0, 0, 0]):
        old, new = pack(sons, _LEGACY_PATH_BASE), pack(sons, _PATH_BASE)
        assert _rebase_path(old, _LEGACY_PATH_BASE, _PATH_BASE) == new, sons
        assert _rebase_path(new, _PATH_BASE, _LEGACY_PATH_BASE) == old, sons
    # Negative entries are sentinels, not paths, and pass through.
    assert _rebase_path(-1, _LEGACY_PATH_BASE, _PATH_BASE) == -1


def test_old_packing_cannot_hold_ten_sons():
    # The reason for the format change, as arithmetic: under base 8 the root's sons 8 and 9 (digits 9
    # and 10) overflow into the next level, so they decode to a different father - the packing is not
    # invertible past 8 sons.
    old = [1 * 8 + s + 1 for s in range(10)]
    assert [(p - 1) // 8 for p in old[8:]] == [2, 2], "sons 8 and 9 would decode to a different father"
    from pyoomph.meshes.meshstate import _PATH_BASE, _PATH_MAX_SONS
    assert _PATH_MAX_SONS >= 10
    new = [1 * _PATH_BASE + s + 1 for s in range(10)]
    assert all((p - 1) // _PATH_BASE == 1 for p in new)
    assert [(p - 1) % _PATH_BASE for p in new] == list(range(10))


def test_a_legacy_base8_state_file_is_rebased_on_load(tmp_path, monkeypatch):
    """A 0.1.6 file packs paths in base 8. Written here by the current code with the keys rebased to
    base 8 on the way out and the version lowered - which is byte for byte what the 0.1.6 writer produced
    for a quad mesh, whose four sons fit either packing - and read back by the current reader."""
    from pyoomph import Problem, RectangularQuadMesh, DirichletBC
    from pyoomph.equations.poisson import PoissonEquation
    from pyoomph.equations.additional import RefineAccordingToElement
    from pyoomph.expressions import var
    import pyoomph.meshes.meshstate as ms

    class P(Problem):
        def define_problem(self):
            x, y = var("coordinate_x"), var("coordinate_y")
            self += RectangularQuadMesh(N=3)
            eqs = PoissonEquation(name="u", space="C2", source=1 + 5 * x * y ** 2)
            eqs += DirichletBC(u=0) @ "left"
            # Uneven down to level 3, so the paths have up to three digits and differ per element.
            eqs += RefineAccordingToElement(lambda e: 3 if e.get_Eulerian_midpoint()[0] < 0.3 else 1)
            self += eqs @ "domain"

    def values(p):
        m = p.get_mesh("domain")
        iu = m.get_nodal_field_indices()["u"]
        return sorted((round(n.x(0), 12), round(n.x(1), 12), n.value(iu)) for n in m.nodes())

    fname = str(tmp_path / "legacy.dump")
    with P() as w:
        w.set_output_directory(str(tmp_path / "w"))
        w.quiet()
        w.max_refinement_level = 3
        w.solve(spatial_adapt=4)
        expected = values(w)
        orig = ms._local_contribution

        def legacy(mesh):
            rec = orig(mesh)
            for name in ("node_keys", "elem_keys"):
                k = numpy.array(rec[name], copy=True)
                k[:, 1] = [ms._rebase_path(int(q), ms._PATH_BASE, ms._LEGACY_PATH_BASE) for q in k[:, 1]]
                rec[name] = k
            return rec

        monkeypatch.setattr(ms, "_local_contribution", legacy)
        w._dump_version = "0.1.6"
        w.save_state(fname)
        monkeypatch.setattr(ms, "_local_contribution", orig)

    with P() as r:
        r.set_output_directory(str(tmp_path / "r"))
        r.quiet()
        r.max_refinement_level = 3
        r.initialise()
        # Not solved: u is zero until the file fills it, and the criterion has already refined the
        # reader, so the load rewinds and replays the refinement from the file's signatures.
        r.load_state(fname)
        got = values(r)
    assert len(got) == len(expected)
    assert max(abs(a[2] - b[2]) for a, b in zip(got, expected)) == 0.0
    assert [a[:2] for a in got] == [b[:2] for b in expected]


# --- ids on every shape: complete and injective, serial and under MPI -------------------------------

def _mpi_reason():
    if shutil.which("mpirun") is None:
        return "mpirun not found"
    try:
        from pyoomph.generic.mpi import has_mpi
        if not has_mpi():
            return "pyoomph was built without MPI"
    except Exception as e:
        return "MPI unavailable: " + str(e)
    return None


def _launch(tmpdir, mode, tag, nproc=None, distribute=False, fname=None, timeout=1800):
    cmd = [] if nproc is None else ["mpirun", "-n", str(nproc)]
    cmd += [sys.executable, _WORKER, "--mode", mode, "--outdir", str(tmpdir), "--tag", tag]
    if fname is not None:
        cmd += ["--file", str(fname)]
    if distribute:
        cmd.append("--distribute")
    env = dict(os.environ)
    # A nested mpirun collides with this process's own Open MPI session directory; give it its own.
    ompi_tmp = os.path.join(str(tmpdir), "_ompi_session_" + tag)
    os.makedirs(ompi_tmp, exist_ok=True)
    env["TMPDIR"] = ompi_tmp
    proc = subprocess.run(cmd, cwd=_HERE, capture_output=True, text=True, timeout=timeout, env=env)
    per_rank = []
    for line in proc.stdout.splitlines():
        if line.startswith("PYOOMPH_MPI_RESULT "):
            with open(line[len("PYOOMPH_MPI_RESULT "):].strip()) as f:
                per_rank.append(json.load(f))
    if not per_rank:
        raise AssertionError("no results from %s (exit %d)\n--- stdout tail ---\n%s\n--- stderr tail ---\n%s"
                             % (" ".join(cmd), proc.returncode, proc.stdout[-3000:], proc.stderr[-3000:]))
    assert len(per_rank) == (nproc or 1), "%s: reported from %d ranks" % (tag, len(per_rank))
    return sorted(per_rank, key=lambda r: r["rank"])


def _no_errors(data, what):
    if "error" in data:
        raise AssertionError("%s: %s\n%s" % (what, data["error"], data.get("traceback", "")))


@pytest.fixture(scope="module")
def _serial_ids(tmp_path_factory):
    d = tmp_path_factory.mktemp("topo_ids_serial")
    return _launch(d, "ids", "serial")[0]["data"]


def test_every_node_of_every_3d_shape_has_a_distinct_id(_serial_ids):
    """C2, one refinement before and one after the (here trivial) distribution: wedges, pyramids, the tet
    sons of pyramids and the mixed forests. Distinct nodes must get distinct ids, or two different
    points of an interface would be paired."""
    for kind, d in _serial_ids.items():
        _no_errors(d, kind)
        ids = d["ids"]
        unset = [pos for pos, i in ids.items() if i is None]
        assert not unset, "%s: %d node(s) without an id, e.g. at %s" % (kind, len(unset), unset[0])
        assert len(set(ids.values())) == len(ids), \
            "%s: %d nodes share %d ids" % (kind, len(ids), len(set(ids.values())))


@pytest.mark.slow
@pytest.mark.skipif(_mpi_reason() is not None, reason=str(_mpi_reason()))
@pytest.mark.parametrize("nproc,distribute", [(2, False), (3, True)], ids=["replicated2", "distributed3"])
def test_ids_match_serial_under_mpi(tmp_path, _serial_ids, nproc, distribute):
    """The ids are never communicated: each rank composes them from its own father elements. The second
    refinement runs AFTER the distribution, so a rank resolves its new nodes from fathers that may be
    halo copies. Every node a rank holds, halo copies included, must carry the serial id."""
    tag = ("dist" if distribute else "rep") + str(nproc)
    per_rank = _launch(tmp_path, "ids", tag, nproc, distribute)
    for kind, ref in _serial_ids.items():
        held = set()
        for r in per_rank:
            d = r["data"][kind]
            _no_errors(d, "%s %s rank %d" % (tag, kind, r["rank"]))
            assert d["distributed"] == distribute, "%s %s: distributed=%s" % (tag, kind, d["distributed"])
            for pos, tid in d["ids"].items():
                assert pos in ref["ids"], "%s %s: rank %d holds a node serial does not (%s)" % (tag, kind, r["rank"], pos)
                assert tid == ref["ids"][pos], "%s %s: rank %d's id at %s differs from serial" % (tag, kind, r["rank"], pos)
                held.add(pos)
        assert held == set(ref["ids"]), "%s %s: the ranks hold %d of %d nodes" % (tag, kind, len(held), len(ref["ids"]))


# --- coupled interfaces between wedges and pyramids ------------------------------------------------

_U_TOL = 1e-8


@pytest.mark.parametrize("levels", [(0, 2, "level"), (1, 2, "callback")], ids=["jump02", "callback12"])
@pytest.mark.parametrize("kind", two_domain_cases.BOX3D_MIXED_SPLIT_KINDS)
def test_coupled_interface_between_wedges_and_pyramids(kind, levels, tmp_path):
    """Two domains meeting across z=1/2 with wedges, pyramids or tets of pyramids at the interface, one
    side refined further than the other. The pairing runs on the ids alone, so a missing or wrong id
    raises or tears the interface; u == z is exact, and a torn interface misses it by orders of
    magnitude. (0, 2) refines by two levels between two id sweeps, which once left the intermediate
    level's nodes without an id."""
    res = two_domain_cases.solve_case(kind, "connect1", levels, outdir=str(tmp_path / "out"))
    assert res["nonconforming"] == 0
    assert res["unpaired_elems"] == 0 and res["unmatched_nodes"] == 0
    assert res["maxres"] < 1e-10, res["maxres"]
    assert res["maxuerr"] < _U_TOL, "u deviates from z by %.3e" % res["maxuerr"]


# --- the state file of a twice refined pyramid mesh -------------------------------------------------

def _same_fingerprint(a, b, what):
    assert a[2] == b[2], "%s: %d nodal entries, expected %d" % (what, a[2], b[2])
    for i in (0, 1):
        assert a[i] == pytest.approx(b[i], rel=1e-11), "%s: fingerprint[%d] %.15g vs %.15g" % (what, i, a[i], b[i])


@pytest.fixture(scope="module")
def _serial_pyramid_state(tmp_path_factory):
    d = tmp_path_factory.mktemp("topo_state_serial")
    fname = d / "pyr.dump"
    saved = _launch(d, "save", "serial_save", fname=fname)[0]["data"]
    _no_errors(saved, "serial save")
    return fname, saved


def test_twice_refined_pyramid_state_round_trip(tmp_path, _serial_pyramid_state):
    fname, saved = _serial_pyramid_state
    loaded = _launch(tmp_path, "load", "serial_load", fname=fname)[0]["data"]
    _no_errors(loaded, "serial load")
    assert loaded["nelement_global"] == saved["nelement_global"]
    _same_fingerprint(loaded["fingerprint"], saved["fingerprint"], "serial pyramid round trip")


@pytest.mark.slow
@pytest.mark.skipif(_mpi_reason() is not None, reason=str(_mpi_reason()))
@pytest.mark.parametrize("nproc,distribute", [(2, False), (3, True)], ids=["replicated2", "distributed3"])
def test_twice_refined_pyramid_state_under_mpi(tmp_path, _serial_pyramid_state, nproc, distribute):
    """Written in parallel and read serially, and the serial file read in parallel."""
    serial_file, serial_saved = _serial_pyramid_state
    tag = ("dist" if distribute else "rep") + str(nproc)
    fname = tmp_path / ("pyr_%s.dump" % tag)
    saved = _launch(tmp_path, "save", tag + "_save", nproc, distribute, fname)
    for r in saved:
        _no_errors(r["data"], "%s save rank %d" % (tag, r["rank"]))
        assert r["data"]["distributed"] == distribute
    # The solve on a different partition differs by round-off only.
    _same_fingerprint(saved[0]["data"]["fingerprint"], serial_saved["fingerprint"], tag + " solve vs serial")
    back = _launch(tmp_path, "load", tag + "_readback", fname=fname)[0]["data"]
    _no_errors(back, tag + " file read serially")
    assert back["nelement_global"] == serial_saved["nelement_global"]
    _same_fingerprint(back["fingerprint"], saved[0]["data"]["fingerprint"], tag + " file read serially")
    loaded = _launch(tmp_path, "load", tag + "_load", nproc, distribute, serial_file)
    for r in loaded:
        _no_errors(r["data"], "%s load rank %d" % (tag, r["rank"]))
        assert r["data"]["nelement_global"] == serial_saved["nelement_global"]
        _same_fingerprint(r["data"]["fingerprint"], serial_saved["fingerprint"], tag + " reading the serial file")
