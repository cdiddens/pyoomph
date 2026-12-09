#  @file
#  @author Christian Diddens
#  @author Duarte Rocha
#  @author Maxim de Wildt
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
#  The main author may be contacted at c.diddens@utwente.nl
#
# ========================================================================

"""Worker for test_petsc_block_size.py: one solve, serial, replicated or --distribute.

    python mpi_petsc_block_size_worker.py --case beam_kept|beam_removed|beam_explicit|stokes --outdir D [--distribute]

Each rank prints PYOOMPH_MPI_RESULT <json> with the block size it declared on the matrix (and on the
velocity split for stokes), its row range, the iteration count and a global fingerprint of the solution.
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from petsc4py import PETSc  # type:ignore
from pyoomph.generic.mpi import get_mpi_rank, get_mpi_nproc, get_mpi_sum
from block_size_cases import Beam, Cavity

# BoomerAMG where PETSc has hypre, else PETSc's own GAMG. Both coarsen per node once the block size is
# declared. The fallback is not cosmetic: the nightly runs pytest against the complex PETSc build, which
# has no hypre, and with a hypre-only skip every test here went unrun there (2026-12-09). GAMG measured
# 42 -> 30 iterations on the N=6 beam of the payoff test, BoomerAMG 20 -> 12 at N=8.
if PETSc.Sys.hasExternalPackage("hypre"):
    _AMG_PC = dict(pc_type="hypre", pc_hypre_type="boomeramg")
else:
    _AMG_PC = dict(pc_type="gamg")
_AMG = dict(ksp_type="cg", ksp_rtol=1e-10, ksp_norm_type="unpreconditioned", **_AMG_PC)
_STOKES = dict(ksp_type="fgmres", ksp_rtol=1e-10, ksp_atol=1e-12, pc_type="fieldsplit",
               pc_fieldsplit_type="schur", pc_fieldsplit_schur_fact_type="full",
               pc_fieldsplit_schur_precondition="selfp", fieldsplit_u_ksp_type="preonly",
               **{"fieldsplit_u_" + k: v for k, v in _AMG_PC.items()},
               fieldsplit_p_ksp_type="preonly", fieldsplit_p_pc_type="jacobi")


def fingerprint(problem, fields):
    """Weighted sums of the nodal values over the nodes this rank owns, summed over ranks when the
    problem is distributed: a global number that does not depend on the partition."""
    m = problem.get_mesh("domain")
    idx = m.get_nodal_field_indices()
    w = sq = 0.0
    seen = set()
    for e in m.elements():
        for i in range(e.nnode()):
            n = e.node_pt(i)
            if n.is_halo():
                continue
            key = tuple(round(n.x(d), 9) for d in range(n.ndim()))
            if key in seen:
                continue
            seen.add(key)
            for f in fields:
                v = n.value(idx[f])
                w += v * (1 + key[0] + 2 * key[1] + (3 * key[2] if len(key) > 2 else 0))
                sq += v * v
    if problem.is_distributed():
        return [get_mpi_sum(w), get_mpi_sum(sq)]
    return [w, sq]


def run(case, outdir, bs="default"):
    res = {}
    if case == "stokes":
        p = Cavity(N=16)
        opts = _STOKES
        p.petsc_fieldsplit = {"domain/velocity_*": "u", "domain/pressure": "p"}
        fields = ["velocity_x", "velocity_y", "pressure"]
    else:
        p = Beam(dim=3, N=4, symmetry_plane=True)
        opts = _AMG
        p.apply_Dirichlet_BCs_by_dof_removing = (case == "beam_removed")
        if case == "beam_explicit":
            p.petsc_block_size = 3
        fields = ["u_x", "u_y", "u_z"]
    if bs == "none":
        p.petsc_block_size = None
    for k, v in opts.items():
        PETSc.Options()[k] = v
    p.set_output_directory(os.path.join(outdir, case))
    p.quiet()
    p.set_linear_solver("petsc")
    with p:
        p.initialise()
        p.solve()
        s = p.get_la_solver()
        lo, hi = s.petsc_mat.getOwnershipRange()
        res.update(ndof=int(p.ndof()), bs=int(s.petsc_mat.getBlockSize()), first_row=int(lo), nrow_local=int(hi - lo),
                   iters=int(s.ksp.getIterationNumber()), distributed=bool(p.is_distributed()),
                   fingerprint=fingerprint(p, fields), node_row_blocks=len(p._node_row_blocks()))
        if case == "stokes":
            res["u_is_bs"] = int(s._dofs_to_field_info[2]["u"].getBlockSize())
    for k in opts:
        PETSc.Options().delValue(k)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--bs", default="default")
    args, _ = ap.parse_known_args()  # --distribute is pyoomph's own option
    try:
        data = run(args.case, args.outdir, args.bs)
    except Exception as e:
        data = {"error": repr(e), "traceback": traceback.format_exc()}
    data.update(rank=get_mpi_rank(), nproc=get_mpi_nproc(), case=args.case)
    print("PYOOMPH_MPI_RESULT " + json.dumps(data), flush=True)
