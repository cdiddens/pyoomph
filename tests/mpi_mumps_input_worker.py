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

# Worker for test_mpi_mumps_input.py, run serially or under mpirun. Solves a lid-driven cavity with
# MUMPS - the native backend ("mumps") or PETSc's ("petsc_mumps") - and prints one PYOOMPH_MPI_RESULT
# <json> line per rank. For the native backend that includes what MUMPS itself reports about the
# factorisation: INFOG(23), the ICNTL(6) it actually applied, and INFOG(13), the number of delayed
# pivots; for petsc_mumps whether the last factorisation was gathered onto rank 0. NOT a test module
# itself (no test_ prefix).
#
# Navier-Stokes rather than a Poisson problem on purpose: the zero pressure diagonal of the saddle
# point is what ICNTL(6) is for, and the convective term keeps the system unsymmetric, i.e. on the LU
# path (sym=0) where pyoomph sets ICNTL(6)=5.

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy  # noqa: E402

from pyoomph import *  # noqa: E402,F403
from pyoomph.equations.navier_stokes import NavierStokesEquations  # noqa: E402
from pyoomph.meshes.simplemeshes import RectangularQuadMesh  # noqa: E402
from pyoomph.generic.mpi import get_mpi_rank, get_mpi_nproc  # noqa: E402


class Cavity(Problem):
    def __init__(self, N):
        super().__init__()
        self.N = N

    def define_problem(self):
        self.add_mesh(RectangularQuadMesh(N=self.N))
        eqs = NavierStokesEquations(dynamic_viscosity=0.01, mass_density=1)
        for b in ["left", "right", "bottom"]:
            eqs += DirichletBC(velocity_x=0, velocity_y=0) @ b
        eqs += DirichletBC(velocity_x=1, velocity_y=0) @ "top"
        eqs += DirichletBC(pressure=0) @ "bottom/left"
        self.add_equations(eqs @ "domain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--N", type=int, default=12)
    ap.add_argument("--solver", default="mumps", choices=["mumps", "petsc_mumps"])
    ap.add_argument("--centralize", type=int, default=1)
    ap.add_argument("--gather", default="auto", choices=["auto", "always", "never", "trip"])
    args, _ = ap.parse_known_args()

    payload = {"rank": get_mpi_rank(), "nproc": get_mpi_nproc()}
    try:
        with Cavity(args.N) as problem:
            problem.set_output_directory(args.outdir)
            if args.solver == "mumps":
                import pyoomph.solvers.mumps  # noqa: F401  registers "mumps"
            else:
                import pyoomph.solvers.petsc  # noqa: F401  registers "petsc_mumps"
            problem.set_linear_solver(args.solver)
            la = problem.get_la_solver()
            if args.solver == "mumps":
                la.centralize_matrix_under_mpi = bool(args.centralize)
            else:
                la.gather_mumps_to_root = {"auto": None, "always": True, "never": False, "trip": None}[args.gather]
                if args.gather == "trip":
                    # The cavity delays no pivots, so the automatic switch never fires on its own. A
                    # negative threshold makes the first distributed factorisation trip it: distributed
                    # first, gathered from then on, within one Newton solve.
                    la.gather_mumps_delayed_pivot_fraction = -1.0
            problem.initialise()
            problem.solve()
            # A second solve from a perturbed state, so that a factorisation after the switch is
            # also checked against the serial answer.
            dofs = numpy.array(problem.get_current_dofs()[0], dtype=numpy.float64)
            problem.set_current_dofs(list(dofs * 0.5))
            problem.solve()
            dofs = numpy.array(problem.get_current_dofs()[0], dtype=numpy.float64)
            res = numpy.array(problem.get_residuals(), dtype=numpy.float64)
            payload.update({
                "ndof": int(problem.ndof()),
                "len_dofs": int(len(dofs)),
                "finite": bool(numpy.all(numpy.isfinite(dofs))),
                # The l2 norm: --distribute renumbers the equations, so nothing order-dependent compares.
                "l2": float(numpy.linalg.norm(dofs)),
                "maxres": float(numpy.max(numpy.abs(res))),
            })
            if args.solver == "mumps":
                payload.update({"icntl6_used": int(la._solver.infog(23)),
                                "delayed_pivots": int(la._solver.infog(13)),
                                "sym": int(la._active_sym)})
            else:
                payload["gathered"] = bool(la._gathered_mode)
    except BaseException as e:  # noqa: BLE001
        payload["error"] = type(e).__name__ + ": " + str(e)
        payload["traceback"] = traceback.format_exc()[-1500:]
    print("PYOOMPH_MPI_RESULT " + json.dumps(payload), flush=True)
    if "error" in payload:
        sys.exit(1)


if __name__ == "__main__":
    main()
