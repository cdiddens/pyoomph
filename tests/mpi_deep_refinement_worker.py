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

# Worker for test_state_file_deep_refinement.py: a mesh refined far past 15 levels into the corner (0,0),
# where the Dirichlet values jump and the error estimator asks for refinement on every level.
#
#   [mpirun -n N] python mpi_deep_refinement_worker.py save|load FILE LEVELS OUTDIR [--resave-to F] [--distribute]
#
# Prints one "PYOOMPH_MPI_RESULT <json>" line per rank.

import json
import sys
import traceback

from pyoomph import *
from pyoomph.expressions import *
from pyoomph.generic.mpi import get_mpi_rank, get_mpi_sum


class LaplaceEqs(Equations):
    def define_fields(self):
        self.define_scalar_field("u", "C2")

    def define_residuals(self):
        u, v = var_and_test("u")
        self.add_residual(weak(grad(u), grad(v)))


class CornerProblem(Problem):
    def __init__(self, levels):
        super().__init__()
        self.levels = levels

    def define_problem(self):
        self += RectangularQuadMesh(N=4, size=1)
        self += (LaplaceEqs() + DirichletBC(u=0) @ "left" + DirichletBC(u=1) @ "bottom"
                 + SpatialErrorEstimator(u=1)) @ "domain"
        self.max_refinement_level = self.levels
        self.write_states = False


def fingerprint(problem):
    mesh = problem.get_mesh("domain")
    weighted, count = 0.0, 0
    for i in range(mesh.nelement()):
        element = mesh.element_pt(i)
        if element.non_halo_proc_ID() >= 0:
            continue  # a halo copy: its owner counts it
        for j in range(element.nnode()):
            node = element.node_pt(j)
            weighted += node.value(0) * (1 + node.x(0) + 2 * node.x(1))
            count += 1
    return [get_mpi_sum(weighted), get_mpi_sum(count)]


def run_case(mode, fname, levels, outdir, resave_to=None):
    with CornerProblem(levels) as problem:
        problem.set_output_directory(outdir)
        if mode == "save":
            problem.solve(spatial_adapt=levels + 2)
            problem.save_state(fname)
        else:
            # initialise() adapts to the initial condition, so the mesh the state is loaded into is
            # refined - and, when distributed, to a different depth on each rank.
            problem.initialise()
            problem.load_state(fname)
            if resave_to is not None:
                problem.save_state(resave_to)
        mesh = problem.get_mesh("domain")
        from pyoomph.generic.mpi import get_mpi_max
        return {"rank": get_mpi_rank(), "depth": int(get_mpi_max(mesh.get_structural_path_depth())),
                "fingerprint": fingerprint(problem)}


if __name__ == "__main__":
    args = sys.argv[1:]
    resave_to = None
    if "--resave-to" in args:
        i = args.index("--resave-to")
        resave_to = args[i + 1]
        del args[i:i + 2]
    args = [a for a in args if a != "--distribute"]
    mode, fname, levels, outdir = args[0], args[1], int(args[2]), args[3]
    try:
        result = run_case(mode, fname, levels, outdir, resave_to)
    except BaseException as e:
        result = {"rank": get_mpi_rank(), "error": repr(e), "traceback": traceback.format_exc()}
    print("PYOOMPH_MPI_RESULT " + json.dumps(result), flush=True)
