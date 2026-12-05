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

# The PETSc linear solver must keep growing MUMPS' workspace for as long as MUMPS asks for it.
#
# It used to retry exactly once after INFOG(1) = -9 (ICNTL(14) 20 -> 40) and then give up. That was
# one step short of Multicomponent_Flow/wedge_stick_slip.py under mpirun -n 4, which needs ~80: the
# parallel analysis underestimates the fill-in of the pinned contact line's saddle-point system. The
# matrix there was checked to be identical to the serial one, which never fails, so nothing but the
# workspace was wrong. The nightly of 5th December 2026 failed on it.
#
# Reproduced here in miniature: start ICNTL(14) far too low and let it grow in small steps, so the
# recovery needs many retries. In a subprocess, since PETSc options are process-global and a starved
# or grown ICNTL(14) would otherwise leak into every later test.

import subprocess
import sys
import textwrap

import pytest

try:
    import petsc4py  # noqa: F401
    import pyoomph.solvers.petsc  # noqa: F401
    _HAVE_PETSC = True
except Exception:
    _HAVE_PETSC = False

pytestmark = pytest.mark.skipif(not _HAVE_PETSC, reason="needs petsc4py and pyoomph's PETSc backend")

_SCRIPT = textwrap.dedent("""
    import sys, numpy
    from pyoomph import *
    from pyoomph.expressions import *
    from pyoomph.meshes.simplemeshes import RectangularQuadMesh
    import pyoomph.solvers.petsc as ps
    from petsc4py import PETSc

    class P(Problem):
        def define_problem(self):
            self.add_mesh(RectangularQuadMesh(N=16, size=[1, 1]))
            class E(Equations):
                def define_fields(self):
                    self.define_scalar_field("u", "C2")
                def define_residuals(self):
                    u, v = var_and_test("u")
                    x, y = var("coordinate_x"), var("coordinate_y")
                    self.add_residual(weak(grad(u), grad(v)) - weak(10 * (1 + x * y) * exp(-u), v))
            self.add_equations((E() + DirichletBC(u=0) @ "left") @ "domain")

    def solve(solver):
        with P() as p:
            p.set_linear_solver(solver)
            p.initialise()
            p.solve(max_newton_iterations=30)
            return numpy.array(p.get_current_dofs()[0])

    ref = solve("superlu")
    # Far too little room, and growth in steps of 5 instead of doubling: recovery takes many retries.
    ps._next_mumps_icntl14 = lambda c: min(c + 5, 1000)
    PETSc.Options().setValue("mat_mumps_icntl_14", -95)
    dofs = solve("petsc_mumps")
    print("MAXDIFF", numpy.max(numpy.abs(dofs - ref)) / max(1.0, numpy.max(numpy.abs(ref))))
""")


def test_workspace_keeps_growing_until_mumps_succeeds():
    out = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=600)
    log = out.stdout + out.stderr
    assert out.returncode == 0, log[-3000:]
    growths = log.count("MUMPS ran out of working space; retrying with -mat_mumps_icntl_14")
    assert growths >= 3, "expected several escalation steps, saw " + str(growths) + "\n" + log[-3000:]
    maxdiff = float(log.split("MAXDIFF")[1].split()[0])
    assert maxdiff < 1e-10
