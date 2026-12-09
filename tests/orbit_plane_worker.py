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

# Worker for tests/test_orbit_plane_constraint.py: one periodic orbit with the Poincare-plane
# T-constraint, on a known limit cycle whose centre is NOT the origin. See the test for why.

import argparse
import json
import os
import sys
import traceback

import numpy

from pyoomph import Problem, Equations, InitialCondition, LineMesh
from pyoomph.expressions import var_and_test, partial_t, weak, grad
from pyoomph.generic.mpi import get_mpi_rank

MU = 0.1        # radius sqrt(MU); period exactly 2*pi
SIGMA = -1.0
CENTRE = 1.0    # the cycle is centred at (X, Y) = (CENTRE, 0)
NT = 30


class ShiftedNormalForm(Equations):
    """The Hopf normal form in x = X - CENTRE, y = Y, pointwise, plus diffusion.

    The uniform state is exact, so the limit cycle is the circle of radius sqrt(MU) about (CENTRE, 0)
    with period 2*pi, on any mesh.
    """
    def define_fields(self):
        self.define_scalar_field("X", "C2")
        self.define_scalar_field("Y", "C2")

    def define_residuals(self):
        X, Xt = var_and_test("X")
        Y, Yt = var_and_test("Y")
        x, y = X - CENTRE, Y
        r2 = x ** 2 + y ** 2
        self.add_residual(weak(partial_t(X) - (MU * x - y + SIGMA * x * r2), Xt) + weak(0.05 * grad(X), grad(Xt)))
        self.add_residual(weak(partial_t(Y) - (x + MU * y + SIGMA * y * r2), Yt) + weak(0.05 * grad(Y), grad(Yt)))


class OrbitProblem(Problem):
    def __init__(self, N):
        super().__init__()
        self.N = N

    def define_problem(self):
        self.add_mesh(LineMesh(N=self.N, size=1.0))
        self += (ShiftedNormalForm() + InitialCondition(X=CENTRE, Y=0.0)) @ "domain"


def run(args):
    problem = OrbitProblem(args.N)
    problem.set_output_directory(os.path.join(args.outdir, "out"))
    problem.quiet()
    problem.setup_for_stability_analysis(analytic_hessian=True)
    with problem:
        problem.initialise()
        types, names = problem.get_dof_description()
        is_x = numpy.array([names[t].endswith("/X") for t in types])
        r = numpy.sqrt(MU)

        def on_cycle(theta):
            u = numpy.zeros(len(is_x))
            u[is_x] = CENTRE + r * numpy.cos(theta)
            u[~is_x] = r * numpy.sin(theta)
            return u

        # Start at the top of the circle: the orbit moves along -X there, so the plane normal n0 the
        # handler builds is (minus) the X direction and d_plane = n0.x0 is proportional to CENTRE.
        hist = [on_cycle(numpy.pi / 2 + 2 * numpy.pi * k / NT) for k in range(NT)]
        # The handler's own construction (PeriodicOrbitHandler's constructor): n0 from the first and
        # last extra time point, d_plane = n0.x0.
        n0 = hist[-1] - hist[1]
        n0 /= numpy.linalg.norm(n0)
        d_plane = float(n0 @ hist[0])
        problem.set_current_dofs(hist[0])
        order = 3 if args.mode in ("collocation", "bspline") else 2
        # A 5% wrong period, so Newton has something to do in T as well.
        orbit = problem.activate_periodic_orbit_handler(2 * numpy.pi * 1.05, hist[1:], args.mode,
                                                        order=order, T_constraint="plane")
        problem.solve()
        u = numpy.array(orbit._current_base_dofs())
        T = float(orbit.get_T(dimensional=False))
        radii = []
        for _ in orbit.iterate_over_samples(N=16):
            d = numpy.array(orbit._current_base_dofs())
            radii.append(float(numpy.hypot(d[is_x].mean() - CENTRE, d[~is_x].mean())))
    return {"mode": args.mode, "N": args.N, "rank": get_mpi_rank(),
            "distributed": bool(problem.is_distributed()), "d_plane": d_plane,
            "n0_dot_u0": float(n0 @ u), "X0": float(u[is_x].mean()), "Y0": float(u[~is_x].mean()),
            "T": T, "radii": radii}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--mode", default="collocation")
    ap.add_argument("--N", type=int, default=8)
    args, _ = ap.parse_known_args()
    try:
        res = run(args)
    except Exception as e:
        res = {"error": repr(e), "traceback": traceback.format_exc(), "rank": get_mpi_rank()}
    # Every rank writes its own file: stdout of the other ranks is not reliably captured.
    with open(os.path.join(args.outdir, "result_rank%d.json" % res["rank"]), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
