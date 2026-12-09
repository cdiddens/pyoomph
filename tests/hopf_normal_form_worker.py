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

# Worker for tests/test_hopf_normal_form.py: get_normal_form_hopf's a and b at a converged Hopf,
# together with the references the test compares them against.

import argparse
import json
import os
import sys
import traceback

import numpy

from pyoomph import Problem, ODEEquations, Equations, InitialCondition, LineMesh
from pyoomph.expressions import var, testfunction, partial_t, var_and_test, weak, grad
from pyoomph.generic.mpi import get_mpi_nproc

# The generic planar case: x' = mu*x - y + f, y' = x + mu*y + g with every quadratic coefficient
# non-zero and different, so that the two quadratic terms of b do not cancel each other (they do on
# the Brusselator, which therefore cannot tell them apart).
PLANAR_F = (0.3, -0.5, 0.2)    # f = a20 x^2 + a11 x y + a02 y^2 + SIGMA x r^2
PLANAR_G = (0.4, 0.1, -0.6)    # g likewise
SIGMA = -1.0


def guckenheimer_holmes_a(f, g, sigma):
    """The closed-form first Lyapunov coefficient of Guckenheimer & Holmes (3.4.11), omega = 1.

    It is the coefficient of r^3 in rdot, which with a unit-norm eigenvector is Re(c1)/2.
    """
    fxx, fxy, fyy = 2 * f[0], f[1], 2 * f[2]
    gxx, gxy, gyy = 2 * g[0], g[1], 2 * g[2]
    fxxx, fxyy, gxxy, gyyy = 6 * sigma, 2 * sigma, 2 * sigma, 6 * sigma
    return ((fxxx + fxyy + gxxy + gyyy) / 16.0
            + (fxy * (fxx + fyy) - gxy * (gxx + gyy) - fxx * gxx + fyy * gyy) / 16.0)


class Planar(ODEEquations):
    def __init__(self, m, f, g):
        super().__init__()
        self.m, self.f, self.g = m, f, g

    def define_fields(self):
        self.define_ode_variable("x", "y")

    def define_residuals(self):
        x, y = var(["x", "y"])
        mu = self.get_problem().mu
        r2 = x ** 2 + y ** 2
        f = self.f[0] * x ** 2 + self.f[1] * x * y + self.f[2] * y ** 2 + SIGMA * x * r2
        g = self.g[0] * x ** 2 + self.g[1] * x * y + self.g[2] * y ** 2 + SIGMA * y * r2
        self.add_residual((self.m * partial_t(x) - (mu * x - y + f)) * testfunction(x))
        self.add_residual((self.m * partial_t(y) - (x + mu * y + g)) * testfunction(y))


class PlanarPDE(Equations):
    """The planar kinetics pointwise plus diffusion, on a line: the uniform mode is the planar ODE.

    Here only so that the normal form can be checked under MPI, replicated and --distribute.
    """
    def define_fields(self):
        self.define_scalar_field("x", "C2")
        self.define_scalar_field("y", "C2")

    def define_residuals(self):
        x, xt = var_and_test("x")
        y, yt = var_and_test("y")
        mu = self.get_problem().mu
        r2 = x ** 2 + y ** 2
        f = PLANAR_F[0] * x ** 2 + PLANAR_F[1] * x * y + PLANAR_F[2] * y ** 2 + SIGMA * x * r2
        g = PLANAR_G[0] * x ** 2 + PLANAR_G[1] * x * y + PLANAR_G[2] * y ** 2 + SIGMA * y * r2
        self.add_residual(weak(partial_t(x) - (mu * x - y + f), xt) + weak(0.05 * grad(x), grad(xt)))
        self.add_residual(weak(partial_t(y) - (x + mu * y + g), yt) + weak(0.05 * grad(y), grad(yt)))


class Brusselator(ODEEquations):
    """xdot = A - (B+1)x + x^2 y,  ydot = B x - x^2 y; Hopf at B = 1 + A^2, dRe(lambda)/dB = 1/2."""
    def __init__(self, A):
        super().__init__()
        self.A = A

    def define_fields(self):
        self.define_ode_variable("x", "y")

    def define_residuals(self):
        x, y = var(["x", "y"])
        B = self.get_problem().mu
        self.add_residual((partial_t(x) - (self.A - (B + 1) * x + x ** 2 * y)) * testfunction(x))
        self.add_residual((partial_t(y) - (B * x - x ** 2 * y)) * testfunction(y))


class HopfProblem(Problem):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.mu = self.define_global_parameter(
            mu=(1.0 + args.A ** 2 - 0.2) if args.case == "brusselator" else -0.1)

    def define_problem(self):
        if self.args.case == "planar_pde":
            self.add_mesh(LineMesh(N=20, size=1.0))
            self += (PlanarPDE() + InitialCondition(x=0.0, y=0.0)) @ "domain"
        elif self.args.case == "brusselator":
            self += (Brusselator(self.args.A)
                     + InitialCondition(x=self.args.A, y=self.mu.value / self.args.A)) @ "ode"
        else:
            quad = self.args.case == "planar"
            self += (Planar(self.args.m, PLANAR_F if quad else (0, 0, 0), PLANAR_G if quad else (0, 0, 0))
                     + InitialCondition(x=0.0, y=0.0)) @ "ode"


def self_is_pde(args):
    return args.case == "planar_pde"


def run(args):
    from pyoomph.generic.bifurcation_tools import NormalFormCalculator, get_hopf_lyapunov_coefficient
    problem = HopfProblem(args)
    with problem:
        problem.set_output_directory(os.path.join(args.outdir, "out"))
        problem.quiet()
        problem.setup_for_stability_analysis(analytic_hessian=True)
        problem.solve()
        problem.solve_eigenproblem(4 if self_is_pde(args) else 2)
        problem.activate_bifurcation_tracking("mu", "hopf")
        problem.solve()
        omega = problem.get_last_eigenvalues()[0].imag
        q = numpy.array(problem.assembly_handler_pt().get_nicely_rotated_eigenfunction())
        if omega < 0:
            omega, q = -omega, numpy.conj(q)
        mu_hopf = float(problem.mu.value)
        nf = NormalFormCalculator(problem).get_normal_form_hopf("mu")
        u = numpy.array(problem.get_current_dofs()[0])
        # The predicted orbit a small step past the Hopf, sampled over one period: its radius about
        # the base state is what the normal form ultimately promises.
        dp = 1e-3 * nf["psign"]
        radii = [float(numpy.linalg.norm(nf["perturbation_predictor"](dp, wt) - u))
                 for wt in numpy.linspace(0, 2 * numpy.pi, 64, endpoint=False)]
        # The independent coefficient, in Kuznetsov's normalisation: ga*omega0 = Re(c1).
        problem.mu.value = mu_hopf
        problem.timestepper.make_steady()
        ga, _, _, _, _ = get_hopf_lyapunov_coefficient(problem, "mu", omega=omega, q=q, verbose=False)
    a, b = complex(nf["a"]), complex(nf["b"])
    return {"case": args.case, "nproc": get_mpi_nproc(), "distributed": bool(problem.is_distributed()), "m": args.m, "A": args.A, "omega": float(nf["omega"]),
            "mu_hopf": mu_hopf, "a_re": a.real, "a_im": a.imag, "b_re": b.real, "b_im": b.imag,
            "psign": int(nf["psign"]), "dp": dp, "pred_radius_mean": float(numpy.mean(radii)),
            "pred_radius_ptp": float(numpy.ptp(radii)), "ga_omega0": float(ga * omega),
            "gh_a": guckenheimer_holmes_a(PLANAR_F, PLANAR_G, SIGMA) if args.case.startswith("planar") else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--case", default="normal_form", choices=["normal_form", "planar", "planar_pde", "brusselator"])
    ap.add_argument("--mass", dest="m", type=float, default=1.0)
    ap.add_argument("--bruss-a", dest="A", type=float, default=1.5)
    args, _ = ap.parse_known_args()
    try:
        res = run(args)
    except Exception as e:
        res = {"error": repr(e), "traceback": traceback.format_exc()}
    print("PYOOMPH_HOPF_NF_RESULT " + json.dumps(res))


if __name__ == "__main__":
    main()
