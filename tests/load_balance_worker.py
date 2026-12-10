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

# Worker for tests/test_mpi_load_balance.py: Problem.load_balance() on a distributed problem, against the
# same run without it. Each rank writes its own JSON (stdout of the other ranks is not reliably captured).

import argparse
import json
import os
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from pyoomph import *
from pyoomph.expressions import *
from pyoomph.generic.mpi import get_mpi_rank, get_mpi_nproc


class Diffusion(Equations):
    def define_fields(self):
        self.define_scalar_field("u", "C2")

    def define_residuals(self):
        u, v = var_and_test("u")
        self.add_residual(weak(partial_t(u), v) + weak(0.01 * grad(u), grad(v)))


class Inflow(InterfaceEquations):
    """A flux on the right boundary: interface elements that load_balance() has to rebuild. Driven by the
    ODE when there is one, which also makes the ODE external data of these elements."""
    def __init__(self, with_ode):
        super().__init__()
        self.with_ode = with_ode

    def define_residuals(self):
        flux = 0.1 * (var("y", domain="globals") if self.with_ode else 1)
        self.add_residual(-weak(flux, testfunction("u")))


class Decay(ODEEquations):
    def define_fields(self):
        self.define_ode_variable("y")

    def define_residuals(self):
        y, yt = var_and_test("y")
        self.add_residual((partial_t(y) + y) * yt)


class PeakProblem(Problem):
    """A peak in one corner of a coarse square: the refinement concentrates there, so the initial METIS
    partition of the 16 coarse elements ends up badly balanced."""
    def __init__(self, flux, ode):
        super().__init__()
        self.flux, self.ode = flux, ode

    def define_problem(self):
        self.add_mesh(RectangularQuadMesh(N=4))
        x, y = var("coordinate_x"), var("coordinate_y")
        eqs = Diffusion() + SpatialErrorEstimator(u=1)
        eqs += InitialCondition(u=exp(-80 * ((x - 0.25) ** 2 + (y - 0.25) ** 2)))
        eqs += IntegralObservables(intu=var("u"), intu2=var("u") ** 2)
        if self.flux:
            eqs += Inflow(self.ode) @ "right"
        self += eqs @ "domain"
        if self.ode:
            self += (Decay() + InitialCondition(y=1)) @ "globals"


def _owned_elements(mesh):
    return sum(1 for e in mesh.elements() if not e.is_halo())


def run_peak(args):
    p = PeakProblem(args.flux, args.ode)
    out = {}
    with p:
        p.set_output_directory(os.path.join(args.outdir, "out"))
        p.quiet()
        p.max_refinement_level = 3
        p.max_permitted_error, p.min_permitted_error = 1e-4, 1e-5
        p.initial_adaption_steps = 2
        if args.mode == "flag":
            # The flag-driven path: a load_balance() after every step of the initial adaption.
            p.call_load_balance_in_initial_adaption = True
        p.initialise()
        out["owned_init"] = _owned_elements(p.get_mesh("domain"))
        p.run(0.5, startstep=0.05, outstep=False, spatial_adapt=1, temporal_error=None)
        out["owned_mid"] = _owned_elements(p.get_mesh("domain"))
        out["ndof_mid"] = int(p.ndof())
        if args.mode == "hand":
            p.load_balance()
            out["owned_after"] = _owned_elements(p.get_mesh("domain"))
            out["ndof_after"] = int(p.ndof())
        p.run(1.0, startstep=0.05, outstep=False, spatial_adapt=1, temporal_error=None)
        m = p.get_mesh("domain")
        out.update({"ndof": int(p.ndof()), "intu": float(m.evaluate_observable("intu")),
                    "intu2": float(m.evaluate_observable("intu2")),
                    "y": float(p.get_ode("globals").get_value("y", as_float=True)) if args.ode else None,
                    "distributed": bool(p.is_distributed())})
    return out


def run_two_domain(args):
    import two_domain_cases as T
    prob = T.TwoDomainProblem(kind=args.kind, eq=args.eq, levels=(1, 2, "level"), N=4)
    with prob as p:
        p.set_output_directory(os.path.join(args.outdir, "out"))
        p.quiet()
        p.max_refinement_level = 3
        p.initialise()
        p.solve(spatial_adapt=1)
        if args.mode == "hand":
            p.load_balance()
        for _ in range(2):
            p.solve(spatial_adapt=1)
        _, _, unmatched, unpaired = T.interface_node_pairing(p, "lower/interface")
        worst = 0.0
        if T.parse_eq(args.eq)[0] == "connect":
            for dom in ("lower", "upper"):
                m = p.get_mesh(dom)
                iu = m.get_nodal_field_indices()["u"]
                for n in m.nodes():
                    worst = max(worst, abs(n.value(iu) - n.x(n.ndim() - 1)))
        res = {"ndof": int(p.ndof()), "distributed": bool(p.is_distributed()),
               "nonconforming": int(p.check_interface_conformity(throw_on_mismatch=False, when="end")),
               "unpaired_elems": int(unpaired), "maxuerr": float(worst)}
        for dom in ("lower", "upper"):
            for k, v in p.get_mesh(dom).evaluate_all_observables().items():
                res["obs_" + dom + "_" + k] = float(v)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--case", choices=["peak", "two_domain"], required=True)
    ap.add_argument("--mode", choices=["none", "hand", "flag"], default="none")
    ap.add_argument("--flux", type=int, default=1)
    ap.add_argument("--ode", type=int, default=1)
    ap.add_argument("--kind", default="quad")
    ap.add_argument("--eq", default="connect1")
    args, _ = ap.parse_known_args()
    try:
        res = run_peak(args) if args.case == "peak" else run_two_domain(args)
    except Exception as e:
        res = {"error": repr(e), "traceback": traceback.format_exc()}
    res["rank"], res["nproc"] = get_mpi_rank(), get_mpi_nproc()
    with open(os.path.join(args.outdir, "result_rank%d.json" % get_mpi_rank()), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
