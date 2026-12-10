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


class CountingProblem(Problem):
    """Counts its load balances, and can drive itself through them in several ways."""
    num_balances = 0
    abort_at = None

    def load_balance(self):
        if self.is_distributed():
            self.num_balances += 1
        super().load_balance()

    def actions_after_transient_solve(self):
        super().actions_after_transient_solve()
        if self.abort_at is not None and self.get_current_time(as_float=True) >= self.abort_at:
            self.abort_current_run()

    def run_balanced(self, args, endtime, **kwargs):
        policy = False
        if args.mode == "auto":
            limit = None if args.max_imbalance <= 0 else args.max_imbalance
            policy = LoadBalancing(every=args.every, max_imbalance=limit)
        elif args.mode == "default":
            policy = True
        start = float(self.get_current_time(as_float=True))
        for i in range(args.chunks):
            self.run(start + (endtime - start) * (i + 1) / args.chunks, load_balance=policy, **kwargs)


class PeakProblem(CountingProblem):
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


class MovingProblem(CountingProblem):
    """An expanding half disk: a curved boundary (macro elements, which initialise() strips from a moving
    mesh and load_balance() rebuilds), position history, and adaption on top."""
    def define_problem(self):
        from pyoomph.equations.ALE import PseudoElasticMesh
        from pyoomph.meshes.simplemeshes import CircularMesh
        self.add_mesh(CircularMesh(radius=1, segments=["NE", "NW"]))
        x, y, X, Y = var("coordinate_x"), var("coordinate_y"), var("lagrangian_x"), var("lagrangian_y")
        eqs = Diffusion() + PseudoElasticMesh() + SpatialErrorEstimator(u=1) + RefineToLevel(2)
        # The peak sits on the arc, so it is the curved boundary that gets refined and unrefined.
        eqs += InitialCondition(u=exp(-40 * ((x - 0.7) ** 2 + (y - 0.7) ** 2)))
        eqs += IntegralObservables(intu=var("u"), intu2=var("u") ** 2, area=1)
        eqs += DirichletBC(mesh_y=0) @ "center_to_east" + DirichletBC(mesh_y=0) @ "center_to_west"
        s = 1 + 0.4 * var("time")
        eqs += DirichletBC(mesh_x=s * X, mesh_y=s * Y) @ "circumference"
        self += eqs @ "domain"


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


def run_auto(args):
    p = MovingProblem() if args.case == "moving" else PeakProblem(args.flux, args.ode)
    times = []
    if args.abort_at > 0:
        p.abort_at = args.abort_at
    with p:
        p.set_output_directory(os.path.join(args.outdir, "out"))
        p.quiet()
        p.max_refinement_level = 3
        p.max_permitted_error, p.min_permitted_error = 1e-4, 1e-5
        p.initial_adaption_steps = 2
        original = p.actions_after_transient_solve
        def record():
            times.append(float(p.get_current_time(as_float=True)))
            original()
        p.actions_after_transient_solve = record
        kw = dict(spatial_adapt=args.adapt, outstep=args.outstep if args.outstep > 0 else False)
        if args.temporal_error > 0:
            kw.update(startstep=0.01, temporal_error=args.temporal_error, maxstep=0.1)
        else:
            kw.update(timestep=0.05)
        p.initialise()
        imbalance_init = p.get_load_imbalance()
        p.run_balanced(args, 1.0, **kw)
        m = p.get_mesh("domain")
        res = {"ndof": int(p.ndof()), "distributed": bool(p.is_distributed()), "times": times,
               "num_balances": p.num_balances, "imbalance": p.get_load_imbalance(),
               "imbalance_init": imbalance_init,
               "macro_elements": sum(1 for e in m.elements() if e.get_macro_element() is not None),
               "y": float(p.get_ode("globals").get_value("y", as_float=True)) if args.case == "peak" and args.ode else None}
        for k, v in m.evaluate_all_observables().items():
            res["obs_" + k] = float(v)
    return res


def run_tracers(args):
    """Poiseuille flow with a load balance every few steps: the exact positions are known to round-off."""
    import numpy
    import mpi_tracer_worker as T
    p = T.TracerProblem()
    p.set_output_directory(os.path.join(args.outdir, "out"))
    p.quiet()
    p.initialise()
    tr = p.get_mesh("domain").get_tracers()
    start, ids, moved = tr.gather_positions().copy(), sorted(tr.gather_ids()), 0
    for step in range(40):
        p.solve(timestep=0.05)
        if args.mode == "hand" and step % 10 == 5:
            # None: unconditionally, since a uniform mesh is balanced already
            moved += int(p.load_balance_if_necessary(None))
    tr = p.get_mesh("domain").get_tracers()
    end = tr.gather_positions()
    expect_x = start[:, 0] + (1.0 - start[:, 1] ** 2) * 2.0
    return {"distributed": bool(p.is_distributed()), "num_balances": moved, "nglobal": int(tr.nglobal()),
            "same_ids": sorted(tr.gather_ids()) == ids, "nstart": len(ids),
            "err": float(numpy.max(numpy.abs(end[:, 0] - expect_x))) if len(end) == len(start) else None}


class PeriodicProblem(Problem):
    def define_problem(self):
        self.add_mesh(RectangularQuadMesh(N=8))
        self += (Diffusion() + InitialCondition(u=1) + PeriodicBC("right", offset=[1, 0]) @ "left") @ "domain"


def run_periodic(args):
    p = PeriodicProblem()
    p.set_output_directory(os.path.join(args.outdir, "out"))
    p.quiet()
    p.initialise()
    try:
        p.run(1, timestep=0.5, outstep=False, load_balance=True)
    except RuntimeError as e:
        return {"refused": str(e)}
    return {"refused": ""}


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
    ap.add_argument("--case", choices=["peak", "two_domain", "moving", "auto", "tracers", "periodic"], required=True)
    ap.add_argument("--mode", choices=["none", "hand", "flag", "auto", "default"], default="none")
    ap.add_argument("--flux", type=int, default=1)
    ap.add_argument("--ode", type=int, default=1)
    ap.add_argument("--kind", default="quad")
    ap.add_argument("--eq", default="connect1")
    ap.add_argument("--adapt", type=int, default=1)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--max_imbalance", type=float, default=1.25)  # <=0: None
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--temporal_error", type=float, default=0)
    ap.add_argument("--outstep", type=float, default=0)
    ap.add_argument("--abort_at", type=float, default=0)
    args, _ = ap.parse_known_args()
    try:
        if args.case == "auto":
            args.case = "peak"
            res = run_auto(args)
        else:
            res = {"peak": run_peak, "two_domain": run_two_domain, "moving": run_auto,
                   "tracers": run_tracers, "periodic": run_periodic}[args.case](args)
    except Exception as e:
        res = {"error": repr(e), "traceback": traceback.format_exc()}
    res["rank"], res["nproc"] = get_mpi_rank(), get_mpi_nproc()
    with open(os.path.join(args.outdir, "result_rank%d.json" % get_mpi_rank()), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
