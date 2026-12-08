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
"""Worker for test_interface_topological_ids_3d.py (serial, replicated or --distribute).

    python mpi_topological_ids_worker.py --mode ids   --outdir D --tag T [--distribute]
    python mpi_topological_ids_worker.py --mode save  --outdir D --tag T --file F [--distribute]
    python mpi_topological_ids_worker.py --mode load  --outdir D --tag T --file F [--distribute]

ids:  on every 3d layout of box_mesh_3d, one uniform refinement before and one after the distribution;
      every node a rank holds, halo copies included, reports (rounded position -> topological id).
save: a pyramid mesh refined twice (sons 6..9 at both levels, which the old 3-bit path packing could not
      tell apart), a Poisson solve, then save_state. load: the same problem unrefined, load_state.
Each rank prints PYOOMPH_MPI_RESULT <json file>.
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyoomph import *
from pyoomph.expressions import *
from pyoomph.equations.poisson import PoissonEquation
from pyoomph.generic.mpi import get_mpi_rank, get_mpi_nproc, get_mpi_sum
from box_mesh_3d import MixedBoxMesh3D

ID_LAYOUTS = ["hex", "tet", "wedge", "pyr", "hex_pyr_wedge", "all_four"]


class BoxProblem(Problem):
    def __init__(self, kind, space="C2", with_source=False):
        super().__init__()
        self.kind, self.space, self.with_source = kind, space, with_source

    def define_problem(self):
        self += MixedBoxMesh3D(kind=self.kind, N=2)
        x, y, z = var(["coordinate_x", "coordinate_y", "coordinate_z"])
        source = (1 + x * y + 3 * z ** 2) if self.with_source else 0
        eqs = PoissonEquation(name="u", space=self.space, source=source)
        eqs += DirichletBC(u=0) @ "bottom"
        self += eqs @ "domain"


def pos_key(n):
    return "%.9f,%.9f,%.9f" % tuple(round(n.x(i), 9) + 0.0 for i in range(3))


def ids_of(problem):
    m = problem.get_mesh("domain")
    out = {}
    for e in m.elements():
        for i in range(e.nnode()):
            n = e.node_pt(i)
            tid = n._interface_topological_id()
            out[pos_key(n)] = None if tid is None else "%016x%016x" % tid
    return out


def fingerprint(problem):
    m = problem.get_mesh("domain")
    iu = m.get_nodal_field_indices()["u"]
    w, sq, cnt = 0.0, 0.0, 0
    for e in m.elements():
        if e.non_halo_proc_ID() >= 0:
            continue
        for i in range(e.nnode()):
            n = e.node_pt(i)
            v = n.value(iu)
            w += v * (1 + n.x(0) + 2 * n.x(1) + 3 * n.x(2))
            sq += v * v
            cnt += 1
    if not problem.is_distributed():
        return [w, sq, cnt]  # replicated: every rank already holds all of it
    return [get_mpi_sum(w), get_mpi_sum(sq), get_mpi_sum(cnt)]


def owned_count(problem):
    n = sum(1 for e in problem.get_mesh("domain").elements() if e.non_halo_proc_ID() < 0)
    return int(get_mpi_sum(n)) if problem.is_distributed() else n


def run_ids(outdir, tag):
    res = {}
    for kind in ID_LAYOUTS:
        try:
            with BoxProblem(kind, "C2") as p:
                p.set_output_directory(os.path.join(outdir, "ids_%s_%s" % (kind, tag)))
                p.quiet()
                p.max_refinement_level = 3
                p += RefineToLevel(1) @ "domain"   # before the distribution
                p.initialise()
                p.refine_uniformly()                # after it
                res[kind] = {"ids": ids_of(p), "distributed": bool(p.is_distributed())}
        except Exception as e:
            res[kind] = {"error": repr(e), "traceback": traceback.format_exc()}
    return res


def run_state(mode, fname, outdir, tag):
    res = {}
    try:
        with BoxProblem("pyr", "C2", with_source=True) as p:
            p.set_output_directory(os.path.join(outdir, "state_%s_%s" % (mode, tag)))
            p.quiet()
            p.max_refinement_level = 3
            p.initialise()
            res["distributed"] = bool(p.is_distributed())
            m = p.get_mesh("domain")
            if mode == "save":
                p.refine_uniformly()
                p.refine_uniformly()
                p.solve()
                res["nelement_global"] = owned_count(p)
                res["fingerprint"] = fingerprint(p)
                p.save_state(fname)
            else:
                iu = m.get_nodal_field_indices()["u"]
                for n in m.nodes():
                    n.set_value(iu, -12345.0)
                p.load_state(fname)
                m = p.get_mesh("domain")
                res["nelement_global"] = owned_count(p)
                res["fingerprint"] = fingerprint(p)
    except Exception as e:
        res["error"] = repr(e)
        res["traceback"] = traceback.format_exc()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ids", "save", "load"])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--file")
    args, _ = ap.parse_known_args()  # --distribute is pyoomph's own option
    if args.mode == "ids":
        result = run_ids(args.outdir, args.tag)
    else:
        result = run_state(args.mode, args.file, args.outdir, args.tag)
    result = {"rank": get_mpi_rank(), "nproc": get_mpi_nproc(), "mode": args.mode, "data": result}
    fn = os.path.join(args.outdir, "result_%s_%s_%d.json" % (args.mode, args.tag, get_mpi_rank()))
    with open(fn, "w") as f:
        json.dump(result, f)
    print("PYOOMPH_MPI_RESULT " + fn, flush=True)
