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

# Worker launched by tests/test_dl_refinement_transfer.py as
#     mpirun -n N python mpi_dl_refinement_worker.py --kinds tri,tet --outdir D [--distribute]
# and once without mpirun for the serial reference. Not a test module itself.
#
# Each case puts a nonlinear initial condition on a DL and a D0 field, refines once while the mesh is
# still whole (RefineToLevel), then - after initialise() has distributed it, under --distribute -
# refines uniformly once more and unrefines once. After each step it records, for EVERY element this
# rank holds (halo copies included), the rounded centroid and the DL/D0 coefficients. The test compares
# those against the serial run and across ranks: the transfer is element-local and deterministic, so a
# halo copy must carry exactly what its owner carries, and every partition must reproduce serial.

import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyoomph import *  # noqa: E402
from pyoomph.expressions import *  # noqa: E402
from pyoomph.generic.mpi import get_mpi_rank  # noqa: E402
from pyoomph.meshes.simplemeshes import RectangularQuadMesh  # noqa: E402
from box_mesh_3d import MixedBoxMesh3D  # noqa: E402


class _DLD0(Equations):
    def define_fields(self):
        self.define_scalar_field("c", "DL")
        self.define_scalar_field("p", "D0")
        self.define_scalar_field("u", "C1")  # a nodal field, so that there is something to distribute

    def define_residuals(self):
        for n in ("c", "p", "u"):
            f, ft = var_and_test(n)
            self.add_weak(f, ft)


_MESHES = {
    "quad": (lambda: RectangularQuadMesh(N=4), 2),
    "tri": (lambda: RectangularQuadMesh(N=4, split_in_tris="alternate_left"), 2),
}
for _k in ("hex", "tet", "wedge", "pyr", "all_four"):
    _MESHES[_k] = ((lambda k=_k: MixedBoxMesh3D(kind=k, N=2)), 3)


class _Problem(Problem):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def define_problem(self):
        mk, dim = _MESHES[self.kind]
        self.add_mesh(mk())
        x = var("coordinate")
        g = 0.3 + 1.7 * x[0] ** 2 - 0.9 * x[0] * x[1]
        if dim > 2:
            g += 0.6 * x[2] ** 2 + x[1] * x[2]
        eqs = _DLD0() + InitialCondition(c=g, p=g, u=g)
        eqs += RefineToLevel(1)
        self.add_equations(eqs @ "domain")


def _snapshot(mesh, dim):
    out = {}
    for e in mesh.elements():
        nn = e.nnode()
        cen = [sum(e.node_pt(j).x(i) for j in range(nn)) / nn for i in range(dim)]
        key = ",".join("%.9f" % v for v in cen)
        vals = []
        for k in range(e.ninternal_data()):
            d = e.internal_data_pt(k)
            vals += [d.value(l) for l in range(d.nvalue())]
        out[key] = vals
    return out


def _run(kind, outdir):
    dim = _MESHES[kind][1]
    with _Problem(kind) as problem:
        problem.set_output_directory(os.path.join(outdir, "out_" + kind))
        problem.max_refinement_level = 4
        problem.quiet()
        problem.initialise()
        mesh = problem.get_mesh("domain")
        res = {"initial": _snapshot(mesh, dim)}
        problem.refine_uniformly()
        res["refined"] = _snapshot(mesh, dim)
        problem.unrefine_uniformly()
        res["unrefined"] = _snapshot(mesh, dim)
        return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--tag", default="run")
    args, _ = parser.parse_known_args()
    for kind in args.kinds.split(","):
        payload = {"kind": kind, "rank": get_mpi_rank()}
        try:
            payload.update(_run(kind, args.outdir))
        except Exception as e:
            payload["error"] = repr(e)
            payload["traceback"] = traceback.format_exc()
        path = os.path.join(args.outdir, "result_%s_%s_%d.json" % (args.tag, kind, payload["rank"]))
        with open(path, "w") as f:
            json.dump(payload, f)
        print("PYOOMPH_MPI_RESULT " + path, flush=True)


if __name__ == "__main__":
    main()
