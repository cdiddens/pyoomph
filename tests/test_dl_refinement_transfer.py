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


# Discontinuous element data (DL and D0 fields) must survive a refinement and a coarsening on every
# element shape, serially and under both MPI modes.
#
# Before this was fixed a DL field came back from refine_uniformly() with relative L2 error 0.31 on
# triangles (further_build() read the four sons of a triangle as the quadrants of a quad) and exactly
# 1.0 - the field zero - on tets, wedges, pyramids and every mixed 3d layout, bricks of a mixed forest
# included: their build() never called further_build() at all, so DL, D0 and DG data were simply left
# at zero, and neither were the son's root stamp and size set. The split now goes through the affine
# son -> father map (exact for a DL field, since both DL bases and the map are affine), the merge
# through an L2 projection over the sons, and D0 through the son's volume fraction.

import json
import os
import shutil
import subprocess
import sys

import pytest

from pyoomph import *
from pyoomph.expressions import *
from pyoomph.meshes.simplemeshes import RectangularQuadMesh, LineMesh

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from box_mesh_3d import MixedBoxMesh3D  # noqa: E402


class _Fields(Equations):
    """A DL and a D0 field with trivial equations, so the initial condition is all that sets them."""

    def __init__(self, order="C1"):
        super().__init__()
        self.order = order

    def define_fields(self):
        self.define_scalar_field("c", "DL")
        self.define_scalar_field("p", "D0")
        if self.order == "C2":  # makes the elements the quadratic ones of their family
            self.define_scalar_field("w", "C2")

    def define_residuals(self):
        for n in ("c", "p") + (("w",) if self.order == "C2" else ()):
            f, ft = var_and_test(n)
            self.add_weak(f, ft)


class _RefineProblem(Problem):
    def __init__(self, mesh, dim, order, nonlinear):
        super().__init__()
        self.m, self.dim, self.order, self.nonlinear = mesh, dim, order, nonlinear

    def define_problem(self):
        self.add_mesh(self.m)
        x = var("coordinate")
        if self.nonlinear:
            g = 0.3 + 1.7 * x[0] ** 2
            if self.dim > 1:
                g += -0.9 * x[0] * x[1]
            if self.dim > 2:
                g += 0.6 * x[2] ** 2
        else:
            g = 0.3 + 1.7 * x[0]
            if self.dim > 1:
                g += -0.9 * x[1]
            if self.dim > 2:
                g += 0.6 * x[2]
        eqs = _Fields(self.order) + InitialCondition(c=g, p=g)
        eqs += IntegralObservables(err=(var("c") - g) ** 2, gnorm=g ** 2, cint=var("c"), pint=var("p"))
        eqs += RefineToLevel(0)
        self.add_equations(eqs @ "domain")


_CASES = {
    "line": (lambda: LineMesh(N=4), 1),
    "quad": (lambda: RectangularQuadMesh(N=3), 2),
    "tri": (lambda: RectangularQuadMesh(N=3, split_in_tris="alternate_left"), 2),
}
for _kind in ("hex", "tet", "wedge", "pyr", "hex_pyr_wedge", "all_four"):
    _CASES[_kind] = ((lambda k=_kind: MixedBoxMesh3D(kind=k, N=2)), 3)


def _observe(p):
    m = p.get_mesh("domain")
    err, gnorm, cint, pint = (float(m.evaluate_observable(k)) for k in ("err", "gnorm", "cint", "pint"))
    return abs(err / gnorm) ** 0.5, cint, pint


def _problem(tmp_path, case, order, nonlinear):
    mk, dim = _CASES[case]
    p = _RefineProblem(mk(), dim, order, nonlinear)
    p.set_output_directory(str(tmp_path))
    p.quiet()
    p.max_refinement_level = 3
    p.initialise()
    return p


@pytest.mark.parametrize("order", ["C1", "C2"])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_linear_DL_field_survives_refinement_and_coarsening(tmp_path, case, order):
    """DL represents a linear field exactly, so neither a split nor a merge may change it."""
    p = _problem(tmp_path, case, order, nonlinear=False)
    steps = [("initial", _observe(p)[0])]
    p.refine_uniformly()
    steps.append(("refined", _observe(p)[0]))
    p.refine_uniformly()
    steps.append(("refined twice", _observe(p)[0]))
    p.unrefine_uniformly()
    steps.append(("unrefined", _observe(p)[0]))
    for what, rel in steps:
        assert rel < 1e-7, "%s %s: the linear DL field is off by %.3e (relative L2) %s" % (case, order, rel, what)


@pytest.mark.parametrize("case", sorted(_CASES))
def test_refine_then_coarsen_conserves_and_returns_the_field(tmp_path, case):
    """A nonlinear field: the split copies it (both integrals unchanged), the merge is the L2 projection,
    which returns the father's own field and conserves the integral; D0 is a volume-weighted mean."""
    p = _problem(tmp_path, case, "C1", nonlinear=True)
    e0, c0, p0 = _observe(p)
    p.refine_uniformly()
    e1, c1, p1 = _observe(p)
    p.unrefine_uniformly()
    e2, c2, p2 = _observe(p)
    scale = max(abs(c0), abs(p0), 1.0)
    for what, c, pi in (("refining", c1, p1), ("coarsening", c2, p2)):
        assert abs(c - c0) < 1e-12 * scale, "%s: %s changed the DL integral by %.3e" % (case, what, c - c0)
        assert abs(pi - p0) < 1e-12 * scale, "%s: %s changed the D0 integral by %.3e" % (case, what, pi - p0)
    assert abs(e2 - e0) < 1e-10, "%s: refine + unrefine does not return the DL field (%.6e vs %.6e)" % (case, e2, e0)


# --- MPI: replicated and --distribute against the serial run ------------------------------------------

_WORKER = os.path.join(_HERE, "mpi_dl_refinement_worker.py")
_MPI_KINDS = ["quad", "tri", "tet", "wedge", "pyr", "all_four"]


def _mpi_reason():
    if shutil.which("mpirun") is None:
        return "mpirun not found"
    try:
        from pyoomph.generic.mpi import has_mpi
        if not has_mpi():
            return "pyoomph was built without MPI"
    except Exception as e:
        return "MPI unavailable: " + str(e)
    return None


def _launch(tmpdir, tag, nproc=None, distribute=False, timeout=1800):
    cmd = [] if nproc is None else ["mpirun", "-n", str(nproc)]
    cmd += [sys.executable, _WORKER, "--kinds", ",".join(_MPI_KINDS), "--outdir", str(tmpdir), "--tag", tag]
    if distribute:
        cmd.append("--distribute")
    # A nested mpirun collides with this process's own Open MPI session directory (pyoomph's import
    # called MPI_Init); give it its own.
    env = dict(os.environ)
    ompi_tmp = os.path.join(str(tmpdir), "_ompi_session_" + tag)
    os.makedirs(ompi_tmp, exist_ok=True)
    env["TMPDIR"] = ompi_tmp
    proc = subprocess.run(cmd, cwd=_HERE, capture_output=True, text=True, timeout=timeout, env=env)
    results = {}
    for line in proc.stdout.splitlines():
        if line.startswith("PYOOMPH_MPI_RESULT "):
            with open(line[len("PYOOMPH_MPI_RESULT "):].strip()) as f:
                payload = json.load(f)
            results.setdefault(payload["kind"], []).append(payload)
    if not results:
        raise AssertionError("no results from %s (exit %d)\n--- stdout tail ---\n%s\n--- stderr tail ---\n%s"
                             % (" ".join(cmd), proc.returncode, proc.stdout[-3000:], proc.stderr[-3000:]))
    for kind, per_rank in results.items():
        assert len(per_rank) == (nproc or 1), "%s reported from %d ranks" % (kind, len(per_rank))
        for r in per_rank:
            assert "error" not in r, "%s failed on rank %d (%s): %s\n%s" % (kind, r["rank"], tag, r["error"], r.get("traceback", ""))
    return results


@pytest.fixture(scope="module")
def _serial_reference(tmp_path_factory):
    d = tmp_path_factory.mktemp("dl_refine_serial")
    return {k: v[0] for k, v in _launch(d, "serial").items()}


@pytest.mark.slow
@pytest.mark.skipif(_mpi_reason() is not None, reason=str(_mpi_reason()))
@pytest.mark.parametrize("distribute", [False, True], ids=["replicated", "distributed"])
@pytest.mark.parametrize("nproc", [2, 3])
def test_mpi_transfer_matches_serial(tmp_path, _serial_reference, nproc, distribute):
    """Every element a rank holds, halo copies included, carries exactly the serial coefficients - after a
    refinement and an unrefinement done on the already distributed mesh - and the ranks agree."""
    tag = ("dist" if distribute else "rep") + str(nproc)
    results = _launch(tmp_path, tag, nproc, distribute)
    for kind in _MPI_KINDS:
        ref = _serial_reference[kind]
        for stage in ("initial", "refined", "unrefined"):
            held, seen = set(), {}
            for r in results[kind]:
                for key, vals in r[stage].items():
                    assert key in ref[stage], "%s %s %s: rank %d holds an element serial does not have (%s)" % (
                        tag, kind, stage, r["rank"], key)
                    dev = max(abs(a - b) for a, b in zip(vals, ref[stage][key]))
                    assert dev < 1e-12, "%s %s %s: an element differs from serial by %.3e" % (tag, kind, stage, dev)
                    if key in seen:
                        dev = max(abs(a - b) for a, b in zip(vals, seen[key]))
                        assert dev < 1e-14, "%s %s %s: two ranks disagree about an element by %.3e" % (tag, kind, stage, dev)
                    seen[key] = vals
                    held.add(key)
            assert held == set(ref[stage]), "%s %s %s: the ranks together hold %d of %d elements" % (
                tag, kind, stage, len(held), len(ref[stage]))
