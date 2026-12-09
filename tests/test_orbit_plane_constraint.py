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

# The Poincare-plane T-constraint of PeriodicOrbitHandler (T_constraint="plane").
#
# The constraint row is shared by every element and oomph sums the element contributions, so its
# constant -d_plane has to be divided by the element count. It was not, which made the constraint
# n0.x(0) = n_element*d_plane, and under distribution a rank-dependent one. Commit d551cca3 fixed it
# at every live call site, but nothing tested it -- and nothing could have caught the bug either: every
# existing orbit test either has a single element (an ODE) or an orbit centred on the origin, and in
# both cases n_element*d_plane == d_plane (in the second because d_plane = n0.x0 ~ 0, n0 being the
# orbit's velocity at x0).
#
# So this case has both: an 8-element mesh, and the exact limit cycle of the shifted normal form,
# centred at X=1, entered at the top of the circle so that n0 points along -X and d_plane ~ CENTRE.
# The old code asked for X(0) = 8, which no point on the orbit reaches.
#
# WHAT EACH ASSERTION IS FOR:
#
#   - n0.u(0) == d_plane, i.e. X(0) == CENTRE: the constraint itself, in every sampling mode (each has
#     its own assembly routine, and the fix touched all of them).
#   - The radius and the period against the exact sqrt(MU) and 2*pi: that the constrained solution is
#     the orbit and not just a point on the plane. Tight for collocation; the low-order modes get a
#     tolerance from their measured discretisation error at NT=30.
#   - MPI, replicated and --distribute at 3 ranks: every rank reproduces the serial solution. That is
#     what n_element being the GLOBAL non-halo count (and d_plane an allreduced sum) is for.
#
# One Problem per process (tests/test_multiple_problems.py), so each case runs the worker in a
# subprocess.

import json
import os
import shutil
import subprocess
import sys

import numpy
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKER = os.path.join(_HERE, "orbit_plane_worker.py")
_MODES = ["collocation", "bspline", "central", "BDF2", "floquet"]
_CENTRE = 1.0
_RADIUS = numpy.sqrt(0.1)
# Discretisation error of each mode at NT=30 (measured: radius, period), with a margin of ~3x.
_TOL = {"collocation": (3e-5, 1e-5), "bspline": (8e-3, 1e-4), "central": (1e-5, 0.15),
        "BDF2": (1.2e-2, 0.3), "floquet": (6e-3, 7e-2)}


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


def _run(tmpdir, mode, nproc=1, distribute=False, timeout=900):
    os.makedirs(str(tmpdir), exist_ok=True)
    cmd = [sys.executable, _WORKER, "--outdir", str(tmpdir), "--mode", mode]
    if nproc > 1:
        cmd = ["mpirun", "-n", str(nproc)] + cmd
    if distribute:
        cmd.append("--distribute")
    env = dict(os.environ)
    # Own TMPDIR for the nested mpirun; see tests/test_mpi_bifurcation_tracking.py for why.
    ompi_tmp = os.path.join(str(tmpdir), "_ompi_session")
    os.makedirs(ompi_tmp, exist_ok=True)
    env["TMPDIR"] = ompi_tmp
    out = subprocess.run(cmd, cwd=str(tmpdir), capture_output=True, text=True, timeout=timeout, env=env)
    results = []
    for rank in range(nproc):
        path = os.path.join(str(tmpdir), "result_rank%d.json" % rank)
        assert os.path.exists(path), out.stdout[-4000:] + out.stderr[-4000:]
        with open(path) as f:
            res = json.load(f)
        assert "error" not in res, res.get("traceback", res.get("error"))
        results.append(res)
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-4000:]
    return results


@pytest.fixture(scope="module")
def serial(tmp_path_factory):
    base = tmp_path_factory.mktemp("orbit_plane")
    return {m: _run(base / m, m)[0] for m in _MODES}


@pytest.mark.parametrize("mode", _MODES)
def test_plane_constraint_holds(serial, mode):
    res = serial[mode]
    # The case only tests anything if the plane is far from the origin and the mesh has many elements.
    assert res["N"] > 1 and abs(res["d_plane"]) > 1
    assert abs(res["n0_dot_u0"] - res["d_plane"]) < 1e-10 * abs(res["d_plane"])
    assert abs(res["X0"] - _CENTRE) < 1e-10


@pytest.mark.parametrize("mode", _MODES)
def test_constrained_solution_is_the_orbit(serial, mode):
    res = serial[mode]
    tol_r, tol_T = _TOL[mode]
    assert numpy.max(numpy.abs(numpy.array(res["radii"]) - _RADIUS)) < tol_r, res["radii"]
    assert abs(res["T"] - 2 * numpy.pi) < tol_T, res["T"]


@pytest.mark.slow
@pytest.mark.skipif(_mpi_reason() is not None, reason=str(_mpi_reason()))
@pytest.mark.parametrize("distribute", [False, True], ids=["replicated", "distributed"])
@pytest.mark.parametrize("mode", _MODES)
def test_mpi_matches_serial(serial, tmp_path, mode, distribute):
    ref = serial[mode]
    for res in _run(tmp_path, mode, nproc=3, distribute=distribute):
        assert res["distributed"] == distribute
        for key in ("n0_dot_u0", "X0", "Y0", "T"):
            assert abs(res[key] - ref[key]) < 1e-9 * max(1.0, abs(ref[key])), (key, res[key], ref[key])
        assert numpy.allclose(res["radii"], ref["radii"], rtol=1e-9, atol=1e-12)
