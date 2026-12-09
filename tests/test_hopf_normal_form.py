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

# The Hopf normal form, NormalFormCalculator.get_normal_form_hopf: dz/dt = (i*omega + a*dp) z + b z|z|^2.
#
# It was translated from BifurcationKit and came out wrong in three places, each by a different
# factor, so its ratio to the independently computed first Lyapunov coefficient wandered from case to
# case (2 on a cubic-only system, 0.92 and 0.67 on the Brusselator) and could not be fixed by any
# single factor:
#
#   - b's B(q,h11) term was a quarter of what it should be (a 2 missing in psi110 and one in bv1);
#   - b's cubic term was half (R3 divided by 12, not 6);
#   - a's second term had the wrong sign (Hpair contracts the Hessian of the RESIDUAL, which is -F;
#     in b that sign enters twice and cancels, in a it enters once) -- giving Re(a) = -1.5 on the
#     Brusselator instead of 1/2, and with it the orbit on the wrong side of the Hopf.
#
# The perturbation predictor divided by 2*Re(b) where the textbook has Re(b), which cancelled the
# halved cubic term exactly on a cubic-only system -- the one case anyone had checked the radius on.
#
# WHAT EACH ASSERTION IS FOR (every reference is independent of get_normal_form_hopf):
#
#   - Re(a) is dRe(lambda)/dp: exactly 1/m on the normal form and on the planar system (the base
#     state does not move there, so only the first term of a contributes), exactly 1/2 on the
#     Brusselator, where the base state DOES move with B -- the case that pins the sign.
#   - Re(b) on the planar system with every quadratic coefficient non-zero, against the closed-form
#     Guckenheimer & Holmes coefficient: Re(b) = 2*a_GH for a unit-norm eigenvector. The Brusselator
#     cannot do this job: its two quadratic terms come out equal and opposite.
#   - Re(b) against get_hopf_lyapunov_coefficient's ga*omega0 (Kuznetsov's real-form algorithm, its
#     own test in tests/test_hopf_lyapunov.py), on every case.
#   - The predicted orbit radius against the exact sqrt(-dp/sigma) on the normal form, for two
#     masses: the end-to-end promise, and the place the old compensating factor lived.
#   - MPI, replicated and --distribute: the PDE version of the planar case reproduces serial.
#
# One Problem per process (tests/test_multiple_problems.py), so every case runs the worker in its own
# subprocess.

import json
import os
import shutil
import subprocess
import sys

import numpy
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKER = os.path.join(_HERE, "hopf_normal_form_worker.py")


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


def _run(tmpdir, *args, nproc=1, timeout=900):
    os.makedirs(str(tmpdir), exist_ok=True)
    cmd = [sys.executable, _WORKER, "--outdir", str(tmpdir)] + list(args)
    if nproc > 1:
        cmd = ["mpirun", "-n", str(nproc)] + cmd
    env = dict(os.environ)
    # Own TMPDIR for the nested mpirun; see tests/test_mpi_bifurcation_tracking.py for why.
    ompi_tmp = os.path.join(str(tmpdir), "_ompi_session")
    os.makedirs(ompi_tmp, exist_ok=True)
    env["TMPDIR"] = ompi_tmp
    out = subprocess.run(cmd, cwd=str(tmpdir), capture_output=True, text=True, timeout=timeout, env=env)
    lines = [l for l in out.stdout.splitlines() if l.startswith("PYOOMPH_HOPF_NF_RESULT ")]
    assert len(lines) >= 1, out.stdout[-4000:] + out.stderr[-4000:]
    res = json.loads(lines[0][len("PYOOMPH_HOPF_NF_RESULT "):])
    assert "error" not in res, res.get("traceback", res.get("error"))
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-4000:]
    return res


@pytest.mark.parametrize("m", [1.0, 2.0])
def test_normal_form(tmp_path, m):
    r = _run(tmp_path, "--case", "normal_form", "--mass", str(m))
    assert abs(r["omega"] - 1.0 / m) < 1e-10
    assert abs(r["a_re"] - 1.0 / m) < 1e-10 and abs(r["a_im"]) < 1e-10
    # Re(c1) = 2*sigma/m for a unit-norm eigenvector (sigma = -1), and the independent coefficient.
    assert abs(r["b_re"] - (-2.0 / m)) < 1e-8
    assert abs(r["b_re"] - r["ga_omega0"]) < 1e-8
    # Supercritical with a > 0: the orbit is born for dp > 0, at the exact radius sqrt(-dp/sigma).
    assert r["psign"] == 1
    assert abs(r["pred_radius_mean"] - numpy.sqrt(r["dp"])) < 1e-10
    assert r["pred_radius_ptp"] < 1e-12


def test_planar_against_guckenheimer_holmes(tmp_path):
    r = _run(tmp_path, "--case", "planar")
    assert abs(r["a_re"] - 1.0) < 1e-10
    assert abs(r["b_re"] - 2 * r["gh_a"]) < 1e-8 * abs(r["gh_a"])
    assert abs(r["b_re"] - r["ga_omega0"]) < 1e-8 * abs(r["gh_a"])


@pytest.mark.parametrize("A", [1.0, 1.5, 2.0])
def test_brusselator(tmp_path, A):
    r = _run(tmp_path, "--case", "brusselator", "--bruss-a", str(A))
    assert abs(r["omega"] - A) < 1e-8
    # The base state (A, B/A) moves with B, so both terms of a contribute; tr(J) = B - 1 - A^2.
    assert abs(r["a_re"] - 0.5) < 1e-8, r["a_re"]
    assert abs(r["a_im"]) < 1e-8
    assert r["psign"] == 1
    assert abs(r["b_re"] - r["ga_omega0"]) < 1e-8, (r["b_re"], r["ga_omega0"])


@pytest.mark.slow
@pytest.mark.skipif(_mpi_reason() is not None, reason=str(_mpi_reason()))
def test_mpi_matches_serial(tmp_path):
    serial = _run(tmp_path / "serial", "--case", "planar_pde")
    # Unit-norm eigenvector spread over the uniform mode of 41 nodes: b is the planar one over 41.
    assert abs(serial["b_re"] - 2 * serial["gh_a"] / 41) < 1e-8
    assert abs(serial["a_re"] - 1.0) < 1e-10
    for distribute in (False, True):
        args = ["--case", "planar_pde"] + (["--distribute"] if distribute else [])
        r = _run(tmp_path / ("dist" if distribute else "repl"), *args, nproc=3)
        assert r["nproc"] == 3 and r["distributed"] == distribute
        for key in ("a_re", "b_re", "b_im", "omega", "pred_radius_mean"):
            assert abs(r[key] - serial[key]) < 1e-9 * max(1.0, abs(serial[key])), (distribute, key, r[key], serial[key])
