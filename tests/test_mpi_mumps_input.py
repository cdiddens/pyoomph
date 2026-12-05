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

# How the native MUMPS backend ("mumps") hands the matrix to MUMPS under mpirun.
#
# MUMPS applies ICNTL(6) - the maximum-transversal permutation and scaling that a saddle-point
# system's zero diagonal needs - only to a CENTRALIZED matrix (ICNTL(18)=0). For distributed input
# (ICNTL(18)=3) it silently uses none. On wedge_stick_slip.py with 4 ranks that meant ~7600 delayed
# pivots, workspace failures and 0.33 s per factorisation, against none, none and 0.043 s centralized.
# So the backend now gathers the matrix on rank 0 by default (centralize_matrix_under_mpi) while all
# ranks still take part in the factorisation. Checked here: both input modes give the serial
# solution, on every rank, with and without --distribute, and MUMPS reports which ICNTL(6) it used.
#
# petsc_mumps cannot centralize the matrix under MPI (PETSc does that only on one process), so it
# gathers the system onto rank 0 and factorises it there instead - automatically once a distributed
# factorisation delays more than a fraction of its pivots, or always/never on request. Checked for
# all three, including the switch from distributed to gathered in the middle of a Newton solve.

import json
import os
import shutil
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKER = os.path.join(_HERE, "mpi_mumps_input_worker.py")


def _have_petsc_mumps():
    try:
        from petsc4py import PETSc
        import pyoomph.solvers.petsc  # noqa: F401
        return bool(PETSc.Sys.hasExternalPackage("mumps"))
    except Exception:  # noqa: BLE001
        return False


def _skip_reason():
    if shutil.which("mpirun") is None:
        return "mpirun not found"
    try:
        from pyoomph.generic.mpi import has_mpi
        if not has_mpi():
            return "pyoomph was built without MPI"
    except Exception as e:  # noqa: BLE001
        return "MPI unavailable: " + str(e)
    try:
        import pyoomph.solvers.mumps  # noqa: F401
        import pyoomph_mumps  # noqa: F401
    except Exception:  # noqa: BLE001
        return "needs the pyoomph_mumps package"
    return None


_SKIP_REASON = _skip_reason()
pytestmark = [pytest.mark.skipif(_SKIP_REASON is not None, reason=str(_SKIP_REASON)),
              pytest.mark.slow]


def _results(proc):
    out = []
    for line in proc.stdout.splitlines():
        if "PYOOMPH_MPI_RESULT " in line:
            out.append(json.loads(line.split("PYOOMPH_MPI_RESULT ", 1)[1]))
    return out


def _run(tmpdir, extra, nproc=None, timeout=300):
    cmd = (["mpirun", "-n", str(nproc)] if nproc else []) + [sys.executable, _WORKER] + extra
    env = dict(os.environ)
    if nproc:
        # Importing pyoomph calls MPI_Init, so this pytest process already owns an Open MPI session
        # directory under TMPDIR; a nested mpirun collides with it (see test_mpi_serial_linear_solvers).
        ompi_tmp = os.path.join(str(tmpdir), "_ompi_session")
        os.makedirs(ompi_tmp, exist_ok=True)
        env["TMPDIR"] = ompi_tmp
    try:
        return subprocess.run(cmd, cwd=_HERE, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        raise AssertionError("the run did not finish within %d s (%s):\n%s"
                             % (timeout, " ".join(extra), (e.stdout or "")[-3000:]))


@pytest.fixture(scope="module")
def serial_reference(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("serial")
    proc = _run(tmp, ["--outdir", str(tmp / "out")])
    res = _results(proc)
    assert len(res) == 1 and "error" not in res[0], \
        "the serial reference failed:\n%s\n%s" % (proc.stdout[-2000:], proc.stderr[-2000:])
    # Serially the matrix is centralized anyway, so the default ICNTL(6)=5 must be in effect.
    assert res[0]["sym"] == 0 and res[0]["icntl6_used"] == 5
    return res[0]


@pytest.mark.parametrize("centralize", [True, False], ids=["centralized", "distributed"])
@pytest.mark.parametrize("nproc", [2, 3])
@pytest.mark.parametrize("distribute", [False, True], ids=["replicated", "distribute"])
def test_mumps_input_mode_matches_serial(tmp_path, serial_reference, centralize, nproc, distribute):
    ref = serial_reference
    extra = ["--outdir", str(tmp_path / "out"), "--centralize", "1" if centralize else "0",
             "--mpi-output=all"] + (["--distribute"] if distribute else [])
    proc = _run(tmp_path, extra, nproc=nproc)
    res = _results(proc)
    assert proc.returncode == 0, "the run failed:\n%s\n%s" % (proc.stdout[-3000:], proc.stderr[-2000:])
    assert len(res) == nproc, "expected one result per rank, got %d:\n%s" % (len(res), proc.stdout[-2000:])
    for r in res:
        assert "error" not in r, "rank %d failed: %s" % (r["rank"], r.get("error"))
        assert r["finite"] and r["len_dofs"] == ref["ndof"]
        assert r["l2"] == pytest.approx(ref["l2"], rel=1e-9)
        assert r["maxres"] < 1e-7
        # The point of the setting: MUMPS's own report of the ICNTL(6) it applied.
        assert r["icntl6_used"] == (5 if centralize else 0)
    assert len({r["l2"] for r in res}) == 1, "the ranks disagree: %s" % [r["l2"] for r in res]
    noted = "ignores ICNTL(6)" in proc.stdout
    assert noted == (not centralize), "the distributed-input note was %s" % ("missing" if not noted else "printed")


@pytest.mark.skipif(not _have_petsc_mumps(), reason="needs petsc4py with MUMPS")
@pytest.mark.parametrize("gather", ["auto", "always", "never", "trip"])
@pytest.mark.parametrize("distribute", [False, True], ids=["replicated", "distribute"])
def test_petsc_mumps_gather_matches_serial(tmp_path, serial_reference, gather, distribute):
    ref = serial_reference  # the same cavity, solved serially; the solution does not depend on the backend
    extra = ["--outdir", str(tmp_path / "out"), "--solver", "petsc_mumps", "--gather", gather,
             "--mpi-output=all"] + (["--distribute"] if distribute else [])
    nproc = 2
    proc = _run(tmp_path, extra, nproc=nproc)
    res = _results(proc)
    assert proc.returncode == 0, "the run failed:\n%s\n%s" % (proc.stdout[-3000:], proc.stderr[-2000:])
    assert len(res) == nproc, "expected one result per rank, got %d:\n%s" % (len(res), proc.stdout[-2000:])
    expect_gathered = gather in ("always", "trip")   # the cavity delays no pivots, so "auto" stays distributed
    for r in res:
        assert "error" not in r, "rank %d failed: %s" % (r["rank"], r.get("error"))
        assert r["finite"] and r["len_dofs"] == ref["ndof"]
        assert r["l2"] == pytest.approx(ref["l2"], rel=1e-9)
        assert r["maxres"] < 1e-7
        assert r["gathered"] == expect_gathered
    assert len({r["l2"] for r in res}) == 1, "the ranks disagree: %s" % [r["l2"] for r in res]
    noted = "petsc_mumps now gathers" in proc.stdout
    assert noted == expect_gathered
