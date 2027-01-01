#  @file
#  @author Christian Diddens
#  @author Duarte Rocha
#  @author Maxim de Wildt
#
#  @section LICENSE
#
#  pyoomph - a multi-physics finite element framework based on oomph-lib and GiNaC
#  Copyright (C) 2021-2027  Christian Diddens, Duarte Rocha & Maxim de Wildt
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

# State files of meshes refined far past 15 levels.
#
# A refinement path used to be packed into ONE integer, 4 bits per level: 15 levels in an int64, and 7
# where a C++ long is 32 bit (Windows). Deeper meshes overflowed - silently colliding keys, or a stack
# overflow in get_all_refinement_signatures - and a depth check refused to refine past 15 levels at all,
# while simulations are run 20+ levels deep. The path is now kept as digits and packed into as many
# words as needed (15 levels per word), see Mesh::pack_structural_path.
#
# The distributed load also covers the unrefinement before the replay: the worker adapts on
# initialise(), so the mesh the state is loaded into has a different depth on each rank, and the loop
# ending locally deadlocked the ranks.

import json
import os
import shutil
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKER = os.path.join(_HERE, "mpi_deep_refinement_worker.py")
_FINGERPRINT_RTOL = 1e-10


def _serial(mode, fname, levels, outdir, resave_to=None):
    sys.path.insert(0, _HERE)
    try:
        import mpi_deep_refinement_worker
        return mpi_deep_refinement_worker.run_case(mode, fname, levels, outdir, resave_to)
    finally:
        sys.path.remove(_HERE)


@pytest.mark.parametrize("levels", [22, 30])
def test_deep_refinement_round_trip(tmp_path, levels):
    fname = str(tmp_path / "deep.dump")
    resaved = str(tmp_path / "resaved.dump")
    saved = _serial("save", fname, levels, str(tmp_path / "w"))
    assert saved["depth"] == levels, "the corner was not refined to full depth, so this proves little"
    loaded = _serial("load", fname, levels, str(tmp_path / "r"), resave_to=resaved)
    assert loaded["depth"] == levels
    assert loaded["fingerprint"] == saved["fingerprint"]
    with open(fname, "rb") as a, open(resaved, "rb") as b:
        assert a.read() == b.read(), "writing the loaded state back does not reproduce the file"


def _mpi_reason():
    if shutil.which("mpirun") is None:
        return "mpirun not found"
    try:
        from pyoomph.generic.mpi import has_mpi, have_pymetis
        if not has_mpi():
            return "pyoomph was built without MPI"
        if not have_pymetis():
            return "PyMetis is not installed, so the mesh cannot be partitioned"
    except Exception as e:
        return "MPI unavailable: " + str(e)
    return None


def _mpirun(nproc, tmpdir, mode, fname, levels, resave_to=None, timeout=900):
    cmd = ["mpirun", "-n", str(nproc), sys.executable, _WORKER, mode, fname, str(levels),
           os.path.join(str(tmpdir), "out%d_%s" % (nproc, mode)), "--distribute"]
    if resave_to is not None:
        cmd += ["--resave-to", resave_to]
    # A nested mpirun collides with the Open MPI session of this (singleton MPI) pytest process.
    env = dict(os.environ)
    env["TMPDIR"] = os.path.join(str(tmpdir), "_ompi_session")
    os.makedirs(env["TMPDIR"], exist_ok=True)
    try:
        proc = subprocess.run(cmd, cwd=_HERE, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        raise AssertionError("mpirun did not finish within %d s -- suspect a deadlock (nproc=%d mode=%s)\n%s"
                             % (timeout, nproc, mode, (e.stdout or "")[-3000:]))
    per_rank = [json.loads(line[len("PYOOMPH_MPI_RESULT "):]) for line in proc.stdout.splitlines()
                if line.startswith("PYOOMPH_MPI_RESULT ")]
    assert len(per_rank) == nproc, "results from %d of %d ranks (exit %d)\n%s\n%s" % (
        len(per_rank), nproc, proc.returncode, proc.stdout[-3000:], proc.stderr[-3000:])
    for r in per_rank:
        assert "error" not in r, "failed on rank %d: %s\n%s" % (r["rank"], r["error"], r.get("traceback", ""))
    return sorted(per_rank, key=lambda r: r["rank"])


_MPI_SKIP = _mpi_reason()


@pytest.mark.slow
@pytest.mark.skipif(_MPI_SKIP is not None, reason=str(_MPI_SKIP))
def test_deep_refinement_serial_file_on_distributed_runs(tmp_path):
    levels = 22
    fname = str(tmp_path / "serial.dump")
    saved = _serial("save", fname, levels, str(tmp_path / "w"))
    resaved = {}
    for nproc in (3, 4):
        out = str(tmp_path / ("resaved%d.dump" % nproc))
        loaded = _mpirun(nproc, tmp_path, "load", fname, levels, resave_to=out)[0]
        assert loaded["depth"] == levels
        assert loaded["fingerprint"][1] == saved["fingerprint"][1]
        assert loaded["fingerprint"][0] == pytest.approx(saved["fingerprint"][0], rel=_FINGERPRINT_RTOL)
        with open(out, "rb") as f:
            resaved[nproc] = f.read()
    with open(fname, "rb") as f:
        original = f.read()
    assert resaved[3] == original, "the file written back on 3 ranks differs from the serial one"
    assert resaved[4] == original, "the file written back on 4 ranks differs from the serial one"


@pytest.mark.slow
@pytest.mark.skipif(_MPI_SKIP is not None, reason=str(_MPI_SKIP))
def test_deep_refinement_distributed_file_read_serially(tmp_path):
    levels = 22
    fname = str(tmp_path / "dist.dump")
    saved = _mpirun(4, tmp_path, "save", fname, levels)[0]
    assert saved["depth"] == levels
    loaded = _serial("load", fname, levels, str(tmp_path / "r"))
    assert loaded["fingerprint"][1] == saved["fingerprint"][1]
    assert loaded["fingerprint"][0] == pytest.approx(saved["fingerprint"][0], rel=_FINGERPRINT_RTOL)
