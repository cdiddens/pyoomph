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

# Problem.load_balance() on a distributed problem.
#
# It was broken everywhere, and nothing noticed. oomph-lib's Problem::load_balance() deletes the meshes
# and calls the virtual build_mesh(), whose pyoomph override dispatches to Problem._build_mesh in Python;
# fc330c45 removed that as having "no callers", so every load_balance() died in the C++ base class. The
# flag-driven path (call_load_balance_in_initial_adaption) calls the same method, but its only test
# (test_mpi_curved_boundaries) starts from a field the initial adaption does not refine, so it breaks
# out of the loop before ever balancing. Bringing _build_mesh back exposed five more defects, each of
# which one case below exists for:
#
#   - the interface meshes had no bulk mesh to rebuild from ("bulkmesh was not set"): the flux case;
#   - oomph walked the refinement tree of the ODE element, which has none (segfault), and the kept ODE
#     mesh carried the first distribution's halo lists into the second, so the old owner sent its
#     unnumbered halo copy's equation number to the new one and the ODE's dof vanished (pinned) --
#     silently: the run finishes, the ODE just stops evolving. The ODE-only case, which is the one
#     where nothing else numbers that value;
#   - the meshes were rebuilt unrefined, while coupled domains are distributed at their common initial
#     level (segfault on the receiving side), and without their refinement directives, so the next
#     adapt undid what RefineToLevel had asked for (214 dofs -> 81): the two-domain cases.
#
# Every case compares against the same run WITHOUT load balancing (serial for the single domain). That
# is the right reference: load balancing only moves elements between processes, it must not change a
# single number. The refinement concentrates around a peak in one corner, so the first partition is
# genuinely unbalanced and the elements really move.

import json
import os
import shutil
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_WORKER = os.path.join(_HERE, "load_balance_worker.py")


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


_SKIP_MPI = pytest.mark.skipif(_mpi_reason() is not None, reason=str(_mpi_reason()))


def _run(tmpdir, *args, nproc=1, distribute=False, timeout=1500):
    os.makedirs(str(tmpdir), exist_ok=True)
    cmd = [sys.executable, _WORKER, "--outdir", str(tmpdir)] + [str(a) for a in args]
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


def _close(a, b, rel=1e-11):
    return abs(a - b) <= rel * max(1.0, abs(b))


# (flux, ode): every combination, because each one fails differently without the fixes.
_PEAK = {"flux_ode": (1, 1), "ode_only": (0, 1), "flux_only": (1, 0), "bare": (0, 0)}


@pytest.fixture(scope="module")
def serial_peak(tmp_path_factory):
    base = tmp_path_factory.mktemp("lb_serial")
    return {name: _run(base / name, "--case", "peak", "--flux", f, "--ode", o)[0]
            for name, (f, o) in _PEAK.items()}


def test_serial_is_a_no_op(tmp_path, serial_peak):
    """Nothing to balance on one process: load_balance() returns and changes nothing."""
    r = _run(tmp_path, "--case", "peak", "--mode", "hand")[0]
    assert r["owned_after"] == r["owned_mid"] and r["ndof_after"] == r["ndof_mid"]
    for key in ("ndof", "intu", "intu2", "y"):
        assert r[key] == serial_peak["flux_ode"][key], key


@pytest.mark.slow
@_SKIP_MPI
def test_replicated_is_a_no_op(tmp_path, serial_peak):
    """mpirun without --distribute: every rank holds everything, so there is nothing to move."""
    for r in _run(tmp_path, "--case", "peak", "--mode", "hand", nproc=2):
        assert not r["distributed"]
        assert r["owned_after"] == r["owned_mid"]
        for key in ("ndof", "intu", "intu2", "y"):
            assert _close(r[key], serial_peak["flux_ode"][key]), key


@pytest.mark.slow
@_SKIP_MPI
@pytest.mark.parametrize("nproc", [2, 3])
@pytest.mark.parametrize("name", list(_PEAK))
def test_by_hand_mid_run(tmp_path, serial_peak, name, nproc):
    flux, ode = _PEAK[name]
    ref = serial_peak[name]
    rs = _run(tmp_path, "--case", "peak", "--mode", "hand", "--flux", flux, "--ode", ode,
              nproc=nproc, distribute=True)
    for r in rs:
        assert r["distributed"]
        # Nothing changes but the partition: the dofs before and after, and the end result.
        assert r["ndof_after"] == r["ndof_mid"] == rs[0]["ndof_mid"]
        assert r["ndof"] == ref["ndof"], (r["ndof"], ref["ndof"])
        for key in ("intu", "intu2"):
            assert _close(r[key], ref[key]), (key, r[key], ref[key])
        if ode:
            # The ODE's dof is the one that silently went missing: it would stop at exp(-0.5).
            assert _close(r["y"], ref["y"]), (r["y"], ref["y"])
    mid = [r["owned_mid"] for r in rs]
    after = [r["owned_after"] for r in rs]
    # Elements moved, none were lost or duplicated, and the result is better balanced than before.
    assert sum(after) == sum(mid) and after != mid
    mean = sum(mid) / nproc
    assert max(after) / mean < max(mid) / mean and max(after) / mean < 1.25, (mid, after)


@pytest.mark.slow
@_SKIP_MPI
def test_flag_driven_initial_adaption(tmp_path):
    """call_load_balance_in_initial_adaption, with an initial condition that is actually refined."""
    ref = _run(tmp_path / "ref", "--case", "peak", nproc=2, distribute=True)
    for r, q in zip(_run(tmp_path / "flag", "--case", "peak", "--mode", "flag", nproc=2, distribute=True), ref):
        assert r["ndof"] == q["ndof"]
        for key in ("intu", "intu2", "y"):
            assert _close(r[key], q[key]), (key, r[key], q[key])


# Two domains coupled at an interface, distributed at their common initial level 1 with the rest of
# RefineToLevel applied afterwards: the case that needs the recorded level and the re-registered
# refinement directives. The kinds cover quads, triangles, mixed elements and 3D hexahedra; "ale" moves
# the mesh, so the nodal positions are dofs that have to survive the move too.
_TWO = [("quad", "connect1"), ("tri_left", "ale"), ("mixed", "connect1"), ("box_hex", "connect1")]


@pytest.mark.slow
@_SKIP_MPI
@pytest.mark.parametrize("kind,eq", _TWO, ids=[k + "-" + e for k, e in _TWO])
def test_two_coupled_domains(tmp_path, kind, eq):
    args = ["--case", "two_domain", "--kind", kind, "--eq", eq]
    ref = _run(tmp_path / "ref", *args, nproc=3, distribute=True)
    for r, q in zip(_run(tmp_path / "lb", *args, "--mode", "hand", nproc=3, distribute=True), ref):
        assert r["distributed"]
        assert r["ndof"] == q["ndof"], (r["ndof"], q["ndof"])
        assert r["nonconforming"] == 0 and r["unpaired_elems"] == 0
        assert r["maxuerr"] < 1e-9
        for key in q:
            if key.startswith("obs_"):
                assert _close(r[key], q[key], rel=1e-10), (key, r[key], q[key])


# ---------------------------------------------------------------------------------------------------
# Automatic balancing: run(load_balance=...)
# ---------------------------------------------------------------------------------------------------

def _same_result(r, ref, rel=1e-11):
    assert r["ndof"] == ref["ndof"], (r["ndof"], ref["ndof"])
    for key in ref:
        if key.startswith("obs_") or (key == "y" and ref["y"] is not None):
            assert _close(r[key], ref[key], rel), (key, r[key], ref[key])


@pytest.mark.parametrize("kwargs", [{"every": 0}, {"every": 1.5}, {"every": True}, {"max_imbalance": 1}, {"max_imbalance": 0.5}])
def test_invalid_options(kwargs):
    from pyoomph import LoadBalancing
    with pytest.raises(ValueError):
        LoadBalancing(**kwargs)


def test_argument_of_run():
    from pyoomph import LoadBalancing
    for off in (False, None):
        assert LoadBalancing.from_argument(off) is None
    on = LoadBalancing.from_argument(True)
    assert (on.every, on.max_imbalance) == (10, 1.25)
    for wrong in (1, 1.5, "yes", {"every": 3}):
        with pytest.raises(TypeError):
            LoadBalancing.from_argument(wrong)


def test_auto_serial_is_a_no_op(tmp_path):
    ref = _run(tmp_path / "ref", "--case", "auto")[0]
    r = _run(tmp_path / "lb", "--case", "auto", "--mode", "auto", "--every", 1, "--max_imbalance", 0)[0]
    assert r["num_balances"] == 0 and r["imbalance"] == 1
    _same_result(r, ref, rel=0)


@pytest.fixture(scope="module")
def serial_auto(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("lb_auto_serial"), "--case", "auto")[0]


@pytest.mark.slow
@_SKIP_MPI
def test_auto_replicated_is_a_no_op(tmp_path, serial_auto):
    for r in _run(tmp_path, "--case", "auto", "--mode", "auto", "--every", 1, "--max_imbalance", 0, nproc=2):
        assert r["num_balances"] == 0 and r["imbalance"] == 1
        _same_result(r, serial_auto)


@pytest.mark.slow
@_SKIP_MPI
@pytest.mark.parametrize("nproc", [2, 3])
def test_auto_balances_when_needed(tmp_path, serial_auto, nproc):
    off = _run(tmp_path / "off", "--case", "auto", nproc=nproc, distribute=True)
    on = _run(tmp_path / "on", "--case", "auto", "--mode", "auto", "--max_imbalance", 1.2, nproc=nproc, distribute=True)
    for r, q in zip(on, off):
        assert r["distributed"] and q["num_balances"] == 0  # off by default
        assert 1 <= r["num_balances"] <= 3 and r["num_balances"] == on[0]["num_balances"]
        assert r["imbalance"] < q["imbalance"]
        _same_result(r, serial_auto)
        _same_result(q, serial_auto)


@pytest.mark.slow
@_SKIP_MPI
@pytest.mark.parametrize("extra,expected", [
    (["--mode", "default"], (1, 1)),                                            # every=10 of 20 steps
    (["--mode", "auto", "--every", 5, "--max_imbalance", 0], (3, 3)),            # before steps 6, 11, 16
    (["--mode", "auto", "--every", 4, "--max_imbalance", 0, "--chunks", 20], (4, 4)),  # 20 run() calls
    (["--mode", "auto", "--every", 1, "--max_imbalance", 5], (0, 0)),            # never bad enough
    (["--mode", "auto", "--every", 1, "--max_imbalance", 1.0001], (1, 6)),       # unreachable: no thrashing
], ids=["default", "every", "chunks", "tolerant", "unreachable"])
def test_auto_options(tmp_path, extra, expected):
    n = [r["num_balances"] for r in _run(tmp_path, "--case", "auto", *extra, nproc=2, distribute=True)]
    assert len(set(n)) == 1 and expected[0] <= n[0] <= expected[1], (n, expected)


@pytest.mark.slow
@_SKIP_MPI
def test_auto_with_adaptive_time_steps(tmp_path):
    """The error estimate is made of history values, so the same steps mean that they survived."""
    ref = _run(tmp_path / "ref", "--case", "auto", "--temporal_error", 1e-3)[0]
    for r in _run(tmp_path / "lb", "--case", "auto", "--temporal_error", 1e-3, "--mode", "auto", "--max_imbalance", 0,
                  "--every", 3, nproc=3, distribute=True):
        assert r["num_balances"] >= 3
        assert len(r["times"]) == len(ref["times"])
        assert all(_close(a, b) for a, b in zip(r["times"], ref["times"]))
        _same_result(r, ref)


@pytest.mark.slow
@_SKIP_MPI
@pytest.mark.parametrize("nproc", [2, 3])
def test_auto_on_a_moving_mesh(tmp_path, nproc):
    # Without adaption on the way, and against the same number of processes: the elements this case adapts
    # to depend (slightly) on the partition, load balancing or not (initially 2590 dofs in serial and on
    # three processes, 2558 on two).
    args = ["--case", "moving", "--adapt", 0]
    ref = _run(tmp_path / "ref", *args, nproc=nproc, distribute=True)[0]
    for r in _run(tmp_path / "lb", *args, "--mode", "auto", "--max_imbalance", 0, nproc=nproc, distribute=True):
        assert r["num_balances"] == 3
        _same_result(r, ref)
        # initialise() strips the macro elements of a moving mesh; the rebuilt one has to lose them too.
        assert ref["macro_elements"] == r["macro_elements"] == 0


@pytest.mark.slow
@_SKIP_MPI
def test_continue_a_balanced_run(tmp_path):
    args = ["--case", "auto", "--mode", "auto", "--max_imbalance", 0, "--outstep", 0.1]
    ref = _run(tmp_path / "ref", *args, nproc=2, distribute=True)
    aborted = _run(tmp_path / "run", *args, "--abort_at", 0.49, nproc=2, distribute=True)
    assert aborted[0]["times"][-1] < 0.7 and aborted[0]["num_balances"] >= 1
    for r, q in zip(_run(tmp_path / "run", *args, "--runmode", "continue", nproc=2, distribute=True), ref):
        assert r["times"][0] > 0.45  # really resumed
        _same_result(r, q, rel=1e-9)


@pytest.mark.slow
@_SKIP_MPI
@pytest.mark.parametrize("nproc", [2, 3])
def test_tracers_survive(tmp_path, nproc):
    """Each process would look for its particles in the elements it holds afterwards, and lose the others."""
    for r in _run(tmp_path, "--case", "tracers", "--mode", "hand", nproc=nproc, distribute=True):
        assert r["distributed"] and r["num_balances"] == 4
        assert r["nglobal"] == r["nstart"] == 5 and r["same_ids"]
        assert r["err"] < 1e-11


@pytest.mark.slow
@_SKIP_MPI
def test_periodic_is_refused(tmp_path):
    for r in _run(tmp_path, "--case", "periodic", nproc=2, distribute=True):
        assert "periodic" in r["refused"]
