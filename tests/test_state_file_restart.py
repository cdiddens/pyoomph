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

# Restarting from a state file must put the problem in the state the writer was in, and the run must
# then continue as if it had never been interrupted. Two different claims, and the second one is the
# one that was broken:
#
# The state itself was always restored exactly. But the next solve(timestep=...) took the branch for
# the very first unsteady step -- a freshly built problem has _taken_already_an_unsteady_step False --
# which re-initialises dt, re-applies the initial condition and resets the step counter, so the step
# ran with the degraded FIRST-ORDER start instead of continuing the scheme. The restarted run then
# drifted from the uninterrupted one by O(dt^2).
#
# That is invisible on a problem that has settled: with du/dt ~ 0, BDF1 and BDF2 agree, and a
# diffusion problem run to near-steady state reproduces to 1e-16 either way. The moving-mesh case
# below, driven by a boundary that keeps moving, showed 4.9e-4. Hence a genuinely time-dependent case
# is part of this file on purpose.
#
# Compared here: the residual vector, every history level, the pinned values and the Jacobian, all of
# which have to be bit-identical right after loading; then the same quantities after continuing, where
# each side has done its own Newton solves and round-off is allowed.

import os
import sys

import numpy
import pytest

from pyoomph import *
from pyoomph.expressions import *
from pyoomph.equations.ALE import PseudoElasticMesh
from pyoomph.meshes.gmsh import GmshTemplate

DT = 0.05
STEPS_BEFORE = 3
STEPS_AFTER = 1


class DiffusionEqs(Equations):
    def define_fields(self):
        self.define_scalar_field("u", "C2")

    def define_residuals(self):
        u, v = var_and_test("u")
        x, y = var("coordinate_x"), var("coordinate_y")
        self.add_residual(weak(partial_t(u), v) + weak(grad(u), grad(v))
                          - weak(1 + 10 * exp(-30 * ((x - 0.3) ** 2 + (y - 0.7) ** 2)), v))


class Line1dEqs(Equations):
    def define_fields(self):
        self.define_scalar_field("u", "C2")

    def define_residuals(self):
        u, v = var_and_test("u")
        x = var("coordinate_x")
        self.add_residual(weak(grad(u), grad(v)) - weak(1 + 50 * exp(-200 * (x - 0.35) ** 2), v))


class Line1dProblem(Problem):
    def define_problem(self):
        self += LineMesh(N=20, size=1)
        self += (Line1dEqs() + DirichletBC(u=0) @ "left" + SpatialErrorEstimator(u=1)) @ "domain"
        self.max_refinement_level = 3
        self.write_states = False


def test_state_of_an_adaptively_refined_1d_mesh(tmp_path):
    # A refined 1d mesh addressed its elements through their tree root, and every son of a binary tree
    # reported root_pt()==NULL: the 2d and 3d son constructors inherit Root_pt from the father, the 1d
    # one did not (src/mesh1d.hpp). Writing a state segfaulted, which is how it was found - through the
    # gcl_glycerol_water_capillary tutorial, a 1d mesh with initial adaptivity.
    fname = str(tmp_path / "line.dump")
    with Line1dProblem() as writer:
        writer.set_output_directory(str(tmp_path / "w1d"))
        writer.solve(spatial_adapt=3)
        refined_elements = writer.get_mesh("domain").nelement()
        assert refined_elements > 20, "the mesh was not refined, so this proves nothing"
        reference = numpy.asarray(writer.get_history_dofs(0))
        writer.save_state(fname)

    with Line1dProblem() as reader:
        reader.set_output_directory(str(tmp_path / "r1d"))
        reader.load_state(fname)
        assert reader.get_mesh("domain").nelement() == refined_elements
        assert numpy.array_equal(numpy.asarray(reader.get_history_dofs(0)), reference)


class DeepLine1dProblem(Problem):
    def define_problem(self):
        self += LineMesh(N=2, size=1)
        self += (Line1dEqs() + DirichletBC(u=0) @ "left") @ "domain"
        self.max_refinement_level = 12
        self.write_states = False


def test_state_of_a_mesh_refined_beyond_32_bit_paths(tmp_path):
    # A refinement path packs 4 bits per level. It was a C++ long, which is 32 bit on Windows: from
    # level 8 on the keys overflowed, and get_all_refinement_signatures recursed until the stack
    # overflowed (cantilever.py and temperature_conduction_propagation.py on the Windows wheel).
    levels = 10
    fname = str(tmp_path / "deep.dump")
    with DeepLine1dProblem() as writer:
        writer.set_output_directory(str(tmp_path / "wdeep"))
        writer.initialise()
        for _ in range(levels):
            writer.refine_uniformly()
        mesh = writer.get_mesh("domain")
        assert mesh.nelement() == 2 * 2 ** levels
        paths = numpy.asarray(mesh.get_element_structural_keys()).reshape(-1, 2)[:, 1]
        assert paths.dtype == numpy.int64
        assert paths.min() > 2 ** 32, "not deep enough to overflow a 32 bit path"
        assert len(numpy.unique(paths)) == len(paths) // 2  # two roots, the same paths under each
        writer.solve()
        reference = numpy.asarray(writer.get_history_dofs(0))
        writer.save_state(fname)

    with DeepLine1dProblem() as reader:
        reader.set_output_directory(str(tmp_path / "rdeep"))
        reader.load_state(fname)
        assert reader.get_mesh("domain").nelement() == 2 * 2 ** levels
        assert numpy.array_equal(numpy.asarray(reader.get_history_dofs(0)), reference)


class FacetValueEqs(InterfaceEquations):
    """A D0 field on an interface, pinned to a value that depends on where the interface is.

    D0 lives in the interface element's own internal Data, so it is stored by the state file's
    interface block and by nothing else - which is what makes it the probe below."""

    def __init__(self, target):
        super().__init__()
        self.target = target

    def define_fields(self):
        self.define_scalar_field("lam", "D0")

    def define_residuals(self):
        lam, lamtest = var_and_test("lam")
        self.add_residual(weak(lam - self.target, lamtest))


class NestedInterfaceProblem(Problem):
    """Carries D0 fields on an interface AND on an interface of that interface (a point here)."""

    def define_problem(self):
        self += RectangularQuadMesh(N=4, size=[1, 1])
        eqs = DiffusionEqs() + DirichletBC(u=0) @ "bottom"
        eqs += FacetValueEqs(2 + var("coordinate_x")) @ "top"
        eqs += FacetValueEqs(7.25) @ "top/left"
        eqs += FacetValueEqs(-3.5) @ "top/right"
        self += eqs @ "domain"
        self.write_states = False


def _interface_facet_values(problem):
    """{interface name: {structural key: internal-Data values}} over every interface mesh."""
    out = {}
    for mesh in problem._interfacemeshes:
        nelem = mesh.nelement()
        keys = numpy.asarray(mesh.get_interface_element_structural_keys(),
                             dtype=numpy.int64).reshape(nelem, 3)
        assert not numpy.any(keys[:, 0] < 0), (mesh.get_full_name(), keys)
        per_element = {}
        for ie, e in enumerate(mesh.elements()):
            key = tuple(int(c) for c in keys[ie])
            assert key not in per_element, "two elements of %s share the key %s" % (mesh.get_full_name(), key)
            per_element[key] = [e.internal_data_pt(i).value(j)
                                for i in range(e.ninternal_data())
                                for j in range(e.internal_data_pt(i).nvalue())]
        out[mesh.get_full_name()] = per_element
    return out


def test_state_file_of_an_interface_on_an_interface(tmp_path):
    """An interface OF an interface must be addressable in a state file, and its values must come back.

    Such an element hangs off a face element, which has no refinement tree and no base element index of
    its own, so asking it for a structural key produced (-1,-1,-1) and save_state refused to write
    anything at all - "Interface mesh elements without a global base index". That is every free surface
    meeting a wall, so it took out the state files of a whole class of problems. The key is the chain of
    face indices down to the bulk element now (src/mesh.cpp, pack_face_chain).

    Refined once before writing, because the same point interface used to take the process down with
    "pure virtual method called" on any adaptation that carried its discontinuous fields across
    (src/mesh.cpp, sample_position and the point branch of restore_discontinuous_data).

    The reader never solves: a solve would recompute lam from its own residual and hide a load that
    restored nothing."""
    fname = str(tmp_path / "nested.dump")
    with NestedInterfaceProblem() as writer:
        writer.set_output_directory(str(tmp_path / "w_nested"))
        writer.solve()
        writer.refine_uniformly()
        assert writer.get_mesh("domain").nelement() > 16, "the mesh was not refined, so this proves less"
        before = _interface_facet_values(writer)
        # the adaptation carried the point's value over rather than resetting it to zero
        assert [v for vals in before["domain/top/left"].values() for v in vals] == [7.25]
        writer.save_state(fname)

    assert set(before) >= {"domain/top", "domain/top/left", "domain/top/right"}, sorted(before)
    # the nested interfaces are what this is about, and they hold what they were pinned to
    assert [v for vals in before["domain/top/left"].values() for v in vals] == [7.25]
    assert [v for vals in before["domain/top/right"].values() for v in vals] == [-3.5]
    # ... and the two of them are told apart, rather than sharing the key of their common parent facet
    assert set(before["domain/top/left"]) != set(before["domain/top/right"])

    with NestedInterfaceProblem() as reader:
        reader.set_output_directory(str(tmp_path / "r_nested"))
        reader.load_state(fname)          # ... and not a single solve after it
        after = _interface_facet_values(reader)
    assert after == before


class MovingMeshEqs(Equations):
    def define_fields(self):
        self.define_scalar_field("u", "C2")

    def define_residuals(self):
        u, v = var_and_test("u")
        self.add_residual(weak(partial_t(u), v) + weak(grad(u), grad(v)) - weak(1, v))


class TopMotion(InterfaceEquations):
    def define_residuals(self):
        # keeps moving, so the time discretisation order actually matters
        self.set_Dirichlet_condition("mesh_y", 1 + 0.2 * sin(3 * var("time")))


class RestartProblem(Problem):
    def __init__(self, kind, solver=None):
        super().__init__()
        self.kind = kind
        self.solver = solver
        self.write_states = False
        self.eigen_data_in_states = False
        self.continuation_data_in_states = False

    def define_problem(self):
        if self.solver is not None:
            self.set_linear_solver(self.solver)
        self += RectangularQuadMesh(N=4, size=[1, 1])
        if self.kind == "movmesh":
            eqs = MovingMeshEqs() + PseudoElasticMesh()
            eqs += DirichletBC(u=0, mesh_x=True, mesh_y=True) @ "bottom"
            eqs += DirichletBC(mesh_x=True) @ "left"
            eqs += DirichletBC(mesh_x=True) @ "right"
            eqs += TopMotion() @ "top"
        else:
            eqs = DiffusionEqs() + DirichletBC(u=0) @ "left"
        self += eqs @ "domain"


def _advance(problem, nsteps, adaptive):
    if adaptive:
        now = problem.get_current_time(dimensional=False, as_float=True)
        problem.run(now + nsteps * DT, startstep=DT, temporal_error=1e-3, outstep=False, maxstep=3 * DT)
    else:
        for _ in range(nsteps):
            problem.solve(timestep=DT)


def _snapshot(problem):
    residual, jacobian = problem.assemble_jacobian(with_residual=True)
    out = {"res": numpy.asarray(residual),
           "pinned": numpy.asarray(problem.get_current_pinned_values(True)),
           "jac": numpy.asarray(jacobian.tocoo().data),
           "time": problem.get_current_time(dimensional=False, as_float=True),
           "steps_done": problem.timestepper.get_num_unsteady_steps_done(),
           "dts": [problem.timestepper.time_pt().dt(i) for i in range(problem.timestepper.time_pt().ndt())]}
    for level in range(4):
        out["hist%d" % level] = numpy.asarray(problem.get_history_dofs(level))
    return out


def _assert_same(a, b, what, tol):
    assert a["time"] == b["time"], "%s: time %r vs %r" % (what, a["time"], b["time"])
    assert a["dts"] == b["dts"], "%s: dt %r vs %r" % (what, a["dts"], b["dts"])
    assert a["steps_done"] == b["steps_done"], (
        "%s: %d unsteady steps done vs %d -- a restarted run that thinks it is starting over takes its "
        "next step with the degraded first-order scheme" % (what, a["steps_done"], b["steps_done"]))
    for key in ("res", "jac", "pinned", "hist0", "hist1", "hist2", "hist3"):
        x, y = a[key], b[key]
        assert len(x) == len(y), "%s: %s has %d entries vs %d" % (what, key, len(x), len(y))
        if len(x) == 0:
            continue
        deviation = float(numpy.amax(numpy.abs(x - y)))
        assert deviation <= tol, "%s: %s differs by %.3e (tolerance %.0e)" % (what, key, deviation, tol)


# The continuation is compared bitwise with SuperLU and only to round-off with whatever solver the
# problem would use anyway. SuperLU (scipy) factorises from scratch every time, so its solve is a pure
# function of the matrix and a correctly restarted run reproduces the uninterrupted one exactly.
#
# Pardiso lands 2.2e-16 away instead, and it is worth knowing why, because it is not sloppiness: it
# reuses the SYMBOLIC factorisation whenever the sparsity pattern is unchanged (phase 22 instead of
# phase 12, PardisoSolver.reuse_symbolic_factorisation, on by default). A restarted run reaches that
# analysis with a different matrix than an uninterrupted one, so the reused analysis is not the same,
# and the numeric factorisation differs in the last bits. Verified by elimination: with
# reuse_symbolic_factorisation=False, Pardiso is bitwise as well. It is NOT thread nondeterminism
# either - unchanged with MKL_NUM_THREADS=1. (try_to_reuse_solver, which would reuse the NUMERIC
# factors, is off by default and plays no part here.)
@pytest.mark.parametrize("kind", ["transient", "tempadapt", "movmesh"])
@pytest.mark.parametrize("solver,continuation_tol", [("superlu", 0.0), (None, 1e-10)])
def test_restart_reproduces_the_state_and_the_continuation(tmp_path, kind, solver, continuation_tol):
    adaptive = kind == "tempadapt"
    fname = str(tmp_path / (kind + ".dump"))

    with RestartProblem(kind, solver) as writer:
        writer.set_output_directory(str(tmp_path / ("w_" + kind + str(solver))))
        writer.solve()
        _advance(writer, STEPS_BEFORE, adaptive)
        at_write_time = _snapshot(writer)
        writer.save_state(fname)
        _advance(writer, STEPS_AFTER, adaptive)
        uninterrupted = _snapshot(writer)

    with RestartProblem(kind, solver) as reader:
        reader.set_output_directory(str(tmp_path / ("r_" + kind + str(solver))))
        reader.load_state(fname)
        # The state as such: nothing here may differ at all, not even in the last bit
        _assert_same(at_write_time, _snapshot(reader), "state right after loading " + kind, tol=0.0)
        _advance(reader, STEPS_AFTER, adaptive)
        # The continuation: each side ran its own Newton solves, so round-off is allowed - but nothing
        # more. An O(dt^2) deviation here means the restarted run is integrating differently.
        _assert_same(uninterrupted, _snapshot(reader), "continuation after loading " + kind, tol=continuation_tol)


# --------------------------------------------------------------------------------------------------
# The same claim for --runmode continue, which is how a state file is actually used: a killed run is
# restarted and has to carry on where it stopped. Three ways in which it did not, all of them in the
# bookkeeping of run() rather than in the state itself:
#
#  * The run loop shortens a step so it lands exactly on an output time and gives the shortening back
#    afterwards - but the state file is written by that very output(), i.e. BEFORE the restoration, so
#    it recorded the clamped step as "the step I was about to take". A resumed run(timestep=0.037,
#    outstep=0.1) then continued with 0.026 forever: a different time discretisation, off by O(dt^2).
#  * A run statement that had never been entered inherited the previous statement's time step, because
#    the state file did not say which statement wrote it (dump version 0.1.5 does).
#  * The output grid of a run(numouts=...) is rebuilt from the resume time, so the instant being
#    resumed AT landed an ulp in the future and the first step asked for was ~5e-17 - which the Newton
#    solver cannot converge, and the continued run died on the spot.
#
# Each variant is run three times: uninterrupted, interrupted, and resumed. Only the ODE's value at
# the end is compared, but that is enough - it is a nonlinear driven equation, so any deviation in the
# step sequence shows up there.

def _invoke_worker(tmp_path, variant, outdir, abort_at=None, continue_mode=False, where=None,
                   with_output=False, without_time_column=False):
    """Runs the worker and hands back (returncode, combined output). Used by the tests that expect it
    to refuse, where _run_worker's assertions would get in the way."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, PYOOMPH_VARIANT=variant)
    env["PYOOMPH_ABORT_AT"] = "-1" if abort_at is None else str(abort_at)
    env["PYOOMPH_WITH_OUTPUT"] = "1" if with_output else ""
    env["PYOOMPH_NO_TIME_COLUMN"] = "1" if without_time_column else ""
    cmd = [sys.executable, os.path.join(here, "continue_run_worker.py"), "--outdir", str(tmp_path / outdir)]
    if continue_mode:
        cmd += ["--runmode", "continue"]
    if where is not None:
        cmd += ["--where", where]
    proc = subprocess.run(cmd, cwd=here, env=env, capture_output=True, text=True, timeout=900)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _run_worker(tmp_path, variant, outdir, abort_at=None, continue_mode=False, where=None,
                with_output=False, without_time_column=False):
    returncode, out = _invoke_worker(tmp_path, variant, outdir, abort_at=abort_at,
                                     continue_mode=continue_mode, where=where,
                                     with_output=with_output, without_time_column=without_time_column)
    if abort_at is not None:
        assert returncode == 7, "the worker was supposed to stop mid-run:\n" + out[-3000:]
        return None
    assert returncode == 0, "worker failed:\n" + out[-3000:]
    final = [line for line in out.splitlines() if line.startswith("FINAL ")]
    assert len(final) == 1, "no final line:\n" + out[-3000:]
    return dict(part.split("=", 1) for part in final[0].split()[1:])


def _loaded_state(out):
    """Which state file a resumed run actually loaded, from its own console output."""
    loaded = [line.split("Loading state ", 1)[1].strip()
              for line in out.splitlines() if line.startswith("Loading state ")]
    assert len(loaded) == 1, "expected exactly one state load:\n" + out[-3000:]
    return loaded[0]


# numouts is the one variant that is not bit-for-bit: its output grid is rebuilt from the resume time
# with a different number of remaining outputs, so the instants land a couple of ulps beside the
# original ones and the steps clamped onto them differ in the last bit. Everything else has to match
# exactly - a restarted run that integrates the same equation with the same steps has no reason not to.
@pytest.mark.parametrize("variant,abort_at,tol", [("fixed", 0.45, 0.0),
                                                  ("tempadapt", 0.45, 0.0),
                                                  ("numouts", 0.45, 1e-14),
                                                  ("tworuns", 0.45, 0.0),
                                                  ("tworuns", 0.75, 0.0)])
def test_runmode_continue_reproduces_the_uninterrupted_run(tmp_path, variant, abort_at, tol):
    tag = "%s_%s" % (variant, abort_at)
    reference = _run_worker(tmp_path, variant, "ref_" + tag)
    _run_worker(tmp_path, variant, "brk_" + tag, abort_at=abort_at)
    resumed = _run_worker(tmp_path, variant, "brk_" + tag, continue_mode=True)

    assert float(resumed["t"]) == float(reference["t"]), "%s: ended at a different time" % tag
    assert resumed["steps"] == reference["steps"], (
        "%s: the resumed run took %s steps, the uninterrupted one %s -- it is not stepping where the "
        "original did" % (tag, resumed["steps"], reference["steps"]))
    deviation = abs(float(resumed["u"]) - float(reference["u"]))
    assert deviation <= tol, "%s: u differs by %.3e (tolerance %.0e)" % (tag, deviation, tol)
    if tol == 0.0:
        assert resumed["dts"] == reference["dts"], "%s: dt history %s vs %s" % (tag, resumed["dts"], reference["dts"])


# --------------------------------------------------------------------------------------------------
# --where selects WHICH state a --runmode continue resumes from. It used to be read only by the
# replot mode, although its own help text claimed both, so a continued run always took the last state
# and there was no way to go back to an earlier one without editing the script.
#
# The worker prints the state file it loaded, so every test below asserts on the selection itself and
# then on the result: the ODE is deterministic, so resuming from an EARLIER state and re-integrating
# has to arrive at the same answer as the uninterrupted run. That is the point of being able to pick.

def _broken_run(tmp_path, tag, abort_at=0.75):
    """An uninterrupted reference plus an aborted run to resume, sharing the ODE of the tests above."""
    reference = _run_worker(tmp_path, "fixed", "ref_" + tag)
    _run_worker(tmp_path, "fixed", "brk_" + tag, abort_at=abort_at)
    states = sorted((tmp_path / ("brk_" + tag) / "_states").glob("state_*.dump"))
    assert len(states) >= 4, "the aborted run should leave several states behind"
    return reference, states


def _fresh_copy(tmp_path, tag, suffix):
    """A private copy of the aborted run, because a resume that RUNS TO THE END writes further states
    into the directory it resumed from -- so a second resume there no longer sees the same set."""
    import shutil
    dest = "brk_%s_%s" % (tag, suffix)
    shutil.copytree(str(tmp_path / ("brk_" + tag)), str(tmp_path / dest))
    return dest, sorted((tmp_path / dest / "_states").glob("state_*.dump"))


def _assert_reproduces(reference, resumed, what):
    assert float(resumed["t"]) == float(reference["t"]), "%s: ended at a different time" % what
    assert resumed["u"] == reference["u"], (
        "%s: resuming from an earlier state gave u=%s instead of %s" % (what, resumed["u"], reference["u"]))


def test_where_default_is_the_last_state(tmp_path):
    """Passing --where True explicitly must be the same as not passing --where at all."""
    reference, _states = _broken_run(tmp_path, "def")
    a, states_a = _fresh_copy(tmp_path, "def", "plain")
    b, states_b = _fresh_copy(tmp_path, "def", "true")
    _, out_a = _invoke_worker(tmp_path, "fixed", a, continue_mode=True)
    returncode, out_b = _invoke_worker(tmp_path, "fixed", b, continue_mode=True, where="True")
    assert returncode == 0, out_b[-3000:]
    assert _loaded_state(out_a) == str(states_a[-1])
    assert _loaded_state(out_b) == str(states_b[-1])
    final = [line for line in out_b.splitlines() if line.startswith("FINAL ")]
    _assert_reproduces(reference, dict(part.split("=", 1) for part in final[0].split()[1:]), "--where True")


@pytest.mark.parametrize("where,index", [("i=-1", -1), ("i=0", 0), ("i=2", 2), ("i=-3", -3)])
def test_where_selects_a_state_by_index(tmp_path, where, index):
    reference, states = _broken_run(tmp_path, "idx")
    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_idx", continue_mode=True, where=where)
    assert returncode == 0, out[-3000:]
    assert _loaded_state(out) == str(states[index]), "%s picked the wrong state" % where
    final = [line for line in out.splitlines() if line.startswith("FINAL ")]
    resumed = dict(part.split("=", 1) for part in final[0].split()[1:])
    _assert_reproduces(reference, resumed, where)


def test_where_index_out_of_range_is_refused(tmp_path):
    _broken_run(tmp_path, "oor")
    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_oor", continue_mode=True, where="i=99")
    assert returncode != 0
    assert "state index 99" in out


def test_where_selects_by_time_without_overshooting(tmp_path):
    """t=X is the last state at or BEFORE X -- resuming past the instant asked for would skip physics."""
    from pyoomph.generic.problem import Problem
    reference, states = _broken_run(tmp_path, "tim")
    prober = Problem()
    times = [prober._get_time_of_state_file(str(f))[0] for f in states]
    # Ask for an instant strictly between the last two states: the earlier one has to win.
    between = 0.5 * (times[-2] + times[-1])
    assert times[-2] < between < times[-1]
    outdir, _ = _fresh_copy(tmp_path, "tim", "between")
    returncode, out = _invoke_worker(tmp_path, "fixed", outdir, continue_mode=True,
                                     where="t=%.17g" % between)
    assert returncode == 0, out[-3000:]
    assert os.path.basename(_loaded_state(out)) == states[-2].name, "t= overshot the requested time"
    final = [line for line in out.splitlines() if line.startswith("FINAL ")]
    _assert_reproduces(reference, dict(part.split("=", 1) for part in final[0].split()[1:]), "t=")

    # A time every state is later than is an error, not a silent fallback to the earliest one.
    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_tim", continue_mode=True, where="t=-1")
    assert returncode != 0
    assert "earliest" in out


def test_where_time_accepts_a_unit(tmp_path):
    """The stored time is dimensional, in seconds -- so a unit expression must reduce to the same thing."""
    _, states = _broken_run(tmp_path, "unit")
    from pyoomph.generic.problem import Problem
    prober = Problem()
    t_last = prober._get_time_of_state_file(str(states[-1]))[0]
    dir_a, _ = _fresh_copy(tmp_path, "unit", "sec")
    dir_b, _ = _fresh_copy(tmp_path, "unit", "ms")
    plain = _invoke_worker(tmp_path, "fixed", dir_a, continue_mode=True, where="t=%.17g" % t_last)
    united = _invoke_worker(tmp_path, "fixed", dir_b, continue_mode=True,
                            where="t=%.17g*milli*second" % (t_last * 1000.0))
    assert plain[0] == 0 and united[0] == 0, (plain[1] + united[1])[-3000:]
    assert os.path.basename(_loaded_state(plain[1])) == states[-1].name
    assert os.path.basename(_loaded_state(united[1])) == states[-1].name


def test_where_selects_by_expression(tmp_path):
    reference, states = _broken_run(tmp_path, "expr")
    from pyoomph.generic.problem import Problem
    prober = Problem()
    steps = [prober._get_time_of_state_file(str(f))[1] for f in states]
    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_expr", continue_mode=True,
                                     where="step<=%d" % steps[1])
    assert returncode == 0, out[-3000:]
    # The LAST match, so the second state and not the first
    assert _loaded_state(out) == str(states[1])
    final = [line for line in out.splitlines() if line.startswith("FINAL ")]
    _assert_reproduces(reference, dict(part.split("=", 1) for part in final[0].split()[1:]), "step<=")


def test_where_expression_may_contain_a_slash(tmp_path):
    """A state file is recognised by its .dump suffix and not by containing a path separator, because
    an expression such as "time/2>0.1" contains one too and is not a file name."""
    reference, states = _broken_run(tmp_path, "slash")
    from pyoomph.generic.problem import Problem
    prober = Problem()
    times = [prober._get_time_of_state_file(str(f))[0] for f in states]
    outdir, _ = _fresh_copy(tmp_path, "slash", "expr")
    returncode, out = _invoke_worker(tmp_path, "fixed", outdir, continue_mode=True,
                                     where="time/2<=%.17g" % (0.5 * times[1]))
    assert returncode == 0, out[-3000:]
    assert os.path.basename(_loaded_state(out)) == states[1].name
    final = [line for line in out.splitlines() if line.startswith("FINAL ")]
    _assert_reproduces(reference, dict(part.split("=", 1) for part in final[0].split()[1:]), "time/2")


def test_where_matching_nothing_does_not_silently_start_over(tmp_path):
    """The whole point of asking for a state is that being given a fresh run instead is useless."""
    _broken_run(tmp_path, "none")
    states_before = sorted((tmp_path / "brk_none" / "_states").glob("state_*.dump"))
    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_none", continue_mode=True, where="time>1e9")
    assert returncode != 0
    assert "does not select any state file" in out
    assert "FINAL " not in out, "it started over instead of refusing"
    assert sorted((tmp_path / "brk_none" / "_states").glob("state_*.dump")) == states_before


def test_where_takes_an_explicit_state_file(tmp_path):
    """Including one that lives outside the output directory being continued."""
    import shutil
    reference, states = _broken_run(tmp_path, "path")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    copied = elsewhere / "mystate.dump"
    shutil.copy(str(states[-2]), str(copied))
    outdir, _ = _fresh_copy(tmp_path, "path", "copy")
    returncode, out = _invoke_worker(tmp_path, "fixed", outdir, continue_mode=True, where=str(copied))
    assert returncode == 0, out[-3000:]
    assert _loaded_state(out) == str(copied)
    final = [line for line in out.splitlines() if line.startswith("FINAL ")]
    _assert_reproduces(reference, dict(part.split("=", 1) for part in final[0].split()[1:]), "explicit path")

    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_path", continue_mode=True,
                                     where=str(elsewhere / "nosuch.dump"))
    assert returncode != 0
    assert "no such file" in out


@pytest.mark.parametrize("where", ["3", "2.5", "-1"])
def test_where_refuses_a_bare_number(tmp_path, where):
    """eval("3") is truthy, so a bare number would match every state and look like a working selector
    while quietly resuming from the last one."""
    _broken_run(tmp_path, "bare" + where.replace(".", "").replace("-", "m"))
    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_bare" + where.replace(".", "").replace("-", "m"),
                                     continue_mode=True, where=where)
    assert returncode != 0
    assert "ambiguous" in out and "i=" in out and "t=" in out


def test_where_pipe_is_replot_only(tmp_path):
    _broken_run(tmp_path, "pipe")
    returncode, out = _invoke_worker(tmp_path, "fixed", "brk_pipe", continue_mode=True, where="__pipe__")
    assert returncode != 0
    assert "--runmode p" in out


def test_continue_ignores_recovery_snapshots(tmp_path):
    """adaptive_recovery writes _snapshot_<pid>_<n>.dump into the same directory, and a run killed
    mid-solve leaves them behind. They are rollback points of one Newton solve, not of the simulation,
    so they must never be resumed from -- which used to hold only by the accident that "_" sorts before
    "s" while the resume took the last file."""
    import shutil
    reference, _states = _broken_run(tmp_path, "snap")
    for suffix, where, wanted in [("idx", "i=0", 0), ("last", None, -1)]:
        outdir, states = _fresh_copy(tmp_path, "snap", suffix)
        # A loadable decoy: a copy of the LAST state, so selecting it would go unnoticed in the result
        # but shows up as the wrong file name.
        shutil.copy(str(states[-1]), str(states[-1].parent / "_snapshot_12345_0.dump"))
        returncode, out = _invoke_worker(tmp_path, "fixed", outdir, continue_mode=True, where=where)
        assert returncode == 0, out[-3000:]
        assert _loaded_state(out) == str(states[wanted]), "the snapshot was treated as a state file"
        final = [line for line in out.splitlines() if line.startswith("FINAL ")]
        _assert_reproduces(reference, dict(part.split("=", 1) for part in final[0].split()[1:]),
                           "--where " + str(where))


# --------------------------------------------------------------------------------------------------
# What a resumed run leaves behind in its OUTPUT files, as opposed to in its state.
#
# A --runmode c resumes from the last state, but the interrupted run had usually written output past
# that point already - and with --where it can be asked to resume from much further back. Those rows
# describe a future that is about to be recomputed. They used to be left in place and the resumed run
# appended after them, so the time column of the file ran forwards to where the first run stopped and
# then jumped back. The claim here is the strong one: the file a resumed run leaves is the file the
# uninterrupted run would have written, byte for byte.


def _ode_output_file(tmp_path, outdir):
    files = sorted((tmp_path / outdir).glob("*.txt"))
    files = [f for f in files if not f.name.startswith("_")]
    assert len(files) == 1, "expected exactly one ODE output file, got " + str([f.name for f in files])
    return files[0]


def _times_of(path):
    rows = [ln for ln in path.read_text().splitlines() if ln and not ln.startswith("#")]
    return [float(ln.split("\t")[0]) for ln in rows]


@pytest.mark.parametrize("where", [None, "i=-1", "i=1"])
def test_a_resumed_run_leaves_the_output_of_an_uninterrupted_one(tmp_path, where):
    reference = _run_worker(tmp_path, "fixed", "ref_out", with_output=True)
    expected = _ode_output_file(tmp_path, "ref_out").read_text()

    _run_worker(tmp_path, "fixed", "brk_out", abort_at=0.75, with_output=True)
    broken = _ode_output_file(tmp_path, "brk_out")
    interrupted_rows = len(_times_of(broken))
    resumed = _run_worker(tmp_path, "fixed", "brk_out", continue_mode=True, where=where,
                          with_output=True)
    assert float(resumed["t"]) == float(reference["t"])

    got = _ode_output_file(tmp_path, "brk_out").read_text()
    assert got == expected, (
        "the resumed output file is not what an uninterrupted run writes.\nexpected times: "
        + str(_times_of(_ode_output_file(tmp_path, "ref_out"))) + "\ngot: "
        + str(_times_of(_ode_output_file(tmp_path, "brk_out"))))
    # And the trim really had something to do: the interrupted run had got past the resume point.
    assert interrupted_rows > 1


def test_the_time_column_of_a_resumed_output_never_goes_backwards(tmp_path):
    """The symptom this whole thing is about, stated directly."""
    _run_worker(tmp_path, "fixed", "mono", abort_at=0.75, with_output=True)
    _run_worker(tmp_path, "fixed", "mono", continue_mode=True, where="i=0", with_output=True)
    times = _times_of(_ode_output_file(tmp_path, "mono"))
    assert times == sorted(times), "the time column jumps backwards: " + str(times)


def test_an_output_without_a_time_column_warns_and_is_not_touched(tmp_path):
    """Nothing in such a file says when a row was written, so there is no way to tell which rows are
    the stale ones. Appending is what happened before trimming existed and destroys nothing."""
    _run_worker(tmp_path, "fixed", "notime", abort_at=0.75, with_output=True, without_time_column=True)
    before = _ode_output_file(tmp_path, "notime").read_text()
    returncode, out = _invoke_worker(tmp_path, "fixed", "notime", continue_mode=True, where="i=1",
                                     with_output=True, without_time_column=True)
    assert returncode == 0, out[-3000:]
    assert "cannot trim" in out and "no time column" in out
    after = _ode_output_file(tmp_path, "notime").read_text()
    assert after.startswith(before), "the rows that were there must not have been rewritten"
    assert len(after) > len(before), "the resumed run should still have appended its own rows"


def test_redefining_the_problem_is_not_a_continue(tmp_path):
    """continue_info is also handed over by redefine_problem and by change_output_directory, neither of
    which carries an outstep. Keying the trim off 'is not None' would trim on those too."""
    from pyoomph.output.generic import _BaseOutputter
    o = _BaseOutputter()
    for info in [None, {"redefined": True}, {"TODO": "Fill further information here"}]:
        o._set_resume_info(info)
        assert not o.is_resuming(), str(info) + " must not look like a resume"
    o._set_resume_info({"outstep": 4, "dimtime": 0.4, "nondimtime": 0.4, "floattime": 0.4})
    assert o.is_resuming() and o.get_resume_step() == 4 and o.get_resume_time() == 0.4

# ----------------------------------------------------------------------------------------------
# Restarting a run that remeshes
# ----------------------------------------------------------------------------------------------
#
# A state file written after a remesh carries its own .msh along, and the load rebuilds the template
# from that file rather than from the script's define_geometry. The rebuilt template describes no
# points, lines or names at all - the geometry it stands for is the stored mesh - and the remesher is
# re-pointed at it, so the next remesh had nothing to take its boundary corner sizes from. It first
# raised (KeyError on the first boundary name), and with that alone repaired it silently remeshed to
# a different resolution than the run it was continuing.

class _RemeshedBlob(GmshTemplate):
    """Quarter disc whose curved boundary is rebuilt as a spline through the previous nodes."""

    def define_geometry(self):
        self.default_resolution = 0.12
        # A corner with a resolution of its own, which is precisely what the corner size map carries:
        # without it the whole boundary is meshed at default_resolution and the mesh comes out coarser.
        p00 = self.point(0, 0, size=0.02)
        if not self.is_remeshing():
            p10, p01 = self.point(1, 0), self.point(0, 1)
            self.circle_arc(p10, p01, center=p00, name="interface")
        else:
            coords = self.get_boundary_coordinates("domain/interface", sort_along_axis="x+")
            pts = [self.point(x, y) for x, y in coords[0]]
            self.spline(pts, name="interface")
            p10, p01 = pts[-1], pts[0]
        self.create_lines(p10, "substrate", p00, "axis", p01)
        self.plane_surface("substrate", "axis", "interface", name="domain")


class _RemeshRestartProblem(Problem):
    def define_problem(self):
        from pyoomph.meshes.remesher import Remesher2d
        from pyoomph.equations.poisson import PoissonEquation
        m = _RemeshedBlob()
        m.remesher = Remesher2d(m)
        self.add_mesh(m)
        self += (PoissonEquation(source=1) + DirichletBC(u=0) @ "interface") @ "domain"


def _blob_problem(tmp_path, tag):
    p = _RemeshRestartProblem()
    p.set_output_directory(str(tmp_path / tag))
    p.quiet()
    p.initialise()
    return p


def _node_coordinates(problem):
    mesh = problem.get_mesh("domain")
    return numpy.array(sorted((n.x(0), n.x(1)) for n in mesh.nodes()))


def test_a_restarted_run_remeshes_the_way_the_uninterrupted_one_does(tmp_path):
    dump = str(tmp_path / "remeshed.dump")

    reference = _blob_problem(tmp_path, "remesh_ref")
    reference.solve(timestep=0.02)
    reference.force_remesh()
    reference.save_state(dump)
    reference.solve(timestep=0.02)
    reference.force_remesh()
    expected = _node_coordinates(reference)

    resumed = _blob_problem(tmp_path, "remesh_resumed")
    resumed.load_state(dump)
    resumed.solve(timestep=0.02)
    resumed.force_remesh()   # used to raise KeyError before it got this far
    got = _node_coordinates(resumed)

    assert got.shape == expected.shape, \
        "the resumed run remeshed to %d nodes, the uninterrupted one to %d" % (len(got), len(expected))
    assert numpy.max(numpy.abs(got - expected)) == 0.0, "the two meshes are not the same mesh"


def test_a_template_read_straight_from_a_mesh_file_can_be_remeshed(tmp_path):
    """The same gap without a state file: a GmshTemplate built on a .msh describes no geometry either.

    Its corner size map is empty rather than missing, so nothing falls back - the remesher indexed it
    by boundary name and raised. There is nothing to inherit here, so this one just has to size the
    boundaries from their own points, which is what the map being absent has always meant.
    """
    import glob
    from pyoomph.meshes.remesher import Remesher2d
    from pyoomph.equations.poisson import PoissonEquation

    source = _blob_problem(tmp_path, "msh_source")
    written = glob.glob(str(tmp_path / "msh_source" / "_gmsh" / "*.msh"))
    assert written, "the template wrote no .msh to read back"

    class _FromFile(Problem):
        def define_problem(self):
            m = GmshTemplate(written[0])
            m.remesher = Remesher2d(m)
            self.add_mesh(m)
            self += (PoissonEquation(source=1) + DirichletBC(u=0) @ "interface") @ "domain"

    p = _FromFile()
    p.set_output_directory(str(tmp_path / "msh_remesh"))
    p.quiet()
    p.initialise()
    p.solve(timestep=0.02)
    p.force_remesh()   # used to raise KeyError on the first boundary name
    assert p.get_mesh("domain").nnode() > 0
