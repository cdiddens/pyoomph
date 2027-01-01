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

"""Numerical validation of the tutorial scripts, for citools/test_all_tutorial_scripts.py.

The harness runs 141 tutorial scripts and, on its own, only asks whether they exit 0. A script that
computes the wrong answer - a flipped sign in a weak form, a regressed time integrator, an
eigensolver that converges to the wrong mode - passes just as happily as a correct one. This module
is the post-run step that compares what a script produced against reference numbers committed to the
repository.

The tutorial scripts themselves stay untouched. They are documentation, and an assertion in the
middle of one is noise to a reader, so nothing here is visible from inside a script. Three kinds of
artefact are read instead:

  * the text files a script writes anyway (ODEFileOutput, IntegralObservableOutput, TextFileOutput,
    Problem.create_text_file_output), parsed with pyoomph's own LoadedTextDataFile;
  * the stdout the harness already has in hand;
  * the state fingerprint Problem writes when $PYOOMPH_VALIDATION_DUMP is set (see
    Problem._write_validation_dump) - for 29 of the scripts that is the only artefact there is, and
    it is the one that carries the global parameter values, i.e. the answer of every fold, Hopf,
    pitchfork and arclength script.

What is checked per script lives in specs.py; the numbers live in data/<Folder>/<stem>/reference.json
and are regenerated with the harness's --update-validation.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
from pathlib import Path

# Tolerances. Named here rather than spelled out per check, the way tests/ names its own
# (_CROSS_RTOL in tests/test_adapt_while_tracking.py). The default is deliberately not as tight as
# a single machine can hold: the same reference data has to pass on linux-x86_64, macOS-arm64 and
# Windows, against three BLAS implementations and two PETSc builds, and a Newton-converged solution
# agrees to roughly this much across those, not to 1e-12.
DEFAULT_RTOL = 1e-5
DEFAULT_ATOL = 1e-10

#: Rows kept in a reference time series. The full evolution is compared - every reference row is
#: looked up in the produced file - but storing all 1001 rows of a numouts=1000 run would put tens
#: of megabytes of recorded output into the repository for nothing: a time integrator that drifts
#: does not do so between two neighbouring outputs only.
MAX_REFERENCE_ROWS = 64

# How many individual differences a mismatch spells out before it says "and N more". Enough to
# classify the failure from the log alone, which is the whole job of these lines: at the previous
# value of 12 the cross-platform run of 12th October truncated exactly the scripts whose tail
# mattered - rayleigh_plateau_pinchoff.py had 87 differences and hopf_switch.py hid its params.rho
# behind "... and 1 more", so the one number that said WHY the run ended elsewhere was the one not
# printed.
MAX_REPORTED_DIFFERENCES = 40

_FINGERPRINT_FILE = "_pyoomph_validation.jsonl"  # Problem._write_validation_dump writes this
_KEYFILE = "_pyoomph_run_.txt"                   # ...and this marks a pyoomph output directory


# ----------------------------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------------------------

class Check:
    """Base class: the tolerances, and the two ways a check can be excused.

    Args:
        rtol, atol: passed to _close(). Per-check, because what is reproducible differs by orders
            of magnitude between a stationary solve and a long transient.
        reason: why this check is weaker than the default. Required by review, not by the code: a
            relaxed tolerance with no reason next to it is the thing nobody can judge later.
        skip_under: pass labels ("mpi") under which this check cannot hold and is not run.
    """

    kind = "check"

    def __init__(self, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL,
                 reason: "str | None" = None, skip_under: "tuple[str,...]" = ()):
        self.rtol, self.atol = rtol, atol
        self.reason = reason
        self.skip_under = tuple(skip_under)

    def slug(self) -> str:
        """The key this check's reference numbers are stored under. Stable across runs."""
        raise NotImplementedError

    def label(self) -> str:
        return self.slug()


class Evolution(Check):
    """A whole time series, from any of pyoomph's line-per-row text writers.

    This is the "for ODEs the full evolution can be compared" case: every stored reference row is
    compared, not just the final state.

    Args:
        file: the file to read, as a glob against its path relative to the directory the script ran
            in (so "harmonic_oscillator.txt" finds it inside whatever output directory the script
            chose, and "diffusion/*/ode.txt" picks one of several output directories apart).
        columns: which columns to compare, by name as the header spells them. None means all of
            them except the abscissa.
        abscissa: the column rows are matched by. None means the first column, which is "time" for
            every writer pyoomph has.
        until_time: ignore the part of the evolution beyond this abscissa value. For the chaotic
            scripts, where a comparison is only meaningful early on.
        from_time: ignore the part before it. For a quantity that starts from a transient nobody
            should pin down - a Lyapunov exponent is meaningless until it has converged, and its
            early values grow exponentially, so no tolerance could hold them across platforms.
        match: how a stored row is found again in a later run.

            "exact" (the default) looks the stored abscissa value up in the produced file and wants
                a row at that very instant. Right for everything that writes at prescribed times,
                which is every run(endtime=..., numouts=...): those instants are a property of the
                script, not of the machine. A time stepper that lands elsewhere is then reported,
                rather than papered over.
            "interp" interpolates the produced series onto the stored instants. For a script whose
                output times are themselves adaptive and so differ from run to run. Note what it
                costs: linear interpolation over a step h is wrong by about h^2*y''/8, which for a
                coarse step is far more than DEFAULT_RTOL, so a check using it has to carry an rtol
                that admits the interpolation error and a reason= saying so. It will not catch a
                small drift.
            "rows" matches by row index and insists on the same number of rows. For a file whose
                first column does not grow at all - an arclength continuation writing the parameter
                there, a sweep that turns around - and also for one whose abscissa is itself a
                computed result that moves by round-off (see Advanced_Linear_Dynamics/
                hanging_droplet.py, where an adaptive continuation writes V into the first column).
        column_atol: {column name: atol} for columns whose error is set by something other than
            their own range, overriding the check's atol for those columns only.

            The case it exists for is an eigenvalue computed by two different eigensolvers.
            SpatioTemporal_PDEs/kuramoto_sivanshinsky_arclength_eigen.py writes Re(lambda) of a
            7614-dof system solved at shift=0, and SLEPc and the built-in fallback agree on it only
            to ~6.3e-04 absolute - 1.2 % of that column's range - while h_rms in the neighbouring
            column reproduces bit-for-bit. Raising the check's own atol to cover the eigenvalue
            would spend 0.29 % of h_rms's range on a column that needs nothing, so the loosening
            is confined to the column that earns it.

            Note what it is NOT: the deviations are 7e-06 to 6.3e-04 and are not monotonic in
            |lambda| (the smallest |Re| in that file, 5.1e-04, agrees, while 1.0e-02 does not), so
            this is solver accuracy on the operator and not a near-zero relative blow-up. An atol
            is the right shape for it; a bigger rtol is not.
        time_tol: how far, in abscissa units, a stored instant may be from the nearest row and
            still count as that instant, under match="exact". The default is 1e-9 * span, i.e.
            round-off, which says the output grid must recur bit-for-bit.

            That holds on one machine and not on another, and for a check worth keeping it is the
            wrong thing to insist on: an adaptive stepper puts its outputs a few parts in 1e6 apart
            on a different platform while the VALUES at them are still right. Moving_Mesh/
            rayleigh_plateau.py failed on all four platforms of the run of 12th October 2026 purely
            on the lookup - "59 of 64 stored instants do not occur in this run, worst 3.58e-06
            away" - with no value ever compared.

            The cost is |dy/dt| * time_tol, so set it from the slope, not by taste. Measured there:
            |dy/dt| <= 0.3301 over the window and the column's extent is 0.7337, so a 1e-05 slip
            moves the compared value by at most 4.5e-06 of the extent, inside the rtol=1e-05 the
            check already carries. That is why this beats match="interp", whose error over one
            output interval of that file is h^2*|y''|/8 = 1.0e-03 of the extent - 630 times worse.

            Keep it well below half the output spacing. The comparison takes the NEAREST row, so a
            time_tol above h/2 could pick a different row than the one meant; the comparer refuses
            such a value rather than quietly comparing the wrong rows.
        abs_columns: columns compared by magnitude, |value|, on both sides. For a quantity whose
            SIGN is a labelling artefact rather than a result. The case it exists for is a
            complex-conjugate eigenvalue pair: a solver returning (lambda, conj(lambda)) may return
            it in either order, and then the two imaginary-part columns swap signs together while
            the physics - the oscillation frequency |Im lambda| - is unchanged. Measured on
            Advanced_Linear_Dynamics/turing_dispersion.py, where 14 of 256 values flipped sign and
            nothing else moved at all between one rank and four. Taking the magnitude loses nothing
            there, because a real eigenvalue has Im = 0 and a conjugate pair has equal |Im|.
    """

    kind = "evolution"

    def __init__(self, file: str, columns: "list[str] | None" = None, abscissa: "str | None" = None,
                 until_time: "float | None" = None, from_time: "float | None" = None,
                 match: str = "exact", time_tol: "float | None" = None,
                 abs_columns: "tuple[str,...] | None" = None,
                 column_atol: "dict[str,float] | None" = None, **kw):
        super().__init__(**kw)
        if match not in ("exact", "interp", "rows"):
            raise ValueError("match= is 'exact', 'interp' or 'rows', not %r" % match)
        if match == "rows" and (until_time is not None or from_time is not None):
            # Row matching insists on the same total row count, and a window would make that count
            # depend on values rather than on the file - two different ways of lining rows up.
            raise ValueError("match=\"rows\" cannot be combined with until_time/from_time")
        self.file, self.columns, self.abscissa = file, columns, abscissa
        self.until_time, self.from_time = until_time, from_time
        self.match = match
        self.abs_columns = tuple(abs_columns) if abs_columns is not None else ()
        if time_tol is not None and match != "exact":
            raise ValueError("time_tol only means anything for match=\"exact\"")
        self.time_tol = time_tol
        self.column_atol = dict(column_atol or {})

    def window(self, data, xi):
        """*data* restricted to [from_time, until_time] on column *xi*."""
        if self.from_time is not None:
            data = data[data[:, xi] >= self.from_time]
        if self.until_time is not None:
            data = data[data[:, xi] <= self.until_time]
        return data

    def slug(self) -> str:
        return "evolution:" + self.file

    def label(self) -> str:
        # name the magnitude columns, so a diff says why a sign is not being compared
        window = ""
        if self.from_time is not None or self.until_time is not None:
            window = " [%s:%s]" % ("" if self.from_time is None else "%g" % self.from_time,
                                   "" if self.until_time is None else "%g" % self.until_time)
        mag = "" if not self.abs_columns else " |%s|" % "/".join(self.abs_columns)
        if self.time_tol is not None:
            mag += " [instant +-%g]" % self.time_tol
        if self.column_atol:
            mag += " [atol %s]" % ",".join("%s=%g" % kv for kv in sorted(self.column_atol.items()))
        return ("evolution of " + self.file + window
                + ("" if self.match == "exact" else " (%s)" % self.match) + mag)


class FinalState(Check):
    """The last spatial output of a PDE script.

    Args:
        file: glob for the numbered files TextFileOutput writes
            (``<trunk>/<trunk>_%06d.txt``); the highest-numbered match is taken.
        reduce: compare per-column n/min/max/mean/l2 instead of node by node. The default, and what
            makes the check survive a node ordering that depends on the mesh partitioning or on an
            adaptation. Set False only where the mesh is fixed and the ordering is not in doubt.
        columns: which columns to compare, by name. None means all of them.
        stats: which of n/n_finite/min/max/mean/l2 to compare. None means all, which is right for a
            spatial field. For a reduced TIME SERIES pass stats=("min","max"): the row count of an
            adaptive run is a property of the machine, and the mean, the l2 and the count itself go
            with it, while the extremes - the deepest pinch, the largest fragment count, the bounds
            on a conserved volume - are the physics. Measured on Moving_Mesh/beads_on_string.py: min
            and max of r_min and z_min came out bit-identical over two runs while the l2 of z_min
            moved by 3.3 %.
    """

    kind = "finalstate"

    def __init__(self, file: str, reduce: bool = True, columns: "list[str] | None" = None,
                 stats: "tuple[str,...] | None" = None, **kw):
        super().__init__(**kw)
        self.file, self.reduce, self.columns = file, reduce, columns
        self.stats = tuple(stats) if stats is not None else None

    def slug(self) -> str:
        return "finalstate:" + self.file

    def label(self) -> str:
        which = "" if self.stats is None else " (%s only)" % "/".join(self.stats)
        return ("reduced " if self.reduce else "nodal ") + "final state of " + self.file + which


class Fingerprint(Check):
    """The state fingerprint Problem wrote at teardown.

    Args:
        index: which problem, for a script that builds several. 0 is the first one torn down.
        outdir: restrict to the fingerprint written in this output directory (a glob). For the
            scripts that set their own, several times per run.
        only / skip: dotted keys of the fingerprint to compare or to leave out, e.g.
            only=["params.r"], or skip=["ndof", "dofs.*.n"] for an adaptive script whose element
            count is not reproducible across platforms.
        gauge_free: dof GROUP name patterns (not dotted keys) whose absolute LEVEL is undetermined,
            so that only the gauge-invariant part of them is compared: each such group keeps its n
            and contributes a single "spread" = max - min, while its min, max, mean and l2 - all of
            which move with the level - are dropped.

            The case it exists for is the pressure of an incompressible flow with no Dirichlet
            pressure anywhere: the level is a free constant, and the solve lands wherever it lands.
            Measured on Multiple_Domains/falling_droplet.py, where between two runs on one machine
            every pressure group's min, max AND mean shifted by the same -6.3145163, the kinematic
            boundary condition's Lagrange multiplier (which carries pressure units) shifted by the
            same amount again, and each group's max - min was preserved exactly.

            This is strictly better than skipping those groups, which is what the first script with
            this shape had to do: a pressure that drifted in SHAPE rather than in level - the real
            regression one wants to catch - still shows up in the spread. A spread needs no scale
            rule of its own, being its own scale, so it is compared relatively like an l2.
        key_atol: {key pattern: absolute tolerance}, the Fingerprint analogue of Evolution's
            column_atol and for the same reason: a quantity whose error is not set by its own
            magnitude. The case it exists for is a field that is ZERO - the velocity of a motionless
            base state, which holds nothing but the Newton residual, so its stored 2e-11 and another
            platform's 2e-9 are the same answer and differ by 100% of themselves. A relative
            comparison cannot express that and the group's own extent does not help, being just as
            small. The pattern is matched against the dotted key (e.g. "dofs.*velocity*"); where
            several patterns match, the largest tolerance wins, and keys that match none keep the
            check's own atol.

            Preferred over skipping those groups, which stops checking them altogether: a velocity
            that became O(1) - the regression actually worth catching here - still fails against a
            floor of 1e-6, while it would pass unnoticed under a skip.
        eigenvalues_by_value: compare the spectrum as an unordered set rather than index by index.
            Each produced eigenvalue is moved to the index of the reference eigenvalue it lies
            nearest to, after which the comparison is the usual one - so a tolerance still has to
            be met, and only the ORDER is forgiven.

            The order is not a property of the problem. A conjugate pair is the clearest case:
            Temporal_ODEs/bifurcation_hopf_tracking_lorenz.py reported the Hopf frequency as
            eigenvalues.0.im = +12.0557990943 on the machine the reference was taken on and
            -12.0557990943 on macos-intel-x86_64, i.e. the same pair listed the other way round,
            which the index comparison called a 200 % error.
        abs_keys: dotted-key patterns compared by magnitude, |value|, on both sides - the
            Fingerprint analogue of Evolution's abs_columns, for the same reason and with the same
            caveat that it halves what the key says.

            Reach for this rather than eigenvalues_by_value when a conjugate pair is NOT both in
            the record. Temporal_ODEs/bifurcation_hopf_tracking_lorenz.py records the single
            tracked eigenvalue, [[0.0, 12.055799094324355]], so there is nothing to reorder: the
            Hopf tracker's augmented system converges with omega or with -omega (and the
            eigenvector conjugated), and both describe the same Hopf point. macos-intel-x86_64
            returned -12.0557990943 against the reference's +12.0557990943, agreeing on |omega| to
            twelve digits.
        eigenvalue_max_abs: drop eigenvalues of larger magnitude from BOTH sides before comparing.

            For a differential-algebraic system, whose algebraic constraints appear as "infinite"
            eigenvalues that the discretisation renders as some huge finite number. Those are a
            property of the conditioning, not of the physics, and - decisively - whether they are
            returned AT ALL depends on the eigensolver: on
            Temporal_ODEs/pendulum_lagrange_eigenvalues.py SLEPc returns all five (the physical
            pair at +-i plus artefacts at -4.1e5 and 2.1e5 +- 3.6e5i) while the built-in fallback
            returns only the two finite ones. So the index of the physical pair is not even stable
            in LENGTH, which is why selecting it by index could not work.
    """

    kind = "fingerprint"

    def __init__(self, index: int = 0, outdir: "str | None" = None,
                 only: "list[str] | None" = None, skip: "list[str] | None" = None,
                 gauge_free: "list[str] | None" = None, abs_keys: "list[str] | None" = None,
                 eigenvalues_by_value: bool = False,
                 eigenvalue_max_abs: "float | None" = None,
                 key_atol: "dict[str,float] | None" = None, **kw):
        super().__init__(**kw)
        self.index, self.outdir, self.only, self.skip = index, outdir, only, list(skip or [])
        self.gauge_free = list(gauge_free or [])
        self.abs_keys = list(abs_keys or [])
        self.eigenvalues_by_value = eigenvalues_by_value
        self.eigenvalue_max_abs = eigenvalue_max_abs
        self.key_atol = dict(key_atol or {})

    def slug(self) -> str:
        return "fingerprint:%s:%d" % (self.outdir or "", self.index)

    def label(self) -> str:
        gauge = "" if not self.gauge_free else " [%s by spread only]" % "/".join(self.gauge_free)
        # only=/skip= in the label, because a script may carry SEVERAL fingerprint checks of the
        # same index that differ in nothing else - langford_floquet.py keeps one for the orbit and
        # one for the parameter it stopped at - and two identically labelled mismatches in a log
        # cannot be told apart. Abbreviated, since some of these lists are long.
        for name, patterns in (("only", self.only), ("skip", self.skip)):
            if patterns:
                shown = ",".join(patterns[:2]) + (",..." if len(patterns) > 2 else "")
                gauge += " [%s %s]" % (name, shown)
        if self.abs_keys:
            gauge += " [|%s|]" % "/".join(self.abs_keys)
        if self.key_atol:
            gauge += " [atol %s]" % ",".join("%s=%g" % kv for kv in sorted(self.key_atol.items())[:2])
        if self.eigenvalue_max_abs is not None:
            gauge += " [|eigenvalue| <= %g]" % self.eigenvalue_max_abs
        if self.eigenvalues_by_value:
            gauge += " [eigenvalues by value]"
        return "state fingerprint" + (" of %s" % self.outdir if self.outdir else "") + \
               ("" if self.index == 0 else " (problem %d)" % self.index) + gauge


class Stdout(Check):
    """Numbers a script only prints.

    The last resort, for a script whose answer is neither in a file nor a global parameter. Brittle
    against a reworded print by construction, so prefer a Fingerprint wherever the number is a
    parameter or a dof.

    Args:
        pattern: a regular expression whose capture groups are read as floats, searched over the
            whole stdout. Every match is compared, in order.
    """

    kind = "stdout"

    def __init__(self, pattern: str, **kw):
        super().__init__(**kw)
        self.pattern = pattern

    def slug(self) -> str:
        return "stdout:" + self.pattern

    def label(self) -> str:
        return "printed numbers matching /%s/" % self.pattern


# ----------------------------------------------------------------------------------------------
# Comparing
# ----------------------------------------------------------------------------------------------

def _close(ref, got, rtol, atol) -> bool:
    if ref is None or got is None:
        return ref is got
    if isinstance(ref, bool) or isinstance(got, bool):
        return bool(ref) == bool(got)
    if isinstance(ref, str) or isinstance(got, str):
        return ref == got
    rf, gf = float(ref), float(got)
    if math.isnan(rf) or math.isnan(gf):
        # NaN is a value here, not a failure: the 1d text writers separate line segments with NaN
        # rows, and a reference NaN has to be matched by a produced NaN.
        return math.isnan(rf) and math.isnan(gf)
    if math.isinf(rf) or math.isinf(gf):
        return rf == gf
    return abs(gf - rf) <= atol + rtol * abs(rf)


def _deviation(ref, got) -> str:
    try:
        rf, gf = float(ref), float(got)
    except (TypeError, ValueError):
        return "expected %r, got %r" % (ref, got)
    rel = "" if rf == 0.0 else " (%+.3g relative)" % ((gf - rf) / rf)
    return "expected %.12g, got %.12g%s" % (rf, gf, rel)


class Outcome:
    """What one script's validation came to."""

    def __init__(self):
        self.ran: "list[str]" = []        # labels of the checks that compared something
        self.skipped: "list[str]" = []    # labels excused by skip_under
        self.problems: "list[str]" = []   # one line per mismatch or missing artefact

    @property
    def status(self) -> str:
        if self.problems:
            return "mismatch"
        if self.ran:
            return "ok"
        # Nothing compared. Either there is no reference data for this script yet, or every one of
        # its checks said skip_under this pass - a distinction worth keeping, since the first is a
        # gap to fill and the second is a deliberate statement about the script.
        return "skipped" if self.skipped else "no-reference"

    def summary(self) -> str:
        if self.problems:
            return "%d problem(s) in %d check(s)" % (len(self.problems), len(self.ran) + len(self.problems))
        parts = ["%d check(s)" % len(self.ran)] if self.ran else ["nothing to check"]
        if self.skipped:
            parts.append("%d skipped" % len(self.skipped))
        return ", ".join(parts)


# ----------------------------------------------------------------------------------------------
# Finding the artefacts a run left behind
# ----------------------------------------------------------------------------------------------

class RunArtifacts:
    """Everything one finished script left in the directory it ran in.

    Only what THIS run wrote: the harness runs every script of a folder with that folder as the
    working directory, and the output directories of earlier scripts are still lying around (only
    the one named after the script is deleted, and --keep-outdirs keeps even that). The mtime filter
    is the same one simulation_seconds() uses in the harness, and for the same reason.
    """

    def __init__(self, rundir: "str | Path", started_at: float, stdout: bytes = b""):
        self.rundir = Path(rundir)
        self.started_at = started_at
        self.stdout = stdout
        self.outdirs = self._find_outdirs()

    def _fresh(self, path: Path) -> bool:
        """Whether *path* was written after the script started.

        No slack at all, unlike simulation_seconds() in the harness, which allows a second: here
        a second is enough to read the PREVIOUS script's output as this one's. Several tutorials
        set their own output directories (time_stepping_schemes.py writes seven), and the harness
        only ever deletes the one named after the script, so those directories survive into the
        next script's run - which starts a fraction of a second later. With a second of slack,
        bifurcation_transcritital_arclength_eigen.py was credited with
        time_stepping_schemes.py's anharmonic_oscillator.txt and with its second problem's
        fingerprint. started_at is taken immediately before the subprocess starts, so anything this
        run wrote is strictly newer.
        """
        try:
            return path.stat().st_mtime >= self.started_at
        except OSError:
            return False

    def _find_outdirs(self) -> "list[Path]":
        found = []
        for keyfile in self.rundir.rglob(_KEYFILE):
            if self._fresh(keyfile):
                found.append(keyfile.parent)
        return sorted(found)

    def text_files(self) -> "list[Path]":
        """The data files of this run, as paths relative to the run directory.

        Housekeeping is left out the way tests/test_text_output_headers.py leaves it out: anything
        whose name starts with an underscore (_pyoomph_logfile.txt, _numerical_factors.txt,
        _pyoomph_run_.txt) and anything inside a _-prefixed directory (_ccode, _states, _plots).
        """
        out = []
        for outdir in self.outdirs:
            for path in sorted(outdir.rglob("*.txt")):
                rel = path.relative_to(self.rundir)
                if any(part.startswith("_") for part in rel.parts):
                    continue
                if self._fresh(path):
                    out.append(rel)
        return out

    def match_files(self, pattern: str) -> "list[Path]":
        """The data files matching a spec's glob, sorted by name.

        Matched against the path relative to the run directory, so a pattern can name the output
        directory when it has to; a pattern without a slash is matched against the basename alone,
        which is the common case and keeps the script's own stem out of the spec.
        """
        files = self.text_files()
        if "/" in pattern:
            return [f for f in files if fnmatch.fnmatch(f.as_posix(), pattern)
                    or fnmatch.fnmatch(f.as_posix(), "*/" + pattern)]
        return [f for f in files if fnmatch.fnmatch(f.name, pattern)]

    def fingerprints(self, outdir_pattern: "str | None" = None) -> "list[dict]":
        """The fingerprint records of this run, in the order the problems were torn down."""
        records = []
        for outdir in self.outdirs:
            path = outdir / _FINGERPRINT_FILE
            if not path.is_file() or not self._fresh(path):
                continue
            rel = outdir.relative_to(self.rundir).as_posix()
            if outdir_pattern is not None and not fnmatch.fnmatch(rel, outdir_pattern):
                continue
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        return records


# ----------------------------------------------------------------------------------------------
# Reading a pyoomph text file
# ----------------------------------------------------------------------------------------------

def _load_text(path: Path):
    """(column names, data) of a pyoomph text file.

    Spelled out here rather than delegating to pyoomph.utils.num_text_out.LoadedTextDataFile, which
    does exactly this and more, because **this module runs inside the harness process and that
    process must stay free of MPI**. Importing pyoomph initialises MPI, and MPI_Init sets some
    twenty PMIX_*/OMPI_* variables through C setenv() that Python's os.environ never sees but that
    exec() hands to every tested script - where the mpirun of --mpirun finds PMIX_NAMESPACE, decides
    it is already inside an MPI job and exits 1 without printing anything. See the note above
    _PETSC_PROBE in citools/test_all_tutorial_scripts.py, which keeps petsc4py out of this process
    for the same reason.

    The parsing rules are LoadedTextDataFile's: split the "#" header on TABS, which is what every
    pyoomph writer joins it with, falling back to whitespace for a file that has none (a column name
    written before UNIT_SEPARATOR_IN_FILES existed can contain a space, "power[kg m^2/s^3]"), and
    treat the trailing "@key=value" entries - which TextFileOutput appends for the time and the
    global parameters - as parameters rather than as columns.
    """
    import warnings

    import numpy
    with open(path) as f:
        header = f.readline().strip()
    headerless = not header.startswith("#")
    with warnings.catch_warnings():
        # A header and no rows is a legitimate state - a script that opened an output file and then
        # took a branch which writes nothing into it - and numpy warns about it. Every caller here
        # handles an empty table, and says something more useful about it than numpy does.
        warnings.simplefilter("ignore", UserWarning)
        data = numpy.loadtxt(path, ndmin=2)
    if data.size == 0:
        data = data.reshape((0, 0))
    if headerless:
        # Not every writer emits one: NumericalTextOutputFile takes header=None, and
        # utils/lyapunov.py's exponent file is written that way. Name the columns by position then,
        # so a spec can still select them - it just has to say column_2 rather than "z".
        return ["column_%d" % i for i in range(data.shape[1])], data
    body = header.strip("#").strip()
    names = [n.strip() for n in (body.split("\t") if "\t" in body else body.split()) if n.strip()]
    return names[:data.shape[1]], data


def _last_numbered(files: "list[Path]") -> Path:
    """The highest-numbered of TextFileOutput's <trunk>_%06d.txt files."""
    def number(path: Path) -> int:
        m = re.search(r"_(\d+)\.txt$", path.name)
        return int(m.group(1)) if m else -1
    return sorted(files, key=lambda f: (number(f), f.as_posix()))[-1]


def _reduce_column(values) -> dict:
    import numpy
    col = numpy.asarray(values, dtype=float)
    finite = col[~numpy.isnan(col)]
    if not len(finite):
        return {"n": int(len(col)), "n_finite": 0}
    return {"n": int(len(col)), "n_finite": int(len(finite)),
            "min": float(numpy.min(finite)), "max": float(numpy.max(finite)),
            "mean": float(numpy.mean(finite)),
            "l2": float(numpy.sqrt(numpy.sum(finite * finite)))}


# ----------------------------------------------------------------------------------------------
# Per-check generation and comparison
#
# Each check has a _gen_* that turns a finished run into the numbers that go into the repository,
# and a _cmp_* that compares a finished run against those numbers. They are deliberately a pair:
# whatever the generator decided (which rows, which matching mode) is recorded, so the comparison
# is not free to decide it differently on another machine.
# ----------------------------------------------------------------------------------------------

def _pick_rows(count: int) -> "list[int]":
    """At most MAX_REFERENCE_ROWS indices, spread over 0..count-1, always including the last."""
    if count <= MAX_REFERENCE_ROWS:
        return list(range(count))
    step = (count - 1) / float(MAX_REFERENCE_ROWS - 1)
    picked = sorted({int(round(i * step)) for i in range(MAX_REFERENCE_ROWS)} | {count - 1})
    return [i for i in picked if i < count]


def _abscissa_index(check, columns: "list[str]") -> int:
    if check.abscissa is None:
        return 0
    for i, name in enumerate(columns):
        if name == check.abscissa or name.startswith(check.abscissa):
            return i
    raise KeyError("no column '%s' in %s" % (check.abscissa, ", ".join(columns)))


def _compared_columns(check, columns: "list[str]", exclude: "set[int]" = frozenset()) -> "list[int]":
    if check.columns is None:
        return [i for i in range(len(columns)) if i not in exclude]
    out = []
    for want in check.columns:
        hits = [i for i, name in enumerate(columns) if name == want]
        if not hits:
            hits = [i for i, name in enumerate(columns) if name.startswith(want)]
        if len(hits) != 1:
            raise KeyError("'%s' matches %d columns of %s" % (want, len(hits), ", ".join(columns)))
        out.append(hits[0])
    return out


def _gen_evolution(check: Evolution, art: RunArtifacts) -> dict:
    import numpy
    files = art.match_files(check.file)
    if len(files) != 1:
        raise FileNotFoundError("'%s' matched %d files (%s)"
                                % (check.file, len(files), ", ".join(f.as_posix() for f in files) or "none"))
    columns, data = _load_text(art.rundir / files[0])
    xi = _abscissa_index(check, columns)
    data = check.window(data, xi)
    if not len(data):
        raise ValueError("no rows left to compare in " + files[0].as_posix()
                         + " once from_time/until_time are applied")
    cols = _compared_columns(check, columns, exclude={xi})
    if not cols:
        raise ValueError("nothing left to compare in %s once the abscissa '%s' is excluded"
                         % (files[0].as_posix(), columns[xi]))
    x = data[:, xi]
    monotonic = bool(numpy.all(numpy.diff(x) >= 0.0)) and len(numpy.unique(x)) > 1
    if check.match != "rows" and not monotonic:
        # Looking a value up, or interpolating on it, both need an abscissa that only grows.
        raise ValueError("the column '%s' of %s does not grow monotonically, so match='%s' cannot "
                         "work - use match=\"rows\""
                         % (columns[xi], files[0].as_posix(), check.match))
    rows = _pick_rows(len(data))
    if check.match == "exact":
        # Duplicated instants are what output_every_step=True produces, and a stored row at one of
        # them would be ambiguous on the way back. Prefer a neighbour that is unique.
        unique = set(numpy.flatnonzero(_unique_abscissa_mask(x)).tolist())
        rows = [r for r in rows if r in unique] or rows
    ref = {"kind": "evolution", "file": files[0].as_posix(),
           "abscissa": columns[xi], "columns": [columns[i] for i in cols],
           "match": check.match,
           "nrows": int(len(data)),
           "rows": [[float(data[r, xi])] + [float(data[r, i]) for i in cols] for r in rows]}
    if check.match == "rows":
        ref["row_indices"] = rows
    return ref


def _unique_abscissa_mask(x):
    """Rows whose abscissa value occurs exactly once in *x* (which must be sorted)."""
    import numpy
    mask = numpy.ones(len(x), dtype=bool)
    mask[:-1] &= x[1:] != x[:-1]
    mask[1:] &= x[1:] != x[:-1]
    return mask


def _cmp_evolution(check: Evolution, art: RunArtifacts, ref: dict, out: Outcome) -> None:
    import numpy
    files = art.match_files(check.file)
    if len(files) != 1:
        out.problems.append("%s: '%s' matched %d files, expected 1"
                            % (check.label(), check.file, len(files)))
        return
    columns, data = _load_text(art.rundir / files[0])
    try:
        xi = columns.index(ref["abscissa"])
        cols = [columns.index(want) for want in ref["columns"]]
    except ValueError:
        out.problems.append("%s: the columns changed - the reference wants %s, the file has %s"
                            % (check.label(), ", ".join([ref["abscissa"]] + ref["columns"]),
                               ", ".join(columns)))
        return
    data = check.window(data, xi)
    if not len(data):
        out.problems.append("%s: no rows left in %s once from_time/until_time are applied"
                            % (check.label(), files[0].as_posix()))
        return
    # A copy, explicitly: abs_columns below rewrites this array in place, and the reference dict is
    # the loaded JSON that the other checks of the same script still have to read.
    refrows = numpy.array(ref["rows"], dtype=float, copy=True)
    # The matching mode belongs to the REFERENCE, not to the spec: the generator stores
    # row_indices only for match="rows" and prefers rows with a unique abscissa only for
    # match="exact", so the two are a pair (see the section comment above). Changing match= in
    # specs.py therefore needs the reference regenerated, and saying so beats obeying the stored
    # mode silently - which is what happened once here: the spec was changed to match="rows", the
    # label dutifully printed "(rows)", and the comparison went on looking instants up.
    mode = ref.get("match", "exact")
    if check.match != mode:
        out.problems.append("%s: the spec asks for match=%r but this reference was generated with "
                            "match=%r, and the two store different things - regenerate it with "
                            "--update-validation"
                            % (check.label(), check.match, mode))
        return

    if mode == "rows":
        if len(data) != ref["nrows"]:
            out.problems.append("%s: %d rows, the reference was taken from %d - with a "
                                "non-monotonic abscissa the rows have to line up exactly"
                                % (check.label(), len(data), ref["nrows"]))
            return
        got = numpy.column_stack([data[ref["row_indices"], i] for i in cols])
    else:
        x = data[:, xi]
        order = numpy.argsort(x, kind="stable")
        x, rows_sorted = x[order], data[order]
        span = max(float(numpy.max(x) - numpy.min(x)), 1.0)
        if mode == "exact":
            # Looked up, not interpolated: the instants a script writes at are prescribed by the
            # script (run(endtime=..., numouts=...) hits them exactly), so a row that is not there
            # any more means the time stepping changed, which is itself worth reporting.
            idx = numpy.searchsorted(x, refrows[:, 0])
            idx = numpy.clip(idx, 0, len(x) - 1)
            left = numpy.clip(idx - 1, 0, len(x) - 1)
            take = numpy.where(numpy.abs(x[left] - refrows[:, 0])
                               <= numpy.abs(x[idx] - refrows[:, 0]), left, idx)
            off = numpy.abs(x[take] - refrows[:, 0])
            # Round-off by default, or the slip the spec allows; see time_tol.
            allowed = 1e-9 * span if check.time_tol is None else float(check.time_tol)
            if check.time_tol is not None and len(x) > 1:
                # A slip of half an output interval or more would let the "nearest" row be a
                # different row than the stored instant meant, and the comparison would then be
                # against the wrong data while reporting nothing. Refused rather than trusted.
                gap = float(numpy.min(numpy.diff(x))) if len(x) > 1 else 0.0
                if gap > 0.0 and allowed >= 0.5 * gap:
                    out.problems.append("%s: time_tol=%g is not below half the smallest output "
                                        "spacing (%g), so the nearest row is not necessarily the "
                                        "stored instant - lower it or use match=\"interp\""
                                        % (check.label(), allowed, gap))
                    return
            bad = numpy.flatnonzero(off > allowed)
            if len(bad):
                out.problems.append(
                    "%s: %d of %d stored instants do not occur in this run (worst: %s=%.12g is "
                    "%.3g away from the nearest row, allowed %.3g). The time stepping changed; if "
                    "the output times of this script are themselves adaptive, the check needs a "
                    "time_tol set from the slope, or match=\"interp\" and a tolerance that admits "
                    "the interpolation error"
                    % (check.label(), len(bad), len(refrows), ref["abscissa"],
                       refrows[bad[int(numpy.argmax(off[bad]))], 0], float(numpy.max(off)),
                       allowed))
                return
            got = numpy.column_stack([rows_sorted[take, i] for i in cols])
        else:
            lo, hi = float(x[0]), float(x[-1])
            want_lo, want_hi = float(numpy.min(refrows[:, 0])), float(numpy.max(refrows[:, 0]))
            if want_lo < lo - 1e-9 * span or want_hi > hi + 1e-9 * span:
                # numpy.interp clamps, so without this a run that stopped early would have its last
                # value compared against the whole tail of the reference, and pass.
                out.problems.append("%s: the evolution covers %.12g to %.12g, the reference needs "
                                    "%.12g to %.12g"
                                    % (check.label(), lo, hi, want_lo, want_hi))
                return
            # numpy.interp wants a strictly increasing abscissa, and output_every_step=True
            # produces the same instant twice. Keep the last row of each run of equal values: that
            # is the one written after the step completed.
            keep = numpy.ones(len(x), dtype=bool)
            keep[:-1] = x[1:] != x[:-1]
            got = numpy.column_stack([numpy.interp(refrows[:, 0], x[keep], rows_sorted[keep, i])
                                      for i in cols])

    # Columns named in abs_columns are compared by magnitude on BOTH sides. Done here rather than
    # when the reference is written, so that marking a column this way is a spec-side change like
    # skip= and only=: the stored record keeps the signs it was generated with and no reference has
    # to be regenerated to narrow what is being asked of it.
    unknown_atol = [c for c in check.column_atol if c not in ref["columns"]]
    if unknown_atol:
        out.problems.append("%s: column_atol names %s, which this reference does not compare (it "
                            "has %s)" % (check.label(), ", ".join(sorted(unknown_atol)),
                                         ", ".join(ref["columns"])))
        return
    if check.abs_columns:
        unknown = [c for c in check.abs_columns if c not in ref["columns"]]
        if unknown:
            out.problems.append("%s: abs_columns names %s, which this file does not have (it has %s)"
                                % (check.label(), ", ".join(unknown), ", ".join(ref["columns"])))
            return
        for c, name in enumerate(ref["columns"]):
            if name in check.abs_columns:
                refrows[:, c + 1] = numpy.abs(refrows[:, c + 1])
                got[:, c] = numpy.abs(got[:, c])

    # Each column is judged against ITS OWN RANGE over the stored rows, for the third time in this
    # module and for the same reason as the fingerprint's dof groups and FinalState's columns: a
    # physical quantity that passes through zero makes a relative comparison explode exactly where
    # it crosses. Measured on SpatioTemporal_PDEs/kuramoto_sivanshinsky_bifurcation.py: h_rms near
    # the fold is 0.00414 against a range of 0.321, and it moved by 8.6e-8 - 2.7e-7 of the range,
    # and 2.1e-5 of the value. A critical eigenvalue crossing zero is the same shape.
    # In "rows" mode the abscissa is compared as well, and that is not cosmetic: these files are
    # arclength continuations and sweeps, so their first column is the PARAMETER - r at a fold, Bo
    # of a hanging droplet, Wi of the viscoelastic cylinder - which is the answer the script exists
    # to produce. The other two modes USE the abscissa to line rows up, by a lookup or an
    # interpolation, so comparing it there would be circular; row matching lines rows up by index
    # and leaves the abscissa free, which until now meant it was compared in none of the 24 checks
    # that use this mode. The fingerprint pinned only its final value, never the curve.
    if mode == "rows":
        names = [ref["abscissa"]] + list(ref["columns"])
        refvals, gotvals = refrows, numpy.column_stack([data[ref["row_indices"], xi], got])
    else:
        names = list(ref["columns"])
        refvals, gotvals = refrows[:, 1:], got

    extents = [max(abs(float(refvals[:, c].min())), abs(float(refvals[:, c].max())))
               for c in range(len(names))]
    ranked: "list[tuple[float,str]]" = []
    for r in range(len(refrows)):
        for c, name in enumerate(names):
            tol = check.column_atol.get(name, check.atol) + check.rtol * extents[c]
            if not _close(refvals[r, c], gotvals[r, c], check.rtol, tol):
                # Ranked by excess over tolerance, for the same reason as in _cmp_fingerprint.
                excess = (abs(refvals[r, c] - gotvals[r, c]) / tol) if tol > 0 else float("inf")
                ranked.append((excess, "at %s=%.12g, %s: %s"
                               % (ref["abscissa"], refrows[r, 0], name,
                                  _deviation(refvals[r, c], gotvals[r, c]))))
    ranked.sort(key=lambda t: -t[0])
    worst = [m for _, m in ranked]
    if worst:
        out.problems.append("%s: %d of %d values differ\n        %s"
                            % (check.label(), len(worst), len(refrows) * len(names),
                               "\n        ".join(worst[:MAX_REPORTED_DIFFERENCES])
                               + ("\n        ... and %d more" % (len(worst) - MAX_REPORTED_DIFFERENCES)
                                  if len(worst) > MAX_REPORTED_DIFFERENCES else "")))


def _gen_finalstate(check: FinalState, art: RunArtifacts) -> dict:
    files = art.match_files(check.file)
    if not files:
        raise FileNotFoundError("'%s' matched no file" % check.file)
    path = _last_numbered(files)
    columns, data = _load_text(art.rundir / path)
    cols = _compared_columns(check, columns)
    ref = {"kind": "finalstate", "file": path.as_posix(), "reduce": bool(check.reduce),
           "columns": [columns[i] for i in cols], "nrows": int(len(data))}
    if check.reduce:
        ref["stats"] = {columns[i]: _reduce_column(data[:, i]) for i in cols}
    else:
        ref["values"] = [[float(data[r, i]) for i in cols] for r in range(len(data))]
    return ref


def _cmp_finalstate(check: FinalState, art: RunArtifacts, ref: dict, out: Outcome) -> None:
    files = art.match_files(check.file)
    if not files:
        out.problems.append("%s: '%s' matched no file" % (check.label(), check.file))
        return
    path = _last_numbered(files)
    columns, data = _load_text(art.rundir / path)
    missing = [name for name in ref["columns"] if name not in columns]
    if missing:
        out.problems.append("%s: the file no longer has the column(s) %s"
                            % (check.label(), ", ".join(missing)))
        return
    if ref.get("reduce", True):
        for name in ref["columns"]:
            got = _reduce_column(data[:, columns.index(name)])
            refstats = ref["stats"][name]
            # The column's own extent, for the same reason the fingerprint uses the dof group's:
            # min, max and mean carry the field's units, so judging one against ITS OWN magnitude is
            # hypersensitive wherever the column passes through zero. Measured on
            # Moving_Mesh/beads_on_string.py: the mean of normal_y is 7e-8 against an extent of
            # order 1, and it moved by 115 % of itself between two runs - which is nothing at all in
            # the field it belongs to. l2 keeps a relative comparison; its magnitude IS the scale.
            scale = max(abs(float(refstats.get("min", 0.0))), abs(float(refstats.get("max", 0.0))))
            for stat, want in sorted(refstats.items()):
                if check.stats is not None and stat not in check.stats:
                    continue
                extra = check.rtol * scale if stat in ("min", "max", "mean") else 0.0
                if stat not in got:
                    out.problems.append("%s: %s has no %s any more" % (check.label(), name, stat))
                elif not _close(want, got[stat], check.rtol, check.atol + extra):
                    out.problems.append("%s: %s %s: %s" % (check.label(), name, stat,
                                                           _deviation(want, got[stat])))
    else:
        if len(data) != ref["nrows"]:
            out.problems.append("%s: %d rows, the reference has %d"
                                % (check.label(), len(data), ref["nrows"]))
            return
        bad = 0
        for r, row in enumerate(ref["values"]):
            for c, name in enumerate(ref["columns"]):
                if not _close(row[c], data[r, columns.index(name)], check.rtol, check.atol):
                    bad += 1
                    if bad <= 8:
                        out.problems.append("%s: row %d, %s: %s"
                                            % (check.label(), r, name,
                                               _deviation(row[c], data[r, columns.index(name)])))
        if bad > 8:
            out.problems.append("%s: ... and %d further nodal values" % (check.label(), bad - 8))


# These two are recorded in a fingerprint so that a reader can tell which mode produced it, not so
# that they can be compared: the MPI pass runs the same script over four ranks on purpose, and the
# whole point of the per-dof-type reductions is that its answer is the serial one.
_FINGERPRINT_NEVER_COMPARED = ("mpi_size", "distributed")


def _flatten_fingerprint(record: dict) -> "dict[str,object]":
    """A fingerprint as dotted keys, which is what only=/skip= select on."""
    flat: "dict[str,object]" = {}
    for key in ("ndof", "time"):
        if key in record:
            flat[key] = record[key]
    for name, value in (record.get("params") or {}).items():
        flat["params." + name] = value
    for i, ev in enumerate(record.get("eigenvalues") or []):
        flat["eigenvalues.%d.re" % i] = ev[0]
        flat["eigenvalues.%d.im" % i] = ev[1]
    for name, stats in (record.get("dofs") or {}).items():
        for stat, value in stats.items():
            flat["dofs.%s.%s" % (name, stat)] = value
    return flat


def _apply_gauge_free(record: dict, patterns: "list[str]") -> dict:
    """*record* with each gauge-free dof group reduced to its invariant part.

    Applied to the reference and to the produced record alike, and at comparison time rather than
    when the reference is written - so marking a group gauge-free is a spec-side change like skip=
    and only=, and no reference has to be regenerated to narrow what is asked of it.
    """
    if not patterns:
        return record
    dofs = {}
    for name, stats in (record.get("dofs") or {}).items():
        if any(fnmatch.fnmatch(name, p) for p in patterns):
            kept = {}
            if "n" in stats:
                kept["n"] = stats["n"]
            if "min" in stats and "max" in stats:
                kept["spread"] = float(stats["max"]) - float(stats["min"])
            dofs[name] = kept
        else:
            dofs[name] = stats
    out = dict(record)
    out["dofs"] = dofs
    return out


def _drop_large_eigenvalues(record: dict, max_abs: "float | None") -> dict:
    """*record* without the eigenvalues of magnitude above *max_abs*; see eigenvalue_max_abs."""
    if max_abs is None:
        return record
    kept = [ev for ev in (record.get("eigenvalues") or [])
            if (float(ev[0]) ** 2 + float(ev[1]) ** 2) <= max_abs * max_abs]
    out = dict(record)
    out["eigenvalues"] = kept
    return out


def _match_eigenvalues_by_value(ref_record: dict, got_record: dict) -> dict:
    """*got_record* with its eigenvalues reordered to line up with the reference's by VALUE.

    Each reference eigenvalue takes the produced one nearest to it in the complex plane, in the
    reference's own order, and the surplus - a run that returned more eigenvalues than the
    reference holds - keeps its relative order behind them. Only the order is decided here: the
    comparison afterwards is the ordinary one, against the check's own tolerance, so this cannot
    turn a changed spectrum into a passing one. A genuinely moved eigenvalue is still matched to
    the reference entry it is closest to, and still has to agree with it.

    Greedy rather than a full assignment: the spectra involved are a handful of entries long, and
    a reference whose eigenvalues sit closely enough together for the greedy choice to differ from
    the optimal one is a reference that is not pinning them down separately anyway.
    """
    want = [(float(a), float(b)) for a, b in (ref_record.get("eigenvalues") or [])]
    got = list(got_record.get("eigenvalues") or [])
    if not want or not got:
        return got_record
    remaining = list(range(len(got)))
    order: "list[int]" = []
    for wr, wi in want:
        if not remaining:
            break
        best = min(remaining, key=lambda k: (float(got[k][0]) - wr) ** 2 + (float(got[k][1]) - wi) ** 2)
        remaining.remove(best)
        order.append(best)
    order.extend(remaining)
    out = dict(got_record)
    out["eigenvalues"] = [got[j] for j in order]
    return out


def _fingerprint_scales(record: dict) -> "dict[str,float]":
    """The scale each dof statistic should be judged against, by dotted key.

    min, max and mean carry the field's units, and comparing one of them against ITS OWN magnitude
    is hypersensitive exactly where a field passes through zero - which is most of them. A pressure
    is referenced to an arbitrary level, a symmetric velocity component has min = -max, so the
    statistic that happens to sit near zero gets a tolerance near zero with it.

    Measured case, Spatial_PDEs/stokes_flow_around_object.py over four ranks:
    liquid/liquid_sphere/pressure has min 9.6e-4 against max 3.0, i.e. the minimum is 0.03 % of the
    field's own range. The minimum moved by 1.9e-8 - six parts in a billion of the field's scale,
    which is the linear solver summing in another order - and that was 2e-5 of the value itself, so
    a 1e-5 relative check called it a mismatch.

    The scale is therefore the GROUP's: max(|min|, |max|) over the same dof type. l2 is left out
    deliberately - its magnitude IS the field's scale, so a relative comparison on it is already the
    right question, and it is the statistic that notices a field changing as a whole. Counts are
    exact and never scaled.
    """
    scales: "dict[str,float]" = {}
    for name, stats in (record.get("dofs") or {}).items():
        extent = max(abs(float(stats.get("min", 0.0))), abs(float(stats.get("max", 0.0))))
        if extent <= 0.0:
            continue
        for stat in ("min", "max", "mean"):
            if stat in stats:
                scales["dofs.%s.%s" % (name, stat)] = extent
    return scales


def _fingerprint_record(check: Fingerprint, art: RunArtifacts) -> dict:
    records = art.fingerprints(check.outdir)
    if len(records) <= check.index:
        raise FileNotFoundError(
            "the run left %d fingerprint record(s)%s, so there is no number %d. Is "
            "$PYOOMPH_VALIDATION_DUMP set for the script?"
            % (len(records), " for '%s'" % check.outdir if check.outdir else "", check.index))
    return records[check.index]


def _gen_fingerprint(check: Fingerprint, art: RunArtifacts) -> dict:
    return {"kind": "fingerprint", "record": _fingerprint_record(check, art)}


def _key_atol(check: "Fingerprint", key: str) -> float:
    """The absolute tolerance for one fingerprint key: check.key_atol if it matches, else atol.

    The largest matching pattern wins rather than the first, so that adding a broader pattern can
    only ever loosen a key and never silently tighten one that a narrower pattern already covered.
    """
    floors = [value for pattern, value in check.key_atol.items() if fnmatch.fnmatch(key, pattern)]
    return max(floors) if floors else check.atol


def _cmp_fingerprint(check: Fingerprint, art: RunArtifacts, ref: dict, out: Outcome) -> None:
    try:
        record = _fingerprint_record(check, art)
    except FileNotFoundError as e:
        out.problems.append("%s: %s" % (check.label(), e))
        return
    # A group whose level is a free constant keeps only its gauge-invariant part; see gauge_free.
    ref_record = _apply_gauge_free(ref["record"], check.gauge_free)
    got_record = _apply_gauge_free(record, check.gauge_free)
    # The eigenvalue selection happens on both sides, and the magnitude filter BEFORE the matching:
    # the artefacts eigenvalue_max_abs removes are exactly the ones that would otherwise be matched
    # against a physical eigenvalue when the two solvers return different numbers of them.
    ref_record = _drop_large_eigenvalues(ref_record, check.eigenvalue_max_abs)
    got_record = _drop_large_eigenvalues(got_record, check.eigenvalue_max_abs)
    if check.eigenvalues_by_value:
        got_record = _match_eigenvalues_by_value(ref_record, got_record)
    want = _flatten_fingerprint(ref_record)
    got = _flatten_fingerprint(got_record)
    # Keys named in abs_keys are compared by magnitude on BOTH sides, after flattening so that the
    # patterns match the same dotted keys only=/skip= use. Like them, this is a spec-side change:
    # the stored record keeps the sign it was generated with.
    if check.abs_keys:
        for flat in (want, got):
            for key, value in list(flat.items()):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if any(fnmatch.fnmatch(key, pattern) for pattern in check.abs_keys):
                    flat[key] = abs(value)
    # Judged against the field's scale rather than the statistic's own magnitude; see there.
    scales = _fingerprint_scales(ref_record)

    def selected(key: str) -> bool:
        if key in _FINGERPRINT_NEVER_COMPARED:
            return False
        if check.only is not None and not any(fnmatch.fnmatch(key, p) for p in check.only):
            return False
        return not any(fnmatch.fnmatch(key, p) for p in check.skip)

    keys = sorted(set(want) | set(got))
    # (severity, message), so that the truncation below keeps the WORST and not merely the
    # alphabetically first. Severity is how far past its own tolerance the difference is, which is
    # the only comparable measure here: these keys carry different units and different scales, and
    # a 2e-5 on a key judged against its group's extent can be a worse failure than a 2e-1 on one
    # judged against itself. Measured need for this: the cross-platform run of 12th October 2026
    # truncated five scripts, and rayleigh_plateau_pinchoff.py had 87 differences against a limit
    # of 40 - so the numbers a tolerance would have been set from were a lower bound of unknown
    # tightness, which is worse than no numbers at all.
    ranked: "list[tuple[float,str]]" = []
    for key in keys:
        if not selected(key):
            continue
        if key not in got:
            ranked.append((float("inf"), "%s is gone (the reference has %r)" % (key, want[key])))
        elif key not in want:
            ranked.append((float("inf"),
                           "%s appeared (%r), which the reference does not have" % (key, got[key])))
        else:
            atol = _key_atol(check, key)
            tol = atol + check.rtol * (scales.get(key, 0.0) or abs(float(want[key] or 0.0)))
            if not _close(want[key], got[key], check.rtol,
                          atol + check.rtol * scales.get(key, 0.0)):
                excess = abs(float(want[key]) - float(got[key])) / tol if tol > 0 else float("inf")
                ranked.append((excess, "%s: %s" % (key, _deviation(want[key], got[key]))))
    ranked.sort(key=lambda t: -t[0])
    problems = [m for _, m in ranked]
    if problems:
        out.problems.append("%s: %d difference(s)\n        %s"
                            % (check.label(), len(problems), "\n        ".join(problems[:MAX_REPORTED_DIFFERENCES])
                               + ("\n        ... and %d more" % (len(problems) - MAX_REPORTED_DIFFERENCES)
                                  if len(problems) > MAX_REPORTED_DIFFERENCES else "")))


def _stdout_matches(check: Stdout, art: RunArtifacts) -> "list[list[float]]":
    # Newlines normalised, because a Stdout pattern is anchored with (?m)^...$ and the child's
    # stdout is captured as raw bytes - on Windows that is CRLF, and re's $ matches BEFORE the \n
    # with the \r still in the way, so an anchored pattern matches nothing at all. Measured on the
    # tutorial CI run of 12th October 2026: Multicomponent_Flow/insoluble_surfactant_definition.py
    # and soluble_surfactants.py printed exactly the expected line on windows-msys2-ucrt64 and the
    # check reported "matched 0 time(s), the reference 1".
    #
    # splitlines() rather than a replace(): it also covers a lone \r and the other line separators
    # a decoded stream can carry, and the reference numbers themselves are unaffected either way.
    text = "\n".join(art.stdout.decode("utf-8", errors="replace").splitlines())
    found = []
    for m in re.finditer(check.pattern, text):
        groups = m.groups() if m.groups() else (m.group(0),)
        found.append([float(g) for g in groups])
    return found


def _gen_stdout(check: Stdout, art: RunArtifacts) -> dict:
    found = _stdout_matches(check, art)
    if not found:
        raise ValueError("/%s/ matched nothing in the output" % check.pattern)
    return {"kind": "stdout", "pattern": check.pattern, "matches": found}


def _cmp_stdout(check: Stdout, art: RunArtifacts, ref: dict, out: Outcome) -> None:
    found = _stdout_matches(check, art)
    if len(found) != len(ref["matches"]):
        out.problems.append("%s: matched %d time(s), the reference %d - a reworded print, or a "
                            "run that did something else"
                            % (check.label(), len(found), len(ref["matches"])))
        return
    for i, (want, got) in enumerate(zip(ref["matches"], found)):
        for j, (w, g) in enumerate(zip(want, got)):
            if not _close(w, g, check.rtol, check.atol):
                out.problems.append("%s: match %d, number %d: %s"
                                    % (check.label(), i + 1, j + 1, _deviation(w, g)))


_GENERATORS = {"evolution": _gen_evolution, "finalstate": _gen_finalstate,
               "fingerprint": _gen_fingerprint, "stdout": _gen_stdout}
_COMPARERS = {"evolution": _cmp_evolution, "finalstate": _cmp_finalstate,
              "fingerprint": _cmp_fingerprint, "stdout": _cmp_stdout}


# ----------------------------------------------------------------------------------------------
# Reference files
# ----------------------------------------------------------------------------------------------

def data_root() -> Path:
    return Path(__file__).resolve().parent / "data"


def gmsh_major() -> "int | None":
    """Major version of the gmsh this interpreter would import, or None without gmsh.

    Read from the package metadata rather than by importing gmsh: this module stays free of the
    heavy imports (see _load_text), and the tutorial scripts run under the same interpreter, so it
    is the gmsh that meshed them.
    """
    from importlib import metadata
    try:
        return int(metadata.version("gmsh").split(".")[0])
    except Exception:
        return None


def reference_variant(key: str) -> str:
    """"" for the plain reference.json, "gmsh5" etc. for a gmsh-version-dependent script on gmsh >= 5.

    See specs.GMSH_VERSION_DEPENDENT: only the scripts listed there have a variant at all.
    """
    from . import specs
    if key not in getattr(specs, "GMSH_VERSION_DEPENDENT", ()):
        return ""
    major = gmsh_major()
    return "gmsh%d" % major if major is not None and major >= 5 else ""


def reference_path(key: str) -> Path:
    """Where one script's reference numbers live. *key* is "Folder/script.py"."""
    folder, script = key.split("/", 1)
    variant = reference_variant(key)
    name = "reference.%s.json" % variant if variant else "reference.json"
    return data_root() / folder / Path(script).stem / name


def load_reference(key: str) -> "dict | None":
    path = reference_path(key)
    if not path.is_file():
        return None
    with open(path) as f:
        return json.load(f)


def _dump_reference(path: Path, payload: dict) -> None:
    """Write a reference file that can be read in a review.

    json.dump's own indentation puts every number of a time series on a line of its own, which
    turns a 64-row table into 400 lines that no reviewer reads. Each innermost list of numbers -
    one row of a table, one eigenvalue, one list of row indices - is therefore rendered on a single
    line, by substituting it in after the fact under a token that cannot occur in the data.
    """
    rendered: "dict[str,str]" = {}

    def mark(obj):
        if isinstance(obj, list) and obj and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in obj):
            token = "@@row%d@@" % len(rendered)
            rendered[token] = "[" + ", ".join(json.dumps(v) for v in obj) + "]"
            return token
        if isinstance(obj, list):
            return [mark(v) for v in obj]
        if isinstance(obj, dict):
            return {k: mark(v) for k, v in obj.items()}
        return obj

    text = json.dumps(mark(payload), indent=1, sort_keys=True)
    for token, line in rendered.items():
        text = text.replace('"' + token + '"', line)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(text + "\n")


# ----------------------------------------------------------------------------------------------
# What the harness calls
# ----------------------------------------------------------------------------------------------

def checks_for(key: str) -> "list[Check] | None":
    """The checks specified for one script, or None when it has no spec entry yet."""
    from . import specs
    return specs.VALIDATION.get(key)


def not_applicable_reason(key: str) -> "str | None":
    """Why this script cannot be validated at all, or None.

    A declared exemption (specs.NOT_APPLICABLE) is a finished answer and is reported separately from
    a script that simply has no entry yet - otherwise the one permanent case hides the growing ones.
    """
    from . import specs
    return getattr(specs, "NOT_APPLICABLE", {}).get(key)


def validate(key: str, art: RunArtifacts, pass_labels: "tuple[str,...]" = ()) -> Outcome:
    """Compare one finished run against the committed reference numbers."""
    out = Outcome()
    checks = checks_for(key)
    if not checks:
        return out
    reference = load_reference(key)
    if reference is None:
        return out
    for check in checks:
        if any(label in check.skip_under for label in pass_labels):
            out.skipped.append(check.label())
            continue
        ref = reference.get(check.slug())
        if ref is None:
            out.problems.append("%s: no reference numbers stored - regenerate with "
                                "--update-validation" % check.label())
            continue
        try:
            _COMPARERS[check.kind](check, art, ref, out)
        except Exception as e:
            out.problems.append("%s: could not be compared (%s: %s)"
                                % (check.label(), type(e).__name__, e))
        out.ran.append(check.label())
    return out


def update(key: str, art: RunArtifacts) -> "tuple[Outcome, Path | None]":
    """Regenerate one script's reference file from a finished run."""
    out = Outcome()
    checks = checks_for(key)
    if not checks:
        return out, None
    payload = {"_about": "Reference numbers for " + key + ", regenerated with "
                         "citools/test_all_tutorial_scripts.py --update-validation. "
                         "What is checked, and why each tolerance is what it is, lives in "
                         "citools/tutorial_validation/specs.py."}
    for check in checks:
        try:
            payload[check.slug()] = _GENERATORS[check.kind](check, art)
        except Exception as e:
            out.problems.append("%s: nothing recorded (%s: %s)" % (check.label(), type(e).__name__, e))
            continue
        out.ran.append(check.label())
    if not out.ran:
        return out, None
    path = reference_path(key)
    _dump_reference(path, payload)
    return out, path


def propose(key: str, art: RunArtifacts) -> str:
    """A ready-to-paste specs.py entry for a script that has none yet.

    This is what makes adding the remaining chapters cheap: it says which data files the run
    actually left behind and what the fingerprint has to offer, so the only judgement left is which
    of them is the meaningful quantity and how tight the tolerance can be.
    """
    lines = ['  "%s": [' % key]
    # One line per distinct CHECK, not per file. TextFileOutput writes one numbered file per output
    # step, and they all collapse onto the same "<trunk>_*.txt" glob, so a transient script with 200
    # outputs otherwise proposed the same FinalState two hundred times - which made the proposal
    # useless for exactly the chapters that have most of them.
    seen: "set[str]" = set()
    for rel in art.text_files():
        columns, data = [], None
        try:
            columns, data = _load_text(art.rundir / rel)
        except Exception as e:
            lines.append("      # %s could not be read (%s)" % (rel.as_posix(), e))
            continue
        name = rel.name if len([f for f in art.text_files() if f.name == rel.name]) == 1 else rel.as_posix()
        if not len(data):
            lines.append("      # %s: a header and no rows in this run, so there is nothing in it "
                         "to compare" % rel.as_posix())
            continue
        lines.append("      # %d row(s): %s" % (len(data), ", ".join(columns)))
        numbered = re.search(r"_\d+\.txt$", rel.name)
        if numbered:
            glob = re.sub(r"_\d+\.txt$", "_*.txt", name)
            if glob in seen:
                lines.pop()  # drop the "# N row(s)" line we just wrote for this duplicate
                continue
            seen.add(glob)
            lines.append('      FinalState("%s"),' % glob)
            continue
        if name in seen:
            lines.pop()
            continue
        seen.add(name)
        import numpy
        if not bool(numpy.all(numpy.diff(data[:, 0]) >= 0.0)):
            lines.append('      Evolution("%s", match="rows", reason="the first column does not '
                         'grow"),' % name)
            continue
        lines.append('      Evolution("%s"),' % name)
        # A row count that is not one more than a round number of outputs is the signature of
        # output_every_step=True on an ADAPTIVE time stepper, whose instants differ from one run to
        # the next. Say so here rather than let the recorded reference fail on the next machine.
        if len(data) > 1 and (len(data) - 1) % 10 and (len(data) - 1) % 100:
            lines.append("      #   ^ %d rows is not a round number of outputs. If this script's "
                         "output times are adaptive, this needs match=\"interp\" and an rtol "
                         "that admits the interpolation error" % len(data))
    records = art.fingerprints()
    for i, record in enumerate(records):
        flat = _flatten_fingerprint(record)
        params = [k for k in flat if k.startswith("params.")]
        lines.append("      # fingerprint %d: ndof=%s, %d dof type(s), %d parameter(s)%s, "
                     "%d eigenvalue(s)"
                     % (i, record.get("ndof"), len(record.get("dofs") or {}),
                        len(record.get("params") or {}),
                        (" (" + ", ".join(sorted(p[len("params."):] for p in params)) + ")") if params else "",
                        len(record.get("eigenvalues") or [])))
        lines.append("      Fingerprint(%s)," % ("" if i == 0 else "index=%d" % i))
    if not records:
        lines.append("      # no fingerprint: the script built no Problem, or it was not run with "
                     "$PYOOMPH_VALIDATION_DUMP")
    lines.append("  ],")
    return "\n".join(lines)
