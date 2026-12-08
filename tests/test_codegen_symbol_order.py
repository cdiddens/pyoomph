"""The generated code must not depend on what the process generated before it.

GiNaC orders the terms of a sum by the symbols' hash and serial, and a symbol's serial is the number of
symbols the process created before it. The initial-condition and Dirichlet-condition helpers used to
create their _x[i] arguments afresh for every element code, so one and the same initial condition
printed its terms in an order that depended on what had been generated earlier in the run: Tier-2
shadow mode of the JIT cache reported this as a MISMATCH, and the Tier-1 cache missed on it. The
arguments are now created once per process (pyoomph::expressions::position_arg / lagrangian_arg).

Each run below generates the same code in a fresh output directory, after a different number of
unrelated symbols has been created, and the generated C must be byte-identical. The hash of a serial
is not monotone in it, so before the fix each repetition was an independent chance to pick another
order of the three terms; six repetitions agreeing by chance is unlikely.
"""
import glob
import os
import re
import subprocess
import sys
import textwrap

import pytest

_SCRIPT = textwrap.dedent(r'''
    import glob, os, sys
    from pyoomph import *
    from pyoomph.expressions import *
    from pyoomph.meshes.simplemeshes import CuboidBrickMesh

    class Eqs(Equations):
        def define_fields(self):
            self.define_scalar_field("c", "C2")
        def define_residuals(self):
            c, w = var_and_test("c")
            self.add_residual(weak(c, w))

    class P(Problem):
        def define_problem(self):
            self.add_mesh(CuboidBrickMesh(N=1))
            x = var("coordinate")
            g = 0.3 + 1.7 * x[0] - 0.9 * x[1] + 0.6 * x[2]
            eqs = Eqs() + InitialCondition(c=g)
            eqs += DirichletBC(c=g) @ "left"
            self.add_equations(eqs @ "domain")

    root = sys.argv[1]
    for k in range(6):
        # unrelated symbols in between, so every generation starts from another serial
        _ = [var("dummy_%d_%d" % (k, j)) for j in range(7 * k + 3)]
        p = P()
        p.set_output_directory(os.path.join(root, "run%d" % k))
        p.quiet()
        p.initialise()
        p.release_memory() if hasattr(p, "release_memory") else None
''')


def _helper_bodies(path):
    """The emitted initial- and Dirichlet-condition helpers of one generated file."""
    text = open(path).read()
    out = []
    for m in re.finditer(r"static double Elemental(?:InitialConditions|DirichletConditions)\d*\(.*?\n\}\n", text, re.S):
        out.append(m.group(0))
    return out


def test_same_code_whatever_was_generated_before(tmp_path):
    env = dict(os.environ)
    env["PYOOMPH_JIT_CACHE_DIR"] = str(tmp_path / "jc")  # never read records of another run
    script = tmp_path / "gen.py"
    script.write_text(_SCRIPT)
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "out")], cwd=str(tmp_path), env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "shadow-mode MISMATCH" not in r.stdout + r.stderr
    files = [sorted(glob.glob(str(tmp_path / "out" / ("run%d" % k) / "**" / "*.c"), recursive=True)) for k in range(6)]
    if not files[0]:
        pytest.skip("this installation compiles to memory and writes no generated C to compare")
    assert all(len(f) == len(files[0]) for f in files)
    bodies0 = [_helper_bodies(f) for f in files[0]]
    assert any(any("_x[2]" in b for b in bs) for bs in bodies0), "the helpers under test were not found"
    for k in range(1, 6):
        for f0, fk, b0 in zip(files[0], files[k], bodies0):
            assert _helper_bodies(fk) == b0, "%s differs from %s" % (fk, f0)
