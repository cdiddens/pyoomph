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

"""problem.petsc_block_size: PETSc is told the per-node block size of the Jacobian and of field splits.

A wrong block size is accepted by PETSc without complaint and only makes BoomerAMG worse
(dev_docs/dof_ordering.md section 6.1), so these check the detection both ways: it finds the block
where there is one, and refuses where a Dirichlet condition, a vertex-only pressure or a row split
breaks it. The MPI tests run tests/mpi_petsc_block_size_worker.py replicated and with --distribute.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

petsc4py = pytest.importorskip("petsc4py")
from petsc4py import PETSc  # type:ignore  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from block_size_cases import Beam, Cavity, tip_deflection  # noqa: E402

# BoomerAMG where PETSc has hypre, else PETSc's own GAMG. Both coarsen per node once the block size is
# declared. The fallback is not cosmetic: the nightly runs pytest against the complex PETSc build, which
# has no hypre, and with a hypre-only skip every test here went unrun there (2026-12-09). GAMG measured
# 42 -> 30 iterations on the N=6 beam of the payoff test, BoomerAMG 20 -> 12 at N=8.
if PETSc.Sys.hasExternalPackage("hypre"):
    _AMG_PC = dict(pc_type="hypre", pc_hypre_type="boomeramg")
else:
    _AMG_PC = dict(pc_type="gamg")
_AMG = dict(ksp_type="cg", ksp_rtol=1e-10, ksp_norm_type="unpreconditioned", **_AMG_PC)
_STOKES = dict(ksp_type="fgmres", ksp_rtol=1e-10, ksp_atol=1e-12, pc_type="fieldsplit",
               pc_fieldsplit_type="schur", pc_fieldsplit_schur_fact_type="full",
               pc_fieldsplit_schur_precondition="selfp", fieldsplit_u_ksp_type="preonly",
               **{"fieldsplit_u_" + k: v for k, v in _AMG_PC.items()},
               fieldsplit_p_ksp_type="preonly", fieldsplit_p_pc_type="jacobi")


@pytest.fixture
def petsc_options():
    """Set PETSc options for one test and take them out of the global database afterwards."""
    keys = []

    def set_(opts):
        for k, v in opts.items():
            PETSc.Options()[k] = v
            keys.append(k)
    yield set_
    for k in keys:
        PETSc.Options().delValue(k)


def _solve(p, tmp_path, name, **kw):
    p.set_output_directory(str(tmp_path / name))
    p.quiet()
    p.set_linear_solver("petsc")
    for k, v in kw.items():
        setattr(p, k, v)
    p.__enter__()
    p.initialise()
    p.solve()
    return p


def _done(p):
    p.__exit__(None, None, None)


@pytest.mark.parametrize("dim", [2, 3])
def test_vector_field_gets_its_dimension_as_block_size(dim, tmp_path, petsc_options):
    petsc_options(_AMG)
    p = _solve(Beam(dim=dim, N=3), tmp_path, "b", apply_Dirichlet_BCs_by_dof_removing=False)
    try:
        assert p._dof_block_size([], 0, p.ndof(), False) == (dim, "")
        assert p.get_la_solver().petsc_mat.getBlockSize() == dim
    finally:
        _done(p)


def test_a_symmetry_plane_with_dof_removal_has_no_block_size(tmp_path, petsc_options):
    # u_y pinned on "bottom" and removed from the dofs: those nodes carry two of three components.
    petsc_options(_AMG)
    p = _solve(Beam(dim=3, N=3, symmetry_plane=True), tmp_path, "b")
    try:
        bs, reason = p._dof_block_size([], 0, p.ndof(), False)
        assert bs == 1 and "different numbers" in reason
        assert p.get_la_solver().petsc_mat.getBlockSize() == 1
    finally:
        _done(p)


def test_a_full_clamp_with_dof_removal_keeps_the_block_size(tmp_path, petsc_options):
    # Removing all three components of a node removes a whole block: the stride survives.
    petsc_options(_AMG)
    p = _solve(Beam(dim=3, N=3, symmetry_plane=False), tmp_path, "b")
    try:
        assert p.get_la_solver().petsc_mat.getBlockSize() == 3
    finally:
        _done(p)


def test_hanging_nodes_do_not_break_the_block(tmp_path, petsc_options):
    petsc_options(_AMG)
    p = Beam(dim=2, N=4, symmetry_plane=True, adaptive=True)
    p.max_refinement_level = 4
    p.max_permitted_error, p.min_permitted_error = 1e-2, 1e-3
    p.apply_Dirichlet_BCs_by_dof_removing = False
    p.set_output_directory(str(tmp_path / "h"))
    p.quiet()
    p.set_linear_solver("petsc")
    with p:
        p.solve(spatial_adapt=2)
        assert any(n.is_hanging() for n in p.get_mesh("domain").nodes())
        assert p.get_la_solver().petsc_mat.getBlockSize() == 2


def test_the_block_size_pays_off_and_changes_nothing_else(tmp_path, petsc_options):
    petsc_options(_AMG)
    res = {}
    for arm, setting in (("off", None), ("auto", "auto")):
        p = _solve(Beam(dim=3, N=6), tmp_path, arm, apply_Dirichlet_BCs_by_dof_removing=False,
                   petsc_block_size=setting)
        try:
            s = p.get_la_solver()
            res[arm] = (s.petsc_mat.getBlockSize(), s.ksp.getIterationNumber(), tip_deflection(p))
        finally:
            _done(p)
    assert res["off"][0] == 1 and res["auto"][0] == 3
    # Measured 20 -> 12 at N=8 and 35 -> 12 at N=16 (dev_docs/dof_ordering.md 6.3).
    assert res["auto"][1] < 0.8 * res["off"][1], res
    assert res["auto"][2] == pytest.approx(res["off"][2], rel=1e-8)


def test_an_explicit_block_size_is_checked(tmp_path, petsc_options):
    petsc_options(_AMG)
    p = Beam(dim=3, N=2)
    p.set_output_directory(str(tmp_path / "b"))
    p.quiet()
    p.set_linear_solver("petsc")
    p.apply_Dirichlet_BCs_by_dof_removing = False
    p.petsc_block_size = 2
    with p:
        p.initialise()
        with pytest.raises(RuntimeError, match="petsc_block_size=2 does not hold"):
            p.solve()
    p = _solve(Beam(dim=3, N=2), tmp_path, "c", apply_Dirichlet_BCs_by_dof_removing=False, petsc_block_size=3)
    try:
        assert p.get_la_solver().petsc_mat.getBlockSize() == 3
    finally:
        _done(p)


def test_none_declares_nothing(tmp_path, petsc_options):
    petsc_options(_AMG)
    p = _solve(Beam(dim=3, N=2), tmp_path, "b", apply_Dirichlet_BCs_by_dof_removing=False, petsc_block_size=None)
    try:
        assert p.get_la_solver().petsc_mat.getBlockSize() == 1
    finally:
        _done(p)


def test_a_direct_solve_is_left_alone(tmp_path):
    # Under "auto" a plain LU does not even look: a block size buys a factorisation nothing.
    p = _solve(Beam(dim=3, N=2), tmp_path, "b", apply_Dirichlet_BCs_by_dof_removing=False)
    try:
        assert p.get_la_solver().petsc_mat.getBlockSize() == 1
        assert not p._get_align_row_split_to_nodes()
    finally:
        _done(p)


def test_stokes_has_no_matrix_block_size_but_a_velocity_one(tmp_path, petsc_options):
    petsc_options(_STOKES)
    res = {}
    for arm, setting in (("off", None), ("auto", "auto")):
        p = Cavity(N=12)
        p.petsc_fieldsplit = {"domain/velocity_*": "u", "domain/pressure": "p"}
        p = _solve(p, tmp_path, arm, petsc_block_size=setting)
        try:
            s = p.get_la_solver()
            bs, reason = p._dof_block_size([], 0, p.ndof(), False)
            assert bs == 1 and "different numbers" in reason  # the pressure lives on vertices only
            assert s.petsc_mat.getBlockSize() == 1
            res[arm] = (s._dofs_to_field_info[2]["u"].getBlockSize(), s._dofs_to_field_info[2]["p"].getBlockSize(),
                        s.ksp.getIterationNumber())
        finally:
            _done(p)
    assert res["off"][:2] == (1, 1) and res["auto"][:2] == (2, 1)
    assert res["auto"][2] < res["off"][2], res  # measured 134 -> 45 at N=32


# ------------------------------------------------------------------------------------------------
# MPI: replicated and --distribute
# ------------------------------------------------------------------------------------------------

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


_WORKER = os.path.join(_HERE, "mpi_petsc_block_size_worker.py")


def _run(tmp_path, case, nproc=None, distribute=False):
    cmd = ([] if nproc is None else ["mpirun", "-n", str(nproc)]) + [sys.executable, _WORKER, "--case", case,
                                                                      "--outdir", str(tmp_path)]
    if nproc is not None:
        cmd += ["--mpi-output=all"]
    if distribute:
        cmd += ["--distribute"]
    env = dict(os.environ)
    ompi_tmp = os.path.join(str(tmp_path), "_ompi_session")  # see test_mpi_eigen_adapt._run_mpi
    os.makedirs(ompi_tmp, exist_ok=True)
    env["TMPDIR"] = ompi_tmp
    proc = subprocess.run(cmd, cwd=_HERE, capture_output=True, text=True, timeout=900, env=env)
    out = []
    for line in proc.stdout.splitlines():
        if "PYOOMPH_MPI_RESULT " in line:
            out.append(json.loads(line[line.index("PYOOMPH_MPI_RESULT ") + 19:]))
    assert out, "no result (exit %d)\n%s\n%s" % (proc.returncode, proc.stdout[-3000:], proc.stderr[-3000:])
    for r in out:
        assert "error" not in r, "rank %d: %s\n%s" % (r["rank"], r["error"], r.get("traceback", ""))
    assert len(out) == (nproc or 1)
    return out


_SERIAL = {}


@pytest.mark.slow
@pytest.mark.skipif(_mpi_reason() is not None, reason=str(_mpi_reason()))
@pytest.mark.parametrize("case", ["beam_kept", "beam_explicit", "stokes"])
@pytest.mark.parametrize("nproc", [2, 3])
@pytest.mark.parametrize("distribute", [False, True])
def test_mpi_matches_serial(case, nproc, distribute, tmp_path):
    if case not in _SERIAL:
        _SERIAL[case] = _run(tmp_path / "serial", case)[0]
    ref = _SERIAL[case]
    ranks = _run(tmp_path / "mpi", case, nproc, distribute)
    rows = 0
    for r in sorted(ranks, key=lambda r: r["first_row"]):
        assert r["distributed"] == distribute
        assert r["first_row"] == rows, "the ranks' row ranges are not contiguous"
        rows += r["nrow_local"]
        assert r["bs"] == ref["bs"], (r, ref)
        # PETSc would have refused a range that is not whole blocks, but say it plainly.
        assert r["nrow_local"] % r["bs"] == 0 and r["first_row"] % r["bs"] == 0
        if case == "stokes":
            assert r["u_is_bs"] == 2
        # The beam agrees to twelve digits in every mode. Stokes is an fgmres around a Schur complement
        # with an inner AMG on the velocity, and its fingerprint is dominated by the lid-corner
        # pressure: measured 3.5e-6 relative at 3 ranks distributed, 2e-7 replicated.
        tol = 2e-5 if case == "stokes" else 1e-9
        assert r["fingerprint"] == pytest.approx(ref["fingerprint"], rel=tol)
        assert abs(r["iters"] - ref["iters"]) <= 4, (r["iters"], ref["iters"])
    assert rows == ref["ndof"]
