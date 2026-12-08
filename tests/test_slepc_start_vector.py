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

"""A complex start vector for SLEPc on a real or a complex PETSc build.

refine_eigenfunction(use_startvector=True) hands the previous eigenvector to SLEPc as its initial
space. That vector is complex even for a real pencil, and a REAL PETSc build cannot take it:
Vec.createWithArray raised "Cannot cast array data from dtype('complex128') to dtype('float64')", so
the whole refine failed. On a real build it is now passed as its real and imaginary parts
(SlepcEigenSolver._initial_space_rows); a complex build keeps the vector as it is.
"""

import os
import sys
import types

import numpy
import pytest

petsc4py = pytest.importorskip("petsc4py")
pytest.importorskip("slepc4py")

import pyoomph.solvers.petsc as pyoomph_petsc  # noqa: E402
from pyoomph.solvers.petsc import SlepcEigenSolver  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(monkeypatch, scalar, v0, ncv=10):
    monkeypatch.setattr(pyoomph_petsc, "PETSc", types.SimpleNamespace(ScalarType=scalar))
    return SlepcEigenSolver._initial_space_rows(v0, ncv)


def test_real_build_splits_a_complex_vector(monkeypatch):
    v = numpy.array([1 + 2j, -3 + 0.5j, 0.25 - 1j])
    rows = _rows(monkeypatch, numpy.float64, v)
    assert len(rows) == 2
    assert all(not numpy.iscomplexobj(r) for r in rows)
    numpy.testing.assert_array_equal(rows[0], v.real)
    numpy.testing.assert_array_equal(rows[1], v.imag)


def test_real_build_drops_a_zero_imaginary_part(monkeypatch):
    v = numpy.array([1.0, -2.0, 3.0], dtype=complex)
    rows = _rows(monkeypatch, numpy.float64, v)
    assert len(rows) == 1
    numpy.testing.assert_array_equal(rows[0], v.real)
    # A purely imaginary vector keeps only its imaginary part.
    rows = _rows(monkeypatch, numpy.float64, 1j * v.real)
    assert len(rows) == 1
    numpy.testing.assert_array_equal(rows[0], v.real)


def test_real_build_caps_the_split_stack_at_ncv(monkeypatch):
    stack = numpy.array([[1 + 1j, 2 - 1j], [3 + 1j, 4 + 2j], [5 - 1j, 6 + 1j]])
    rows = _rows(monkeypatch, numpy.float64, stack, ncv=4)
    assert len(rows) == 4
    numpy.testing.assert_array_equal(rows[2], stack[1].real)


def test_complex_build_keeps_the_vector(monkeypatch):
    v = numpy.array([1 + 2j, -3 + 0.5j])
    rows = _rows(monkeypatch, numpy.complex128, v)
    assert len(rows) == 1 and rows[0] is v
    stack = numpy.array([v, 2 * v, 3 * v])
    assert len(_rows(monkeypatch, numpy.complex128, stack, ncv=2)) == 2


def test_refine_eigenfunction_with_a_start_vector(tmp_path):
    # End to end on whichever PETSc build is installed: this raised on a real one.
    sys.path.insert(0, _HERE)
    try:
        import mpi_eigen_adapt_worker
        res = mpi_eigen_adapt_worker.solve_case(case="cartesian", N=6, numadapt=1,
                                                outdir=str(tmp_path / "out"))
    finally:
        sys.path.remove(_HERE)
    assert numpy.isfinite(res["eval_re"]) and numpy.isfinite(res["eval_im"])
    assert res["evect_len"] == res["ndof"] > res["ndof_before"]
