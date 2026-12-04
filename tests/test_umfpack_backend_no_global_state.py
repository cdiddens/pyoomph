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

# Selecting the "umfpack" backend must not change scipy's process-wide spsolve default.
#
# It used to call scipy.sparse.linalg.use_solver(useUmfpack=True). The backend itself factorises with
# splu regardless, so the only effect was global: every later bare spsolve() in the process - in
# bifurcation_tools, and in tests - then demanded scikits.umfpack and raised "Scikits.umfpack not
# installed" where that package is absent. The nightly of 3rd December 2026 failed six
# test_viscoelastic_smooth_logconf cases this way, purely by test order.

import threading

import numpy
import scipy.sparse
import scipy.sparse.linalg
from scipy.sparse.linalg._dsolve import linsolve

from pyoomph import Problem
import pyoomph.solvers.scipy  # registers "superlu" and "umfpack"


def _flag():
    return getattr(linsolve.useUmfpack, "u", None)


def test_selecting_umfpack_leaves_spsolve_default_alone():
    # A fresh thread: scipy keeps the flag thread-local, so this starts from scipy's own default
    # whatever the rest of the session did on the main thread.
    out = {}

    def run():
        before = _flag()
        p = Problem()
        p.set_linear_solver("umfpack")
        out["before"], out["after"] = before, _flag()
        # The observable consequence: a bare spsolve still works without scikits.umfpack.
        A = scipy.sparse.csc_matrix(numpy.array([[4.0, 1.0], [1.0, 3.0]]))
        out["x"] = scipy.sparse.linalg.spsolve(A, numpy.array([1.0, 2.0]))

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert out["after"] == out["before"]
    assert numpy.allclose(out["x"], numpy.linalg.solve([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0]))
