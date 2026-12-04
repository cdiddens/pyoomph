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


# Units in atan2(y, x).
#
# atan2 is dimensionless and invariant under scaling both arguments by the same positive factor, so
# y and x may carry any unit as long as it is the same one, just like for minimum()/maximum().

import math

import pytest

from pyoomph import ODEEquations, Problem, _pyoomph
from pyoomph.expressions import atan2, var, var_and_test
from pyoomph.expressions.units import meter, milli, second


def _split(expression):
    """(factor, unit, rest) of the unit split, as the code generation would perform it."""
    factor, unit, rest, success = _pyoomph.GiNaC_collect_units(expression)
    assert success, "units and rest are not separable in " + str(expression)
    return factor, unit, rest


def test_common_unit_cancels():
    x, y = var("x"), var("y")
    factor, unit, rest = _split(atan2(y * meter, x * meter))
    assert (factor * unit - 1).is_zero()
    # the common scale is divided out of both arguments, which leaves the angle unchanged
    _, _, rest_mm = _split(atan2(y * milli * meter, x * milli * meter))
    assert (rest - atan2(y, x)).is_zero()
    assert (rest_mm - atan2(y, x)).is_zero()


def test_quadrant_survives_normalization():
    """Only positive factors are divided out, so the signs of both arguments, i.e. the quadrant, are kept."""
    y = var("y")
    _, _, rest = _split(atan2(y * meter, -2 * meter))
    assert (rest - atan2(y / 2, -1)).is_zero()


def test_zero_argument_takes_any_unit():
    x = var("x")
    factor, unit, rest = _split(atan2(0, x * meter))
    assert (factor * unit - 1).is_zero()


def test_nonmatching_units_are_rejected():
    x, y = var("x"), var("y")
    with pytest.raises(RuntimeError, match="Nonmatching units"):
        _split(atan2(y * meter, x * second))


class _Angle(ODEEquations):
    def __init__(self, y, x):
        super().__init__()
        self.y, self.x = y, x

    def define_fields(self):
        self.define_ode_variable("phi")

    def define_residuals(self):
        phi, phi_test = var_and_test("phi")
        self.add_residual((phi - atan2(self.y, self.x)) * phi_test)


class _AngleProblem(Problem):
    def __init__(self, y, x):
        super().__init__()
        self.y, self.x = y, x

    def define_problem(self):
        self.add_equations(_Angle(self.y, self.x) @ "ode")


@pytest.mark.parametrize("y,x", [(1.0, 2.0), (1.0, -2.0), (-3.0, -0.5)])
def test_compiled_dimensional_atan2(tmp_path, y, x):
    with _AngleProblem(y * milli * meter, x * milli * meter) as problem:
        problem.set_output_directory(str(tmp_path))
        problem.solve()
        assert float(problem.get_ode("ode").get_value("phi")) == pytest.approx(math.atan2(y, x), rel=1e-12)
