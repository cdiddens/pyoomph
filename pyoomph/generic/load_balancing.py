from __future__ import annotations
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
from __future__ import annotations

"""Options of the automatic load balancing in :py:meth:`~pyoomph.generic.problem.Problem.run`."""


class LoadBalancing:
    """When :py:meth:`~pyoomph.generic.problem.Problem.run` repartitions a distributed problem.

    Spatial adaptivity concentrates elements on some processes; balancing moves them, without changing
    the solution. It only does something under ``--distribute`` on more than one process::

        problem.run(10, outstep=0.1, spatial_adapt=1, load_balance=LoadBalancing(every=20, max_imbalance=1.5))

    Args:
        every: Check the balance after this many accepted time steps (counted over all ``run`` calls).
        max_imbalance: Balance only if the busiest process has more than this many times the mean number
            of elements (see :py:meth:`~pyoomph.generic.problem.Problem.get_load_imbalance`); 1 is
            perfectly balanced. With ``None``, every check balances.
    """
    def __init__(self, every: int = 10, max_imbalance: float | None = 1.25):
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError("LoadBalancing: every must be an integer >= 1, got " + repr(every))
        if max_imbalance is not None and not float(max_imbalance) > 1:
            raise ValueError("LoadBalancing: max_imbalance must be larger than 1 (or None to balance at "
                             "every check), got " + repr(max_imbalance))
        self.every = every
        self.max_imbalance = None if max_imbalance is None else float(max_imbalance)

    @staticmethod
    def from_argument(arg: "bool | LoadBalancing | None") -> "LoadBalancing | None":
        """The policy meant by a ``load_balance=`` argument, ``None`` if it is off."""
        if arg is None or arg is False:
            return None
        if arg is True:
            return LoadBalancing()
        if isinstance(arg, LoadBalancing):
            return arg
        raise TypeError("load_balance must be True, False or a LoadBalancing object, got " + repr(arg))

    def __repr__(self) -> str:
        return "LoadBalancing(every=%r, max_imbalance=%r)" % (self.every, self.max_imbalance)
