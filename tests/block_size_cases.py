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

"""Problems shared by test_petsc_block_size.py and its MPI worker (dev_docs/dof_ordering.md section 6).

Linear elasticity, one C1 vector field, clamped at "left", with an optional symmetry plane that pins
only u_y on "bottom" - the condition that breaks a per-node block when Dirichlet dofs are removed
(dof_ordering.md 6.1). And Stokes on Taylor-Hood, whose whole matrix has no block size but whose
velocity split does.
"""
from pyoomph import *
from pyoomph.expressions import *
from pyoomph.meshes.simplemeshes import CuboidBrickMesh, RectangularQuadMesh
from pyoomph.equations.navier_stokes import StokesEquations


class LinearElasticity(Equations):
    def __init__(self, E=1.0, nu=0.3, gravity=None, space="C1"):
        super().__init__()
        self.E, self.nu, self.gravity, self.space = E, nu, gravity, space

    def define_fields(self):
        self.define_vector_field("u", self.space)

    def define_residuals(self):
        u, v = var_and_test("u")
        mu = self.E / (2 * (1 + self.nu))
        lam = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
        eps = sym(grad(u))
        sigma = 2 * mu * eps + lam * trace(eps) * identity_matrix()
        self.add_weak(sigma, grad(v))
        if self.gravity is not None:
            self.add_weak(-self.gravity, v)


class Beam(Problem):
    def __init__(self, dim=3, N=6, symmetry_plane=True, space="C1", adaptive=False):
        super().__init__()
        self.dim, self.N, self.symmetry_plane, self.space = dim, N, symmetry_plane, space
        self.adaptive = adaptive

    def define_problem(self):
        if self.dim == 3:
            self += CuboidBrickMesh(size=[2, 1, 1], N=[2 * self.N, self.N, self.N])
            g = vector(0, 0, -0.01)
        else:
            self += RectangularQuadMesh(size=[2, 1], N=[2 * self.N, self.N])
            g = vector(0, -0.01)
        eqs = LinearElasticity(gravity=g, space=self.space)
        clamp = {"u_x": 0, "u_y": 0}
        if self.dim == 3:
            clamp["u_z"] = 0
        eqs += DirichletBC(**clamp) @ "left"
        if self.symmetry_plane:
            eqs += DirichletBC(u_y=0) @ "bottom"
        if self.adaptive:
            eqs += SpatialErrorEstimator(u=1)
        self += eqs @ "domain"


class Cavity(Problem):
    def __init__(self, N=8):
        super().__init__()
        self.N = N

    def define_problem(self):
        self += RectangularQuadMesh(N=self.N)
        eqs = StokesEquations(dynamic_viscosity=1)
        eqs += DirichletBC(velocity_x=0, velocity_y=0) @ ["left", "right", "bottom"]
        eqs += DirichletBC(velocity_x=1, velocity_y=0) @ "top"
        eqs += DirichletBC(pressure=0) @ "bottom"
        self += eqs @ "domain"


def tip_deflection(problem):
    m = problem.get_mesh("domain")
    iu = m.get_nodal_field_indices()
    comp = "u_z" if problem.dim == 3 else "u_y"
    best = None
    for n in m.nodes():
        if abs(n.x(0) - 2) < 1e-10:
            val = n.value(iu[comp])
            best = val if best is None else min(best, val)
    return best
