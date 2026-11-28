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

# Position derivatives of the element size symbols (element_size_Eulerian, element_length_h and their
# cartesian_ variants) on a moving mesh.
#
# These sizes are not assembled per integration point. BulkElementBase::fill_shape_info_element_sizes
# integrates them over the element up front, together with their derivatives w.r.t. the nodal
# coordinates. That derivative loop once evaluated every knot with integration index 0, so each knot's
# d(w J)/dX carried the weight w_0 instead of w_ipt. The value used the right weight, so the Jacobian
# was wrong as soon as the quadrature weights were unequal (3x3 Gauss on Q2, simplices, bricks), and
# correct on Q1 (2x2 Gauss, all weights 1). The most visible consequence was the SUPG tau
# (ViscoelasticEquations, scalar transport stabilization), whose position Jacobian was off by a few
# percent, enough to make Newton stall on a fast moving mesh.
#
# Three related defects in the same loop are covered here too:
#  * the coordinate-system weighted size (axisymmetric 2*pi*r) used int_pt_weight[0], which at that
#    point still held a value from the previous element;
#  * an interface asking for its bulk element's size (domain="..") filled one shape buffer and read
#    the sensitivities from another, stale one;
#  * the analytic Hessian of the coordinate-system weighted size missed one of the two cross terms.
#
# Every test uses a distorted mesh and non-trivial nodal values, so that no term vanishes by symmetry.

import pytest

from pyoomph import *
from pyoomph.expressions import *
from pyoomph.meshes.simplemeshes import RectangularQuadMesh, CuboidBrickMesh
from pyoomph.equations.ALE import LaplaceSmoothedMesh


SIZE_SYMBOLS = ["cartesian_element_size_Eulerian", "cartesian_element_length_h",
                "element_size_Eulerian", "element_length_h"]


class _SizeCarrier(Equations):
    """A scalar u whose residual depends nonlinearly on u and on the element size S."""

    def __init__(self, size_symbol: str, space="C2"):
        super().__init__()
        self.size_symbol = size_symbol
        self.space = space

    def define_fields(self):
        self.define_scalar_field("u", self.space)

    def define_residuals(self):
        u, v = var_and_test("u")
        S = var(self.size_symbol)
        self.add_residual(weak(u - S * (1 + u ** 2) - S ** 2, v) + weak(S * grad(u), grad(v)))


class _BulkSizeOnInterface(InterfaceEquations):
    """An interface residual that uses the size of the attached bulk element."""

    def define_residuals(self):
        u, v = var_and_test("u", domain="..")
        h = var("cartesian_element_length_h", domain="..")
        self.add_residual(weak(h * (1 + u ** 2), v))


def _distort(mesh, dim):
    for n in mesh.nodes():
        a, b = n.x(0), n.x(1)
        n.set_x(0, a + 0.30 * a * b)
        n.set_x(1, b - 0.20 * a * b + 0.05 * a * a)
        if dim == 3:
            n.set_x(2, n.x(2) + 0.1 * a * n.x(2))


def _set_u(mesh, dim):
    idx = mesh.element_pt(0).get_jit_code().get_nodal_field_indices()["u"]
    for n in mesh.nodes():
        x = [n.x(i) for i in range(dim)]
        n.set_value(idx, 0.3 * x[0] + 0.7 * x[1] ** 2 + 0.2 + (0.1 * x[2] if dim == 3 else 0))


def _make_problem(size_symbol, mesh_factory, dim=2, axisymm=False, space="C2", interface=False,
                  hessian=False):
    boundaries = ["top", "bottom", "left", "right"] + (["front", "back"] if dim == 3 else [])

    class P(Problem):
        def define_problem(self):
            if axisymm:
                self.set_coordinate_system(axisymmetric)
            self.add_mesh(mesh_factory())
            eqs = _SizeCarrier(size_symbol, space) + LaplaceSmoothedMesh()
            pinned = {"mesh_x": True, "mesh_y": True}
            if dim == 3:
                pinned["mesh_z"] = True
            for b in boundaries:
                if interface and b == "top":
                    # Let the top move vertically, so the interface element's position dofs matter
                    eqs += DirichletBC(mesh_x=True) @ b
                else:
                    eqs += DirichletBC(**pinned) @ b
            if interface:
                eqs += _BulkSizeOnInterface() @ "top"
            self.add_equations(eqs @ "domain")
            if not hessian:
                self.equation_compilation_flags.debug_jacobian_epsilon = 1e-5  # FD noise here is <5e-7, the bug gave 1e-4..1e-1

    return P()


def _assert_jacobian_exact(p, dim, capfd):
    with p:
        p.initialise()
        m = p.get_mesh("domain")
        _distort(m, dim)
        _set_u(m, dim)
        capfd.readouterr()
        # Assembling is enough to trigger the comparison. A mismatch is reported on stdout, but by
        # the C++ side (std::cout), so it has to be captured at file-descriptor level (capfd):
        # contextlib.redirect_stdout only sees Python's sys.stdout and silently misses it.
        p.assemble_jacobian(with_residual=False)
    out = capfd.readouterr().out
    assert "DIFFERENCES IN JACOBIAN" not in out, \
        "analytic and finite-difference Jacobians disagree:\n" + out[:4000]


def _quads():
    return RectangularQuadMesh(N=3, size=[1, 0.8])


def _quads_axi():
    # Off the axis, and elements of unequal size (via the distortion), so a weight taken from another
    # element or integration point is never accidentally the right one
    return RectangularQuadMesh(N=3, size=[1, 0.8], lower_left=[0.4, 0])


@pytest.mark.parametrize("size_symbol", SIZE_SYMBOLS)
def test_position_jacobian_quads(size_symbol, capfd):
    _assert_jacobian_exact(_make_problem(size_symbol, _quads), 2, capfd)


@pytest.mark.parametrize("size_symbol", SIZE_SYMBOLS)
def test_position_jacobian_quads_axisymmetric(size_symbol, capfd):
    _assert_jacobian_exact(_make_problem(size_symbol, _quads_axi, axisymm=True), 2, capfd)


@pytest.mark.parametrize("size_symbol", ["cartesian_element_size_Eulerian", "element_length_h"])
def test_position_jacobian_triangles(size_symbol, capfd):
    _assert_jacobian_exact(_make_problem(size_symbol, lambda: RectangularQuadMesh(N=2, split_in_tris="crossed")), 2, capfd)


def test_position_jacobian_bricks(capfd):
    _assert_jacobian_exact(_make_problem("cartesian_element_length_h", lambda: CuboidBrickMesh(N=2), dim=3), 3, capfd)


def test_position_jacobian_C1_control(capfd):
    """Q1: 2x2 Gauss with equal weights. Passed before the fix as well; guards the harness itself."""
    _assert_jacobian_exact(_make_problem("cartesian_element_length_h", _quads, space="C1"), 2, capfd)


@pytest.mark.parametrize("axisymm", [False, True])
def test_position_jacobian_bulk_size_on_interface(axisymm, capfd):
    _assert_jacobian_exact(_make_problem("cartesian_element_length_h", _quads_axi if axisymm else _quads,
                                         axisymm=axisymm, interface=True), 2, capfd)


@pytest.mark.parametrize("axisymm", [False, True])
@pytest.mark.parametrize("size_symbol", ["cartesian_element_size_Eulerian", "element_size_Eulerian"])
def test_position_hessian(size_symbol, axisymm):
    p = _make_problem(size_symbol, _quads_axi if axisymm else _quads, axisymm=axisymm, hessian=True)
    with p:
        p.setup_for_stability_analysis(analytic_hessian=True)
        p.initialise()
        m = p.get_mesh("domain")
        _distort(m, 2)
        _set_u(m, 2)
        # Raises if a discrepancy exceeds epsilon
        p.debug_analytic_hessian_by_fd(epsilon=1e-4)


@pytest.mark.parametrize("axisymm", [False, True])
def test_element_size_values(axisymm):
    """The value pass must stay as it was. Since S is constant per element and equals the element's
    measure, the integral of 1/S over the domain counts the elements. In axisymmetric coordinates dx
    carries 2*pi*r, which matches element_size_Eulerian but not the cartesian size, so dx_unity-free
    checks are done with the matching size only."""
    size = "element_size_Eulerian" if axisymm else "cartesian_element_size_Eulerian"

    class P(Problem):
        def define_problem(self):
            if axisymm:
                self.set_coordinate_system(axisymmetric)
            self.add_mesh(_quads_axi() if axisymm else _quads())
            obs = IntegralObservables(count=1 / var(size))
            self.add_equations((_SizeCarrier(size) + obs) @ "domain")

    with P() as p:
        p.initialise()
        m = p.get_mesh("domain")
        _distort(m, 2)
        o = m.evaluate_all_observables()
        assert abs(float(o["count"]) - m.nelement()) < 1e-10 * m.nelement()


# ---------------------------------------------------------------------------------------------
# Where it was found: the SUPG tau depends on cartesian_element_length_h, so its position Jacobian
# inherited the error (pyoomph_runs/Bugs/ViscoelasticSUPGPositionJacobian). One time step on a mesh
# whose top moves, with the FD Jacobian check switched on during the Newton solve.
# ---------------------------------------------------------------------------------------------

def _supg_on_moving_mesh(make_eqs, axisymm, capfd):
    from pyoomph.equations.ALE import PseudoElasticMesh

    class P(Problem):
        def define_problem(self):
            if axisymm:
                self.set_coordinate_system(axisymmetric)
            self.add_mesh(RectangularQuadMesh(N=2, size=1, lower_left=[0.5 if axisymm else 0, 0]))
            x, y, t = var("coordinate_x"), var("coordinate_y"), var("time")
            eqs = make_eqs(x, y) + PseudoElasticMesh()
            for b in ("left", "right", "bottom"):
                eqs += DirichletBC(mesh_x=True, mesh_y=True) @ b
            eqs += DirichletBC(mesh_x=True, mesh_y=1 + 0.3 * t * x) @ "top"
            self.add_equations(eqs @ "domain")
            self.equation_compilation_flags.debug_jacobian_epsilon = 1e-4

    with P() as p:
        p.max_newton_iterations = 2
        capfd.readouterr()
        try:
            p.run(endtime=0.1, startstep=0.1, outstep=False)
        except Exception:
            pass  # convergence is irrelevant, the Jacobian check runs on every assembly
        out = capfd.readouterr().out
    assert "DIFFERENCES IN JACOBIAN" not in out, \
        "analytic and finite-difference Jacobians disagree:\n" + out[:4000]


@pytest.mark.parametrize("axisymm", [False, True])
def test_viscoelastic_supg_position_jacobian(axisymm, capfd):
    from pyoomph.equations.viscoelastic import ViscoelasticEquations, OldroydB

    def make(x, y):
        wind = vector(0.3 * y + 0.2 * x * y, -0.1 * x * x + 0.15 * y)
        eqs = ViscoelasticEquations(model=OldroydB(), relaxation_time=0.7, polymer_viscosity=2, wind=wind,
                                    add_polymer_stress_to_momentum=False, stabilization="SUPG")
        eqs += InitialCondition(log_conformation_xx=0.3 * x, log_conformation_yy=-0.2 * y,
                                log_conformation_xy=0.1 * x * y)
        if axisymm:
            eqs += InitialCondition(log_conformation_aa=0.05 * x)
        return eqs

    _supg_on_moving_mesh(make, axisymm, capfd)


@pytest.mark.parametrize("axisymm", [False, True])
def test_scalar_supg_position_jacobian(axisymm, capfd):
    from pyoomph.equations.advection_diffusion import AdvectionDiffusionEquations

    def make(x, y):
        wind = vector(3 * y + 2 * x * y, -x * x + 1.5 * y)
        eqs = AdvectionDiffusionEquations("c", diffusivity=0.01, wind=wind, stabilization="SUPG")
        eqs += InitialCondition(c=0.3 * x + 0.5 * y * y)
        return eqs

    _supg_on_moving_mesh(make, axisymm, capfd)
