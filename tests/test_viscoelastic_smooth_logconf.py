"""
The eigen-free ("smooth") log-conformation terms of ViscoelasticEquations against the eigenframe
decomposition they replace, and their behaviour where the latter breaks down: at and near degenerate
eigenvalues of the conformation tensor, i.e. near C=I.

See dev_docs/logconf_smooth_decomposition.md in pyoomph_release for the derivation.
"""
import math

import numpy
import pytest

from pyoomph import Problem, Equations
from pyoomph.equations.generic import InitialCondition
from pyoomph.equations.viscoelastic import ViscoelasticEquations, OldroydB, Giesekus, FENE_P
from pyoomph.expressions import var, vector
from pyoomph.expressions.tensor_funcs import LogConfGapFunctions
from pyoomph.meshes.simplemeshes import RectangularQuadMesh


# ----------------------------------------------------------------------------------------------
# The scalar callback
# ----------------------------------------------------------------------------------------------

def _closed_forms(z):
    y = math.sqrt(z)
    return [math.cosh(y), math.sinh(y) / y, (y / math.tanh(y) - 1) / (2 * z)]


@pytest.mark.parametrize("z", [0.05, 0.9, 3.9999, 4.0, 4.0001, 17.0, 400.0])
def test_gap_functions_match_closed_forms(z):
    cb = LogConfGapFunctions()
    values, first, second = cb._all(z)
    h = 1e-5 * max(z, 1.0)
    for i in range(3):
        assert values[i] == pytest.approx(_closed_forms(z)[i], rel=1e-13)
        fd1 = (_closed_forms(z + h)[i] - _closed_forms(z - h)[i]) / (2 * h)
        # second derivative against FD of the (already checked) first one: a second difference of the
        # closed forms themselves drowns in their cancellation at small z
        fd2 = (cb._all(z + h)[1][i] - cb._all(z - h)[1][i]) / (2 * h)
        assert first[i] == pytest.approx(fd1, rel=1e-6)
        assert second[i] == pytest.approx(fd2, rel=1e-6)


def test_gap_functions_at_degeneracy():
    # Taylor coefficients at z=0: cosh(sqrt z) = 1 + z/2 + z^2/24, sinh(sqrt z)/sqrt z = 1 + z/6 + z^2/120,
    # f = 1/6 - z/90 + 2 z^2/1890
    values, first, second = LogConfGapFunctions()._all(0.0)
    assert values == pytest.approx([1, 1, 1 / 6], rel=1e-15)
    assert first == pytest.approx([1 / 2, 1 / 6, -1 / 90], rel=1e-15)
    assert second == pytest.approx([1 / 12, 1 / 60, 4 / 1890], rel=1e-15)


# ----------------------------------------------------------------------------------------------
# Full equations on a small mesh with a prescribed, non-uniform state
# ----------------------------------------------------------------------------------------------

class _ImposedVelocity(Equations):
    def __init__(self, expression):
        super().__init__()
        self.expression = expression

    def define_fields(self):
        self.define_field_by_substitution("velocity", self.expression, also_on_interface=True)


def _psi_state(amplitude, offset=0.0):
    """A non-uniform log-conformation field; amplitude=0 is the isotropic state Psi=offset*I."""
    x, y = var("coordinate_x"), var("coordinate_y")
    return {"xx": offset + amplitude * (0.6 + 0.4 * x - 0.3 * y * y),
            "yy": offset + amplitude * (-0.2 + 0.5 * x * y),
            "xy": amplitude * (0.35 - 0.25 * x + 0.2 * y),
            "zz": 0.1 * offset + amplitude * (0.15 + 0.1 * x),
            "aa": 0.1 * offset + amplitude * (0.15 + 0.1 * x)}


class _StateProblem(Problem):
    def __init__(self, method, axisymmetric=False, model=None, psi=None, velocity=None, hessian=False,
                 debug_jacobian=None, relaxation_time=0.7):
        super().__init__()
        self.method = method
        self.axisymmetric = axisymmetric
        self.model = model if model is not None else OldroydB()
        self.psi = psi if psi is not None else _psi_state(1.0)
        x, y = var("coordinate_x"), var("coordinate_y")
        self.velocity = velocity if velocity is not None else vector(0.3 * x * y + 0.2 * y, -0.4 * x + 0.1 * y * y)
        self.hessian = hessian
        self.debug_jacobian = debug_jacobian
        self.relaxation_time = relaxation_time

    def define_problem(self):
        if self.axisymmetric:
            self.set_coordinate_system("axisymmetric")
            self.add_mesh(RectangularQuadMesh(N=3, size=[1, 1], lower_left=[1, 0]))
        else:
            self.add_mesh(RectangularQuadMesh(N=3))
        ve = ViscoelasticEquations(model=self.model, relaxation_time=self.relaxation_time, polymer_viscosity=1,
                                   add_polymer_stress_to_momentum=False, space="C2",
                                   log_conf_method=self.method, output_conformation=False)
        eqs = _ImposedVelocity(self.velocity) + ve
        oop = "aa" if self.axisymmetric else ("zz" if self.model.requires_out_of_plane_component else None)
        comps = ["xx", "xy", "yy"] + ([oop] if oop else [])
        eqs += InitialCondition(**{"log_conformation_" + c: self.psi[c] for c in comps})
        self.add_equations(eqs @ "domain")
        if self.debug_jacobian is not None:
            self.equation_compilation_flags.debug_jacobian_epsilon = self.debug_jacobian
        if self.hessian:
            self.setup_for_stability_analysis(analytic_hessian=True)


def _residual_and_jacobian(method, **kwargs):
    with _StateProblem(method, **kwargs) as p:
        p.initialise()
        r, J = p.assemble_jacobian()
        return numpy.array(r), J.toarray()


_CASES = [("cartesian-oldroydb", dict()),
          ("cartesian-giesekus", dict(model=Giesekus(0.3))),
          ("cartesian-fenep", dict(model=FENE_P(50))),
          ("axisymmetric-oldroydb", dict(axisymmetric=True)),
          ("axisymmetric-fenep", dict(axisymmetric=True, model=FENE_P(50)))]


@pytest.mark.parametrize("name,kwargs", _CASES, ids=[c[0] for c in _CASES])
def test_smooth_agrees_with_eigendecomposition(name, kwargs):
    """Away from degeneracy both methods assemble the same residual and Jacobian."""
    r_new, J_new = _residual_and_jacobian("smooth", **kwargs)
    r_old, J_old = _residual_and_jacobian("eigendecomposition", **kwargs)
    assert numpy.abs(r_new).max() > 1e-2  # a genuinely non-trivial state
    assert numpy.abs(r_new - r_old).max() <= 1e-11 * numpy.abs(r_old).max()
    assert numpy.abs(J_new - J_old).max() <= 1e-9 * numpy.abs(J_old).max()


def _fd_jacobian_error(method, **kwargs):
    """max |J v - FD(R) v| / max|J v| for a few random directions v."""
    rng = numpy.random.default_rng(7)
    with _StateProblem(method, **kwargs) as p:
        p.initialise()
        x0 = numpy.array(p.get_current_dofs()[0])
        r0, J = p.assemble_jacobian()
        worst = 0.0
        for _ in range(3):
            v = rng.standard_normal(len(x0))
            eps = 1e-6
            p.set_current_dofs(x0 + eps * v)
            rp = numpy.array(p.assemble_jacobian()[0])
            p.set_current_dofs(x0 - eps * v)
            rm = numpy.array(p.assemble_jacobian()[0])
            p.set_current_dofs(x0)
            Jv = J @ v
            worst = max(worst, numpy.abs(Jv - (rp - rm) / (2 * eps)).max() / numpy.abs(Jv).max())
        return worst


# amplitude 0: Psi exactly isotropic everywhere; 1e-8: eigenvalue gaps of order 1e-8, right where the
# eigendecomposition path switches branches
@pytest.mark.parametrize("axisymmetric", [False, True], ids=["cartesian", "axisymmetric"])
@pytest.mark.parametrize("amplitude", [0.0, 1e-8, 1e-4, 1.0])
def test_smooth_jacobian_matches_finite_differences(axisymmetric, amplitude):
    err = _fd_jacobian_error("smooth", axisymmetric=axisymmetric, psi=_psi_state(amplitude, offset=0.3))
    assert err < 1e-7


@pytest.mark.parametrize("axisymmetric", [False, True], ids=["cartesian", "axisymmetric"])
def test_eigendecomposition_jacobian_is_wrong_at_rest(axisymmetric):
    """The failure the smooth form fixes. If this starts passing, the comparison above is moot."""
    err = _fd_jacobian_error("eigendecomposition", axisymmetric=axisymmetric, psi=_psi_state(0.0, offset=0.3))
    assert err > 1e-3


@pytest.mark.parametrize("axisymmetric", [False, True], ids=["cartesian", "axisymmetric"])
@pytest.mark.parametrize("amplitude", [0.0, 1.0])
def test_smooth_hessian(axisymmetric, amplitude):
    with _StateProblem("smooth", axisymmetric=axisymmetric, model=Giesekus(0.3), hessian=True,
                       psi=_psi_state(amplitude, offset=0.2)) as p:
        p.initialise()
        p.debug_analytic_hessian_by_fd(epsilon=1e-4)


def _newton_history(method, amplitude, axisymmetric, steps=6):
    """Plain Newton on the stationary problem with a nearly isotropic start, returns max|R| per iteration."""
    import scipy.sparse.linalg
    with _StateProblem(method, axisymmetric=axisymmetric, psi=_psi_state(amplitude),
                       relaxation_time=1e-3) as p:
        p.initialise()
        hist = []
        for _ in range(steps):
            r, J = p.assemble_jacobian()
            r = numpy.array(r)
            hist.append(numpy.abs(r).max())
            if hist[-1] < 1e-12:
                break
            x = numpy.array(p.get_current_dofs()[0])
            p.set_current_dofs(x - scipy.sparse.linalg.spsolve(J.tocsc(), r))
        return hist


@pytest.mark.parametrize("axisymmetric", [False, True], ids=["cartesian", "axisymmetric"])
@pytest.mark.parametrize("amplitude", [1e-9, 1e-6, 1e-3])
def test_newton_converges_quadratically_near_rest(axisymmetric, amplitude):
    """Small relaxation time and a nearly isotropic start: the late stage of a relaxing flow."""
    hist = _newton_history("smooth", amplitude, axisymmetric)
    assert hist[-1] < 1e-10 * hist[0], hist
    assert len(hist) <= 5, hist
