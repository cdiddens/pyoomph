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


from pyoomph import *
from pyoomph.expressions import *
from pyoomph.expressions.units import *
from pyoomph.equations.multi_component import *
from pyoomph.equations.ALE import *
from pyoomph.materials import *
import pyoomph.materials.default_materials


# A 1d mesh from Rin to Rout, where the element size grows geometrically, starting with h0 at Rin
class GradedLineMesh(MeshTemplate):
    def __init__(self, Rin: ExpressionOrNum, Rout: ExpressionOrNum, N: int, h0: ExpressionOrNum):
        super().__init__()
        self.Rin, self.Rout, self.N, self.h0 = Rin, Rout, N, h0

    def define_geometry(self):
        Rin, Rout, h0 = self.nondim_size(self.Rin), self.nondim_size(self.Rout), self.nondim_size(self.h0)
        # Find the growth factor q by bisection, so that h0*(1+q+q^2+...+q^(N-1))=Rout-Rin
        q, qmin, qmax = 1, 1, 2
        while h0 * (qmax ** self.N - 1) / (qmax - 1) < Rout - Rin:
            qmax *= 2
        for _ in range(100):
            q = (qmin + qmax) / 2
            qmin, qmax = (q, qmax) if h0 * (q ** self.N - 1) / (q - 1) < Rout - Rin else (qmin, q)
        positions = [Rin + h0 * (q ** i - 1) / (q - 1) for i in range(self.N)] + [Rout]
        liquid = self.new_domain("liquid")
        nodes = [self.add_node_unique(r) for r in positions]
        for n0, n1 in zip(nodes[:-1], nodes[1:]):
            liquid.add_line_1d_C1(n0, n1)
        self.add_facet_to_boundary("interface", [nodes[0]])
        self.add_facet_to_boundary("far_field", [nodes[-1]])


# The gas in the bubble: Its volume V is obtained from the interface position (see below),
# the gas pressure follows from the polytropic relation p_gas*V^kappa=p_gas0*V0^kappa
class BubbleGas(ODEEquations):
    def __init__(self, p_gas0: ExpressionOrNum, V0: ExpressionOrNum, kappa: ExpressionOrNum):
        super().__init__()
        self.p_gas0, self.V0, self.kappa = p_gas0, V0, kappa

    def define_fields(self):
        self.define_ode_variable("V", testscale=1 / scale_factor("V"))
        self.define_ode_variable("p_gas", testscale=1 / scale_factor("p_gas"))

    def define_residuals(self):
        V, Vtest = var_and_test("V")
        p, ptest = var_and_test("p_gas")
        self.add_residual(V * Vtest)  # Will be completed to V-V_bubble=0 by an interface contribution
        self.add_residual((p - self.p_gas0 * (self.V0 / V) ** self.kappa) * ptest)


# Truncating the liquid at r=Rout. Outside, the flow is a radial potential flow u=Q(t)/r^2, so that the unsteady
# Bernoulli equation gives p(Rout)=p_infty+rho*Rout*du/dt-rho*u^2/2, the viscous normal stress being -4*mu*u/Rout
class RadialFarField(InterfaceEquations):
    required_parent_type = NavierStokesEquations

    def __init__(self, p_infty: ExpressionOrNum, mass_density: ExpressionOrNum, dynamic_viscosity: ExpressionOrNum):
        super().__init__()
        self.p_infty, self.rho, self.mu = p_infty, mass_density, dynamic_viscosity

    def define_residuals(self):
        u, utest = var_and_test("velocity")
        n = var("normal")
        r = var("coordinate_x")
        ur = u[0]  # radial velocity
        p_out = self.p_infty + self.rho * r * partial_t(ur) - self.rho * ur ** 2 / 2
        self.add_weak((p_out + 4 * self.mu * ur / r) * n, utest)  # Neumann term of the traction


class OscillatingBubbleProblem(Problem):
    def __init__(self):
        super().__init__()
        self.R0 = 10 * micro * meter  # initial bubble radius
        self.Rout = 10 * self.R0  # where we truncate the liquid domain
        self.temperature = 20 * celsius
        self.p_ambient = 1 * atm  # static far-field pressure
        self.kappa = 1.4  # polytropic exponent
        self.liquid: AnyLiquidProperties = get_pure_liquid("water")
        self.gas: AnyGasProperties = get_pure_gas("air")
        self.surfactants: dict[str, ExpressionOrNum] = {}  # initial surface concentrations of the surfactants
        self.frequency = 200 * kilo * hertz  # reference driving frequency
        self.amplitude = 0.3  # relative amplitude of the far-field pressure oscillation
        self.num_elements = 80
        self.with_mesh_output = True
        # The frequency can be changed by a factor during the run. The oscillation phase starts again at t0 then
        self.frequency_factor = self.define_global_parameter(frequency_factor=1)
        self.t0 = self.define_global_parameter(t0=0)

    def get_interface_properties(self) -> AnyFluidFluidInterface:
        return get_interface_properties(self.liquid, self.gas, surfactants=self.surfactants)

    def get_surface_tension_at_initial_condition(self):
        interface = self.get_interface_properties()
        sigma0 = self.liquid.evaluate_at_condition(interface.surface_tension, "IC", temperature=self.temperature)
        return interface.evaluate_at_initial_surfactant_concentrations(sigma0)

    def define_problem(self):
        self.set_coordinate_system("radialsymmetric")  # spherical symmetry
        self.define_named_var(temperature=self.temperature)
        interface = self.get_interface_properties()
        rho = self.liquid.evaluate_at_condition(self.liquid.mass_density, "IC", temperature=self.temperature)
        mu = self.liquid.evaluate_at_condition(self.liquid.dynamic_viscosity, "IC", temperature=self.temperature)
        sigma0 = self.get_surface_tension_at_initial_condition()

        # Initially, the bubble is at rest, i.e. the gas pressure balances the Laplace pressure
        V0 = 4 * pi / 3 * self.R0 ** 3
        p_gas0 = self.p_ambient + 2 * sigma0 / self.R0

        # Driving: the far-field pressure oscillates around the ambient pressure
        T = 1 / self.frequency
        phase = 2 * pi * self.frequency_factor * (var("time") / T - self.t0)
        p_infty = self.p_ambient * (1 - self.amplitude * sin(phase))

        self.set_scaling(spatial=self.R0, temporal=T, velocity=self.R0 / T, pressure=self.p_ambient,
                         V=V0, p_gas=self.p_ambient, mass_density=rho)
        self.liquid.set_reference_scaling_to_problem(self, temperature=self.temperature)
        if len(self.surfactants) > 0:
            self.set_scaling(surface_concentration=max(self.surfactants.values()))

        self += GradedLineMesh(self.R0, self.Rout, self.num_elements, h0=self.R0 / 2000)

        # Liquid flow and potentially the transport of dissolved surfactants, on a moving mesh
        eqs = CompositionFlowEquations(self.liquid, compo_space="C2")
        eqs += LaplaceSmoothedMesh()
        eqs += InitialCondition(pressure=self.p_ambient)
        # The interface is a free surface, pushed by the gas pressure and transporting the surfactants
        p_gas = var("p_gas", domain="bubble")
        eqs += MultiComponentNavierStokesInterface(interface, masstransfer_model=False,
                                                   additional_normal_traction=p_gas) @ "interface"
        # Completing V-V_bubble=0, by the bubble volume V_bubble=1/3*int x*n_bubble dS with n_bubble=-n
        Vtest = testfunction(var("V", domain="bubble"))
        eqs += WeakContribution(1 / 3 * var("mesh"), var("normal") * Vtest, dimensional_dx=True) @ "interface"
        # Far field: fixed mesh, potential flow and the initial composition
        eqs += RadialFarField(p_infty, rho, mu) @ "far_field"
        eqs += DirichletBC(mesh_x=True) @ "far_field"
        for name in self.liquid.required_adv_diff_fields:
            eqs += DirichletBC(**{"massfrac_" + name: True}) @ "far_field"

        # Monitor the bubble radius and the surface tension
        eqs += IntegralObservables(_A=1, _R_integral=var("coordinate_x"), _sigma_integral=interface.surface_tension) @ "interface"
        eqs += IntegralObservables(R=lambda _R_integral, _A: _R_integral / _A, A=lambda _A: _A,
                                   sigma=lambda _sigma_integral, _A: _sigma_integral / _A) @ "interface"
        eqs += IntegralObservableOutput("interface") @ "interface"
        if self.with_mesh_output:
            eqs += MeshFileOutput()
        self += eqs @ "liquid"

        self += (BubbleGas(p_gas0, V0, self.kappa) + InitialCondition(V=V0, p_gas=p_gas0)) @ "bubble"


# Rayleigh-Plesset equation for the very same problem, solved with scipy
def solve_rayleigh_plesset(problem: OscillatingBubbleProblem, times):
    import numpy
    from scipy.integrate import solve_ivp
    num = lambda q, unit: float(problem.liquid.evaluate_at_condition(q, "IC", temperature=problem.temperature) / unit)
    R0, p0, kappa, eps = float(problem.R0 / meter), float(problem.p_ambient / pascal), problem.kappa, problem.amplitude
    rho = num(problem.liquid.mass_density, kilogram / meter ** 3)
    mu = num(problem.liquid.dynamic_viscosity, pascal * second)
    sigma = float(problem.get_surface_tension_at_initial_condition() / (newton / meter))
    omega = 2 * numpy.pi * float(problem.frequency / hertz)
    p_gas0 = p0 + 2 * sigma / R0

    def rhs(t, y):
        R, dRdt = y
        p_liquid = p_gas0 * (R0 / R) ** (3 * kappa) - 2 * sigma / R - 4 * mu * dRdt / R
        p_infty = p0 * (1 - eps * numpy.sin(omega * t))
        return [dRdt, ((p_liquid - p_infty) / rho - 1.5 * dRdt ** 2) / R]

    return solve_ivp(rhs, [0, times[-1]], [R0, 0], t_eval=times, rtol=1e-10, atol=1e-16, method="DOP853").y[0]


if __name__ == "__main__":
    import numpy
    from pyoomph.utils.num_text_out import NumericalTextOutputFile
    with OscillatingBubbleProblem() as problem:
        T = 1 / problem.frequency
        problem.run(5 * T, startstep=T / 200, outstep=T / 20)

        # Compare with Rayleigh-Plesset
        data = numpy.loadtxt(problem.get_output_directory("interface.txt"))
        t, R = data[:, 0], data[:, 2]  # columns in alphabetical order: time, A, R, sigma
        R_RP = solve_rayleigh_plesset(problem, t)
        compare = NumericalTextOutputFile(problem.get_output_directory("compare_rayleigh_plesset.txt"))
        compare.header("t", "R", "R_RP")
        for row in zip(t, R, R_RP):
            compare.add_row(*row)
        print("Maximum deviation from Rayleigh-Plesset relative to R0:",
              numpy.amax(numpy.abs(R - R_RP)) / float(problem.R0 / meter))
