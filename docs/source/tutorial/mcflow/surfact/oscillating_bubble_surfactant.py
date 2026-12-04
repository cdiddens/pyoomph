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


from oscillating_bubble import *
from pyoomph.expressions.phys_consts import gas_constant
from pyoomph.materials.surfactant_isotherms import LangmuirIsotherm

# Parameters of our model surfactant
GammaInfty = 4 * micro * mol / meter ** 2  # Langmuir isotherm: saturation surface concentration
k_des = 1000 / second  # desorption rate
k_ads = 3 * meter ** 3 / mol * GammaInfty * k_des  # adsorption rate
D_bulk = 5e-10 * meter ** 2 / second  # bulk diffusivity


@MaterialProperties.register()
class ModelSurfactant(SurfactantProperties):
    name = "model_surfactant"

    def __init__(self):
        super().__init__()
        self.molar_mass = 300 * gram / mol
        self.surface_diffusivity = 5e-10 * meter ** 2 / second


@MaterialProperties.register()
class MixLiquidWaterModelSurfactant(MixtureLiquidProperties):
    components = {"water", "model_surfactant"}

    def __init__(self, pure_props):
        super().__init__(pure_props)
        # Dilute solution: properties of water
        self.mass_density = self.pure_properties["water"].mass_density
        self.dynamic_viscosity = self.pure_properties["water"].dynamic_viscosity
        self.default_surface_tension["gas"] = self.pure_properties["water"].default_surface_tension["gas"]
        self.set_diffusion_coefficient(D_bulk)


@MaterialProperties.register()
class InterfaceWaterModelSurfactantVSGas(DefaultLiquidGasInterface):
    liquid_components = {"water", "model_surfactant"}
    surfactants = {"model_surfactant"}

    def __init__(self, phaseA, phaseB, surfactants):
        super().__init__(phaseA, phaseB, surfactants)
        isotherm = LangmuirIsotherm("model_surfactant", GammaInfty=GammaInfty, k_ads=k_ads, k_des=k_des)
        isotherm.apply_on_interface(self)


# Surface concentration in equilibrium with the bulk concentration C
def langmuir_equilibrium(C):
    return GammaInfty * k_ads * C / (GammaInfty * k_des + k_ads * C)


# Linear theory for the complex dilatational modulus E=d(sigma)/d(ln A) of a spherical bubble with radius R0
# in a solution with the bulk concentration C0 and temperature T (all passed as dimensional quantities)
def dilatational_modulus_theory(omega, R0, C0, T):
    import numpy
    Gamma0 = langmuir_equilibrium(C0)
    E0 = gas_constant * T * Gamma0 * GammaInfty / (GammaInfty - Gamma0)  # Gibbs elasticity
    alpha = k_ads * (GammaInfty - Gamma0) / GammaInfty  # d(S_Gamma)/dC
    beta = k_ads * C0 / GammaInfty + k_des  # -d(S_Gamma)/d(Gamma)
    # Convert everything to SI numbers
    E0 = float(E0 / (newton / meter))
    alpha, beta = float(alpha / (meter / second)), float(beta * second)
    R0, D = float(R0 / meter), float(D_bulk / (meter ** 2 / second))
    k = numpy.sqrt(1j * omega / D) + 1 / R0  # -d(ln c)/dr of the bulk concentration perturbation
    return E0 * 1j * omega / (1j * omega + beta / (1 + alpha / (D * k)))


# Fourier coefficient at the angular frequency omega, from samples covering full periods
def fourier_coefficient(t, y, omega):
    import numpy
    return 2 * numpy.mean(y * numpy.exp(-1j * omega * t))


if __name__ == "__main__":
    import numpy
    from pyoomph.utils.num_text_out import NumericalTextOutputFile

    C0 = 1 * milli * molar  # bulk concentration
    with OscillatingBubbleProblem() as problem:
        problem.R0 = 5 * micro * meter
        problem.kappa = 1  # isothermal, does not matter for E anyways
        problem.amplitude = 0.02  # small amplitude, so that the response is linear
        problem.frequency = 10 * kilo * hertz  # highest frequency of the sweep
        problem.with_mesh_output = False
        problem.liquid = Mixture(get_pure_liquid("water") + C0 * get_pure_liquid("model_surfactant"),
                                 temperature=problem.temperature, concentration_basis="solution")
        problem.surfactants = {"model_surfactant": langmuir_equilibrium(C0)}  # start in equilibrium

        # Frequency sweep from high to low frequencies, a few periods each
        frequency_factors = [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
        num_periods, steps_per_period, samples_per_period = 6, 100, 50
        Tref = 1 / problem.frequency
        sweep = []
        for factor in frequency_factors:
            T = Tref / factor
            tstart = problem.get_current_time()
            problem.frequency_factor.value = factor
            problem.t0.value = float(tstart / Tref)  # start the oscillation phase here
            problem.run(tstart + num_periods * T, startstep=T / steps_per_period,
                        numouts=num_periods * samples_per_period, outstep_relative_to_zero=False)
            sweep.append((factor, problem.get_current_time()))

        # Dilatational modulus E=d(sigma)/d(ln A) from the last two periods of each frequency
        data = numpy.loadtxt(problem.get_output_directory("interface.txt"))
        t, A, sigma = data[:, 0], data[:, 1], data[:, 3]  # columns: time, A, R, sigma
        output = NumericalTextOutputFile(problem.get_output_directory("dilatational_modulus.txt"))
        output.header("f", "abs(E)", "arg(E)", "abs(E_theory)", "arg(E_theory)")
        for factor, tend in sweep:
            T, tend = float(Tref / factor / second), float(tend / second)
            omega = 2 * numpy.pi / T
            last_two_periods = (t >= tend - 2 * T - 1e-6 * T) & (t < tend - 1e-6 * T)
            tl = t[last_two_periods]
            E = fourier_coefficient(tl, sigma[last_two_periods], omega) / fourier_coefficient(tl, numpy.log(A[last_two_periods]), omega)
            E_theory = dilatational_modulus_theory(omega, problem.R0, C0, problem.temperature)
            output.add_row(1 / T, abs(E), numpy.angle(E), abs(E_theory), numpy.angle(E_theory))
            print(f"f={1 / T:8.1f} Hz: |E|={abs(E) * 1e3:7.3f} mN/m, arg(E)={numpy.angle(E, deg=True):6.2f} deg | "
                  f"theory: |E|={abs(E_theory) * 1e3:7.3f} mN/m, arg(E)={numpy.angle(E_theory, deg=True):6.2f} deg")
