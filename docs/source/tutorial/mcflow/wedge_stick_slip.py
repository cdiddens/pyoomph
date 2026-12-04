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
from pyoomph.equations.multi_component import *
from pyoomph.equations.contact_angle import *
from pyoomph.equations.ALE import PseudoElasticMesh
from pyoomph.equations.navier_stokes import NavierStokesSlipLength
from pyoomph.materials import *
import pyoomph.materials.default_materials
from pyoomph.expressions.units import *


# Liquid wedge: contact line at the origin, substrate along the negative x-axis,
# free surface towards the upper left, far boundary as vertical line at x=-L
class WedgeMesh(GmshTemplate):
    def __init__(self, L, theta, cl_resolution):
        super(WedgeMesh, self).__init__()
        self.L, self.theta, self.cl_resolution = L, theta, cl_resolution
        self.default_resolution = 0.1  # mesh size far away, in units of the spatial scale (i.e. of L)
        self.mesh_mode = "tris"

    def define_geometry(self):
        L = self.L
        pcl = self.point(0, 0, size=self.cl_resolution)  # contact line, finely resolved
        pbot = self.point(-L, 0)  # far end of the substrate
        ptop = self.point(-L, L * tan(self.theta))  # far end of the free surface
        self.create_lines(pcl, "free_surface", ptop, "far_field", pbot, "substrate", pcl)
        self.plane_surface("free_surface", "far_field", "substrate", name="liquid")


def huh_scriven_velocity(U, theta, apex_x):
    """
    Velocity of the Huh-Scriven wedge flow in the frame of the substrate. The wedge (opening angle theta,
    apex at (apex_x,0)) moves with velocity U along the x-direction over the substrate at rest. In the frame
    co-moving with the apex, the substrate moves with radial velocity U along phi=0 and the free surface at phi=theta
    is stress-free. Stream function psi = r*(a*sin(phi) + c*phi*sin(phi) + d*phi*cos(phi)).
    """
    x, y = var("coordinate_x"), var("coordinate_y")
    xp = apex_x - x  # distance from the apex, measured into the liquid
    phi = atan2(y, xp)  # angle measured from the substrate
    denom = sin(theta) * cos(theta) - theta
    a = -U * theta / denom
    c = U * sin(theta) ** 2 / denom
    d = U * sin(theta) * cos(theta) / denom
    # u_r = psi_phi / r, u_phi = -psi_r
    u_r = a * cos(phi) + c * (sin(phi) + phi * cos(phi)) + d * (cos(phi) - phi * sin(phi))
    u_phi = -(a * sin(phi) + c * phi * sin(phi) + d * phi * cos(phi))
    # Unit vectors in the lab frame (x points out of the liquid)
    e_r = vector(-cos(phi), sin(phi))
    e_phi = vector(sin(phi), cos(phi))
    # Back to the frame of the substrate
    return u_r * e_r + u_phi * e_phi + U * vector(1, 0)


class WedgeStickSlipProblem(Problem):
    def __init__(self):
        super(WedgeStickSlipProblem, self).__init__()
        self.L = 0.5 * milli * meter  # size of the wedge
        self.theta_eq = 60 * degree  # equilibrium contact angle, also the far field opening angle
        self.slip_length = 5 * micro * meter  # slip length at the substrate
        self.cl_resolution = 0.01  # mesh size at the contact line in units of L, i.e. same as the slip length
        self.U_amplitude = 10 * micro * meter / second  # amplitude of the far field motion
        self.period = 30 * second  # period of the far field motion
        self.cl_speed_scale = 100 * micro * meter / second  # U_cl^0 of the contact line model
        self.liquid = get_pure_liquid("water")
        self.temperature = 20 * celsius

        # Contact line model with hysteresis in the advancing and receding direction
        self.cl_model = StickSlipContactLine(theta_eq=self.theta_eq, cl_speed_scale=self.cl_speed_scale)
        self.cl_model.set_receding_unpin_below_angle(self.theta_eq - 4 * degree)
        self.cl_model.set_receding_pin_above_angle(self.theta_eq - 2 * degree)
        self.cl_model.set_advancing_pin_below_angle(self.theta_eq + 2 * degree)
        self.cl_model.set_advancing_unpin_above_angle(self.theta_eq + 4 * degree)
        self.cl_model.pin()  # start with a pinned contact line

    def far_field_velocity(self):
        # Macroscopic speed of the wedge over the substrate
        return self.U_amplitude * sin(2 * pi * var("time") / self.period)

    def far_field_displacement(self):
        # Time integral of far_field_velocity
        return self.U_amplitude * self.period / (2 * pi) * (1 - cos(2 * pi * var("time") / self.period))

    def define_problem(self):
        self.set_scaling(spatial=self.L, temporal=1 * second)
        self.liquid.set_reference_scaling_to_problem(self, temperature=self.temperature)
        sigma = self.liquid.evaluate_at_condition(self.liquid.default_surface_tension["gas"], temperature=self.temperature)
        self.set_scaling(velocity=self.U_amplitude, pressure=sigma / self.L)
        self.define_named_var(temperature=self.temperature, absolute_pressure=1 * atm)

        self.add_mesh(WedgeMesh(self.L, self.theta_eq, self.cl_resolution))

        # Liquid only: the gas phase is just required to construct the interface properties
        interface_props = self.liquid | get_pure_gas("air")

        eqs = MeshFileOutput()
        eqs += CompositionFlowEquations(self.liquid)
        eqs += PseudoElasticMesh()

        # Substrate: no penetration, Navier slip
        eqs += DirichletBC(mesh_y=0, velocity_y=0) @ "substrate"
        eqs += NavierStokesSlipLength(self.slip_length) @ "substrate"

        # Far field: Huh-Scriven flow of a wedge, which moves along with the far boundary.
        # The far boundary is shifted rigidly, i.e. also the end of the free surface stays at the far field wedge angle
        Xfar = self.far_field_displacement()
        u_HS = huh_scriven_velocity(self.far_field_velocity(), self.theta_eq, Xfar)
        eqs += DirichletBC(mesh_x=-self.L + Xfar, mesh_y=True, velocity_x=u_HS[0], velocity_y=u_HS[1]) @ "far_field"

        # Free surface without mass transfer, contact line with stick-slip dynamics
        # Pass the initial contact angle and surface tension, which are required for a consistent start
        self.cl_model.set_missing_information(initial_contact_angle=self.theta_eq, initial_surface_tension=sigma, initial_contact_line_position=0)
        cl_eqs = DynamicContactLineEquations(self.cl_model, with_observables=True)
        cl_eqs += IntegralObservables(unpinned=var(cl_eqs.unpinned_indicator_name))  # also write whether it is pinned
        cl_eqs += IntegralObservableOutput(filename="contact_line")
        eqs += (MultiComponentNavierStokesInterface(interface_props, masstransfer_model=False) + cl_eqs @ "substrate") @ "free_surface"

        self.add_equations(eqs @ "liquid")


if __name__ == "__main__":
    with WedgeStickSlipProblem() as problem:
        problem.run(2 * problem.period, startstep=0.2 * second, outstep=1 * second)
