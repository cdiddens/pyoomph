.. _secmcflowoscbubble:

Example: Surface elasticity of an oscillating bubble
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The most prominent effect of surfactants are Marangoni flows, which are driven by gradients of the surfactant concentration along the interface. However, surfactants also change the dynamics of an interface when they are distributed homogeneously: When the interface is stretched, the surface concentration :math:`\Gamma` drops and the surface tension :math:`\sigma` rises, i.e. the interface resists the expansion. This resistance is quantified by the *dilatational modulus*

.. math:: :label: eqmcflowdilatmodulus

   E=\frac{\mathrm{d}\sigma}{\mathrm{d}\ln A}\,,

where :math:`A` is the interface area. For an insoluble surfactant, :math:`\Gamma A` is conserved and :math:`E` is just the *Gibbs elasticity* :math:`E_0=\Gamma\,\mathrm{d}\Pi/\mathrm{d}\Gamma`, with the surface pressure :math:`\Pi` of the isotherm. A soluble surfactant, on the other hand, is exchanged with the bulk, which relaxes the surface concentration towards its equilibrium value. Hence, if the interface area oscillates slowly, the surface concentration and hence the surface tension hardly change, whereas for fast oscillations, the surfactant behaves as if it was insoluble. The dilatational modulus therefore depends on the frequency of the oscillation and, since the exchange lags behind the area change, it is complex-valued. In the *oscillating bubble method*, it is measured by an oscillating bubble in a surfactant solution :cite:`LucassenVanDenTempel1972`.

We will simulate exactly this. A spherical gas bubble is immersed in a liquid, and the pressure far away oscillates. Since everything is spherically symmetric, the problem is one-dimensional, but it comprises the flow of the liquid, the moving interface, the gas pressure in the bubble, the surfactant on the interface and the transport of the dissolved surfactant in the bulk.

**The clean bubble**

We start without any surfactants, since this case can be compared to the Rayleigh-Plesset equation :cite:`PlessetProsperetti1977` for the bubble radius :math:`R(t)`

.. math:: :label: eqmcflowrayleighplesset

   \rho\left(R\ddot{R}+\frac{3}{2}\dot{R}^2\right)=p_\text{gas}-\frac{2\sigma}{R}-\frac{4\mu\dot{R}}{R}-p_\infty(t)\,,

with liquid density :math:`\rho` and viscosity :math:`\mu`. The far-field pressure oscillates around the ambient pressure :math:`p_0` with frequency :math:`f` and relative amplitude :math:`\varepsilon`, i.e. :math:`p_\infty(t)=p_0\left(1-\varepsilon\sin(2\pi f t)\right)`. The gas is assumed to follow a polytropic relation, i.e.

.. math:: :label: eqmcflowpolytropic

   p_\text{gas}V^\kappa=p_\text{gas,0}V_0^\kappa\,,

with the bubble volume :math:`V=4\pi R^3/3` and the polytropic exponent :math:`\kappa`. Initially, the bubble is at rest with radius :math:`R_0`, so that :math:`p_\text{gas,0}=p_0+2\sigma/R_0`.

In pyoomph, we do not resolve the gas, but only consider the liquid in the region :math:`R(t)\leq r\leq R_\text{out}` in the ``"radialsymmetric"`` coordinate system. Close to the bubble, we will later on need a fine resolution to capture the thin diffusive boundary layer of the dissolved surfactant. Therefore, we create a mesh where the size of the elements grows geometrically:

.. literalinclude:: oscillating_bubble.py
   :language: python
   :start-at: class GradedLineMesh(MeshTemplate):
   :end-at: self.add_facet_to_boundary("far_field", [nodes[-1]])

The gas in the bubble is represented by an :py:class:`~pyoomph.generic.codegen.ODEEquations` class for the bubble volume :math:`V` and the gas pressure :math:`p_\text{gas}`. The latter is directly given by :math:numref:`eqmcflowpolytropic`. The volume, in turn, must be calculated from the position of the interface. Here, this is trivially :math:`4\pi R^3/3`, but for a general shape, it can be calculated by the divergence theorem, i.e. :math:`V=\frac{1}{3}\int_V\nabla\cdot\vec{x}\,\mathrm{d}V=\frac{1}{3}\int_S\vec{x}\cdot\vec{n}_\text{bubble}\,\mathrm{d}S`. Hence, the ODE just adds :math:`V` to its residual and the interface will add the integral later on:

.. literalinclude:: oscillating_bubble.py
   :language: python
   :start-at: class BubbleGas(ODEEquations):
   :end-at: self.add_residual((p - self.p_gas0 * (self.V0 / V) ** self.kappa) * ptest)

The liquid domain must be truncated at some radius :math:`R_\text{out}`. Fortunately, the flow outside is known: Due to the incompressibility, the velocity is :math:`u=Q(t)/r^2`, which is a potential flow with potential :math:`\phi=-Q/r`. The unsteady Bernoulli equation hence gives the pressure at :math:`r=R_\text{out}` and the viscous normal stress follows from :math:`2\mu\partial_r u=-4\mu u/r`:

.. math:: :label: eqmcflowradialfarfield

   p(R_\text{out})=p_\infty+\rho R_\text{out}\partial_t u-\frac{\rho}{2}u^2\,, \qquad \vec{n}\cdot\mathbf{T}\cdot\vec{n}=-p(R_\text{out})-\frac{4\mu u}{R_\text{out}}\,.

Imposing this traction as Neumann condition at :math:`r=R_\text{out}` makes the truncation exact, i.e. the result does not depend on :math:`R_\text{out}`:

.. literalinclude:: oscillating_bubble.py
   :language: python
   :start-at: class RadialFarField(InterfaceEquations):
   :end-at: self.add_weak((p_out + 4 * self.mu * ur / r) * n, utest)  # Neumann term of the traction

The problem class is written generically, i.e. it can also be used for a liquid mixture and surfactants. The frequency of the driving can be altered during the run by the global parameter ``frequency_factor``. Since the phase of the oscillation would jump then, a second parameter ``t0`` allows to restart the phase at the current time. This will be used for a frequency sweep later on.

.. literalinclude:: oscillating_bubble.py
   :language: python
   :start-at: class OscillatingBubbleProblem(Problem):
   :end-at: return interface.evaluate_at_initial_surfactant_concentrations(sigma0)

In the :py:meth:`~pyoomph.generic.problem.Problem.define_problem` method, we use the :py:func:`~pyoomph.equations.multi_component.CompositionFlowEquations` on a moving mesh, which reduce to the Navier-Stokes equations for a pure liquid. At the interface, the :py:class:`~pyoomph.equations.multi_component.MultiComponentNavierStokesInterface` imposes the kinematic and dynamic boundary conditions, where the gas pressure enters as ``additional_normal_traction``. Since the gas is not resolved, the mass transfer model is deactivated. Furthermore, the interface contributes :math:`\frac{1}{3}\int_S\vec{x}\cdot\vec{n}\,\mathrm{d}S=-V_\text{bubble}` to the residual of :math:`V` by a :py:class:`~pyoomph.equations.generic.WeakContribution`, where :math:`\vec{n}=-\vec{n}_\text{bubble}` is the normal of the liquid domain. ``dimensional_dx=True`` is required here, since the integral must have the dimension of a volume. If a liquid mixture is used, the composition is fixed at the far field. Finally, we monitor the area, the radius and the surface tension at the interface:

.. literalinclude:: oscillating_bubble.py
   :language: python
   :start-at: def define_problem(self):
   :end-at: self += (BubbleGas(p_gas0, V0, self.kappa) + InitialCondition(V=V0, p_gas=p_gas0)) @ "bubble"

For the comparison, we solve :math:numref:`eqmcflowrayleighplesset` with :py:func:`scipy.integrate.solve_ivp`. We consider an air bubble with :math:`R_0=10\:\mathrm{\mu m}` in water, driven with :math:`f=200\:\mathrm{kHz}` and :math:`\varepsilon=0.3`:

.. literalinclude:: oscillating_bubble.py
   :language: python
   :start-at: if __name__ == "__main__":

The bubble oscillates nonlinearly, since its natural frequency is comparable to the driving frequency. As shown in :numref:`figmcflowoscbubble` (a), the result agrees with the Rayleigh-Plesset equation. Note that the time step must resolve the rapid collapses of the bubble: The deviation decreases from :math:`0.3\:\%` of :math:`R_0` at :math:`\Delta t=T/200` to :math:`0.07\:\%` at :math:`\Delta t=T/400`.

**Soluble surfactants**

Next, we add a soluble surfactant. We consider a model surfactant following a Langmuir isotherm with :math:`\Gamma_\infty=4\:\mathrm{\mu mol/m^2}`, :math:`k_\text{des}=1000\:\mathrm{s^{-1}}` and :math:`k_\text{ads}/k_\text{des}=3\:\mathrm{m^3/mol}\,\Gamma_\infty`. The bulk diffusivity is :math:`D=5\times 10^{-10}\:\mathrm{m^2/s}`. The definition is analogous to the previous section, using the :py:class:`~pyoomph.materials.surfactant_isotherms.LangmuirIsotherm` of :numref:`tabmcflowisotherms`:

.. literalinclude:: oscillating_bubble_surfactant.py
   :language: python
   :start-at: # Parameters of our model surfactant
   :end-at: isotherm.apply_on_interface(self)

To compare the result with a theory, we consider small amplitudes and linearize around the equilibrium state :math:`\Gamma_0` at the bulk concentration :math:`C_0`. All perturbations are proportional to :math:`e^{i\omega t}`, i.e. :math:`\ln A=\ln A_0+\hat{a}e^{i\omega t}`, :math:`\Gamma=\Gamma_0+\hat{\Gamma}e^{i\omega t}` and :math:`C=C_0+\hat{c}(r)e^{i\omega t}`. Since :math:`C_0` is homogeneous, the advection by the radial flow and the motion of the interface only enter at second order. The bulk diffusion equation :math:`i\omega\hat{c}=D\left(\hat{c}''+2\hat{c}'/r\right)` has the decaying solution

.. math:: \hat{c}(r)=\hat{c}_\text{s}\frac{R_0}{r}e^{-q(r-R_0)}\,,\qquad q=\sqrt{i\omega/D}\,,

so that :math:`\hat{c}'(R_0)=-k\hat{c}_\text{s}` with :math:`k=q+1/R_0`. The surfactant transport equation on the homogeneous interface reads :math:`\partial_t\Gamma+\Gamma\partial_t\ln A=S_\Gamma`, and the net adsorption flux :math:`S_\Gamma` must be supplied by diffusion from the bulk, i.e. :math:`S_\Gamma=D\partial_r C`. Linearizing :math:`S_\Gamma` gives :math:`\hat{S}=\alpha\hat{c}_\text{s}-\beta\hat{\Gamma}` with :math:`\alpha=\partial S_\Gamma/\partial C` and :math:`\beta=-\partial S_\Gamma/\partial \Gamma`. Eliminating :math:`\hat{c}_\text{s}` and :math:`\hat{\Gamma}` results in

.. math:: :label: eqmcflowdilatmodulustheory

   E=\frac{\hat{\sigma}}{\hat{a}}=E_0\frac{i\omega}{i\omega+\beta/\left(1+\alpha/(Dk)\right)}\,.

For high frequencies, :math:`E\to E_0`, i.e. the surfactant behaves as if it was insoluble. For a planar interface (:math:`k=q`) and instantaneous adsorption (:math:`\alpha,\beta\to\infty` at a fixed ratio :math:`\alpha/\beta=\mathrm{d}\Gamma/\mathrm{d}C`), it reduces to the classical result :math:`E=E_0/\left(1+\sqrt{D/(i\omega)}\,\mathrm{d}C/\mathrm{d}\Gamma\right)` of :cite:t:`LucassenVanDenTempel1972`.

.. literalinclude:: oscillating_bubble_surfactant.py
   :language: python
   :start-at: # Surface concentration in equilibrium with the bulk concentration C
   :end-at: return 2 * numpy.mean(y * numpy.exp(-1j * omega * t))

In the main part, we reuse the ``OscillatingBubbleProblem``, but consider a smaller bubble with :math:`R_0=5\:\mathrm{\mu m}` in a solution with :math:`C_0=1\:\mathrm{mM}` and a small amplitude of :math:`\varepsilon=0.02`. The surfactant concentration on the interface is initially in equilibrium with the bulk. Like in the experiment, we sweep the frequency from :math:`10\:\mathrm{kHz}` down to :math:`10\:\mathrm{Hz}` in a single run, a few periods per frequency. Afterwards, the complex dilatational modulus is obtained from the Fourier coefficients of :math:`\sigma(t)` and :math:`\ln A(t)` over the last two periods of each frequency and compared to :math:numref:`eqmcflowdilatmodulustheory`:

.. literalinclude:: oscillating_bubble_surfactant.py
   :language: python
   :start-at: if __name__ == "__main__":

The results are shown in :numref:`figmcflowoscbubble` (b) and (c). At high frequencies, the modulus approaches the Gibbs elasticity :math:`E_0`. At lower frequencies, the exchange with the bulk can follow the area changes better and better, so that the surface tension varies less. Simultaneously, the phase lag between the surface tension and the area grows, i.e. energy is dissipated by the exchange. The simulation agrees with :math:numref:`eqmcflowdilatmodulustheory` within :math:`0.1\:\%` in the modulus and :math:`0.01^\circ` in the phase. The classical planar diffusion-only theory, however, deviates considerably: At high frequencies, the finite adsorption kinetics limit the exchange, while at low frequencies, the diffusion length :math:`\sqrt{D/\omega}` becomes comparable to the bubble radius, so that the spherical diffusion supplies the surfactant more efficiently than a planar one.

..  figure:: oscillating_bubble.*
	:name: figmcflowoscbubble
	:align: center
	:alt: Oscillating bubble without and with surfactants
	:class: with-shadow
	:width: 100%

	Oscillating bubble. (a) Radius of a clean bubble driven by an oscillating far-field pressure, compared to the Rayleigh-Plesset equation. (b) modulus and (c) phase of the complex dilatational modulus of a bubble in a soluble surfactant solution, compared to the linear theory :math:numref:`eqmcflowdilatmodulustheory` and the planar diffusion-controlled theory of :cite:t:`LucassenVanDenTempel1972`.


.. only:: html

	.. container:: downloadbutton

		Full code available in the

		:download:`pyoomph example bundle <../../tutorial_example_scripts.zip>`

		``Multicomponent_Flow/oscillating_bubble.py``

		``Multicomponent_Flow/oscillating_bubble_surfactant.py``
