/*================================================================================
pyoomph - a multi-physics finite element framework based on oomph-lib and GiNaC
Copyright (C) 2021-2026  Christian Diddens, Duarte Rocha & Maxim de Wildt

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.

The main author may be contacted at c.diddens@utwente.nl

================================================================================*/


#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
#include <fstream>
#include <tuple>

#include "nb_array_utils.hpp"

namespace nb = nanobind;

#include <fstream>

#include "../problem.hpp"
#include "../logging.hpp"
#include "../bifurcation.hpp"
#include "../expressions.hpp"
#include "../mesh.hpp"
#include "mesh_handle.hpp"
#include "../elements.hpp"
#include "../codegen.hpp"
#include "../ccompiler.hpp"
#include "../logging.hpp"
#ifdef __gnu_linux__
#include <fenv.h>
#include "problem.hpp"
#endif

namespace pyoomph
{

	// Copy a residual/solution DoubleVector into a plain std::vector indexed by GLOBAL equation number.
	//
	// oomph::DoubleVector::operator[] indexes the vector's LOCAL rows (see double_vector.h: "[] access
	// function to the (local) values of this vector"). On a distributed (MPI) problem the vector is
	// row-partitioned, so it stores only nrow_local() doubles while callers here want all nrow() of them --
	// reading by global index would run off the end of the buffer and return whatever is in memory (we saw
	// 1e+148 / nan for residuals that are machine zero serially). Redistribute onto a non-distributed
	// (globally replicated) distribution first, so every rank ends up with the same full-length vector.
	// Serial runs take the cheap path: the vector is already non-distributed.
	static std::vector<double> double_vector_to_global_std_vector(oomph::DoubleVector &v)
	{
		if (v.distributed())
		{
			oomph::LinearAlgebraDistribution global_dist(v.distribution_pt()->communicator_pt(), v.nrow(), false);
			v.redistribute(&global_dist);
		}
		const unsigned n = v.nrow();
		std::vector<double> res(n);
		for (unsigned int i = 0; i < n; i++)
			res[i] = v[i];
		return res;
	}

	// Trampoline class forwarding the virtual hook functions of pyoomph::Problem to Python,
	// so that a Python class derived from Problem can override e.g. setup_pinning() or
	// set_initial_condition() and have the C++ core call back into Python.
	class PyProblemTrampoline : public pyoomph::Problem
	{
	public:
		NB_TRAMPOLINE(pyoomph::Problem, 19);

		void setup_pinning() override
		{
			NB_OVERRIDE(setup_pinning);
		}

		void set_initial_condition() override
		{
			NB_OVERRIDE(set_initial_condition);
		}

		std::pair<unsigned, unsigned> _adapt() override
		{
			NB_OVERRIDE(_adapt);
		}

		void actions_before_newton_solve() override
		{
			NB_OVERRIDE(actions_before_newton_solve);
		}

		void actions_after_newton_solve() override
		{
			NB_OVERRIDE(actions_after_newton_solve);
		}

		void actions_before_newton_convergence_check() override
		{
			NB_OVERRIDE(actions_before_newton_convergence_check);
		}

		void actions_after_change_in_global_parameter(const std::string &paramname) override
		{
			NB_OVERRIDE(actions_after_change_in_global_parameter, paramname);
		}

		void actions_after_parameter_increase(const std::string &paramname) override
		{
			NB_OVERRIDE(actions_after_parameter_increase, paramname);
		}

		void actions_after_newton_step() override
		{
			NB_OVERRIDE(actions_after_newton_step);
		}

		void actions_before_newton_step() override
		{
			NB_OVERRIDE(actions_before_newton_step);
		}

		void actions_before_adapt() override
		{
			NB_OVERRIDE(actions_before_adapt);
		}

		void actions_after_adapt() override
		{
			NB_OVERRIDE(actions_after_adapt);
		}

		void _adaptive_solve_checkpoint(int isolve, bool just_adapted) override
		{
			NB_OVERRIDE(_adaptive_solve_checkpoint, isolve, just_adapted);
		}

		bool _recover_from_failed_adaptive_resolve(bool linear_solver_error, int iterations) override
		{
			NB_OVERRIDE(_recover_from_failed_adaptive_resolve, linear_solver_error, iterations);
		}

		void actions_before_distribute() override
		{
			NB_OVERRIDE(actions_before_distribute);
		}

		void actions_after_distribute() override
		{
			NB_OVERRIDE(actions_after_distribute);
		}

		void get_custom_residuals_jacobian(pyoomph::CustomResJacInformation *info) override
		{
			NB_OVERRIDE(get_custom_residuals_jacobian, info);
		}

		double get_residual_scale_factor() override
		{
			NB_OVERRIDE(get_residual_scale_factor);
		}

		void _build_mesh() override
		{
			NB_OVERRIDE(_build_mesh);
		}
	};

}

namespace pyoomph
{
	// Defined in nanobind/expressions.cpp. The ONLY sanctioned way to turn a global parameter into a
	// GiNaC expression: it multiplies the parameter's physical unit in. Writing `0 + w` here instead
	// silently drops that unit, which surfaces as a wrong answer rather than an error.
	GiNaC::ex GiNaCFromGlobalParam(GiNaC::GiNaCGlobalParameterWrapper w);
}

// value/nondim_value share the positivity check, which is on the STORED number: base units are
// positive GiNaC symbols, so the sign of a dimensional value is entirely in that number.
static void pyoomph_set_global_parameter_raw_value(pyoomph::GlobalParameterDescriptor *d, const double &v)
{
	if (v < 0 && d->is_restricted_to_positive_values())
		throw_runtime_error("Cannot set the parameter " + d->get_name() + " to a negative value of " + std::to_string(v) + " since it is restricted to positive values.");
	d->value() = v;
}

// `value`, which may be a plain number or an Expression, as the stored number. A plain number is
// always read as being already in units of the parameter's unit, so a dimensionless parameter and
// every existing script behave exactly as before.
static double pyoomph_global_parameter_to_raw(pyoomph::GlobalParameterDescriptor *d, nb::handle value)
{
	if (nb::isinstance<GiNaC::ex>(value))
		return d->nondimensionalise(nb::cast<GiNaC::ex>(value));
	if (nb::isinstance<GiNaC::GiNaCGlobalParameterWrapper>(value))
		return d->nondimensionalise(pyoomph::GiNaCFromGlobalParam(nb::cast<GiNaC::GiNaCGlobalParameterWrapper>(value)));
	try
	{
		return nb::cast<double>(value);
	}
	catch (...)
	{
		throw_runtime_error("Cannot interpret " + nb::cast<std::string>(nb::repr(value)) + " as a value of the global parameter '" + d->get_name() + "': expected a number or a pyoomph Expression.");
	}
}

static void pyoomph_set_global_parameter_value(pyoomph::GlobalParameterDescriptor *d, nb::handle value)
{
	pyoomph_set_global_parameter_raw_value(d, pyoomph_global_parameter_to_raw(d, value));
}

static nb::class_<GiNaC::GiNaCGlobalParameterWrapper> *py_decl_GlobalParam = NULL;
// static nb::class_<pyoomph::DofAugmentations> *py_decl_DofAugmentations=NULL;
void PyDecl_Problem(nb::module_ &m)
{
	// Forward-declared here (before PyReg_Problem runs) since other translation units may need
	// to refer to the "GiNaC_GlobalParam" Python type before all nanobind classes are registered.
	py_decl_GlobalParam = new nb::class_<GiNaC::GiNaCGlobalParameterWrapper>(
		m, "GiNaC_GlobalParam",
		"A global (scalar) parameter of a Problem, wrapped so that it can be used directly inside "
		"symbolic (GiNaC) expressions, e.g. as a bifurcation-tracking or arclength-continuation parameter. "
		"Obtained via Problem.get_global_parameter().");
	// py_decl_DofAugmentations=new nb::class_<pyoomph::DofAugmentations>(m,"DofAugmentations");
}

namespace
{
	// The two halves of the GIL hook that pyoomph_core declares but cannot implement: it links neither
	// Python nor nanobind (see thread_state.hpp). Installed once at import time below, so that the
	// threaded element loop can hand the GIL over to its workers' Python callbacks.
	void *pyoomph_gil_release()
	{
		return (void *)new nb::gil_scoped_release();
	}
	void pyoomph_gil_acquire(void *token)
	{
		delete (nb::gil_scoped_release *)token;
	}
}

void PyReg_Problem(nb::module_ &m)
{
	pyoomph::install_gil_hooks(&pyoomph_gil_release, &pyoomph_gil_acquire);

	m.def(
		"InitMPI", [](std::vector<std::string> &argv)
		{
			std::vector<char *> c_argv(argv.size() + 1, NULL); // +1 for the trailing NULL sentinel, as in a real argv
			for (unsigned int i = 0; i < argv.size(); i++)
			{
				unsigned l = strlen(argv[i].c_str());
				c_argv[i] = (char *)malloc(sizeof(char) * (l + 1));
				strncpy(c_argv[i], argv[i].c_str(), l);
				c_argv[i][l] = '\0';
			}
			int c_argc = argv.size();
			oomph::MPI_Helpers::init(c_argc, &(c_argv[0]));
			for (unsigned int i = 0; i < argv.size(); i++)
			{
				free(c_argv[i]);
			}
		},
		nb::arg("argv"),
		"Initialize MPI. Must be called (if at all) before any other MPI-related functionality is used. "
		"``argv`` is the list of command line arguments, conventionally with the program name as its first entry.");

	m.def("FinaliseMPI", &oomph::MPI_Helpers::finalize,
		  "Finalize MPI. Must be called once before the program exits if InitMPI() was called.");

	m.def("_write_to_log_file", &pyoomph::write_to_log_file, nb::arg("message"),
		  "Write ``message`` to the currently open problem log file (see Problem._open_log_file()); does nothing if no log file is open.");

	m.def("_setup_mpi_console", &pyoomph::setup_mpi_console, nb::arg("rank"), nb::arg("nproc"), nb::arg("mode"),
		  "Install the MPI console filter for oomph-lib's output. ``mode`` is 'condensed' (only rank 0 "
		  "reaches the terminal, lines indented and blank runs collapsed), 'all' (every rank, tagged with "
		  "its rank and written one whole line at a time) or 'off' (unfiltered). Called by "
		  "pyoomph.generic.logging.setup_mpi_console(), which applies the same policy to Python's print().");

	m.def("_flush_console", &pyoomph::flush_console,
		  "Write out any partial line still held in the MPI console line buffer and flush the terminal.");

	m.def(
		"_get_core_information", []()
		{
			std::map<std::string, std::string> info;
			/*#ifdef VERSION_INFO
				info["core_version"]=VERSION_INFO;
			#endif*/
			return info;
		},
		"Return miscellaneous information about the compiled C++ core (e.g. build/version information) as a dict of strings.");

	m.def("get_verbosity_flag", []()
		  { return pyoomph::pyoomph_verbose; }, "Return the current verbosity level of the C++ core (0: quiet).");
	m.def(
		"set_verbosity_flag", [](int level)
		{ pyoomph::pyoomph_verbose = level; },
		nb::arg("level"),
		"Set the verbosity level of the C++ core (0: quiet, higher values print more diagnostic information).");

	m.def(
		"feenableexcept", []()
		{
#ifdef __gnu_linux__
			feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);
#else
			throw_runtime_error("feenableexcept not supported on this OS");
#endif
		},
		"Enable floating point exceptions (SIGFPE) on division-by-zero, invalid operations and overflow. "
		"Useful to trap the origin of NaN/Inf values in a debugger. Only supported on Linux.");


	// py_decl_DofAugmentations->
	nb::class_<pyoomph::DofAugmentations>(
		m, "DofAugmentations",
		"Collects extra ('augmented') degrees of freedom that are appended to the regular degrees of freedom "
		"of a Problem, e.g. eigenvector components or Lagrange multipliers required for bifurcation tracking "
		"or arclength continuation. Create one via Problem._create_dof_augmentation() and pass it to Problem._add_augmented_dofs().")
		.def("add_vector", &pyoomph::DofAugmentations::add_vector, nb::arg("values"),
			 "Append a vector-valued block of augmented degrees of freedom (e.g. an eigenvector), initialized with ``values``. Returns the start index of this block in the augmented dof vector.")
		.def("add_scalar", &pyoomph::DofAugmentations::add_scalar, nb::arg("value"),
			 "Append a single scalar augmented degree of freedom, initialized with ``value``. Returns its index in the augmented dof vector.")
		.def("add_parameter", &pyoomph::DofAugmentations::add_parameter, nb::arg("parameter_name"),
			 "Append the global parameter ``parameter_name`` as an augmented degree of freedom (e.g. for arclength continuation). Returns its index in the augmented dof vector.")
		.def(
			"split", [](pyoomph::DofAugmentations &augs, unsigned startindex, int endindex)
			{
				std::vector<std::vector<double>> res = augs.split(startindex, endindex);
				std::vector<nb::ndarray<nb::numpy, double>> resA(res.size());
				for (unsigned int i = 0; i < res.size(); i++)
					resA[i] = vector_to_ndarray(res[i]);
				return resA;
			},
			nb::arg("startindex") = 1, nb::arg("endindex") = -1,
			"Split the augmented dof vector into its individual components, one array per add_vector()/add_scalar()/add_parameter() "
			"call. By default (startindex=1), only the augmented dofs are returned, skipping the base problem dofs at index 0; "
			"endindex=-1 means up to and including the last block.");

	py_decl_GlobalParam
		->def_prop_rw(
			"value",
			[](GiNaC::GiNaCGlobalParameterWrapper *self) -> nb::object
			{
				pyoomph::GlobalParameterDescriptor *d = self->get_struct().cme;
				// A dimensionless parameter hands back a plain Python float, exactly as it always has.
				if (!d->has_unit())
					return nb::cast(d->value());
				return nb::cast(d->dimensionalise(d->value()));
			},
			[](GiNaC::GiNaCGlobalParameterWrapper *self, nb::handle v)
			{ pyoomph_set_global_parameter_value(self->get_struct().cme, v); },
			"The current value of this global parameter. For a parameter declared with a unit (see "
			"Problem.define_global_parameter) this is a dimensional Expression and may be assigned one, "
			"e.g. ``p.value = 1.53*pascal``; a plain number is then taken to be in units of ``p.unit``. "
			"For a dimensionless parameter it is a plain float. See also ``nondim_value``.")
		.def_prop_rw(
			"nondim_value",
			[](GiNaC::GiNaCGlobalParameterWrapper *self)
			{ return self->get_struct().cme->value(); },
			[](GiNaC::GiNaCGlobalParameterWrapper *self, const double &v)
			{ pyoomph_set_global_parameter_raw_value(self->get_struct().cme, v); },
			"The stored number of this global parameter, i.e. its value expressed in units of ``unit``. "
			"This is the raw double the generated code reads and that oomph-lib's continuation steps, so "
			"it is what state files, arclength step sizes and parameter derivatives are in terms of. "
			"Identical to ``value`` for a dimensionless parameter.")
		.def_prop_ro(
			"unit",
			[](GiNaC::GiNaCGlobalParameterWrapper *self)
			{ return self->get_struct().cme->get_unit(); },
			"The physical unit this parameter was declared with (1 if it is dimensionless). It also fixes "
			"the scale the parameter is expanded with in the generated code: declared with "
			"``unit=1*pico*liter``, the parameter enters an expression as the stored number times "
			"1e-15*meter^3. A parameter's unit cannot be changed once set.")
		.def(
			"nondimensionalise",
			[](GiNaC::GiNaCGlobalParameterWrapper *self, nb::handle v)
			{ return pyoomph_global_parameter_to_raw(self->get_struct().cme, v); },
			nb::arg("value"),
			"``value``, which may be dimensional, expressed in units of this parameter's ``unit``, as a "
			"plain float. A plain number is passed through unchanged. Raises if ``value`` does not have "
			"this parameter's dimension.")
		.def(
			"_set_unit",
			[](GiNaC::GiNaCGlobalParameterWrapper *self, nb::handle u)
			{
				pyoomph::GlobalParameterDescriptor *d = self->get_struct().cme;
				if (nb::isinstance<GiNaC::ex>(u))
					d->set_unit(nb::cast<GiNaC::ex>(u));
				else
					d->set_unit(GiNaC::ex(nb::cast<double>(u)));
			},
			nb::arg("unit"),
			"Fix this parameter's physical unit. Internal: use the ``unit`` keyword of "
			"Problem.define_global_parameter(), which also guards against setting a unit after the "
			"problem has been initialised. Raises if a different unit is already set.")
		.def(
			"dimensionalise",
			[](GiNaC::GiNaCGlobalParameterWrapper *self, const double &raw)
			{ return self->get_struct().cme->dimensionalise(raw); },
			nb::arg("nondim_value"),
			"The inverse of nondimensionalise(): a number in units of this parameter's ``unit``, turned "
			"back into a dimensional Expression.")
		.def_prop_rw(
			"analytical_derivative",
			[](GiNaC::GiNaCGlobalParameterWrapper *self)
			{ return self->get_struct().cme->get_analytic_derivative(); },
			[](GiNaC::GiNaCGlobalParameterWrapper *self, const bool &v)
			{ self->get_struct().cme->set_analytic_derivative(v); },
			"Whether derivatives of the residuals with respect to this parameter are computed analytically via generated code (True) or by finite differences (False).")
		.def(
			"get_symbol", [](GiNaC::GiNaCGlobalParameterWrapper *self) -> GiNaC::ex
			{ return pyoomph::GiNaCFromGlobalParam(*self); },
			"Return this parameter as a plain GiNaC symbolic expression, detached from the wrapper. For a "
			"parameter declared with a unit this carries that unit, i.e. it is the parameter's stored "
			"number times its ``unit``.")
		.def(
			"_get_symbol_without_unit", [](GiNaC::GiNaCGlobalParameterWrapper *self) -> GiNaC::ex
			{ return 0 + (*self); },
			"The bare, dimensionless parameter leaf, without its unit. Internal: only for code that has to "
			"address the leaf itself, e.g. to differentiate with respect to it (see symbolic_diff). Use "
			"get_symbol() in a model.")

		.def(
			"get_name", [](GiNaC::GiNaCGlobalParameterWrapper *self)
			{ return self->get_struct().cme->get_name(); },
			"Return the name of this global parameter.")
		.def(
			"restrict_to_positive_values", [](GiNaC::GiNaCGlobalParameterWrapper *self)
			{ self->get_struct().cme->restrict_to_positive_values(); },
			"Mark this parameter as restricted to non-negative values; assigning it a negative value afterwards raises a RuntimeError.")

		// Every operator below goes through GiNaCFromGlobalParam so that a dimensional parameter carries
		// its unit into the expression. They are spelled out rather than written as nb::self op nb::self
		// for exactly that reason: the nb::self forms would convert the wrapper with GiNaC's own
		// operators, which know nothing about the unit.
		.def(
			"__neg__", [](const GiNaC::GiNaCGlobalParameterWrapper &self)
			{ return -pyoomph::GiNaCFromGlobalParam(self); },
			nb::is_operator(), "Symbolic negation, returns a GiNaC expression.")

		.def(
			"__add__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::GiNaCGlobalParameterWrapper &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) + pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic addition of two global parameters, returns a GiNaC expression.")
		.def(
			"__add__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::ex &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) + rh; },
			nb::is_operator(), "Symbolic addition with a GiNaC expression, returns a GiNaC expression.")
		.def(
			"__add__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const int &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) + GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic addition with an int, returns a GiNaC expression.")
		.def(
			"__add__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const double &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) + GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic addition with a float, returns a GiNaC expression.")
		.def(
			"__radd__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const int &lh)
			{ return GiNaC::ex(lh) + pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic addition with an int on the left, returns a GiNaC expression.")
		.def(
			"__radd__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const double &lh)
			{ return GiNaC::ex(lh) + pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic addition with a float on the left, returns a GiNaC expression.")

		.def(
			"__sub__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::GiNaCGlobalParameterWrapper &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) - pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic subtraction of two global parameters, returns a GiNaC expression.")
		.def(
			"__sub__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::ex &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) - rh; },
			nb::is_operator(), "Symbolic subtraction with a GiNaC expression, returns a GiNaC expression.")
		.def(
			"__sub__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const int &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) - GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic subtraction with an int, returns a GiNaC expression.")
		.def(
			"__sub__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const double &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) - GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic subtraction with a float, returns a GiNaC expression.")
		.def(
			"__rsub__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const int &lh)
			{ return GiNaC::ex(lh) - pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic subtraction with an int on the left, returns a GiNaC expression.")
		.def(
			"__rsub__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const double &lh)
			{ return GiNaC::ex(lh) - pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic subtraction with a float on the left, returns a GiNaC expression.")

		.def(
			"__mul__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::GiNaCGlobalParameterWrapper &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) * pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic multiplication of two global parameters, returns a GiNaC expression.")
		.def(
			"__mul__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::ex &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) * rh; },
			nb::is_operator(), "Symbolic multiplication with a GiNaC expression, returns a GiNaC expression.")
		.def(
			"__mul__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const int &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) * GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic multiplication with an int, returns a GiNaC expression.")
		.def(
			"__mul__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const double &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) * GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic multiplication with a float, returns a GiNaC expression.")
		.def(
			"__rmul__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const int &lh)
			{ return GiNaC::ex(lh) * pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic multiplication with an int on the left, returns a GiNaC expression.")
		.def(
			"__rmul__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const double &lh)
			{ return GiNaC::ex(lh) * pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic multiplication with a float on the left, returns a GiNaC expression.")

		.def(
			"__truediv__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::GiNaCGlobalParameterWrapper &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) / pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic division of two global parameters, returns a GiNaC expression.")
		.def(
			"__truediv__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::ex &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) / rh; },
			nb::is_operator(), "Symbolic division with a GiNaC expression, returns a GiNaC expression.")
		.def(
			"__truediv__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const int &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) / GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic division with an int, returns a GiNaC expression.")
		.def(
			"__truediv__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const double &rh)
			{ return pyoomph::GiNaCFromGlobalParam(lh) / GiNaC::ex(rh); },
			nb::is_operator(), "Symbolic division with a float, returns a GiNaC expression.")
		.def(
			"__rtruediv__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const int &lh)
			{ return GiNaC::ex(lh) / pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic division with an int on the left, returns a GiNaC expression.")
		.def(
			"__rtruediv__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const double &lh)
			{ return GiNaC::ex(lh) / pyoomph::GiNaCFromGlobalParam(rh); },
			nb::is_operator(), "Symbolic division with a float on the left, returns a GiNaC expression.")

		.def(
			"__pow__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const GiNaC::ex &rh)
			{ return GiNaC::pow(pyoomph::GiNaCFromGlobalParam(lh), rh); },
			nb::is_operator(), "Symbolic exponentiation with a GiNaC expression exponent, returns a GiNaC expression.")
		.def(
			"__pow__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const int &rh)
			{ return GiNaC::pow(pyoomph::GiNaCFromGlobalParam(lh), GiNaC::ex(rh)); },
			nb::is_operator(), "Symbolic exponentiation with an int exponent, returns a GiNaC expression.")
		.def(
			"__pow__", [](const GiNaC::GiNaCGlobalParameterWrapper &lh, const double &rh)
			{ return GiNaC::pow(pyoomph::GiNaCFromGlobalParam(lh), GiNaC::ex(rh)); },
			nb::is_operator(), "Symbolic exponentiation with a float exponent, returns a GiNaC expression.")
		.def(
			"__rpow__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const int &lh)
			{ return GiNaC::pow(GiNaC::ex(lh), pyoomph::GiNaCFromGlobalParam(rh)); },
			nb::is_operator(), "Symbolic exponentiation with an int base and this parameter as exponent, returns a GiNaC expression.")
		.def(
			"__rpow__", [](const GiNaC::GiNaCGlobalParameterWrapper &rh, const double &lh)
			{ return GiNaC::pow(GiNaC::ex(lh), pyoomph::GiNaCFromGlobalParam(rh)); },
			nb::is_operator(), "Symbolic exponentiation with a float base and this parameter as exponent, returns a GiNaC expression.")

		.def(
			"__repr__", [](const GiNaC::GiNaCGlobalParameterWrapper &self)
			{
				std::ostringstream oss;
				GiNaC::print_python pypc(oss);
				pyoomph::GiNaCFromGlobalParam(self).print(pypc);
				return oss.str();
			},
			"Return the Python-style string representation of the parameter's symbol, including its unit "
			"if it has one.")

		.def(
			"__float__", [](const GiNaC::GiNaCGlobalParameterWrapper &self)
			{ return self.get_struct().cme->value(); },
			"Return this parameter's stored number as a Python float, i.e. its value in units of ``unit`` "
			"(same as the ``nondim_value`` property, and as ``value`` for a dimensionless parameter).")

		;

	nb::class_<pyoomph::SparseRank3Tensor>(
		m, "SparseRank3Tensor",
		"Sparse rank-3 tensor storing the Hessian of the residuals with respect to the degrees of freedom, "
		"i.e. entry (i,j,k) corresponds to d^2 R_i / (du_j du_k). Can optionally be symmetric in the last two indices. "
		"Obtained via Problem._assemble_hessian_tensor().")
		.def("get_entries", &pyoomph::SparseRank3Tensor::get_entries,
			 "Return all non-zero entries as a list of (i, j, k, value) tuples.")
		.def(
			"finalize_for_vector_product", [](pyoomph::SparseRank3Tensor &self) -> std::tuple<nb::ndarray<nb::numpy, int>, nb::ndarray<nb::numpy, int>>
			{
				std::vector<int> col_index;
				std::vector<int> row_start;
				std::tie(col_index, row_start) = self.finalize_for_vector_product();
				return std::make_tuple(vector_to_ndarray(col_index), vector_to_ndarray(row_start));
			},
			"Build the compressed-row-storage (CSR) index arrays (column_index, row_start) required by right_vector_mult(); "
			"must be called once before right_vector_mult() is used.")
		.def(
			"right_vector_mult", [](pyoomph::SparseRank3Tensor &self, const nb::ndarray<nb::numpy, double> &vec) -> nb::ndarray<nb::numpy, double>
			{
				std::vector<double> v = ndarray_to_vector(vec);
				std::vector<double> vals = self.right_vector_mult(v);
				return vector_to_ndarray(vals);
			},
			nb::arg("vector"),
			"Contract the tensor with ``vector`` over its last index. Used e.g. to assemble directional Hessian-vector products; "
			"requires finalize_for_vector_product() to have been called beforehand.");

	nb::class_<pyoomph::CustomResJacInformation>(
		m, "CustomResJacInfo",
		"Passed to Problem.get_custom_residuals_jacobian() to hand a fully custom (Python-assembled) residual vector, "
		"and if requested a Jacobian matrix, back to the C++ core. Used when Problem.use_custom_residual_jacobian is set.")
		.def("require_jacobian", &pyoomph::CustomResJacInformation::require_jacobian,
			 "Whether the Jacobian is required in addition to the residual vector for the current assembly.")
		.def("get_parameter_name", &pyoomph::CustomResJacInformation::get_parameter_name,
			 "Name of the global parameter with respect to which a derivative is requested, or an empty string if the plain residual/Jacobian is requested.")
		.def(
			"set_custom_residuals", [](pyoomph::CustomResJacInformation &self, nb::ndarray<nb::numpy, double> r)
			{
				std::vector<double> R = ndarray_to_vector(r);
				self.set_custom_residuals(R);
			},
			nb::arg("residuals"), "Set the custom residual vector (length must match Problem.ndof()).")
		.def(
			"set_custom_jacobian", [](pyoomph::CustomResJacInformation &self, nb::ndarray<nb::numpy, double> jvals, nb::ndarray<nb::numpy, int> colindex, nb::ndarray<nb::numpy, int> rowstart)
			{
				std::vector<double> V = ndarray_to_vector(jvals);
				std::vector<int> I = ndarray_to_vector(colindex);
				std::vector<int> J = ndarray_to_vector(rowstart);

				self.set_custom_jacobian(V, I, J);
			},
			nb::arg("values"), nb::arg("column_index"), nb::arg("row_start"),
			"Set the custom Jacobian matrix in compressed sparse row (CSR) format: ``values`` are the non-zero entries, "
			"``column_index`` their column indices and ``row_start`` the row offsets into ``values``/``column_index`` (length ndof()+1, "
			"or nrow_local+1 once set_row_distribution() has been called).")
		.def("set_row_distribution", &pyoomph::CustomResJacInformation::set_row_distribution,
			 nb::arg("first_row"), nb::arg("nrow_local"), nb::arg("nrow_global"),
			 "Declare that the residual and Jacobian passed in describe only rows [first_row, first_row+nrow_local) of a "
			 "system with nrow_global rows, rather than the whole thing. Column indices stay GLOBAL and the CSR row starts "
			 "must be rebased to the block. Without this call the arrays are taken to be the complete global system, which "
			 "is what a serial assembler returns. The declared block is checked against the distribution the linear solver "
			 "asked for and a mismatch raises, rather than being silently reconciled.");

	nb::class_<oomph::AssemblyHandler>(
		m, "AssemblyHandler",
		"Base class (from oomph-lib) for objects that override how residuals and Jacobians of a Problem are assembled, "
		"e.g. to add the extra equations required for bifurcation tracking or periodic orbit continuation.");

	nb::class_<pyoomph::MyFoldHandler, oomph::AssemblyHandler>(
		m, "FoldHandler",
		"AssemblyHandler activated during fold (limit point / saddle-node) bifurcation tracking. Augments the "
		"system with the null-eigenvector equations and a normalization condition needed to track a fold in a control parameter.")
		.def(
			"get_eigenfunction", [](pyoomph::MyFoldHandler *self) -> nb::ndarray<nb::numpy, double>
			{
				oomph::Vector<oomph::DoubleVector> efuncs;
				self->get_eigenfunction(efuncs);

				size_t n_eigvec = efuncs.size(), ndof = self->get_problem_ndof();
				double *dest = new double[n_eigvec * ndof];
				double *ptr = dest;

				for (unsigned int i = 0; i < efuncs.size(); i++)
				{
					for (unsigned int j = 0; j < self->get_problem_ndof(); j++)
					{
						*ptr = efuncs[i][j];
						ptr++;
					}
				}
				nb::capsule owner(dest, [](void *p) noexcept { delete[] (double *) p; });
				return nb::ndarray<nb::numpy, double>(dest, {n_eigvec, ndof}, owner);
			},
			"Return the null eigenvector(s) associated with the fold, as an array of shape (n_eigenvectors, ndof).")
		.def_prop_rw(
			"FD_step",
			[](pyoomph::MyFoldHandler *h)
			{ return h->FD_step; },
			[](pyoomph::MyFoldHandler *h, double s)
			{ h->FD_step = s; },
			"Step size used for the finite-difference derivatives required internally by the fold tracking equations.")
		.def("get_base_ndof", &pyoomph::MyFoldHandler::get_problem_ndof,
			 "Number of degrees of freedom of the underlying (non-augmented) problem.")
		.def("set_eigenweight", &pyoomph::MyFoldHandler::set_eigenweight, nb::arg("weight"),
			 "Set the weight factor used to scale the eigenvector normalization equation.")
		.def_prop_rw(
			"symmetric_FD",
			[](pyoomph::MyFoldHandler *h)
			{ return h->symmetric_FD; },
			[](pyoomph::MyFoldHandler *h, bool s)
			{ h->symmetric_FD = s; },
			"Whether the internal finite-difference derivatives are evaluated with a symmetric (central) stencil instead of a one-sided one.");

	nb::class_<pyoomph::MyPitchForkHandler, oomph::AssemblyHandler>(
		m, "PitchForkHandler",
		"AssemblyHandler activated during pitchfork bifurcation tracking. Augments the system with the eigenvector "
		"and symmetry-breaking constraint equations required to track a pitchfork bifurcation in a control parameter.")
		.def("get_base_ndof", &pyoomph::MyPitchForkHandler::get_problem_ndof,
			 "Number of degrees of freedom of the underlying (non-augmented) problem.")
		.def("set_eigenweight", &pyoomph::MyPitchForkHandler::set_eigenweight, nb::arg("weight"),
			 "Set the weight factor used to scale the eigenvector normalization equation.");

	nb::class_<pyoomph::MyHopfHandler, oomph::AssemblyHandler>(
		m, "HopfHandler",
		"AssemblyHandler activated during Hopf bifurcation tracking. Augments the system with the (complex) "
		"eigenvector equations and normalization conditions required to track a Hopf bifurcation, including the "
		"associated oscillation frequency, in a control parameter.")
		.def("get_nicely_rotated_eigenfunction", &pyoomph::MyHopfHandler::get_nicely_rotated_eigenfunction,
			 "Return the complex eigenvector of the Hopf mode, rotated in phase so that it has a canonical (reproducible) orientation.")
		.def("set_eigenweight", &pyoomph::MyHopfHandler::set_eigenweight, nb::arg("weight"),
			 "Set the weight factor used to scale the eigenvector normalization equations.")
		.def("get_base_ndof", &pyoomph::MyHopfHandler::get_problem_ndof,
			 "Number of degrees of freedom of the underlying (non-augmented) problem.")
		.def(
			"debug_analytical_filling", [](pyoomph::MyHopfHandler *self, oomph::GeneralisedElement *elem, double eps)
			{ self->debug_analytical_filling(elem, eps); },
			nb::arg("element"), nb::arg("eps"),
			"Debugging helper: compare the analytically assembled Jacobian entries of the Hopf system for ``element`` "
			"against a finite-difference approximation using step size ``eps``.");

	nb::class_<pyoomph::AzimuthalSymmetryBreakingHandler, oomph::AssemblyHandler>(
		m, "AzimuthalSymmetryBreakingHandler",
		"AssemblyHandler used to track azimuthal symmetry-breaking bifurcations on problems with a rotationally "
		"symmetric (axisymmetric) base state, i.e. bifurcations to a non-axisymmetric ('m != 0') mode.")
		.def("set_eigenweight", &pyoomph::AzimuthalSymmetryBreakingHandler::set_eigenweight, nb::arg("weight"),
			 "Set the weight factor used to scale the eigenvector normalization equations.")
		.def("get_base_ndof", &pyoomph::AzimuthalSymmetryBreakingHandler::get_problem_ndof,
			 "Number of degrees of freedom of the underlying (non-augmented, axisymmetric) problem.")
		.def("set_global_equations_forced_zero", &pyoomph::AzimuthalSymmetryBreakingHandler::set_global_equations_forced_zero,
			 nb::arg("base_equations"), nb::arg("eigen_equations"),
			 "Mark global equation numbers of the base state (``base_equations``) and of the eigenfunction (``eigen_equations``) "
			 "that must be forced to zero, e.g. due to boundary conditions enforced on the symmetry axis.");

	nb::class_<pyoomph::PeriodicOrbitHandler, oomph::AssemblyHandler>(
		m, "PeriodicOrbitHandler",
		"AssemblyHandler used to compute and continue periodic orbits (limit cycles) of a Problem in time, discretizing "
		"one period either via a B-spline basis, finite differences between nodal time points, or Floquet mode collocation.")
		.def("backup_dofs", &pyoomph::PeriodicOrbitHandler::backup_dofs,
			 "Backup the current degrees of freedom of the periodic orbit (e.g. before a trial step).")
		.def("restore_dofs", &pyoomph::PeriodicOrbitHandler::restore_dofs,
			 "Restore the degrees of freedom previously saved by backup_dofs().")
		.def("get_base_ndof", &pyoomph::PeriodicOrbitHandler::get_problem_ndof,
			 "Number of degrees of freedom of the underlying (non-augmented) problem.")
		.def("is_floquet_mode", &pyoomph::PeriodicOrbitHandler::is_floquet_mode,
			 "Whether the handler discretizes the orbit using the explicit Floquet mode (with an explicit degree of freedom "
			 "at the end of the period) rather than a B-spline or finite-difference representation.")
		.def("get_time_element_node_indices", &pyoomph::PeriodicOrbitHandler::get_time_element_node_indices,
			 "Return, for each element of the time discretization, the list of time-block (knot) indices it spans. The "
			 "element fills the orbit Jacobian rows of all but the last of these indices, from the columns of all of them, "
			 "so this is the block bidiagonal structure along which the Floquet condensation slices. Empty in the modes "
			 "that have no such structure (central/BDF2/B-spline).")
		.def("get_naive_equation_order", &pyoomph::PeriodicOrbitHandler::get_naive_equation_order,
			 "Return the augmented equation number of each row of the naive, time-major orbit layout "
			 "[u_0 | u_1 | ... | u_nT-1 | T]. On a distributed (--distribute) problem the augmented rows are "
			 "interleaved per rank, so a gathered global orbit Jacobian has to be permuted by this to be read "
			 "time block by time block. Empty when the problem is not distributed, where the two orders agree.")
		.def("get_T", &pyoomph::PeriodicOrbitHandler::get_T, "Return the current period of the tracked periodic orbit.")
		.def("get_num_time_steps", &pyoomph::PeriodicOrbitHandler::n_tsteps,
			 "Return the number of time steps used to discretize one period of the orbit.")
		.def("get_s_integration_samples", &pyoomph::PeriodicOrbitHandler::get_s_integration_samples,
			 "Return a list of (s, weight) sample points in normalized time s in [0,1], such that "
			 "integral_0^1 f(U(s)) ds is approximated by sum(weight_i * f(U(s_i))).")
		.def("update_phase_constraint_information", &pyoomph::PeriodicOrbitHandler::update_phase_constraint_information,
			 "Update the internally stored derivative of the reference orbit, used to enforce the phase constraint that "
			 "pins the otherwise arbitrary time-shift of the periodic orbit.")
		.def("set_dofs_to_interpolated_values", &pyoomph::PeriodicOrbitHandler::set_dofs_to_interpolated_values, nb::arg("s"),
			 "Set the problem's degrees of freedom to the orbit's state interpolated at normalized time ``s`` in [0,1].");

/*
	class PythonAssemblyHandlerTrampoline : public pyoomph::PythonAssemblyHandler
	{
	public:
		using pyoomph::PythonAssemblyHandler::PythonAssemblyHandler;

	};

	nb::class_<pyoomph::PythonAssemblyHandler,PythonAssemblyHandlerTrampoline,oomph::AssemblyHandler>(m,"PythonAssemblyHandler")
		.def(nb::init<>());
		//.def("_after_construction", &pyoomph::PythonAssemblyHandler::_after_construction);
*/


	nb::class_<pyoomph::DynamicJITCode>(
		m, "DynamicJITCode",
		"One JIT-compiled finite element code: a shared library generated from a symbolic equation definition, "
		"loaded and bound to the bulk mesh it was compiled for. Created via "
		"Problem.generate_and_compile_bulk_element_code(); provides the low-level bookkeeping (field indices, "
		"external data links, ...) required by the Python-level Equations/Mesh classes.")
		.def("_exchange_mesh", [](pyoomph::DynamicJITCode *self, MeshHandleBase *mesh_h)
			 { self->set_bulk_mesh(mesh_h->mesh()); }, nb::arg("mesh"),
			 "Change the bulk mesh this element code is bound to (used when remeshing replaces the mesh underneath it).")
		.def("link_external_data", &pyoomph::DynamicJITCode::link_external_data,
			 nb::arg("name"), nb::arg("data"), nb::arg("index"), nb::arg("full_source_name"),
			 "Link an external (non-local) Data value, identified by ``name`` in the generated code, to the given "
			 "oomph-lib ``data`` object and value ``index``; ``full_source_name`` is used for diagnostics.")
		.def("get_nodal_field_index", &pyoomph::DynamicJITCode::get_nodal_field_index, nb::arg("name"),
			 "Return the local index of the nodal field ``name`` in this element code, or a negative value if it is not present.")
		.def("get_discontinuous_field_index", &pyoomph::DynamicJITCode::get_discontinuous_field_index, nb::arg("name"),
			 "Return the local index of the discontinuous (elemental, DG-type) field ``name`` in this element code, or a negative value if it is not present.")
		.def("has_moving_nodes", &pyoomph::DynamicJITCode::has_moving_nodes,
			 "Whether this element code moves its nodes, i.e. uses an ALE (Arbitrary Lagrangian-Eulerian) formulation.")
		.def("get_max_dt_order", &pyoomph::DynamicJITCode::get_max_dt_order,
			 "Return the highest time derivative order (0: steady, 1: first order in time, ...) occurring in this element code.")
		.def("can_be_time_adaptive", &pyoomph::DynamicJITCode::can_be_time_adaptive,
			 "Whether this element code provides the temporal error estimators required for adaptive time stepping.")
		.def("has_parameter_contribution", &pyoomph::DynamicJITCode::has_parameter_contribution, nb::arg("parameter_name"),
			 "Whether the residuals of this element code depend on the global parameter ``parameter_name``.")
		.def("setup_interface_dof_indices", &pyoomph::DynamicJITCode::setup_interface_dof_indices,
			 "Populate and return the mapping of interface degree-of-freedom names to indices, required for continuous "
			 "fields defined only on parts of the mesh boundary (e.g. C2TB-C1 interface fields).")
		.def("get_nodal_field_indices", &pyoomph::DynamicJITCode::get_nodal_field_indices,
			 "Return a mapping from nodal field name to its local index in this element code.")
		.def(
			"set_analytical_jacobian", [](pyoomph::DynamicJITCode *self, bool ana, bool anapos)
			{
				self->get_func_table()->fd_jacobian = !ana;
				self->get_func_table()->fd_position_jacobian = !anapos;
			},
			nb::arg("analytic"), nb::arg("analytic_positions"),
			"Select whether the Jacobian is assembled analytically (via the generated derivative code) or by finite "
			"differences, separately for the ordinary degrees of freedom (``analytic``) and for the nodal position "
			"degrees of freedom in moving-mesh problems (``analytic_positions``).")
		.def("get_elemental_field_indices", &pyoomph::DynamicJITCode::get_elemental_field_indices,
			 "Return a mapping from elemental (discontinuous) field name to its local index in this element code.");

	nb::class_<pyoomph::Problem, pyoomph::PyProblemTrampoline>(
		m, "Problem",
		"C++ core counterpart of a pyoomph Problem: owns the meshes, degrees of freedom, time steppers and the "
		"Newton/arclength/bifurcation-tracking machinery inherited from oomph-lib. The Python-level Problem class "
		"derives from this and overrides the virtual hooks (setup_pinning(), set_initial_condition(), ...).")
		.def(nb::init<>(), "Create a new, empty Problem.")
		.def("assembly_handler_pt", (oomph::AssemblyHandler * &(pyoomph::Problem::*)()) & pyoomph::Problem::assembly_handler_pt, nb::rv_policy::reference,
			 "Return the AssemblyHandler currently used to assemble residuals and Jacobians, e.g. a bifurcation-tracking handler if one is active.")
		.def("enable_store_local_dof_pt_in_elements", &pyoomph::Problem::enable_store_local_dof_pt_in_elements,
			 "Enable storing direct pointers to the local degrees of freedom in each element (an internal performance optimization).")
		.def("setup_pinning", &pyoomph::Problem::setup_pinning,
			 "Hook, overridable in Python, to pin (fix) degrees of freedom before the equation numbers are assigned.")
		.def("set_initial_condition", &pyoomph::Problem::set_initial_condition,
			 "Hook, overridable in Python, to set the initial condition of the problem.")
		// The following are hooks, overridable in Python, called at the corresponding point of a
		// Newton solve/adaptation/distribution; all default to a no-op in the C++ core. Unlike
		// pybind11, nanobind's virtual-override dispatch (see PyProblemTrampoline above) requires
		// every overridable hook to also have a plain (non-overridden) binding under the same name
		// here, used to detect whether a Python subclass has actually overridden it.
		.def("actions_before_newton_solve", &pyoomph::Problem::actions_before_newton_solve,
			 "Hook, overridable in Python, called right before a Newton solve.")
		.def("actions_after_newton_solve", &pyoomph::Problem::actions_after_newton_solve,
			 "Hook, overridable in Python, called right after a Newton solve.")
		.def("actions_before_newton_convergence_check", &pyoomph::Problem::actions_before_newton_convergence_check,
			 "Hook, overridable in Python, called before each Newton convergence check.")
		.def("actions_after_change_in_global_parameter", (void (pyoomph::Problem::*)(const std::string &)) & pyoomph::Problem::actions_after_change_in_global_parameter, nb::arg("parameter_name"),
			 "Hook, overridable in Python, called after the named global parameter has changed (e.g. during continuation).")
		.def("actions_after_parameter_increase", (void (pyoomph::Problem::*)(const std::string &)) & pyoomph::Problem::actions_after_parameter_increase, nb::arg("parameter_name"),
			 "Hook, overridable in Python, called after the named global parameter has been increased.")
		.def("actions_after_newton_step", &pyoomph::Problem::actions_after_newton_step,
			 "Hook, overridable in Python, called after each Newton step.")
		.def("actions_before_newton_step", &pyoomph::Problem::actions_before_newton_step,
			 "Hook, overridable in Python, called before each Newton step.")
		.def("actions_before_adapt", &pyoomph::Problem::actions_before_adapt,
			 "Hook, overridable in Python, called before spatial mesh adaptation.")
		.def("actions_after_adapt", &pyoomph::Problem::actions_after_adapt,
			 "Hook, overridable in Python, called after spatial mesh adaptation.")
		.def("actions_before_distribute", &pyoomph::Problem::actions_before_distribute,
			 "Hook, overridable in Python, called before the problem's meshes are distributed across MPI processes.")
		.def("actions_after_distribute", &pyoomph::Problem::actions_after_distribute,
			 "Hook, overridable in Python, called after the problem's meshes are distributed across MPI processes.")
		.def("_get_jacobian_information_string", &pyoomph::Problem::get_jacobian_information_string,
			 "Return a human-readable summary of the defined fields, residuals and their Jacobian coupling structure, "
			 "together with a flag whether the structure looks consistent; used for diagnostics/debugging.")
		.def_rw("_inversion_remesh_threshold", &pyoomph::Problem::inversion_remesh_threshold,
			 "How many consecutive Newton solves may report an inverted element before the next report is raised as "
			 "InvertedElementRemeshRequest instead of being answered by halving the time step. 0 (the default) disables "
			 "the escalation, i.e. an inversion is always just a rejected step. Set by RemeshWhen(on_inverted_element=True).")
		.def("_get_inversion_reports", &pyoomph::Problem::get_inversion_reports,
			 "How many inverted-element reports the current solve() call has absorbed so far.")
		.def("_reset_inversion_counter", &pyoomph::Problem::reset_inversion_counter,
			 "Start the inverted-element count again; called at the start of every solve() call and after a remesh.")
		.def("_get_proven_matrix_symmetry", &pyoomph::Problem::get_proven_matrix_symmetry, nb::arg("residual_name") = "",
			 "Return (jacobian_symmetric, mass_matrix_symmetric) for the named residual set: True only if every "
			 "contributing block carries the symbolic symmetry proof AND no bifurcation tracking, dof augmentation, "
			 "custom assembler or parameter-derivative replacement is active. False means 'not proven', never 'disproven'.")
		.def("refine_uniformly", (void(pyoomph::Problem::*)()) & pyoomph::Problem::refine_uniformly,
			 "Uniformly refine all refineable meshes of the problem by one level.")
		.def("unrefine_uniformly", (unsigned(pyoomph::Problem::*)()) & pyoomph::Problem::unrefine_uniformly,
			 "Uniformly unrefine all refineable meshes of the problem by one level. Returns the number of elements that could not be unrefined further.")
		.def("assign_eqn_numbers", &pyoomph::Problem::assign_eqn_numbers, nb::arg("assign_local_eqn_numbers") = true,
			 "(Re-)assign the global equation numbers to all degrees of freedom of the problem. Must be called whenever "
			 "the problem structure (meshes, pinning, ...) changes. Returns the total number of degrees of freedom.")
		.def("initialise_dt", (void(pyoomph::Problem::*)(const double &)) & pyoomph::Problem::initialise_dt, nb::arg("dt"),
			 "Set all time steps of all time steppers in the problem to ``dt`` and (re-)assign their weights.")
		.def("assign_initial_values_impulsive", (void(pyoomph::Problem::*)(const double &)) & pyoomph::Problem::assign_initial_values_impulsive, nb::arg("dt"),
			 "Initialize data and nodal positions to simulate an impulsive start from the current configuration, also setting the initial and previous time step to ``dt``.")
		.def("assign_initial_values_impulsive", (void(pyoomph::Problem::*)()) & pyoomph::Problem::assign_initial_values_impulsive,
			 "Initialize data and nodal positions to simulate an impulsive start from the current configuration/solution.")
		.def("get_last_jacobian_setup_time", [](pyoomph::Problem *self)
			 { return self->linear_solver_pt()->jacobian_setup_time(); }, "Return the wall-clock time (in seconds) spent setting up the Jacobian in the most recent linear solve.")
		.def("get_last_linear_solver_solution_time", [](pyoomph::Problem *self)
			 { return self->linear_solver_pt()->linear_solver_solution_time(); }, "Return the wall-clock time (in seconds) spent in the linear solver during the most recent linear solve.")
		.def_prop_rw(
			"max_residuals",
			[](pyoomph::Problem &p)
			{ return p.max_residuals(); },
			[](pyoomph::Problem &p, const double &r)
			{ p.max_residuals() = r; },
			"Maximum desired residual: if the maximum residual exceeds this value at any point during a Newton solve, the solver gives up.")
		.def_prop_rw(
			"apply_Dirichlet_BCs_by_dof_removing",
			[](pyoomph::Problem &p)
			{ return p.are_Dirichlets_by_removing_from_dof_vector(); },
			[](pyoomph::Problem &p, const bool &r)
			{ p.set_Dirichlets_by_removing_from_dof_vector(r); },
			"If True (default), Dirichlet conditions are enforced the oomph-lib way, by removing the corresponding entries from the degree-of-freedom vector. "
			"If False, all Dirichlet dofs are kept as regular degrees of freedom and the assembled system is manipulated afterwards instead.")
		.def_prop_rw(
			"keep_Dirichlet_columns",
			[](pyoomph::Problem &p)
			{ return p.get_keep_Dirichlet_columns(); },
			[](pyoomph::Problem &p, const bool &r)
			{ p.set_keep_Dirichlet_columns(r); },
			"Only with ``apply_Dirichlet_BCs_by_dof_removing = False``. By default (False) the matrix manipulation replaces each Dirichlet row by the "
			"identity AND zeroes that dof's column in every other row. If True, the columns are left in place, so the assembled Jacobian keeps the "
			"coupling J_fd of the free equations to the prescribed values. The Newton step is identical either way (the identity rows force the "
			"update of a prescribed dof to zero, so its column multiplies zero), but the matrix is no longer symmetric, so a symmetric factorisation "
			"is not used. What it buys is sensitivities: solving J^T lambda = dF/dU with this Jacobian, the entries of lambda at the Dirichlet dofs "
			"are exactly dF/d(prescribed value) - the gradient for free-node shape control, with no parametrisation of the boundary. "
			"dR/dp for a parameter appearing in a DirichletBC is exact in both settings.")
		.def_prop_rw(
			"_dof_ordering_mode",
			[](pyoomph::Problem &p)
			{ return p.get_dof_ordering_mode(); },
			[](pyoomph::Problem &p, const std::string &m)
			{ p.set_dof_ordering_mode(m); },
			"Which layout the global degree-of-freedom numbering is permuted into. \"\" (the default) keeps oomph-lib's own order, "
			"which numbers every nodal value of a mesh before any element-internal one. \"reverse\" is a test layout: it is a genuine "
			"bijection that moves nearly every dof, and exists to prove that the renumbering is transparent to the answer. Takes effect "
			"at the next equation numbering, i.e. after the next initialise()/reapply_boundary_conditions()/adapt.")
		.def("_dof_ordering_row_cuts", &pyoomph::Problem::dof_ordering_row_cuts,
			 "The nproc+1 row cut points a replicated MPI run should split the Jacobian at so that no block of the active dof "
			 "layout is cut through. Empty when there is no layout, fewer than two ranks, a distributed problem (where each "
			 "rank's dofs are contiguous already), or when some block is longer than a rank's share.")
		.def("_dof_block_size", [](pyoomph::Problem *self, std::vector<int> fields, unsigned first_row, unsigned nrow_local, bool collective)
			 { return self->dof_block_size(fields, first_row, nrow_local, collective); },
			 nb::arg("fields"), nb::arg("first_row"), nb::arg("nrow_local"), nb::arg("collective"),
			 "(block_size, reason): the constant number of consecutive dofs per node among the dofs of the given global field "
			 "indices (empty: all dofs) whose equations lie in [first_row, first_row+nrow_local), or (1, why not). With "
			 "collective=True every rank must call it and they agree. See dev_docs/dof_ordering.md section 6.3.")
		.def("_set_align_row_split_to_nodes", &pyoomph::Problem::set_align_row_split_to_nodes, nb::arg("flag"),
			 "Whether a replicated MPI run keeps its Jacobian row split off the nodes, so that a block size can be declared. "
			 "Takes effect at the next equation numbering.")
		.def("_get_align_row_split_to_nodes", &pyoomph::Problem::get_align_row_split_to_nodes)
		.def("_node_row_blocks", &pyoomph::Problem::get_node_row_blocks,
			 "The [first,last] equation ranges of the nodes a replicated row split is kept off, for diagnostics and tests.")
		.def("_dof_ordering_blocks", &pyoomph::Problem::get_dof_ordering_blocks,
			 "The [first,last] equation ranges of the active dof layout's blocks, for diagnostics and tests.")
		.def("_clear_dof_ordering_specs", &pyoomph::Problem::clear_dof_ordering_specs,
			 "Drop all dof ordering layouts, i.e. go back to oomph-lib's own numbering.")
		.def("_add_dof_ordering_spec", &pyoomph::Problem::add_dof_ordering_spec, nb::arg("by_element"), nb::arg("patterns"),
			 "Append one dof ordering layout. patterns are glob patterns over _get_global_field_names(), in the order the "
			 "fields should appear within a block; by_element groups an element's dofs rather than a node's. Layouts are "
			 "applied in the order they are added and a dof is claimed by the first one naming its field, so several meshes "
			 "and several layouts compose. A pattern matching no (unclaimed) field is an error, not a no-op.")
		.def_prop_rw(
			"nodal_block_dof_arrangement_used",
			[](pyoomph::Problem &p) -> bool
			{ throw_runtime_error("nodal_block_dof_arrangement_used never had any effect and has been removed. "
								  "Use problem.dof_ordering = NodalBlockOrdering(\"domain/velocity_x\", ...) instead, "
								  "which actually permutes the numbering. See pyoomph.generic.dof_ordering."); return false; },
			[](pyoomph::Problem &p, const bool &r)
			{ throw_runtime_error("nodal_block_dof_arrangement_used never had any effect and has been removed. "
								  "Use problem.dof_ordering = NodalBlockOrdering(\"domain/velocity_x\", ...) instead, "
								  "which actually permutes the numbering. See pyoomph.generic.dof_ordering."); },
			"REMOVED - raises. It set oomph-lib's Block_dof_arrangement_used flag, whose every consumer is commented out in the "
			"vendored copy (linear_solver.cc, linear_algebra_distribution.cc), so setting it did nothing at all. The working "
			"replacement is ``problem.dof_ordering``; see pyoomph.generic.dof_ordering.")
		.def_prop_rw(
			"DTSF_minimum_dt",
			[](pyoomph::Problem &p)
			{ return p.minimum_dt(); },
			[](pyoomph::Problem &p, double v)
			{ p.minimum_dt() = v; },
			"Minimum desired time step during adaptive time stepping; the solve aborts with an error if dt falls below this value.")
		.def_prop_rw(
			"DTSF_maximum_dt",
			[](pyoomph::Problem &p)
			{ return p.maximum_dt(); },
			[](pyoomph::Problem &p, double v)
			{ p.maximum_dt() = v; },
			"Maximum desired time step during adaptive time stepping.")
		.def(
			"_set_globally_convergent_newton_method", [](pyoomph::Problem &p, bool r)
			{ if (r) p.enable_globally_convergent_newton_method(); else p.disable_globally_convergent_newton_method(); },
			nb::arg("active"), "Enable or disable the globally convergent (line-search damped) Newton method.")
		.def_prop_rw(
			"max_newton_iterations",
			[](pyoomph::Problem &p)
			{ return p.max_newton_iterations(); },
			[](pyoomph::Problem &p, const unsigned &r)
			{ p.max_newton_iterations() = r; },
			"Maximum number of Newton iterations for solving before giving up.")
		.def_prop_rw(
			"newton_solver_tolerance",
			[](pyoomph::Problem &p)
			{ return p.newton_solver_tolerance(); },
			[](pyoomph::Problem &p, const double &r)
			{ p.newton_solver_tolerance() = r; },
			"Maximum value in the residual vector to consider the solution as converged during the Newton method.")
		.def_prop_rw(
			"always_take_one_newton_step",
			[](pyoomph::Problem &p)
			{ return p.always_take_one_newton_step(); },
			[](pyoomph::Problem &p, const bool &b)
			{ p.always_take_one_newton_step() = b; },
			"If True, a Newton step is always taken even if the initial residuals are already below the required tolerance.")
		.def_prop_rw(
			"newton_relaxation_factor",
			[](pyoomph::Problem &p)
			{ return p.newton_relaxation_factor(); },
			[](pyoomph::Problem &p, const double &r)
			{ p.newton_relaxation_factor() = r; },
			"Relaxation factor for the Newton method: only a fraction (this value) of the full Newton correction is applied if less than 1 (default 1).")
		.def_prop_rw(
			"DTSF_max_increase_factor",
			[](pyoomph::Problem &p)
			{ return p.DTSF_max_increase_factor(); },
			[](pyoomph::Problem &p, const double &r)
			{ p.DTSF_max_increase_factor() = r; },
			"Maximum possible increase factor of the time step dt between successive time steps in adaptive time stepping.")
		.def_prop_rw(
			"DTSF_min_decrease_factor",
			[](pyoomph::Problem &p)
			{ return p.DTSF_min_decrease_factor(); },
			[](pyoomph::Problem &p, const double &r)
			{ p.DTSF_min_decrease_factor() = r; },
			"Minimum allowed decrease factor of the time step dt between successive time steps in adaptive time stepping; "
			"a proposed reduction below this factor causes the time step to be rejected and retried with a smaller dt.")
		.def_prop_rw(
			"target_error_safety_factor",
			[](pyoomph::Problem &p)
			{ return p.target_error_safety_factor(); },
			[](pyoomph::Problem &p, const double &r)
			{ p.target_error_safety_factor() = r; },
			"Safety factor for adaptive time stepping: the next dt is predicted so that the temporal error hits "
			"this factor times the requested tolerance, rather than the tolerance itself. Must be <= 1. "
			"With the default of 1.0 the prediction aims exactly at the tolerance, so about half of the steps "
			"exceed it and are rejected; values around 0.25-0.40 are usually the most efficient, and values up "
			"to 0.95 mainly improve robustness of the dt prediction.")
		.def_prop_rw(
			"minimum_arclength_ds",
			[](pyoomph::Problem &p)
			{ return p.minimum_ds(); },
			[](pyoomph::Problem &p, const double &r)
			{ p.minimum_ds() = r; },
			"Minimum desired value of the arclength step ds during arclength continuation.")
		.def_prop_rw(
			"keep_temporal_error_below_tolerance",
			[](pyoomph::Problem &p)
			{ return p.get_Keep_temporal_error_below_tolerance(); },
			[](pyoomph::Problem &p, bool s)
			{ p.set_Keep_temporal_error_below_tolerance(s); },
			"If True (default), a time step is rejected and retried with a smaller dt if the temporal error estimate after solving exceeds the requested tolerance.")
		.def_prop_rw(
			"use_custom_residual_jacobian",
			[](pyoomph::Problem &p)
			{ return p.use_custom_residual_jacobian; },
			[](pyoomph::Problem &p, bool s)
			{ p.use_custom_residual_jacobian = s; },
			"If True, residuals/Jacobians are obtained by calling the (Python-overridable) get_custom_residuals_jacobian() hook instead of the generated finite element code.")
		.def_prop_rw(
			"_improved_pitchfork_tracking_on_unstructured_meshes",
			[](pyoomph::Problem &p)
			{ return p.improved_pitchfork_tracking_on_unstructured_meshes; },
			[](pyoomph::Problem &p, bool s)
			{ p.improved_pitchfork_tracking_on_unstructured_meshes = s; },
			"Whether an improved (but more expensive) pitchfork bifurcation tracking scheme is used, required for some unstructured meshes.")
		.def_prop_rw("sparse_assembly_method", &pyoomph::Problem::get_sparse_assembly_method, &pyoomph::Problem::set_sparse_assembly_method,
					  "Method used to assemble the sparse Jacobian matrix: one of \"vectors_of_pairs\", \"two_vectors\", \"maps\", \"lists\" or \"two_arrays\" (see oomph-lib for details).")
		.def_prop_rw("keep_structural_zeros", &pyoomph::Problem::get_keep_structural_zeros, &pyoomph::Problem::set_keep_structural_zeros,
					  "Whether the assembled Jacobian keeps entries that evaluate to exactly zero. By default they are dropped, which makes the sparsity "
					  "pattern depend on the current degrees of freedom and hence change between Newton steps. Keeping them makes the pattern depend on the "
					  "equation numbering alone, so linear solvers can reuse their symbolic phase across solves (see ``jacobian_structure_id``), and every "
					  "diagonal entry is guaranteed to be present. Costs a few percent more nonzeros for single-physics problems, more for weakly coupled "
					  "multi-physics ones.")
		.def_prop_rw("keep_structural_zeros_in_mass_matrix", &pyoomph::Problem::get_keep_structural_zeros_in_secondary_matrices, &pyoomph::Problem::set_keep_structural_zeros_in_secondary_matrices,
					  "Whether ``keep_structural_zeros`` also applies to the secondary matrices of a multi-matrix assembly, i.e. to the mass matrix of the "
					  "eigenproblem assembly. Off by default and usually best left off: the mass matrix is typically several times sparser than the Jacobian "
					  "(only fields carrying a time derivative contribute), so giving it the Jacobian's pattern inflates it for no benefit -- what a stable "
					  "pattern buys is symbolic-factorisation reuse, and the operator being factorised is the Jacobian.")
		.def_prop_rw("prune_structural_zeros_by_field_coupling", &pyoomph::Problem::get_prune_structural_zeros_by_field_coupling, &pyoomph::Problem::set_prune_structural_zeros_by_field_coupling,
					  "Whether the value-independent sparsity pattern is pruned to the field pairs the code generator proves can contribute at all, rather than "
					  "being the full element-connectivity pattern. On by default: pruning reproduced the numerical pattern exactly on every problem measured, "
					  "against up to 1.37x more nonzeros for plain connectivity on weakly coupled multi-physics. Only has an effect together with "
					  "``keep_structural_zeros``. Incompatible with ``sparse_assembly_method=\"lists\"``.")
		.def("_set_solver_requires_explicit_diagonal", &pyoomph::Problem::set_solver_requires_explicit_diagonal, nb::arg("yesno"),
			 "Tell the problem whether the active linear solver needs an explicit entry on every diagonal. Pushed down from the Python solver layer before "
			 "assembling (see GenericLinearSystemSolver.requires_explicit_diagonal); only consulted while ``force_jacobian_diagonal_entries`` has not been "
			 "set explicitly.")
		.def("_set_force_jacobian_diagonal_entries_auto", &pyoomph::Problem::set_force_jacobian_diagonal_entries_auto,
			 "Undo an explicit ``force_jacobian_diagonal_entries`` setting and go back to asking the active linear solver.")
		.def_prop_ro("_force_jacobian_diagonal_entries_is_auto", &pyoomph::Problem::get_force_jacobian_diagonal_entries_is_auto,
			 "Whether the diagonal policy is still being taken from the linear solver rather than from an explicit setting.")
		.def_prop_rw("force_jacobian_diagonal_entries", &pyoomph::Problem::get_force_jacobian_diagonal_entries, &pyoomph::Problem::set_force_jacobian_diagonal_entries,
					  "Whether an entry is kept on every diagonal of the Jacobian, even where no field pair contributes to it -- as a Taylor-Hood "
					  "pressure-pressure block does not, once the pattern is pruned by field coupling.\n\n"
					  "Reading it gives the EFFECTIVE value. By default that is whatever the active linear solver asks for via "
					  "``requires_explicit_diagonal()``, since needing a diagonal is a property of the factorisation and not of the problem: only some PETSc "
					  "factorisations require one, MUMPS does not. Assigning to it overrides the solver in either direction and stops it being consulted "
					  "(call ``_set_force_jacobian_diagonal_entries_auto()`` to undo). Stored zeros are not free -- they change the matrix a direct solver "
					  "sees, hence its pivoting. Only has an effect together with ``keep_structural_zeros``.\n\n"
					  "Setting ``apply_Dirichlet_BCs_by_dof_removing = False`` also forces the diagonal, and that one cannot be overridden: the "
					  "constrained row's identity diagonal is only written where the pattern already has a slot for it, so without it a Dirichlet "
					  "condition on a field with no self-coupling gives an identically zero row.")
#ifdef OOMPH_HAS_MPI
		// oomph-lib only declares this inside its own OOMPH_HAS_MPI guard, so a build configured with
		// PYOOMPH_USE_MPI=OFF does not have it at all.
		.def("_enable_doc_imbalance_in_parallel_assembly", &oomph::Problem::enable_doc_imbalance_in_parallel_assembly,
			 "Make the distributed assembly report its local-stage time and the load imbalance across ranks. Diagnostics for the MPI assembly work. "
			 "Only present in an MPI-enabled build.")
#endif
		.def("_set_num_assembly_threads", &pyoomph::Problem::set_num_assembly_threads, nb::arg("n"),
			  "Number of OpenMP threads the element loop may use. 1 (the default) runs the serial loop unchanged. "
			  "Set through Problem.set_num_threads(), which also passes the count to the linear solver; the command "
			  "line switch --omp N does the same.")
		.def("_get_num_assembly_threads", &pyoomph::Problem::get_num_assembly_threads,
			  "Number of OpenMP threads currently allowed for the element loop.")
		.def("_get_parallel_assemblies_done", &pyoomph::Problem::get_parallel_assemblies_done,
			  "How many element loops have actually run threaded so far. Zero while --omp was not given, and "
			  "still zero if the threaded path declined - which it reports once, but which otherwise looks "
			  "exactly like a working one, since both give the right answer.")
		.def_prop_rw("use_frozen_sparsity", &pyoomph::Problem::get_use_frozen_sparsity, &pyoomph::Problem::set_use_frozen_sparsity,
					  "Whether assembly writes straight into a preallocated CSR through a precomputed scatter map, instead of accumulating into a searchable "
					  "container and compressing it afterwards. Requires a value-independent pattern (``keep_structural_zeros``), and falls back to oomph-lib's "
					  "assembly by itself whenever it cannot apply -- distributed runs, augmented systems (bifurcation tracking), compressed-column output, or "
					  "any element the code generator cannot describe symbolically.")
		.def_prop_rw("use_frozen_distributed_sparsity", &pyoomph::Problem::get_use_frozen_distributed_sparsity, &pyoomph::Problem::set_use_frozen_distributed_sparsity,
					  "The distributed counterpart of ``use_frozen_sparsity``: on a ``--distribute``\\ d run, freeze the whole assembly plan -- which rows this rank "
					  "touches, which rank owns each of them, the column indices, and how the pieces arriving from several ranks merge into one row -- so that only "
					  "values and residuals travel per assembly. oomph-lib redoes all of it every time, and its owner-side merge rescans the row built so far for "
					  "every incoming entry. Falls back to oomph-lib's routine by itself whenever it cannot apply: a replicated problem whose elements are merely "
					  "split across ranks (its element ranges are re-tuned from measured timings, so they are not a function of the equation numbering), a "
					  "residual-only assembly, an augmented system, or a pattern the code generator cannot describe symbolically. Always False in a non-MPI build.")
		.def("_request_newton_abort", &pyoomph::Problem::request_newton_abort, nb::arg("reason"),
			 "Abandon the Newton solve that is currently running. The next residual evaluation raises the same error an ordinary divergence would, so callers "
			 "that already recover from a failed solve (an adaptive time-stepper cutting dt, for instance) need no change. Unlike the mechanism this replaces it "
			 "leaves the dofs untouched, so the rejected state can still be inspected or written out, and it agrees the request across MPI ranks -- the decision "
			 "to reject is usually only visible on the ranks holding the relevant part of the mesh. The reason is printed when the abort fires.")
		.def("_newton_abort_requested", &pyoomph::Problem::newton_abort_requested,
			 "Whether an abort has been requested on THIS rank and not yet consumed. Note that the abort actually fires if any rank has requested one.")
		.def("_get_distributed_residual_rebuild_count", &pyoomph::Problem::get_distributed_residual_rebuild_count,
			 "How many distributed RESIDUAL plans have been built since the problem was created (the equation/exchange half only, used by get_residuals() under "
			 "MPI -- see ``use_frozen_distributed_sparsity``). Counted separately from the matrix plans because get_residuals() installs its own assembly handler "
			 "and would otherwise appear to be a different pattern. Should settle to a small number; zero after a distributed solve means the route never engaged.")
		.def("_get_distributed_frozen_rebuild_count", &pyoomph::Problem::get_distributed_frozen_rebuild_count,
			 "How many distributed assembly plans have been built since the problem was created. A plan costs a round of communication on top of two passes over "
			 "the mesh, so this should settle: if it keeps rising, the pattern is being invalidated every assembly and the frozen route is a pure loss. Zero after "
			 "a distributed solve means the route never engaged at all.")
		.def("setup_interior_facet_halo_scheme", &pyoomph::Problem::setup_interior_facet_halo_scheme,
			 "Give the interior-facet skeletons ('<domain>/_internal_facets_') their halo/haloed element lists and mark the halo facets' own Data as halo. A facet "
			 "between two elements that ended up on different processes exists on both, so without this its unknowns would be numbered once per holder -- two "
			 "independent copies of what is meant to be one single-valued trace. With it, they are numbered on the process that assembles the facet and oomph-lib's "
			 "own machinery copies the numbers and the values to the others. COLLECTIVE, and a no-op serially, on a replicated (non---distribute) run, and when the "
			 "problem has no skeleton. Called from actions_after_adapt() (hence also after distribute()), after remeshing and after loading a state file; there is "
			 "no reason to call it by hand.")
		.def("_condensation_row_cuts", [](pyoomph::Problem *self)
			 { return self->condensation_row_cuts(); },
			 "The row cut points (nproc+1 ascending row indices) that static condensation would like the linear system to be split at on a REPLICATED MPI run, "
			 "so that no element-local block to be eliminated straddles two ranks. Empty when there is no preference: serially, on a distributed problem (where "
			 "oomph's own renumbering already makes each rank's dofs contiguous), or when the selected dofs cannot be covered by short enough blocks -- which is "
			 "what a selection mixing NODAL and element-internal values looks like, since all nodal values are numbered before any internal one.")
		.def("_get_assembly_element_range", [](pyoomph::Problem *self)
			 {
				 unsigned long lo = 0, hi = 0;
				 self->get_assembly_element_range(lo, hi);
				 return std::make_pair((unsigned long)lo, (unsigned long)hi); },
			 "The half-open range of mesh elements this rank evaluates during an assembly, as (first, last+1). On a DISTRIBUTED problem it is the whole element "
			 "list and the halo flag does the selecting; on a REPLICATED MPI run (mpirun without --distribute) it is the slice oomph-lib handed this rank, which "
			 "it re-tunes from measured elemental timings whenever its own assembly routine runs. Exposed because that re-tuning is what a frozen assembly plan "
			 "has to notice: the range is part of the plan and of its freshness check.")
		.def_prop_rw("_use_frozen_sparsity_for_bifurcation_tracking", &pyoomph::Problem::get_use_frozen_sparsity_for_bifurcation_tracking, &pyoomph::Problem::set_use_frozen_sparsity_for_bifurcation_tracking,
			 "Off by default. Lets a bifurcation-tracking assembly handler describe its augmented elemental block (see AugmentedBlockSpec) so that the frozen-sparsity "
			 "assembly can apply to bifurcation tracking as well, which it otherwise cannot: the block is several times larger than the element's own field "
			 "description, so no field-coupling table describes it directly. Measured -45% assembly on a PDE fold tracking and -75% on a periodic orbit (-66% for "
			 "the whole orbit solve), with a bit-identical pattern in both cases. Falls back by itself whenever a handler cannot describe its block -- notably when "
			 "the Hessian is finite-differenced rather than generated, since nothing then bounds what it writes. Left off by default because the augmented pattern is the "
			 "one the handler describes by hand rather than one derived from generated code; turn it on when the assembly time of a tracking run actually matters.")
		.def("_get_frozen_sparsity_rebuild_count", &pyoomph::Problem::get_frozen_sparsity_rebuild_count,
			 "How many frozen sparsity patterns have been built since the problem was created. It should stop growing once a workflow settles: a count that "
			 "keeps rising assembly after assembly means the pattern cache is thrashing (too small for the number of distinct patterns in play), which is "
			 "slower than not caching at all.")
		.def_prop_rw("_frozen_sparsity_cache_capacity", &pyoomph::Problem::get_frozen_sparsity_cache_capacity, &pyoomph::Problem::set_frozen_sparsity_cache_capacity,
			 "How many frozen sparsity patterns are kept at once, keyed by (pattern id, matrix index). Needs to be at least the number of DISTINCT patterns a "
			 "workflow alternates between -- the Jacobian, a preconditioner matrix built from another residual, the mass matrix -- or each will evict the "
			 "others. Raised automatically if a single assembly needs more. Changing it clears the cache.")
		.def("_get_frozen_sparsity_fill_stats", [](pyoomph::Problem &self) {
				 return std::make_pair(self.get_frozen_sparsity_stored_entries(), self.get_frozen_sparsity_zero_entries());
			 },
			 "``(stored, zero)`` summed over every assembly that went through the frozen path since the problem was created (or since "
			 "``_reset_frozen_sparsity_fill_stats()``): how many matrix slots the frozen patterns reserved, and how many of those held exactly zero when the "
			 "assembly finished. A frozen pattern has to be a SUPERSET of the numerically nonzero entries or it could not be reused, so ``zero`` is never 0 in "
			 "general; ``zero/stored`` is the price of freezing -- stored zeros the linear solver still has to carry. Both are 0 if the frozen path never engaged.")
		.def("_get_frozen_fill_breakdown", [](pyoomph::Problem &self) {
				 std::vector<std::tuple<std::string, std::string, unsigned long long, unsigned long long>> out;
				 for (const auto &kv : self.get_frozen_fill_breakdown())
					 out.push_back(std::make_tuple(kv.first.first, kv.first.second, kv.second.first, kv.second.second));
				 return out;
			 },
			 "Diagnostic: ``(row class, column class, scattered, of which zero)`` for every field-coupling block the frozen assembly wrote. Only filled when the "
			 "environment variable ``PYOOMPH_FROZEN_FILL_BREAKDOWN`` is set. A block reading 100% zero means the symbolic coupling table over-marks; zeros spread "
			 "through otherwise-nonzero blocks are terms that vanish numerically at the current parameter values.")
		.def("_get_frozen_sparsity_fill_stats_by_matrix", [](pyoomph::Problem &self) {
				 const auto &st = self.get_frozen_sparsity_stored_by_matrix();
				 const auto &ze = self.get_frozen_sparsity_zero_by_matrix();
				 std::vector<std::pair<unsigned long long, unsigned long long>> out;
				 for (size_t m = 0; m < st.size(); m++) out.push_back(std::make_pair(st[m], m < ze.size() ? ze[m] : 0ull));
				 return out;
			 },
			 "``_get_frozen_sparsity_fill_stats()`` split by matrix index of a multi-matrix assembly: a list of ``(stored, zero)``, one per matrix. "
			 "Matrix 0 is the Jacobian, 1 the mass matrix in an eigenvalue assembly. The aggregate cannot tell a loose Jacobian pattern from a mass "
			 "matrix carried in a pattern that was never meant for it, and those call for different fixes.")
		.def("_reset_frozen_sparsity_fill_stats", &pyoomph::Problem::reset_frozen_sparsity_fill_stats,
			 "Zero the counters behind ``_get_frozen_sparsity_fill_stats()``, so a measurement can exclude setup assemblies.")
		.def("_get_frozen_sparsity_nnz", &pyoomph::Problem::get_frozen_sparsity_nnz, nb::arg("matrix_index") = 0,
			 "Number of nonzeros in the frozen sparsity pattern currently held for the given matrix of a multi-matrix assembly, or 0 if none is built. "
			 "A positive value is the only direct evidence that the preallocated-CSR assembly path actually engaged rather than quietly falling back, "
			 "which is worth checking before believing any benchmark of it.")
		.def_prop_rw("use_static_condensation", &pyoomph::Problem::get_use_static_condensation, &pyoomph::Problem::set_use_static_condensation,
					  "Master switch for static condensation: eliminating the element-local degrees of freedom selected by a ``StaticCondensation`` equation (or by "
					  "``condense_dofs()``) from the linear system before it is handed to the solver, and reconstructing them afterwards. EXPERIMENTAL. Serial "
					  "and distributed (``--distribute``) runs are both supported. "
					  "Off by default, but adding a ``StaticCondensation`` equation to the equation tree switches it on automatically - assigning it "
					  "explicitly, in either direction, always wins over that, so setting it to False is the kill switch that disables the feature wholesale. "
					  "The selection rules are declared independently of it, so a selection can be built up and inspected with this left off. "
					  "The elimination is exact -- the same solution and the same Newton iteration count as with the switch off -- and buys roughly half the "
					  "factorisation time on a Crouzeix-Raviart system. Only Newton solves are affected: residual evaluations, eigenvalue and Hessian "
					  "assemblies, arclength continuation and a bare ``assemble_jacobian()`` always see the full system. Combinations refused with an error rather "
					  "than silently ignored: Jacobian reuse, the globally convergent (line search) Newton method, an MPI run that was never distributed, and a "
					  "selection whose coupled block is split across ranks. Under MPI every refusal is collective, so all ranks raise the same error.")
		.def_prop_rw("static_condensation_max_component_size", &pyoomph::Problem::get_static_condensation_max_component_size, &pyoomph::Problem::set_static_condensation_max_component_size,
					  "Largest connected component of mutually coupled condensed dofs that will be accepted (default 64). Condensation is only a win while the "
					  "selected dofs decompose into small per-element patches, each of which is inverted densely; a selection that instead percolates through the "
					  "mesh (interior-penalty DG velocities, say) would amount to a dense solve and is refused with a diagnostic naming the offending size.")
		.def("_auto_enable_static_condensation", &pyoomph::Problem::auto_enable_static_condensation,
			 "Switch static condensation on because a ``StaticCondensation`` equation is present in the equation tree. Idempotent, and a no-op once "
			 "``use_static_condensation`` has been assigned explicitly, so an explicit False stays a kill switch. Called from the equation's registration hook, "
			 "which fires again after every remeshing - do not call it directly.")
		.def_prop_ro("_use_static_condensation_is_explicit", &pyoomph::Problem::get_use_static_condensation_is_explicit,
					  "Whether ``use_static_condensation`` has been assigned by the user (in either direction) rather than left to the automatic enabling done by a "
					  "``StaticCondensation`` equation.")
		.def("_add_static_condensation_rule", [](pyoomph::Problem &self, MeshHandleBase *mesh_h, const std::string &field, const std::vector<unsigned> &values, const std::string &part)
			 { self.add_static_condensation_rule(mesh_h ? mesh_h->mesh() : NULL, field, values, part); },
			 nb::arg("mesh").none(), nb::arg("field"), nb::arg("values"), nb::arg("part"),
			 "Declare which degrees of freedom static condensation may eliminate. Rules are durable: they name a mesh, a field and a part, so they survive mesh "
			 "adaptation and renumbering, and are re-resolved to concrete data whenever the equation numbering changes. Several rules may be added and their "
			 "selections are unioned; overlaps are harmless. ``part`` is one of ``\"all\"``/``\"internal\"`` (every value of the field's element-internal Data, "
			 "i.e. a DL, D0 or DG field), ``\"bubble\"`` (the cell-interior bubble nodes of a nodal C1TB/C2TB field), or ``\"element_private\"`` (every internal "
			 "Data no other element reads -- ``field`` is ignored, and ``mesh`` may be None to scan every bulk domain or name one domain to restrict the "
			 "selection to it). ``values`` restricts an internal-Data selection to those value indices "
			 "(e.g. the gradient modes of a DL pressure), or selects all of them when empty. Pinned and constrained values are never selected. "
			 "Use a ``StaticCondensation`` equation, or ``Problem.condense_dofs()``, rather than this directly: those keep the rule set in sync with the meshes, "
			 "which this does not - a rule holds the mesh it was given, and remeshing replaces that mesh.")
		.def("_clear_static_condensation_rules", &pyoomph::Problem::clear_static_condensation_rules,
			 "Drop all static condensation rules, along with anything resolved from them. Does not change ``use_static_condensation``.")
		.def("_update_static_condensation_selection", &pyoomph::Problem::update_static_condensation_selection,
			 "Resolve the static condensation rules to concrete degrees of freedom now. Happens by itself when the selection is needed; calling it explicitly is "
			 "only useful for inspection and tests. Raises if a rule names a field the domain does not have, or asks for a part the field cannot provide.")
		.def("_get_static_condensation_dofs", [](pyoomph::Problem &self) { return self.get_static_condensation_dof_eqns(); },
			 "The global equation numbers currently selected for condensation, sorted ascending. Resolves the rules first if necessary. Pinned dofs never appear, "
			 "so this shrinks when boundary conditions are applied to a selected field.")
		.def("_get_static_condensation_stats", [](pyoomph::Problem &self) {
				 nb::dict res;
				 res["n_rules"] = self.get_static_condensation_n_rules();
				 res["n_selected"] = self.get_static_condensation_n_selected();
				 res["n_data"] = (unsigned long)self.get_static_condensation_selection().size();
				 res["n_valid_eqns"] = (unsigned long)self.get_static_condensation_dof_eqns().size();
				 res["per_rule"] = self.get_static_condensation_rule_counts();
				 res["plan_rebuilds"] = self.get_condensation_plan_rebuild_count();
				 const pyoomph::CondensationPlan *plan = self.get_condensation_plan();
				 res["has_plan"] = (plan != NULL);
				 if (plan)
				 {
					 unsigned long smin = 0, smax = 0, ssum = 0;
					 unsigned long long fill_slots = 0;
					 for (unsigned i = 0; i < plan->components.size(); i++)
					 {
						 const unsigned n = plan->components[i].nL();
						 if (!i || n < smin) smin = n;
						 if (n > smax) smax = n;
						 ssum += n;
						 fill_slots += (unsigned long long)plan->components[i].nE() * plan->components[i].nE();
					 }
					 const unsigned long nc = (unsigned long)plan->components.size();
					 res["n_components"] = nc;
					 res["component_size_min"] = smin;
					 res["component_size_max"] = smax;
					 res["component_size_mean"] = (nc ? (double)ssum / (double)nc : 0.0);
					 res["full_nnz"] = plan->full_nnz;
					 res["condensed_nnz"] = (unsigned long)plan->cond_nnz();
					 res["n_passthrough"] = (unsigned long)plan->passthrough_full_slot.size();
					 res["n_fill_slots"] = fill_slots;
					 // Entries the condensed pattern has that neither came from the full pattern nor are one
					 // of the identity rows: the actual price of the Schur fill-in.
					 res["n_fill_in_entries"] = (unsigned long)plan->cond_nnz() - (unsigned long)plan->passthrough_full_slot.size() - (unsigned long)plan->condensed_eqns.size();
					 // Distributed: every number above is THIS RANK's (the pattern sizes describe its owned
					 // row block, and n_components counts the components it merely holds an E row of as
					 // well). The four below separate the two kinds and are the positive signal that the
					 // cross-rank paths are being used at all -- with all of them zero, a "distributed"
					 // plan is doing nothing a serial one would not.
					 res["distributed"] = plan->distributed;
					 if (plan->distributed)
					 {
						 unsigned long owned = 0, foreign_E = 0;
						 for (unsigned i = 0; i < plan->components.size(); i++)
						 {
							 const pyoomph::CondensationComponent &comp = plan->components[i];
							 if (comp.owner_rank != (int)plan->my_rank) continue;
							 owned++;
							 for (unsigned j = 0; j < comp.nE(); j++)
								 if (comp.E_dx_row[j] < 0) foreign_E++;
						 }
						 res["n_components_owned"] = owned;
						 res["n_components_remote"] = (unsigned long)plan->components.size() - owned;
						 // E dofs whose row another rank owns, so their Newton increment is recovered from the
						 // halo-synchronised value rather than from dx.
						 res["n_foreign_E"] = foreign_E;
						 // Component operators shipped out / taken in per assembly.
						 res["n_operator_sends"] = (unsigned long)plan->xy_send_comp.size();
						 res["n_operator_recvs"] = (unsigned long)plan->xy_recv_comp.size();
					 }
				 }
				 return res;
			 },
			 "Introspection on the resolved condensation selection: ``n_rules``, ``n_selected`` (values in the union), ``n_data`` (Data objects holding at least "
			 "one of them), ``n_valid_eqns`` (of those, how many have a global equation number -- equal to ``n_selected``, since pinned values are not selected in "
			 "the first place) and ``per_rule`` (how many values each rule selected, in rule order; these sum to more than ``n_selected`` when rules overlap). "
			 "If an elimination plan has been built (see ``_build_condensation_plan()``), ``has_plan`` is True and the dictionary additionally reports "
			 "``n_components`` and the component size ``component_size_min``/``_max``/``_mean``, the matrix sizes ``full_nnz`` and ``condensed_nnz``, and the "
			 "split of the condensed entries into ``n_passthrough`` (copied verbatim from the full matrix), ``n_fill_slots`` (positions the Schur complements "
			 "write to, counting overlaps with the pass-through ones) and ``n_fill_in_entries`` (entries that the full pattern did not have at all). "
			 "On a DISTRIBUTED problem all of those describe this rank's own row block, ``distributed`` is True, and the split into local and cross-rank work "
			 "is reported as ``n_components_owned`` (this rank forms their Schur operators), ``n_components_remote`` (it only holds one of their E rows), "
			 "``n_foreign_E`` (E dofs whose row another rank owns, whose Newton increment is therefore recovered from the halo-synchronised value rather than "
			 "from dx) and ``n_operator_sends``/``n_operator_recvs`` (component operators exchanged per assembly).")
		.def("_build_condensation_plan", [](pyoomph::Problem &self) { return self.acquire_condensation_plan() != NULL; },
			 "Build (or refresh) the static condensation elimination plan for the current sparsity pattern, and report whether there is one. False means there "
			 "is nothing to condense or the route does not apply -- no dofs selected, a value-dependent sparsity pattern, an augmented system, or (distributed) "
			 "no frozen distributed pattern to build on yet, which is the case until the first Jacobian of a structure id has been assembled. "
			 "Raises if the selection cannot be eliminated: a coupling component larger than ``static_condensation_max_component_size``, a block that is "
			 "structurally singular because a selected dof has no selected equation determining it, or (distributed) a block split across ranks. Test and "
			 "diagnostic entry point; the solve path builds the plan by itself. COLLECTIVE on a distributed problem -- calling it on one rank alone hangs.")
		.def("_get_condensation_component_sizes", [](pyoomph::Problem &self) {
				 std::vector<std::pair<unsigned, unsigned>> res;
				 const pyoomph::CondensationPlan *plan = self.get_condensation_plan();
				 if (plan)
					 for (const auto &c : plan->components) res.push_back(std::make_pair(c.nL(), c.nE()));
				 return res;
			 },
			 "For each connected component of the built plan, the pair (number of condensed dofs, number of retained dofs it couples to). Empty when no plan "
			 "has been built. Components come in ascending order of their smallest equation number, so the list is reproducible.")
		.def_prop_rw("_debug_force_condensed_assembly", &pyoomph::Problem::get_debug_force_condensed_assembly, &pyoomph::Problem::set_debug_force_condensed_assembly,
					  "TEST ONLY. Makes every Jacobian assembly apply static condensation, without a Newton solve being in progress, so that the condensed system "
					  "can be inspected and refereed at a fixed state. Requires ``use_static_condensation`` to be on as well; it does not switch condensation on "
					  "by itself, and it does not reconstruct the eliminated dofs. Do not use it in a solve.")
		.def("_last_jacobian_was_condensed", &pyoomph::Problem::get_last_jacobian_was_condensed,
			 "Whether the most recent Jacobian assembly actually handed back the condensed system. False whenever condensation was not requested or quietly "
			 "declined (a bifurcation/eigen assembly handler, an augmented system, nothing selected), which is the only direct evidence that the path engaged. "
			 "Written by ``get_jacobian()`` alone, so an eigenproblem or mass-matrix assembly leaves it reporting on the preceding Newton step; check the size "
			 "of the matrix those produce instead.")
		.def_prop_ro("jacobian_structure_id", &pyoomph::Problem::get_jacobian_structure_id,
					  "Identifier of the current Jacobian sparsity pattern. Anything derived from the pattern stays valid as long as this value is unchanged "
					  "and non-zero. It is 0 whenever ``keep_structural_zeros`` is off, since the pattern is then value-dependent and cannot be reused.")
		.def("_benchmark_elemental_assembly", &pyoomph::Problem::benchmark_elemental_assembly,
			 nb::arg("n_repeat"), nb::arg("with_jacobian") = true, nb::arg("with_mass_matrix") = false,
			 "Time only the elemental part of an assembly (evaluating each element's residual/Jacobian, discarding the result), averaged over ``n_repeat`` "
			 "passes. Subtracting this from a full assembly isolates the cost of scattering into the sparse matrix. Instrumentation, not a solver routine.")
		.def_prop_rw("dist_problem_matrix_distribution", &pyoomph::Problem::get_dist_problem_matrix_distribution, &pyoomph::Problem::set_dist_problem_matrix_distribution,
					  "How the Jacobian matrix rows are distributed across MPI processes in a distributed problem: one of \"default\", \"problem\" or \"uniform\". No-op without MPI support.")
		.def("adaptive_unsteady_newton_solve", (double(pyoomph::Problem::*)(const double &, const double &)) & pyoomph::Problem::adaptive_unsteady_newton_solve,
			 nb::arg("dt_desired"), nb::arg("epsilon"),
			 "Attempt to advance time by ``dt_desired``, halving the time step on non-convergence until it succeeds or falls below the minimum time step. "
			 "``epsilon`` is the desired magnitude of the global temporal error at each time step. Always shifts the time history values. "
			 "Returns the suggested next time step, to be passed again as ``dt_desired``.")
		.def("_adapt", &pyoomph::Problem::_adapt, "Perform a single spatial adaptation step (mesh refinement/unrefinement). Returns (n_refined, n_unrefined).")
		.def("_adaptive_solve_checkpoint", &pyoomph::Problem::_adaptive_solve_checkpoint,
			 nb::arg("isolve"), nb::arg("just_adapted"),
			 "Called by oomph-lib immediately before (``just_adapted=False``) and after every mesh adaptation inside an adaptive Newton solve. "
			 "Override in Python to snapshot the state; the pre-adapt call is the last moment at which the (converged) pre-adapt state exists.")
		.def("_recover_from_failed_adaptive_resolve", &pyoomph::Problem::_recover_from_failed_adaptive_resolve,
			 nb::arg("linear_solver_error"), nb::arg("iterations"),
			 "Called by oomph-lib when the Newton solve after a mesh adaptation failed, instead of abandoning the run. "
			 "Return True after restoring a consistent state to have the failure reported as a catchable SpatialAdaptResolveError; "
			 "return False (the default) to keep the old, fatal behaviour.")
		.def("adaptive_unsteady_newton_solve", (double(pyoomph::Problem::*)(const double &, const double &, const bool &)) & pyoomph::Problem::adaptive_unsteady_newton_solve,
			 nb::arg("dt_desired"), nb::arg("epsilon"), nb::arg("shift_values"),
			 "Same as the two-argument overload, but ``shift_values`` controls whether the time history values are shifted.")
		.def("unsteady_newton_solve", (void(pyoomph::Problem::*)(const double &, const bool &)) & pyoomph::Problem::unsteady_newton_solve,
			 nb::arg("dt"), nb::arg("shift_values"),
			 "Advance time by ``dt`` and solve by Newton's method. ``shift_values`` controls whether the current data values are shifted "
			 "to the storage locations of the previous time step before the solve (must be True on the very first time step).")
		.def("unsteady_newton_solve", (void(pyoomph::Problem::*)(const double &, const unsigned &, const bool &, const bool &)) & pyoomph::Problem::unsteady_newton_solve,
			 nb::arg("dt"), nb::arg("max_adapt"), nb::arg("first"), nb::arg("shift") = true,
			 "Advance time by ``dt`` with up to ``max_adapt`` rounds of spatial mesh adaptation to satisfy the error targets of the refineable submeshes. "
			 "If ``first`` is True, the initial conditions are re-assigned after each mesh adaptation. ``shift`` controls whether time history values are shifted.")
		.def("doubly_adaptive_unsteady_newton_solve",
			 (double(pyoomph::Problem::*)(const double &, const double &, const unsigned &, const unsigned &, const bool &, const bool &)) & pyoomph::Problem::doubly_adaptive_unsteady_newton_solve,
			 nb::arg("dt"), nb::arg("epsilon"), nb::arg("max_adapt"), nb::arg("suppress_resolve_after_spatial_adapt_flag"), nb::arg("first"), nb::arg("shift") = true,
			 "Advance time by ``dt``, first performing temporal adaptation (adjusting dt until the temporal error tolerance ``epsilon`` is met), then up to "
			 "``max_adapt`` rounds of spatial adaptation without re-checking the temporal error. If ``first`` is True, the initial conditions are re-assigned "
			 "after mesh adaptation. ``shift`` controls whether time history values are shifted. Returns the suggested next time step.")
		.def("newton_solve", (void(pyoomph::Problem::*)(unsigned const &)) & pyoomph::Problem::newton_solve, "Perform a newton solve", nb::arg("max_adapt") = 0)
		.def("steady_newton_solve", (void(pyoomph::Problem::*)(unsigned const &)) & pyoomph::Problem::steady_newton_solve, "Perform a steady newton solve", nb::arg("max_adapt") = 0)
		.def("_arc_length_step", &pyoomph::Problem::arc_length_step, nb::arg("parameter_name"), nb::arg("ds"), nb::arg("max_adapt"),
			 "Perform one pseudo-arclength continuation step of size ``ds`` in the global parameter ``parameter_name``, with up to ``max_adapt`` rounds of spatial adaptation.")
		.def("get_arc_length_parameter_derivative", &pyoomph::Problem::get_arc_length_parameter_derivative,
			 "Return the current derivative of the continuation parameter with respect to arclength.")
		.def("_set_arc_length_parameter_derivative", &pyoomph::Problem::set_arc_length_parameter_derivative, nb::arg("dp_ds"),
			 "Set the derivative of the continuation parameter with respect to arclength.")
		.def("_update_dof_vectors_for_continuation", &pyoomph::Problem::update_dof_vectors_for_continuation, nb::arg("ddof"), nb::arg("current"),
			 "Update the internally stored dof-derivative (``ddof``) and current-dof (``current``) vectors used by arclength continuation.")
		.def("_update_param_info_for_continuation", &pyoomph::Problem::update_param_info_for_continuation, nb::arg("dparam_ds"), nb::arg("param0"),
			 "Update the internally stored continuation parameter derivative and reference value used by arclength continuation.")
		.def("get_arc_length_theta_sqr", &pyoomph::Problem::get_arc_length_theta_sqr,
			 "Return theta^2, the weighting parameter that controls the proportion of the arclength taken up by the continuation parameter.")
		.def("_get_arclength_state", &pyoomph::Problem::get_arclength_state,
			 "Snapshot of everything reset_arc_length_parameters() discards except the dof vectors: "
			 "[theta^2, sign_of_jacobian, continuation_direction, parameter_derivative, "
			 "first_jacobian_sign_change, arc_length_step_taken]. Restore with _set_arclength_state.")
		.def("_set_arclength_state", &pyoomph::Problem::set_arclength_state, nb::arg("state"),
			 "Put back a snapshot taken by _get_arclength_state.")
		.def("_set_arc_length_theta_sqr", &pyoomph::Problem::set_arc_length_theta_sqr, nb::arg("theta_sqr"),
			 "Set theta^2, the weighting parameter that controls the proportion of the arclength taken up by the continuation parameter.")
		.def("_set_arclength_parameter", &pyoomph::Problem::set_arclength_parameter, nb::arg("name"), nb::arg("value"),
			 "Set an internal named arclength-continuation setting (e.g. \"use_continuation_timestepper\" or \"Desired_newton_iterations_ds\") to ``value``.")
		.def("_start_bifurcation_tracking", &pyoomph::Problem::start_bifurcation_tracking,
			 nb::arg("parameter_name"), nb::arg("bifurcation_type"), nb::arg("block_solve"), nb::arg("eigenvector1"), nb::arg("eigenvector2"), nb::arg("omega"), nb::arg("special_residual_forms"), nb::arg("eigenvector_scaling") = "unit",
			 "Activate bifurcation tracking with respect to the global parameter ``parameter_name``. ``bifurcation_type`` selects the kind of bifurcation "
			 "(e.g. fold, pitchfork, Hopf or azimuthal), ``eigenvector1``/``eigenvector2`` are the (real/imaginary) starting eigenvector guess(es), ``omega`` "
			 "the starting guess for the (Hopf/azimuthal) eigenvalue frequency, and ``special_residual_forms`` maps residual names to alternative forms used for the tracking equations. "
			 "``eigenvector_scaling`` selects how the eigenvector normalisation constraint is scaled: \"unit\" (default) keeps a unit-length eigenvector guess and the constraint c.y=1, "
			 "whereas \"auto\" normalises the guess by its largest entry and moves the constraint's right-hand side to match, keeping the eigenvector unknowns of order one on large problems.")
		.def("_start_orbit_tracking", &pyoomph::Problem::start_orbit_tracking,
			 nb::arg("history"), nb::arg("period"), nb::arg("bspline_order"), nb::arg("gl_order"), nb::arg("knots"), nb::arg("T_constraint_mode"),
			 "Activate periodic orbit tracking (see PeriodicOrbitHandler), starting from the time ``history`` of dof snapshots covering one period ``period``. "
			 "``bspline_order``/``knots`` select a B-spline discretization of the orbit if >=0, ``gl_order`` the Gauss-Legendre collocation order, and "
			 "``T_constraint_mode`` selects how the period/phase of the orbit is pinned (0: plane constraint, 1: period constraint).")
		.def("_get_max_dt_order", &pyoomph::Problem::get_max_dt_order,
			 "Return the highest time derivative order (0: steady, 1: first order, ...) occurring anywhere in the problem.")
		//.def("_start_custom_augmented_system", &pyoomph::Problem::start_custom_augmented_system)
		.def("_reset_augmented_dof_vector_to_nonaugmented", &pyoomph::Problem::reset_augmented_dof_vector_to_nonaugmented,
			 "Deactivate any augmented degrees of freedom, restoring the plain (non-augmented) dof vector, e.g. after bifurcation/orbit tracking has been stopped.")
		.def("_create_dof_augmentation", &pyoomph::Problem::create_dof_augmentation, nb::rv_policy::take_ownership,
			 "Create a new (empty) DofAugmentations object for this problem, to be filled and passed to _add_augmented_dofs().")
		.def("_get_n_unaugmented_dofs", &pyoomph::Problem::get_n_unaugmented_dofs,
			 "Return the number of degrees of freedom of the underlying problem, excluding any currently active augmented degrees of freedom.")
		.def("_add_augmented_dofs", &pyoomph::Problem::add_augmented_dofs, nb::arg("augmentations"),
			 "Append the degrees of freedom collected in ``augmentations`` (a DofAugmentations object) to the problem's dof vector and re-build the dof distribution.")
		.def("_enable_store_local_dof_pt_in_elements", &pyoomph::Problem::enable_store_local_dof_pt_in_elements,
			 "Enable storing direct pointers to the local degrees of freedom in each element (an internal performance optimization).")
		.def("after_bifurcation_tracking_step", &pyoomph::Problem::after_bifurcation_tracking_step,
			 "Hook called after each solve step while bifurcation tracking is active, to update internally cached tracking information.")
		.def("get_custom_residuals_jacobian", &pyoomph::Problem::get_custom_residuals_jacobian, nb::arg("info"),
			 "Hook, overridable in Python, that fills ``info`` (a CustomResJacInfo) with a custom residual vector and, if requested, Jacobian; used together with use_custom_residual_jacobian.")
		.def("_unpin_Dirichlet_dofs_for_matrix_manipulation", &pyoomph::Problem::unpin_Dirichlet_dofs_for_matrix_manipulation,
			 "Unpin the Dirichlet degrees of freedom again after they were removed from the linear system by matrix manipulation (only relevant if apply_Dirichlet_BCs_by_dof_removing is False).")
		.def("get_bifurcation_tracking_mode", &pyoomph::Problem::get_bifurcation_tracking_mode,
			 "Return the currently active bifurcation tracking mode as a string (e.g. \"fold\", \"pitchfork\", \"hopf\", \"azimuthal\"), or an empty string if no bifurcation is being tracked.")
		.def("_get_bifurcation_eigenvector", &pyoomph::Problem::get_bifurcation_eigenvector,
			 "Return the (possibly complex) eigenvector currently associated with the active bifurcation tracking, evaluated at the base (non-augmented) degrees of freedom.")
		.def("_get_bifurcation_tracking_info", &pyoomph::Problem::get_bifurcation_tracking_info,
			 "Return a tuple (is_tracking, eigenvalue) describing whether a bifurcation is currently being tracked and, if so, its (possibly complex) eigenvalue.")
		.def("_get_bifurcation_omega", &pyoomph::Problem::get_bifurcation_omega,
			 "Return the imaginary part (angular frequency) of the eigenvalue of the currently tracked Hopf or azimuthal bifurcation.")
		.def("_get_lambda_tracking_real", [](pyoomph::Problem *self)
			 { return *self->get_lambda_tracking_real(); }, "Return the real part of lambda used for eigenbranch tracking.")
		.def("_set_lambda_tracking_real", [](pyoomph::Problem *self, double lr)
			 { *self->get_lambda_tracking_real() = lr; }, nb::arg("lambda_real"), "Set the real part of lambda used for eigenbranch tracking.")
		//.def("reset_arc_length_parameters", &pyoomph::Problem::reset_arc_length_parameters)
		.def("reset_arc_length_parameters", [](pyoomph::Problem *self)
			 { self->reset_arc_length_parameters(); }, "Reset all internal arclength continuation parameters (theta^2, sign of Jacobian, continuation direction, parameter derivative, ...) to their default starting values.")
		.def("_compute_arclength_tangent", &pyoomph::Problem::compute_arclength_tangent, nb::arg("parameter_name"),
			 "Compute the arclength derivatives (d(dof)/ds and dparameter/ds) at the current solution without taking a continuation step. "
			 "Requires a non-singular Jacobian, i.e. not at a bifurcation.")
		.def("_set_dof_direction_arclength", &pyoomph::Problem::set_dof_direction_arclength, nb::arg("direction"),
			 "Set the direction vector along which the dof-derivative for arclength continuation is initialized/oriented.")
		.def(
			"get_parameter_derivative", [](pyoomph::Problem *self, const std::string &parameter_name)
			{ return vector_to_ndarray(self->get_parameter_derivative(parameter_name)); },
			nb::arg("parameter_name"),
			"Return the derivative of the residual vector with respect to the global parameter ``parameter_name`` (i.e. dR/dparam), evaluated at the current state.")
		.def(
			"get_arclength_dof_derivative_vector", [](pyoomph::Problem *self)
			{ return vector_to_ndarray(self->get_arclength_dof_derivative_vector()); },
			"Return the current derivative of the degrees of freedom with respect to arclength, as used/updated during arclength continuation.")
		.def(
			"get_arclength_dof_current_vector", [](pyoomph::Problem *self)
			{ return vector_to_ndarray(self->get_arclength_dof_current_vector()); },
			"Return the degrees of freedom at the last converged point on the arclength continuation branch.")
		.def(
			"get_global_parameter", [](pyoomph::Problem *self, const std::string &n) -> GiNaC::GiNaCGlobalParameterWrapper
			{ auto *gpd = self->assert_global_parameter(n); return GiNaC::GiNaCGlobalParameterWrapper(gpd); },
			nb::rv_policy::reference, nb::arg("parameter_name"),
			"Return a global parameter. If it does not exist, it will be added and initialized with value 0.")
		.def("get_global_parameter_names", &pyoomph::Problem::get_global_parameter_names,
			 "Return the names of all global parameters currently defined on this problem, sorted alphabetically.")
		.def(
			"get_current_dofs", [](pyoomph::Problem *self)
			{
				auto rs = self->get_current_dofs();
				// Both halves as numpy arrays, not one array and one Python list: they are parallel to
				// each other and to every other dof-length vector this class hands out, and callers
				// index and mask with them (dofs[~is_positional]), which a list cannot do.
				return std::make_tuple(vector_to_ndarray(std::get<0>(rs)), vector_to_ndarray(std::get<1>(rs)));
			},
			"Return a tuple (values, is_positional) of numpy arrays with the current values of all degrees of freedom and, for each, whether it is a nodal position (mesh coordinate) degree of freedom rather than a field value.")
		.def(
			"get_history_dofs", [](pyoomph::Problem *self, unsigned t)
			{
				auto rs = self->get_history_dofs(t);
				return vector_to_ndarray(rs);
			},
			nb::arg("t"), "Return the values of all degrees of freedom at history/time level ``t`` (t=0: current values, t=1: previous time step, ...).")
		.def(
			"_get_local_dof_values", [](pyoomph::Problem *self)
			{ return vector_to_ndarray(self->get_local_dof_values()); },
			"Return this process's block of the degree-of-freedom vector as a numpy array. Unlike get_current_dofs(), this is NOT gathered: "
			"serially and on a replicated MPI run it is the whole vector, but under --distribute it holds only the rows this process owns.")
		.def_prop_rw(
			"residual_scale_hook_active",
			[](pyoomph::Problem &p)
			{ return p.residual_scale_hook_active; },
			[](pyoomph::Problem &p, bool s)
			{ p.residual_scale_hook_active = s; },
			"If True, the assembled residual is multiplied by get_residual_scale_factor() before it reaches the Newton solver. Set by "
			"Problem.set_deflation_operator(); left False otherwise so that problems without deflation never call into the hook.")
		.def("get_residual_scale_factor", &pyoomph::Problem::get_residual_scale_factor,
			 "Return the scalar the assembled residual vector is multiplied by before it reaches the Newton solver. Returns 1.0 unless a "
			 "deflation operator is installed, which overrides this to make Newton unable to converge onto an already-known solution. The "
			 "Jacobian is deliberately left unscaled; the linear solver compensates by rescaling the Newton step.")
				.def("get_last_residual_convergence", &pyoomph::Problem::get_last_residual_convergence,
			 "Return the maximum residual recorded at the start of, and after each iteration of, the most recent Newton solve; useful for diagnosing convergence behavior.")
		.def(
			"get_residuals", [](pyoomph::Problem *self)
			{
				oomph::DoubleVector ov;
				self->get_residuals(ov);
				return vector_to_ndarray(pyoomph::double_vector_to_global_std_vector(ov));
			},
			"Assemble and return the current residual vector (without the Jacobian) at the current state. On a distributed (MPI) problem, "
			"the residuals are gathered so that every process returns the same full-length vector.")
		.def(
			"get_current_pinned_values", [](pyoomph::Problem *self, bool with_pos)
			{ return vector_to_ndarray(self->get_current_pinned_values(with_pos)); },
			nb::arg("with_position_dofs"), "Return the current values of all pinned degrees of freedom; also includes pinned nodal position dofs if ``with_position_dofs`` is True.")
		.def(
			"set_current_dofs", [](pyoomph::Problem *self, const std::vector<double> &inp)
			{ return self->set_current_dofs(inp); },
			nb::arg("values"), "Set the current values of all (unpinned and pinned) degrees of freedom from ``values``.")
		.def(
			"set_history_dofs", [](pyoomph::Problem *self, unsigned t, const std::vector<double> &inp)
			{ return self->set_history_dofs(t, inp); },
			nb::arg("t"), nb::arg("values"), "Set the values of all degrees of freedom at history/time level ``t`` from ``values``.")
		.def(
			"set_current_pinned_values", [](pyoomph::Problem *self, const std::vector<double> &inp, bool with_pos, unsigned t)
			{ return self->set_current_pinned_values(inp, with_pos, t); },
			nb::arg("values"), nb::arg("with_position_dofs"), nb::arg("t") = 0,
			"Set the values of all pinned degrees of freedom (and, if ``with_position_dofs`` is True, pinned nodal position dofs) at history/time level ``t`` from ``values``.")
		.def(
			"assemble_eigenproblem_matrices", [](pyoomph::Problem *self, double sigma_r)
			{
				oomph::CRDoubleMatrix *M = NULL, *J = NULL;
				self->assemble_eigenproblem_matrices(M, J, sigma_r);

				unsigned M_nzz = M->nnz();
				unsigned J_nzz = J->nnz();
				unsigned n = M->distribution_pt()->nrow();

				double *M_values = M->value(); // nnz_local
				double *J_values = J->value(); // nnz_local

				int *M_colindex = M->column_index(); // nnz_local
				int *J_colindex = J->column_index(); // nnz_local
				int M_nrow_local = M->nrow_local();
				int J_nrow_local = J->nrow_local();
				int *M_row_start = M->row_start(); // nrow_local+1
				int *J_row_start = J->row_start(); // nrow_local+1

				nb::ndarray<nb::numpy, double> M_values_arr(M_values, {(size_t)M_nzz}, nb::capsule(M_values, [](void *f) noexcept {}));
				nb::ndarray<nb::numpy, int> M_colindex_arr(M_colindex, {(size_t)M_nzz}, nb::capsule(M_colindex, [](void *f) noexcept {}));
				nb::ndarray<nb::numpy, int> M_row_start_arr(M_row_start, {(size_t)M_nrow_local + 1}, nb::capsule(M_row_start, [](void *f) noexcept {}));

				nb::ndarray<nb::numpy, double> J_values_arr(J_values, {(size_t)J_nzz}, nb::capsule(J_values, [](void *f) noexcept {}));
				nb::ndarray<nb::numpy, int> J_colindex_arr(J_colindex, {(size_t)J_nzz}, nb::capsule(J_colindex, [](void *f) noexcept {}));
				nb::ndarray<nb::numpy, int> J_row_start_arr(J_row_start, {(size_t)J_nrow_local + 1}, nb::capsule(J_row_start, [](void *f) noexcept {}));

				return std::make_tuple(n, M_nzz, M_nrow_local, M_values_arr, M_colindex_arr, M_row_start_arr, J_nzz, J_nrow_local, J_values_arr, J_colindex_arr, J_row_start_arr);
			},
			nb::arg("sigma_r"),
			"Assemble the mass matrix M and Jacobian J of the generalized eigenproblem (e.g. for a shift-invert eigensolver with real shift "
			"``sigma_r``). Both are returned exactly as they enter the residual ``R(U, dU/dt) = 0``, i.e. ``J = dR/dU`` and ``M = dR/d(dU/dt)``, "
			"so the eigenvalue problem they define is ``lambda M x + J x = 0`` for a perturbation growing like ``exp(lambda*t)``. Callers that "
			"want the usual ``A x = lambda M x`` form must therefore negate J, as the eigensolvers do. Returns (n, M_nnz, M_nrow_local, M_values, "
			"M_column_index, M_row_start, J_nnz, J_nrow_local, J_values, J_column_index, J_row_start), both matrices in local compressed sparse "
			"row (CSR) format.")
		.def(
			"_assemble_residual_jacobian", [](pyoomph::Problem *self, std::string name)
			{
				std::string oldresi = self->_get_solved_residual();
				if (name != oldresi)
					self->_set_solved_residual(name, true, false);
				oomph::DoubleVector resi;
				oomph::CRDoubleMatrix J;
				self->get_jacobian(resi, J);
				unsigned J_nzz = J.nnz();
				unsigned n = J.distribution_pt()->nrow();
				double *J_values = J.value();
				unsigned int J_nrow_local = J.nrow_local();
				int *J_row_start = J.row_start();	 // nrow_local+1
				int *J_colindex = J.column_index(); // nnz_local
				if (name != oldresi)
					self->_set_solved_residual(oldresi, true, true);

				std::vector<double> J_values_vec(J_values, J_values + J_nzz);
				std::vector<int> J_colindex_vec(J_colindex, J_colindex + J_nzz);
				std::vector<int> J_row_start_vec(J_row_start, J_row_start + J_nrow_local + 1);
				auto J_values_arr = vector_to_ndarray(J_values_vec);
				auto J_colindex_arr = vector_to_ndarray(J_colindex_vec);
				auto J_row_start_arr = vector_to_ndarray(J_row_start_vec);

				// Same distributed-indexing caveat as get_residuals(): resi is row-partitioned under MPI, so
				// it must be gathered before it can be read by global equation number. (The Jacobian stays
				// in LOCAL CSR -- that is what the callers expect, hence J_nrow_local being returned too.)
				auto res = pyoomph::double_vector_to_global_std_vector(resi);
				return std::make_tuple(vector_to_ndarray(res), n, J_nzz, J_nrow_local, J_values_arr, J_colindex_arr, J_row_start_arr);
			},
			nb::arg("residual_name"),
			"Temporarily activate the residual/Jacobian combination named ``residual_name`` (restoring the previously active one afterwards), "
			"and assemble and return (residuals, n, J_nnz, J_nrow_local, J_values, J_column_index, J_row_start) with the Jacobian in local CSR format. "
			"On a distributed (MPI) problem the residuals are gathered to full length on every process, while the Jacobian stays process-local.")
		.def("quiet", &pyoomph::Problem::quiet, nb::arg("quiet") = true, "Deactivate output messages from the oomph-lib and pyoomph C++ core")
		.def("_open_log_file", &pyoomph::Problem::open_log_file, nb::arg("fname"), nb::arg("activate_logging") = true, "Open a log file for the problem")
		.def("_assemble_hessian_tensor", &pyoomph::Problem::assemble_hessian_tensor, nb::arg("symmetric"),
			 "Assemble and return the Hessian (second derivative of the residuals with respect to the degrees of freedom) as a SparseRank3Tensor. "
			 "If ``symmetric`` is True, the tensor is assumed/exploited to be symmetric in its last two indices, halving the assembly cost.")
		.def("is_quiet", &pyoomph::Problem::is_quiet, "Return whether output messages from the oomph-lib and pyoomph C++ core are currently suppressed.")
		.def("_unload_all_dlls", &pyoomph::Problem::unload_all_dlls,nb::arg("clear_all") = true,
			 "Unload all dynamically loaded/compiled shared libraries (generated element codes) currently linked into this problem. With clear_all, also remove all meshes, elements, nodes")
		.def("add_time_stepper_pt", &pyoomph::Problem::add_time_stepper_pt, nb::keep_alive<1, 2>(), nb::arg("time_stepper"),
			 "Add a time stepper to the problem, automatically (re-)sizing the Time object to hold the required number of history levels.")
		.def("set_mesh_pt", [](pyoomph::Problem *self, MeshHandleBase *mesh_h)
			 { self->set_mesh_pt(mesh_h->mesh()); }, nb::keep_alive<1, 2>(), nb::arg("mesh"), "Set the (single) global mesh of the problem.")
		.def("add_sub_mesh", [](pyoomph::Problem *self, MeshHandleBase *mesh_h)
			 { return self->add_sub_mesh(mesh_h->oomph_mesh()); }, nb::keep_alive<1, 2>(), nb::arg("mesh"),
			 "Add ``mesh`` as a sub-mesh of the problem; combine all sub-meshes into the global mesh afterwards via build_global_mesh().")
		.def("flush_sub_meshes", &pyoomph::Problem::flush_sub_meshes, "Remove all sub-meshes previously added via add_sub_mesh(), without deleting them.")
		.def("_get_global_field_names", &pyoomph::Problem::get_global_field_names,
			 "Return the names of all fields defined anywhere in the problem, in the (stable) global field index order.")
		.def(
			"_get_dof_to_global_field_index_mapping", [](pyoomph::Problem *self)
			{ return vector_to_ndarray(self->get_dof_to_global_field_index_mapping()); },
			"Return, for each degree of freedom, the index of the global field it belongs to (or a negative value if it does not correspond to a named field, e.g. a Lagrange multiplier).")
		.def(
			"get_second_order_directional_derivative", [](pyoomph::Problem *self, std::vector<double> direction)
			{ return vector_to_ndarray(self->get_second_order_directional_derivative(direction)); },
			nb::arg("direction"),
			"Return the second order directional derivative of the residuals along ``direction``, i.e. the contraction of the Hessian with ``direction`` twice (a Hessian-vector-vector product).")
		.def("nsub_mesh", &pyoomph::Problem::nsub_mesh, "Return the number of sub-meshes added via add_sub_mesh().")
		.def(
			"adapt", [](pyoomph::Problem &self)
			{ unsigned nref, nunref; self.adapt(nref, nunref); return std::make_tuple(nref, nunref); },
			"Perform spatial mesh adaptation (refinement/unrefinement) on all refineable submeshes. Returns (n_refined, n_unrefined).")
		.def("set_interpolate_new_interface_dofs", &pyoomph::Problem::set_interpolate_new_interface_dofs, nb::arg("on"),
			 "Controls whether newly created interface degrees of freedom (e.g. after refinement) are interpolated from the neighbouring nodes or initialized to zero. "
			 "Was a process-wide switch; it is per Problem, because remeshing turns it off and on again around itself.")
		.def("get_interpolate_new_interface_dofs", &pyoomph::Problem::get_interpolate_new_interface_dofs,
			 "Whether newly created interface degrees of freedom are interpolated from their neighbours (see set_interpolate_new_interface_dofs).")
		.def("set_use_eigen_Z2_error_estimators", &pyoomph::Problem::set_use_eigen_error_estimators, nb::arg("on"),
			 "Controls whether the Zienkiewicz-Zhu (Z2) spatial error estimator uses the eigenvector flux set instead of the base-state one. Was a process-wide switch.")
		.def("get_use_eigen_Z2_error_estimators", &pyoomph::Problem::get_use_eigen_error_estimators,
			 "Whether the Z2 error estimator uses the eigenvector flux set (see set_use_eigen_Z2_error_estimators).")
		.def("_replace_RJM_by_param_deriv", &pyoomph::Problem::_replace_RJM_by_param_deriv, nb::arg("parameter_name"), nb::arg("active"),
			 "If ``active`` is True, replace the assembled residuals/Jacobian/mass-matrix by their derivative with respect to the global parameter "
			 "``parameter_name`` in all subsequent assembly calls; if False, restore the plain residuals/Jacobian/mass-matrix.")
		.def("_set_solved_residual", &pyoomph::Problem::_set_solved_residual, nb::arg("name"), nb::arg("raise_error") = true, nb::arg("remove_dofs_without_jacobian_row") = true,
			 "Activate the residual/Jacobian combination named ``name`` as the one assembled by subsequent get_residuals()/get_jacobian() calls. Raises an error if "
			 "no equation contributes to it and ``raise_error`` is True. If ``remove_dofs_without_jacobian_row`` is True, degrees of freedom without a corresponding "
			 "Jacobian row/column for this residual are pinned to keep the Jacobian non-singular.")
		.def("_get_solved_residual", &pyoomph::Problem::_get_solved_residual,
			 "Return the name of the currently active residual/Jacobian combination; \"\" is the default combined residual. "
			 "Counterpart of _set_solved_residual(), so that a caller can restore whatever was active before it switched.")
		.def(
			"set_analytic_hessian_products", [](pyoomph::Problem *self, bool active, bool use_symmetry)
			{ if (active) self->set_analytic_hessian_products();  else self->unset_analytic_hessian_products(); self->set_symmetric_hessian_assembly(use_symmetry); },
			nb::arg("active"), nb::arg("use_symmetry") = false,
			"Select whether Hessian-vector products are computed analytically via the generated code (``active`` True) or by finite differences, and whether "
			"the Hessian assembly exploits its symmetry in the last two indices (``use_symmetry``).")
		.def("set_FD_step_used_in_get_hessian_vector_products", &pyoomph::Problem::set_FD_step_used_in_get_hessian_vector_products, nb::arg("step"),
			 "Set the finite-difference step size used when Hessian-vector products are computed by finite differences (see set_analytic_hessian_products()).")
		.def("are_hessian_products_calculated_analytically", &pyoomph::Problem::are_hessian_products_calculated_analytically,
			 "Whether Hessian-vector products are currently set to be computed analytically via the generated code (see set_analytic_hessian_products()), "
			 "rather than by finite differences.")
		.def("get_symmetric_hessian_assembly", &pyoomph::Problem::get_symmetric_hessian_assembly,
			 "Whether Hessian assembly currently exploits its symmetry in the last two indices (see set_analytic_hessian_products()).")
		.def("build_global_mesh", &pyoomph::Problem::build_global_mesh, "Combine all sub-meshes added via add_sub_mesh() into the problem's global mesh.")
		.def("rebuild_global_mesh", &pyoomph::Problem::rebuild_global_mesh, "Re-build the problem's global mesh from the current set of sub-meshes, e.g. after sub-meshes were modified.")
		.def("mesh_pt", [](pyoomph::Problem *self)
			 { return pyoomph_find_mesh_handle(self->mesh_pt()); }, "Return the problem's global mesh.")
		.def("mesh_pt", [](pyoomph::Problem *self, unsigned const &i)
			 { return pyoomph_find_mesh_handle(self->mesh_pt(i)); }, nb::arg("i"), "Return the ``i``-th sub-mesh of the problem.")
		.def("time_pt", (oomph::Time * &(pyoomph::Problem::*)()) & pyoomph::Problem::time_pt, nb::rv_policy::reference, "Return the problem's Time object, holding the current time and time step history.")
		.def("time_stepper_pt", (oomph::TimeStepper * &(pyoomph::Problem::*)(const unsigned &)) & pyoomph::Problem::time_stepper_pt, nb::rv_policy::reference, nb::arg("i") = 0,
			 "Return the ``i``-th time stepper added to the problem via add_time_stepper_pt() (default: the first/main one).")
		.def("shift_time_values", &pyoomph::Problem::shift_time_values,
			 "Shift the stored time history values of all data (copy current values to the storage locations of the previous time step), in preparation for the next time step.")
		.def("get_ccompiler", &pyoomph::Problem::get_ccompiler, "Return the C compiler currently used to compile generated element code.")
		.def("_set_ccompiler", &pyoomph::Problem::set_ccompiler, nb::keep_alive<1, 2>(), nb::arg("compiler"), "Set the C compiler used to compile generated element code.")
		.def("ntime_stepper", &pyoomph::Problem::ntime_stepper, "Return the number of time steppers added to the problem.")
		.def(
			"_assemble_multiassembly", [](pyoomph::Problem *p, std::vector<std::string> what, std::vector<std::string> contributions, std::vector<std::string> params, std::vector<std::vector<double>> hessian_vectors, std::vector<unsigned> &hessian_vector_indices)
			{
				std::vector<std::vector<double>> data;
				std::vector<std::vector<int>> csrdata;
				std::vector<int> return_indices;
				unsigned ndof, nrow_local, first_row;
				p->assemble_multiassembly(what, contributions, params, hessian_vectors, hessian_vector_indices, data, csrdata, ndof, return_indices, nrow_local, first_row);
				// data/csrdata are ragged (rows have different lengths, e.g. a dense
				// residual vector vs. a sparse matrix's CSR arrays), so each row is
				// individually wrapped as its own numpy array rather than nesting into
				// a single (non-rectangular) 2D array.
				std::vector<nb::ndarray<nb::numpy, double>> data_arrs;
				data_arrs.reserve(data.size());
				for (auto &row : data)
					data_arrs.push_back(vector_to_ndarray(row));
				std::vector<nb::ndarray<nb::numpy, int>> csrdata_arrs;
				csrdata_arrs.reserve(csrdata.size());
				for (auto &row : csrdata)
					csrdata_arrs.push_back(vector_to_ndarray(row));
				return std::make_tuple(ndof, data_arrs, csrdata_arrs, return_indices, nrow_local, first_row);
			},
			nb::arg("what"), nb::arg("contributions"), nb::arg("params"), nb::arg("hessian_vectors"), nb::arg("hessian_vector_indices"),
			"Assemble several residual vectors and/or Jacobian-like matrices (and, if requested, Hessian-vector products) in a single sweep over the elements. "
			"``what``/``contributions`` are parallel lists selecting what to assemble (e.g. \"residual\"/\"jacobian\") and with respect to which named residual "
			"combination; ``params`` optionally selects a parameter derivative for each entry; ``hessian_vectors``/``hessian_vector_indices`` request additional "
			"directional Hessian-vector products. Returns (ndof, data, csrdata, return_indices, nrow_local, first_row), where ``data``/``csrdata`` hold the assembled "
			"vectors and the CSR data (values, row_start, column_index pairs) of the assembled matrices. ``ndof`` is the GLOBAL number of base equations, while "
			"``nrow_local``/``first_row`` say which block of them the returned data covers -- everything when run on one process, this rank's row block under mpirun. "
			"Matrix column indices are global in both cases, and the row starts are rebased to the block.")
		.def("_assemble_defined_field_list", &pyoomph::Problem::assemble_defined_field_list,
			 "(Re-)build the internal list of all fields defined anywhere in the problem and their contributions to each residual/Jacobian combination; "
			 "must be called after the set of equations/fields changes, before assign_eqn_numbers().")
		.def(
			"distribute", [](pyoomph::Problem *self)
			{
#ifdef OOMPH_HAS_MPI
				self->distribute();
#endif
			},
			"Distribute the problem's meshes across the available MPI processes. No-op if pyoomph was built without MPI support.")
		.def(
			"load_balance", [](pyoomph::Problem *self)
			{
#ifdef OOMPH_HAS_MPI
				self->load_balance();
#endif
			},
			"Re-balance the distribution of the problem's meshes across the available MPI processes. No-op if pyoomph was built without MPI support.")
		.def(
			"_clear_elemental_assembly_time", [](pyoomph::Problem *self)
			{
#ifdef OOMPH_HAS_MPI
				self->clear_elemental_assembly_time();
#endif
			},
			"Forget the measured assembly time of each element, so that load_balance() distributes by the number of elements. No-op if pyoomph was built without MPI support.")
		.def("_build_mesh", &pyoomph::Problem::_build_mesh,
			 "Hook, overridable in Python, used to (re-)build the problem's mesh when required for load balancing in a distributed (MPI) problem.")
		.def("is_distributed", &pyoomph::Problem::distributed, "Return whether the problem's meshes are currently distributed across multiple MPI processes.")
		.def(
			"_get_dof_distribution_info", [](pyoomph::Problem *self)
			{
				// The row layout of everything assembled on dof_distribution_pt(), which includes the
				// eigenproblem matrices (see Problem::assemble_eigenproblem_matrices). assemble_eigenproblem_matrices()
				// hands back nrow_local but not first_row, and PETSc needs the ownership range to build an
				// MPIAIJ; deriving it from an MPI prefix sum in Python would work but only because oomph's
				// distribution happens to be contiguous, so ask the distribution itself instead.
				auto *dist = self->dof_distribution_pt();
				// Before the problem has been built there is no distribution to describe, and reading
				// through the null pointer segfaults rather than raising -- which is what happened when
				// this was called on a fresh Problem().
				if (dist == 0)
					throw_runtime_error("The problem has no dof distribution yet, so it has no row layout. Build/initialise the problem first.");
				return std::make_tuple((unsigned)dist->nrow(), (unsigned)dist->nrow_local(),
									   (unsigned)dist->first_row(), (bool)dist->distributed());
			},
			"Row layout of the problem's dof distribution as (nrow, nrow_local, first_row, distributed). "
			"While a bifurcation tracker is active this is the AUGMENTED layout; use "
			"_get_base_dof_distribution_info() for the one the eigenproblem matrices are assembled on.")
		.def(
			"_get_base_dof_distribution_info", [](pyoomph::Problem *self)
			{
				unsigned nrow, nrow_local, first_row;
				bool distributed;
				self->get_base_dof_distribution_info(nrow, nrow_local, first_row, distributed);
				return std::make_tuple(nrow, nrow_local, first_row, distributed);
			},
			"Row layout of the BASE (unaugmented) dof distribution as (nrow, nrow_local, first_row, distributed). "
			"This is the distribution the eigenproblem matrices are assembled on -- also while a bifurcation "
			"tracker is installed, where the problem's own dof distribution is the larger augmented one -- so it "
			"gives the ownership range needed to hand their local CSR blocks to a distributed linear algebra backend.")
		.def(
			"_get_augmented_eqn_table", [](pyoomph::Problem *self)
			{
				std::vector<unsigned long> table = self->get_augmented_eqn_table();
				std::vector<int64_t> out(table.begin(), table.end());
				return vector_to_ndarray(out);
			},
			"Translation from the NAIVE augmented equation numbering to the actual one, as an int64 array.\n\n"
			"The naive numbering is the historical one a tracker writes its blocks in: the base dofs first, then "
			"each augmented vector block in registration order (base row g of block k at k*nbase+g), then the "
			"scalars. Under --distribute the real numbering interleaves these per rank -- rank d owns its base "
			"rows, then its rows of each block, with the scalars on rank 0 -- and this array maps one to the "
			"other, so a caller placing border entries knows their global column.\n\n"
			"EMPTY when no augmentation is installed or the layout is not distributed; read that as the identity.")
		.def(
			"_redistribute_local_to_global_double_vector", [](pyoomph::Problem *self, const nb::ndarray<nb::numpy, double> &local_v)
			{
				double *in_ptr = local_v.data();
				size_t nloc = local_v.shape(0);
				auto *loc_distribution = self->linear_solver_pt()->distribution_pt();
				oomph::DoubleVector tmp(loc_distribution);
				int ndof = loc_distribution->nrow();
				for (unsigned int i = 0; i < nloc; i++)
					tmp[i] = in_ptr[i];
				oomph::LinearAlgebraDistribution global_distribution(loc_distribution->communicator_pt(), ndof, false);
				tmp.redistribute(&global_distribution);
				std::vector<double> res_vec(tmp.nrow());
				for (unsigned int i = 0; i < tmp.nrow(); i++)
					res_vec[i] = tmp[i];
				return vector_to_ndarray(res_vec);
			},
			nb::arg("local_vector"),
			"MPI utility: redistribute a vector given in the linear solver's local (per-process) distribution to a non-distributed, globally replicated vector.")
		.def(
			"_redistribute_global_to_local_double_vector", [](pyoomph::Problem *self, const nb::ndarray<nb::numpy, double> &global_v)
			{
				double *in_ptr = global_v.data();
				size_t nglob = global_v.shape(0);
				auto *loc_distribution = self->linear_solver_pt()->distribution_pt();
				oomph::LinearAlgebraDistribution global_distribution(loc_distribution->communicator_pt(), nglob, false);
				oomph::DoubleVector tmp(&global_distribution);
				for (unsigned int i = 0; i < nglob; i++)
					tmp[i] = in_ptr[i];
				tmp.redistribute(loc_distribution);
				unsigned nloc = loc_distribution->nrow_local();
				std::vector<double> res_vec(nloc);
				for (unsigned int i = 0; i < nloc; i++)
					res_vec[i] = tmp[i];
				return vector_to_ndarray(res_vec);
			},
			nb::arg("global_vector"),
			"MPI utility: redistribute a non-distributed, globally replicated vector to the linear solver's local (per-process) distribution.")
		.def("ndof", &pyoomph::Problem::ndof, "Returns the number of equations, i.e. degrees of freedom")
		.def("ensure_dummy_values_to_be_dummy", &pyoomph::Problem::ensure_dummy_values_to_be_dummy,
			 "Sanity-check/reset helper that ensures dummy (unused, placeholder) degrees of freedom hold their expected dummy value.")
		.def(
			"generate_and_compile_bulk_element_code", [](pyoomph::Problem *problem, pyoomph::FiniteElementCode *my_element, std::string code_trunk, bool suppress_writing, bool suppress_compilation, MeshHandleBase *bulkmesh_h, bool quiet, const std::vector<std::string> &extra_flags)
			{
				pyoomph::Mesh *bulkmesh = bulkmesh_h->mesh();
				// Generate Hessian if desired
				my_element->set_problem(problem);
				my_element->generate_hessian = problem->are_hessian_products_calculated_analytically();
				my_element->assemble_hessian_by_symmetry = problem->get_symmetric_hessian_assembly();
				if (suppress_writing)
				{
					std::ostringstream oss; // TODO Null stream instead
					if (!quiet)
						std::cout << "Generating equation C code, but do not write to any file" << std::endl;
					my_element->write_code(oss);
				}
				else
				{
					std::ofstream ofs(code_trunk + ".c");
					if (!quiet)
						std::cout << "Generating equation C code: " << code_trunk << std::endl;
					my_element->write_code(ofs);
				}

#ifdef OOMPH_HAS_MPI
				MPI_Barrier(problem->communicator_pt()->mpi_comm());
#endif

				pyoomph::CCompiler *compiler = problem->get_ccompiler();
				if (!compiler)
				{
					throw_runtime_error("No C compiler set");
				}
				compiler->set_code_from_file(code_trunk);

				if (!suppress_compilation)
				{
					// "Compiling equation C code" is printed from CCompiler::compile() itself (see
					// BaseCCompiler.compile() in ccompiler.py), not here - it is only known once
					// compile() actually decides it needs to invoke the compiler, i.e. never on a
					// JIT cache hit.
					compiler->compile(suppress_compilation, suppress_writing, quiet, extra_flags);
				}

#ifdef OOMPH_HAS_MPI
				MPI_Barrier(problem->communicator_pt()->mpi_comm());
#endif

				std::string lib = compiler->get_shared_library(code_trunk);
				return problem->load_jit_code(lib, my_element, bulkmesh);
			},
			nb::rv_policy::reference,
			nb::arg("my_element"), nb::arg("code_trunk"), nb::arg("suppress_writing"), nb::arg("suppress_compilation"), nb::arg("bulkmesh"), nb::arg("quiet"), nb::arg("extra_flags"),
			"Generate the C source code for the symbolic finite element definition ``my_element`` (writing it to ``code_trunk``.c unless ``suppress_writing`` is True), "
			"compile it with the problem's C compiler (unless ``suppress_compilation`` is True, passing ``extra_flags`` to the compiler) and load the resulting shared "
			"library, binding it to ``bulkmesh``. Returns the resulting DynamicJITCode. ``quiet`` suppresses progress output.");
}
