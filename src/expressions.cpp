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

#include "expressions.hpp"
#include "exception.hpp"
#include "codegen.hpp"
#include "problem.hpp"
#include <cassert>
#include <sstream>
#include <limits>
#include <cmath>

using namespace GiNaC;

namespace GiNaC
{

	/////////////////
	// print()/derivative()/info() specializations for the pyginacstruct leaf types declared in expressions.hpp.
	// For print_csrc (C code generation) contexts these usually emit the concrete C expression required to access the
	// wrapped value in the generated code; for all other (pretty-printing) contexts they emit a short human-readable
	// "<...>" placeholder describing the wrapped object, since the wrapped C++ object itself has no meaningful GiNaC form.

	template <>
	void GiNaCPlaceHolderResolveInfo::print(const print_context &c, unsigned) const
	{
		const pyoomph::PlaceHolderResolveInfo &sp = get_struct();
		c.s << "< code=" << sp.code << " , tags=";
		for (unsigned int i = 0; i < sp.tags.size(); i++)
			c.s << (i == 0 ? "" : ", ") << sp.tags[i];
		c.s << ">";
	}

	template <>
	void GiNaCCustomMultiReturnExpressionWrapper::print(const print_context &c, unsigned) const
	{
		const pyoomph::CustomMultiReturnExpressionWrapper &sp = get_struct();
		c.s << "<" << sp.cme->get_id_name() << " @" << sp.cme << ">";
	}

	template <>
	void GiNaCCustomMultiReturnExpressionResultSymbol::print(const print_context &c, unsigned) const
	{
		const pyoomph::CustomMultiReturnExpressionResultSymbol &sp = get_struct();
		c.s << "<CB_RESULT " << sp.index << " of " << sp.func->get_id_name() << " called with " << sp.arglist << ">";
	}

	template <>
	void GiNaCCustomMathExpressionWrapper::print(const print_context &c, unsigned) const
	{
		//        std::cout << "ENTERING CME "<<std::flush <<std::endl;
		//        c.s << "CME" <<std::endl;
		//       std::cout << "RET CME "<<std::flush <<std::endl;
		//       return;
		const pyoomph::CustomMathExpressionWrapper &sp = get_struct();
		c.s << "<" << sp.cme->get_id_name() << " @" << sp.cme << ">";
	}

	template <>
	void GiNaCCustomCoordinateSystemWrapper::print(const print_context &c, unsigned) const
	{
		const pyoomph::CustomCoordinateSystemWrapper &sp = get_struct();
		c.s << "<" << sp.cme->get_id_name() << " @" << sp.cme << ">";
	}

	// When generating C code, a global parameter is not inlined as a literal: the generated code accesses its *current*
	// value through the function table so that changing the parameter later does not require recompilation. The local
	// slot is normally registered up front by the print-free screening pass (GlobalParameterFunctionScope in
	// src/codegen.cpp), which also hoists the value into a const double pyoomph_gparam_<i> local that is referenced
	// here. Printing paths without such a scope (multi-ret callback bodies, geometric Jacobians) fall back to lazy
	// first-encounter registration and the self-contained indirect access, which needs no declaration.
	template <>
	void GiNaCGlobalParameterWrapper::print(const print_context &c, unsigned) const
	{
		const pyoomph::GlobalParameterWrapper &sp = get_struct();
		if (dynamic_cast<const print_csrc *>(&c))
		{
			unsigned local_index;
			if (pyoomph::pyoomph_verbose)
				std::cout << "CURRENT CODE " << pyoomph::__current_code << std::endl;
			if (pyoomph::__current_code->global_parameter_to_local_indices.count(sp.cme->get_global_index()))
			{
				local_index = pyoomph::__current_code->global_parameter_to_local_indices[sp.cme->get_global_index()];
			}
			else
			{
				// First time this global parameter is used in the current code: assign it the next free local slot
				local_index = pyoomph::__current_code->global_parameter_to_local_indices.size();
				pyoomph::__current_code->local_parameter_symbols.push_back(*this);
				pyoomph::__current_code->global_parameter_to_local_indices.insert(std::pair<unsigned, unsigned>(sp.cme->get_global_index(), local_index));
			}
			if (pyoomph::__current_code->params_declared_in_current_function.count(local_index))
			{
				c.s << "pyoomph_gparam_" << local_index;
			}
			else
			{
				c.s << "(*(my_func_table->global_parameters[" << local_index << "]))";
			}
		}
		else
		{
			c.s << "<global param: " << sp.cme->get_name() << ">";
		}
	}

	// Global parameters are always real-valued; positivity/nonnegativity is forwarded to the descriptor's own restriction flag
	// (used by GiNaC's simplification routines, e.g. to justify sqrt(param^2)=param)
	template <>
	bool GiNaCGlobalParameterWrapper::info(unsigned inf) const
	{
		if (inf == info_flags::real)
			return true;
		if (inf==info_flags::positive || inf==info_flags::nonnegative)
			return get_struct().cme->is_restricted_to_positive_values();
		else
			return inherited::info(inf);
	}

	template <>
	void GiNaCDelayedPythonCallbackExpansion::print(const print_context &c, unsigned) const
	{
		// const pyoomph::DelayedPythonCallbackExpansionWrapper &sp = get_struct();
		if (dynamic_cast<const print_csrc *>(&c))
		{
			throw_runtime_error("Should not happen");
		}
		else
		{
			c.s << "<delayed lambda>";
		}
	}

	template <>
	void GiNaCTimeSymbol::print(const print_context &c, unsigned) const
	{
		const pyoomph::TimeSymbol &sp = get_struct();
		std::string indstring = std::to_string(sp.index);
		if (dynamic_cast<const print_csrc *>(&c))
		{

			c.s << "t[" + indstring + "]";
		}
		else
		{
			c.s << "<time" + (indstring == "0" ? "" : indstring) + ">";
		}
	}

	// d(time_history[index])/d(t or a timestep symbol): only the current time (index==0) is treated as depending directly
	// on "t"/the timestep symbols with unit derivative; all past history values are treated as independent (derivative 0)
	template <>
	GiNaC::ex GiNaCTimeSymbol::derivative(const GiNaC::symbol &s) const
	{
		if (s == pyoomph::expressions::t || s == pyoomph::expressions::_dt_BDF1 || s == pyoomph::expressions::_dt_BDF2 || s == pyoomph::expressions::_dt_Newmark2)
		{
			if (get_struct().index == 0) // TODO: Is that correct?
			{
				return 1;
			}
			else
			{
				return 0;
			}
		}
		else
		{
			return 0;
		}
	}

	template <>
	void GiNaCFakeExponentialMode::print(const print_context &c, unsigned) const
	{
		const pyoomph::FakeExponentialMode &sp = get_struct();
		if (dynamic_cast<const print_csrc *>(&c))
		{
			c.s << "1"; // Just return unity in the code
		}
		else
		{
			c.s << "<" << (sp.dual ? "Dual" : "") << "FakeExponentialMode: " << sp.arg << ">";
		}
	}

	// Chain rule for exp(arg): derivative is arg'*exp(arg), i.e. arg'*(*this), even though the printed/generated-code value
	// of exp(arg) itself is just 1 (see print() above)
	template <>
	GiNaC::ex GiNaCFakeExponentialMode::derivative(const GiNaC::symbol &s) const
	{
		return (*this) * GiNaC::diff(this->get_struct().arg, s);
	}

}

namespace pyoomph
{

	unsigned DelayedPythonCallbackExpansion::next_creation_index = 0;
	unsigned CustomCoordinateSystem::next_creation_index = 0;

	CustomCoordinateSystem __no_coordinate_system;
	GiNaCCustomCoordinateSystemWrapper __no_coordinate_system_wrapper(&__no_coordinate_system);

	std::map<std::string, GiNaC::ex> __field_name_cache;

	// Looks up (or lazily creates) the unique GiNaC symbol for the given name; ensures repeated calls with the same id
	// return the identical symbol object rather than merely an equal one
	GiNaC::ex _get_field_name_cache(const std::string &id)
	{
		if (!__field_name_cache.count(id))
			pyoomph::__field_name_cache.insert(std::make_pair(id, GiNaC::symbol(id)));
		return __field_name_cache[id];
	}

	// Comparison operators for the various pyginacstruct wrapper types (see declarations in expressions.hpp): all compare
	// purely by the wrapped pointer's identity/address, since the wrapped C++ objects are not otherwise orderable
	bool operator==(const CustomMathExpressionWrapper &lhs, const CustomMathExpressionWrapper &rhs)
	{
		return lhs.cme == rhs.cme;
	}

	bool operator<(const CustomMathExpressionWrapper &lhs, const CustomMathExpressionWrapper &rhs)
	{
		// CustomMathExpressionBase::unique_id is a construction-order counter (see its declaration:
		// "Required for Parallel processes and missing GiNaC order"), i.e. exactly the stable ordering
		// key this comparison needs - unlike the raw pointer, which was used here instead (heap-address
		// order, not reproducible across separate process runs of the exact same input).
		return lhs.cme->get_unique_id() < rhs.cme->get_unique_id();
	}

	bool operator==(const CustomMultiReturnExpressionWrapper &lhs, const CustomMultiReturnExpressionWrapper &rhs)
	{
		return lhs.cme == rhs.cme;
	}

	bool operator<(const CustomMultiReturnExpressionWrapper &lhs, const CustomMultiReturnExpressionWrapper &rhs)
	{
		return lhs.cme->unique_id < rhs.cme->unique_id;
	}

	bool operator==(const CustomMultiReturnExpressionResultSymbol &lhs, const CustomMultiReturnExpressionResultSymbol &rhs)
	{
		return lhs.func == rhs.func && lhs.arglist == rhs.arglist && lhs.index == rhs.index;
	}

	bool operator<(const CustomMultiReturnExpressionResultSymbol &lhs, const CustomMultiReturnExpressionResultSymbol &rhs)
	{
		return (lhs.func->unique_id < rhs.func->unique_id) || ((lhs.func == rhs.func) && (lhs.arglist < rhs.arglist)) || ((lhs.func == rhs.func) && (lhs.arglist == rhs.arglist) && (lhs.index < rhs.index));
	}

	bool operator==(const DelayedPythonCallbackExpansionWrapper &lhs, const DelayedPythonCallbackExpansionWrapper &rhs)
	{
		return lhs.cme == rhs.cme;
	}

	bool operator<(const DelayedPythonCallbackExpansionWrapper &lhs, const DelayedPythonCallbackExpansionWrapper &rhs)
	{
		return lhs.cme->get_creation_index() < rhs.cme->get_creation_index();
	}

	bool operator==(const CustomCoordinateSystemWrapper &lhs, const CustomCoordinateSystemWrapper &rhs)
	{
		return lhs.cme == rhs.cme;
	}

	bool operator<(const CustomCoordinateSystemWrapper &lhs, const CustomCoordinateSystemWrapper &rhs)
	{
		return lhs.cme->get_creation_index() < rhs.cme->get_creation_index();
	}

	bool operator==(const GlobalParameterWrapper &lhs, const GlobalParameterWrapper &rhs)
	{
		return lhs.cme == rhs.cme;
	}

	bool operator<(const GlobalParameterWrapper &lhs, const GlobalParameterWrapper &rhs)
	{
		// GlobalParameterDescriptor::global_index is assigned at registration time (see Problem::
		// define_global_parameter), so it is a stable, reproducible ordering key - unlike the raw
		// pointer (heap-address order, not reproducible across separate process runs of the exact
		// same input; see branch deterministic_codegen).
		return lhs.cme->get_global_index() < rhs.cme->get_global_index();
	}

	bool operator==(const PlaceHolderResolveInfo &lhs, const PlaceHolderResolveInfo &rhs)
	{
		if (lhs.code != rhs.code)
			return false;
		if (lhs.tags.size() != rhs.tags.size())
			return false;
		for (unsigned int i = 0; i < lhs.tags.size(); i++)
			if (lhs.tags[i] != rhs.tags[i])
				return false;
		return true;
	}

	bool operator<(const PlaceHolderResolveInfo &lhs, const PlaceHolderResolveInfo &rhs)
	{
		// Compare by FiniteElementCode::get_creation_index() instead of the raw pointer (heap-address
		// order, not reproducible across separate process runs of the exact same input; see branch
		// deterministic_codegen). NULL (no code attached) sorts before any real code.
		if (lhs.code != rhs.code)
		{
			if (lhs.code == NULL)
				return true;
			if (rhs.code == NULL)
				return false;
			return lhs.code->get_creation_index() < rhs.code->get_creation_index();
		}
		if (lhs.tags.size() < rhs.tags.size())
			return true;
		else if (lhs.tags.size() > rhs.tags.size())
			return false;
		for (unsigned int i = 0; i < lhs.tags.size(); i++)
		{
			if (lhs.tags[i] < rhs.tags[i])
				return true;
			else if (lhs.tags[i] > rhs.tags[i])
				return false;
		}
		return false;
	}

	bool operator==(const TimeSymbol &lhs, const TimeSymbol &rhs)
	{
		return lhs.index == rhs.index;
	}

	bool operator<(const TimeSymbol &lhs, const TimeSymbol &rhs)
	{
		return lhs.index < rhs.index;
	}

	bool operator==(const FakeExponentialMode &lhs, const FakeExponentialMode &rhs)
	{
		return lhs.arg.is_equal(rhs.arg) && lhs.dual == rhs.dual;
	}

	bool operator<(const FakeExponentialMode &lhs, const FakeExponentialMode &rhs)
	{
		return (lhs.arg.compare(rhs.arg) < 0) || (lhs.arg.compare(rhs.arg) == 0 && (lhs.dual < rhs.dual));
	}

	std::map<CustomMathExpressionBase *, int, CustomMathExpressionBasePtrLess> CustomMathExpressionBase::code_map; // Mapping for indices
	unsigned CustomMathExpressionBase::unique_counter = 0;

	std::map<CustomMultiReturnExpressionBase *, int, CustomMultiReturnExpressionBasePtrLess> CustomMultiReturnExpressionBase::code_map; // Mapping for indices
	unsigned CustomMultiReturnExpressionBase::unique_counter = 0;

	std::map<std::string, GiNaC::possymbol> base_units;

	namespace expressions
	{

		// Returns true if "arg" contains (anywhere in its subtree) an occurrence of one of pyoomph's own placeholder
		// functions (field, test function, scale, grad, div, ...) that has not yet been resolved/expanded into a concrete
		// expression. Used to decide whether an expression built on top of "arg" must call .hold() to prevent GiNaC from
		// eagerly auto-evaluating/simplifying it before those placeholders are expanded during code generation.
		bool need_to_hold(const ex &arg)
		{
			for (GiNaC::const_preorder_iterator i = arg.preorder_begin(); i != arg.preorder_end(); ++i)
			{
				if (is_ex_the_function(*i, testfunction) || 
					is_ex_the_function(*i, dimtestfunction) || 
					is_ex_the_function(*i, nondimfield) || 
					is_ex_the_function(*i, scale) || 
					is_ex_the_function(*i, test_scale) || 
					is_ex_the_function(*i, field) || 
					is_ex_the_function(*i, unitvect) || 
					is_ex_the_function(*i, symbol_subs) || 
					is_ex_the_function(*i, Diff) || 
					is_ex_the_function(*i, eval_in_domain) || 
					is_ex_the_function(*i,ginac_expand) || 
					is_ex_the_function(*i,grad) || 
					is_ex_the_function(*i,div) || 
					is_ex_the_function(*i,transpose) ||
					is_ex_the_function(*i,determinant) ||
					is_ex_the_function(*i,trace) || // TODO: Add more!
					is_ex_the_function(*i,minimize_functional_derivative) 
					)
				{
					return true;
				}
			}
			return false;
		}


		// Definitions of the global symbols declared in expressions.hpp. Names passed to the constructors match the
		// identifiers used in generated C code / pretty-printed output.
		potential_real_symbol x("x");
		potential_real_symbol y("y");
		potential_real_symbol z("z");
		potential_real_symbol X("X");
		potential_real_symbol Y("Y");
		potential_real_symbol Z("Z");
		potential_real_symbol nx("normal_x");
		potential_real_symbol ny("normal_y");
		potential_real_symbol nz("normal_z");
		potential_real_symbol local_coordinate_1("local_coordinate_1");
		potential_real_symbol local_coordinate_2("local_coordinate_2");
		potential_real_symbol local_coordinate_3("local_coordinate_3");
		potential_real_symbol zeta_coordinate_1("zeta_coordinate_1");
		potential_real_symbol zeta_coordinate_2("zeta_coordinate_2");
		potential_real_symbol zeta_coordinate_3("zeta_coordinate_3");
		potential_real_symbol t("t");
		// The raw position/Lagrangian-coordinate arguments of the generated initial-condition, Dirichlet-condition
		// and geometric-Jacobian helpers. They must be created once, here, and not per element code: GiNaC orders
		// the terms of a sum by the symbols' hash and serial, and a symbol's serial is the number of symbols the
		// process created before it. Fresh symbols per code made the same equations print their terms in an
		// order that depended on what had been generated earlier in the run (found by Tier-2 shadow mode).
		potential_real_symbol position_arg[3] = {potential_real_symbol("_x[0]"), potential_real_symbol("_x[1]"), potential_real_symbol("_x[2]")};
		potential_real_symbol lagrangian_arg[3] = {potential_real_symbol("_xlagr[0]"), potential_real_symbol("_xlagr[1]"), potential_real_symbol("_xlagr[2]")};
		potential_real_symbol _dt_BDF1("_dt_BDF1");
		potential_real_symbol _dt_BDF2("_dt_BDF2");
		potential_real_symbol _dt_Newmark2("_dt_Newmark2");
		potential_real_symbol __partial_t_mass_matrix("__partial_t_mass_matrix");
		potential_real_symbol dt("dt");
		symbol nnode("nnode");

		// Both loop indices range over [0, nnode); which one actually corresponds to the number of shape/test functions used
		// in a given loop is determined by the code generator's context, not by this declared range
		idx l_shape(symbol("l_shape"), nnode);
		idx l_test(symbol("l_test"), nnode);

		// Recursively decomposes "arg" into: a purely numeric, always-nonnegative "factor"; a product of base-unit symbols
		// "units"; and a dimensionless (and, after factoring out "factor", "unit-normalized") remainder "rest", such that
		// arg == factor*units*rest. Returns false (and leaves an error on stderr) if "arg" is not unit-consistent, e.g. if
		// it adds/subtracts terms carrying different units.
		// TODO: Not sure whether this is correct in all cases
		// Set while a speculative unit split is performed, i.e. when a failure is an expected outcome rather than an error
		// (see decidable_condition_sign). It only silences the diagnostics below, the return value is unaffected.
		static bool quiet_unit_collection = false;

		// True if any registered base unit occurs anywhere in "e". Done as a single traversal: asking
		// has(e, bu) per base unit walks the whole expression once for each of the ~50 registered
		// units, and since collect_base_units() asks this at every function node it meets, that made
		// the unit analysis quadratic in the size of a large residual.
		static bool contains_base_unit(const GiNaC::ex &e)
		{
			for (GiNaC::const_preorder_iterator i = e.preorder_begin(); i != e.preorder_end(); ++i)
			{
				if (!GiNaC::is_a<GiNaC::symbol>(*i))
					continue;
				for (auto &bu : base_units)
				{
					if (i->is_equal(bu.second))
						return true;
				}
			}
			return false;
		}

		// See the class comment in expressions.hpp. One placeholder per distinct marker, created only
		// when the marker is actually met inside something being masked - a plain symbol, deliberately
		// not a possymbol and never registered in base_units, so collect_base_units() files it under
		// "rest" like any other unknown symbol.
		GiNaC::ex SubexpressionMasker::get_placeholder(const GiNaC::ex &marker)
		{
			GiNaC::exmap::const_iterator found = to_mask.find(marker);
			if (found != to_mask.end())
				return found->second;
			GiNaC::ex ph = GiNaC::symbol("__semask" + std::to_string(counter++));
			to_mask[marker] = ph;
			from_mask[ph] = marker;
			return ph;
		}

		GiNaC::ex SubexpressionMasker::Masker::operator()(const GiNaC::ex &inp)
		{
			// Numbers are never cached: GiNaC compares and hashes them by value, so an exact -1 and an
			// inexact -1.0 would share a key here (same reasoning as ReplaceFieldsToNonDimFields).
			if (GiNaC::is_a<GiNaC::numeric>(inp))
				return inp;
			if (is_ex_the_function(inp, subexpression) && owner->is_allowed(inp))
				return owner->get_placeholder(inp); // an atom from here on - never descend into it
			GiNaC::exmap::const_iterator cached = cache.find(inp);
			if (cached != cache.end())
				return cached->second;
			GiNaC::ex res = inp.map(*this);
			cache[inp] = res;
			return res;
		}

		GiNaC::ex SubexpressionMasker::Unmasker::operator()(const GiNaC::ex &inp)
		{
			if (GiNaC::is_a<GiNaC::numeric>(inp))
				return inp;
			if (GiNaC::is_a<GiNaC::symbol>(inp))
			{
				GiNaC::exmap::const_iterator found = owner->from_mask.find(inp);
				if (found != owner->from_mask.end())
					return found->second; // the original marker ex, spliced back in by pointer
				return inp;
			}
			GiNaC::exmap::const_iterator cached = cache.find(inp);
			if (cached != cache.end())
				return cached->second;
			GiNaC::ex res = inp.map(*this);
			cache[inp] = res;
			return res;
		}

		// Set while collect_base_units is inside an expression whose size tripped the
		// collect_common_factors gate below; see the comment there.
		static thread_local bool __cbu_skip_ccf = false;
		struct CollectCommonFactorsSkipScope
		{
			bool prev;
			CollectCommonFactorsSkipScope(bool v) : prev(__cbu_skip_ccf) { __cbu_skip_ccf = __cbu_skip_ccf || v; }
			~CollectCommonFactorsSkipScope() { __cbu_skip_ccf = prev; }
		};

		bool collect_base_units(GiNaC::ex arg, GiNaC::ex &factor, GiNaC::ex &units, GiNaC::ex &rest)
		{
			if (pyoomph_verbose)
				std::cout << "COLLECTING BASE UNITS IN " << arg << std::endl
						  << "WITH CURRENT FACTOR " << factor << " UNITS " << units << " REST " << rest << std::endl
						  << std::endl;
			rest = 1;
			factor = 1;
			units = 1;
			// collect_common_factors() is not needed for the analysis - the add branch below handles a
			// sum term by term and insists that the terms agree on their unit, and the common-factor
			// collection only changes WHICH factor gets hoisted; arg == factor*unit*rest holds either
			// way. It is, however, superlinear in the number of terms (find_common_factor ->
			// to_polynomial -> replace_with_symbol scans its repl vector linearly, and
			// power::to_polynomial re-enters collect_common_factors for every negative-power basis).
			// Measured on marker-atom sums: about M^1.4 for M terms in isolation, and the evaporating
			// droplet's azimuthal mass-transfer residual reaches a 14806-term sum on which it did not
			// return within sixteen minutes. So it is skipped above a term count;
			// PYOOMPH_UNIT_CCF_MAX_TERMS moves the threshold. Below it nothing changes, which is what
			// keeps the generated code of everything that used to work byte-identical - see
			// dev_docs/subexpression_unit_analysis_stall.md.
			static const unsigned ccf_max_terms = (getenv("PYOOMPH_UNIT_CCF_MAX_TERMS") ? (unsigned)atoi(getenv("PYOOMPH_UNIT_CCF_MAX_TERMS")) : 2000);
			GiNaC::ex ex_arg = GiNaC::expand(arg);
			// Once tripped, the decision holds for the WHOLE subtree, not just for this node. The add
			// branch below recurses per term, and it is those per-term calls - one collect_common_factors
			// on each of 14806 products of 10-14 atoms, each of which reaches gcd/find_common_factor -
			// that the droplet actually spends its minutes in (gdb, frames
			// collect_base_units:546 <- collect_base_units:616). Gating only the sum itself changes
			// nothing measurable.
			const bool skip_ccf = __cbu_skip_ccf || (GiNaC::is_exactly_a<GiNaC::add>(ex_arg) && ex_arg.nops() > ccf_max_terms);
			// Under PYOOMPH_TIME_ADD_RESIDUAL the outermost skip is announced, so that a sweep with the
			// threshold lowered reports how close the models one cares about get to it.
			static const bool report_skips = getenv("PYOOMPH_TIME_ADD_RESIDUAL") != NULL;
			if (skip_ccf && !__cbu_skip_ccf && report_skips)
				std::cerr << "[add_residual]   ph:units ccf skipped, add with " << ex_arg.nops()
						  << " terms (limit " << ccf_max_terms << ")" << std::endl;
			CollectCommonFactorsSkipScope __ccf_scope(skip_ccf);
			GiNaC::ex cl = (skip_ccf ? ex_arg : GiNaC::collect_common_factors(ex_arg));
			// GiNaC::ex cl=GiNaC::expand(arg);
			//  std::cout << "CL "  << cl <<  std::endl;
			//  std::cout << "NOPS "  << cl.nops() <<  std::endl;
			if (!GiNaC::is_exactly_a<GiNaC::mul>(cl))
			{
				// Single (non-product) term: dispatch on its GiNaC type
				if (GiNaC::is_a<GiNaC::symbol>(cl))
				{
					// A bare symbol is itself a base unit iff it matches one of the registered base_units symbols
					bool found = false;
					for (auto &bu : base_units)
					{
						if (bu.second == cl)
						{
							units *= cl;
							units=GiNaC::expand(units);
							found = true;
							break;
						}
					}
					if (!found)
						rest *= cl;
				}
				else if (GiNaC::is_a<GiNaC::numeric>(cl) || GiNaC::is_a<GiNaC::constant>(cl))
				{
					// Numeric literal: goes entirely into "factor", but "factor" is kept nonnegative and any sign is pushed into "rest" instead
					if (GiNaC::to_double(GiNaC::ex_to<GiNaC::numeric>(cl.evalf()))<0)
					{
							factor *= -cl;
							rest *=-1;
					}
					else
					{
						factor*=cl;
					}
				}
				else if (GiNaC::is_exactly_a<GiNaC::power>(cl))
				{
					// base^exponent: recurse into the base and raise its factor/units/rest to the (unit-less) exponent
					GiNaC::ex srest = 1;
					GiNaC::ex sfactor = 1;
					GiNaC::ex sunits = 1;
					if (!collect_base_units(cl.op(0), sfactor, sunits, srest))
					{
						if (!quiet_unit_collection) std::cerr << "Problem collecting units in " << cl.op(0) << std::endl;
						return false;
					}
					if (pyoomph_verbose)
						std::cout << "  APPLY POWER " << cl.op(1) << " on " << sunits << "  ,  " << sfactor << " , " << srest << std::endl;
					units *= GiNaC::power(sunits, cl.op(1));
					units=GiNaC::expand(units);
					factor *= GiNaC::power(sfactor, cl.op(1));
					rest *= GiNaC::power(srest, cl.op(1));
				}
				else if (GiNaC::is_a<GiNaC::add>(cl))
				{
					// Sum of terms: every term must carry the *same* units (otherwise the sum is not unit-consistent and we
					// fail); the overall numeric factor is chosen as the largest-magnitude per-term factor ("dominant_factor")
					// so that the remaining "rest" terms end up normalized against that common scale.
					// Find some dominant numerical factor to pull out
					std::vector<GiNaC::ex> terms(cl.nops(), 0);
					std::vector<GiNaC::ex> factors(cl.nops(), 0);
					GiNaC::ex common_unit = 0;
					GiNaC::ex dominant_factor = 0;
					for (unsigned int i = 0; i < cl.nops(); i++)
					{
						GiNaC::ex srest = 1;
						GiNaC::ex sfactor = 1;
						GiNaC::ex sunits = 1;
						if (!collect_base_units(cl.op(i), sfactor, sunits, srest))
						{
							if (!quiet_unit_collection) std::cerr << "Problem collecting units in " << cl.op(i) << std::endl;
							return false;
						}
						sunits=GiNaC::expand(sunits);
						if (i == 0)
							common_unit = sunits;
						else
						{
							if (!common_unit.is_equal(sunits))
							{
								if (!quiet_unit_collection) std::cerr << "Problem: Adding/subtracting different units [" << common_unit << "] and [" << sunits << "] in " << cl << std::endl;
								return false;
							}
						}
						if (abs(sfactor) > dominant_factor)
							dominant_factor = abs(sfactor);
						terms[i] = srest;
						factors[i] = sfactor;
					}
					units *= common_unit;
					units=GiNaC::expand(units);
					factor *= dominant_factor;
					// Collected into a vector and summed once. Accumulating with "+=" builds a new
					// expairseq of length i at step i, i.e. it is quadratic in the number of terms -
					// which is what a 14806-term marker argument in an azimuthally expanded
					// mass-transfer residual spends minutes on.
					GiNaC::exvector normalized_terms;
					normalized_terms.reserve(cl.nops());
					for (unsigned int i = 0; i < cl.nops(); i++)
					{
						normalized_terms.push_back((factors[i] / dominant_factor) * terms[i]);
					}
					rest *= GiNaC::add(normalized_terms);
				}
				else if (is_ex_the_function(cl, subexpression))
				{
					// Look through a named subexpression() wrapper: extract units from its wrapped content, but keep the
					// dimensionless remainder wrapped as a subexpression again so it stays factored out in generated code
					GiNaC::ex srest = 1;
					GiNaC::ex sfactor = 1;
					GiNaC::ex sunits = 1;
					if (!collect_base_units(cl.op(0), sfactor, sunits, srest))
					{
						if (!quiet_unit_collection) std::cerr << "Problem collecting units in subexpression " << cl.op(0) << std::endl;
						return false;
					}
					units *= sunits;
					units=GiNaC::expand(units);
					factor *= sfactor;
					rest *= subexpression(srest);
				}
				else if (is_ex_the_function(cl, expressions::maximum) || is_ex_the_function(cl, expressions::minimum) || is_ex_the_function(cl, expressions::absolute) || is_ex_the_function(cl, expressions::heaviside) || is_ex_the_function(cl, expressions::signum) || is_ex_the_function(cl, GiNaC::atan2))
				{
					// These functions require all arguments to share the same units (min/max/abs are only meaningful when
					// comparing/measuring quantities of the same dimension); heaviside/signum are dimensionless results, so
					// their argument's factor/units are absorbed into "rest" rather than propagated to the outer factor/units.
					// atan2(y,x) is dimensionless as well, and invariant under scaling both arguments by the same positive
					// factor, so a common unit and the (positive) dominant factor can be divided out of both arguments.
					std::vector<GiNaC::ex> args(cl.nops());
					for (unsigned int i = 0; i < cl.nops(); i++)
					{
						args[i] = cl.op(i);
					}
					std::vector<GiNaC::ex> rest_args(cl.nops(), 1);
					std::vector<GiNaC::ex> scales(cl.nops(), 1);
					GiNaC::ex common_unit = 0;
					GiNaC::ex dominant_factor = 0;
					for (unsigned int i = 0; i < cl.nops(); i++)
					{
						GiNaC::ex sfactor = 1;
						GiNaC::ex sunit = 1;
						GiNaC::ex srest = 1;
						if (!expressions::collect_base_units(args[i], sfactor, sunit, srest))
						{
							std::ostringstream oss;
							oss << std::endl
								<< "INPUT: " << cl << std::endl
								<< "PROCESSED ARG:" << args[i] << std::endl
								<< "numerical part: " << sfactor << "unit part:" << sunit << "rest part:" << srest << std::endl;
							throw_runtime_error("Cannot extract the unit from the argument:" + oss.str());
						}
						sunit=GiNaC::expand(sunit);
						if (sfactor.is_zero())
						{
						}
						else
						{
							if (common_unit.is_zero())
							{
								common_unit = sunit;
							}
							else
							{
								if ((!sunit.is_equal(common_unit)))
								{
									std::ostringstream oss;
									oss << "Nonmatching units in function " << cl << ":  " << common_unit << " vs " << sunit << " in argument " << i << " : " << cl.op(i) << std::endl;
									throw_runtime_error(oss.str());
								}
							}
						}
						if (abs(sfactor) > dominant_factor)
							dominant_factor = abs(sfactor);
						rest_args[i] = srest;
						scales[i] = sfactor;
					}
					if (dominant_factor.is_zero())
						return 0;
					for (unsigned int i = 0; i < cl.nops(); i++)
					{
						rest_args[i] *= scales[i] / dominant_factor;
					}
					if (is_ex_the_function(cl, expressions::heaviside))
					{
						rest *= pyoomph::expressions::heaviside(rest_args[0]);
					}
					else if (is_ex_the_function(cl, GiNaC::atan2))
					{
						rest *= GiNaC::atan2(rest_args[0], rest_args[1]);
					}
					else if (is_ex_the_function(cl, expressions::signum))
					{
						rest *= pyoomph::expressions::signum(rest_args[0]);
					}
					else
					{
						units *= common_unit;
						units=GiNaC::expand(units);
						factor *= dominant_factor;
						if (is_ex_the_function(cl, expressions::maximum))
						{
							rest *= pyoomph::expressions::maximum(rest_args[0], rest_args[1]);
						}
						else if (is_ex_the_function(cl, expressions::minimum))
						{
							rest *= pyoomph::expressions::minimum(rest_args[0], rest_args[1]);
						}
						else if (is_ex_the_function(cl, expressions::absolute))
						{
							rest *= pyoomph::expressions::absolute(rest_args[0]);
						}
						else
						{
							throw_runtime_error("Should not end up here");
						}
					}
				}
				else if (is_ex_the_function(cl, expressions::piecewise_geq0) || is_ex_the_function(cl, expressions::piecewise_gt0))
				{
					// piecewise_geq0(cond,a,b) and its strict twin piecewise_gt0: the units of the three arguments are
					// unrelated to each other. Only the *sign* of cond decides the branch and base units are positive by
					// construction, so cond's unit and its (nonnegative) scale can be divided out without changing the
					// outcome. The two branch values are alternatives of the same quantity, so they must agree in units -
					// that unit is the result's unit.
					const bool strict = is_ex_the_function(cl, expressions::piecewise_gt0);
					GiNaC::ex cfactor = 1, cunits = 1, crest = 1;
					if (!collect_base_units(cl.op(0), cfactor, cunits, crest))
					{
						std::ostringstream oss;
						oss << "Cannot extract the unit from the condition of " << cl << " , i.e. from " << cl.op(0) << std::endl;
						oss << "If this stems from a comparison, mind that both sides must have the same unit.";
						throw_runtime_error(oss.str());
					}
					// cfactor is numeric here (a symbolic prefactor would have been folded into crest) and only its sign
					// is relevant, so normalize the condition to O(1) instead of keeping the raw scale
					GiNaC::ex cond_rest = (cfactor.is_zero() ? GiNaC::ex(0) : GiNaC::ex(crest * cfactor / abs(cfactor)));

					std::vector<GiNaC::ex> branch_rest(2, 1), branch_scale(2, 1);
					GiNaC::ex common_unit = 0;
					GiNaC::ex dominant_factor = 0;
					for (unsigned int i = 0; i < 2; i++)
					{
						GiNaC::ex sfactor = 1, sunit = 1, srest = 1;
						if (!collect_base_units(cl.op(i + 1), sfactor, sunit, srest))
						{
							std::ostringstream oss;
							oss << "Cannot extract the unit from branch " << i + 1 << " of " << cl << " , i.e. from " << cl.op(i + 1);
							throw_runtime_error(oss.str());
						}
						sunit = GiNaC::expand(sunit);
						if (!sfactor.is_zero()) // a plain zero branch is compatible with any unit
						{
							if (common_unit.is_zero())
								common_unit = sunit;
							else if (!sunit.is_equal(common_unit))
							{
								std::ostringstream oss;
								oss << "Nonmatching units in the two branches of " << cl << ":  " << common_unit << " vs " << sunit << " in " << cl.op(i + 1) << std::endl;
								throw_runtime_error(oss.str());
							}
						}
						if (abs(sfactor) > dominant_factor)
							dominant_factor = abs(sfactor);
						branch_rest[i] = srest;
						branch_scale[i] = sfactor;
					}
					if (dominant_factor.is_zero())
					{
						rest *= 0; // both branches are exactly zero, hence so is the whole expression
					}
					else
					{
						units *= common_unit;
						units = GiNaC::expand(units);
						factor *= dominant_factor;
						GiNaC::ex tb = branch_rest[0] * branch_scale[0] / dominant_factor;
						GiNaC::ex fb = branch_rest[1] * branch_scale[1] / dominant_factor;
						rest *= (strict ? pyoomph::expressions::piecewise_gt0(cond_rest, tb, fb)
										: pyoomph::expressions::piecewise_geq0(cond_rest, tb, fb));
					}
				}
				else if (GiNaC::is_a<GiNaC::function>(cl))
				{
					// Generic (unrecognized) GiNaC function call: if none of its arguments involve a base unit, the whole
					// call is dimensionless and goes straight into "rest"; otherwise each argument is unit-normalized
					// in place (factor*units folded back into the argument) since we cannot know how the function combines
					// its arguments dimensionally.
					// Test if there are units left in the function args
					bool units_left = contains_base_unit(cl);
					if (!units_left)
					{
						rest *= cl;
					}
					else
					{
						GiNaC::exvector newargs(cl.nops());
						if (pyoomph_verbose)
							std::cout << "SIMPLIFYING " << cl << std::endl;
						for (unsigned int i = 0; i < cl.nops(); i++)
						{
							if (pyoomph_verbose)
								std::cout << "		SIMPLIFYING ARG " << cl.op(i) << std::endl;
							GiNaC::ex srest = 1;
							GiNaC::ex sfactor = 1;
							GiNaC::ex sunits = 1;
							if (!collect_base_units(cl.op(i), sfactor, sunits, srest))
							{
								if (!quiet_unit_collection) std::cerr << "Problem collecting units in arg " << i << ", i.e. " << cl.op(i) << std::endl
										  << " of " << std::endl
										  << cl << std::endl;
								return false;
							}
							sunits=GiNaC::expand(sunits);
							newargs[i] = sfactor * sunits * srest;
							if (pyoomph_verbose)
								std::cout << "		NEW ARG " << newargs[i] << std::endl;
						}
						GiNaC::ex nf = GiNaC::function(GiNaC::ex_to<GiNaC::function>(cl).get_serial(), newargs);
						if (pyoomph_verbose)
							std::cout << "SIMPLIFY " << cl << " RESULTED IN " << std::endl
									  << nf << std::endl;
						rest *= nf;
					}
				}
				else
				{
					rest *= cl;
					//			std::cout << "SETTING REST: " <<  rest << std::endl;
				}
			}
			else
			{
				// cl is a product (GiNaC::mul): factor/unit/rest simply multiply across all factors of the product, so
				// each operand is classified and accumulated independently (numeric literals, base-unit symbols, powers,
				// and everything else via a plain recursive call)
				for (unsigned int i = 0; i < cl.nops(); i++)
				{
					//  std::cout << "FI " << i << "  " << cl.op(i) << "  " << std::endl;
					if (GiNaC::is_a<GiNaC::numeric>(cl.op(i)) || GiNaC::is_a<GiNaC::constant>(cl.op(i)))
					{
						factor *= cl.op(i); /*std::cout << "   NUM" << std::endl;*/
					}
					else if (GiNaC::is_a<GiNaC::symbol>(cl.op(i)))
					{
						//			std::cout << "   SYMBOL" << std::endl;
						bool found = false;
						for (auto &bu : base_units)
						{
							if (bu.second == cl.op(i))
							{
								units *= cl.op(i);
								units=GiNaC::expand(units);
								found = true;
								break;
							}
						}
						if (!found)
							rest *= cl.op(i);
					}
					else if (GiNaC::is_exactly_a<GiNaC::power>(cl.op(i)))
					{
						//			std::cout << "   POWER: " << cl << "  || i=" << i << "  op(i)= " << cl.op(i) <<  std::endl;
						GiNaC::ex srest = 1;
						GiNaC::ex sfactor = 1;
						GiNaC::ex sunits = 1;
						if (!collect_base_units(cl.op(i).op(0), sfactor, sunits, srest))
						{
							std::cerr << "Problem collecting units in basis " << cl.op(i).op(0) << std::endl;
							return false;
						}
						sunits=GiNaC::expand(sunits);
						GiNaC::ex erest = 1;
						GiNaC::ex efactor = 1;
						GiNaC::ex eunits = 1;
						if (!collect_base_units(cl.op(i).op(1), efactor, eunits, erest))
						{
							std::cerr << "Problem collecting units in exponent " << cl.op(i).op(1) << std::endl;
							return false;
						}						
						eunits=GiNaC::expand(eunits);
						if (pyoomph_verbose)
							std::cout << "  APPLY POWER " << cl.op(i).op(1) << " on " << sunits << "  ,  " << sfactor << " , " << srest << std::endl;
						//std::cout << "EXPONENT FACTOR UNIT AND REST " << efactor << "  " << eunits << "  " << erest << std::endl;
						
						units *= GiNaC::power(sunits, cl.op(i).op(1));
						units=GiNaC::expand(units);
						factor *= GiNaC::power(sfactor, cl.op(i).op(1));
						rest *= GiNaC::power(srest, cl.op(i).op(1));
						if (pyoomph_verbose)
							std::cout << "   RES " << units << "  " << factor << "  " << rest << std::endl;
					}
					else
					{
						GiNaC::ex srest = 1;
						GiNaC::ex sfactor = 1;
						GiNaC::ex sunits = 1;						
						if (!collect_base_units(cl.op(i), sfactor, sunits, srest))
						{
							std::cerr << "Problem collecting units in " << cl.op(i) << std::endl;
							return false;
						}
						units *= sunits;
						units=GiNaC::expand(units);
						factor *= sfactor;
						rest *= srest;
					}
					//		else {rest*=cl.op(i); 		/*	std::cout << "   REST" << std::endl;*/}
				}
			}
			// TODO Check the rest for missing units
			// Sanity check: "rest" must end up truly dimensionless -- if any base unit symbol still occurs in it, something
			// above failed to fully factor out the units, so report failure rather than return an inconsistent split
			if (contains_base_unit(rest))
				return false;

			// Check whether the factor is positive, try to go for the positive one
			//std::cout << "FACTOR " << factor << std::endl;
			GiNaC::ex factorf=factor.evalf();
			if (!GiNaC::is_a<GiNaC::numeric>(factorf))
			{
				rest*=factor;
				factor=1;
			}
			else if (GiNaC::to_double(GiNaC::ex_to<GiNaC::numeric>(factorf))<0)
			{
				factor *= -1;
				rest *= -1;
			}

			// However, if the rest is just a negative number, we must make the factor negative instead, so that rest=1 factor=-1 unit=meter in e.g. -1*meter
			if (GiNaC::is_a<GiNaC::numeric>(rest) || GiNaC::is_a<GiNaC::constant>(rest))
			{
				if (GiNaC::to_double(GiNaC::ex_to<GiNaC::numeric>(rest.evalf()))<0)
				{
					factor *= -1;
					rest *= -1;
				}
			}
			return true;
		}

		// Symbolic differentiation of "what" with respect to "wrto" that, unlike plain GiNaC::diff, also accepts a
		// GiNaCShapeExpansion (a nodal/interpolated field value) as the differentiation variable: differentiating w.r.t.
		// the x/y/z or Lagrangian/local-coordinate shape expansions is rerouted to differentiate w.r.t. the corresponding
		// coordinate symbol, and w.r.t. an arbitrary field's shape expansion falls back to differentiating w.r.t. the
		// field's own symbol (with any *derived* shape expansions collapsed to unity first). It also allows "wrto" to be a
		// quantity carrying a unit prefactor (e.g. diff(f, 2*meter*x)), which is normalized out before differentiating.
		GiNaC::ex diff(const GiNaC::ex &what, const GiNaC::ex &wrto)
		{
			if (pyoomph::pyoomph_verbose)
			{
				std::cout << "  in diff " << what << " BY " << wrto << std::endl;
			}
			if (GiNaC::is_a<GiNaC::realsymbol>(wrto))
			{
				if (pyoomph::pyoomph_verbose)
				{
					std::cout << "  in diff " << what << " BY REALSYMB" << wrto << std::endl;
				}
				GiNaC::realsymbol wrto_sym = GiNaC::ex_to<GiNaC::realsymbol>(wrto);
				return GiNaC::diff(what, wrto_sym);
			}
			if (GiNaC::is_a<GiNaC::symbol>(wrto))
			{
				if (pyoomph::pyoomph_verbose)
				{
					std::cout << "  in diff " << what << " BY SYMB" << wrto << std::endl;
				}
				GiNaC::symbol wrto_sym = GiNaC::ex_to<GiNaC::symbol>(wrto);
				return GiNaC::diff(what, wrto_sym);
			}
			// Test for x,y,z which are shape expansions
			if (GiNaC::is_a<GiNaC::GiNaCShapeExpansion>(wrto))
			{
				if (pyoomph::pyoomph_verbose)
				{
					std::cout << "  in diff " << what << " SHAPE " << wrto << std::endl;
				}
				GiNaC::GiNaCShapeExpansion se = GiNaC::ex_to<GiNaC::GiNaCShapeExpansion>(wrto);
				auto &sp = se.get_struct();
				if (sp.is_derived)
					throw_runtime_error("Deriving wrt. a derived shape expansion");
				if (sp.dt_order)
					throw_runtime_error("Deriving wrt. a time-derived shape expansion");
				if (dynamic_cast<D1XBasisFunction *>(sp.basis))
					throw_runtime_error("Deriving wrt. a spatially-derived shape expansion");

				if (sp.field->get_name() == "coordinate_x")
					return diff(what, x);
				else if (sp.field->get_name() == "coordinate_y")
					return diff(what, y);
				else if (sp.field->get_name() == "coordinate_z")
					return diff(what, z);
				else if (sp.field->get_name() == "lagrangian_x")
					return diff(what, X);
				else if (sp.field->get_name() == "lagrangian_y")
					return diff(what, Y);
				else if (sp.field->get_name() == "lagrangian_z")
					return diff(what, Z);
				else if (sp.field->get_name() == "local_coordinate_1")
					return diff(what, local_coordinate_1);
				else if (sp.field->get_name() == "local_coordinate_2")
					return diff(what, local_coordinate_2);
				else if (sp.field->get_name() == "local_coordinate_3")
					return diff(what, local_coordinate_3);					

				else
				{
					pyoomph::DerivedShapeExpansionsToUnity deriv_se_to_1;
					return deriv_se_to_1(diff(what, sp.field->get_symbol()));
					//    throw_runtime_error("Deriving wrt. an arbitrary shape expansion");
				}
			}

			// Otherwise, it may only be a value and unit symbols... Sep them from the normal variable
			// (i.e. wrto = normvar * <product of base units>; find the single non-unit symbol/shape-expansion "normvar")
			GiNaC::ex normvar = 0;
			for (GiNaC::const_preorder_iterator it = wrto.preorder_begin(); it != wrto.preorder_end(); it++)
			{
				if (GiNaC::is_a<GiNaC::symbol>(*it))
				{
					bool is_base_unit = false;
					for (auto &bu : pyoomph::base_units)
					{
						if (*it == bu.second)
						{
							is_base_unit = true;
							break;
						}
					}
					if (!is_base_unit)
					{
						if (normvar.is_zero())
							normvar = (*it);
						else
						{
							normvar = 0;
							break;
						}
					}
				}
				else if (GiNaC::is_a<GiNaC::GiNaCShapeExpansion>(*it))
				{
					if (normvar.is_zero())
						normvar = (*it);
					else
					{
						normvar = 0;
						break;
					}
				}
			}
			if (!normvar.is_zero())
			{
				GiNaC::ex remainder = wrto / (normvar);
				return 1 / remainder * (diff(what, normvar));
			}
			std::ostringstream oss;
			oss << wrto;
			throw_runtime_error("Can only take a diff(f,x) if x is symbol, not an expressions: " + oss.str()) return 0.0;
		}

		// Differentiate w.r.t. the i-th Eulerian coordinate (0=x, 1=y, 2=z); returns 0 for i>=3
		GiNaC::ex diff_x(const GiNaC::ex &what, unsigned i)
		{
			if (i == 0)
				return GiNaC::diff(what, x);
			else if (i == 1)
				return GiNaC::diff(what, y);
			else if (i == 2)
				return GiNaC::diff(what, z);
			else
				return 0.0;
		}

		////////////////

		// eval_func for the unitvect() GiNaC function: returns the "direction"-th Cartesian unit basis vector (as a
		// the_vector_dim x 1 GiNaC::matrix). Like grad/div/directional_derivative below, it first has to resolve the
		// coordinate-system argument (falling back to the currently-generated code's coordinate system if none was passed
		// explicitly) and the requested dimension (nodal or Lagrangian, depending on the "flags" bitmask), and stays
		// un-evaluated (.hold()) if that information is not yet available (e.g. outside of code generation).
		static ex unitvect_eval(const ex &dir, const ex &basedim, const ex &coordsys, const ex &flags)
		{
			GiNaCCustomCoordinateSystemWrapper w = ex_to<GiNaCCustomCoordinateSystemWrapper>(coordsys);
			const pyoomph::CustomCoordinateSystemWrapper &sp = w.get_struct();
			CustomCoordinateSystem *sys = &__no_coordinate_system;
			if (sp.cme == &__no_coordinate_system)
			{
				// No explicit coordinate system was given: fall back to the one associated with the code currently being generated
				if (__current_code)
				{
					sys = __current_code->get_coordinate_system();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "Got the coordinate system from element " << sys << std::endl;
					}
				}
				if (sys == &__no_coordinate_system)
				{
					std::cerr << "CANNOT RESOLVE COORD SYS" << std::endl;
					return unitvect(dir, basedim, coordsys, flags).hold();
				}
			}
			else
			{
				sys = sp.cme; // Kept only so the guard above reads the same as in grad_eval; unitvect() itself does not need the system
			}
			int _flags = GiNaC::ex_to<GiNaC::numeric>(flags.evalf()).to_double();
			int ndim = GiNaC::ex_to<GiNaC::numeric>(basedim.evalf()).to_double();
			if (ndim < 0)
			{
				// dim<0 means "use whatever the current code deems appropriate"; flag bit 8 selects Lagrangian over nodal (Eulerian) dimension
				if (__current_code)
				{
					if (_flags & 8)
					{
						ndim = __current_code->lagrangian_dimension();
					}
					else
					{
						ndim = __current_code->nodal_dimension();
					}
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "NDIM WAS SET TO " << ndim << std::endl;
					}
				}
				else
					return unitvect(dir, basedim, coordsys, flags).hold();
			}

			int direction = GiNaC::ex_to<GiNaC::numeric>(dir.evalf()).to_double();
			std::vector<GiNaC::ex> v(pyoomph::the_vector_dim, 0);
			v[direction] = 1;
			return 0 + GiNaC::matrix(v.size(), 1, GiNaC::lst(v.begin(), v.end()));
		}

		REGISTER_FUNCTION(unitvect, eval_func(unitvect_eval).set_return_type(GiNaC::return_types::noncommutative))

		////////////////

		// eval_func for grad(): resolves the coordinate system and dimensions exactly like unitvect_eval above, then
		// delegates the actual differentiation to CustomCoordinateSystem::grad(). Stays un-evaluated (.hold()) whenever
		// "f" still contains unresolved placeholders (need_to_hold), the argument is a wildcard (pattern matching), or the
		// coordinate system/dimension cannot yet be resolved.
		static ex grad_eval(const ex &f, const ex &nodal_dim, const ex &elem_dim, const ex &coordsys, const ex &flags)
		{
			if (f == wild())
				return grad(f, nodal_dim, elem_dim, coordsys, flags).hold();
			if (pyoomph::pyoomph_verbose)
				std::cout << "ENTERING GRAD  " << f << "  " << nodal_dim << "  " << elem_dim << "  " << coordsys << "   " << flags << std::endl;
			if (need_to_hold(f))
				return grad(f, nodal_dim, elem_dim, coordsys, flags).hold();
			// Resolve coordinate system
			GiNaCCustomCoordinateSystemWrapper w = ex_to<GiNaCCustomCoordinateSystemWrapper>(coordsys);
			const pyoomph::CustomCoordinateSystemWrapper &sp = w.get_struct();

			CustomCoordinateSystem *sys = &__no_coordinate_system;
			if (sp.cme == &__no_coordinate_system)
			{
				if (__current_code)
				{
					sys = __current_code->get_coordinate_system();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "Got the coordinate system from element " << sys << std::endl;
					}
				}
				if (sys == &__no_coordinate_system)
				{
					std::cerr << "CANNOT RESOLVE COORD SYS" << std::endl;
					return grad(f, nodal_dim, elem_dim, coordsys, flags).hold();
				}
			}
			else
			{
				sys = sp.cme;
			}
			int _flags = GiNaC::ex_to<GiNaC::numeric>(flags.evalf()).to_double();
			int ndim = GiNaC::ex_to<GiNaC::numeric>(nodal_dim.evalf()).to_double();
			if (ndim < 0)
			{
				if (__current_code)
				{
					if (_flags & 8)
					{
						ndim = __current_code->lagrangian_dimension();
					}
					else
					{
						ndim = __current_code->nodal_dimension();
					}
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "NDIM WAS SET TO " << ndim << std::endl;
					}
				}
				else
					return grad(f, nodal_dim, elem_dim, coordsys, flags).hold();
			}
			int edim = GiNaC::ex_to<GiNaC::numeric>(elem_dim.evalf()).to_double();
			if (edim < 0)
			{
				if (__current_code)
				{
					edim = __current_code->get_dimension();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "EDIM WAS SET TO " << edim << std::endl;
					}
				}
				else
					return grad(f, nodal_dim, elem_dim, coordsys, flags).hold();
			}

			//	 std::cout << "CALLING GRAD " << typeid(sys).name() << "   " <<  f << "  " << ndim << "  " << _flags << std::endl;
			if (pyoomph::pyoomph_verbose)
				std::cout << "CALLING GRAD " << sys << std::endl;
			return sys->grad(f, ndim, edim, _flags);
		}

		REGISTER_FUNCTION(grad, eval_func(grad_eval).set_return_type(GiNaC::return_types::noncommutative))

		// eval_func for directional_derivative(): same coordinate-system/dimension resolution pattern as grad_eval, but
		// delegates to CustomCoordinateSystem::directional_derivative() and additionally holds if "d" (the direction) also
		// still contains unresolved placeholders
		static ex directional_derivative_eval(const ex &f, const ex &d, const ex &nodal_dim, const ex &elem_dim, const ex &coordsys, const ex &flags)
		{
			if (f == wild())
				return directional_derivative(f, d, nodal_dim, elem_dim, coordsys, flags).hold();
			if (pyoomph::pyoomph_verbose)
				std::cout << "ENTERING DIRECTIONAL DERIVATIVE  " << f << "  " << d << "  " << nodal_dim << "  " << elem_dim << "  " << coordsys << "   " << flags << std::endl;
			if (need_to_hold(f) || need_to_hold(d))
			{
				if (pyoomph::pyoomph_verbose)
					std::cout << "		MUST BE HELD  " << f << "  " << d << "  " << nodal_dim << "  " << elem_dim << "  " << coordsys << "   " << flags << std::endl;
				return directional_derivative(f, d, nodal_dim, elem_dim, coordsys, flags).hold();
			}
				
			// Resolve coordinate system
			GiNaCCustomCoordinateSystemWrapper w = ex_to<GiNaCCustomCoordinateSystemWrapper>(coordsys);
			const pyoomph::CustomCoordinateSystemWrapper &sp = w.get_struct();

			CustomCoordinateSystem *sys = &__no_coordinate_system;
			if (sp.cme == &__no_coordinate_system)
			{
				if (__current_code)
				{
					sys = __current_code->get_coordinate_system();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "Got the coordinate system from element " << sys << std::endl;
					}
				}
				if (sys == &__no_coordinate_system)
				{
					std::cerr << "CANNOT RESOLVE COORD SYS" << std::endl;
					return directional_derivative(f, d, nodal_dim, elem_dim, coordsys, flags).hold();
				}
			}
			else
			{
				sys = sp.cme;
			}
			if (pyoomph::pyoomph_verbose)
				std::cout << "ENTERING DIRECTIONAL DERIVATIVE2  " << f << "  " << d << "  " << nodal_dim << "  " << elem_dim << "  " << coordsys << "   " << flags << std::endl;

			int _flags = GiNaC::ex_to<GiNaC::numeric>(flags.evalf()).to_double();
			int ndim = GiNaC::ex_to<GiNaC::numeric>(nodal_dim.evalf()).to_double();

			if (pyoomph::pyoomph_verbose)
				std::cout << "ENTERING DIRECTIONAL DERIVATIVE3  " << f << "  " << d << "  " << nodal_dim << "  " << elem_dim << "  " << coordsys << "   " << flags << std::endl;
			if (ndim < 0)
			{
				if (__current_code)
				{
					if (_flags & 8)
					{
						ndim = __current_code->lagrangian_dimension();
					}
					else
					{
						ndim = __current_code->nodal_dimension();
					}
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "NDIM WAS SET TO " << ndim << std::endl;
					}
				}
				else
					return directional_derivative(f, d, nodal_dim, elem_dim, coordsys, flags).hold();
			}
			int edim = GiNaC::ex_to<GiNaC::numeric>(elem_dim.evalf()).to_double();
			if (edim < 0)
			{
				if (__current_code)
				{
					edim = __current_code->get_dimension();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "EDIM WAS SET TO " << edim << std::endl;
					}
				}
				else
					return directional_derivative(f, d, nodal_dim, elem_dim, coordsys, flags).hold();
			}

			//	 std::cout << "CALLING GRAD " << typeid(sys).name() << "   " <<  f << "  " << ndim << "  " << _flags << std::endl;
			if (pyoomph::pyoomph_verbose)
				std::cout << "CALLING DIRECTIONAL DERIVATIVE " << sys << std::endl;
			GiNaC::ex eva = f.evalm();
			if (GiNaC::is_a<GiNaC::matrix>(eva))
			{
				GiNaC::matrix evm = GiNaC::ex_to<GiNaC::matrix>(eva);
				if (evm.cols() > 1 && evm.rows() > 1)
					_flags |= 16; // tensor
				else
					_flags |= 4; // vector
			}
			// Check if we have a vectorial direction
			GiNaC::ex evd = d.evalm();
			if (GiNaC::is_zero(evd)) return 0;
			if (!GiNaC::is_a<GiNaC::matrix>(evd))
			{
				std::ostringstream oss;
				oss << evd;
				throw_runtime_error("Second argument of directional derivative must be a vector, but is: " + oss.str());
			}
			GiNaC::matrix evdm = GiNaC::ex_to<GiNaC::matrix>(evd);
			if (evdm.cols() > 1 && evdm.rows() > 1)
			{
				std::ostringstream oss;
				oss << evd;
				throw_runtime_error("Second argument of directional derivative must be a vector, but is: " + oss.str());
			}

			return sys->directional_derivative(f, d, ndim, edim, _flags);
		}

		REGISTER_FUNCTION(directional_derivative, eval_func(directional_derivative_eval)) //.set_return_type(GiNaC::return_types::noncommutative))

		// General weak contribution of the form WEAKCONTRIB("name",{f,g,h,..},testfunc)
		// The specific coordinate system will take care of the evaluation
		// Same coordinate-system/dimension resolution pattern as grad_eval; "f" (a single expression or a list of them, via
		// the lst-vs-single-expression branch below) is normalized into a std::vector<ex> "lhs" before being forwarded to
		// CustomCoordinateSystem::general_weak_differential_contribution()
		static ex general_weak_differential_contribution_eval(const ex &funcname, const ex &f, const ex &test, const ex &nodal_dim, const ex &elem_dim, const ex &coordsys, const ex &flags)
		{
			if (f == wild())
				return general_weak_differential_contribution(funcname, f, test, nodal_dim, elem_dim, coordsys, flags).hold();
			if (pyoomph::pyoomph_verbose)
				std::cout << "ENTERING GENERAL WEAK DIFFERENTIAL CONTRIBUTION  " << funcname << "  " << f << "  " << test << "  " << nodal_dim << "  " << elem_dim << "  " << coordsys << "   " << flags << std::endl;
			if (need_to_hold(f))
				return general_weak_differential_contribution(funcname, f, test, nodal_dim, elem_dim, coordsys, flags).hold();
			// Resolve coordinate system
			GiNaCCustomCoordinateSystemWrapper w = ex_to<GiNaCCustomCoordinateSystemWrapper>(coordsys);
			const pyoomph::CustomCoordinateSystemWrapper &sp = w.get_struct();

			CustomCoordinateSystem *sys = &__no_coordinate_system;
			if (sp.cme == &__no_coordinate_system)
			{
				if (__current_code)
				{
					sys = __current_code->get_coordinate_system();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "Got the coordinate system from element " << sys << std::endl;
					}
				}
				if (sys == &__no_coordinate_system)
				{
					std::cerr << "CANNOT RESOLVE COORD SYS" << std::endl;
					return general_weak_differential_contribution(funcname, f, test, nodal_dim, elem_dim, coordsys, flags).hold();
				}
			}
			else
			{
				sys = sp.cme;
			}
			int _flags = GiNaC::ex_to<GiNaC::numeric>(flags.evalf()).to_double();
			int ndim = GiNaC::ex_to<GiNaC::numeric>(nodal_dim.evalf()).to_double();
			if (ndim < 0)
			{
				if (__current_code)
				{
					if (_flags & 8)
					{
						ndim = __current_code->lagrangian_dimension();
					}
					else
					{
						ndim = __current_code->nodal_dimension();
					}
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "NDIM WAS SET TO " << ndim << std::endl;
					}
				}
				else
					return general_weak_differential_contribution(funcname, f, test, nodal_dim, elem_dim, coordsys, flags).hold();
			}
			int edim = GiNaC::ex_to<GiNaC::numeric>(elem_dim.evalf()).to_double();
			if (edim < 0)
			{
				if (__current_code)
				{
					edim = __current_code->get_dimension();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "EDIM WAS SET TO " << edim << std::endl;
					}
				}
				else
					return general_weak_differential_contribution(funcname, f, test, nodal_dim, elem_dim, coordsys, flags).hold();
			}

			//	 std::cout << "CALLING GRAD " << typeid(sys).name() << "   " <<  f << "  " << ndim << "  " << _flags << std::endl;
			if (pyoomph::pyoomph_verbose)
				std::cout << "CALLING GENERAL WEAK DIFFERENTIAL CONTRIBUTION " << sys << std::endl;
			std::ostringstream oss;
			oss << funcname;
			std::string funcname_str = oss.str();
			std::vector<GiNaC::ex> lhs;
			if (!GiNaC::is_a<GiNaC::lst>(f))
				lhs.push_back(f);
			else
			{
				for (unsigned int ie = 0; ie < f.nops(); ie++)
					lhs.push_back(f.op(ie));
			}
			return sys->general_weak_differential_contribution(funcname_str, lhs, test, ndim, edim, _flags);
		}

		REGISTER_FUNCTION(general_weak_differential_contribution, eval_func(general_weak_differential_contribution_eval).set_return_type(GiNaC::return_types::noncommutative))

		////////////////

		// eval_func for div(): same coordinate-system/dimension resolution pattern as grad_eval; the argument must
		// evaluate (via evalm()) to an actual GiNaC::matrix (vector/tensor) or to zero, otherwise it's a usage error
		static ex div_eval(const ex &v, const ex &nodal_dim, const ex &elem_dim, const ex &coordsys, const ex &flags)
		{
			if (v == wild())
				return div(v, nodal_dim, elem_dim, coordsys, flags).hold();
			if (need_to_hold(v))
				return div(v, nodal_dim, elem_dim, coordsys, flags).hold();
			ex eva = v.evalm();
			if (!is_a<matrix>(eva))
			{
				if (eva.is_zero())
					return 0;
				throw_runtime_error("Tried to take the divergence of something which is not a matrix or a vector");
			}
			GiNaC::matrix evam = GiNaC::ex_to<GiNaC::matrix>(eva);
			GiNaCCustomCoordinateSystemWrapper w = ex_to<GiNaCCustomCoordinateSystemWrapper>(coordsys);
			const pyoomph::CustomCoordinateSystemWrapper &sp = w.get_struct();
			CustomCoordinateSystem *sys = &__no_coordinate_system;
			if (sp.cme == &__no_coordinate_system)
			{
				if (__current_code)
				{
					sys = __current_code->get_coordinate_system();
					if (pyoomph::pyoomph_verbose)
					{
						std::cout << "Got the coordinate system from element " << sys << std::endl;
					}
				}
				if (sys == &__no_coordinate_system)
				{
					std::cerr << "CANNOT RESOLVE COORD SYS" << std::endl;
					return div(v, nodal_dim, elem_dim, coordsys, flags).hold();
				}
			}
			else
			{
				sys = sp.cme;
			}

			int _flags = GiNaC::ex_to<GiNaC::numeric>(flags.evalf()).to_double();
			int ndim = GiNaC::ex_to<GiNaC::numeric>(nodal_dim.evalf()).to_double();
			if (ndim < 0)
			{
				if (__current_code)
				{
					if (_flags & 8)
					{
						ndim = __current_code->lagrangian_dimension();
					}
					else
					{
						ndim = __current_code->nodal_dimension();
					}

					if (pyoomph::pyoomph_verbose)
						std::cout << "NDIM WAS SET TO " << ndim << std::endl;
				}
				else
					return div(v, nodal_dim, elem_dim, coordsys, flags).hold();
			}
			int edim = GiNaC::ex_to<GiNaC::numeric>(elem_dim.evalf()).to_double();
			if (edim < 0)
			{
				if (__current_code)
				{
					edim = __current_code->get_dimension();
					if (pyoomph::pyoomph_verbose)
						std::cout << "EDIM WAS SET TO " << edim << std::endl;
				}
				else
					return div(v, nodal_dim, elem_dim, coordsys, flags).hold();
			}

			if (pyoomph::pyoomph_verbose)
				std::cout << "CALLING DIV " << sys << std::endl;

			if (evam.cols() > 1 && evam.rows() > 1)
			{
				_flags |= 16;
			} // Tensor divergence!

			return sys->div(v, ndim, edim, _flags);
		}

		// Declared commutative on purpose. Without a return type GiNaC infers one from the first
		// argument, and grad is noncommutative, so a *held* div(grad(c)) - held whenever the argument
		// still contains an unexpanded placeholder, see need_to_hold - inherited that. GiNaC's
		// add::eval() then refused to add a number to it: "sum of non-commutative objects has non-zero
		// numeric term". That made the scalar Laplacian unusable inside any nonlinear expression, e.g.
		// the sqrt(R^2+eps^2) of a discontinuity-capturing term, even though div(grad(c)) is a scalar
		// and trace(grad(grad(c))) - the identical quantity - was accepted.
		// div lowers the rank by one, so commutative is the honest tag for the vector argument. For a
		// tensor argument the result is a vector and the tag is then a white lie; all it costs is
		// GiNaC's guard against adding a bare number to an *isolated* tensor divergence, and that
		// guard survives as soon as the vector is summed with a grad, which is how every strong
		// residual is built. dot, trace and determinant are declared the same way.
		REGISTER_FUNCTION(div, eval_func(div_eval).set_return_type(GiNaC::return_types::commutative))

		////////////////

		// Matrix transpose; requires the (evalm()-resolved) argument to be an actual GiNaC::matrix
		static ex transpose_eval(const ex &v)
		{
			if (need_to_hold(v))
				return transpose(v).hold();
			ex eva = v.evalm();
			if (!is_a<matrix>(eva))
			{
				std::ostringstream oss;
				oss << eva;
				throw_runtime_error("Cannot transpose anything else as matrices, but got " + oss.str());
			}
			else
			{
				matrix ma = ex_to<matrix>(eva);
				return ma.transpose();
			}
		}

		REGISTER_FUNCTION(transpose, eval_func(transpose_eval))

		// Matrix trace; requires the argument to be an actual (square) GiNaC::matrix
		static ex trace_eval(const ex &m)
		{
			if (need_to_hold(m))
				return trace(m).hold();
			ex eva = m.evalm();
			if (!is_a<matrix>(eva))
			{
				std::ostringstream oss;
				oss << eva;
				throw_runtime_error("Cannot apply trace on anything else as matrices, but got " + oss.str());
			}
			else
			{
				matrix ma = ex_to<matrix>(eva);
				return ma.trace();
			}
		}

		REGISTER_FUNCTION(trace, eval_func(trace_eval).set_return_type(GiNaC::return_types::commutative))

		// Matrix-matrix (or matrix-vector) product via GiNaC's own matrix multiplication once both arguments are resolved
		// to concrete matrices; either operand being zero (a scalar 0, e.g. an unset field) short-circuits to a zero result
		static ex matproduct_eval(const ex &m1, const ex &m2)
		{
			if (pyoomph::pyoomph_verbose)
				std::cout << "Entering matprod " << std::endl
						  << m1 << std::endl
						  << m2 << std::endl
						  << std::endl;
			if (need_to_hold(m1) || need_to_hold(m2))
				return matproduct(m1, m2).hold();
			if (pyoomph::pyoomph_verbose)
				std::cout << " MATPROD NOT HELD " << std::endl;
			ex evm1 = m1.evalm();
			ex evm2 = m2.evalm();
			if (!is_a<matrix>(evm1) || (!is_a<matrix>(evm2)))
			{
				if (evm1.is_zero() || evm2.is_zero())
					return 0;
				std::ostringstream oss;
				oss << "Cannot calculate the matrix product between non-matrices: " << std::endl
					<< evm1 << std::endl
					<< evm2 << std::endl;
				throw_runtime_error(oss.str());
				return 0;
			}
			else
			{
				if (pyoomph::pyoomph_verbose)
					std::cout << " MATPROD RESULT " << std::endl
							  << (evm1 * evm2).evalm() << std::endl;
				return (evm1 * evm2).evalm();
			}
		}

		REGISTER_FUNCTION(matproduct, eval_func(matproduct_eval))

		////////////////

		// Standard single-index contraction of a matrix with a column vector, i.e. the adjacent-index one:
		//   contract_column=true : (M.v)_i = sum_j M_ij v_j   -- contracts M's column index
		//   contract_column=false: (v.M)_i = sum_j v_j M_ji   -- contracts M's row index
		// std::min on the summed extent keeps the zero-padding tolerance that the vector/vector branch of dot_eval and
		// double_dot already have: a tensor assembled with fill_to_max_vector_dim=False is 2x2 in 2d and meets
		// three-component padded vectors.
		static ex matrix_vector_contract(const matrix &m, const matrix &v, bool contract_column)
		{
			unsigned int free_n = (contract_column ? m.rows() : m.cols());
			unsigned int sum_n = std::min(contract_column ? m.cols() : m.rows(), v.rows());
			std::vector<GiNaC::ex> r(free_n, 0);
			for (unsigned int i = 0; i < free_n; i++)
				for (unsigned int j = 0; j < sum_n; j++)
					r[i] += (contract_column ? m(i, j) * v(j, 0) : v(j, 0) * m(j, i));
			return 0 + GiNaC::matrix(free_n, 1, GiNaC::lst(r.begin(), r.end()));
		}

		// Dot (inner) product. Between two column vectors (Nx1 matrices) it is the usual sum_i a_i*b_i; if the two vectors
		// have different lengths, the shorter one is implicitly zero-padded (but only if the "extra" trailing components of
		// the longer vector are actually zero -- otherwise this is an error, since silently dropping nonzero components
		// would be wrong). Between a matrix and a vector it is the standard adjacent-index contraction, A.b = A_ij b_j and
		// a.B = a_j B_ji, agreeing with matproduct(A,b) and matproduct(transpose(B),a) respectively. Two matrices are
		// rejected: A*B and A:B are both plausible readings, so the caller has to say which.
		static ex dot_eval(const ex &a, const ex &b)
		{
			if (pyoomph::pyoomph_verbose)
				std::cout << "Entering dot " << std::endl
						  << a << std::endl
						  << b << std::endl
						  << std::endl;
			if (need_to_hold(a) || need_to_hold(b))
				return dot(a, b).hold();
			// Also stay held if either operand still contains an unresolved grad(...) call, since evalm() cannot expand a
			// gradient's tensor shape yet. Strictly redundant -- need_to_hold above already lists grad -- but kept because
			// it states the reason locally.
			if (a.has(grad(wild(), wild(), wild(), wild(), wild())))
				return dot(a, b).hold();
			if (b.has(grad(wild(), wild(), wild(), wild(), wild())))
				return dot(a, b).hold();
			if (pyoomph::pyoomph_verbose)
				std::cout << " DOT NOT HELD " << std::endl;
			ex eva = a.evalm();
			ex evb = b.evalm();
			if (eva.is_zero() || evb.is_zero())
				return 0;
			if (is_a<matrix>(eva) && is_a<matrix>(evb))
			{
				matrix ma = ex_to<matrix>(eva);
				matrix mb = ex_to<matrix>(evb);

				// Mixed matrix/vector: the standard adjacent-index contraction (see matrix_vector_contract above)
				if (ma.cols() != 1 && mb.cols() == 1)
					return matrix_vector_contract(ma, mb, true); // A.b
				if (ma.cols() == 1 && mb.cols() != 1)
					return matrix_vector_contract(mb, ma, false); // a.B
				if (ma.cols() != 1 || mb.cols() != 1)
				{
					std::ostringstream oss;
					oss << std::endl
						<< " a = " << a << std::endl
						<< " b = " << b << std::endl;
					throw_runtime_error("dot between two matrices is ambiguous. Use matproduct(A,B) for the matrix product A*B, or double_dot(A,B) for the full contraction A:B. Got: " + oss.str());
				}
				GiNaC::ex ret;
				if (ma.rows() != mb.rows())
				{
					if (ma.rows() > mb.rows())
					{
						for (unsigned int i = mb.rows(); i < ma.rows(); i++)
						{
							if (!ma(i, 0).is_zero())
							{
								std::ostringstream oss;
								oss << std::endl
									<< " a = " << a << std::endl
									<< " b = " << b << std::endl;
								throw_runtime_error("dot got different dimensions in both vectors:" + oss.str());
							}
						}
						for (unsigned int i = 0; i < mb.rows(); i++)
							ret += ma(i, 0) * mb(i, 0);
						return ret;
					}
					else
					{
						for (unsigned int i = ma.rows(); i < mb.rows(); i++)
						{
							if (!mb(i, 0).is_zero())
							{
								std::ostringstream oss;
								oss << std::endl
									<< " a = " << a << std::endl
									<< " b = " << b << std::endl;
								throw_runtime_error("dot got different dimensions in both vectors:" + oss.str());
							}
						}
						for (unsigned int i = 0; i < ma.rows(); i++)
							ret += ma(i, 0) * mb(i, 0);
						return ret;
					}
				}
				for (unsigned int i = 0; i < ma.rows(); i++)
				{
					ret += ma(i, 0) * mb(i, 0);
				}
				return ret;
			}
			else
			{
				std::ostringstream oss;
				oss << std::endl
					<< " a = " << a << std::endl
					<< " b = " << b << std::endl;
				throw_runtime_error("dot is only allowed between vectors, but got: " + oss.str());
			}
		}

		REGISTER_FUNCTION(dot, eval_func(dot_eval).set_return_type(GiNaC::return_types::commutative))

		// Debugging aid: prints the argument (held or, once fully resolvable, fully expanded/evalm()'d) to stdout. Note this
		// deliberately terminates the process via exit(0) once the expression is fully resolved, since debug_ex() is only
		// meant to be dropped temporarily into an expression tree to inspect intermediate results, not for production use.
		static ex debug_ex_eval(const ex &a)
		{
			if (need_to_hold(a))
			{
				std::cout << "DEBUG EXPRESSION HOLD: " << a << std::endl;
				return debug_ex(a).hold();
			}
			std::cout << "DEBUG EXPRESSION FULLY EXPANDED: " << a << std::endl;
			std::cout << "EVALM: " << std::flush;
			std::cout << a.evalm() << std::endl;
			exit(0);
			return 0;
		}

		REGISTER_FUNCTION(debug_ex, eval_func(debug_ex_eval).set_return_type(GiNaC::return_types::commutative))

		////////////////

		// Double contraction (Frobenius inner product) sum_ij a_ij*b_ij of two matrices. If the matrices have mismatched
		// shapes, only the overlapping (min rows x min cols) block is contracted rather than raising an error (see the
		// commented-out strict version below) -- this tolerates e.g. contracting a 2D tensor with a padded 3D one.
		static ex double_dot_eval(const ex &a, const ex &b)
		{
			if (pyoomph::pyoomph_verbose)
				std::cout << "Trying to eval double dot of " << std::endl
						  << a << std::endl
						  << b << std::endl
						  << std::endl;
			ex evma = a.evalm();
			ex evmb = b.evalm();
			if (is_a<matrix>(evma) && ex_to<matrix>(evma).is_zero_matrix())
				return 0;
			if (is_a<matrix>(evmb) && ex_to<matrix>(evmb).is_zero_matrix())
				return 0;

			if (need_to_hold(evma) || need_to_hold(evmb))
				return double_dot(evma, evmb).hold();

			if (is_a<matrix>(evma) && is_a<matrix>(evmb))
			{
				matrix ma = ex_to<matrix>(evma);
				matrix mb = ex_to<matrix>(evmb);

				if (ma.cols() != mb.cols() || ma.rows() != mb.rows())
				{
					GiNaC::ex ret;
					for (unsigned int i = 0; i < std::min(ma.rows(), mb.rows()); i++)
					{
						for (unsigned int j = 0; j < std::min(ma.cols(), mb.cols()); j++)
						{
							ret += ma(i, j) * mb(i, j);
						}
					}
					return ret;
					/*		  std::ostringstream oss;
							  oss << std::endl << " a = " << ma << std::endl << " b = " << mb << std::endl;
							  throw_runtime_error("Contraction between differently sized matrices, got"+oss.str());*/
				}
				GiNaC::ex ret;
				for (unsigned int i = 0; i < ma.rows(); i++)
				{
					for (unsigned int j = 0; j < ma.cols(); j++)
					{
						ret += ma(i, j) * mb(i, j);
					}
				}
				return ret;
			}
			throw_runtime_error("double_dot is only allowed between vectors or matrices");
		}

		REGISTER_FUNCTION(double_dot, eval_func(double_dot_eval).set_return_type(GiNaC::return_types::commutative))

		////

		// Generic index contraction, implementing the "@"/matmul operator for arbitrary vector/matrix combinations. It is a
		// pure dispatcher: anything involving a column vector goes to dot(), two matrices to double_dot(), and a non-matrix
		// operand to plain multiplication.
		//
		// The mixed matrix/vector case used to be hand-written here and contracted the OUTER index, so contract(A,b) was
		// transpose(A).b and contract(a,B) was B.a -- the standard dot product with the operands swapped. Combined with
		// grad() being the Jacobian (grad(u)_ij = d u_i/d x_j) the two reversals cancelled, which is why contract(u,grad(u))
		// came out as the correct advection term u.grad(u) while contract(grad(u),u) -- the order that reads correctly under
		// a Jacobian grad -- silently gave grad(|u|^2/2). Both now follow dot(), i.e. the standard adjacent-index
		// convention, so contract(grad(u),u) is the advection term. Delegating rather than duplicating is deliberate: the
		// two operators had drifted apart precisely because they were implemented twice.
		static ex contract_eval(const ex &a, const ex &b)
		{
			if (pyoomph::pyoomph_verbose)
				std::cout << "Trying to eval contract dot of " << std::endl
						  << a << std::endl
						  << b << std::endl
						  << std::endl;
			ex evma = a.evalm();
			ex evmb = b.evalm();
			if (is_a<matrix>(evma) && ex_to<matrix>(evma).is_zero_matrix())
				return 0;
			if (is_a<matrix>(evmb) && ex_to<matrix>(evmb).is_zero_matrix())
				return 0;

			if (need_to_hold(evma) || need_to_hold(evmb))
				return contract(evma, evmb).hold();

			if (is_a<matrix>(evma) && is_a<matrix>(evmb))
			{
				matrix ma = ex_to<matrix>(evma);
				matrix mb = ex_to<matrix>(evmb);
				if (ma.cols() == 1 || mb.cols() == 1)
					return dot(evma, evmb); // vector.vector, matrix.vector and vector.matrix
				else
					return double_dot(evma, evmb);
			}
			// At least one operand is not a matrix, i.e. a scalar: contracting with a scalar is just scaling, whether the
			// other operand is a scalar, a vector or a tensor. (This used to be two branches with identical bodies,
			// followed by an unreachable "Cannot contract the following" throw.)
			return evma * evmb;
		}

		REGISTER_FUNCTION(contract, eval_func(contract_eval).set_return_type(GiNaC::return_types::commutative))

		////////////////

		// Fallback implementation of Python's expr[i] indexing when the expression does not (yet) evaluate to a concrete
		// matrix: on a column vector, returns the scalar component; on a general matrix, returns row i as a length-3 column
		// vector (used for the __getitem__ single-index case in the pybind layer, see pybind/expressions.cpp)
		static ex single_index_eval(const ex &v, const ex &i)
		{
			ex evmv = v.evalm();
			if (need_to_hold(evmv))
				return single_index(evmv, i).hold();

			if (is_a<matrix>(evmv))
			{
				matrix ma = ex_to<matrix>(evmv);
				int _i = GiNaC::ex_to<GiNaC::numeric>(i.evalf()).to_double();
				if (ma.cols() == 1)
				{
					return ma(_i, 0);
				}
				else
				{
					matrix subvec(3, 1);
					for (unsigned _j = 0; _j < ma.rows(); _j++)
					{
						subvec[_j] = ma(_i, _j);
					}
					return subvec;
				}
			}
			throw_runtime_error("single_index cannot be applied on a non-matrix/vector object");
		}

		REGISTER_FUNCTION(single_index, eval_func(single_index_eval).set_return_type(GiNaC::return_types::commutative))

		// Fallback implementation of Python's expr[i,j] indexing when the expression does not (yet) evaluate to a concrete matrix
		static ex double_index_eval(const ex &v, const ex &i, const ex &j)
		{
			ex evmv = v.evalm();
			if (need_to_hold(evmv))
				return double_index(evmv, i, j).hold();
			if (is_a<matrix>(evmv))
			{
				matrix ma = ex_to<matrix>(evmv);
				int _i = GiNaC::ex_to<GiNaC::numeric>(i.evalf()).to_double();
				int _j = GiNaC::ex_to<GiNaC::numeric>(j.evalf()).to_double();
				return ma(_i, _j);
			}
			throw_runtime_error("double_index cannot be applied on a non-matrix object");
		}

		REGISTER_FUNCTION(double_index, eval_func(double_index_eval).set_return_type(GiNaC::return_types::commutative))

		////////////////

		// Finds the largest leading square block size for which the trailing row/column (at that size) still has a nonzero
		// entry; used to detect the "true" dimension of a matrix that has been padded with zeros up to the_vector_dim (3)
		// so that e.g. a 2D problem's Jacobian determinant is computed over its actual 2x2 block, not the padded 3x3 one
		static int get_nontrivial_matrix_dimension(const matrix &ma)
		{
			int _n=std::min(ma.cols(),ma.rows());			
			while (_n>0)
			{
				bool found_nonzero=false;
				for (int i=0;i<_n;i++)
				{							
					if (!ma(i,_n-1).is_zero())
					{
						found_nonzero=true;
						break;
					}
					if (!ma(_n-1,i).is_zero())
					{
						found_nonzero=true;
						break;
					}
				}
				if (found_nonzero) break;
				_n--;						
			}
			return _n;
		}

		// Determinant of an nxn leading block of the matrix. n<0 means "use the whole matrix"; n==0 means "auto-detect the
		// nontrivial block size" via get_nontrivial_matrix_dimension() (relevant since matrices are often zero-padded up to
		// the_vector_dim); otherwise the given n is used directly, restricted to the top-left nxn block.
		static ex determinant_eval(const ex &v,const ex &n)
		{
			ex evmv = v.evalm();
			if (need_to_hold(evmv))
				return determinant(evmv,n).hold();

			if (is_a<matrix>(evmv))
			{
				int _n = GiNaC::ex_to<GiNaC::numeric>(n.evalf()).to_double();
				matrix ma = ex_to<matrix>(evmv);
				//std::cout << "N IS " << _n << std::endl;
				if (_n<0) return ma.determinant(); // Determinant of the whole matrix
				else if (_n==0)
				{
					_n=get_nontrivial_matrix_dimension(ma);
					if (_n==0) return 0;
				}
								
				// Extract the block
				if ((int)ma.cols() < _n) throw_runtime_error("Block size is larger than the matrix (colums)");
				if ((int)ma.rows() < _n) throw_runtime_error("Block size is larger than the matrix (rows)");
				std::vector<GiNaC::ex> entries;
				for ( int i = 0; i < _n; i++)
				{
					for ( int j = 0; j < _n; j++)
					{
						entries.push_back(ma(i, j));
					}
				}
				GiNaC::lst entries_lst(GiNaC::lst(entries.begin(), entries.end()));
				return GiNaC::matrix(_n, _n, entries_lst).determinant();
				
			}
			throw_runtime_error("determinant cannot be applied on a non-matrix/vector object");
		}

		REGISTER_FUNCTION(determinant, eval_func(determinant_eval).set_return_type(GiNaC::return_types::commutative))

		////////////////


		// Inverse of an nxn block of the matrix (n<0: whole matrix; n==0: auto-detect nontrivial block size, as in
		// determinant_eval above). "flags" bit 1 wraps the determinant in a subexpression() (to avoid duplicating it across
		// every entry in generated code); bit 2 requests the result zero-padded back up to a full 3x3 matrix; bit 4 first
		// strips out all identically-zero rows/columns (recursing on the reduced matrix) before inverting, then re-inserts
		// them as zero rows/columns in the result -- used for degenerate/singular sub-blocks that should just stay zero.
		// The 2x2 and 3x3 cases are inverted via their explicit closed-form cofactor formulas rather than a generic
		// (symbolic, and thus far more expensive) Gauss-Jordan elimination.
		static ex inverse_matrix_eval(const ex &v,const ex &n,const ex &flags)
		{
			ex evmv = v.evalm();
			if (need_to_hold(evmv))
				return inverse_matrix(evmv,n,flags).hold();

			if (is_a<matrix>(evmv))
			{
				int _n = GiNaC::ex_to<GiNaC::numeric>(n.evalf()).to_double();
				int flag = GiNaC::ex_to<GiNaC::numeric>(flags.evalf()).to_double();
				matrix ma = ex_to<matrix>(evmv);

				if (flag & 4) // Identify the zero columns and rows
				{
					if (ma.cols()!=ma.rows())
					{
						throw_runtime_error("Matrix is not square, cannot identify zero rows/columns");
					}
					std::vector<bool> zero_cols(ma.cols(), true);
					unsigned new_n=ma.cols();
					unsigned zero_count=0;
					for (unsigned int i = 0; i < ma.rows(); i++)
					{
						for (unsigned int j = 0; j < ma.cols(); j++)
						{
							if (!ma(i, j).is_zero())
							{
								zero_cols[j] = false;
								zero_cols[i] = false;
							}
						}
					}
					for (unsigned int i = 0; i < ma.rows(); i++)
					{
						if (zero_cols[i])
						{
							//std::cout << "Zero row/column found at index " << i << std::endl;
							new_n-=1;
							zero_count+=1;
						}
					}
					std::vector<GiNaC::ex> nonzero_entries;
					for (unsigned int i = 0; i < ma.rows(); i++)
					{
						for (unsigned int j = 0; j < ma.cols(); j++)
						{
							if (!zero_cols[i] && !zero_cols[j])
							{
								nonzero_entries.push_back(ma(i, j));
							}
						}
					}
					GiNaC::lst nonzero_entries_lst(GiNaC::lst(nonzero_entries.begin(), nonzero_entries.end()));
					if (new_n*new_n!= nonzero_entries.size()) throw_runtime_error("Something strange happened, the number of non-zero entries does not match the expected size");
					//std::cout << "Reduced matrix size is " << new_n << " and _n=" << _n << " and n=" << n << std::endl;
				  	GiNaC::matrix reduced_mat(new_n, new_n, nonzero_entries_lst);				
					GiNaC::ex reduced_ex =inverse_matrix_eval(reduced_mat,n,flags-4-2);
					reduced_mat= GiNaC::ex_to<GiNaC::matrix>(reduced_ex.evalm());
					unsigned int refilled_size=std::min((unsigned)3,reduced_mat.rows()+zero_count);
					std::vector<GiNaC::ex> refilled_entries(refilled_size*refilled_size,0);
					unsigned ii=0;
					for (unsigned int i = 0; i < ma.rows(); i++)
					{
						if (zero_cols[i])	continue;
						unsigned jj=0;
						for (unsigned int j = 0; j < ma.cols(); j++)
						{
							if (zero_cols[j]) continue;							
							refilled_entries[i*refilled_size+j] = reduced_mat(ii,jj);
							jj++;
						}
						ii++;
					}
					return GiNaC::matrix(refilled_size,refilled_size, GiNaC::lst(refilled_entries.begin(), refilled_entries.end()));				
				}
				
				if (_n<0) return ma.inverse(); // Inverse of the whole matrix
				else if (_n==0)
				{					
					_n=get_nontrivial_matrix_dimension(ma);										
					if (_n==0) throw_runtime_error("Matrix is empty and cannot be inverted");
				}
												
				if ((int)ma.cols() < _n) throw_runtime_error("Block size is larger than the matrix (colums)");
				if ((int)ma.rows() < _n) throw_runtime_error("Block size is larger than the matrix (rows)");
				std::vector<GiNaC::ex> entries;
				if (_n==1) { entries.push_back(1/ma(0,0));}
				else if (_n==2) {
					GiNaC::ex det=ma(0,0)*ma(1,1)-ma(0,1)*ma(1,0);
					if (flag & 1) det=subexpression(det);
					entries.push_back(ma(1,1)/det);
					entries.push_back(-ma(0,1)/det);
					entries.push_back(-ma(1,0)/det);
					entries.push_back(ma(0,0)/det);
				}
				else if (_n==3) {
					GiNaC::ex det=ma(0,0)*(ma(1,1)*ma(2,2)-ma(1,2)*ma(2,1))
						-ma(0,1)*(ma(1,0)*ma(2,2)-ma(1,2)*ma(2,0))
						+ma(0,2)*(ma(1,0)*ma(2,1)-ma(1,1)*ma(2,0));
					if (flag & 1) det=subexpression(det);
					entries.push_back((ma(1,1)*ma(2,2)-ma(1,2)*ma(2,1))/det);
					entries.push_back((ma(0,2)*ma(2,1)-ma(0,1)*ma(2,2))/det);
					entries.push_back((ma(0,1)*ma(1,2)-ma(0,2)*ma(1,1))/det);
					entries.push_back((ma(1,2)*ma(2,0)-ma(1,0)*ma(2,2))/det);
					entries.push_back((ma(0,0)*ma(2,2)-ma(0,2)*ma(2,0))/det);
					entries.push_back((ma(0,2)*ma(1,0)-ma(0,0)*ma(1,2))/det);
					entries.push_back((ma(1,0)*ma(2,1)-ma(1,1)*ma(2,0))/det);
					entries.push_back((ma(0,1)*ma(2,0)-ma(0,0)*ma(2,1))/det);
					entries.push_back((ma(0,0)*ma(1,1)-ma(0,1)*ma(1,0))/det);					
				}
				
				if ((flag & 2)==0)
				{
				  GiNaC::lst entries_lst(GiNaC::lst(entries.begin(), entries.end()));
				  return GiNaC::matrix(_n, _n, entries_lst);				
				}
				else
				{
					//Return a 3x3 matrix with zero filling
					std::vector<GiNaC::ex> entries3x3(9,0);
					for ( int i = 0; i < _n; i++)
					{
						for ( int j = 0; j < _n; j++)
						{
						  entries3x3[3*i+j] = entries[_n*i+j];
						}
					}
					// TODO: Diag to 1 ?
					GiNaC::lst entries_lst(GiNaC::lst(entries3x3.begin(), entries3x3.end()));
					return GiNaC::matrix(3, 3, entries_lst);				
				}
			}
			throw_runtime_error("inverse_matrix cannot be applied on a non-matrix/vector object");
		}

		REGISTER_FUNCTION(inverse_matrix, eval_func(inverse_matrix_eval).set_return_type(GiNaC::return_types::noncommutative))


		////////////////
		

		// eval_func for subexpression(): a subexpression() call marks its argument to be factored out and computed once as
		// a named local variable in generated C code rather than being inlined at every use site. Trivial wrapped values
		// (plain numbers, or an already-wrapped subexpression) are simplified away immediately; if the argument turns out
		// to be a matrix, the wrapping is pushed down to apply per-entry instead (a matrix itself cannot be a single C
		// subexpression).
		static ex subexpression_eval(const ex &wrapped)
		{
			if (GiNaC::is_a<GiNaC::constant>(wrapped) || GiNaC::is_a<GiNaC::numeric>(wrapped))
				return wrapped; // TODO: Simplify something like 3/4*Pi
			else if (is_ex_the_function(wrapped, subexpression))
				return wrapped; // Simplify these
			else
			{
				// evalm() is only used to find out whether the argument is (or evaluates to) a matrix - the scalar
				// branch below re-wraps the original expression. evalm() rebuilds the entire tree, which expands the
				// shared subtrees of a DAG into separate copies, so calling it on every nested subexpression() blows
				// up exponentially. Everything that can produce a matrix here (matrix literals, grad, unitvect,
				// inverse_matrix, ...) reports a noncommutative return type, so a commutative argument can skip it.
				GiNaC::ex evm = (wrapped.return_type() == GiNaC::return_types::commutative ? wrapped : wrapped.evalm());
				if (GiNaC::is_a<GiNaC::matrix>(evm))
				{
					GiNaC::matrix inp = GiNaC::ex_to<GiNaC::matrix>(evm);
					GiNaC::matrix res(inp.rows(), inp.cols());
					for (unsigned int r = 0; r < inp.rows(); r++)
					{
						for (unsigned int c = 0; c < inp.cols(); c++)
						{
							res(r, c) = 0 + subexpression(inp(r, c));
						}
					}
					return 0 + res;
				}
				return subexpression(wrapped).hold();
			}
		}

		static ex subexpression_evalf(const ex &wrapped)
		{

			if (GiNaC::is_a<GiNaC::constant>(wrapped) || GiNaC::is_a<GiNaC::numeric>(wrapped))
				return wrapped.evalf(); // TODO: Simplify something like 3/4*Pi
			else if (is_ex_the_function(wrapped, subexpression))
				return wrapped.evalf(); // Simplify these
			else
				return subexpression(wrapped).hold();
		}

		// Whether the expression a subexpression() wraps is provably real, memoised.
		//
		// This is what stops the azimuthal real/imaginary split from multiplying products out. The split
		// (SubExpressionsToRealAndImag below) rewrites each complex marker into
		// subexpression(real_part(m)) + I*subexpression(imag_part(m)), so its markers are real BY
		// CONSTRUCTION - but GiNaC could not see that, because a function without a real_part_func falls
		// back to basic::real_part, i.e. real_part_function(marker).hold(). mul::find_real_imag then
		// treats every already-split factor as fully complex and finishes with rp.expand()/ip.expand(),
		// which turns a product of n split factors into 2*4^(n-1) terms inside the next marker's
		// argument. Measured: n=7 -> 8192 terms, n=8 -> 32768, and the evaporating droplet's
		// mass-transfer residual reached 14806, on which the unit analysis did not return within
		// sixteen minutes.
		//
		// Answering "is it real" makes that product 2^(n-1) terms instead: each factor's real and
		// imaginary parts become single markers rather than held real_part()/imag_part() pairs. GiNaC's
		// own real_part_function already reports imag_part == 0, so the property propagates up the
		// nesting by induction and every level of the split stays short.
		//
		// The memo is not optional: the question is answered per marker, the answer is computed by
		// asking the same question of every nested marker, and the argument is a DAG - so without it the
		// query is exponential in the nesting depth, which is the defect this is fixing.
		// PYOOMPH_DISABLE_REIM_FOLD=1 restores the old, unknowing behaviour and is the A/B lever.
		static const bool __reim_fold_on = getenv("PYOOMPH_DISABLE_REIM_FOLD") == NULL;

		static bool subexpression_wrapped_is_real(const ex &wrapped)
		{
			static thread_local std::unordered_map<unsigned, std::vector<std::pair<GiNaC::ex, bool>>> memo;
			const unsigned h = wrapped.gethash();
			{
				auto it = memo.find(h);
				if (it != memo.end())
					for (auto &e : it->second)
						if (e.first.is_equal(wrapped))
							return e.second;
			}
			// May recurse into this function for nested markers; the table is looked up again afterwards
			// because that recursion can have rehashed it.
			const bool res = wrapped.imag_part().is_zero();
			memo[h].push_back(std::make_pair(wrapped, res));
			return res;
		}

		static ex subexpression_real_part(const ex &wrapped)
		{
			if (__reim_fold_on && subexpression_wrapped_is_real(wrapped))
				return subexpression(wrapped);
			return GiNaC::real_part_function(subexpression(wrapped)).hold();
		}

		static ex subexpression_imag_part(const ex &wrapped)
		{
			if (__reim_fold_on && subexpression_wrapped_is_real(wrapped))
				return 0;
			return GiNaC::imag_part_function(subexpression(wrapped)).hold();
		}

		// GiNaC's generic (implicit) derivative_func is disabled -- differentiating a subexpression() must always go through
		// expl_derivative_func below (which recurses via wrapped.diff() and re-wraps the result), never via GiNaC's default chain-rule machinery
		static ex subexpression_deriv(const ex &, unsigned)
		{
			throw_runtime_error("Cannot derive a subexpression");
		}

		// Memo table of SubexpressionDerivativeCacheScope (expressions.hpp), which is where the reasoning
		// about its lifetime lives. Hash bucket confirmed by is_equal, the same idiom as
		// ReplaceFieldsToNonDimFields; keyed on the pair (wrapped argument, differentiation symbol),
		// since one pass differentiates by several symbols and markers of different codes hash alike.
		struct SubexpressionDerivCache
		{
			struct Entry
			{
				GiNaC::ex wrapped, wrto, value;
			};
			std::unordered_map<unsigned, std::vector<Entry>> memo;
		};
		static thread_local SubexpressionDerivCache *__subexpr_deriv_cache = NULL;

		static ex subexpression_expl_deriv(const ex &wrapped, const symbol &deriv_arg)
		{
			if (!__subexpr_deriv_cache)
				return subexpression(wrapped.diff(deriv_arg));
			const unsigned h = wrapped.gethash();
			auto &bucket = __subexpr_deriv_cache->memo[h];
			for (auto &e : bucket)
				if (e.wrapped.is_equal(wrapped) && e.wrto.is_equal(deriv_arg))
					return e.value;
			ex res = subexpression(wrapped.diff(deriv_arg));
			// Re-fetch: the recursive diff above can have inserted into the same table.
			__subexpr_deriv_cache->memo[h].push_back(SubexpressionDerivCache::Entry{wrapped, deriv_arg, res});
			return res;
		}

		// A held subexpression() is always scalar: subexpression_eval above pushes a matrix argument down
		// into its entries and only ever holds the scalar branch. Declaring that statically stops
		// GiNaC::function::return_type() from walking the first-operand chain (through every mul factor and
		// every nested marker) to rediscover it on each query - and subexpression_eval itself asks exactly
		// that question of its argument. The dynamic answer is already commutative, so the canonical
		// ordering of products is unchanged.
		REGISTER_FUNCTION(subexpression, eval_func(subexpression_eval).evalf_func(subexpression_evalf).derivative_func(subexpression_deriv).expl_derivative_func(subexpression_expl_deriv).real_part_func(subexpression_real_part).imag_part_func(subexpression_imag_part).set_return_type(GiNaC::return_types::commutative))

		SubexpressionDerivativeCacheScope::SubexpressionDerivativeCacheScope() : prev(__subexpr_deriv_cache)
		{
			__subexpr_deriv_cache = new SubexpressionDerivCache();
		}

		SubexpressionDerivativeCacheScope::~SubexpressionDerivativeCacheScope()
		{
			delete __subexpr_deriv_cache;
			__subexpr_deriv_cache = static_cast<SubexpressionDerivCache *>(prev);
		}

		////////////////

		// True if a real/imaginary-part split left something standing that GiNaC could not resolve, i.e. if the result
		// still contains a real_part()/imag_part() node. Those have no C counterpart, so such a result must not be used.
		static bool has_unresolved_part(const ex &e)
		{
			return GiNaC::has(e, GiNaC::real_part_function(GiNaC::wild())) || GiNaC::has(e, GiNaC::imag_part_function(GiNaC::wild()));
		}

		// eval_func for get_real_part(): numeric/constant arguments are evaluated directly via GiNaC::real_part; matrices are
		// handled entrywise. While the argument still contains unresolved pyoomph placeholders (need_to_hold), GiNaC's own
		// real_part() is applied instead, since it distributes automatically over +,-,*,/ and can be pushed arbitrarily deep
		// into the still-unexpanded tree. Once the argument is a fully resolved, concrete expression, get_real_part() is
		// deliberately kept held/unevaluated rather than calling GiNaC::real_part() on it, so that later stages (e.g. code
		// generation, or a custom callback's real_part() hook) can handle it specially instead of GiNaC's generic behaviour.
		static ex get_real_part_eval(const ex &wrapped)
		{
			if (GiNaC::is_a<GiNaC::constant>(wrapped) || GiNaC::is_a<GiNaC::numeric>(wrapped))
				return GiNaC::real_part(wrapped);
			else
			{
				GiNaC::ex evm = wrapped.evalm();
				if (GiNaC::is_a<GiNaC::matrix>(evm))
				{
					GiNaC::matrix inp = GiNaC::ex_to<GiNaC::matrix>(evm);
					GiNaC::matrix res(inp.rows(), inp.cols());
					for (unsigned int r = 0; r < inp.rows(); r++)
					{
						for (unsigned int c = 0; c < inp.cols(); c++)
						{
							res(r, c) = 0 + get_real_part(inp(r, c));
						}
					}
					return 0 + res;
				}
				else if (need_to_hold(wrapped))
				{
					if (pyoomph::pyoomph_verbose)
						std::cout << " GETTING REAL PART OF  " << wrapped << std::endl;
					return GiNaC::real_part(wrapped);
				}
				else
				{
					// GiNaC's real_part() also handles a fully resolved argument: it distributes over +,-,*,/ and
					// dispatches to each function's real_part_func, the hooks of the custom callbacks included. Take that
					// result whenever the split came out complete. Holding instead is only worth it while something
					// remains unresolved and a later stage may still do better, since a held get_real_part() can neither
					// be separated into units nor be printed as C - a residual containing one used to be rejected with
					// "The units of 1 term(s) cannot be separated from the rest at all".
					GiNaC::ex res = GiNaC::real_part(wrapped);
					if (has_unresolved_part(res))
						return get_real_part(wrapped).hold();
					return res;
				}
			}
		}

		static ex get_real_part_evalf(const ex &wrapped)
		{
			return get_real_part_eval(wrapped).evalf();
		}

		// Implicit derivative disabled, same reasoning as subexpression_deriv above; use expl_derivative_func instead
		static ex get_real_part_deriv(const ex &, unsigned)
		{
			throw_runtime_error("Cannot derive get_real_part");
		}

		static ex get_real_part_expl_deriv(const ex &wrapped, const symbol &deriv_arg)
		{
			return get_real_part(wrapped.diff(deriv_arg));
		}

		REGISTER_FUNCTION(get_real_part, eval_func(get_real_part_eval).evalf_func(get_real_part_evalf).derivative_func(get_real_part_deriv).expl_derivative_func(get_real_part_expl_deriv))

		////////////////

		// eval_func for get_imag_part(): mirrors get_real_part_eval above (same held-vs-eager rationale)
		static ex get_imag_part_eval(const ex &wrapped)
		{
			if (GiNaC::is_a<GiNaC::constant>(wrapped) || GiNaC::is_a<GiNaC::numeric>(wrapped))
				return GiNaC::imag_part(wrapped);
			else
			{
				GiNaC::ex evm = wrapped.evalm();
				if (GiNaC::is_a<GiNaC::matrix>(evm))
				{
					GiNaC::matrix inp = GiNaC::ex_to<GiNaC::matrix>(evm);
					GiNaC::matrix res(inp.rows(), inp.cols());
					for (unsigned int r = 0; r < inp.rows(); r++)
					{
						for (unsigned int c = 0; c < inp.cols(); c++)
						{
							res(r, c) = 0 + get_imag_part(inp(r, c));
						}
					}
					return 0 + res;
				}
				else if (need_to_hold(wrapped))
					return GiNaC::imag_part(wrapped);
				else
				{
					// Same as in get_real_part_eval above
					GiNaC::ex res = GiNaC::imag_part(wrapped);
					if (has_unresolved_part(res))
						return get_imag_part(wrapped).hold();
					return res;
				}
			}
		}

		static ex get_imag_part_evalf(const ex &wrapped)
		{
			return get_imag_part_eval(wrapped).evalf();
		}

		static ex get_imag_part_deriv(const ex &, unsigned)
		{
			throw_runtime_error("Cannot derive get_imag_part");
		}

		static ex get_imag_part_expl_deriv(const ex &wrapped, const symbol &deriv_arg)
		{
			return get_imag_part(wrapped.diff(deriv_arg));
		}

		REGISTER_FUNCTION(get_imag_part, eval_func(get_imag_part_eval).evalf_func(get_imag_part_evalf).derivative_func(get_imag_part_deriv).expl_derivative_func(get_imag_part_expl_deriv))


		////////////////

		// GiNaC map_function that walks an expression tree and, for every subexpression(x) leaf found, checks whether x has
		// a nonzero imaginary part; if so, replaces that single subexpression() by a pair
		// subexpression(real_part(x)) + I*subexpression(imag_part(x)), so that downstream real-only code generation can
		// handle the real and imaginary contributions as two separate named subexpressions.
		// The argument of a subexpression() is descended into exactly once and the result is reused: mapping it a second
		// time doubles the work per nesting level, and since rebuilding a subexpression() re-triggers subexpression_eval()
		// (which calls evalm() over the whole argument), nested subexpressions otherwise blow up exponentially. Results are
		// additionally memoised, so a subtree shared by several parents is only walked once.
		class SubExpressionsToRealAndImag : public GiNaC::map_function
		{
		protected:
			GiNaC::exmap cache;
		public:
			GiNaC::ex operator()(const GiNaC::ex & inp) override
			{
				// A number is never looked up in, nor entered into, the cache - and the lookup is the
				// dangerous half. GiNaC hashes and compares numbers by value, not by representation
				// (numeric::calchash: "3 and 3.0 share the same hashvalue"), so an exact -2 and an
				// inexact -2.0 are one and the same key here. Worse, ex::compare() *unifies* two ex's
				// it finds equal by rebinding one's pointer to the other's (ex.h, ex::share), so a
				// mere cache lookup of the exact -2 that is the exponent of a power rewrites that
				// power to X^(-2.0) IN PLACE, and the cache then hands back the inexact number too.
				// An inexact whole-number exponent is not cosmetic: power::real_part() takes its
				// integer-binomial branch only for exponent.info(integer), which an inexact -2.0 is
				// not, so it falls through to the polar form, which wraps the (dimensional, real) basis
				// into an abs() and an atan2(Im,Re) instead of keeping the plain power. Before the unit
				// analysis accepted atan2 arguments of a common unit, the evaporating droplet died in
				// add_residual with "the added residual contribution is not dimensionless" on exactly
				// this; now it is just a needless detour. Same reasoning as ReplaceFieldsToNonDimFields and
				// SubexpressionMasker, both of which already refuse to cache a number.
				if (GiNaC::is_a<GiNaC::numeric>(inp))
					return inp;
				GiNaC::exmap::const_iterator found = cache.find(inp);
				if (found != cache.end())
					return found->second;
				GiNaC::ex result;
				if (is_ex_the_function(inp, expressions::subexpression))
				{
					GiNaC::ex mapped_ex = inp.op(0).map(*this);
					if (GiNaC::is_zero(GiNaC::imag_part(mapped_ex)))
					{
						// Purely real: keep the subexpression() wrapping, but do not rebuild it when nothing changed
						result = (mapped_ex.is_equal(inp.op(0)) ? inp : pyoomph::expressions::subexpression(mapped_ex));
					}
					else
					{
						// mapped_ex is already fully processed, so the split pair must not be mapped again
						result = pyoomph::expressions::subexpression(GiNaC::real_part(mapped_ex)) + GiNaC::I * pyoomph::expressions::subexpression(GiNaC::imag_part(mapped_ex));
					}
				}
				else
				{
					result = inp.map(*this);
				}
				cache[inp] = result;
				return result;
			}
		};


		// eval_func for split_subexpressions_in_real_and_imaginary_parts(): applies SubExpressionsToRealAndImag once the argument no longer contains unresolved placeholders
		static ex split_subexpressions_in_real_and_imaginary_parts_eval(const ex &wrapped)
		{
			if (need_to_hold(wrapped))
				return split_subexpressions_in_real_and_imaginary_parts(wrapped).hold();
			else
			{
				SubExpressionsToRealAndImag repl;
				return repl(wrapped);
			}
		}


		REGISTER_FUNCTION(split_subexpressions_in_real_and_imaginary_parts, eval_func(split_subexpressions_in_real_and_imaginary_parts_eval))


		////////////////

		// eval_func for the deferred differentiation placeholder Diff(arg, wrto): stays held as long as either operand still
		// contains unresolved placeholders (fields must not be differentiated before they are expanded, since e.g. a field's
		// concrete shape-expansion form determines what its derivative actually looks like); once both are resolved, it
		// dispatches to expressions::diff()
		static ex Diff_eval(const ex &arg, const ex &wrto)
		{
			if (pyoomph::pyoomph_verbose)
				std::cout << "ENTERING DIFF " << arg << " wrtO " << wrto << std::endl;
			if (arg.is_zero() || GiNaC::is_a<GiNaC::numeric>(arg))
				return 0;

			if (need_to_hold(arg) || need_to_hold(wrto))
			{
				return Diff(arg, wrto).hold(); // Do not differentiate fields until required
			}
			else
			{
				if (pyoomph::pyoomph_verbose)
					std::cout << " DIFF NOT HOLD" << std::endl;
				return diff(arg, wrto);
			}
		}

		static ex Diff_expl_deriv(const ex &arg, const ex &wrto, const symbol &)
		{
			return Diff(arg, wrto).hold(); // TODO always best way?
		}

		REGISTER_FUNCTION(Diff, eval_func(Diff_eval).expl_derivative_func(Diff_expl_deriv).set_return_type(GiNaC::return_types::commutative))

		// The following placeholder functions (testfunction, dimtestfunction, scale, test_scale, field, eval_flag,
		// nondimfield, ...) are intentionally never evaluated here: their eval_func always just re-wraps the arguments and
		// .hold()s, since resolving "name" (using the accompanying GiNaCPlaceHolderResolveInfo in "resolve") into a concrete
		// expression requires the FiniteElementCode context and only happens in a later, explicit expansion pass (see
		// codegen.cpp), not through GiNaC's ordinary automatic evaluation.
		static ex testfunction_eval(const ex &name, const ex &resolve)
		{
			return testfunction(name, resolve).hold();
		}

		REGISTER_FUNCTION(testfunction, eval_func(testfunction_eval).set_return_type(GiNaC::return_types::commutative))

		static ex dimtestfunction_eval(const ex &name, const ex &resolve)
		{
			return dimtestfunction(name, resolve).hold();
		}

		REGISTER_FUNCTION(dimtestfunction, eval_func(dimtestfunction_eval).set_return_type(GiNaC::return_types::commutative))

		static ex scale_eval(const ex &name, const ex &resolve)
		{
			return scale(name, resolve).hold();
		}

		REGISTER_FUNCTION(scale, eval_func(scale_eval).set_return_type(GiNaC::return_types::commutative))

		static ex test_scale_eval(const ex &name, const ex &resolve)
		{
			return test_scale(name, resolve).hold();
		}

		REGISTER_FUNCTION(test_scale, eval_func(test_scale_eval).set_return_type(GiNaC::return_types::commutative))

		static ex field_eval(const ex &name, const ex &resolve)
		{
			return field(name, resolve).hold();
		}

		REGISTER_FUNCTION(field, eval_func(field_eval).set_return_type(GiNaC::return_types::commutative))

		static ex eval_flag_eval(const ex &name)
		{
			return eval_flag(name).hold();
		}

		REGISTER_FUNCTION(eval_flag, eval_func(eval_flag_eval).set_return_type(GiNaC::return_types::commutative))

		static ex nondimfield_eval(const ex &name, const ex &resolve)
		{
			return nondimfield(name, resolve).hold();
		}

		REGISTER_FUNCTION(nondimfield, eval_func(nondimfield_eval).set_return_type(GiNaC::return_types::commutative))

		static ex eval_in_domain_eval(const ex &expr, const ex &resolve)
		{
			return eval_in_domain(expr, resolve).hold();
		}

		REGISTER_FUNCTION(eval_in_domain, eval_func(eval_in_domain_eval).set_return_type(GiNaC::return_types::commutative))

		//****
		// GiNaC map_function replacing every GlobalParameterWrapper leaf by its current numeric value (recursively, via map())
		class ReplaceGlobalParamsByCurrentValues : public GiNaC::map_function
		{
		public:
			GiNaC::ex operator()(const GiNaC::ex &inp) override
			{
				if (GiNaC::is_a<GiNaC::GiNaCGlobalParameterWrapper>(inp))
				{
					GiNaC::GiNaCGlobalParameterWrapper se = GiNaC::ex_to<GiNaC::GiNaCGlobalParameterWrapper>(inp);
					auto &sp = se.get_struct();
					return sp.cme->value();
				}
				else
				{
					return inp.map(*this);
				}
			}
		};

		GiNaC::ex replace_global_params_by_current_values(const GiNaC::ex &in)
		{
			ReplaceGlobalParamsByCurrentValues repl;
			return repl(in);
		}

		// GiNaC map_function implementing eval_in_past(): rewrites every nodal shape expansion, time symbol, and (if
		// requested) ALE spatial-integral-measure symbol found in the expression to refer to an earlier point in the time
		// history. The requested "past point" can be a plain integer history index (is_int==true) or a fractional one
		// (e.g. 1.5), in which case the result is linearly interpolated between the two neighbouring integer history
		// indices via (1-frac_part)*value[index] + frac_part*value[index+1]. If partial_t_action is set and the visited
		// shape expansion carries a first-order time derivative (dt_order==1), the time-derivative is instead rewritten to
		// use a specific (BDF1/BDF2/Newmark2) discretization scheme, without moving it into the past at all.
		class EvaluateShapeExpansionsInPast : public GiNaC::map_function
		{
		protected:
			int index;
			bool is_int;
			double frac_part;
			int partial_t_action; // 0: No change, 1: change all partial_t schemes of first order to BDF1
			bool apply_on_integral_dx; // If true, also apply on the integral_dx symbols (for ALE)
			bool apply_on_others;      // If true, also on the normal, the element size and the Eulerian shape derivatives
		public:
			EvaluateShapeExpansionsInPast(int _index, int tstep_action,bool _apply_on_integral_dx,bool _apply_on_others=false) : index(_index), is_int(true), frac_part(0), partial_t_action(tstep_action), apply_on_integral_dx(_apply_on_integral_dx), apply_on_others(_apply_on_others)
			{
				if (index > 2)
				{
					throw_runtime_error("Cannot evaluate earlier in past than two steps");
				}
			}
			EvaluateShapeExpansionsInPast(double frac, int tstep_action,bool _apply_on_integral_dx,bool _apply_on_others=false) : index(std::floor(frac)), is_int(false), frac_part(frac - std::floor(frac)), partial_t_action(tstep_action), apply_on_integral_dx(_apply_on_integral_dx), apply_on_others(_apply_on_others)
			{
				if (index > 2 || (index > 1 && frac > 0))
				{
					throw_runtime_error("Cannot evaluate earlier in past than two steps");
				}
				if (frac < 1e-9)
				{
					frac_part = 0;
					is_int = true;
				}
				if (frac > 1 - 1e-9)
				{
					frac_part = 0;
					is_int = true;
					index++;
				}
			}
			GiNaC::ex operator()(const GiNaC::ex &inp) override
			{
				if (GiNaC::is_a<GiNaC::GiNaCShapeExpansion>(inp))
				{
					GiNaC::GiNaCShapeExpansion se = GiNaC::ex_to<GiNaC::GiNaCShapeExpansion>(inp);
					auto &sp = se.get_struct();
					ShapeExpansion sp_past = sp;
					if (partial_t_action && sp.dt_order)
					{
						// Change to BDF1, but do not evaluate in past
						if (sp.dt_order == 1)
						{
							if (partial_t_action == 1)
							{
								sp_past.dt_scheme = "BDF1";
							}
							else if (partial_t_action == 2)
							{
								sp_past.dt_scheme = "BDF2";
							}
							else if (partial_t_action == 3)
							{
								sp_past.dt_scheme = "Newmark2";
							}
							else
							{
								throw_runtime_error("Wrong argument for the partial_t_action");
							}
						}
						return GiNaC::GiNaCShapeExpansion(sp_past);
					}
					sp_past.time_history_index = index;
					// Only with apply_on_others does the EULERIAN shape derivative follow the mesh back in
					// time as well; on its own, evaluate_in_past moves the nodal values and nothing else.
					// The flag is set only where it can change anything: at history level 0 the geometry is
					// the current one anyway, and shapes other than the Eulerian derivative do not depend on
					// where the nodes are. Setting it more widely would be harmless numerically but would
					// split every affected interpolation into two identical C variables - and since
					// time_scheme() asks for apply_on_others at level 0 for the plain BDF schemes, that
					// would duplicate interpolations throughout ordinary residuals.
					bool geom_matters = apply_on_others && sp.basis->is_eulerian_deriv();
					sp_past.history_geometry = geom_matters && (index > 0);
					if (is_int)
					{
						return GiNaC::GiNaCShapeExpansion(sp_past);
					}
					else
					{
						ShapeExpansion sp_past1 = sp;
						sp_past1.time_history_index = index + 1;
						sp_past1.history_geometry = geom_matters && (index + 1 > 0);
						return (1 - frac_part) * GiNaC::GiNaCShapeExpansion(sp_past) + frac_part * GiNaC::GiNaCShapeExpansion(sp_past1);
					}
				}
				if (GiNaC::is_a<GiNaC::GiNaCTimeSymbol>(inp))
				{
					GiNaC::GiNaCTimeSymbol se = GiNaC::ex_to<GiNaC::GiNaCTimeSymbol>(inp);
					auto &sp = se.get_struct();
					TimeSymbol sp_past = sp;
					sp_past.index = index;
					if (is_int)
					{
						return GiNaC::GiNaCTimeSymbol(sp_past);
					}
					else
					{
						TimeSymbol sp_past1 = sp;
						sp_past1.index = index + 1;
						return (1 - frac_part) * GiNaC::GiNaCTimeSymbol(sp_past) + frac_part * GiNaC::GiNaCTimeSymbol(sp_past1);
					}
				}
				// TODO: Also dx for ALE
				else if (apply_on_integral_dx && GiNaC::is_a<GiNaC::GiNaCSpatialIntegralSymbol>(inp))
				{
					GiNaC::GiNaCSpatialIntegralSymbol se = GiNaC::ex_to<GiNaC::GiNaCSpatialIntegralSymbol>(inp);
					auto &sp = se.get_struct();
					SpatialIntegralSymbol sp_past = sp;
					if (sp.is_lagrangian()) return  inp.map(*this);; // Do not apply on Lagrangian integrals
					sp_past.history_step = index;
					if (is_int)
					{
						return GiNaC::GiNaCSpatialIntegralSymbol(sp_past);
					}
					else
					{
						SpatialIntegralSymbol sp_past1 = sp;
						sp_past1.history_step = index + 1;
						return (1 - frac_part) * GiNaC::GiNaCSpatialIntegralSymbol(sp_past) + frac_part * GiNaC::GiNaCSpatialIntegralSymbol(sp_past1);
					}
				}
				// The geometry itself also belongs to the configuration the mesh had back then: the normal,
				// the element size and (through the shape expansions above) the Eulerian shape derivatives.
				else if (apply_on_others && index > 0 && GiNaC::is_a<GiNaC::GiNaCNormalSymbol>(inp))
				{
					pyoomph::NormalSymbol sp_past = GiNaC::ex_to<GiNaC::GiNaCNormalSymbol>(inp).get_struct();
					if (is_int)
					{
						sp_past.history_step = index;
						return GiNaC::GiNaCNormalSymbol(sp_past);
					}
					else
					{
						pyoomph::NormalSymbol sp_past1 = sp_past;
						sp_past.history_step = index;
						sp_past1.history_step = index + 1;
						return (1 - frac_part) * GiNaC::GiNaCNormalSymbol(sp_past) + frac_part * GiNaC::GiNaCNormalSymbol(sp_past1);
					}
				}
				else if (apply_on_others && index > 0 && GiNaC::is_a<GiNaC::GiNaCElementSizeSymbol>(inp))
				{
					pyoomph::ElementSizeSymbol sp_past = GiNaC::ex_to<GiNaC::GiNaCElementSizeSymbol>(inp).get_struct();
					if (sp_past.is_lagrangian()) return inp.map(*this); // The Lagrangian size does not move
					if (is_int)
					{
						sp_past.history_step = index;
						return GiNaC::GiNaCElementSizeSymbol(sp_past);
					}
					else
					{
						pyoomph::ElementSizeSymbol sp_past1 = sp_past;
						sp_past.history_step = index;
						sp_past1.history_step = index + 1;
						return (1 - frac_part) * GiNaC::GiNaCElementSizeSymbol(sp_past) + frac_part * GiNaC::GiNaCElementSizeSymbol(sp_past1);
					}
				}
				else
				{
					return inp.map(*this);
				}
			}
		};

		// eval_func for eval_in_past(): validates the (all-numeric) arguments and dispatches to EvaluateShapeExpansionsInPast;
		// index==0 with tstep_action==0 is the identity (no-op) shortcut, a positive integer index uses the exact-history
		// constructor, and any other nonnegative value uses the fractional (interpolating) constructor; a negative index is rejected
		static ex eval_in_past_eval(const ex &expr, const ex &index, const ex &tstep_action, const ex &apply_on_integral_dx)
		{
			if (need_to_hold(expr))
				return eval_in_past(expr, index, tstep_action, apply_on_integral_dx).hold();

			if (!GiNaC::is_a<GiNaC::numeric>(index))
			{
				throw_runtime_error("Cannot use evaluate_in_past(expression,timeoffset,timestepper_action,apply_on_integral_dx) with a non-numeric timeoffset");
			}
			if (!GiNaC::is_a<GiNaC::numeric>(tstep_action))
			{
				throw_runtime_error("Cannot use evaluate_in_past(expression,timeoffset,timestepper_action,apply_on_integral_dx) with a non-numeric timestepper_action (0: nothing, 1: convert all to BDF1)");
			}
			if (!GiNaC::is_a<GiNaC::numeric>(apply_on_integral_dx))
			{
				throw_runtime_error("Cannot use evaluate_in_past(expression,timeoffset,timestepper_action,apply_on_integral_dx) with a non-numeric apply_on_integral_dx value");
			}
			GiNaC::numeric index_n = GiNaC::ex_to<GiNaC::numeric>(index);
			GiNaC::numeric index_ts = GiNaC::ex_to<GiNaC::numeric>(tstep_action);
			// The last argument is a bit field rather than a plain bool, so that a second kind of
			// "move this into the past as well" could be added without changing the arity of
			// eval_in_past (and hence every held expression already carrying it):
			//   bit 0 -> the integration measure dx,  bit 1 -> normal, element size, Eulerian shape derivatives
			int apply_flags = GiNaC::ex_to<GiNaC::numeric>(apply_on_integral_dx).to_int();
			bool apply_on_integral_dx_bool = (apply_flags & 1);
			bool apply_on_others_bool = (apply_flags & 2);
			if (index_n.is_zero() && index_ts.is_zero())
			{
				return expr;
			}
			else if (index_n.is_pos_integer())
			{
				EvaluateShapeExpansionsInPast in_past(index_n.to_int(), index_ts.to_int(),apply_on_integral_dx_bool,apply_on_others_bool);
				return in_past(expr);
			}
			else if (!index_n.is_negative())
			{
				EvaluateShapeExpansionsInPast in_past(index_n.to_double(), index_ts.to_int(),apply_on_integral_dx_bool,apply_on_others_bool);
				return in_past(expr);
			}
			else
			{
				throw_runtime_error("Cannot use evaluate_in_past(expression,timeoffet,timestepper_action) with a non positive  timeoffset");
			}
		}

		REGISTER_FUNCTION(eval_in_past, eval_func(eval_in_past_eval).set_return_type(GiNaC::return_types::commutative))
		//****

		// GiNaC map_function implementing eval_at_expansion_mode(): rewrites every shape expansion, normal-vector symbol, and
		// spatial-integral-measure symbol in the expression to be evaluated at a specific expansion mode index (e.g. one
		// particular Fourier/azimuthal mode number), leaving already-matching leaves untouched
		class EvaluateShapeExpansionsAtExpansionMode : public GiNaC::map_function
		{
		protected:
			int index;

		public:
			EvaluateShapeExpansionsAtExpansionMode(int _index) : index(_index) {}
			GiNaC::ex operator()(const GiNaC::ex &inp) override
			{
				if (GiNaC::is_a<GiNaC::GiNaCShapeExpansion>(inp))
				{
					GiNaC::GiNaCShapeExpansion se = GiNaC::ex_to<GiNaC::GiNaCShapeExpansion>(inp);
					ShapeExpansion sp = se.get_struct();
					if (sp.expansion_mode == index)
						return inp;
					else
					{
						sp.expansion_mode = index;
						return GiNaC::GiNaCShapeExpansion(sp);
					}
				}
				if (GiNaC::is_a<GiNaC::GiNaCNormalSymbol>(inp))
				{
					GiNaC::GiNaCNormalSymbol se = GiNaC::ex_to<GiNaC::GiNaCNormalSymbol>(inp);
					NormalSymbol sp = se.get_struct();
					if (sp.expansion_mode == index) //  || sp.is_eigenexpansion
						return inp;
					else
					{
						sp.expansion_mode = index;
						return GiNaC::GiNaCNormalSymbol(sp);
					}
				}
				// The element size is a pure function of the nodal positions, so it has a first-order
				// perturbation like any other geometric quantity. Tagging it makes that dh part of the
				// m!=0 Jacobian (the exact derivative of the discrete residual, which bifurcation
				// tracking needs); leaving it untagged freezes it, and with it tau, at the base state -
				// the usual "frozen coefficient" reading, and arguably the more meaningful one, since h
				// is a Cartesian mesh metric whose azimuthal extent is not represented at all.
				if (pyoomph::expand_element_size_in_expansion_modes && GiNaC::is_a<GiNaC::GiNaCElementSizeSymbol>(inp))
				{
					GiNaC::GiNaCElementSizeSymbol se = GiNaC::ex_to<GiNaC::GiNaCElementSizeSymbol>(inp);
					ElementSizeSymbol sp = se.get_struct();
					if (sp.expansion_mode == index)
						return inp;
					sp.expansion_mode = index;
					return GiNaC::GiNaCElementSizeSymbol(sp);
				}
				if (GiNaC::is_a<GiNaC::GiNaCSpatialIntegralSymbol>(inp))
				{
					GiNaC::GiNaCSpatialIntegralSymbol se = GiNaC::ex_to<GiNaC::GiNaCSpatialIntegralSymbol>(inp);
					SpatialIntegralSymbol sp = se.get_struct();
					if (sp.expansion_mode == index) //  || sp.is_eigenexpansion
						return inp;
					else
					{
						sp.expansion_mode = index;
						return GiNaC::GiNaCSpatialIntegralSymbol(sp);
					}
				}
				else
				{
					return inp.map(*this);
				}
			}
		};

		// eval_func for eval_at_expansion_mode(): index==0 is a no-op shortcut, otherwise dispatches to EvaluateShapeExpansionsAtExpansionMode
		static ex eval_at_expansion_mode_eval(const ex &expr, const ex &index)
		{
			if (need_to_hold(expr))
				return eval_at_expansion_mode(expr, index).hold();

			if (!GiNaC::is_a<GiNaC::numeric>(index))
			{
				throw_runtime_error("Cannot use eval_at_expansion_mode(expression,index) with a non-numeric index");
			}
			GiNaC::numeric index_n = GiNaC::ex_to<GiNaC::numeric>(index);
			if (index_n.is_zero())
			{
				return expr;
			}
			else
			{
				EvaluateShapeExpansionsAtExpansionMode at_mode(index_n.to_int());
				return at_mode(expr);
			}
		}

		REGISTER_FUNCTION(eval_at_expansion_mode, eval_func(eval_at_expansion_mode_eval).set_return_type(GiNaC::return_types::commutative))
		//****

		// eval_func for symbol_subs(): substitutes "what"->"by_what" (or, if both are lists of equal length, each
		// corresponding pair) within "expr" via GiNaC's own subs(); this is a deferred variant of plain .subs() usable
		// while the surrounding expression may still contain unresolved placeholders
		static ex symbol_subs_eval(const ex &expr, const ex &what, const ex &by_what)
		{
			if (need_to_hold(expr))
				return symbol_subs(expr, what, by_what).hold();
			GiNaC::exmap mapping;
			if (GiNaC::is_a<GiNaC::lst>(what))
			{
				if (!GiNaC::is_a<GiNaC::lst>(by_what))
				{
					throw_runtime_error("symbol_subst got a list as sources, but not a list as destinations");
				}
				if (what.nops() != by_what.nops())
				{
					throw_runtime_error("symbol_subst got a lists of different sizes");
				}
				for (unsigned int i = 0; i < what.nops(); i++)
					mapping[what[i]] = by_what[i];
			}
			else if (GiNaC::is_a<GiNaC::lst>(by_what))
			{
				throw_runtime_error("symbol_subst got a list as destinations, but not a list as sources");
			}
			else
			{
				mapping[what] = by_what;
			}
			return expr.subs(mapping);
		}
		REGISTER_FUNCTION(symbol_subs, eval_func(symbol_subs_eval).set_return_type(GiNaC::return_types::commutative))

		// GiNaC map_function implementing remove_mode_from_jacobian_or_hessian(): for every shape expansion / normal /
		// spatial-integral symbol belonging to the given expansion mode "index", marks it as excluded from the Jacobian
		// and/or Hessian assembly (flag: 0=both, 1=Jacobian only, 2=Hessian only) by setting its no_jacobian/no_hessian
		// flags; leaves belonging to other modes are left untouched. Used in mode-coupling analyses to prevent a given
		// mode's contribution from linearizing against itself in ways that would be double-counted elsewhere.
		class DeactivateJacobianOfExpansionMode : public GiNaC::map_function
		{
		protected:
			int index, flag;

		public:
			DeactivateJacobianOfExpansionMode(int _index, int _flag) : index(_index), flag(_flag) {}
			GiNaC::ex operator()(const GiNaC::ex &inp) override
			{
				if (GiNaC::is_a<GiNaC::GiNaCShapeExpansion>(inp))
				{
					GiNaC::GiNaCShapeExpansion se = GiNaC::ex_to<GiNaC::GiNaCShapeExpansion>(inp);
					ShapeExpansion sp = se.get_struct();
					if (sp.expansion_mode != index)
						return inp;
					else
					{
						if (flag == 0 || flag == 1)
							sp.no_jacobian = true;
						if (flag == 0 || flag == 2)
							sp.no_hessian = true;
						return GiNaC::GiNaCShapeExpansion(sp);
					}
				}
				else if (GiNaC::is_a<GiNaC::GiNaCNormalSymbol>(inp))
				{
					GiNaC::GiNaCNormalSymbol se = GiNaC::ex_to<GiNaC::GiNaCNormalSymbol>(inp);
					NormalSymbol sp = se.get_struct();
					if (sp.expansion_mode != index)
						return inp;
					else
					{
						if (flag == 0 || flag == 1)
							sp.no_jacobian = true;
						if (flag == 0 || flag == 2)
							sp.no_hessian = true;
						return GiNaC::GiNaCNormalSymbol(sp);
					}
				}
				else if (GiNaC::is_a<GiNaC::GiNaCSpatialIntegralSymbol>(inp))
				{
					GiNaC::GiNaCSpatialIntegralSymbol se = GiNaC::ex_to<GiNaC::GiNaCSpatialIntegralSymbol>(inp);
					SpatialIntegralSymbol sp = se.get_struct();
					if (sp.expansion_mode != index)
						return inp;
					else
					{
						if (flag == 0 || flag == 1)
							sp.no_jacobian = true;
						if (flag == 0 || flag == 2)
							sp.no_hessian = true;
						return GiNaC::GiNaCSpatialIntegralSymbol(sp);
					}
				}

				else
				{
					return inp.map(*this);
				}
			}
		};

		static ex remove_mode_from_jacobian_or_hessian_eval(const ex &expr, const ex &which, const ex &flag)
		{
			if (need_to_hold(expr))
				return remove_mode_from_jacobian_or_hessian(expr, which, flag).hold();

			if (!GiNaC::is_a<GiNaC::numeric>(which) || !GiNaC::is_a<GiNaC::numeric>(flag))
			{
				throw_runtime_error("Cannot use eval_at_expansion_mode(expression,index,flag) with a non-numeric index or flag");
			}
			GiNaC::numeric index_n = GiNaC::ex_to<GiNaC::numeric>(which);
			GiNaC::numeric flag_n = GiNaC::ex_to<GiNaC::numeric>(flag); // flag 0: remove from jacobian and hessian, 1: only remove jacobian, 2: only remove hessian
			DeactivateJacobianOfExpansionMode set_mode_jacobian_zero(index_n.to_int(), flag_n.to_int());
			return set_mode_jacobian_zero(expr);
		}
		REGISTER_FUNCTION(remove_mode_from_jacobian_or_hessian, eval_func(remove_mode_from_jacobian_or_hessian_eval).set_return_type(GiNaC::return_types::commutative))

		//****

		// time_stepper_weight() is never resolved symbolically -- it always stays held; only its print_func (used for C code
		// generation) actually produces a concrete value, by looking up the discretization scheme's precomputed weight
		// array (shapeinfo->timestepper_weights_dt_<scheme>) at the given history index. Only first-order (order==1) time
		// derivatives are currently supported.
		static ex time_stepper_weight_eval(const ex &order, const ex &index, const ex &scheme)
		{
			return time_stepper_weight(order, index, scheme).hold();
		}

		static void time_stepper_weight_eval_csrc_float(const ex &order, const ex &index, const ex &scheme, const print_context &c)
		{
			int iorder = GiNaC::ex_to<GiNaC::numeric>(order).to_double();
			int iindex = GiNaC::ex_to<GiNaC::numeric>(index).to_double();
			std::ostringstream oss;
			oss << scheme;
			std::string scheme_str = oss.str();
			if (scheme_str != "BDF1" && scheme_str != "BDF2" && scheme_str != "Newmark2" && scheme_str != "BDF2_degr" && scheme_str != "Newmark2_degr" )
			{
				throw_runtime_error("Strange time scheme");
			}
			if (iorder == 1)
			{
				c.s << "shapeinfo->timestepper_weights_dt_" + scheme_str + "[" << iindex << "]";
			}
			else
			{
				throw_runtime_error("Strange order in time stepper"); // TODO: Second order and symbol (0,0) for dt
			}
		}

		// A time-stepping weight is a real number by construction, but since the function always stays held
		// GiNaC cannot see that: without the hooks below it treats it as potentially complex and leaves
		// real_part()/imag_part() of it standing. That is fatal for the normal-mode (azimuthal/Cartesian-k)
		// analysis, which splits the residual into real and imaginary parts: the generated C then calls
		// imag_part(shapeinfo->timestepper_weights_dt_BDF2[0]), which does not exist and the JIT module
		// fails to link. It is reached by every time_derivative_of_integral(), i.e. by every add_dweak_dt().
		static ex time_stepper_weight_real_part(const ex &order, const ex &index, const ex &scheme)
		{
			return time_stepper_weight(order, index, scheme).hold();
		}

		static ex time_stepper_weight_imag_part(const ex &, const ex &, const ex &)
		{
			return 0;
		}

		// Same statement once more, in the form the rest of the codebase uses to declare a quantity real
		// (see pyginacstruct::conjugate).
		static ex time_stepper_weight_conjugate(const ex &order, const ex &index, const ex &scheme)
		{
			return time_stepper_weight(order, index, scheme).hold();
		}

		REGISTER_FUNCTION(time_stepper_weight, eval_func(time_stepper_weight_eval)
												   .print_func<print_csrc_float>(time_stepper_weight_eval_csrc_float)
												   .print_func<print_csrc_double>(time_stepper_weight_eval_csrc_float)
												   .real_part_func(time_stepper_weight_real_part)
												   .imag_part_func(time_stepper_weight_imag_part)
												   .conjugate_func(time_stepper_weight_conjugate)
												   .set_return_type(GiNaC::return_types::commutative))

		// heaviside(): the Heaviside step function. Numeric arguments are evaluated directly (with heaviside(0)=1/2, the
		// usual convention); non-numeric arguments stay held and get printed as a call to the C helper "step()".
		// Differentiates to 0 everywhere (see heaviside_expl_derivative below): the delta-function contribution at the
		// discontinuity is deliberately not produced, since it is not representable/useful in the generated residual code.
		static ex heaviside_eval(const ex &arg)
		{
			if (GiNaC::is_a<GiNaC::numeric>(arg))
			{
				double argd = GiNaC::ex_to<GiNaC::numeric>(arg).to_double();
				//  std::cout << "HEAVISIDE " << arg << "  " << argd << std::endl;
				if (argd > 0)
					return 1;
				else if (argd < 0)
					return 0;
				else
					return GiNaC::numeric(1, 2);
			}
			else
				return heaviside(arg).hold();
		}
		
		static ex heaviside_evalf(const ex &arg)
		{
			if (GiNaC::is_a<GiNaC::numeric>(arg))
			{
				double argd = GiNaC::ex_to<GiNaC::numeric>(arg).to_double();
				//  std::cout << "HEAVISIDE " << arg << "  " << argd << std::endl;
				if (argd > 0)
					return 1;
				else if (argd < 0)
					return 0;
				else
					return GiNaC::numeric(1, 2);
			}
			else
				return heaviside(arg).hold();
		}

		static ex heaviside_real_part(const ex &arg)
		{
			return heaviside(arg).hold();
		}

		static ex heaviside_imag_part(const ex &)
		{
			return 0;
		}

		static void heaviside_csrc_float(const ex &arg, const print_context &c)
		{
			c.s << "step(";
			arg.print(c);
			c.s << ")";
		}

		static ex heaviside_expl_derivative(const ex &, const symbol &)
		{
			//	 return arg.diff(deriv_arg)*heaviside(arg);
			return 0;
		}

		REGISTER_FUNCTION(heaviside, eval_func(heaviside_eval).evalf_func(heaviside_evalf)
										 .print_func<print_csrc_float>(heaviside_csrc_float)
										 .print_func<print_csrc_double>(heaviside_csrc_float)
										 .expl_derivative_func(heaviside_expl_derivative)
										 .set_return_type(GiNaC::return_types::commutative)
										 .real_part_func(heaviside_real_part)
										 .imag_part_func(heaviside_imag_part))

		// absolute(): |arg|, printed as C "fabs()"; differentiates via the standard |f|' = f'*signum(f) rule (see
		// absolute_expl_derivative), unlike GiNaC's built-in abs which has no derivative
		static ex absolute_eval(const ex &arg)
		{
			if (GiNaC::is_a<GiNaC::numeric>(arg))
			{
				double darg = GiNaC::ex_to<GiNaC::numeric>(arg).to_double();
				if (darg > 0)
					return arg;
				else if (darg < 0)
					return -arg;
				else
					return 0;
			}
			else
				return absolute(arg).hold();
		}

		static void absolute_csrc_float(const ex &arg, const print_context &c)
		{
			c.s << "fabs(";
			arg.print(c);
			c.s << ")";
		}

		static ex absolute_expl_derivative(const ex &arg, const symbol &deriv_arg)
		{
			return arg.diff(deriv_arg) * signum(arg);
		}

		// |x| is real and non-negative whatever x is, and GiNaC has to be told so explicitly: without
		// an info_func it treats absolute() as an arbitrary function of unknown reality. That matters
		// for the azimuthal/normal-mode expansion, which separates real and imaginary parts:
		// power::real_part() only leaves a fractional power alone when its basis reports
		// info_flags::nonnegative, and otherwise rewrites it into polar form,
		// |X|^p*(cos+I*sin)(p*atan2(Im,Re)). The generated element then referenced real_part/imag_part
		// as if they were C functions and failed to load with "undefined symbol: imag_part".
		// GiNaC's own abs does exactly this (abs_info in inifcns.cpp).
		static bool absolute_info(const ex &arg, unsigned inf)
		{
			switch (inf)
			{
			case info_flags::real:
			case info_flags::nonnegative:
				return true;
			case info_flags::positive:
				return arg.info(info_flags::positive) || arg.info(info_flags::negative);
			default:
				return false;
			}
		}

		static ex absolute_real_part(const ex &arg) { return absolute(arg); }
		static ex absolute_imag_part(const ex &arg) { return 0; }
		static ex absolute_conjugate(const ex &arg) { return absolute(arg); }

		REGISTER_FUNCTION(absolute, eval_func(absolute_eval)
										.print_func<print_csrc_float>(absolute_csrc_float)
										.print_func<print_csrc_double>(absolute_csrc_float)
										.expl_derivative_func(absolute_expl_derivative)
										.info_func(absolute_info)
										.real_part_func(absolute_real_part)
										.imag_part_func(absolute_imag_part)
										.conjugate_func(absolute_conjugate)
										.set_return_type(GiNaC::return_types::commutative))

		// signum(): sign of arg (returns 0 at exactly arg==0), printed as C "signum()"; deliberately differentiates to 0
		// everywhere rather than modeling the delta-function singularity at 0 (see signum_expl_derivative)
		static ex signum_eval(const ex &arg)
		{
			if (GiNaC::is_a<GiNaC::numeric>(arg))
			{
				double argv = GiNaC::ex_to<GiNaC::numeric>(arg).to_double();
				if (argv > 0)
					return 1;
				else if (argv < 0)
					return -1;
				else
					return 0;
			}
			else
				return signum(arg).hold();
		}

		static void signum_csrc_float(const ex &arg, const print_context &c)
		{
			c.s << "signum(";
			arg.print(c);
			c.s << ")";
		}

		static ex signum_expl_derivative(const ex &, const symbol &)
		{
			return 0; // TODO: Singularity, but this does not really matter here
		}

		// Real-valued for the real arguments it is meant for, and GiNaC has to be told, for the same
		// reason as absolute() above: signum() reaches the azimuthal real/imaginary separation through
		// d|x| = signum(x) dx, and an unevaluated imag_part(signum(...)) is emitted as a call to a
		// C function that does not exist.
		static bool signum_info(const ex &, unsigned inf)
		{
			return inf == info_flags::real;
		}

		static ex signum_real_part(const ex &arg) { return signum(arg); }
		static ex signum_imag_part(const ex &) { return 0; }
		static ex signum_conjugate(const ex &arg) { return signum(arg); }

		REGISTER_FUNCTION(signum, eval_func(signum_eval)
									  .print_func<print_csrc_float>(signum_csrc_float)
									  .print_func<print_csrc_double>(signum_csrc_float)
									  .expl_derivative_func(signum_expl_derivative)
									  .info_func(signum_info)
									  .real_part_func(signum_real_part)
									  .imag_part_func(signum_imag_part)
									  .conjugate_func(signum_conjugate)
									  .set_return_type(GiNaC::return_types::commutative))

		// minimum()/maximum(): min/max of two arguments, evaluated directly when both are numeric, else held
		static ex minimum_eval(const ex &a, const ex &b)
		{
			if (GiNaC::is_a<GiNaC::numeric>(a) && GiNaC::is_a<GiNaC::numeric>(b))
			{
				GiNaC::numeric A = GiNaC::ex_to<GiNaC::numeric>(a);
				GiNaC::numeric B = GiNaC::ex_to<GiNaC::numeric>(b);
				if (A <= B)
					return A;
				else
					return B;
			}
			return minimum(a, b).hold();
		}

		static ex minimum_evalf(const ex &a, const ex &b)
		{
			if (GiNaC::is_a<GiNaC::numeric>(a) && GiNaC::is_a<GiNaC::numeric>(b))
			{
				GiNaC::numeric A = GiNaC::ex_to<GiNaC::numeric>(a);
				GiNaC::numeric B = GiNaC::ex_to<GiNaC::numeric>(b);
				if (A <= B)
					return A;
				else
					return B;
			}
			return minimum(a, b).hold();
		}


		static ex minimum_real_part(const ex &arg1,const ex &arg2)
		{
			return minimum(arg1,arg2).hold();
		}

		static ex minimum_imag_part(const ex &,const ex &)
		{
			return 0;
		}

		static void minimum_csrc_float(const ex &a, const ex &b, const print_context &c)
		{
			c.s << "fmin(";
			a.print(c);
			c.s << ", ";
			b.print(c);
			c.s << ")";
		}

		static ex minimum_expl_derivative(const ex &a, const ex &b, const symbol &deriv_arg)
		{
			return a.diff(deriv_arg) * heaviside(b - a) + b.diff(deriv_arg) * heaviside(a - b);
		}

		REGISTER_FUNCTION(minimum, eval_func(minimum_eval)
									   .print_func<print_csrc_float>(minimum_csrc_float)
									   .print_func<print_csrc_double>(minimum_csrc_float)
									   .expl_derivative_func(minimum_expl_derivative)
									   .real_part_func(minimum_real_part).imag_part_func(minimum_imag_part)
									   .evalf_func(minimum_evalf)
									   .set_return_type(GiNaC::return_types::commutative))

		static ex maximum_evalf(const ex &a, const ex &b)
		{
			if (GiNaC::is_a<GiNaC::numeric>(a) && GiNaC::is_a<GiNaC::numeric>(b))
			{
				GiNaC::numeric A = GiNaC::ex_to<GiNaC::numeric>(a);
				GiNaC::numeric B = GiNaC::ex_to<GiNaC::numeric>(b);
				if (A <= B)
					return B;
				else
					return A;
			}
			return maximum(a, b).hold();
		}

		static ex maximum_eval(const ex &a, const ex &b)
		{
			if (GiNaC::is_a<GiNaC::numeric>(a) && GiNaC::is_a<GiNaC::numeric>(b))
			{
				GiNaC::numeric A = GiNaC::ex_to<GiNaC::numeric>(a);
				GiNaC::numeric B = GiNaC::ex_to<GiNaC::numeric>(b);
				if (A <= B)
					return B;
				else
					return A;
			}
			return maximum(a, b).hold();
		}

		static void maximum_csrc_float(const ex &a, const ex &b, const print_context &c)
		{
			c.s << "fmax(";
			a.print(c);
			c.s << ", ";
			b.print(c);
			c.s << ")";
		}

		static ex maximum_expl_derivative(const ex &a, const ex &b, const symbol &deriv_arg)
		{
			return a.diff(deriv_arg) * heaviside(a - b) + b.diff(deriv_arg) * heaviside(b - a);
		}

		static ex maximum_real_part(const ex &arg1,const ex &arg2)
		{
			return maximum(arg1,arg2).hold();
		}

		static ex maximum_imag_part(const ex &,const ex &)
		{
			return 0;
		}

		REGISTER_FUNCTION(maximum, eval_func(maximum_eval)
									   .print_func<print_csrc_float>(maximum_csrc_float)
									   .print_func<print_csrc_double>(maximum_csrc_float)
									   .expl_derivative_func(maximum_expl_derivative)
									   .real_part_func(maximum_real_part).imag_part_func(maximum_imag_part)
									   .evalf_func(maximum_evalf)
									   .set_return_type(GiNaC::return_types::commutative))

		// Decides the sign of a condition that may still carry units. A dimensional condition like 2*second is not a
		// GiNaC::numeric, so testing is_a<numeric>() alone would leave e.g. conditional(var("t")<2*second,...)("t"=4*second)
		// unresolved. Base units are positive symbols, hence only the numeric factor and the dimensionless remainder of the
		// unit split carry the sign. to_double() (i.e. the real part) rather than is_positive()/is_negative(), which are
		// false for anything not real and would send a complex-typed but real-valued condition down the wrong branch.
		bool decidable_condition_sign(const GiNaC::ex &cond, int &sign)
		{
			GiNaC::ex value;
			if (GiNaC::is_a<GiNaC::numeric>(cond) || GiNaC::is_a<GiNaC::constant>(cond))
			{
				value = cond;
			}
			else
			{
				GiNaC::ex factor = 1, units = 1, rest = 1;
				// A condition that is not unit-separable (mismatching units, or a field whose unit is only known once the
				// scales are known) is simply not decidable here. This is the common case for a held condition, so the
				// split is done quietly; nonmatching units are still rejected later on, namely by the
				// piecewise_geq0/piecewise_gt0 branch of collect_base_units during code generation.
				bool ok;
				quiet_unit_collection = true;
				try
				{
					ok = collect_base_units(cond, factor, units, rest);
				}
				catch (const std::exception &)
				{
					ok = false;
				}
				quiet_unit_collection = false;
				if (!ok)
					return false;
				value = factor * rest;
			}
			GiNaC::ex num = value.evalf();
			if (!GiNaC::is_a<GiNaC::numeric>(num))
				return false;
			double d = GiNaC::to_double(GiNaC::ex_to<GiNaC::numeric>(num));
			sign = (d < 0 ? -1 : (d > 0 ? 1 : 0));
			return true;
		}

		// piecewise_geq0(cond,a,b): returns a if cond>=0, else b, and piecewise_gt0(cond,a,b) its strict twin, returning a
		// only if cond>0. The zero case of piecewise_geq0 used to be decided the other way round here (by the strict
		// numeric::is_positive()) than in the generated code, so an already numeric cond==0 gave b while the very same
		// expression gave a once it had passed through code generation.
		//
		// The condition is an ordinary expression compared against zero, never a GiNaC::relational, which no other pass of
		// pyoomph understands. Python's <, <=, > and >= build a SymbolicCondition instead, which conditional() maps onto
		// these two functions by moving everything to one side; a condition combined with ~, &, | or ^ becomes a single
		// sign test on a 0/1 indicator built from the same two functions (see SymbolicCondition::as_conditional).
		//
		// A condition whose sign is decidable is folded away right here, otherwise the call stays held and is only resolved
		// at code-generation time via a C ternary (see piecewise_geq0_csrc_float below).
		static ex piecewise_geq0_eval(const ex &cond, const ex &a, const ex &b)
		{
			if (a.is_equal(b))
				return a; // both branches agree, so the condition is irrelevant (frequent after differentiation)
			int sign;
			if (decidable_condition_sign(cond, sign))
				return (sign < 0 ? b : a);
			return piecewise_geq0(cond, a, b).hold();
		}

		static ex piecewise_gt0_eval(const ex &cond, const ex &a, const ex &b)
		{
			if (a.is_equal(b))
				return a;
			int sign;
			if (decidable_condition_sign(cond, sign))
				return (sign > 0 ? a : b);
			return piecewise_gt0(cond, a, b).hold();
		}

		static void piecewise_geq0_csrc_float(const ex &cond, const ex &a, const ex &b, const print_context &c)
		{
			c.s << "(";
			cond.print(c);
			c.s << " >=0 ? ";
			a.print(c);
			c.s << " : ";
			b.print(c);
			c.s << ")";
		}

		static void piecewise_gt0_csrc_float(const ex &cond, const ex &a, const ex &b, const print_context &c)
		{
			c.s << "(";
			cond.print(c);
			c.s << " >0 ? ";
			a.print(c);
			c.s << " : ";
			b.print(c);
			c.s << ")";
		}

		static ex piecewise_geq0_expl_derivative(const ex &cond, const ex &a, const ex &b, const symbol &deriv_arg)
		{
			return piecewise_geq0(cond, a.diff(deriv_arg), b.diff(deriv_arg));
		}

		static ex piecewise_gt0_expl_derivative(const ex &cond, const ex &a, const ex &b, const symbol &deriv_arg)
		{
			return piecewise_gt0(cond, a.diff(deriv_arg), b.diff(deriv_arg));
		}

		// The condition only selects one of the two branches and is real by construction (only its sign is used), so
		// taking the real/imaginary part or the conjugate simply distributes over the branches. Without these hooks the
		// function stays held inside a real_part()/imag_part(), which the normal-mode (azimuthal/Cartesian-k) analysis
		// then cannot resolve -- as for time_stepper_weight above, the split is what makes the generated code linkable.
		static ex piecewise_geq0_real_part(const ex &cond, const ex &a, const ex &b) { return piecewise_geq0(cond, a.real_part(), b.real_part()); }
		static ex piecewise_geq0_imag_part(const ex &cond, const ex &a, const ex &b) { return piecewise_geq0(cond, a.imag_part(), b.imag_part()); }
		static ex piecewise_geq0_conjugate(const ex &cond, const ex &a, const ex &b) { return piecewise_geq0(cond, a.conjugate(), b.conjugate()); }
		static ex piecewise_gt0_real_part(const ex &cond, const ex &a, const ex &b) { return piecewise_gt0(cond, a.real_part(), b.real_part()); }
		static ex piecewise_gt0_imag_part(const ex &cond, const ex &a, const ex &b) { return piecewise_gt0(cond, a.imag_part(), b.imag_part()); }
		static ex piecewise_gt0_conjugate(const ex &cond, const ex &a, const ex &b) { return piecewise_gt0(cond, a.conjugate(), b.conjugate()); }

		REGISTER_FUNCTION(piecewise_geq0, eval_func(piecewise_geq0_eval)
										 .print_func<print_csrc_float>(piecewise_geq0_csrc_float)
										 .print_func<print_csrc_double>(piecewise_geq0_csrc_float)
										 .expl_derivative_func(piecewise_geq0_expl_derivative)
										 .real_part_func(piecewise_geq0_real_part)
										 .imag_part_func(piecewise_geq0_imag_part)
										 .conjugate_func(piecewise_geq0_conjugate)
										 .set_return_type(GiNaC::return_types::commutative))

		REGISTER_FUNCTION(piecewise_gt0, eval_func(piecewise_gt0_eval)
										 .print_func<print_csrc_float>(piecewise_gt0_csrc_float)
										 .print_func<print_csrc_double>(piecewise_gt0_csrc_float)
										 .expl_derivative_func(piecewise_gt0_expl_derivative)
										 .real_part_func(piecewise_gt0_real_part)
										 .imag_part_func(piecewise_gt0_imag_part)
										 .conjugate_func(piecewise_gt0_conjugate)
										 .set_return_type(GiNaC::return_types::commutative))

		std::string SymbolicCondition::opstring() const
		{
			switch (kind)
			{
			case rel_lt:
				return "<";
			case rel_le:
				return "<=";
			case rel_gt:
				return ">";
			case rel_ge:
				return ">=";
			case log_not:
				return "~";
			case log_and:
				return "&";
			case log_or:
				return "|";
			default:
				return "^";
			}
		}

		std::string SymbolicCondition::to_string() const
		{
			std::ostringstream oss;
			GiNaC::print_python pypc(oss);
			if (is_comparison())
			{
				(lhs + 0).print(pypc);
				oss << " " << opstring() << " ";
				(rhs + 0).print(pypc);
			}
			else if (kind == log_not)
			{
				oss << "~(" << children[0].to_string() << ")";
			}
			else
			{
				for (unsigned int i = 0; i < children.size(); i++)
				{
					if (i)
						oss << " " << opstring() << " ";
					oss << "(" << children[i].to_string() << ")";
				}
			}
			return oss.str();
		}

		GiNaC::ex SymbolicCondition::oriented_condition() const
		{
			// oriented so that a positive value means the comparison holds
			return (kind == rel_lt || kind == rel_le ? rhs - lhs : lhs - rhs);
		}

		GiNaC::ex SymbolicCondition::indicator() const
		{
			if (is_comparison())
			{
				GiNaC::ex cond = oriented_condition();
				if (is_strict())
					return 0 + pyoomph::expressions::piecewise_gt0(cond, 1, 0);
				else
					return 0 + pyoomph::expressions::piecewise_geq0(cond, 1, 0);
			}
			if (kind == log_not)
				return 1 - children[0].indicator();
			// Both operands are 0 or 1, so the boolean operations are ordinary arithmetic. All three combinations below
			// are associative on {0,1}, hence folding pairwise over more than two children is correct.
			GiNaC::ex res = children[0].indicator();
			for (unsigned int i = 1; i < children.size(); i++)
			{
				GiNaC::ex q = children[i].indicator();
				if (kind == log_and)
					res = res * q;
				else if (kind == log_or)
					res = res + q - res * q;
				else
					res = res + q - 2 * res * q;
			}
			return res;
		}

		bool SymbolicCondition::to_bool() const
		{
			if (is_comparison())
			{
				int sign;
				if (!decidable_condition_sign(oriented_condition(), sign))
				{
					std::ostringstream oss;
					oss << "Cannot decide the condition " << to_string() << " : it is not numerically evaluable." << std::endl;
					oss << "If you want to keep it symbolic, use conditional(" << to_string() << ", <value if true>, <value if false>) instead." << std::endl;
					oss << "Note that Python's ternary 'a if cond else b' cannot be used here, since Python always casts the condition to a bool." << std::endl;
					oss << "For the same reason, conditions must be combined with the operators ~, &, | and ^ (or logical_not, logical_and, logical_or, logical_xor)" << std::endl;
					oss << "instead of not, and, or - and a chained comparison like 'a < b < c' must be written as (a < b) & (b < c).";
					throw_runtime_error(oss.str());
				}
				return (is_strict() ? sign > 0 : sign >= 0);
			}
			if (kind == log_not)
				return !children[0].to_bool();
			// and/or short-circuit as their Python counterparts do, i.e. a decidable false in an "and" wins over an
			// undecidable second operand
			bool res = children[0].to_bool();
			for (unsigned int i = 1; i < children.size(); i++)
			{
				if (kind == log_and && !res)
					return false;
				if (kind == log_or && res)
					return true;
				bool q = children[i].to_bool();
				res = (kind == log_and ? (res && q) : (kind == log_or ? (res || q) : (res != q)));
			}
			return res;
		}

		GiNaC::ex SymbolicCondition::as_conditional(const GiNaC::ex &iftrue, const GiNaC::ex &iffalse) const
		{
			if (is_comparison())
			{
				GiNaC::ex cond = oriented_condition();
				if (is_strict())
					return 0 + pyoomph::expressions::piecewise_gt0(cond, iftrue, iffalse);
				else
					return 0 + pyoomph::expressions::piecewise_geq0(cond, iftrue, iffalse);
			}
			// A combined condition becomes a single sign test on its 0/1 indicator. The 1/2 offset is exact for an
			// indicator that is either 0 or 1, and keeps the branch selection independent of >= versus > at the threshold.
			return 0 + pyoomph::expressions::piecewise_gt0(indicator() - GiNaC::numeric(1, 2), iftrue, iffalse);
		}

		// erf()/erfc(): GiNaC has no error function of its own, but C99 does, and GiNaC's generic C printer emits any
		// function under its own (lowercased) name -- so nothing beyond the derivative and a numerical evaluation is
		// needed here, and in particular no print_func.
		//
		// The real/imaginary part functions assume a real argument, as those of minimum/maximum/heaviside above do:
		// erf(x+i*y) does not split into elementary functions (it takes the Faddeeva function), and the generated code
		// calls the C erf(double), which cannot take a complex argument in the first place. Unlike those functions,
		// however, an argument that visibly carries the imaginary unit -- which is how a normal-mode perturbation
		// enters -- is rejected instead of silently being declared real.
		static void erf_assert_real_argument(const ex &arg, const std::string &name)
		{
			if (arg.has(GiNaC::I))
			{
				std::ostringstream oss;
				oss << "Cannot split " << name << "(" << arg << ") into real and imaginary parts: only real arguments are supported";
				throw_runtime_error(oss.str());
			}
		}
		static ex erf_eval(const ex &arg)
		{
			// erf(0)=0 is the only argument with an exactly representable value; everything else waits for evalf
			if (GiNaC::is_a<GiNaC::numeric>(arg) && arg.is_zero())
				return 0;
			return erf(arg).hold();
		}

		static ex erf_evalf(const ex &arg)
		{
			if (GiNaC::is_a<GiNaC::numeric>(arg) && GiNaC::ex_to<GiNaC::numeric>(arg).is_real())
				return GiNaC::numeric(std::erf(GiNaC::ex_to<GiNaC::numeric>(arg).to_double()));
			return erf(arg).hold();
		}

		static ex erf_real_part(const ex &arg)
		{
			erf_assert_real_argument(arg, "erf");
			return erf(arg).hold();
		}

		static ex erf_imag_part(const ex &arg)
		{
			erf_assert_real_argument(arg, "erf");
			return 0;
		}

		static ex erf_expl_derivative(const ex &arg, const symbol &deriv_arg)
		{
			return arg.diff(deriv_arg) * 2 / GiNaC::sqrt(GiNaC::Pi) * GiNaC::exp(-arg * arg);
		}

		REGISTER_FUNCTION(erf, eval_func(erf_eval).evalf_func(erf_evalf)
								   .expl_derivative_func(erf_expl_derivative)
								   .real_part_func(erf_real_part).imag_part_func(erf_imag_part)
								   .set_return_type(GiNaC::return_types::commutative))

		// erfc() is kept as a function in its own right instead of being rewritten to 1-erf(): for large arguments the
		// difference is entirely cancellation, and C's erfc() is what retains the accuracy there
		static ex erfc_eval(const ex &arg)
		{
			if (GiNaC::is_a<GiNaC::numeric>(arg) && arg.is_zero())
				return 1;
			return erfc(arg).hold();
		}

		static ex erfc_evalf(const ex &arg)
		{
			if (GiNaC::is_a<GiNaC::numeric>(arg) && GiNaC::ex_to<GiNaC::numeric>(arg).is_real())
				return GiNaC::numeric(std::erfc(GiNaC::ex_to<GiNaC::numeric>(arg).to_double()));
			return erfc(arg).hold();
		}

		static ex erfc_real_part(const ex &arg)
		{
			erf_assert_real_argument(arg, "erfc");
			return erfc(arg).hold();
		}

		static ex erfc_imag_part(const ex &arg)
		{
			erf_assert_real_argument(arg, "erfc");
			return 0;
		}

		static ex erfc_expl_derivative(const ex &arg, const symbol &deriv_arg)
		{
			return -arg.diff(deriv_arg) * 2 / GiNaC::sqrt(GiNaC::Pi) * GiNaC::exp(-arg * arg);
		}

		REGISTER_FUNCTION(erfc, eval_func(erfc_eval).evalf_func(erfc_evalf)
									.expl_derivative_func(erfc_expl_derivative)
									.real_part_func(erfc_real_part).imag_part_func(erfc_imag_part)
									.set_return_type(GiNaC::return_types::commutative))

		////////////////

		// internal_function_with_element_arg(name,args): calls a named function of the code's own JIT
		// function table that additionally needs the element, passing eleminfo->elem_ptr as its first
		// argument followed by "args"; always stays held except when actually printed as C code.
		// Reachable only from Python (GiNaC_internal_function_with_element_arg) and currently unused:
		// get_element_size was the one such table member and was dead (it threw on its first line), so
		// there is nothing left for a caller to name until another one is added.
		static ex internal_function_with_element_arg_eval(const ex &n, const ex &args)
		{
			return internal_function_with_element_arg(n, args).hold();
		}

		static void internal_function_with_element_arg_csrc_float(const ex &n, const ex &args, const print_context &c)
		{
			c.s << "my_func_table->";
			n.print(c);
			c.s << "(eleminfo->elem_ptr";
			//		c.s << "(my_func_table";
			lst l = ex_to<lst>(args);
			for (unsigned i = 0; i < l.nops(); i++)
			{
				c.s << ", ";
				l.op(i).print(c);
			}
			c.s << ")";
		}

		REGISTER_FUNCTION(internal_function_with_element_arg, eval_func(internal_function_with_element_arg_eval)
																  .print_func<print_csrc_float>(internal_function_with_element_arg_csrc_float)
																  .print_func<print_csrc_double>(internal_function_with_element_arg_csrc_float))

		/////////////////

		// eval_func for python_cb_function(func, arglst): flattens any vector/matrix-valued arguments in arglst into
		// individual scalar arguments (since the underlying callback only ever sees a flat double* array), then re-wraps
		// and holds -- the actual numeric invocation happens later, either through _call() during JIT/interpreted
		// evaluation or through the print_func hooks during C code generation (see below).
		static ex python_cb_function_eval(const ex &func, const ex &arglst)
		{
			lst l = ex_to<lst>(arglst);
			lst l2;
			// Expand vectors and matrices within the args
			for (unsigned i = 0; i < l.nops(); i++)
			{
				GiNaC::ex a = l.op(i);
				if (GiNaC::is_a<GiNaC::matrix>(a))
				{
					GiNaC::matrix m = GiNaC::ex_to<GiNaC::matrix>(a);
					for (unsigned i = 0; i < m.rows(); i++)
						for (unsigned j = 0; j < m.cols(); j++)
							l2.append(m(i, j));
				}
				else
					l2.append(a);
			}

			std::vector<double> dv(l2.nops());
			bool success = true;
			for (unsigned i = 0; i < l2.nops(); i++)
			{
				if (GiNaC::is_a<GiNaC::numeric>(l2.op(i)) || GiNaC::is_a<GiNaC::constant>(l2.op(i)))
				{
					dv[i] = GiNaC::ex_to<GiNaC::numeric>(l2.op(i)).to_double();
				}
				else
				{
					success = false;
					break;
				}
			}
			if (success)
			{
				GiNaCCustomMathExpressionWrapper w = ex_to<GiNaCCustomMathExpressionWrapper>(func);
				const pyoomph::CustomMathExpressionWrapper &sp = w.get_struct();
				try
				{
					return sp.cme->_call(&(dv[0]), dv.size());
				}
				catch (const std::exception &exc)
				{
					std::cerr << exc.what();
				}
			}
			return python_cb_function(func, l2).hold();
		}

		// evalf_func: like python_cb_function_eval above, but always numerically evaluates the arguments first (arglst.evalf())
		static ex python_cb_function_evalf(const ex &func, const ex &arglst)
		{
			GiNaCCustomMathExpressionWrapper w = ex_to<GiNaCCustomMathExpressionWrapper>(func);
			const pyoomph::CustomMathExpressionWrapper &sp = w.get_struct();
			lst argf = ex_to<lst>(arglst.evalf());
			std::vector<double> dv(argf.nops());
			bool success = true;
			for (unsigned i = 0; i < argf.nops(); i++)
			{
				if (GiNaC::is_a<GiNaC::numeric>(argf.op(i)) || GiNaC::is_a<GiNaC::constant>(argf.op(i)))
				{
					dv[i] = GiNaC::ex_to<GiNaC::numeric>(argf.op(i)).to_double();
				}
				else
				{
					success = false;
					break;
				}
			}
			if (success)
			{
				try
				{
					return sp.cme->_call(&(dv[0]), dv.size());
				}
				catch (const std::exception &exc)
				{
					std::cerr << exc.what();
					//		return python_cb_function(func,argf);
				}
				return python_cb_function(func, arglst);
			}
			else
			{
				return python_cb_function(func, argf);
			}
		}

		// print_func<print_python>: renders the call as "python_callback(<id_name>, <flattened args>)" for the Python
		// pretty-printer (print_python), mirroring the vector/matrix-flattening done in python_cb_function_eval
		static void python_cb_function_print_python(const ex &func, const ex &arglist, const print_context &c)
		{
			c.s << "python_callback(";
			GiNaCCustomMathExpressionWrapper w = ex_to<GiNaCCustomMathExpressionWrapper>(func);
			const pyoomph::CustomMathExpressionWrapper &sp = w.get_struct();
			c.s << sp.cme->get_id_name();

			lst l = ex_to<lst>(arglist);
			lst l2;
			// Expand vectors and matrices within the args
			for (unsigned i = 0; i < l.nops(); i++)
			{
				GiNaC::ex a = l.op(i);
				if (GiNaC::is_a<GiNaC::matrix>(a))
				{
					GiNaC::matrix m = GiNaC::ex_to<GiNaC::matrix>(a);
					for (unsigned i = 0; i < m.rows(); i++)
						for (unsigned j = 0; j < m.cols(); j++)
							l2.append(m(i, j));
				}
				else
					l2.append(a);
			}

			for (unsigned i = 0; i < l2.nops(); i++)
			{
				c.s << ", ";
				l2.op(i).print(c);
			}
			c.s << ")";
		}

		// print_func<print_csrc_*>: emits a call to the generated code's runtime dispatcher "invoke_callback", identifying
		// the callback by a per-code integer index (assigned lazily on first use, via CustomMathExpressionBase::code_map)
		// rather than by pointer, and passing the flattened argument list as a C array literal
		static void python_cb_function_csrc_float(const ex &func, const ex &arglst, const print_context &c)
		{
			c.s << "my_func_table->invoke_callback";
			//		 if (is_a<GiNaCCustomMathExpressionWrapper>(func)) std::cout << "SRCS " << std::endl;
			GiNaCCustomMathExpressionWrapper w = ex_to<GiNaCCustomMathExpressionWrapper>(func);
			//		 std::cout << w.get_struct().cme << std::endl;
			//		 std::cout << w.get_struct().cme->get_id_name() << std::endl;
			const pyoomph::CustomMathExpressionWrapper &sp = w.get_struct();
			int codeindex = -1;
			if (!CustomMathExpressionBase::code_map.count(sp.cme))
			{
				codeindex = CustomMathExpressionBase::code_map.size();
				CustomMathExpressionBase::code_map.insert(std::make_pair(sp.cme, codeindex));
			}
			else
			{
				codeindex = CustomMathExpressionBase::code_map[sp.cme];
			}
			//     c.s << "(eleminfo->elem_ptr, " << std::to_string(codeindex) << " , (double []){";
			c.s << "(my_func_table, " << std::to_string(codeindex) << " , (double []){";
			lst l = ex_to<lst>(arglst);
			lst l2;
			// Expand vectors and matrices within the args
			for (unsigned i = 0; i < l.nops(); i++)
			{
				GiNaC::ex a = l.op(i);
				if (GiNaC::is_a<GiNaC::matrix>(a))
				{
					GiNaC::matrix m = GiNaC::ex_to<GiNaC::matrix>(a);
					for (unsigned i = 0; i < m.rows(); i++)
						for (unsigned j = 0; j < m.cols(); j++)
							l2.append(m(i, j));
				}
				else
					l2.append(a);
			}

			for (unsigned i = 0; i < l2.nops(); i++)
			{
				if (i > 0)
					c.s << ", ";
				l2.op(i).print(c);
			}
			c.s << "}, " << l2.nops() << " )";
		}

		// Chain rule: sum over arguments of (d(arg_i)/d(deriv_arg)) * (d(callback)/d(arg_i)), where the latter factor is
		// obtained from the callback's own outer_derivative() (a fresh callback instance representing that partial derivative)
		static ex python_cb_function_expl_deriv(const ex &func, const ex &arglst, const symbol &deriv_arg)
		{
			GiNaCCustomMathExpressionWrapper w = ex_to<GiNaCCustomMathExpressionWrapper>(func);
			const pyoomph::CustomMathExpressionWrapper &sp = w.get_struct();
			lst l = ex_to<lst>(arglst);
			ex res = 0;
			for (unsigned i = 0; i < l.nops(); i++)
			{
				ex diff_i = l.op(i).diff(deriv_arg);
				if (!diff_i.is_zero())
				{
					GiNaC::ex diff_o;
					try
					{
						diff_o = sp.cme->outer_derivative(arglst, i);
					}
					catch (const std::exception &exc)
					{
						std::cerr << exc.what();
					}
					//					ex_to<GiNaCCustomMathExpressionWrapper>(diff_o).get_struct().cme->set_as_derivative(sp.cme,i);
					res = res + diff_i * diff_o;
				}
			}
			return res;
		}

		// real_part_func/imag_part_func: forward to the callback object's own real_part()/imag_part() overrides (for
		// callbacks that are used in complex-valued contexts)
		static ex python_cb_function_real_part(const ex &func, const ex &arglst)
		{
			GiNaCCustomMathExpressionWrapper w = ex_to<GiNaCCustomMathExpressionWrapper>(func);
			const pyoomph::CustomMathExpressionWrapper &sp = w.get_struct();
			lst l = ex_to<lst>(arglst);
			std::vector<GiNaC::ex> arglist(l.nops());
			for (unsigned i = 0; i < l.nops(); i++)
				arglist[i] = l.op(i);
			return sp.cme->real_part(func, arglist);
		}

		static ex python_cb_function_imag_part(const ex &func, const ex &arglst)
		{
			GiNaCCustomMathExpressionWrapper w = ex_to<GiNaCCustomMathExpressionWrapper>(func);
			const pyoomph::CustomMathExpressionWrapper &sp = w.get_struct();
			lst l = ex_to<lst>(arglst);
			std::vector<GiNaC::ex> arglist(l.nops());
			for (unsigned i = 0; i < l.nops(); i++)
				arglist[i] = l.op(i);
			return sp.cme->imag_part(func, arglist);
		}

		REGISTER_FUNCTION(python_cb_function, eval_func(python_cb_function_eval).evalf_func(python_cb_function_evalf).print_func<print_csrc_float>(python_cb_function_csrc_float).print_func<print_csrc_double>(python_cb_function_csrc_float).expl_derivative_func(python_cb_function_expl_deriv).print_func<print_python>(python_cb_function_print_python).real_part_func(python_cb_function_real_part).imag_part_func(python_cb_function_imag_part))

		// A multi-return callback has no symbolic derivative to hand out at this level. Its
		// derivatives exist only during Jacobian code generation, where the EXPANDED node
		// (GiNaCMultiRetCallback, see codegen.cpp) supplies them to first and second order - either
		// from the callback's own _get_symbolic_derivative/_get_symbolic_second_derivative or,
		// failing that, from the numerical Jacobian and second-derivative tensor the invoked
		// C/Python callback fills in at runtime. See dev_docs/multi_return_second_derivatives.md. Code generation therefore never reaches the
		// two functions below: SubstitutePlaceholders rewrites every python_multi_cb_function() into
		// GiNaCMultiRetCallback nodes before the Jacobian is derived from the residual.
		//
		// Differentiating the UNEXPANDED invocation - which is what a diff() or symbolic_diff() from
		// Python does - built a D[1](python_multi_cb_function)(...) node that no printer can render.
		// The failure then surfaced only at JIT time, as a C file the compiler rejects with the
		// callback's address printed into it, and nothing about that points back at the diff() that
		// caused it. So raise here, where the mistake is made.
		//
		// These have to be the PARTIAL derivative (derivative_func), not expl_derivative_func:
		// function::derivative() wraps the explicit one in a catch(...) and silently falls back to
		// the chain rule, so an exception thrown there is swallowed and the bad node is built anyway.
		// The chain rule calls pderivative() only for arguments whose own derivative is nonzero,
		// which is exactly the right condition: differentiating with respect to something the
		// callback never sees stays zero and raises nothing.

		// The explicit derivative exists only to recognise that zero case, since the partial one is
		// not told WHAT is being differentiated against, only which argument slot.
		// function::derivative() tries the explicit derivative first, so returning 0 here
		// short-circuits the chain rule entirely.
		static ex python_multi_cb_function_expl_deriv(const ex &func, const ex &arglst, const ex &numret, const symbol &deriv_arg)
		{
			lst l = ex_to<lst>(arglst);
			for (unsigned i = 0; i < l.nops(); i++)
			{
				if (!l.op(i).diff(deriv_arg).is_zero())
				{
					// Something really is being differentiated. Let the chain rule take over, which
					// reaches the partial derivative below and raises there.
					throw std::runtime_error("not an explicit derivative");
				}
			}
			return 0;
		}

		// The index is a constant, so the whole derivative is the one of the invocation - which is
		// either zero or raises below.
		static ex python_multi_cb_indexed_result_expl_deriv(const ex &func, const ex &index, const symbol &deriv_arg)
		{
			return func.diff(deriv_arg);
		}

		// The partial derivative, reached through the chain rule only for an argument that really
		// does depend on the differentiation variable. This is where the error belongs.
		static ex python_multi_cb_function_deriv(const ex &func, const ex &arglst, const ex &numret, unsigned deriv_param)
		{
			std::ostringstream oss;
			oss << std::endl
				<< "happens when deriving " << python_multi_cb_function(func, arglst, numret) << std::endl
				<< " with respect to its argument " << deriv_param;
			throw_runtime_error("A multi-return expression cannot be differentiated symbolically. Its "
								"derivatives are only available while the element code is generated (there "
								"to first and second order, which is enough for an analytic Hessian). Build "
								"the expression without a multi-return callback if you need to differentiate "
								"it yourself - for activity coefficients, that is "
								"set_activity_coefficients_by_unifac(..., use_multi_return=False)." +
								oss.str());
			return 0;
		}

		// Unreachable in practice - the chain rule differentiates the invocation first, which raises
		// above - but registered all the same, so that no path builds a D[...](indexed_result) node.
		static ex python_multi_cb_indexed_result_deriv(const ex &func, const ex &index, unsigned deriv_param)
		{
			std::ostringstream oss;
			oss << std::endl
				<< "happens when deriving " << python_multi_cb_indexed_result(func, index);
			throw_runtime_error("A multi-return expression cannot be differentiated symbolically." + oss.str());
			return 0;
		}

		// eval_func for python_multi_cb_function(func, arglst, numret): if all arguments are already numeric, immediately
		// invokes the multi-return callback (see below) and packs the numret results into a GiNaC::lst; otherwise the call
		// stays held (resolved later, e.g. during code generation or once the arguments become numeric)
		static ex python_multi_cb_function_eval(const ex &func, const ex &arglst, const ex &numret)
		{
			std::vector<double> dv(arglst.nops());
			bool success = true;
			int numret_i = GiNaC::ex_to<GiNaC::numeric>(numret).to_int();
			for (unsigned i = 0; i < arglst.nops(); i++)
			{
				if (GiNaC::is_a<GiNaC::numeric>(arglst.op(i)))
				{
					dv[i] = GiNaC::ex_to<GiNaC::numeric>(arglst.op(i)).to_double();
				}
				else if (GiNaC::is_a<GiNaC::constant>(arglst.op(i)))
				{
					dv[i] = GiNaC::ex_to<GiNaC::numeric>(GiNaC::ex_to<GiNaC::constant>(arglst.op(i)).evalf()).to_double();
				}
				else
				{
					success = false;
					break;
				}
			}
			if (success)
			{
				GiNaCCustomMultiReturnExpressionWrapper w = ex_to<GiNaCCustomMultiReturnExpressionWrapper>(func);
				const pyoomph::CustomMultiReturnExpressionWrapper &sp = w.get_struct();
				try
				{
					std::vector<double> ret(numret_i, 0.0);
					std::vector<double> dummy_derivs(1);
					sp.cme->_call(0, &(dv[0]), dv.size(), &(ret[0]), numret_i, &(dummy_derivs[0]));
					std::vector<GiNaC::ex> res(numret_i);
					for (int i = 0; i < numret_i; i++)
					{
						res[i] = GiNaC::ex(ret[i]);
					}
					return GiNaC::lst(res.begin(), res.end());
				}
				catch (const std::exception &exc)
				{
					std::cerr << exc.what();
				}
			}
			return python_multi_cb_function(func, arglst, numret).hold();
		}

		REGISTER_FUNCTION(python_multi_cb_function, eval_func(python_multi_cb_function_eval).derivative_func(python_multi_cb_function_deriv).expl_derivative_func(python_multi_cb_function_expl_deriv) //.evalf_func(python_cb_function_evalf).print_func<print_csrc_float>(python_cb_function_csrc_float).print_func<print_csrc_double>(python_cb_function_csrc_float)
																							 //            .print_func<print_python>(python_cb_function_print_python)
		)

		// eval_func for python_multi_cb_indexed_result(func, index): if "func" has already been resolved to a concrete
		// GiNaC::lst of results (by python_multi_cb_function_eval above), simply extracts the requested component;
		// otherwise stays held until "func" itself resolves
		static ex python_multi_cb_indexed_result_eval(const ex &func, const ex &index)
		{
			if (GiNaC::is_a<GiNaC::lst>(func))
			{
				int index_i = GiNaC::ex_to<GiNaC::numeric>(index).to_int();
				return GiNaC::ex_to<GiNaC::lst>(func)[index_i];
			}
			return python_multi_cb_indexed_result(func, index).hold();
		}

		// A multi-return callback is real by construction: the ABI hands it a double* and takes a
		// double* back, so it can neither receive nor return an imaginary part. Without saying so,
		// GiNaC's defaults treat the node as possibly complex and leave real_part(...) unevaluated
		// while imag_part(...) does not collapse to zero. Taking a real part DISTRIBUTES over
		// products and sums, so
		//     real_part(F*u)  ->  real_part(F)*real_part(u) - imag_part(F)*imag_part(u)
		// kept a spurious imag_part(F) factor and real_part could not be moved across a callback.
		//
		// Same defect absolute() and signum() above had, same triple as the answer. It also makes
		// this node agree with the EXPANDED one it is rewritten into for code generation:
		// GiNaCMultiRetCallback is a pyginacstruct, whose real_part()/imag_part()/conjugate()
		// already return itself/0/itself.
		//
		// Scope, measured rather than assumed: no azimuthal or Cartesian normal-mode result depends
		// on this today. That expansion does not route the residual through GiNaC's real_part - it
		// derives two separate named residual contributions by expansion mode - and a user-written
		// real_part() reaches the expanded node before anything is printed. An m=1 sweep over
		// sqrt(F), subexpression(1/sqrt(F)), F^(3/2), absolute(F), real_part(F*u) and imag_part(F*u),
		// with and without a moving mesh, gave byte-identical eigenvalues with and without these
		// hooks. They close the symbolic gap; they do not repair a wrong number.
		//
		// Only the indexed result is registered: it is the scalar that appears in a residual.
		// python_multi_cb_function evaluates to a GiNaC::lst of every return value, and a real part
		// of a list is not a thing anyone forms.
		static bool python_multi_cb_indexed_result_info(const ex &func, const ex &index, unsigned inf)
		{
			return inf == info_flags::real;
		}

		static ex python_multi_cb_indexed_result_real_part(const ex &func, const ex &index)
		{
			return python_multi_cb_indexed_result(func, index);
		}

		static ex python_multi_cb_indexed_result_imag_part(const ex &func, const ex &index)
		{
			return 0;
		}

		static ex python_multi_cb_indexed_result_conjugate(const ex &func, const ex &index)
		{
			return python_multi_cb_indexed_result(func, index);
		}

		REGISTER_FUNCTION(python_multi_cb_indexed_result, eval_func(python_multi_cb_indexed_result_eval).derivative_func(python_multi_cb_indexed_result_deriv).expl_derivative_func(python_multi_cb_indexed_result_expl_deriv) //.evalf_func(python_cb_function_evalf).print_func<print_csrc_float>(python_cb_function_csrc_float).print_func<print_csrc_double>(python_cb_function_csrc_float)
																										 //            .print_func<print_python>(python_cb_function_print_python)
																										 .info_func(python_multi_cb_indexed_result_info)
																										 .real_part_func(python_multi_cb_indexed_result_real_part)
																										 .imag_part_func(python_multi_cb_indexed_result_imag_part)
																										 .conjugate_func(python_multi_cb_indexed_result_conjugate)
		)

		// The following ginac_*() placeholders each stay held until "need_to_hold" is false (i.e. all pyoomph placeholders
		// in the argument(s) have been resolved), and then simply forward to the corresponding plain GiNaC:: simplification routine
		static ex ginac_expand_eval(const ex &v)
		{
			if (need_to_hold(v))
				return ginac_expand(v).hold();
			return GiNaC::expand(v);
		}

		REGISTER_FUNCTION(ginac_expand, eval_func(ginac_expand_eval))

		static ex ginac_normal_eval(const ex &v)
		{
			if (need_to_hold(v))
				return ginac_normal(v).hold();
			return GiNaC::normal(v);
		}

		REGISTER_FUNCTION(ginac_normal, eval_func(ginac_normal_eval))

		static ex ginac_factor_eval(const ex &v)
		{
			if (need_to_hold(v))
				return ginac_factor(v).hold();
			return GiNaC::factor(v);
		}

		REGISTER_FUNCTION(ginac_factor, eval_func(ginac_factor_eval))

		static ex ginac_collect_eval(const ex &v, const ex &s)
		{
			if (need_to_hold(v) || need_to_hold(s))
				return ginac_collect(v, s).hold();
			return GiNaC::collect(v, s);
		}

		REGISTER_FUNCTION(ginac_collect, eval_func(ginac_collect_eval))

		static ex ginac_collect_common_factors_eval(const ex &v)
		{
			if (need_to_hold(v))
				return ginac_collect_common_factors(v).hold();
			return GiNaC::collect_common_factors(v);
		}

		REGISTER_FUNCTION(ginac_collect_common_factors, eval_func(ginac_collect_common_factors_eval))

		// Taylor series expansion of expr around x=x0 up to the given order, immediately converted back into an ordinary
		// polynomial expression (series_to_poly) rather than staying a GiNaC::pseries -- so it participates normally in
		// further algebra/code generation
		static ex ginac_series_eval(const ex &expr, const ex &x, const ex &x0, const ex &order)
		{
			if (need_to_hold(expr) || need_to_hold(x) || need_to_hold(x0) || need_to_hold(order))
				return ginac_series(expr, x, x0, order).hold();

			if (!GiNaC::is_a<GiNaC::numeric>(order))
			{
				throw_runtime_error("Series order must be an integer");
			}

			return series_to_poly(expr.series(x == x0, GiNaC::ex_to<GiNaC::numeric>(order).to_int()));
		}

		REGISTER_FUNCTION(ginac_series, eval_func(ginac_series_eval))

		////////////////

		// eval_func for weak(a, b, flags, coordsys): builds the weak-form (Galerkin) residual contribution
		// integral( a . b ) dx of a paired with a test-function-carrying expression b, where "." is a dot/double_dot
		// product (for vector/matrix-valued a,b) or plain multiplication (scalars), and dx is the appropriate integration
		// measure fetched from the current code (get_integral_dx), depending on flag bit 1 (Lagrangian vs Eulerian
		// integration) and bit 2 (whether to include the dimensional scaling factors). Either operand being (identically)
		// zero short-circuits to a zero contribution. Requires an active code-generation context (__current_code).
		static ex weak_eval(const ex &a, const ex &b, const ex &flags, const ex &coordsys)
		{
			if (pyoomph::pyoomph_verbose)
				std::cout << "Trying to eval weak of " << std::endl
						  << a << std::endl
						  << b << std::endl
						  << "with flags " << flags << "and coordsys " << coordsys << std::endl;
			ex evma = a.evalm();
			ex evmb = b.evalm();
			if (evma.is_zero() || evmb.is_zero())
				return 0;
			if (is_a<matrix>(evma) && ex_to<matrix>(evma).is_zero_matrix())
				return 0;
			if (is_a<matrix>(evmb) && ex_to<matrix>(evmb).is_zero_matrix())
				return 0;

			if (need_to_hold(evma) || need_to_hold(evmb))
				return weak(evma, evmb, flags, coordsys).hold();

			CustomCoordinateSystem *sys = NULL;

			if (!coordsys.is_zero())
			{
				GiNaCCustomCoordinateSystemWrapper w = ex_to<GiNaCCustomCoordinateSystemWrapper>(coordsys);
				const pyoomph::CustomCoordinateSystemWrapper &sp = w.get_struct();

				if (sp.cme == &__no_coordinate_system)
				{
					if (__current_code)
					{
						sys = __current_code->get_coordinate_system();
						std::cout << "COORDINATE SYSTEM " << sys << std::endl;
						if (pyoomph::pyoomph_verbose)
						{
							std::cout << "Got the coordinate system from element " << sys << std::endl;
						}
					}
					if (sys == &__no_coordinate_system)
					{
						std::cerr << "CANNOT RESOLVE COORD SYS" << std::endl;
						return weak(a, b, flags, coordsys).hold();
					}
				}
				else
				{
					sys = sp.cme;
				}
			}
			int flag = GiNaC::ex_to<GiNaC::numeric>(flags).to_int();

			bool use_scaling = (flag & 2);
			bool lagrangian = (flag & 1);

			if (!__current_code)
				throw_runtime_error("Cannot use weak outside of a code generation");
			//  std::cout << "GETTING DX " << __current_code << "  " << use_scaling << "  " << lagrangian << "  " << sys << std::endl;
			GiNaC::ex dx = __current_code->get_integral_dx(use_scaling, lagrangian, sys);

			if (is_a<matrix>(evma) && is_a<matrix>(evmb))
			{
				matrix ma = ex_to<matrix>(evma);
				matrix mb = ex_to<matrix>(evmb);
				if (ma.cols() == 1 && mb.cols() == 1)
					return dot(evma, evmb) * dx; // Vector
				else if (ma.cols() == mb.cols())
					return double_dot(evma, evmb) * dx; // Matrix
				else
				{
					std::ostringstream oss;
					oss << std::endl
						<< " a = " << evma << std::endl
						<< " b = " << evmb << std::endl;
					throw_runtime_error("Arity not matching in the following weak form contribution:" + oss.str());
				}
			}
			if (!is_a<matrix>(evma) && !is_a<matrix>(evmb))
			{
				return evma * evmb * dx; // Scalar
			}
			else
			{
				std::ostringstream oss;
				oss << std::endl
					<< " a = " << evma << std::endl
					<< " b = " << evmb << std::endl;
				throw_runtime_error("Arity not matching in the following weak form contribution:" + oss.str());
				return 0;
			}
		}

		REGISTER_FUNCTION(weak, eval_func(weak_eval).set_return_type(GiNaC::return_types::commutative))

		/////////////////

		// GiNaC map_function underlying subs_fields(): walks the expression and replaces every field()/nondimfield() call
		// whose name matches an entry in the corresponding lookup map by its concrete replacement expression (used e.g. to
		// numerically evaluate a symbolic expression by "calling" it with concrete field values from Python, see
		// GiNaC::ex::__call__ in pybind/expressions.cpp); names not found in the map are left as unresolved placeholders (recursed into further)
		class ReplaceFieldsAndSubfields : public GiNaC::map_function
		{
		protected:
			const std::map<std::string, GiNaC::ex> &fields, nondimfields, globalparams;

		public:
			ReplaceFieldsAndSubfields(const std::map<std::string, GiNaC::ex> &_fields, const std::map<std::string, GiNaC::ex> &_nondimfields, const std::map<std::string, GiNaC::ex> &_globalparams) : fields(_fields), nondimfields(_nondimfields), globalparams(_globalparams) {}
			GiNaC::ex operator()(const GiNaC::ex &inp) override
			{
				if (is_ex_the_function(inp, field))
				{
					std::ostringstream os;
					os << inp.op(0);
					std::string fname = os.str();
					if (fields.count(fname))
						return fields.at(fname);
					else
						return inp.map(*this);
				}
				else if (is_ex_the_function(inp, nondimfield))
				{
					std::ostringstream os;
					os << inp.op(0);
					std::string fname = os.str();
					if (nondimfields.count(fname))
						return nondimfields.at(fname);
					else
						return inp.map(*this);
				}
				else if (is_a<GiNaCGlobalParameterWrapper>(inp))
				{
					const GiNaCGlobalParameterWrapper &gp = ex_to<GiNaCGlobalParameterWrapper>(inp);
					std::string fname = gp.get_struct().cme->get_name();
					if (globalparams.count(fname))
					{
						// The leaf we are replacing is only part of the parameter: an expression built
						// from Python holds `unit*leaf` (see GiNaCFromGlobalParam). Dividing the
						// replacement by that same unit makes the surrounding factor cancel, so
						// substituting a parameter by name means "this parameter takes that value",
						// with the value dimensional - the same reading a field substitution has, and
						// the one that makes expr(p=2*bar) come out as 2*bar. The unit is exactly 1 for
						// a dimensionless parameter, so nothing about those changes.
						return globalparams.at(fname) / gp.get_struct().cme->get_unit();
					}
					else
						return inp.map(*this);
				}
				else
					return inp.map(*this);
			}
		};

		GiNaC::ex subs_fields(const GiNaC::ex &arg, const std::map<std::string, GiNaC::ex> &fields, const std::map<std::string, GiNaC::ex> &nondimfields, const std::map<std::string, GiNaC::ex> &globalparams)
		{
			ReplaceFieldsAndSubfields repl(fields, nondimfields, globalparams);
			DrawUnitsOutOfSubexpressions uos(NULL); // Re-normalizes any subexpression()-wrapped unit factors after substitution (defined in codegen.cpp)
			return uos(repl(arg));
		}

		// GiNaC map_function replacing every GlobalParameterWrapper leaf by its current value as a plain double (as opposed
		// to ReplaceGlobalParamsByCurrentValues above, which is functionally identical -- both exist for use in slightly
		// different substitution pipelines, see eval_to_double/eval_to_complex below)
		class GlobalParamsToDouble : public GiNaC::map_function
		{
		protected:
		public:
			GiNaC::ex operator()(const GiNaC::ex &inp) override
			{
				if (is_a<GiNaCGlobalParameterWrapper>(inp))
				{
					const GiNaCGlobalParameterWrapper &gp = ex_to<GiNaCGlobalParameterWrapper>(inp);
					return gp.get_struct().cme->value();
				}
				else
					return inp.map(*this);
			}
		};

		// Forces "inp" (with all global parameters substituted by their current values) to a plain double. If straightforward
		// evalf() does not yield a bare numeric (typically because the expression still carries left-over unit symbols that
		// happen to cancel out only after being regrouped), falls back to explicitly collecting the base units via
		// collect_base_units() and re-evaluating factor*unit*rest -- this succeeds whenever the units genuinely cancel,
		// and only then is the value considered a valid dimensionless double.
		double eval_to_double(const GiNaC::ex &inp)
		{
			GlobalParamsToDouble expand_params;
			DrawUnitsOutOfSubexpressions uos(NULL);
			GiNaC::ex gpsubst = uos(expand_params(inp));
			GiNaC::ex v = GiNaC::evalf(gpsubst);
			if (GiNaC::is_a<GiNaC::numeric>(v))
			{
				return GiNaC::ex_to<GiNaC::numeric>(v).to_double();
			}
			else
			{
				// There might be units which have not been cancelled out
				GiNaC::ex factor, unit, rest;
			    if (expressions::collect_base_units(inp, factor, unit, rest))
				{
					GiNaC::ex inp2=factor * unit * expressions::subexpression(rest);
					gpsubst = uos(expand_params(inp2));
					v = GiNaC::evalf(gpsubst);
					if (GiNaC::is_a<GiNaC::numeric>(v))
					{
						return GiNaC::ex_to<GiNaC::numeric>(v).to_double();
					}
				}
				std::ostringstream oss;
				oss << "Cannot cast the following into a double: " << v;
				throw_runtime_error(oss.str());
			}
		}

		// Like eval_to_double, but returns a complex<double> (real+imag from the resulting GiNaC::numeric); does not attempt
		// the unit-collection fallback that eval_to_double does
		std::complex<double> eval_to_complex(const GiNaC::ex &inp)
		{
			GlobalParamsToDouble expand_params;
			DrawUnitsOutOfSubexpressions uos(NULL);
			GiNaC::ex gpsubst = uos(expand_params(inp));
			GiNaC::ex v = GiNaC::evalf(gpsubst);
			if (GiNaC::is_a<GiNaC::numeric>(v))
			{
				GiNaC::numeric n = GiNaC::ex_to<GiNaC::numeric>(v);
				return std::complex<double>(n.real().to_double(), n.imag().to_double());
			}
			else
			{
				std::ostringstream oss;
				oss << "Cannot cast the following into a complex: " << v;
				throw_runtime_error(oss.str());
			}
		}

		/////////////////

		// eval_func for minimize_functional_derivative(F, only_wrto, flags, coordsys): implements weak-form assembly for
		// energy-/functional-minimization formulations, i.e. automatically generates the weak residual contributions
		// corresponding to dF/d(field) = 0 for every field the functional F depends on (or, if "only_wrto" is a nonempty
		// list, restricted to just those given field/shape-expansion expressions).
		//
		// For each relevant nodal degree of freedom (found via get_all_shape_expansions_in), it:
		//   1) computes the (Gateaux/functional) derivative of F w.r.t. that single shape expansion, using a dummy symbol
		//      substitution trick (F_dummy = F with the shape expansion replaced by a fresh symbol, then differentiate
		//      w.r.t. that symbol, then substitute back) so that GiNaC's ordinary differentiation machinery can be used
		//      even though shape expansions are not plain symbols;
		//   2) builds that field's associated test function (optionally multiplied by its dimensional test_scale, if flag
		//      bit 64/dim_testfunc is set);
		//   3) adds weak(dF, testfunction, flags, coordsys) to the accumulated residual.
		// Several shape-expansion configurations are explicitly rejected as unsupported (time history, expansion mode,
		// nodal-coordinate derivatives, derived/Hessian-excluded shape expansions, time derivatives) since minimizing
		// w.r.t. those does not have a well-defined meaning here.
		static ex minimize_functional_derivative_eval(const ex &F, const ex &only_wrto, const ex &flags, const ex &coordsys)
		{
			if (need_to_hold(F) || need_to_hold(only_wrto) || need_to_hold(flags) || need_to_hold(coordsys))
				return minimize_functional_derivative(F, only_wrto, flags, coordsys).hold();


			int flag = GiNaC::ex_to<GiNaC::numeric>(flags).to_int();
			bool dim_testfunc=flag & 64;


			if (!__current_code)
				throw_runtime_error("Cannot use functional minimization outside of a code generation");

			GiNaC::lst wrto;
			if (GiNaC::is_a<GiNaC::lst>(only_wrto) && only_wrto.nops() > 0)
			{
				std::set<pyoomph::ShapeExpansion> wrto_set;
				std::cout << "NOPS " << only_wrto.nops() << std::endl;
				for (unsigned i = 0; i < only_wrto.nops(); i++)
				{
					//std::cout << "NOP " <<i << " of NOPS " << only_wrto.nops()<< " : " << only_wrto.op(i) << std::endl;
					//std::cout << "GETTING SHAPES IN " << only_wrto.op(i) << std::endl;
					for (const pyoomph::ShapeExpansion & se:  __current_code->get_all_shape_expansions_in(only_wrto.op(i)))
					{
						
						GiNaC::GiNaCShapeExpansion gse(se);
						//std::cout << "  SHAPE  " << gse << " IN " << only_wrto.op(i) << " SET COUNT " << wrto_set.count(se) << std::endl;
						if (!wrto_set.count(se))
						{
							//std::cout << "  ADDING SHAPE  " << gse << " IN " << only_wrto.op(i) << std::endl;
							//std::cout << "SHAPE " << gse << std::endl;
							wrto.append(gse);
							wrto_set.insert(se);
						}
					}					
				}
				
			}
			else
			{
				for (const pyoomph::ShapeExpansion & se:  __current_code->get_all_shape_expansions_in(F))
				{
					wrto.append(GiNaC::GiNaCShapeExpansion(se));
				}
			}
			//std::cout << "Minimizing " << F << " wrt " << wrto << std::endl;
			GiNaC::ex res = 0;
			GiNaC::symbol derive_dummy("__dummy__for_minimization");
			for (const GiNaC::ex& wrt_ex : wrto)
			{
				if (is_a<GiNaCShapeExpansion>(wrt_ex))
				{
					const GiNaCShapeExpansion &se = ex_to<GiNaCShapeExpansion>(wrt_ex);
					const pyoomph::ShapeExpansion sexp=se.get_struct();
					if (sexp.time_history_index!=0) throw_runtime_error("Cannot minimize wrt a time history");
					if (sexp.expansion_mode!=0) throw_runtime_error("Cannot minimize wrt an expansion mode");
					if (sexp.nodal_coord_dir!=-1 || sexp.nodal_coord_dir2!=-1) throw_runtime_error("Cannot minimize wrt a nodal coordinate derivative");
					if (sexp.is_derived) throw_runtime_error("Cannot minimize wrt a derived shape expansion");
					if (sexp.is_derived_other_index) throw_runtime_error("Cannot minimize wrt a derived shape expansion with respect to another index");
					if (sexp.no_jacobian || sexp.no_hessian) throw_runtime_error("Cannot minimize wrt a shape expansion with no_jacobian or no_hessian");
					if (sexp.dt_order!=0) throw_runtime_error("Cannot minimize wrt a shape expansion with a time derivative");
					// TODO: This should be possible for e.g. bulk domain -> bulk test function
					//if (sexp.field->get_space()->get_code()!=__current_code) throw_runtime_error("Cannot minimize wrt a shape expansion from another domain");

					//std::cout << "Minimizing wrt " << se << std::endl;					
					GiNaC::ex F_dummy = F.subs(wrt_ex == derive_dummy);
					GiNaC::ex dF = GiNaC::diff(F_dummy, derive_dummy).subs(derive_dummy == wrt_ex);
//					std::cout << " dF " << dF << std::endl;					
					pyoomph::TestFunction testfunc(sexp.field,sexp.basis);
					GiNaC::ex tf=0+GiNaC::GiNaCTestFunction(testfunc);
					if (dim_testfunc)
					{
						//throw_runtime_error("Dimensional test function here");
						std::string id=sexp.field->get_name();
						if (!pyoomph::__field_name_cache.count(id)) pyoomph::__field_name_cache.insert(std::make_pair(id,GiNaC::realsymbol(id)));						
	  	  				GiNaC::GiNaCPlaceHolderResolveInfo ri(pyoomph::PlaceHolderResolveInfo(NULL,std::vector<std::string>{"domain:"+sexp.basis->get_space()->get_code()->get_full_domain_name()}));						
						tf*=(0+pyoomph::expressions::test_scale(pyoomph::__field_name_cache[id],ri));
					}
					//std::cout << "dF " << dF << std::endl;
					res = res + weak(dF,tf,flags,coordsys);
				}
				else
				{
					std::ostringstream oss;
					oss << "Cannot minimize wrt " << wrt_ex;
					throw_runtime_error(oss.str());
				}
			}



			return res;
		}

		
		REGISTER_FUNCTION(minimize_functional_derivative, eval_func(minimize_functional_derivative_eval).set_return_type(GiNaC::return_types::commutative))

	}

}
