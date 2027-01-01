/*================================================================================
pyoomph - a multi-physics finite element framework based on oomph-lib and GiNaC
Copyright (C) 2021-2027  Christian Diddens, Duarte Rocha & Maxim de Wildt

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
#include <nanobind/stl/pair.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/complex.h>
#include <nanobind/stl/function.h>
namespace nb = nanobind;

#include <memory>
#include <functional>

#include "nb_array_utils.hpp"
#include "mesh_handle.hpp"

#include "../mesh.hpp"
#include "../nodes.hpp"
#include "../meshtemplate.hpp"
#include "../refinement_coupling.hpp"
#include "../problem.hpp"
#include "../elements.hpp"
#include "../elements_concrete.hpp"
#include "../mesh1d.hpp"
#include "../mesh2d.hpp"
#include "../mesh3d.hpp"
#include "../tracers.hpp"

namespace pyoomph
{

	// Base class for a curved boundary/interface entity that can be subclassed from Python
	// (see pyoomph::MeshTemplateCurvedEntity in ../meshtemplate.hpp). The C++ side works with
	// oomph::Vector<double>, but Python users typically want to work with numpy arrays, so this
	// class converts between std::vector<double> (used by parametric_to_position/position_to_parametric,
	// which is what the C++ core calls) and nb::ndarray<nb::numpy, double> (used by the virtual functions
	// parametric_to_pos/pos_to_parametric/ensure_periodicity, which are the ones a Python subclass overrides).
	class PyMeshTemplateCurvedEntity : public MeshTemplateCurvedEntity
	{
	public:
		using MeshTemplateCurvedEntity::MeshTemplateCurvedEntity;
		// Maps a parametric coordinate (e.g. arc length) to a Cartesian position. To be overridden in Python.
		virtual void parametric_to_pos(const unsigned &t, const nb::ndarray<nb::numpy, double> &param, nb::ndarray<nb::numpy, double> &pos)
		{
			throw_runtime_error("parametric_to_pos not specialised");
		}
		// Maps a Cartesian position back to a parametric coordinate. To be overridden in Python.
		virtual void pos_to_parametric(const unsigned &t, const nb::ndarray<nb::numpy, double> &pos, nb::ndarray<nb::numpy, double> &param)
		{
			throw_runtime_error("pos_to_parametric not specialised");
		}
		// Converts the std::vector<double> position used on the C++ side into a numpy array before
		// delegating to the (potentially Python-overridden) parametric_to_pos.
		void parametric_to_position(const unsigned &t, const std::vector<double> &parametric, std::vector<double> &position) override
		{
			std::vector<double> position_copy(position);
			auto parr = vector_to_ndarray(position_copy);
			auto paramarr = vector_to_ndarray(parametric);
			parametric_to_pos(t, paramarr, parr);
			for (unsigned int i = 0; i < position.size(); i++)
			{
				position[i] = parr.data()[i];
			}
		}
		// Converts the std::vector<double> position used on the C++ side into a numpy array before
		// delegating to the (potentially Python-overridden) pos_to_parametric.
		void position_to_parametric(const unsigned &t, const std::vector<double> &position, std::vector<double> &parametric) override
		{
			std::vector<double> parametric_copy(parametric);
			auto parr = vector_to_ndarray(parametric_copy);
			auto posarr = vector_to_ndarray(position);
			pos_to_parametric(t, posarr, parr);
			for (unsigned int i = 0; i < parametric.size(); i++)
			{
				parametric[i] = parr.data()[i];
			}
		}

		// Adjusts a batch of parametric coordinates so that they lie within a canonical periodic range
		// (relevant e.g. for closed curves where the parametrisation wraps around). To be overridden in Python.
		virtual void ensure_periodicity(nb::ndarray<nb::numpy, double> &parametrics)
		{
		}

		// Combines the parametric coordinates of a facet's vertices, weighted, into the parametric
		// coordinate of the blended point. Override in Python when a plain weighted sum is not the right
		// rule -- e.g. when the coordinate is a direction that has to be renormalised after averaging.
		// `weights` has one entry per row of `params`, and the result is written into `result`.
		virtual void blend(const nb::ndarray<nb::numpy, double> &weights,
						   const nb::ndarray<nb::numpy, double> &params,
						   nb::ndarray<nb::numpy, double> &result)
		{
			// Default: the weighted sum, matching MeshTemplateCurvedEntity::blend_parametric.
			const size_t nk = weights.shape(0), nd = result.shape(0);
			for (size_t i = 0; i < nd; i++) result.data()[i] = 0.0;
			for (size_t k = 0; k < nk; k++)
				for (size_t i = 0; i < nd; i++)
					result.data()[i] += weights.data()[k] * params.data()[k * nd + i];
		}

		// Marshals to numpy and back around the (potentially Python-overridden) blend().
		void blend_parametric(const std::vector<double> &weights, const std::vector<std::vector<double>> &params,
							  std::vector<double> &result) override
		{
			const size_t nk = params.size();
			const size_t nd = get_parametric_dimension();
			result.assign(nd, 0.0);
			if (!nk) return;
			double *wbuf = new double[nk];
			double *pbuf = new double[nk * nd];
			for (size_t k = 0; k < nk; k++)
			{
				wbuf[k] = (k < weights.size() ? weights[k] : 0.0);
				for (size_t i = 0; i < nd; i++) pbuf[k * nd + i] = (i < params[k].size() ? params[k][i] : 0.0);
			}
			double *rbuf = new double[nd];
			for (size_t i = 0; i < nd; i++) rbuf[i] = 0.0;
			nb::capsule wown(wbuf, [](void *p) noexcept { delete[] (double *) p; });
			nb::capsule pown(pbuf, [](void *p) noexcept { delete[] (double *) p; });
			nb::capsule rown(rbuf, [](void *p) noexcept { delete[] (double *) p; });
			nb::ndarray<nb::numpy, double> warr(wbuf, {nk}, wown);
			nb::ndarray<nb::numpy, double> parr(pbuf, {nk, nd}, pown);
			nb::ndarray<nb::numpy, double> rarr(rbuf, {nd}, rown);
			blend(warr, parr, rarr);
			for (size_t i = 0; i < nd; i++) result[i] = rarr.data()[i];
		}

		// Converts a batch of parametric coordinates into a 2d numpy array, calls the (potentially
		// Python-overridden) ensure_periodicity, and writes the result back.
		void apply_periodicity(std::vector<std::vector<double>> &parametric) override
		{
			if (parametric.empty())
				return;
			size_t d1 = parametric.size(), d2 = parametric[0].size();
			double *buf = new double[d1 * d2];
			for (unsigned int i = 0; i < parametric.size(); i++)
			{
				for (unsigned int j = 0; j < parametric[i].size(); j++)
				{
					buf[i * d2 + j] = parametric[i][j];
				}
			}
			nb::capsule owner(buf, [](void *p) noexcept { delete[] (double *) p; });
			nb::ndarray<nb::numpy, double> parr(buf, {d1, d2}, owner);
			ensure_periodicity(parr);
			for (unsigned int i = 0; i < parametric.size(); i++)
			{
				for (unsigned int j = 0; j < parametric[i].size(); j++)
				{
					parametric[i][j] = buf[i * d2 + j];
				}
			}
		};
	};

	// nanobind trampoline forwarding the virtual functions of PyMeshTemplateCurvedEntity to
	// Python method overrides (this is what actually gets registered as the base class for
	// "MeshTemplateCurvedEntity" exposed to Python).
	class PyMeshTemplateCurvedEntityTrampoline : public PyMeshTemplateCurvedEntity
	{
	public:
		NB_TRAMPOLINE(PyMeshTemplateCurvedEntity, 4);

		void pos_to_parametric(const unsigned &t, const nb::ndarray<nb::numpy, double> &pos, nb::ndarray<nb::numpy, double> &param) override
		{
			NB_OVERRIDE(pos_to_parametric, t, pos, param);
		}

		void parametric_to_pos(const unsigned &t, const nb::ndarray<nb::numpy, double> &param, nb::ndarray<nb::numpy, double> &pos) override
		{
			NB_OVERRIDE(parametric_to_pos, t, param, pos);
		}

		void ensure_periodicity(nb::ndarray<nb::numpy, double> &parametrics) override
		{
			NB_OVERRIDE(ensure_periodicity, parametrics);
		}

		void blend(const nb::ndarray<nb::numpy, double> &weights, const nb::ndarray<nb::numpy, double> &params,
				   nb::ndarray<nb::numpy, double> &result) override
		{
			NB_OVERRIDE(blend, weights, params, result);
		}
	};

	// nanobind trampoline allowing Python subclasses of MeshTemplate (the base class used to define
	// a mesh geometry, see pyoomph.meshes.mesh.MeshTemplate) to override the connection-finding logic
	// for opposite interfaces and the reset routine used when the mesh is rebuilt.
	class PyMeshTemplateTrampoline : public MeshTemplate
	{
	public:
		NB_TRAMPOLINE(MeshTemplate, 2);
		void _add_opposite_interface_connection(const std::string &sideA, const std::string &sideB) override
		{
			NB_OVERRIDE(_add_opposite_interface_connection, sideA, sideB);
		}
		void reset() override
		{
			// The Python-facing binding for this hook is named "_reset", not "reset" (see
			// .def("_reset", &pyoomph::MeshTemplate::reset, ...) below) - plain NB_OVERRIDE(reset)
			// would look up a Python attribute literally named "reset", which is never bound
			// anywhere, so it always failed with "get_trampoline(...): lookup failed!" for any
			// Python subclass, even ones that correctly override _reset(). Must use
			// NB_OVERRIDE_NAME to look up the actual bound name instead.
			NB_OVERRIDE_NAME("_reset", reset);
		}
	};

}

// --- MeshHandle machinery ---------------------------------------------------------------
// See mesh_handle.hpp for MeshHandleBase itself and why it exists (nanobind cannot safely cast
// across pyoomph::Mesh's virtual inheritance chain). The concrete MeshHandle<T> wrappers and the
// mesh_method/oomph_mesh_method/handle_method adapters below are only needed here.

template <class T>
class MeshHandle : public MeshHandleBase
{
public:
	std::unique_ptr<T> obj;
	// Qualified in both: neither a constructor nor a destructor can dispatch to an override, and
	// the registry must be keyed by exactly this handle's own mesh pointer in either direction.
	MeshHandle() : obj(new T())
	{
		pyoomph_mesh_handle_registry()[MeshHandle::mesh()] = this;
	}
	~MeshHandle() override
	{
		pyoomph_mesh_handle_registry().erase(MeshHandle::mesh());
	}
	T *get() const { return obj.get(); }
	pyoomph::Mesh *mesh() const override { return dynamic_cast<pyoomph::Mesh *>(obj.get()); }
	oomph::Mesh *oomph_mesh() const override { return dynamic_cast<oomph::Mesh *>(obj.get()); }
	void _destroy_now() override
	{
		if (obj)
		{
			pyoomph_mesh_handle_registry().erase(mesh());
			obj.reset();
		}
	}
};

using TemplatedMeshBase1dHandle = MeshHandle<pyoomph::TemplatedMeshBase1d>;
using TemplatedMeshBase2dHandle = MeshHandle<pyoomph::TemplatedMeshBase2d>;
using TemplatedMeshBase3dHandle = MeshHandle<pyoomph::TemplatedMeshBase3d>;
using InterfaceMeshHandle = MeshHandle<pyoomph::InterfaceMesh>;
using ODEStorageMeshHandle = MeshHandle<pyoomph::ODEStorageMesh>;

// Adapts a callable or pointer-to-member-function expecting (T*, Args...) as its first parameter
// into one usable directly as an nb::class_<MeshHandleBase (or MeshHandle<T>)> method, converting
// the handle to the right T* via "Getter" (a pointer-to-member-function of Handle, e.g.
// &MeshHandleBase::mesh, evaluated with a real dynamic_cast at call time; see mesh_handle.hpp for
// why this is needed instead of just letting nanobind cast between the registered types directly).
//
// nanobind inspects the exact (non-template) signature of whatever is passed to .def(...), so
// these cannot just be a single generic (auto&&...) lambda -- that has no fixed signature nanobind
// could bind. Instead, each is a pair of overloads disambiguated by ordinary C++ overload
// resolution: one directly matching "f is a pointer-to-member-function of T" (e.g.
// &pyoomph::Mesh::nelement, where self is implicit), and a generic fallback for any other callable
// (e.g. a lambda explicitly declaring T* as its first parameter), which peels off that first
// parameter's type via decltype(&F::operator()) and replaces it with the handle.
template <typename Handle, auto Getter, typename T, typename R, typename... Args>
auto handle_method_for(R (T::*f)(Args...))
{
	return [f](Handle *h, Args... args) -> R
	{ return (((h->*Getter)())->*f)(args...); };
}
template <typename Handle, auto Getter, typename T, typename R, typename... Args>
auto handle_method_for(R (T::*f)(Args...) const)
{
	return [f](Handle *h, Args... args) -> R
	{ return (((h->*Getter)())->*f)(args...); };
}
template <typename Handle, auto Getter, typename F, typename C, typename R, typename Self, typename... Args>
auto handle_method_impl(F f, R (C::*)(Self, Args...) const)
{
	return [f](Handle *h, Args... args) -> R
	{ return f((h->*Getter)(), args...); };
}
template <typename Handle, auto Getter, typename F, typename C, typename R, typename Self, typename... Args>
auto handle_method_impl(F f, R (C::*)(Self, Args...))
{
	return [f](Handle *h, Args... args) mutable -> R
	{ return f((h->*Getter)(), args...); };
}
template <typename Handle, auto Getter, typename F>
auto handle_method_for(F f)
{
	return handle_method_impl<Handle, Getter>(f, &F::operator());
}

template <typename T, typename R, typename... Args>
auto mesh_method(R (T::*f)(Args...)) { return handle_method_for<MeshHandleBase, &MeshHandleBase::mesh>(f); }
template <typename T, typename R, typename... Args>
auto mesh_method(R (T::*f)(Args...) const) { return handle_method_for<MeshHandleBase, &MeshHandleBase::mesh>(f); }
template <typename F>
auto mesh_method(F f) { return handle_method_for<MeshHandleBase, &MeshHandleBase::mesh>(f); }

template <typename T, typename R, typename... Args>
auto oomph_mesh_method(R (T::*f)(Args...)) { return handle_method_for<MeshHandleBase, &MeshHandleBase::oomph_mesh>(f); }
template <typename T, typename R, typename... Args>
auto oomph_mesh_method(R (T::*f)(Args...) const) { return handle_method_for<MeshHandleBase, &MeshHandleBase::oomph_mesh>(f); }
template <typename F>
auto oomph_mesh_method(F f) { return handle_method_for<MeshHandleBase, &MeshHandleBase::oomph_mesh>(f); }

// Same idea as mesh_method/oomph_mesh_method above, but for methods specific to one concrete
// mesh kind (e.g. TemplatedMeshBase1d::setup_tree_forest): adapts a callable/pointer-to-member
// expecting (T*, Args...) into one usable directly on nb::class_<MeshHandle<T>>.
template <typename Handle, typename F>
auto handle_method(F f)
{
	return handle_method_for<Handle, &Handle::get>(f);
}

using namespace nanobind::literals;

static nb::class_<oomph::Data> *py_decl_OomphData = NULL;
static nb::class_<MeshHandleBase> *py_decl_MeshHandleBase = NULL;
static nb::class_<oomph::GeneralisedElement> * py_decl_GeneralisedElement =NULL;
// Pre-declares the classes that are mutually referenced further down (e.g. Node derives from
// OomphData, and several methods on OomphGeneralisedElement/Mesh return Node/Mesh pointers),
// so that these forward declarations can be filled in with their methods later in PyReg_Mesh.
// Note: oomph::Mesh/pyoomph::Mesh are no longer separately exposed to Python -- MeshHandleBase
// (registered under the historical name "Mesh") takes their place; see the MeshHandle machinery
// above for why.
void PyDecl_Mesh(nb::module_ &m)
{
	py_decl_OomphData = new nb::class_<oomph::Data>(m, "OomphData", "Base class of oomph-lib for a container of nodal/internal/external double values that can be pinned (Dirichlet-constrained) or free (unknowns of the linear system)");
	py_decl_MeshHandleBase = new nb::class_<MeshHandleBase>(m, "Mesh", "pyoomph's extended mesh class, adding e.g. boundary handling, error estimation control and (de)serialization on top of oomph-lib's mesh class");
	py_decl_GeneralisedElement=new nb::class_<oomph::GeneralisedElement>(m, "OomphGeneralisedElement", "Base class of oomph-lib for any element (bulk, interface, ODE, ...) that contributes degrees of freedom and residuals/Jacobians to a problem");
}

void PyReg_Mesh(nb::module_ &m)
{
	// The bit values of GeneralisedElement._get_block_flags(). Kept in sync with the
	// JACOBIAN_BLOCK_* macros in src/jitbridge.h, which the generated element code uses by name.
	m.attr("JACOBIAN_BLOCK_SYMMETRIC") = (int)JACOBIAN_BLOCK_SYMMETRIC;
	m.attr("JACOBIAN_BLOCK_ANTISYMMETRIC") = (int)JACOBIAN_BLOCK_ANTISYMMETRIC;
	m.attr("JACOBIAN_BLOCK_CONSTANT") = (int)JACOBIAN_BLOCK_CONSTANT;
	m.attr("JACOBIAN_BLOCK_CONSTANT_FIXED_DT") = (int)JACOBIAN_BLOCK_CONSTANT_FIXED_DT;

	nb::class_<pyoomph::MeshTemplateCurvedEntity>(m, "MeshTemplateCurvedEntityBase")
		.def_static("load_from_strings", &pyoomph::MeshTemplateCurvedEntity::load_from_strings)
		.def("get_information_string", &pyoomph::MeshTemplateCurvedEntity::get_information_string)
		.def("get_pos_from_parametric", &pyoomph::MeshTemplateCurvedEntity::parametric_to_position)
		.def("get_parametric_from_pos", &pyoomph::MeshTemplateCurvedEntity::position_to_parametric)
		.def("get_parametric_dimension", &pyoomph::MeshTemplateCurvedEntity::get_parametric_dimension, "Number of components a parametric coordinate of this entity has")
		.def("get_intrinsic_dimension", &pyoomph::MeshTemplateCurvedEntity::get_intrinsic_dimension, "Dimension of the entity as a manifold (1 for a curve, 2 for a surface). May be smaller than the parametric dimension when the chart is deliberately redundant, e.g. a sphere charted by a unit normal")
		.doc()="A generic class representing a relation for a curved boundary representation";

	// The constructor takes the center and the two end points of the arc (see meshtemplate.hpp); the names
	// "point_on_circle"/"tangent" used here before described the CurvedEntityCylinderArc below, not this class.
	nb::class_<pyoomph::CurvedEntityCircleArc, pyoomph::MeshTemplateCurvedEntity>(m, "CurvedEntityCircleArc", "A curved entity representing an arc of a circle, defined by its center and the two end points of the arc. It charts the circle by the polar angle around the center.")
		.def(nb::init<const std::vector<double> &, const std::vector<double> &, const std::vector<double> &>(), nb::arg("center"), nb::arg("start_point"), nb::arg("end_point"));

	nb::class_<pyoomph::CurvedEntityCylinderArc, pyoomph::MeshTemplateCurvedEntity>(m, "CurvedEntityCylinderArc", "A curved entity representing an arc on the mantle of a cylinder, defined by its axis, a point on the cylinder and a tangent direction")
		.def(nb::init<const std::vector<double> &, const std::vector<double> &, const std::vector<double> &>(), nb::arg("axis"), nb::arg("point_on_cylinder"), nb::arg("tangent"));

	nb::class_<pyoomph::CurvedEntityCatmullRomSpline, pyoomph::MeshTemplateCurvedEntity>(m, "CurvedEntityCatmullRomSpline", "A curved entity interpolating a given set of points by a Catmull-Rom spline")
		.def(nb::init<const std::vector<std::vector<double>> &>(), nb::arg("points"));

	// The parametric coordinate is the outward unit normal, so no orientation is required; `tangent` is
	// accepted and ignored so that existing callers keep working.
	nb::class_<pyoomph::CurvedEntitySpherePart, pyoomph::MeshTemplateCurvedEntity>(m, "CurvedEntitySpherePart", "A curved entity representing a part of a sphere, defined by its center and a point on the sphere")
		.def(nb::init<const std::vector<double> &, const std::vector<double> &, const std::vector<double> &>(), nb::arg("center"), nb::arg("point_on_sphere"), nb::arg("tangent") = std::vector<double>());

	// Trampoline-backed base class allowing users to implement custom curved boundary shapes directly in Python
	// by subclassing MeshTemplateCurvedEntity and overriding pos_to_parametric/parametric_to_pos/ensure_periodicity.
	nb::class_<pyoomph::PyMeshTemplateCurvedEntity, pyoomph::PyMeshTemplateCurvedEntityTrampoline, pyoomph::MeshTemplateCurvedEntity>(m, "MeshTemplateCurvedEntity", "Base class to implement a custom curved boundary representation in Python")
		.def(nb::init<unsigned>(), nb::arg("num_parameters"))
      .def("pos_to_parametric",&pyoomph::PyMeshTemplateCurvedEntity::pos_to_parametric, nb::arg("t"),nb::arg("pos"),nb::arg("param"), "Maps a Cartesian position to a parametric coordinate. To be implemented by the Python subclass")
      .def("parametric_to_pos",&pyoomph::PyMeshTemplateCurvedEntity::parametric_to_pos,nb::arg("t"),nb::arg("param"),nb::arg("pos"), "Maps a parametric coordinate to a Cartesian position. To be implemented by the Python subclass")
      .def("ensure_periodicity",&pyoomph::PyMeshTemplateCurvedEntity::ensure_periodicity,nb::arg("param"), "Adjusts a batch of parametric coordinates to lie within a canonical periodic range. Can be implemented by the Python subclass if the parametrisation is periodic")
      .def("blend",&pyoomph::PyMeshTemplateCurvedEntity::blend,nb::arg("weights"),nb::arg("params"),nb::arg("result"), "Combines a facet's parametric coordinates, weighted, into the blended point's parametric coordinate. Defaults to the weighted sum; override when that is not the right rule for this parametrisation (e.g. a direction that must be renormalised after averaging)");



	nb::class_<pyoomph::LagrZ2ErrorEstimator>(m, "Z2ErrorEstimator", "Zienkiewicz-Zhu spatial error estimator used to drive adaptive mesh refinement")
		.def(nb::init<>())
		.def_rw("use_Lagrangian", &pyoomph::LagrZ2ErrorEstimator::use_Lagrangian, "If True, the error is estimated based on the Lagrangian (undeformed) coordinates instead of the Eulerian (current) ones")
		.def_rw("use_local_recovery_frame_in_codim", &pyoomph::LagrZ2ErrorEstimator::use_local_recovery_frame_in_codim,
				"If True (default), the flux recovery on a mesh with a co-dimension (an interface: a curve in 2D, a surface in 3D) is fitted in a patch-local tangent frame instead of in global coordinates. Setting it to False restores the old behaviour, which is singular whenever the interface is not a graph over the first coordinate axes")
		.def_rw("force_local_recovery_frame", &pyoomph::LagrZ2ErrorEstimator::force_local_recovery_frame,
				"If True, the patch-local recovery frame is used even for ordinary bulk meshes, where it is only a conditioning improvement (it recovers the same field). Off by default, so that bulk error estimates stay bit-for-bit unchanged")
		.def_rw("normalize_relative", &pyoomph::LagrZ2ErrorEstimator::normalize_relative,
				"How much of the mesh-global flux norm is divided out of the elemental errors: 1 (default) gives the fully relative error each element's share of this mesh's total, 0 the fully absolute one (the raw integrated flux jump, comparable across meshes and adaptation steps but on a scale that needs its own permitted-error thresholds), and values in between divide by norm**normalize_relative, the geometric blend of the two")
		.def_prop_rw(
			"reference_flux_norm", [](pyoomph::LagrZ2ErrorEstimator &self)
			{ return self.reference_flux_norm(); },
			[](pyoomph::LagrZ2ErrorEstimator &self, double v)
			{ self.reference_flux_norm() = v; },
			"Reference norm the elemental errors are divided by. If 0 (default), the mesh's own recovered-flux norm is computed and used, which makes the errors relative to the current solution on that mesh; setting it pins the normalisation, making the errors absolute and comparable across meshes and across adaptation steps");

	py_decl_OomphData->def("set_time_stepper", &oomph::Data::set_time_stepper, nb::arg("time_stepper"), nb::arg("preserve_existing_data"), "Assigns a time stepper to this data object, allocating the required storage for the time history of its values")
		.def("pin", &oomph::Data::pin, nb::arg("value_index"), "Pins (Dirichlet-constrains) the given value index, i.e. removes it from the unknowns of the linear system")
		.def("unpin", &oomph::Data::unpin, nb::arg("value_index"), "Unpins the given value index, i.e. makes it an unknown of the linear system again")
		.def("is_pinned", &oomph::Data::is_pinned, nb::arg("value_index"), "Returns whether the given value index is pinned (Dirichlet-constrained)")
		.def("eqn_number", (long(oomph::Data::*)(const unsigned &) const) & oomph::Data::eqn_number, nb::arg("value_index"), "Returns the global equation number associated with the given value index, or a negative number if it is pinned")
		.def("nvalue", (unsigned(oomph::Data::*)() const) & oomph::Data::nvalue, "Returns the number of values stored in this data object")
		.def("value", (double(oomph::Data::*)(unsigned const &) const) & oomph::Data::value, nb::arg("value_index"), "Returns the current value at the given value index")
		.def("value_at_t", (double(oomph::Data::*)(unsigned const &, unsigned const &) const) & oomph::Data::value, nb::arg("history_index"), nb::arg("value_index"), "Returns the value at the given value index at a previous time level (history_index, with 0 being the current time)")
		.def("ntstorage", &oomph::Data::ntstorage, "Returns the number of history/time levels stored for this data object")
		.def("set_value", (void(oomph::Data::*)(unsigned const &, double const &)) & oomph::Data::set_value, nb::arg("value_index"), nb::arg("value"), "Sets the current value at the given value index")
		.def("set_value_at_t", (void(oomph::Data::*)(unsigned const &, unsigned const &, double const &)) & oomph::Data::set_value, nb::arg("history_index"), nb::arg("value_index"), nb::arg("value"), "Sets the value at the given value index at a previous time level (history_index, with 0 being the current time)");

	

	nb::class_<pyoomph::Node, oomph::Data>(m, "Node", "A mesh node, i.e. a point carrying an Eulerian (and possibly a Lagrangian) position plus the nodal values (degrees of freedom) living there")
		.def("x", (const double &(pyoomph::Node::*)(const unsigned int &) const) & pyoomph::Node::x, nb::arg("coordinate_index"), "Returns the current Eulerian coordinate at the given coordinate index")
		.def("x_at_t", (const double &(pyoomph::Node::*)(const unsigned int &,const unsigned int &) const) & pyoomph::Node::x, nb::arg("history_index"), nb::arg("coordinate_index"), "Returns the Eulerian coordinate at the given coordinate index at a previous time level")
		.def("x_lagr", (const double &(pyoomph::Node::*)(const unsigned int &) const) & pyoomph::Node::xi, nb::arg("coordinate_index"), "Returns the Lagrangian (undeformed/reference) coordinate at the given coordinate index")
		.def("ndim", (unsigned(pyoomph::Node::*)() const) & pyoomph::Node::ndim, "Returns the number of Eulerian coordinate dimensions of this node")
		.def("_interface_topological_id", [](pyoomph::Node *n) -> nb::object
			 {
				 if (!n->has_interface_topological_id()) return nb::none();
				 const std::array<unsigned long long, 2> &id = n->get_interface_topological_id();
				 return nb::make_tuple(id[0], id[1]);
			 }, "The node's cross-domain topological identity as a pair of 64-bit integers, or None if unset. Two domains' nodes on a shared interface carry the same id iff they are the same point of the mesh template's refinement hierarchy; see pyoomph::Node::interface_topological_id")
		.def("set_x", [](pyoomph::Node *n, unsigned const &ind, double const &x)
			 { n->x(ind) = x; }, nb::arg("coordinate_index"), nb::arg("value"), "Sets the current Eulerian coordinate at the given coordinate index")
		.def("set_x_at_t", [](pyoomph::Node *n, unsigned const &t,unsigned const &ind, double const &x)
			 { n->x(t,ind) = x; }, nb::arg("history_index"), nb::arg("coordinate_index"), nb::arg("value"), "Sets the Eulerian coordinate at the given coordinate index at a previous time level")
		.def("set_x_lagr", [](pyoomph::Node *n, unsigned const &ind, double const &x)
			 { n->xi(ind) = x; }, nb::arg("coordinate_index"), nb::arg("value"), "Sets the Lagrangian (undeformed/reference) coordinate at the given coordinate index")
		.def("pin_position", (void(pyoomph::Node::*)(const unsigned &)) & pyoomph::Node::pin_position, nb::arg("coordinate_index"), "Pins the position (i.e. removes it from the unknowns) at the given coordinate index, relevant for moving meshes")
		.def("unpin_position", (void(pyoomph::Node::*)(const unsigned &)) & pyoomph::Node::unpin_position, nb::arg("coordinate_index"), "Unpins the position at the given coordinate index, i.e. makes it a free unknown again, relevant for moving meshes")
		.def("position_is_pinned", (bool(pyoomph::Node::*)(const unsigned &)) & pyoomph::Node::position_is_pinned, nb::arg("coordinate_index"), "Returns whether the position at the given coordinate index is pinned")
		.def("is_hanging", (bool(pyoomph::Node::*)(const int &) const) & pyoomph::Node::is_hanging, "index"_a = -1, "Returns whether this node is a hanging node (i.e. constrained by other nodes due to non-conforming mesh refinement); index=-1 checks all values, otherwise only the given value index")
		.def(
			"get_hanging_masters", [](pyoomph::Node *n, const int &index)
			{
				// Exposes the actual hanging constraint, not just its existence: the (master node, weight)
				// pairs this node's value is interpolated from. Without it a Python-side diagnostic can see
				// THAT two MPI ranks disagree about a hanging node but not HOW, which is exactly the
				// information needed to debug a non-conforming or mis-synchronised hanging set.
				// index=-1 is the geometric/position hang, index>=0 a specific value's own hang slot.
				std::vector<std::pair<pyoomph::Node *, double>> res;
				if (!n->is_hanging(index)) return res;
				oomph::HangInfo *h = n->hanging_pt(index);
				if (!h) return res;
				for (unsigned k = 0; k < h->nmaster(); k++)
					res.push_back(std::make_pair(static_cast<pyoomph::Node *>(h->master_node_pt(k)), h->master_weight(k)));
				return res;
			},
			nb::rv_policy::reference, "index"_a = -1,
			"Returns the hanging constraint of this node as a list of (master node, weight) pairs, or an "
			"empty list if the node does not hang. index=-1 queries the geometric/position hang, index>=0 "
			"the hang of that value index (a C1 field on a C2 element owns its own slot). The weights of a "
			"consistent constraint sum to 1.")
		.def("variable_position_pt", &pyoomph::Node::variable_position_pt, nb::rv_policy::reference, "Returns the underlying oomph-lib Data object storing the (potentially pinned) nodal position")
		.def("is_on_boundary", (bool(pyoomph::Node::*)() const) & pyoomph::Node::is_on_boundary, "Returns whether this node lies on any mesh boundary")
		.def("set_obsolete", &pyoomph::Node::set_obsolete, "Marks this node as obsolete, e.g. after adaptive refinement/unrefinement, so it can be pruned later")
		.def("is_obsolete", &pyoomph::Node::is_obsolete, "Returns whether this node has been marked as obsolete")
		.def("remove_from_boundary",&pyoomph::Node::remove_from_boundary, nb::arg("boundary_index"), "Removes this node from the given mesh boundary")
		.def("add_to_boundary", &pyoomph::Node::add_to_boundary, nb::arg("boundary_index"), "Adds this node to the given mesh boundary")
		//	.def("is_on_boundary_index",(bool (pyoomph::Node::*,const unsigned )() const) &pyoomph::Node::is_on_boundary)
		.def("get_boundary_indices", [](pyoomph::Node *n)
			 {std::set<unsigned> *pt; n->get_boundaries_pt(pt); std::set<unsigned> res; if (pt) {for (auto i : *pt) res.insert(i);}  return res; }, "Returns the set of indices of all mesh boundaries this node is part of")
		.def("additional_value_index", &pyoomph::Node::additional_value_index, nb::arg("interface_id"), "Returns the value index of the additional (interface-only) values associated with the given interface id stored on this node, or -1 if not present")
		.def("set_additional_dof_constraint", [](pyoomph::Node *n, unsigned mode, unsigned index)
			 {
				if (mode==0) n->add_additional_dof_constraint(index, pyoomph::AdditionalDofConstraintMode::CONTINUOUS_BASE_DOF_CONSTRAIN_TO_C1);
				else if (mode==1) n->add_additional_dof_constraint(index, pyoomph::AdditionalDofConstraintMode::INTERFACE_DOF_CONSTRAIN_TO_C1);
				else if (mode==2) n->add_additional_dof_constraint(index, pyoomph::AdditionalDofConstraintMode::POSITION_CONSTRAIN_TO_C1);
				else throw_runtime_error("Unknown additional dof constraint mode");
			 }, nb::arg("mode"), nb::arg("index"), "Adds an additional dof constraint to this node, e.g. to reduce a locally C2 dof to C1; mode=0: CONTINUOUS_BASE_DOF_CONSTRAIN_TO_C1, mode=1: INTERFACE_DOF_CONSTRAIN_TO_C1, mode=2: POSITION_CONSTRAIN_TO_C1")
		.def("remove_additional_dof_constraint", [](pyoomph::Node *n, unsigned mode, unsigned index)
			 {
				if (mode==0) n->remove_additional_dof_constraint(index,pyoomph::AdditionalDofConstraintMode::CONTINUOUS_BASE_DOF_CONSTRAIN_TO_C1);
				else if (mode==1) n->remove_additional_dof_constraint(index,pyoomph::AdditionalDofConstraintMode::INTERFACE_DOF_CONSTRAIN_TO_C1);
				else if (mode==2) n->remove_additional_dof_constraint(index,pyoomph::AdditionalDofConstraintMode::POSITION_CONSTRAIN_TO_C1);
				else throw_runtime_error("Unknown additional dof constraint mode");				
			 }, nb::arg("mode"),nb::arg("index"), "Removes the additional dof constraint associated with the given value index from this node")
							
		.def("flush_additional_dof_constraints", &pyoomph::Node::flush_additional_dof_constraints, "Removes all additional dof constraints previously added to this node")
		.def("set_coordinates_on_boundary",[](pyoomph::Node *self,unsigned boundary_index, std::vector<double> &zeta) {
			oomph::Vector<double> zeta_prime(zeta.size()); for(unsigned int i=0;i<zeta.size();i++){zeta_prime[i]=zeta[i];};
			self->set_coordinates_on_boundary(boundary_index, zeta_prime);
		}, nb::arg("boundary_index"), nb::arg("zeta"), "Sets the intrinsic boundary coordinate(s) zeta of this node on the given mesh boundary")
		.def("get_coordinates_on_boundary",[](pyoomph::Node *self,unsigned boundary_index) {
			oomph::Vector<double> zeta_prime(self->ncoordinates_on_boundary(boundary_index),0);
			self->get_coordinates_on_boundary(boundary_index, zeta_prime);
			std::vector<double> zeta(zeta_prime.size(),0);
			for(unsigned int i=0;i<zeta.size();i++){zeta[i]=zeta_prime[i];};
			return zeta;
		}, nb::arg("boundary_index"), "Returns the intrinsic boundary coordinate(s) zeta of this node on the given mesh boundary")
		.def("is_halo", [](pyoomph::Node *n) -> bool
			 {
		// oomph-lib declares Data::is_halo() only inside OOMPH_HAS_MPI; without MPI nothing is a halo
#ifdef OOMPH_HAS_MPI
			 return n->is_halo();
#else
			 (void)n; return false;
#endif
			 }, "Under --distribute: True if this node is a copy of a node another rank owns")
		.def("_boundary_coordinates_have_been_set_up", [](pyoomph::Node *n)
			 { return n->boundary_coordinates_have_been_set_up(); }, "Diagnostic: True if this node holds boundary-coordinate storage for at least one boundary")
		.def("is_a_copy", [](pyoomph::Node *n)
			 { return n->is_a_copy(); }, "Returns True if this node is a periodic copy of another node, i.e. if it shares that node's values and equation numbers instead of owning any")
		.def("copied_node_pt", [](pyoomph::Node *n)
			 { return dynamic_cast<pyoomph::Node*>(n->copied_node_pt()); }, nb::rv_policy::reference, "Returns the master node this node is a periodic copy of, or None if it is not a copy")
		// Ties a slave node to a master node so they share the same degrees of freedom (used for periodic boundaries).
		// Resolves any pre-existing copy-master relations first and raises an error if that leads to an inconsistency.
		.def("_make_periodic", [](pyoomph::Node *slv, pyoomph::Node *mst, MeshHandleBase *mesh_h)
			 {
	    pyoomph::Mesh *mesh=mesh_h->mesh();
	    pyoomph::Node * imst=mst;
	    if (mst->is_a_copy())
	    {
	     mst=mesh->resolve_copy_master(mst);
	     if (!mst) {throw_runtime_error("Strange.. the master node is already a copy, but it cannot be resolved");}
	    }
	    if (slv->is_a_copy())
	    {
	     pyoomph::Node * omst=mesh->resolve_copy_master(slv);
	     if (mst!=omst)  {
	       if (omst!=slv)
	       {
	        std::ostringstream oss;
	        oss<<std::endl;
	        oss << "SLAVE "; for (unsigned int i=0;i<slv->ndim();i++) oss << slv->x(i) << "  " ; oss<< std::endl;
	        oss << "IMST "; for (unsigned int i=0;i<imst->ndim();i++) oss << imst->x(i) << "  " ; oss<< std::endl;
	        oss << "OMST "; for (unsigned int i=0;i<omst->ndim();i++) oss << omst->x(i) << "  " ; oss<< std::endl;
	        oss << "MST "; for (unsigned int i=0;i<mst->ndim();i++) oss << mst->x(i) << "  " ; oss<< std::endl;	        	        	        	        	        	        	        
	        throw_runtime_error("Inconsistent periodic boundaries:"+oss.str());
	       }
	       else
	       {
	        return;
	       }	      
	      }
	    }
	    slv->make_periodic(mst);
	    mesh->store_copy_master(slv,mst); }, nb::arg("master"), nb::arg("mesh"))
		// Currently disabled: was meant to suppress a node's residual contribution for a specific dof index.
		.def("_nullify_residual_contribution", [](pyoomph::Node *n, pyoomph::DynamicJITCode *for_ci, int index)
			 {
		 throw_runtime_error("Nullified dofs are deactivated for now... Never used so far");
		 /*
		 pyoomph::BoundaryNode* bn=dynamic_cast<pyoomph::BoundaryNode*>(n);
		 if (bn)
		 {
		  if (!bn->nullified_dofs.count(for_ci)) bn->nullified_dofs[for_ci]=std::set<int>();
		  bn->nullified_dofs[for_ci].insert(index);
		 }
		 else throw_runtime_error("Cannot nullify non-boundary nodes");
		 */ })
		.def("is_on_boundary", (bool(pyoomph::Node::*)(unsigned const &) const) & pyoomph::Node::is_on_boundary, nb::arg("boundary_index"), "Returns whether this node lies on the given mesh boundary");

	// oomph::GeneralisedElement is oomph-lib's most generic element base class. Most of the methods
	// exposed here are only meaningful for pyoomph::BulkElementBase (the actual base of all
	// finite elements generated from pyoomph equations), so nearly every binding below does a
	// dynamic_cast to BulkElementBase first and returns a harmless fallback (0/-1/empty container)
	// if the element is of another kind (e.g. a plain oomph-lib element or an ODE element).
	auto &decl_GeneralisedElement = (*py_decl_GeneralisedElement);
	decl_GeneralisedElement
		.def("_debug_hessian", [](oomph::GeneralisedElement *self, std::vector<double> Y, std::vector<std::vector<double>> C, double epsilon) -> double
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) { throw_runtime_error("Not a BulkelementBase"); return 0.0;	   }
			return be->debug_hessian(Y,C,epsilon); }, nb::arg("Y"), nb::arg("C"), nb::arg("epsilon"), "Debugging helper comparing the analytically assembled Hessian against finite differences of the analytical Jacobian. Returns the largest absolute discrepancy; entries exceeding epsilon are printed. Requires Problem.enable_store_local_dof_pt_in_elements() before assign_eqn_numbers() - use Problem.debug_analytic_hessian_by_fd(), which arranges that.")
		.def("get_meshio_type_index", [](oomph::GeneralisedElement *self) -> unsigned int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return -1;
			return be->get_meshio_type_index(); }, "Returns the meshio/VTK cell type index of this element, used when exporting the mesh")
		.def("assemble_hessian_and_mass_hessian",[](oomph::GeneralisedElement *self)
		   {
			  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			  if (!be) { throw_runtime_error("Not a BulkelementBase"); 	   }
			  oomph::RankThreeTensor<double> hess,mhess;
			  be->assemble_hessian_and_mass_hessian(hess,mhess);
			  unsigned n=hess.nindex1();
			  double *hdest = new double[(size_t)n*n*n];
			  double *mdest = new double[(size_t)n*n*n];
			  for (unsigned int i=0;i<n;i++) for (unsigned int j=0;j<n;j++) for (unsigned int k=0;k<n;k++)
			   {
			     hdest[i*n*n+j*n+k]=hess(i,j,k);
			     mdest[i*n*n+j*n+k]=mhess(i,j,k);
			   }
			  nb::capsule howner(hdest, [](void *p) noexcept { delete[] (double *) p; });
			  nb::capsule mowner(mdest, [](void *p) noexcept { delete[] (double *) p; });
			  nb::ndarray<nb::numpy, double> hdata(hdest, {n,n,n}, howner);
			  nb::ndarray<nb::numpy, double> mdata(mdest, {n,n,n}, mowner);
			  return std::make_tuple(hdata,mdata);

		   },"Assembles the (dense) rank-3 Hessian tensor of the residuals with respect to the dofs, and the corresponding mass-matrix Hessian, both as numpy arrays"
		  )
		.def("refinement_level", [](oomph::GeneralisedElement *self) -> unsigned int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0;
			return be->refinement_level(); }, "Returns the refinement level of this element in the adaptive mesh refinement tree (0 for the coarsest/un-refined elements)")
		.def("is_halo", [](oomph::GeneralisedElement *self) -> bool
			 { return pyoomph::element_is_halo(self); },
			 "Whether this element is a halo copy of an element owned by another process. Always False in serial or on a non-distributed mesh. Anything that counts or reduces over elements has to skip these, or every shared element is counted once per process that holds a copy.")
		.def("ncont_interpolated_values", [](oomph::GeneralisedElement *self) -> unsigned int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0;
			return be->ncont_interpolated_values(); }, "Returns the number of continuous (nodally interpolated) fields on this element")
		.def("non_halo_proc_ID", [](oomph::GeneralisedElement *self) -> int
			 {
			#ifdef OOMPH_HAS_MPI
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return -1;
			return be->non_halo_proc_ID();
			#else
			return -1;
			#endif
			}, "In parallel (MPI) runs, returns the rank of the processor that actually owns this element if it is a halo copy, or -1 if it is not a halo element or MPI is disabled")

		.def("set_halo_owner", [](oomph::GeneralisedElement *self,int owner)
			 {
			#ifdef OOMPH_HAS_MPI
			// owner<0 clears the halo mark (this rank owns the element), otherwise this copy becomes a
			// halo of the one on rank `owner`. The element's internal Data follows it: oomph's
			// Mesh::distribute() marks the internal data of every halo element halo, but nothing ever
			// marks it non-halo again, so an element whose ownership moved kept data that claimed the
			// OLD owner - and a dof nobody numbered (an ODE's, after load_balance()).
			if (owner<0) self->set_nonhalo();
			else self->set_halo((unsigned)owner);
			for (unsigned k = 0; k < self->ninternal_data(); k++)
			{
				if (owner<0) self->internal_data_pt(k)->set_nonhalo();
				else self->internal_data_pt(k)->set_halo((unsigned)owner);
			}
			#endif
			}, nb::arg("owner"), "In parallel (MPI) runs, declare who owns this element and its internal data: -1 makes the calling process the owner, any other value marks this copy as a halo of the element on that process")
		.def("set_must_be_kept_as_halo", [](oomph::GeneralisedElement *self,bool halo)
			 {
			#ifdef OOMPH_HAS_MPI
			if (halo) self->set_must_be_kept_as_halo();
			else self->unset_must_be_kept_as_halo();
			#endif
			}, nb::arg("keep_as_halo"), "In parallel (MPI) runs, marks (or unmarks) this element so it is kept as a halo element even if it would otherwise be pruned")
		.def("must_be_kept_as_halo", [](oomph::GeneralisedElement *self) -> bool
			 {
			#ifdef OOMPH_HAS_MPI
			return self->must_be_kept_as_halo();
			#else
			return false;
			#endif
			}, "Returns whether this element is marked to be kept as a halo element even if it would otherwise be pruned")
		.def_prop_ro("_cpp_ptr_address", [](const oomph::GeneralisedElement & self) {
            return reinterpret_cast<uintptr_t>(&self);
        }, "Returns the raw memory address of the underlying C++ object, used internally to identify/hash elements from Python")
		.def("describe_my_dofs", [](oomph::GeneralisedElement *self, std::string in)
			 {
	   std::ostringstream oss;
   	pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	   if (be) be->describe_my_dofs(std::cout,in);
	   return oss.str(); }, nb::arg("indent")="", "Returns a human-readable description of all degrees of freedom of this element, useful for debugging")
		.def("get_nodal_index_by_name", [](oomph::GeneralisedElement *self, pyoomph::Node *n, std::string name) -> int
			 {
	   std::ostringstream oss;
   	pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	   if (!be) return -1;
	   return be->get_nodal_index_by_name(n,name); }, nb::arg("node"), nb::arg("field_name"), "Returns the nodal value index of the given field name at the given node of this element, or -1 if not present")
		.def(
			"get_jit_code", [](oomph::GeneralisedElement *self) -> pyoomph::DynamicJITCode *
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return NULL;
			return be->get_jit_code(); },
			nb::rv_policy::reference, "Returns the JIT-compiled equation code (generated from the Python equation definitions) backing this element")
		.def("get_macro_element_coordinate_at_s",[](oomph::GeneralisedElement *self, std::vector<double> s) -> std::vector<double>
		   {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return {};
			oomph::Vector<double> so(s.size()); for (unsigned int i=0;i<s.size();i++) so[i]=s[i];
			return be->get_macro_element_coordinate_at_s(so);
		   }, nb::arg("s"), "Returns the macro element coordinate corresponding to the local coordinate s of this element, or an empty list if this element has no macro element")
		.def("get_macro_element_position_at_s",[](oomph::GeneralisedElement *self, std::vector<double> s) -> std::vector<double>
		   {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return {};
			oomph::Vector<double> so(s.size()); for (unsigned int i=0;i<s.size();i++) so[i]=s[i];
			return be->get_macro_element_position_at_s(so);
		   }, nb::arg("s"), "Returns the position given by the element's macro element mapping at the local coordinate s (used e.g. for curved/undeformed geometries), or an empty list if this element has no macro element")
		.def("evaluate_local_expression_at_s", [](oomph::GeneralisedElement *self, int index, std::vector<double> s) -> double
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0.0;
			oomph::Vector<double> so(s.size()); for (unsigned int i=0;i<s.size();i++) so[i]=s[i];
			return be->eval_local_expression_at_s(index,so); }, nb::arg("expression_index"), nb::arg("s"), "Evaluates a local (element-defined) expression, identified by its index, at the given local coordinate s")
		.def("evaluate_local_expression_at_midpoint", [](oomph::GeneralisedElement *self, int index) -> double
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0.0;
			return be->eval_local_expression_at_midpoint(index); }, nb::arg("expression_index"), "Evaluates a local (element-defined) expression, identified by its index, at the element's midpoint")
		.def("evaluate_local_expression_at_node_index", [](oomph::GeneralisedElement *self, int index, unsigned node_index) -> double
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0.0;
			return be->eval_local_expression_at_node(index,node_index); }, nb::arg("expression_index"), nb::arg("node_index"), "Evaluates a local (element-defined) expression, identified by its index, at the given local node index")
		.def(
			"node_pt", [](oomph::GeneralisedElement *self, unsigned int i) -> pyoomph::Node *
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return NULL;
			return static_cast<pyoomph::Node*>(be->node_pt(i)); },
			nb::rv_policy::reference, nb::arg("local_node_index"), "Returns the node at the given local node index of this element")
		.def("nodes",[](oomph::GeneralisedElement *self)
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			std::vector<pyoomph::Node*> nodes;
			if (be)
			{
				for (unsigned int i=0;i<be->nnode();i++) nodes.push_back(static_cast<pyoomph::Node*>(be->node_pt(i)));
			}
			return nodes;
			},nb::rv_policy::reference, "Returns the list of all nodes of this element")
		.def("boundary_nodes",[](oomph::GeneralisedElement *self,int boundary_index)
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);			
			std::vector<pyoomph::Node*> nodes;
			if (be)
			{		
				if (boundary_index<0)	
				{
					for (unsigned int i=0;i<be->nnode();i++) if (be->node_pt(i)->is_on_boundary()) nodes.push_back(static_cast<pyoomph::Node*>(be->node_pt(i)));
				}
				else
				{
					for (unsigned int i=0;i<be->nnode();i++) if (be->node_pt(i)->is_on_boundary(boundary_index)) nodes.push_back(static_cast<pyoomph::Node*>(be->node_pt(i)));
				}
			}
			return nodes;
			},nb::rv_policy::reference,nb::arg("boundary_index")=-1, "Returns the list of nodes on the given mesh boundary (or all nodes if boundary_index is negative)")
		.def("boundary_vertex_nodes",[](oomph::GeneralisedElement *self,int boundary_index)
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			std::vector<pyoomph::Node*> nodes;
			if (be)
			{
				for (unsigned int i=0;i<be->nvertex_node();i++) if (be->vertex_node_pt(i)->is_on_boundary(boundary_index)) nodes.push_back(static_cast<pyoomph::Node*>(be->vertex_node_pt(i)));
			}
			return nodes;
			},nb::rv_policy::reference, nb::arg("boundary_index"), "Returns the list of vertex (corner) nodes of this element that lie on the given mesh boundary")
		.def("_connect_periodic_tree",[](oomph::GeneralisedElement *self,oomph::GeneralisedElement *other, int mydir, int otherdir)
			{
				dynamic_cast<pyoomph::BulkElementBase*>(self)->connect_periodic_tree(dynamic_cast<pyoomph::BulkElementBase*>(other),mydir,otherdir);
			}, nb::arg("other_element"), nb::arg("my_direction"), nb::arg("other_direction"), "Connects the refinement trees of this element and another element along the given directions, used to set up periodic boundary conditions on refineable meshes")
		//Returns oomph::Data and value indices for a fields. If use_elemental_indices, it will return (NULL,-1) for elemental node indices that do not have data associated
		.def("get_field_data_list",[](oomph::GeneralisedElement *self, std::string name,bool use_elemental_indices) -> std::vector<std::pair<oomph::Data *,int> >
		   {
			 pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			 if (!be) return {};
			 return be->get_field_data_list(name,use_elemental_indices);
		   },nb::rv_policy::reference, nb::arg("field_name"), nb::arg("use_elemental_indices"), "Returns the list of (Data object, value index) pairs storing the given field for every node/dof of this element")
		.def(
			"opposite_node_pt", [](oomph::GeneralisedElement *self, unsigned int i) -> pyoomph::Node *
			{
			pyoomph::InterfaceElementBase * ie=dynamic_cast<pyoomph::InterfaceElementBase*>(self);
			if (!ie) return NULL;
			return ie->opposite_node_pt(i); },
			nb::rv_policy::reference, nb::arg("local_node_index"), "For an interface element, returns the corresponding node on the opposite side of the interface at the given local node index")
		.def("get_attached_element_equation_mapping", [](oomph::GeneralisedElement *self, std::string which)
		    {
			   pyoomph::InterfaceElementBase * ie=dynamic_cast<pyoomph::InterfaceElementBase*>(self);
			   if (!ie) { throw_runtime_error("Not an interface element"); }
			   return ie->get_attached_element_equation_mapping(which);
		    }, nb::arg("which")
		    )
		.def("set_opposite_interface_element", [](oomph::GeneralisedElement *self, oomph::GeneralisedElement *opp,std::vector<double> offs)
			 {
			pyoomph::InterfaceElementBase * ie=dynamic_cast<pyoomph::InterfaceElementBase*>(self);
			pyoomph::InterfaceElementBase * io=dynamic_cast<pyoomph::InterfaceElementBase*>(opp);
			if (!ie || !io) { throw_runtime_error("Can only connect interface elements this way"); }
			ie->set_opposite_interface_element(io,offs); }, nb::arg("opposite_element"), nb::arg("offset"), "Connects this interface element to the corresponding element on the opposite side of the interface (e.g. for two-sided interfaces), with an optional coordinate offset")
		.def(
			"vertex_node_pt", [](oomph::GeneralisedElement *self, unsigned int i) -> pyoomph::Node *
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return NULL;
			return static_cast<pyoomph::Node*>(be->vertex_node_pt(i)); },
			nb::rv_policy::reference, nb::arg("local_vertex_index"), "Returns the vertex (corner) node at the given local vertex index of this element")
		.def("ndof", [](oomph::GeneralisedElement *self) -> int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) {
			  pyoomph::BulkElementODE0d * ode=dynamic_cast<pyoomph::BulkElementODE0d*>(self);
			  if (ode) return ode->ndof();
			  else return self->ndof();
			}
			return be->ndof(); }, "Returns the number of degrees of freedom (unknowns) of this element")
		.def("eqn_number", [](oomph::GeneralisedElement *self, unsigned int i) -> int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return -1;
			return be->eqn_number(i); }, nb::arg("local_dof_index"), "Returns the global equation number of the given local degree of freedom of this element, or -1 if it is pinned")
		.def("nvertex_node", [](oomph::GeneralisedElement *self) -> unsigned
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0;
			return be->nvertex_node(); }, "Returns the number of vertex (corner) nodes of this element")
		.def("non_vertex_node_indices", [](oomph::GeneralisedElement *self) -> std::vector<unsigned>
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return {};
			return be->non_vertex_node_indices(); }, "Returns the element-local node indices that do not carry a value of the linear (C1/vertex) field space")
		.def_prop_rw(
			"_elemental_error_max_override", [](oomph::GeneralisedElement *self)
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0.0;
			return be->elemental_error_max_override; },
			[](oomph::GeneralisedElement *self, double val)
			{
				pyoomph::BulkElementBase *be = dynamic_cast<pyoomph::BulkElementBase *>(self);
				if (!be)
					return;
				be->elemental_error_max_override = val;
			}, "Per-element override of the maximum permitted spatial error used to drive adaptive mesh refinement; a value of 0 means no override")
		.def("num_Z2_flux_terms", [](oomph::GeneralisedElement *self) -> unsigned int
			 {
	  	pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
		if (!be) return 0;
		else return be->num_Z2_flux_terms(); }, "Returns the number of flux terms used by the Zienkiewicz-Zhu (Z2) spatial error estimator on this element")
		.def(
			"get_bulk_element", [](oomph::GeneralisedElement *self)
			{
	    pyoomph::InterfaceElementBase * ie=dynamic_cast<pyoomph::InterfaceElementBase*>(self);
	    if (!ie) return (oomph::GeneralisedElement*)NULL;
	    else return dynamic_cast<oomph::GeneralisedElement*>(ie->bulk_element_pt()); },
			nb::rv_policy::reference, "For an interface element, returns the adjacent bulk element it is attached to")
		.def(
			"get_opposite_bulk_element", [](oomph::GeneralisedElement *self)
			{
	    pyoomph::InterfaceElementBase * ie=dynamic_cast<pyoomph::InterfaceElementBase*>(self);
	    if (!ie) return (oomph::GeneralisedElement*)NULL;
	    else {
	     pyoomph::InterfaceElementBase * oi=ie->get_opposite_side();
	     if (!oi) return (oomph::GeneralisedElement*)NULL;
	     else return dynamic_cast<oomph::GeneralisedElement*>(oi->bulk_element_pt());
	    } },
			nb::rv_policy::reference, "For an interface element connected to an opposite interface, returns the bulk element attached to that opposite interface element")
		.def(
			"get_opposite_interface_element", [](oomph::GeneralisedElement *self)
			{
	    pyoomph::InterfaceElementBase * ie=dynamic_cast<pyoomph::InterfaceElementBase*>(self);
	    if (!ie) return (oomph::GeneralisedElement*)NULL;
	    else {
	     pyoomph::InterfaceElementBase * oi=ie->get_opposite_side();
	     if (!oi) return (oomph::GeneralisedElement*)NULL;
	     else return dynamic_cast<oomph::GeneralisedElement*>(oi);
	    } },
			nb::rv_policy::reference, "For an interface element connected to an opposite interface, returns the opposite interface element itself")
		.def("get_outline", [](oomph::GeneralisedElement *self,bool lagrangian) -> nb::ndarray<nb::numpy, double>
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be || !be->nnode())
			{
				double *empty = new double[0];
				nb::capsule owner(empty, [](void *p) noexcept { delete[] (double *) p; });
				return nb::ndarray<nb::numpy, double>(empty, {(size_t)0}, owner);
			}
			auto outl=be->get_outline(lagrangian);
			unsigned ndim=be->node_pt(0)->ndim();
			unsigned nnode=outl.size()/ndim;
			double *dest = new double[outl.size()];
			for (unsigned int i=0;i<outl.size();i++) dest[i]=outl[i];
			nb::capsule owner(dest, [](void *p) noexcept { delete[] (double *) p; });
			return nb::ndarray<nb::numpy, double>(dest, {(size_t)ndim,(size_t)nnode}, owner); },nb::arg("lagrangian")=false, "Returns the coordinates of the outline (boundary polygon) of this element as a numpy array, either in Eulerian or (if lagrangian=True) Lagrangian coordinates")
		.def("get_debug_jacobian_info", [](oomph::GeneralisedElement *self)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			oomph::Vector<double> R;
			oomph::DenseMatrix<double> J;
			std::vector<std::string> dofnames;
			be->get_debug_jacobian_info(R,J,dofnames);
			std::vector<double> Rv(R.size()); for (unsigned int i=0;i<R.size();i++) Rv[i]=R[i];
			std::vector<double> Jv(J.ncol()*J.nrow()); for (unsigned int i=0;i<J.nrow();i++) for (unsigned int j=0;j<J.ncol();j++) Jv[J.ncol()*i+j]=J(i,j);
			return std::make_tuple(Rv,Jv,dofnames); }, "Returns the residual vector, (dense, row-major flattened) Jacobian matrix and the names of the degrees of freedom of this element, useful for debugging")
		.def("nnode", [](oomph::GeneralisedElement *self) -> int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0;
			return be->nnode(); }, "Returns the number of nodes of this element")
		.def("get_quality_factor", [](oomph::GeneralisedElement *self) -> double
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 1.0;
			return be->get_quality_factor(); }, "Returns a measure of the geometric quality (shape regularity) of this element, used e.g. to trigger remeshing")
		.def("get_initial_cartesian_nondim_size", [](oomph::GeneralisedElement *self) -> double
			 {
	  	 pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
		 if (!be) return 0.0;
		 return be->initial_cartesian_nondim_size; }, "Returns the non-dimensional element size recorded at the time the element was created")
		.def("set_initial_cartesian_nondim_size", [](oomph::GeneralisedElement *self, double s)
			 {
	  	 pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
		 return be->initial_cartesian_nondim_size=s; }, nb::arg("size"), "Sets the non-dimensional element size recorded at the time the element was created")
		.def("get_initial_quality_factor", [](oomph::GeneralisedElement *self) -> double
			 {
	  	 pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
		 if (!be) return 1.0;
		 return be->initial_quality_factor; }, "Returns the geometric quality factor recorded at the time the element was created")
		.def("set_initial_quality_factor", [](oomph::GeneralisedElement *self, double s)
			 {
	  	 pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
		 return be->initial_quality_factor=s; }, nb::arg("quality_factor"), "Sets the geometric quality factor recorded at the time the element was created")
		.def("get_Eulerian_midpoint", [](oomph::GeneralisedElement *self)
			 {
	  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	  std::vector<double> res;
	  if (!be) return res;
	  oomph::Vector<double> ores=be->get_Eulerian_midpoint_from_local_coordinate();
	  res.resize(ores.size()); for (unsigned int i=0;i<ores.size();i++) res[i]=ores[i];
	  return res; }, "Returns the Eulerian (current) position of the element's midpoint (local coordinate s=0)")
		.def("get_Lagrangian_midpoint", [](oomph::GeneralisedElement *self)
			 {
	  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	  std::vector<double> res;
	  if (!be) return res;
	  oomph::Vector<double> ores=be->get_Lagrangian_midpoint_from_local_coordinate();
	  res.resize(ores.size()); for (unsigned int i=0;i<ores.size();i++) res[i]=ores[i];
	  return res; }, "Returns the Lagrangian (undeformed/reference) position of the element's midpoint (local coordinate s=0)")
		.def("get_current_cartesian_nondim_size", [](oomph::GeneralisedElement *self) -> double
			 {
	  	 pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
		 if (!be) return 0.0;
		 return be->size(); }, "Returns the current non-dimensional size (length/area/volume) of this element")
		.def("nnode_1d", [](oomph::GeneralisedElement *self) -> int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0;
			return be->nnode_1d(); }, "Returns the number of nodes along one edge of this element")
		.def(
			"boundary_node_pt", [](oomph::GeneralisedElement *self, int dir, int index) -> pyoomph::Node *
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return 0;
			return static_cast<pyoomph::Node*>(be->boundary_node_pt(dir,index)); },
			nb::rv_policy::reference, nb::arg("direction"), nb::arg("index"), "Returns the node at the given index along the given local edge/face direction of this element")
		.def("_ode_elem_to_numpy", [](oomph::GeneralisedElement *self)
			 {

			 pyoomph::BulkElementODE0d * ode=dynamic_cast<pyoomph::BulkElementODE0d *>(self);
			 if (!ode) { throw_runtime_error("Not an ODE element"); }
			 unsigned ndata=ode->get_jit_code()->get_func_table()->info_D0.numfields;
			 double *dbuf = new double[ndata];
			 ode->to_numpy(dbuf);
			 nb::capsule owner(dbuf, [](void *p) noexcept { delete[] (double *) p; });
			 nb::ndarray<nb::numpy, double> data(dbuf, {(size_t)ndata}, owner);
			 std::map<std::string,unsigned> field_desc;
			 auto  nfd=ode->get_jit_code()->get_elemental_field_indices();
			 for (auto & nf : nfd)
			 {
				field_desc[nf.first]=nf.second;
			 }
			 return std::make_tuple(data,field_desc); }, "For an ODE (0-dimensional) element, returns its current field values as a numpy array plus a dict mapping field names to indices in that array")

		.def("ninternal_data", [](oomph::GeneralisedElement *self) -> int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) {
				pyoomph::BulkElementODE0d * ode=dynamic_cast<pyoomph::BulkElementODE0d *>(self);
				if (ode) return ode->ninternal_data(); else return self->ninternal_data();
			}
			return be->ninternal_data(); }, "Returns the number of internal Data objects (dofs not tied to a node) of this element")
		.def("nexternal_data", [](oomph::GeneralisedElement *self) -> int
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) {
				pyoomph::BulkElementODE0d * ode=dynamic_cast<pyoomph::BulkElementODE0d *>(self);
				if (ode) return ode->ninternal_data(); else return self->nexternal_data();
			}
			return be->nexternal_data(); }, "Returns the number of external Data objects (dofs owned by other elements that this element also depends on) of this element")
		.def("get_dof_names", [](oomph::GeneralisedElement *self)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return std::vector<std::string>();
			else return be->get_dof_names(); }, "Returns the names of all degrees of freedom (fields) of this element")
		.def("_get_dof_contribution_indices", [](oomph::GeneralisedElement *self)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return std::vector<int>();
			else return be->get_local_dof_contribution_indices(); },
			 "For each local degree of freedom, the index into the element code's contribution names (see "
			 "``_get_contribution_names``), or -1 if it could not be attributed to a field. Used by the structural "
			 "sparsity machinery to decide which entries of the elemental block can ever be nonzero; exposed for testing.")
		.def("_get_contribution_tables", [](oomph::GeneralisedElement *self)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			std::vector<std::string> names;
			std::vector<std::vector<bool>> jac, mass;
			if (be)
			{
				auto *ft=be->get_jit_code()->get_func_table();
				int r=ft->current_res_jac;
				for (unsigned i=0;i<ft->contribution_entries_size;i++) names.push_back(ft->contribution_names[i]);
				if (r>=0 && ft->contributes_to_jacobian && ft->contributes_to_mass_matrix)
				{
					for (unsigned i=0;i<ft->contribution_entries_size;i++)
					{
						std::vector<bool> jrow, mrow;
						for (unsigned j=0;j<ft->contribution_entries_size;j++)
						{
							jrow.push_back(ft->contributes_to_jacobian[r][i][j]);
							mrow.push_back(ft->contributes_to_mass_matrix[r][i][j]);
						}
						jac.push_back(jrow); mass.push_back(mrow);
					}
				}
			}
			return std::make_tuple(names,jac,mass); },
			 "The symbolic field-coupling tables of this element's code for the currently active residual: "
			 "``(contribution_names, contributes_to_jacobian, contributes_to_mass_matrix)``. Both tables are "
			 "``[row_field][column_field]`` and are supersets of whatever entries turn out to be numerically "
			 "nonzero. Exposed for testing the structural sparsity machinery.")
		.def("_get_block_flags", [](oomph::GeneralisedElement *self)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			std::vector<std::vector<int>> jac, mass;
			if (be)
			{
				auto *ft=be->get_jit_code()->get_func_table();
				int r=ft->current_res_jac;
				if (r>=0 && ft->jacobian_block_flags && ft->mass_matrix_block_flags && ft->jacobian_block_flags[r] && ft->mass_matrix_block_flags[r])
				{
					for (unsigned i=0;i<ft->contribution_entries_size;i++)
					{
						std::vector<int> jrow, mrow;
						for (unsigned j=0;j<ft->contribution_entries_size;j++)
						{
							jrow.push_back(ft->jacobian_block_flags[r][i][j]);
							mrow.push_back(ft->mass_matrix_block_flags[r][i][j]);
						}
						jac.push_back(jrow); mass.push_back(mrow);
					}
				}
			}
			return std::make_tuple(jac,mass); },
			 "The proven per-block properties of this element's code for the currently active residual: "
			 "``(jacobian_block_flags, mass_matrix_block_flags)``, both indexed ``[row_field][column_field]`` "
			 "exactly like ``_get_contribution_tables`` (i.e. ordered like ``_get_contribution_names``). Each "
			 "entry is an OR of ``JACOBIAN_BLOCK_SYMMETRIC`` (1), ``JACOBIAN_BLOCK_ANTISYMMETRIC`` (2), "
			 "``JACOBIAN_BLOCK_CONSTANT`` (4) and ``JACOBIAN_BLOCK_CONSTANT_FIXED_DT`` (8), also exported as "
			 "module attributes. A SET bit means the property was proven from the symbolic block expression at "
			 "code generation time; an UNSET bit means it was not proven, never that it is false. Blocks that do "
			 "not contribute at all have no bits set - check ``_get_contribution_tables`` first, since an absent "
			 "block is identically zero and hence trivially symmetric and constant. Exposed for testing.")
		.def(
			"get_father_element", [](oomph::GeneralisedElement *self) -> oomph::GeneralisedElement *
			{
				pyoomph::BulkElementBase *be = dynamic_cast<pyoomph::BulkElementBase *>(self);
				if (!be)
					return NULL;
				return dynamic_cast<pyoomph::BulkElementBase *>(be->father_element_pt()); },
			nb::rv_policy::reference, "Returns the father element in the adaptive mesh refinement tree, i.e. the (coarser) element this one was refined from, or None for a root element")
		.def(
			"get_macro_element", [](oomph::GeneralisedElement *self) -> oomph::MacroElement *
			{
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return NULL;
			return be->macro_elem_pt(); },
			nb::rv_policy::reference, "Returns the macro element used to define this element's (potentially curved) undeformed geometry, if any")
		.def("set_macro_element", [](oomph::GeneralisedElement *self, oomph::MacroElement *m, bool map_nodes)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return ;
			be->set_macro_elem_pt(m);
			if (map_nodes) be->map_nodes_on_macro_element(); }, nb::arg("macro_element").none(), nb::arg("map_nodes"), "Assigns a macro element to define this element's undeformed geometry; if map_nodes is True, the nodal positions are immediately updated from the macro element mapping")
		.def("create_interpolated_node",[](oomph::GeneralisedElement *self, const std::vector<double> & s,bool as_boundary_node) -> pyoomph::Node *
		   {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return NULL;
			oomph::Vector<double> soomph(s.size());
			for (unsigned int i=0;i<s.size();i++) soomph[i]=s[i];
			return be->create_interpolated_node(soomph,as_boundary_node);
		   },nb::rv_policy::reference, nb::arg("s"), nb::arg("as_boundary_node"), "Creates a new node at the given local coordinate s of this element by interpolation, optionally marking it as a boundary node")
		.def("local_coordinate_of_node", [](oomph::GeneralisedElement *self, unsigned int l) -> std::vector<double>
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return std::vector<double>();
			oomph::Vector<double> s;
			be->local_coordinate_of_node(l, s);
			std::vector<double> res(s.size());
			for (unsigned int i=0;i<s.size();i++) res[i]=s[i];
			return res; }, nb::arg("local_node_index"), "Returns the local coordinate s of the node at the given local node index of this element")
		.def("set_undeformed_macro_element", [](oomph::GeneralisedElement *self, oomph::MacroElement *m)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return ;
			be->set_undeformed_macro_elem_pt(m); }, nb::arg("macro_element"), "Assigns a macro element defining this element's undeformed (reference) geometry")
		.def("map_nodes_on_macro_element", [](oomph::GeneralisedElement *self)
			 {
			pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
			if (!be) return ;
			be->map_nodes_on_macro_element(); }, "Updates the positions of all nodes of this element according to the assigned macro element mapping")
		.def("locate_zeta", [](oomph::GeneralisedElement *self, const std::vector<double> &_zeta, const std::vector<double> &_s, const bool &use_coordinate_as_initial_guess)
			 {
	  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	  if (!be) return std::vector<double>();
	  oomph::Vector<double> zeta(_zeta.size());
	  for (unsigned i=0;i<_zeta.size();i++) zeta[i]=_zeta[i];
	  oomph::Vector<double> s(_s.size());
	  for (unsigned i=0;i<_s.size();i++) s[i]=_s[i];
	  oomph::GeomObject* geom_object_pt=be;
	  be->locate_zeta(zeta,geom_object_pt, s, use_coordinate_as_initial_guess);
	  if (!geom_object_pt) return std::vector<double>();
  	  std::vector<double> res(s.size());
  	  for (unsigned int i=0;i<s.size();i++) res[i]=s[i];
  	  return res; }, nb::arg("zeta"), nb::arg("s"), nb::arg("use_coordinate_as_initial_guess"), "Locally inverts the position mapping: given a target Eulerian coordinate zeta, finds the local coordinate s within this element that maps to it (empty result if zeta is not inside this element)")
		.def("get_interpolated_nodal_values_at_s", [](oomph::GeneralisedElement *self, unsigned t, const std::vector<double> &_s)
			 {
	  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	  if (!be) return std::vector<double>();
  	  oomph::Vector<double> s(_s.size());
	  for (unsigned i=0;i<_s.size();i++) s[i]=_s[i];
  	  oomph::Vector<double> vals;
	  be->get_interpolated_values(t,s,vals);
	  std::vector<double> res(vals.size());
	  for (unsigned int i=0;i<vals.size();i++) res[i]=vals[i];
	  return res; }, nb::arg("history_index"), nb::arg("s"), "Returns the interpolated nodal field values at the given local coordinate s, at a given history/time level (0 being the current time)")
		.def("get_interpolated_position_at_s", [](oomph::GeneralisedElement *self, unsigned t, const std::vector<double> &_s, bool lagr)
			 {
	  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	  if (!be) return std::vector<double>();
  	  oomph::Vector<double> s(_s.size());
	  for (unsigned i=0;i<_s.size();i++) s[i]=_s[i];
  	  oomph::Vector<double> vals(be->nodal_dimension());
  	  if (!lagr) be->interpolated_x(t,s,vals);
  	  else  be->interpolated_xi(s,vals);
	  std::vector<double> res(vals.size());
	  for (unsigned int i=0;i<vals.size();i++) res[i]=vals[i];
	  return res; }, nb::arg("history_index"), nb::arg("s"), nb::arg("lagrangian"), "Returns the interpolated position at the given local coordinate s, either in Eulerian (at the given history/time level) or, if lagrangian=True, in Lagrangian coordinates")
		.def("get_interpolated_discontinuous_at_s", [](oomph::GeneralisedElement *self, unsigned t, const std::vector<double> &_s)
			 {
	  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	  if (!be) return std::vector<double>();
  	  oomph::Vector<double> s(_s.size());
	  for (unsigned i=0;i<_s.size();i++) s[i]=_s[i];
  	  oomph::Vector<double> vals(be->nodal_dimension());
  	  be->get_interpolated_discontinuous_values(t,s,vals);
	  std::vector<double> res(vals.size());
	  for (unsigned int i=0;i<vals.size();i++) res[i]=vals[i];
	  return res; }, nb::arg("history_index"), nb::arg("s"), "Returns the interpolated discontinuous (element-local, non-nodally-shared) field values at the given local coordinate s, at a given history/time level")
		.def("dim", [](oomph::GeneralisedElement *self) -> int
			 {
		  pyoomph::BulkElementBase * be=dynamic_cast<pyoomph::BulkElementBase*>(self);
	     if (!be) return -1;
	     return be->dim(); }, "Returns the spatial dimension of this element (e.g. 1 for a line, 2 for a surface)")
		.def("external_data_pt", (oomph::Data * &(oomph::GeneralisedElement::*)(const unsigned &)) & oomph::GeneralisedElement::external_data_pt, nb::rv_policy::reference, nb::arg("external_data_index"), "Returns the external Data object (a dof owned by another element that this element also depends on) at the given index")
		.def("internal_data_pt", (oomph::Data * &(oomph::GeneralisedElement::*)(const unsigned &)) & oomph::GeneralisedElement::internal_data_pt, nb::rv_policy::reference, nb::arg("internal_data_index"), "Returns the internal Data object (a dof not tied to a node) at the given index");

	// MeshHandleBase covers both what used to be oomph::Mesh-level and pyoomph::Mesh-level
	// bindings, unified onto a single Python type (see the MeshHandle machinery above for why).
	auto &decl_MeshHandleBase = (*py_decl_MeshHandleBase);
	decl_MeshHandleBase
		.def(
			// Every mesh handle already wraps a pyoomph::Mesh-derived object (there is no longer
			// a plain, non-pyoomph oomph::Mesh exposed to Python), so this is just the identity.
			"as_pyoomph_mesh",[](MeshHandleBase *h) -> MeshHandleBase *
			{ return h; },
			nb::rv_policy::reference, "Downcasts this mesh to a pyoomph Mesh, if it is one (returns None otherwise)")
		.def("_destroy_now", &MeshHandleBase::_destroy_now,
			 "Forces immediate destruction of the underlying C++ mesh (and, via its normal destructor, "
			 "all of its elements and nodes), instead of waiting for this Python object to eventually be "
			 "garbage collected. Used by Problem.release() to guarantee this happens before the compiled "
			 "equation code's shared library is unloaded. Do not call/use this mesh afterwards.")
		.def("add_node_to_mesh",oomph_mesh_method([](oomph::Mesh *self,pyoomph::Node *n)
			 {
				self->add_node_pt(n);
			 }), nb::arg("node"), "Adds an already-constructed node to this mesh's list of nodes")
		.def("prune_dead_nodes",oomph_mesh_method([](oomph::Mesh *self,bool with_bounds)
			{
				if (with_bounds) self->prune_dead_nodes();
				else dynamic_cast<pyoomph::TemplatedMeshBase*>(self)->prune_dead_nodes_without_respecting_boundaries();
			}), nb::arg("with_bounds"), "Removes nodes marked as obsolete (e.g. after adaptive unrefinement) from the mesh; if with_bounds is False, boundary membership bookkeeping is skipped")
		.def("output_paraview",oomph_mesh_method([](oomph::Mesh *self, const std::string &fname, const unsigned &order)
			 { std::ofstream f(fname); self->output_paraview(f,order); }), nb::arg("filename"), nb::arg("order"), "Writes this mesh to a ParaView-compatible file at the given polynomial output order")
		.def("nelement",oomph_mesh_method(&oomph::Mesh::nelement), "Returns the number of elements in this mesh")
		.def(
			"element_pt",oomph_mesh_method([](oomph::Mesh *self, const unsigned &ei) -> oomph::GeneralisedElement *
			{ if (ei>=self->nelement()) return (pyoomph::BulkElementBase *)(NULL); else return  dynamic_cast<pyoomph::BulkElementBase *>(self->element_pt(ei)); }),
			nb::rv_policy::reference, nb::arg("element_index"), "Returns the element at the given index in this mesh")
		.def(
			"boundary_element_pt",oomph_mesh_method([](oomph::Mesh *self, const unsigned &bi, const unsigned &ei) -> oomph::GeneralisedElement *
			{ return dynamic_cast<pyoomph::BulkElementBase *>(self->boundary_element_pt(bi, ei)); }),
			nb::rv_policy::reference, nb::arg("boundary_index"), nb::arg("element_index"), "Returns the element at the given index among the elements adjacent to the given mesh boundary")
		.def("face_index_at_boundary",oomph_mesh_method([](oomph::Mesh *self, const unsigned &bi, const unsigned &ei)
			 { return self->face_index_at_boundary(bi, ei); }), nb::arg("boundary_index"), nb::arg("element_index"), "Returns the local face/edge index at which the given boundary element touches the given mesh boundary")
		.def("nboundary",oomph_mesh_method(&oomph::Mesh::nboundary), "Returns the number of boundaries of this mesh")
		.def("nboundary_node",oomph_mesh_method(&oomph::Mesh::nboundary_node), nb::arg("boundary_index"), "Returns the number of nodes on the given mesh boundary")
		.def("nboundary_element",oomph_mesh_method(&oomph::Mesh::nboundary_element), nb::arg("boundary_index"), "Returns the number of elements adjacent to the given mesh boundary")
		.def("resolve_copy_master_node",oomph_mesh_method([](oomph::Mesh *self, pyoomph::Node *n)->pyoomph::Node *
			 {
				if (!dynamic_cast<pyoomph::Mesh*>(self)) return NULL;
				return static_cast<pyoomph::Node *>(dynamic_cast<pyoomph::Mesh*>(self)->resolve_copy_master(n));
			}),nb::rv_policy::reference, nb::arg("node")
			, "If the given node is a copy (e.g. due to periodic boundaries), returns its master node; otherwise returns None"
			)
		.def("_disable_adaptation",oomph_mesh_method([](oomph::Mesh *self)
			 {
    oomph::RefineableMeshBase* refmesh =dynamic_cast<oomph::RefineableMeshBase*>(self);
    if (refmesh) refmesh->disable_adaptation(); }), "Disables adaptive mesh refinement/unrefinement for this mesh, if it is refineable")
		.def("_enable_adaptation",oomph_mesh_method([](oomph::Mesh *self)
			 {
    oomph::RefineableMeshBase* refmesh =dynamic_cast<oomph::RefineableMeshBase*>(self);
    if (refmesh) refmesh->enable_adaptation(); }), "Enables adaptive mesh refinement/unrefinement for this mesh, if it is refineable")
		.def("nnode",oomph_mesh_method(&oomph::Mesh::nnode), "Returns the number of nodes in this mesh")
		.def("_set_interpolate_lagrangian_on_remeshing",oomph_mesh_method([](oomph::Mesh *self, bool lagr)
			 {
			pyoomph::Mesh* mesh =dynamic_cast<pyoomph::Mesh*>(self);
			if (mesh) mesh->interpolated_lagrangian_coordinates_at_remeshing=lagr;
			 }), nb::arg("interpolate"), "Controls whether the Lagrangian (undeformed) coordinates of new nodes are interpolated from the old mesh when remeshing")
		.def("_get_interpolate_lagrangian_on_remeshing",oomph_mesh_method([](oomph::Mesh *self)
			 {
			pyoomph::Mesh* mesh =dynamic_cast<pyoomph::Mesh*>(self);
			return mesh ? mesh->interpolated_lagrangian_coordinates_at_remeshing : false;
			 }), "Whether the Lagrangian (undeformed) coordinates of new nodes are interpolated from the old mesh when remeshing, rather than being re-baked from the current positions")
		.def("_set_discontinuous_fields_need_no_transfer",oomph_mesh_method([](oomph::Mesh *self, bool skip)
			 {
			pyoomph::Mesh* mesh =dynamic_cast<pyoomph::Mesh*>(self);
			if (mesh) mesh->discontinuous_fields_need_no_transfer=skip;
			 }), nb::arg("skip"), "Set on the destination mesh to let a remesh skip its discontinuous (DG/DL/D0) fields instead of refusing the transfer. Only correct for fields that the new mesh recomputes from scratch, e.g. a DisjunctDomainMarker's component numbering.")
		.def("get_elemental_errors",oomph_mesh_method([](oomph::Mesh *self)
			 {
			oomph::Vector<double> elerrs(self->nelement(),0.0);
			oomph::RefineableMeshBase* refmesh =dynamic_cast<oomph::RefineableMeshBase*>(self);
			if (refmesh)
			{
			  if (refmesh->is_adaptation_enabled())
			  {
				 oomph::ErrorEstimator* error_estimator_pt=refmesh->spatial_error_estimator_pt();
				 if (error_estimator_pt)
				 {
					error_estimator_pt->get_element_errors(self,elerrs);
				 }
			  }
			}
			std::vector<double> res(elerrs.size());
			for (unsigned int i=0;i<elerrs.size();i++) res[i]=elerrs[i];
			return vector_to_ndarray(res); }), "Returns the per-element spatial error estimate (as used by adaptive mesh refinement) for every element in this mesh; zero everywhere if adaptation is disabled")
		.def(
			"node_pt",oomph_mesh_method([](oomph::Mesh *self, unsigned int i) -> pyoomph::Node *
			{ return static_cast<pyoomph::Node *>(self->node_pt(i)); }),
			nb::rv_policy::reference, nb::arg("node_index"), "Returns the node at the given index in this mesh")
		.def(
			"boundary_node_pt",oomph_mesh_method([](oomph::Mesh *self, const unsigned &b, const unsigned &n)
			{ return static_cast<pyoomph::Node *>(self->boundary_node_pt(b, n)); }),
			nb::rv_policy::reference, nb::arg("boundary_index"), nb::arg("node_index"), "Returns the node at the given index among the nodes on the given mesh boundary")
		// pyoomph's own mesh-level functionality, adding boundary/interface handling, adaptive
		// refinement control, (de)serialization of the mesh state and various evaluation helpers.
		.def("check_integrity",mesh_method(&pyoomph::Mesh::check_integrity), "Runs internal consistency checks on this mesh, raising an error if a problem is found")
		.def("map_nodes_on_macro_elements",mesh_method(&pyoomph::Mesh::map_nodes_on_macro_elements), "Updates the nodal positions of every element that has a macro element from that macro element's mapping")
		.def("prepare_zeta_interpolation",mesh_method([](pyoomph::Mesh *self, MeshHandleBase *old_mesh){self->prepare_zeta_interpolation(old_mesh->mesh());}), nb::arg("old_mesh"), "Prepares the internal data structures required to interpolate field values from an old mesh onto this (typically newly adapted) mesh")
		.def("remove_boundary_nodes",mesh_method([](pyoomph::Mesh *self) {self->remove_boundary_nodes();}), "Removes all nodes from all mesh boundaries (i.e. clears the boundary node lookup, without deleting the nodes themselves)")
		.def("remove_boundary_nodes_of_bound",mesh_method([](pyoomph::Mesh *self,unsigned b) {self->remove_boundary_nodes(b);}), nb::arg("boundary_index"), "Removes all nodes from the given mesh boundary (without deleting the nodes themselves)")
		.def("add_interpolated_nodes_at",mesh_method(&pyoomph::Mesh::add_interpolated_nodes_at),nb::rv_policy::reference, "Creates and adds new nodes interpolated at the given positions, used e.g. when refining or remeshing")
		.def("add_boundary_node",mesh_method([](pyoomph::Mesh *self,unsigned bind,pyoomph::Node *n) {self->add_boundary_node(bind,n);}), nb::arg("boundary_index"), nb::arg("node"), "Adds the given node to the given mesh boundary")
		.def("flush_element_storage",mesh_method([](pyoomph::Mesh *self){
			// The replacement elements cannot inherit the per-face boundary tags of the discarded
			// ones, so drop them and let setup_boundary_element_info fall back to the legacy
			// node-membership reconstruction for this mesh.
			if (auto *tm=dynamic_cast<pyoomph::TemplatedMeshBase*>(self)) tm->invalidate_face_boundary_tags();
			self->flush_element_storage();}), "Clears this mesh's list of elements without deleting them (ownership is assumed to be transferred elsewhere)")
		.def("_set_zeta_projection_enabled",mesh_method([](pyoomph::Mesh *self, bool yesno){self->set_zeta_projection_enabled(yesno);}), nb::arg("yesno"), "Switch the zeta-projection residual on or off for every element of this mesh. Must stay on for the whole projection solve, since a Newton solve assembles more than once.")
		.def("_has_zeta_projection_prepared",mesh_method([](pyoomph::Mesh *self){return self->has_zeta_projection_prepared();}), "Whether prepare_zeta_interpolation() has run on this mesh and left usable integration-point mappings.")
		.def("_set_time_level_for_projection",mesh_method([](pyoomph::Mesh *self, unsigned time_level){self->set_time_level_for_projection(time_level);}), nb::arg("time_level"), "Sets the history/time level that is used as the source when projecting field values onto a new mesh")
		.def("get_field_information",mesh_method([](pyoomph::Mesh *self)
			 { return self->get_field_information(); }), "Returns a description of all fields (nodal, discontinuous, elemental) available on this mesh")
		.def("describe_my_dofs",mesh_method([](pyoomph::Mesh *self, std::string in)
			 {std::ostringstream oss;self->describe_my_dofs(oss,in);return oss.str(); }), nb::arg("indent")="", "Returns a human-readable description of all degrees of freedom of this mesh, useful for debugging")
		.def("_pin_all_my_dofs",mesh_method([](pyoomph::Mesh *self, std::set<std::string> only_dofs, std::set<std::string> ignore_dofs, std::set<unsigned> ignore_continuous_at_interfaces)
			 { self->pin_all_my_dofs(only_dofs, ignore_dofs, ignore_continuous_at_interfaces); }), nb::arg("only_dofs"), nb::arg("ignore_dofs"), nb::arg("ignore_continuous_at_interfaces"), "Pins (Dirichlet-constrains) all degrees of freedom of this mesh, optionally restricted to only_dofs or excluding ignore_dofs/ignore_continuous_at_interfaces")
		.def("generate_interface_elements",mesh_method([](pyoomph::Mesh *m, const std::string &bn, MeshHandleBase *im, pyoomph::DynamicJITCode *jitcode)
			 { m->generate_interface_elements(bn, im->mesh(), jitcode); }), nb::arg("boundary_name"), nb::arg("interface_mesh"), nb::arg("jitcode"), "Creates interface elements attached to the given boundary of this (bulk) mesh, using the given compiled equation code, and adds them to the given interface mesh")
		.def("is_mesh_distributed",mesh_method([](pyoomph::Mesh *m)
			 { return m->is_mesh_distributed(); }), "Returns whether this mesh is distributed across multiple MPI processes")
		.def("_clear_halo_lookup_schemes",mesh_method([](pyoomph::Mesh *m)
			 { m->clear_halo_lookup_schemes(); }),
			 "Forget the halo/haloed/shared element and node lists of this mesh. Only for a mesh that is about to be distributed "
			 "again without having been rebuilt: oomph's distribute() appends to these lists rather than replacing them")
		.def("assign_global_base_element_indices",mesh_method([](pyoomph::Mesh *m)
			 { m->assign_global_base_element_indices(); }),
			 "Numbers this mesh's root (base) elements in their current order and stores the number on the elements themselves. "
			 "Must be called before the problem is distributed, while the mesh still holds all of them: afterwards each process "
			 "only sees its own share. The numbers address elements independently of the partition and are what makes state files "
			 "interchangeable between serial and distributed runs")
		.def("get_element_structural_keys",mesh_method([](pyoomph::Mesh *m, unsigned width)
			 {
			 auto v=m->get_element_structural_keys(width);
			 auto arr=vector_to_ndarray(v);
			 return arr; }), nb::arg("width")=0,
			 "For every element, in local element order, the index of its root element in the undistributed base mesh followed "
			 "by its path through the refinement tree packed into `width` words (15 levels per word), as a flat array of "
			 "(1+width)*nelement entries. width=0 takes as many words as the deepest element here needs, see "
			 "get_structural_path_depth. This addresses an element independently of the partition; see "
			 "assign_global_base_element_indices")
		.def("get_structural_path_depth",mesh_method([](pyoomph::Mesh *m) { return m->get_structural_path_depth(); }),
			 "The number of refinement levels between the deepest element and its root in the base mesh")
		.def("get_all_refinement_signatures",mesh_method([](pyoomph::Mesh *m)
			 {
			 std::vector<std::int64_t> roots; std::vector<int> lengths, data;
			 m->get_all_refinement_signatures(roots,lengths,data);
			 return std::make_tuple(vector_to_ndarray(roots),vector_to_ndarray(lengths),vector_to_ndarray(data)); }),
			 "The refinement tree of every root element this mesh holds, ascending by global index: the roots, the length of "
			 "each one's description, and the descriptions concatenated. A tree is described by a preorder walk of son counts "
			 "(0 marks a leaf), i.e. by its shape rather than by oomph-lib's level-wise element numbers, so it can be replayed "
			 "on any partition")
		.def("get_element_node_indices",mesh_method([](pyoomph::Mesh *m)
			 {
			 unsigned stride=0;
			 auto v=m->get_element_node_indices(stride);
			 return std::make_tuple(vector_to_ndarray(v),stride); }),
			 "For every element, the indices of its nodes in this mesh's node ordering, padded with -1 to the widest element. "
			 "Returns the flat array and the stride")
		.def("save_nodal_state",mesh_method([](pyoomph::Mesh *m)
			 {
			 std::vector<double> data; std::vector<int> lengths;
			 m->save_nodal_state(data,lengths);
			 return std::make_tuple(vector_to_ndarray(data),vector_to_ndarray(lengths)); }),
			 "Serializes every node's positions (all history levels), Lagrangian coordinates and values (all history levels) in "
			 "node_pt order, returning the flat data and the per-node block length. Unlike _save_state this ordering can be "
			 "addressed from outside, which is what state files of distributed problems need")
		.def("load_nodal_state",mesh_method([](pyoomph::Mesh *m, const std::vector<double> &data, const std::vector<int> &lengths)
			 { m->load_nodal_state(data,lengths); }), nb::arg("data"), nb::arg("lengths"),
			 "Restores what save_nodal_state wrote, in the same node_pt order")
		.def("save_elemental_state",mesh_method([](pyoomph::Mesh *m)
			 {
			 std::vector<double> data; std::vector<int> lengths;
			 m->save_elemental_state(data,lengths);
			 return std::make_tuple(vector_to_ndarray(data),vector_to_ndarray(lengths)); }),
			 "Serializes every element's internal data (all history levels) and its geometric reference scalars, in element order")
		.def("load_elemental_state",mesh_method([](pyoomph::Mesh *m, const std::vector<double> &data, const std::vector<int> &lengths)
			 { m->load_elemental_state(data,lengths); }), nb::arg("data"), nb::arg("lengths"),
			 "Restores what save_elemental_state wrote, in the same element order")
		.def("refine_selected_elements_by_index",mesh_method([](pyoomph::Mesh *m, const std::vector<unsigned> &indices)
			 { m->refine_selected_elements_by_index(indices); }), nb::arg("element_indices"),
			 "Refines (splits) the elements with the given local indices by one level. Used to replay a refinement signature")
		.def("get_numpy_element_source_indices",mesh_method([](pyoomph::Mesh *m, bool tesselate_tri, bool discontinuous)
			 { return vector_to_ndarray(m->get_numpy_element_source_indices(tesselate_tri, discontinuous)); }),
			 nb::arg("tesselate_tri"), nb::arg("discontinuous") = false,
			 "For each element row that to_numpy produces with the same arguments, the index of the mesh element it stems from. "
			 "The rows are sub-elements (with tesselate_tri, a quad yields two triangles, more if hanging neighbours require it), "
			 "so they must not be zipped with element_pt() directly - use this to look up the element behind a row, e.g. to decide "
			 "whether the row belongs to a halo element")
		.def("get_shared_node_numpy_indices",mesh_method([](pyoomph::Mesh *m, unsigned proc)
			 { return vector_to_ndarray(m->get_shared_node_numpy_indices(proc)); }),
			 nb::arg("proc"),
			 "In parallel (MPI) runs, the row indices - in the node ordering used by to_numpy - of the nodes this mesh shares with "
			 "process proc. Entry j is the same node as entry j of process proc's own list for this rank, which makes this an exact "
			 "node correspondence for merging the distributed mesh data into one global mesh. An entry is -1 if the shared node is "
			 "not contained in this mesh (interface meshes take the scheme from their bulk mesh, and keep the -1 placeholders so the "
			 "correspondence is not shifted). Empty on a non-distributed mesh")
		.def("_save_state",mesh_method([](pyoomph::Mesh *m)
			 {std::vector<double> data; m->_save_state(data); return vector_to_ndarray(data); }), "Serializes the current state of this mesh (nodal positions/values, refinement pattern, ...) into a flat array of doubles, for checkpointing")
		.def("_setup_information_from_old_mesh",mesh_method([](pyoomph::Mesh *self, MeshHandleBase *old_mesh){ self->_setup_information_from_old_mesh(old_mesh->mesh()); }), nb::arg("old_mesh"), "Prepares this (new) mesh to inherit information (e.g. for state restoration) from an old mesh")
		.def("_load_state",mesh_method(&pyoomph::Mesh::_load_state), nb::arg("data"), "Restores the mesh state previously serialized by _save_state")
		.def("_pin_noncontributing_dofs",mesh_method(&pyoomph::Mesh::pin_noncontributing_dofs), "Pins all degrees of freedom on this mesh that do not actually contribute to any residual (e.g. unused higher-order nodal values), to avoid singular Jacobians")
		.def("has_interface_dof_id",mesh_method(&pyoomph::Mesh::has_interface_dof_id), nb::arg("name"), "Returns the index of the interface degree of freedom with the given name on this mesh, or -1 if not present")
		.def("list_integral_functions",mesh_method(&pyoomph::Mesh::list_integral_functions), "Returns the names of all integral (domain-averaged/summed) observable functions defined on this mesh")
		.def("list_local_expressions",mesh_method(&pyoomph::Mesh::list_local_expressions), "Returns the names of all local (per-element/per-node) observable expressions defined on this mesh")
		.def("prepare_interpolation",mesh_method(&pyoomph::Mesh::prepare_interpolation), "Builds the internal spatial search structures (e.g. a kd-tree) required for interpolating field values on this mesh")
		.def("_collapse_hanging_node_values",mesh_method(&pyoomph::Mesh::collapse_hanging_node_values), "Writes each hanging node's master-interpolated value into its own raw storage (used to make distributed hanging values consistent after a solve)")
		.def("_interpolate_hanging_values",mesh_method(&pyoomph::Mesh::interpolate_hanging_values), "Writes each hanging node's master-interpolated position AND values into its own raw storage. Unlike _collapse_hanging_node_values this also covers the nodal positions, so it repairs the node geometry after the dof vector has been written from outside the Newton solver")
		.def("clear_additional_dof_constraints",mesh_method(&pyoomph::Mesh::clear_additional_dof_constraints), "Clears any additional dof constraints (e.g. from remeshing) that have been applied to this mesh's nodes")
		.def("apply_additional_dof_constraints",mesh_method(&pyoomph::Mesh::apply_additional_dof_constraints), "Applies any additional dof constraints that have been registered on this mesh's nodes")
		.def("nodal_interpolate_from",mesh_method([](pyoomph::Mesh *self, MeshHandleBase *old_mesh, int boundary_index, bool use_boundary_coordinate, bool only_interface_fields){ self->nodal_interpolate_from(old_mesh->mesh(), boundary_index, use_boundary_coordinate, only_interface_fields); }), nb::arg("old_mesh"), nb::arg("boundary_index")=-1, nb::arg("use_boundary_coordinate")=true, nb::arg("only_interface_fields")=false, "Interpolates all nodal field values of this mesh from the given old mesh (e.g. after adaptive remeshing), optionally restricted to a single boundary. On a boundary, use_boundary_coordinate=False matches by projecting onto the old interface geometry instead of through its zeta coordinate, which is what a 2d interface in 3d requires since it has no chart. With only_interface_fields=True, only the dofs the interface adds on top of the bulk are written and the bulk fields, position history and Lagrangian coordinates are left alone - for a chart that deliberately does not follow the geometry, such as the one carrying surface fields across a pinch-off.")
		.def("nodal_interpolate_along_boundary",mesh_method([](pyoomph::Mesh *self, MeshHandleBase *old_mesh, int bind, int oldbind, MeshHandleBase *imesh, MeshHandleBase *oldimesh, double boundary_max_dist, bool only_interface_fields){ self->nodal_interpolate_along_boundary(old_mesh->mesh(), bind, oldbind, imesh->mesh(), oldimesh->mesh(), boundary_max_dist, only_interface_fields); }), nb::arg("old_mesh"), nb::arg("boundary_index"), nb::arg("old_boundary_index"), nb::arg("interface_mesh"), nb::arg("old_interface_mesh"), nb::arg("boundary_max_dist"), nb::arg("only_interface_fields")=false, "Interpolates the nodal field values of the nodes on a boundary of this mesh from the corresponding boundary of an old mesh, using the interface meshes to also interpolate interface-only fields; boundary_max_dist limits how far a node may be from the boundary line/surface to still be considered. With only_interface_fields=True, only the dofs the interface mesh adds on top of the bulk are transferred and the bulk fields are left untouched - what the codimension-2 pass needs, since the per-boundary passes have already interpolated the bulk fields on those nodes and this routine matches by nearest node rather than interpolating.")
		.def("_evaluate_integral_function",mesh_method([](pyoomph::Mesh *m, const std::string &n)
			 { return m->evaluate_integral_function(n); }), nb::arg("name"), "Evaluates the integral observable function with the given name over this mesh")
		.def("_evaluate_extremum",mesh_method([](pyoomph::Mesh *m, const std::string &n,int sign,unsigned flags)
			 {
				pyoomph::BulkElementBase * extreme_element;
			    oomph::Vector<double> extreme_local_coords;
				GiNaC::ex resval=m->evaluate_extremum(n,sign,extreme_element,extreme_local_coords,flags);
				std::vector<double> s(extreme_local_coords.size());
				for (unsigned i=0;i<extreme_local_coords.size();i++) s[i]=extreme_local_coords[i];
				//return std::make_tuple(resval,s,std::unique_ptr<oomph::GeneralisedElement,py::nodelete>(dynamic_cast<oomph::GeneralisedElement*>(extreme_element)));
				return std::make_tuple(resval,s,dynamic_cast<oomph::GeneralisedElement*>(extreme_element));

			 }),nb::rv_policy::reference, nb::arg("name"), nb::arg("sign"), nb::arg("flags"), "Finds the extremum (minimum if sign<0, maximum if sign>0) of a local expression with the given name over this mesh; returns its value, the local coordinate and the element where it was found")
		.def("ensure_external_data",mesh_method([](pyoomph::Mesh *m)
			 { m->ensure_external_data(); }), "Ensures that all external Data dependencies (dofs owned by other elements/meshes) required by this mesh's elements are properly registered")
		.def("ensure_halos_for_periodic_boundaries",mesh_method([](pyoomph::Mesh *m)
			 { m->ensure_halos_for_periodic_boundaries(); }), "In parallel (MPI) runs, ensures that the required halo elements/nodes are present so periodic boundary conditions also work across processor boundaries")
		.def("has_periodic_nodes",mesh_method([](pyoomph::Mesh *m)
			 { return m->has_periodic_nodes(); }), "Returns True if any node of this mesh is a periodic copy of another node, i.e. if a PeriodicBC or a periodic mesh template is in use")
		.def("has_periodic_position_dofs",mesh_method([](pyoomph::Mesh *m)
			 { return m->has_periodic_position_dofs(); }), "Returns True if a periodic copy node of this mesh has unknown (unpinned) positions, i.e. if periodic boundaries are combined with a moving mesh. Only meaningful after the equation numbers have been assigned")
		.def("nroot_halo_element",mesh_method([](pyoomph::Mesh *m)
			 {
				#ifdef OOMPH_HAS_MPI
					return m->nroot_halo_element();
				#else
					return 0;
				#endif
			 }), "In parallel (MPI) runs, returns the number of root (non-refined) halo elements of this mesh"
			)
		.def("nrefined",mesh_method([](pyoomph::Mesh *m)
			 { return m->nrefined(); }), "Returns the number of elements that were refined during the last adaptation step")
		.def("nunrefined",mesh_method([](pyoomph::Mesh *m)
			 { return m->nunrefined(); }), "Returns the number of elements that were unrefined during the last adaptation step")
		.def("bump_topology_generation",mesh_method([](pyoomph::Mesh *m)
			 { m->bump_topology_generation(); }), "Announces that this mesh's elements or their coordinates have changed, so that anything caching them (tracer particles, point locators) rebuilds before its next use")
		.def("get_topology_generation",mesh_method([](pyoomph::Mesh *m)
			 { return m->get_topology_generation(); }), "The counter incremented by bump_topology_generation(); compare against a stored value to detect that cached element information has gone stale")
		.def_prop_rw(
			"min_permitted_error",mesh_method([](pyoomph::Mesh *m)
			{ return m->min_permitted_error(); }),mesh_method([](pyoomph::Mesh *m, double e)
			{ m->min_permitted_error() = e; }), "Lower threshold of the per-element spatial error estimate below which elements are unrefined during adaptation")
		.def_prop_rw(
			"max_permitted_error",mesh_method([](pyoomph::Mesh *m)
			{ return m->max_permitted_error(); }),mesh_method([](pyoomph::Mesh *m, double e)
			{ m->max_permitted_error() = e; }), "Upper threshold of the per-element spatial error estimate above which elements are refined during adaptation")
		.def_prop_rw(
			"max_refinement_level",mesh_method([](pyoomph::Mesh *m)
			{ return dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(m)->max_refinement_level(); }),mesh_method([](pyoomph::Mesh *m, unsigned l)
			{ dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(m)->max_refinement_level() = l; }), "Maximum refinement level (tree depth) that adaptive mesh refinement is allowed to reach on this mesh")
		.def_prop_rw(
			"min_refinement_level",mesh_method([](pyoomph::Mesh *m)
			{ return dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(m)->min_refinement_level(); }),mesh_method([](pyoomph::Mesh *m, unsigned l)
			{ dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(m)->min_refinement_level() = l; }), "Minimum refinement level (tree depth) that adaptive mesh unrefinement is allowed to go below on this mesh")
		.def_prop_rw(
			"max_keep_unrefined",mesh_method([](pyoomph::Mesh *m)
			{ return dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(m)->max_keep_unrefined(); }),mesh_method([](pyoomph::Mesh *m, unsigned l)
			{ dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(m)->max_keep_unrefined() = l; }), "Number of adaptation cycles for which an element flagged for unrefinement is kept before it is actually unrefined")
		.def("get_full_domain_path",mesh_method(&pyoomph::Mesh::get_full_domain_path), "Human-readable path of this mesh, e.g. 'droplet' or 'droplet/interface'. Used in diagnostics, where a bare boundary index is not actionable.")
		.def("evaluate_at_points",mesh_method(&pyoomph::Mesh::evaluate_at_points), nb::arg("coords"), nb::arg("lagrangian")=true, nb::arg("with_position")=false, nb::arg("time_level")=0, "Locate points in this mesh and evaluate its fields there, returning one row per point: [found, continuous fields..., DL fields..., D0 fields..., position...]. The continuous block follows the mesh's own nodal field index order. An unlocated point yields the single entry [0.0].")
		.def("locate_points",mesh_method(&pyoomph::Mesh::locate_points), nb::arg("coords"), nb::arg("lagrangian")=true, "Locate points in this mesh, returning one row per point: [found, offset, s...]. Diagnostic access to the point locator; offset is the perpendicular distance for codimension-1 (projection) meshes and 0 for exact inversion.")
		.def_static("set_report_interpolation_timing",[](bool yesno) { pyoomph::Mesh::report_interpolation_timing=yesno; }, nb::arg("yesno"), "Print how long the point-location phase of each mesh-to-mesh interpolation took, and how its candidate sets were found. Off by default.")
		.def("set_boundary_zeta_period",mesh_method(&pyoomph::Mesh::set_boundary_zeta_period), nb::arg("boundary_index"), nb::arg("period"), "Declare the intrinsic boundary coordinate along this boundary periodic with the given period (0 to clear). Required for a closed interface loop, whose zeta otherwise has a seam element spanning the entire range.")
		.def("get_boundary_zeta_period",mesh_method(&pyoomph::Mesh::get_boundary_zeta_period), nb::arg("boundary_index"), "Period of the intrinsic boundary coordinate along this boundary, or 0 if it is not periodic.")
		.def("boundary_coordinate_bool",mesh_method(&pyoomph::Mesh::boundary_coordinates_bool), nb::arg("boundary_index"), nb::arg("value")=true, "Declares that an intrinsic boundary coordinate has been set up for the given mesh boundary. Pass value=False to take the declaration back. (This SETS the flag; is_boundary_coordinate_defined reads it.)")
		.def("is_boundary_coordinate_defined",mesh_method(&pyoomph::Mesh::is_boundary_coordinate_defined), nb::arg("boundary_index"), "Returns whether an intrinsic boundary coordinate is defined and up to date for the given mesh boundary")
		.def("fill_node_index_to_node_map",mesh_method([](pyoomph::Mesh *self)
			{std::map<oomph::Node *, unsigned> node2index;
			self->fill_node_map(node2index);
			std::vector<pyoomph::Node *> index2node(node2index.size(),NULL);;
			for (auto & n2i : node2index){index2node[n2i.second]=static_cast<pyoomph::Node*>(n2i.first);}
			return index2node;
			}), nb::rv_policy::reference, "Returns the list of all nodes of this mesh, ordered consistently with the internal node-to-index map")
		.def("setup_interior_boundary_elements",mesh_method([](pyoomph::Mesh *self, unsigned bindex)
			 {
	 pyoomph::TemplatedMeshBase * templmesh=dynamic_cast<pyoomph::TemplatedMeshBase*>(self);
	 if (!templmesh) return;
	 templmesh->setup_interior_boundary_elements(bindex); }), nb::arg("boundary_index"), "Sets up the boundary-element lookup for an interior (non-outer) boundary of a templated mesh")
		.def("fill_dof_types",mesh_method([](pyoomph::Mesh *self, nb::ndarray<nb::numpy, int> &desc)
			 { self->fill_dof_types(desc.data()); }), nb::arg("dof_type_array"), "Fills the given numpy int array with a type tag for every degree of freedom of this mesh (used e.g. by block preconditioners)")
		.def("set_lagrangian_nodal_coordinates",mesh_method(&pyoomph::Mesh::set_lagrangian_nodal_coordinates), "Sets the Lagrangian (undeformed/reference) coordinates of all nodes to their current Eulerian coordinates")
		.def("freeze_lagrangian_on_macro_mapped_nodes",mesh_method(&pyoomph::Mesh::freeze_lagrangian_on_macro_mapped_nodes), "Sets the Lagrangian (undeformed/reference) coordinates to the current Eulerian ones on exactly those nodes that the macro element mapping has placed, and returns how many were frozen. Unlike set_lagrangian_nodal_coordinates, this is safe during setup, where boundary conditions may already have displaced other nodes.")
		.def("get_refinement_pattern",mesh_method([](pyoomph::Mesh *self)
			 {
	  oomph::TreeBasedRefineableMeshBase * tbself=dynamic_cast<oomph::TreeBasedRefineableMeshBase*>(self);
	  if (!tbself)
	  {
	   return std::vector<nb::ndarray<nb::numpy, unsigned>>();
	  }
	  unsigned milev,malev;
	  tbself->get_refinement_levels(milev,malev);
	  if (malev==0) 	   return std::vector<nb::ndarray<nb::numpy, unsigned>>();
	  oomph::Vector<oomph::Vector<unsigned>> ref;
	  tbself->get_refinement_pattern(ref);
	  std::vector<nb::ndarray<nb::numpy, unsigned>> result;
	  result.resize(ref.size());
	  for (unsigned int i=0;i<ref.size();i++)
	  {
	   std::vector<unsigned> refi(ref[i].begin(), ref[i].end());
	   result[i]=vector_to_ndarray(refi);
	  }
	  return result; }), "Returns the refinement pattern of this (tree-based, refineable) mesh, i.e. for every refinement level the list of which base-mesh elements were split, allowing the pattern to be replayed via refine_base_mesh")
		.def("refine_base_mesh",mesh_method([](pyoomph::Mesh *self, const std::vector<std::vector<unsigned>> &refine)
			 {
	  oomph::TreeBasedRefineableMeshBase * tbself=dynamic_cast<oomph::TreeBasedRefineableMeshBase*>(self);
	  if (!tbself)
	  {
	   return;
	  }
	  oomph::Vector<oomph::Vector<unsigned>> ref(refine.size());
	  for (unsigned int i=0;i<refine.size();i++)
	  {
	   ref[i].resize(refine[i].size());
	   for (unsigned int j=0;j<ref[i].size();j++) ref[i][j]=refine[i][j];
	  }
	  tbself->refine_base_mesh(ref); }), nb::arg("refinement_pattern"), "Replays a refinement pattern (as returned by get_refinement_pattern) on the base mesh, e.g. to restore a checkpointed mesh")
		.def("reorder_nodes",mesh_method([](pyoomph::Mesh *self, bool old_ordering)
			 { self->reorder_nodes(); }), nb::arg("old_ordering"), "Reorders the internal node storage of this mesh (e.g. to improve cache locality/bandwidth of the resulting linear system)")
		.def(
			"get_node_reordering",mesh_method([](pyoomph::Mesh *self, bool old_ordering)
			{
	    oomph::Vector<oomph::Node*> nodes;
	    self->get_node_reordering(nodes,old_ordering);
	    std::vector<pyoomph::Node*> result(nodes.size());
	    for (unsigned int i=0;i<result.size();i++) result[i]=static_cast<pyoomph::Node*>(nodes[i]);
	    return result; }),
			nb::rv_policy::reference, nb::arg("old_ordering"), "Returns the nodes of this mesh in the (potential) reordering used by reorder_nodes, without actually reordering the internal storage")
		.def("evaluate_local_expression_at_nodes",mesh_method([](pyoomph::Mesh *self, unsigned index, bool nondimensional,bool discontinuous)
			 { return vector_to_ndarray(self->evaluate_local_expression_at_nodes(index, nondimensional,discontinuous)); }), nb::arg("expression_index"), nb::arg("nondimensional"), nb::arg("discontinuous"), "Evaluates a local (element-defined) expression, identified by its index, at every node of this mesh")
		// Exports the entire mesh (nodal positions/fields, elemental connectivity, discontinuous and elemental
		// fields) into a set of numpy arrays in one go, for efficient plotting/post-processing from Python.
		.def("to_numpy",mesh_method([](pyoomph::Mesh *self, bool tesselate_tri, bool nondimensional, unsigned history_index,bool discontinuous)
			 {
				/*std::cout << self << std::endl;
				std::cout << self->communicator_pt() << std::endl;*/
			 unsigned nnode=self->count_nnode(discontinuous);
			 pyoomph::Node* node0=self->get_some_node();
			 unsigned nodal_dim=(node0 ? node0->ndim() : 0);
			 pyoomph::BulkElementBase* be=NULL;
			 if (self->nelement()>0) 
			 {
				be=dynamic_cast<pyoomph::BulkElementBase*>(self->element_pt(0));
			 }
			 #ifdef OOMPH_HAS_MPI
			 else
			 {
			 	int my_rank = self->communicator_pt()->my_rank();
      			int n_proc = self->communicator_pt()->nproc();
				// A mesh with no local element still has to describe its fields, so borrow the
				// element code from a neighbour's haloed element. Silently: this is an
				// ordinary situation on a distributed mesh (an interface lying entirely in another
				// partition), it is not quiet()-able, and it printed once per rank per call.
				for (int nrnk=0;nrnk<n_proc;nrnk++)
				{
					if (nrnk!=my_rank)
					{
						if (self->nroot_haloed_element(nrnk)>0) 
						{
							be=dynamic_cast<pyoomph::BulkElementBase*>(self->root_haloed_element_pt(nrnk,0));
							break;
						}
					}
				}
				
			 }
			 #endif
			 if (!be) throw std::runtime_error("No elements in mesh. Cannot convert to numpy.");
			 
 			 unsigned nlagrange=(node0 ? node0 ->nlagrangian() : 0);
			 unsigned ncontfields=(be ? be->ncont_interpolated_values() : 0);
			 unsigned nDGfields=(be ? be->num_DG_fields(false) :0);
			 unsigned nadd_interf=0;
			 auto *ft=be->get_jit_code()->get_func_table();
			 for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
			 {
				nadd_interf+=ft->present_continuous_spaces[si]->numfields-ft->present_continuous_spaces[si]->numfields_basebulk;
			 }			 
			 unsigned nnormal=0;
			 if (be->nodal_dimension()==be->dim()+1 || dynamic_cast<pyoomph::InterfaceMesh *>(self)) {nnormal=be->nodal_dimension();} //TODO: >= ? But what is a normal of a 1d line in 3d. XXX MAKE SURE TO ADJUST IT ALSO IN Mesh::to_numpy
			 unsigned nodal_data_stride=nodal_dim+nlagrange+ncontfields+nDGfields+nadd_interf+nnormal;
			 double *nodal_data_buf=new double[(size_t)nnode*nodal_data_stride];
			 nb::capsule nodal_data_owner(nodal_data_buf, [](void *p) noexcept { delete[] (double *) p; });
			 nb::ndarray<nb::numpy, double> nodal_data(nodal_data_buf, {(size_t)nnode,(size_t)nodal_data_stride}, nodal_data_owner);
			 unsigned nelem;
			 unsigned numelem_indices=self->get_num_numpy_elemental_indices(tesselate_tri,nelem,discontinuous);
			 int *elemtypes_buf=new int[nelem];
			 nb::capsule elemtypes_owner(elemtypes_buf, [](void *p) noexcept { delete[] (int *) p; });
			 nb::ndarray<nb::numpy, int> elemtypes(elemtypes_buf, {(size_t)nelem}, elemtypes_owner);
			 int *elem_node_inds_buf=new int[(size_t)nelem*numelem_indices];
			 nb::capsule elem_node_inds_owner(elem_node_inds_buf, [](void *p) noexcept { delete[] (int *) p; });
			 nb::ndarray<nb::numpy, int> elem_node_inds(elem_node_inds_buf, {(size_t)nelem,(size_t)numelem_indices}, elem_node_inds_owner);
			 unsigned numD0=be->get_jit_code()->get_func_table()->info_D0.numfields;
			 unsigned numDL=be->get_jit_code()->get_func_table()->info_DL.numfields;
			 unsigned DL_stride=(be->dim()+1);
			 unsigned D0_rows=(discontinuous ? nnode : nelem);
			 double *D0_data_buf=new double[(size_t)D0_rows*numD0];
			 nb::capsule D0_data_owner(D0_data_buf, [](void *p) noexcept { delete[] (double *) p; });
			 nb::ndarray<nb::numpy, double> D0_data(D0_data_buf, {(size_t)D0_rows,(size_t)numD0}, D0_data_owner);
			 double *DL_data_buf;
			 nb::ndarray<nb::numpy, double> DL_data;
			 if (discontinuous)
			 {
			   DL_data_buf=new double[(size_t)nnode*numDL];
			   nb::capsule DL_data_owner(DL_data_buf, [](void *p) noexcept { delete[] (double *) p; });
			   DL_data=nb::ndarray<nb::numpy, double>(DL_data_buf, {(size_t)nnode,(size_t)numDL}, DL_data_owner);
			 }
			 else
			 {
			   DL_data_buf=new double[(size_t)nelem*numDL*DL_stride];
			   nb::capsule DL_data_owner(DL_data_buf, [](void *p) noexcept { delete[] (double *) p; });
			   DL_data=nb::ndarray<nb::numpy, double>(DL_data_buf, {(size_t)nelem,(size_t)numDL,(size_t)DL_stride}, DL_data_owner);
			 }
			 self->to_numpy(nodal_data_buf,elem_node_inds_buf,numelem_indices,elemtypes_buf,tesselate_tri,nondimensional,D0_data_buf,DL_data_buf,history_index,discontinuous);
			 std::map<std::string,unsigned> nodal_field_desc;
			 if (nodal_dim>0) {nodal_field_desc["coordinate_x"]=0; if (nodal_dim>1) {nodal_field_desc["coordinate_y"]=1;} if (nodal_dim>2) {nodal_field_desc["coordinate_z"]=2;}}
			 if (nlagrange>0) {nodal_field_desc["lagrangian_x"]=nodal_dim; if (nlagrange>1) {nodal_field_desc["lagrangian_y"]=nodal_dim+1; if (nlagrange>2) {nodal_field_desc["lagrangian_z"]=nodal_dim+2; }}}
			 auto  nfd=be->get_jit_code()->get_nodal_field_indices();
			 for (auto & nf : nfd)
			 {
				nodal_field_desc[nf.first]=nlagrange+nodal_dim+nf.second;
			 }
			 for (unsigned int nn=0;nn<nnormal;nn++)
			 {
			   const std::vector<std::string> dir{"x","y","z"};
			   nodal_field_desc["normal_"+dir[nn]]=nlagrange+nodal_dim+nfd.size()+nn;
			 }
			 std::map<std::string,unsigned> elemental_field_desc;
			 auto  efd=be->get_jit_code()->get_elemental_field_indices();
			 for (auto & ef : efd)
			 {
				elemental_field_desc[ef.first]=ef.second;
			 }
			 return std::make_tuple(nodal_data,elem_node_inds,elemtypes,nodal_field_desc,D0_data,DL_data,elemental_field_desc); }),
			 	nb::arg("tesselate_tri"),nb::arg("nondimensional"),nb::arg("history_index")=0,nb::arg("discontinuous")=false,
				"Exports this mesh's nodal positions/fields, element connectivity, discontinuous and elemental fields as numpy arrays, "
				"together with dicts describing which array column corresponds to which field. tesselate_tri splits e.g. quads into "
				"triangles for plotting, nondimensional selects dimensional or non-dimensional output, history_index the time level, "
				"and discontinuous whether discontinuous fields are stored per-node (interpolated) or per-element")
		// Interpolates field values at a given batch of intrinsic ("zeta") coordinates, e.g. for sampling along a line.
		.def("get_values_at_zetas",mesh_method([](pyoomph::Mesh *self, const nb::ndarray<nb::numpy, double> &coords, bool with_scales)
			 {
			const double *ptr = coords.data();
			size_t N = coords.shape(0);
			size_t D = coords.shape(1);
			std::vector<std::vector<double>> zetas(N,std::vector<double>(D));
			for (unsigned int i=0;i<N;i++) for (unsigned int j=0;j<D;j++) zetas[i][j]=ptr[j + i*D];
			std::vector<bool> masked_lines;
			std::vector<std::vector<double>> values=self->get_values_at_zetas(zetas,masked_lines,with_scales);

		   pyoomph::Node* node0=self->get_some_node();
			unsigned nodal_dim=(node0 ? node0->ndim() : 0);
		   pyoomph::BulkElementBase* el=dynamic_cast<pyoomph::BulkElementBase*>(self->element_pt(0));
			std::map<std::string,unsigned> descs;
			if (nodal_dim>0) {descs["coordinate_x"]=0; if (nodal_dim>1) {descs["coordinate_y"]=1;} if (nodal_dim>2) {descs["coordinate_z"]=2;}}
			auto  nfd=el->get_jit_code()->get_nodal_field_indices();
			unsigned offset=nodal_dim;
			for (auto & nf : nfd)
			{
				descs[nf.first]=nodal_dim+nf.second;
				if (nodal_dim+nf.second>=offset) offset=nodal_dim+nf.second+1;
			}
			auto  efd=el->get_jit_code()->get_elemental_field_indices();
			for (auto & ef : efd)
			{
				descs[ef.first]=offset+ef.second;
			}

			return std::make_tuple(nested_vector_to_ndarray(values),masked_lines,descs); }), nb::arg("coords"), nb::arg("with_scales"), "Interpolates all field values of this mesh at the given (N, dim) numpy array of intrinsic coordinates; returns the values, a mask of coordinates that could not be located, and a dict describing which field corresponds to which value column")
		.def("describe_global_dofs",mesh_method([](pyoomph::Mesh *self)
			 {
	 std::vector<int> types;
	 std::vector<std::string> names;
	 self->describe_global_dofs(types,names);
	 return std::make_tuple(vector_to_ndarray(types),names); }), "Returns a classification of the problem's degrees of freedom by this mesh: one entry per global equation number giving the index of its dof type on this mesh (-1 for the dofs this mesh does not carry), plus the human-readable type names those indices refer to. Under MPI only the dofs this rank's own elements reach are classified, but the type names come from the mesh's own code and are therefore the same on every rank, including one that holds no element of this mesh at all")
		.def("set_output_scale",mesh_method(&pyoomph::Mesh::set_output_scale), nb::arg("name"), nb::arg("scale"), nb::arg("jitcode"), "Sets an output (dimensional rescaling) factor for the field of the given name, used e.g. when exporting to numpy/VTK")
		.def("get_output_scale",mesh_method(&pyoomph::Mesh::get_output_scale), nb::arg("name"), "Returns the output (dimensional rescaling) factor previously set for the field of the given name")
		.def("get_element_dimension",mesh_method(&pyoomph::Mesh::get_element_dimension), "Returns the spatial dimension of the elements of this mesh")
		.def("set_initial_condition",mesh_method(&pyoomph::Mesh::set_initial_condition), nb::keep_alive<1, 3>(), nb::arg("fieldname"), nb::arg("expression"), "Sets the initial condition expression for the given field on this mesh")
		.def("setup_Dirichlet_conditions",mesh_method(&pyoomph::Mesh::setup_Dirichlet_conditions), nb::arg("only_update_values"), "(Re-)applies all Dirichlet boundary conditions defined on this mesh; if only_update_values is True, the set of pinned dofs is left unchanged and only their prescribed values are updated")
		.def("_set_dirichlet_active",mesh_method(&pyoomph::Mesh::set_dirichlet_active), nb::arg("name"), nb::arg("active"), "Enables or disables the named Dirichlet boundary condition on this mesh")
		.def("_get_dirichlet_active",mesh_method(&pyoomph::Mesh::get_dirichlet_active), nb::arg("name"), "Returns whether the named Dirichlet boundary condition is currently active on this mesh")
		.def("_get_dirichlet_active_flags",mesh_method(&pyoomph::Mesh::get_dirichlet_active_flags), "Returns the activation flag of every Dirichlet condition of this mesh, by index. Used together with _set_dirichlet_active_flags to snapshot and restore the state around a probe that toggles it.")
		.def("_set_dirichlet_active_flags",mesh_method(&pyoomph::Mesh::set_dirichlet_active_flags), nb::arg("flags"), "Restores the per-index Dirichlet activation flags previously obtained from _get_dirichlet_active_flags. The length must match.")
		.def("setup_initial_conditions",mesh_method(&pyoomph::Mesh::setup_initial_conditions), nb::arg("resetting_first_step"), nb::arg("ic_name"), "Applies the initial condition(s) with the given name to this mesh; resetting_first_step indicates whether this is done for the very first time step")
		.def("get_boundary_index",mesh_method(&pyoomph::Mesh::get_boundary_index), nb::arg("boundary_name"), "Returns the numeric index of the mesh boundary with the given name")
		.def("get_boundary_names",mesh_method(&pyoomph::Mesh::get_boundary_names), "Returns the names of all boundaries of this mesh, ordered by their numeric index")
		.def("set_spatial_error_estimator_pt",mesh_method(&pyoomph::Mesh::set_spatial_error_estimator_pt), nb::keep_alive<1, 2>(), nb::arg("error_estimator"), "Assigns the Z2ErrorEstimator used to drive adaptive mesh refinement on this mesh")
		.def("_enlarge_elemental_error_max_override_to_only_nodal_connected_elems",mesh_method(&pyoomph::Mesh::enlarge_elemental_error_max_override_to_only_nodal_connected_elems), nb::arg("boundary_index"), "Propagates the per-element maximum-error override of elements on the given boundary to all elements sharing a node with them")
		.def("_add_refinement_directive_to_level",mesh_method(&pyoomph::Mesh::add_refinement_directive_to_level), nb::arg("level"), "Registers a persistent refinement criterion on this mesh: refine every element until its refinement level reaches `level` (negative for the maximum permitted level)")
		.def("_add_refinement_directive_max_element_size",mesh_method(&pyoomph::Mesh::add_refinement_directive_max_element_size), nb::arg("max_nondim_size"), "Registers a persistent refinement criterion on this mesh: refine every element larger than the given non-dimensional Cartesian size")
		.def("_clear_refinement_directives",mesh_method(&pyoomph::Mesh::clear_refinement_directives), "Removes all refinement criteria registered with _add_refinement_directive_*")
		.def("_apply_refinement_directives",mesh_method(&pyoomph::Mesh::apply_refinement_directives), "Evaluates all registered refinement criteria and raises the per-element maximum-error overrides accordingly")
		.def("check_halo_consistency",mesh_method([](pyoomph::Mesh *m, bool throw_on_mismatch)
			 { return m->check_halo_consistency(throw_on_mismatch); }), nb::arg("throw_on_mismatch") = false,
			 "In parallel (MPI) runs, checks that all processes agree about the elements they share -- their positions, "
			 "refinement levels and pending refinement flags. Returns the number of inconsistencies found (0 if the "
			 "processes agree), reporting details to stdout; pass throw_on_mismatch to raise instead. Collective: every "
			 "process must call it. Returns 0 on a mesh that is not distributed.")
		.def("adapt_by_elemental_errors",mesh_method([](pyoomph::Mesh *self, const std::vector<double> &errs)
			 {
 	   oomph::Vector<double> oerrs(errs.size());
 	   for (unsigned int i=0;i<errs.size();i++) oerrs[i]=errs[i];
 	   self->adapt(oerrs); }), nb::arg("elemental_errors"), "Adapts (refines/unrefines) this mesh according to the given per-element spatial error estimate")
		// adapt_by_elemental_errors in its three separately callable stages, so that the decisions of two
		// meshes sharing a coupled interface can be reconciled in the gap between deciding and acting
		// (see _harmonise_adapt_selection). Calling these three back to back is exactly adapt().
		.def("_adapt_select",mesh_method([](pyoomph::Mesh *self, const std::vector<double> &errs)
			 {
	   pyoomph::TemplatedMeshBase *tm=dynamic_cast<pyoomph::TemplatedMeshBase*>(self);
	   if (!tm) return;
	   oomph::Vector<double> oerrs(errs.size());
	   for (unsigned int i=0;i<errs.size();i++) oerrs[i]=errs[i];
	   tm->adapt_select(oerrs); }), nb::arg("elemental_errors"), "Decides which elements to refine/unrefine from the given per-element error estimate, without acting on the decision")
		.def("_adapt_execute",mesh_method([](pyoomph::Mesh *self)
			 {
	   pyoomph::TemplatedMeshBase *tm=dynamic_cast<pyoomph::TemplatedMeshBase*>(self);
	   if (tm) tm->adapt_execute(); }), "Carries out the refinement/unrefinement decided by _adapt_select")
		.def("_adapt_finalise",mesh_method([](pyoomph::Mesh *self)
			 {
	   pyoomph::TemplatedMeshBase *tm=dynamic_cast<pyoomph::TemplatedMeshBase*>(self);
	   if (tm) tm->adapt_finalise(); }), "Restores 2:1 balancing and rebuilds the shape-specific hanging nodes after _adapt_execute")
		.def("_assign_interface_topological_ids",mesh_method(&pyoomph::Mesh::assign_interface_topological_ids),
			 "Fills in the cross-domain topological identity of every node that does not have one yet (see "
			 "pyoomph::Node::interface_topological_id). Idempotent; called automatically after every adaptation, "
			 "and from Python once the mesh has been generated and initially refined")
		.def("_has_complete_interface_topological_ids",mesh_method([](pyoomph::Mesh *self)
			 { return self->has_complete_interface_topological_ids(); }),
			 "Whether every node of this mesh carries a topological identity. Diagnostic only: coincident interfaces "
			 "are always matched by these identities, and an interface node without one raises")
		.def("_adapt_pending_counts",mesh_method([](pyoomph::Mesh *self)
			 {
	   pyoomph::TemplatedMeshBase *tm=dynamic_cast<pyoomph::TemplatedMeshBase*>(self);
	   if (!tm) return std::make_pair(0u,0u);
	   return tm->adapt_pending_counts(); }),
			 "(elements to be refined, sons to be unrefined) as decided by _adapt_select, without acting on them -- so that a "
			 "caller can find out whether the adaptation is going to change anything before paying for the teardown and rebuild around it")
		.def("_adapt_abandon",mesh_method([](pyoomph::Mesh *self)
			 {
	   pyoomph::TemplatedMeshBase *tm=dynamic_cast<pyoomph::TemplatedMeshBase*>(self);
	   if (tm) tm->adapt_abandon(); }),
			 "Discards a selection made by _adapt_select that will not be executed, so that nrefined()/nunrefined() report 0 rather than the previous adaptation's numbers")
		.def("_reorder_nodes_if_needed",mesh_method([](pyoomph::Mesh *self)
			 {
	   pyoomph::TemplatedMeshBase *tm=dynamic_cast<pyoomph::TemplatedMeshBase*>(self);
	   if (!tm) return false;
	   return tm->reorder_nodes_if_needed(); }),
			 "Puts the nodes into the canonical order the elements walk them in, as an executed adaptation would, and returns whether that "
			 "moved anything. An abandoned adaptation still has to do this -- it is what makes a state file written by a run that never "
			 "refined comparable with one written after a refinement or a restart -- and because it is idempotent, it moves something only "
			 "the first time, so the caller renumbers once instead of on every no-op adaptation");

	   /*
	nb::class_<pyoomph::BulkElementODE0d, oomph::GeneralisedElement>(m, "BulkElementODE0d")
      .def("_debug",[](pyoomph::BulkElementODE0d * self)
      {
        std::cout << "ODE DEBUG " << dynamic_cast<pyoomph::BulkElementODE0d*>(self) << "  " <<  dynamic_cast<pyoomph::BulkElementBase*>(self) << std::endl;
      }) 
		.def("_debug_hessian", [](pyoomph::BulkElementODE0d *self, std::vector<double> Y, std::vector<std::vector<double>> C, double epsilon)
			 {
			pyoomph::BulkElementODE0d * be=dynamic_cast<pyoomph::BulkElementODE0d*>(self);
			if (!be) { throw_runtime_error("Not a BulkelementBase"); return;	   }
			be->debug_hessian(Y,C,epsilon); })
		.def("ninternal_data", [](pyoomph::BulkElementODE0d *self)
			 { return self->ninternal_data(); })
		.def(
			"internal_data_pt", [](pyoomph::BulkElementODE0d *self, unsigned i)
			{ return self->internal_data_pt(i); },
			nb::rv_policy::reference)
		.def("to_numpy", [](pyoomph::BulkElementODE0d *self)
			 {
			 unsigned ndata=self->get_jit_code()->get_func_table()->numfields_D0;
			 auto data=py::array_t<double>({ndata});
			 self->to_numpy((double*)data.request().ptr);
			 std::map<std::string,unsigned> field_desc;
			 auto  nfd=self->get_jit_code()->get_elemental_field_indices();
			 for (auto & nf : nfd)
			 {
				field_desc[nf.first]=nf.second;
			 }
			 return std::make_tuple(data,field_desc); })
		.def_static("construct_new", &pyoomph::BulkElementODE0d::construct_new, nb::rv_policy::reference)
		.def(nb::init<pyoomph::DynamicJITCode *, oomph::TimeStepper *>()); // Constructor does not work
*/
	// A special mesh consisting of a single ODE (0-dimensional) element, used to store the degrees
	// of freedom of ODE-based equations (e.g. global ODEs not tied to any spatial domain).
	nb::class_<ODEStorageMeshHandle, MeshHandleBase>(m, "ODEStorageMesh", "A mesh holding a single ODE element, used to store degrees of freedom that are not associated with a spatial mesh")
		.def(nb::init<>())
		.def("_set_problem", [](ODEStorageMeshHandle *self, pyoomph::Problem *p, pyoomph::DynamicJITCode *inst)
			 { self->get()->_set_problem(p, inst); }, nb::arg("problem").none(), nb::arg("jitcode").none())
		.def(
			"_get_problem", [](ODEStorageMeshHandle *self)
			{ return self->get()->get_problem(); },
			nb::rv_policy::reference, "Return the Problem this mesh is associated with (or None if not yet set)")
		.def("_create_ode_element", [](ODEStorageMeshHandle *self, oomph::TimeStepper *ts)	->  oomph::GeneralisedElement *
			 {   oomph::GeneralisedElement * res=self->get()->_create_ode_element(ts);
				return dynamic_cast<pyoomph::BulkElementBase *>(res);
			}, nb::rv_policy::reference, nb::arg("time_stepper"), "Creates (and stores) the single ODE element of this mesh, using the given time stepper"
			)	;
		/*.def(
			"_add_ODE", [](pyoomph::ODEStorageMesh *self, std::string name, pyoomph::BulkElementODE0d *ode)

			{ return self->add_ODE(name, ode); },
			nb::keep_alive<1, 3>())*/
		/*.def(
			"_get_ODE", [](pyoomph::ODEStorageMesh *self, std::string name)
			{ return dynamic_cast<pyoomph::BulkElementODE0d *>(self->get_ODE(name)); },
			nb::rv_policy::reference);*/


	nb::class_<pyoomph::MeshTemplateElementCollection>(m, "MeshTemplateElementCollection")
		.def("_get_reference_position_for_IC_and_DBC", &pyoomph::MeshTemplateElementCollection::get_reference_position_for_IC_and_DBC, nb::arg("boundary_indices"), "Returns a representative position on the given boundaries, used to evaluate initial conditions/Dirichlet boundary conditions that are only prescribed pointwise")
		.def("add_point_element", &pyoomph::MeshTemplateElementCollection::add_point_element,"Adds a single point element to the domain")
		.def("add_line_1d_C1", &pyoomph::MeshTemplateElementCollection::add_line_1d_C1,"Adds a line element by two node indices")
		.def("add_line_1d_C2", &pyoomph::MeshTemplateElementCollection::add_line_1d_C2,"Adds a second order line element by three node indices")
		.def("add_quad_2d_C1", &pyoomph::MeshTemplateElementCollection::add_quad_2d_C1,"Adds a quadrilateral element by four node indices")
		.def("add_quad_2d_C2", &pyoomph::MeshTemplateElementCollection::add_quad_2d_C2,"Adds a second-order quadrilateral element by nine node indices")
		.def("add_tri_2d_C1", &pyoomph::MeshTemplateElementCollection::add_tri_2d_C1, "Adds a triangular element by three node indices")
		.def("add_SV_tri_2d_C1", &pyoomph::MeshTemplateElementCollection::add_SV_tri_2d_C1, "Adds a Scott-Vogelius triangular element (discontinuous pressure) by three node indices")
		.def("add_tri_2d_C2", &pyoomph::MeshTemplateElementCollection::add_tri_2d_C2,"Adds a second-order triangular element by six node indices")
		.def("add_brick_3d_C1", &pyoomph::MeshTemplateElementCollection::add_brick_3d_C1,"Adds a hexahedral element by eight node indices")
		.def("add_brick_3d_C2", &pyoomph::MeshTemplateElementCollection::add_brick_3d_C2,"Adds a second-order hexahedral element by 27 node indices")
		.def("add_tetra_3d_C1", &pyoomph::MeshTemplateElementCollection::add_tetra_3d_C1,"Adds a tetrahedral element by four node indices. Either handedness may be passed: a left-handed tetrahedron is reordered (two vertices swapped) so that its face normals point outwards, since only the normals - not the volume - would notice the difference.")
		.def("add_tetra_3d_C2", &pyoomph::MeshTemplateElementCollection::add_tetra_3d_C2,"Adds a second-order tetrahedral element by ten node indices (4 vertices, then the mid-side nodes of the edges (0,1),(0,2),(0,3),(1,2),(2,3),(1,3)). Either handedness may be passed, as for add_tetra_3d_C1.")
		.def("add_wedge_3d_C1", &pyoomph::MeshTemplateElementCollection::add_wedge_3d_C1,"Adds a wedge element by six node indices")
		.def("add_wedge_3d_C2", &pyoomph::MeshTemplateElementCollection::add_wedge_3d_C2,"Adds a second-order wedge element by eighteen node indices")
		.def("add_pyramid_3d_C1", &pyoomph::MeshTemplateElementCollection::add_pyramid_3d_C1,"Adds a pyramid element by five node indices")
		.def("add_pyramid_3d_C2", &pyoomph::MeshTemplateElementCollection::add_pyramid_3d_C2,"Adds a second-order pyramid element by fourteen node indices")
		.def("nodal_dimension", &pyoomph::MeshTemplateElementCollection::nodal_dimension,"Returns the dimension of the Eulerian coordinates")
		.def("lagrangian_dimension", &pyoomph::MeshTemplateElementCollection::lagrangian_dimension,"Returns the dimension of the Lagrangian coordinates")
		.def("set_nodal_dimension", &pyoomph::MeshTemplateElementCollection::set_nodal_dimension,"Sets the dimension of the Eulerian coordinates")
		.def("set_lagrangian_dimension", &pyoomph::MeshTemplateElementCollection::set_lagrangian_dimension,"Sets the dimension of the Lagrangian coordinates")
		.def("get_element_dimension", &pyoomph::MeshTemplateElementCollection::get_element_dimension, "Returns the spatial dimension of the elements in this domain")
		.def("get_adjacent_boundary_names", &pyoomph::MeshTemplateElementCollection::get_adjacent_boundary_names, "Returns the names of all mesh boundaries adjacent to this domain")
		.def("set_all_nodes_as_boundary_nodes",&pyoomph::MeshTemplateElementCollection::set_all_nodes_as_boundary_nodes, "Marks every node of this domain as a boundary node, e.g. for domains that consist purely of interface elements")
		.def("set_element_code", &pyoomph::MeshTemplateElementCollection::set_element_code, nb::arg("jitcode"), "Assigns the compiled equation code used to create the elements of this domain").
		doc()="A collection of bulk elements, i.e. a bulk domain of a mesh. Must be created as part of a :py:class:`~pyoomph.meshes.mesh.MeshTemplate` by :py:meth:`~pyoomph.meshes.mesh.MeshTemplate.new_domain`";

	nb::class_<pyoomph::MeshTemplate, pyoomph::PyMeshTemplateTrampoline>(m, "MeshTemplate")
		.def(nb::init<>())
		.def("_set_problem", &pyoomph::MeshTemplate::_set_problem, nb::arg("problem").none(), "Associates this mesh template with the given Problem (or None to clear it)")
		.def("_get_problem", &pyoomph::MeshTemplate::get_problem, nb::rv_policy::reference, "Return the Problem this mesh template is associated with (or None if not yet set)")
		.def("get_node_position", &pyoomph::MeshTemplate::get_node_position, nb::arg("node_index"), "Returns the position [x, y, z] of the node at the given index of this template")
		.def("_new_bulk_element_collection", &pyoomph::MeshTemplate::new_bulk_element_collection, nb::rv_policy::reference, nb::arg("name"), "Internal: creates a new named bulk element domain (MeshTemplateElementCollection). Use MeshTemplate.new_domain instead, which also registers the domain in the template")
		// keep_alive<1,5>: the curved entity is stored as a bare borrowed pointer in MeshTemplateFacet
		// (and later in the MacroElements built from it), so without this the Python object may be
		// collected as soon as the caller's local goes out of scope -- which segfaults the macro map
		// during mesh generation. Tie its lifetime to the template that now points at it.
		.def("add_facet_to_boundary", &pyoomph::MeshTemplate::add_facet_to_boundary,"boundary_name"_a, "all_node_indices"_a,nb::arg("vertex_node_indices")=std::vector<pyoomph::nodeindex_t>(),nb::arg("curved_entity").none()=nullptr,nb::keep_alive<1,5>(),"Adds a list of nodes, i.e. a facet, to a boundary. Must pass all nodes of the facet, the vertex nodes and a potential curved entity for MacroElements")
		//.def("add_nodes_to_boundary", &pyoomph::MeshTemplate::add_nodes_to_boundary,"Adds a list of nodes, i.e. a facet, to a boundary")
		//.def("add_facet_to_curve_entity", &pyoomph::MeshTemplate::add_facet_to_curve_entity,"Adds a facet to a curved boundary so that e.g. additional nodes of refined meshes will be exactly on this curve")
		.def("add_nodes_to_boundary", [](pyoomph::MeshTemplate & self, const std::string &boundname, const std::vector<pyoomph::nodeindex_t> &ni){ throw_runtime_error("add_nodes_to_boundary is deprecated. Use add_facet_to_boundary instead"); }, nb::arg("boundary_name"), nb::arg("node_indices"))
		.def("add_facet_to_curve_entity",[](pyoomph::MeshTemplate & self, const std::vector<pyoomph::nodeindex_t> &ni, pyoomph::MeshTemplateCurvedEntity *curved=nullptr){ throw_runtime_error("add_facet_to_curve_entity is deprecated. Use add_facet_to_boundary instead"); }, nb::arg("node_indices"), nb::arg("curved_entity")=nullptr)
		.def("_find_opposite_interface_connections", &pyoomph::MeshTemplate::_find_opposite_interface_connections, "Finds, for every pair of boundaries registered as mutually opposite interfaces, the corresponding node/facet connections between them (used for e.g. two-sided interfaces)")
		.def("_find_interface_intersections", &pyoomph::MeshTemplate::_find_interface_intersections, "Finds the set of boundary names where two or more interfaces intersect (e.g. contact lines/triple points)")
		.def("_add_periodic_node_pair", &pyoomph::MeshTemplate::add_periodic_node_pair, "n_mst"_a, "n_slv"_a, "Internal low-level periodicity: registers the node at index n_slv as periodic copy of the node at index n_mst. Prefer the PeriodicBC equation; this route cannot patch the mid-side corner nodes of a doubly periodic mesh")
		.def("add_node_unique", &pyoomph::MeshTemplate::add_node_unique, "x"_a, "y"_a = 0.0, "z"_a = 0.0,"Adds a node at the given position. If there is already a node at this position,no new node is created")
		.def("add_node", &pyoomph::MeshTemplate::add_node, "x"_a, "y"_a = 0.0, "z"_a = 0.0,"Adds a node at the given position. Creates overlapping nodes, if there is already a node at this position.")
		.def("_reset", &pyoomph::MeshTemplate::reset, "Clears all nodes, domains and boundary information of this mesh template, so it can be rebuilt from scratch")
		.doc()="A base class for the MeshTemplate class in pyoomph";

	// A mesh built from a 1d part of a MeshTemplate (i.e. a chain of line elements), with the
	// adaptive-refinement and boundary-setup machinery specific to one spatial dimension.
	nb::class_<TemplatedMeshBase1dHandle, MeshHandleBase>(m, "TemplatedMeshBase1d")
		.def(nb::init<>())
		.def("_set_problem",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self, pyoomph::Problem *p, pyoomph::DynamicJITCode *inst)
			 { self->_set_problem(p, inst); }), nb::arg("problem"), nb::arg("jitcode").none())
		.def(
			"_get_problem",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self)
			{ return self->get_problem(); }),
			nb::rv_policy::reference)
		.def("refinement_possible",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self)
			 { return true; }), "Returns whether adaptive refinement is possible for this mesh (always True for 1d meshes)")
		.def(
			"refine_uniformly",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self, unsigned int num)
			{for (unsigned int i=0;i<num;i++) self->refine_uniformly(); }),
			"num"_a = 1, "Uniformly refines this mesh the given number of times")
		.def(
			"unrefine_uniformly",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self, unsigned int num)
			{for (unsigned int i=0;i<num;i++) if (self->unrefine_uniformly()) return true; return false; }),
			"num"_a = 1, "Uniformly unrefines this mesh up to the given number of times; returns True if unrefinement was not fully possible (e.g. the coarsest level was reached)")
		.def("generate_from_template",handle_method<TemplatedMeshBase1dHandle>(&pyoomph::TemplatedMeshBase1d::generate_from_template), nb::arg("template_collection"), "Builds this mesh's elements and nodes from the given 1d domain of a MeshTemplate")
		.def("refine_selected_elements",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *m, std::vector<unsigned int> inds)
			 { oomph::Vector<unsigned> oomphvec(inds.size()); for (unsigned int i=0;i<inds.size();i++) oomphvec[i]=inds[i]; m->refine_selected_elements(oomphvec); }), nb::arg("element_indices"), "Refines only the elements at the given indices in this mesh")
		.def("setup_boundary_element_info",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self)
			 { std::ostringstream oss; self->setup_boundary_element_info(oss); }), "(Re-)builds the lookup of which elements are adjacent to which mesh boundary")
		.def("facet_adjacency_summary",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self)
			 { return self->facet_adjacency_summary(); }), "Returns [n_facets, n_boundary_facets, n_interior_facets, max_incidence] of the facet-adjacency map (generic neighbour-finding primitive)")
		.def_prop_rw("identication_of_boundary_elements_by_facets",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self)
			 { return self->face_boundary_tags_valid; }),handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self, bool val) { if (val) self->seed_face_boundaries_from_facets(); else self->invalidate_face_boundary_tags(); }), "Controls whether boundary elements are identified from the per-face boundary tags seeded from the mesh template facets (True) or reconstructed from nodal boundary membership (False). Setting it to True re-seeds the tags from the template facets, setting it to False discards them.")
		.def("check_boundary_node_membership",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self)
			 { return self->check_boundary_node_membership_against_face_tags(); }), "Returns (spurious, missing): the number of (node, boundary) pairs where nodal boundary membership disagrees with the per-face boundary tags. spurious are marked but on no tagged face, missing are on a tagged face but not marked. Both should be zero; a nonzero missing in particular indicates a bug rather than something to repair.")
		.def_prop_rw("repair_boundary_node_membership",handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self)
			 { return self->repair_boundary_node_membership; }),handle_method<TemplatedMeshBase1dHandle>([](pyoomph::TemplatedMeshBase1d *self, bool val) { self->repair_boundary_node_membership = val; }), "Whether nodal boundary membership is corrected against the per-face boundary tags after every adaptation (default True). The refinement rules give a new node the boundaries shared by all its generating nodes, which over-marks whenever an element has two or more faces on the same boundary; on a mesh where each element meets a boundary in a single face the correction removes nothing.")
		.def("setup_tree_forest",handle_method<TemplatedMeshBase1dHandle>(&pyoomph::TemplatedMeshBase1d::setup_tree_forest), "Builds the binary tree forest used for adaptive mesh refinement of this 1d mesh");

	// A mesh built from a 2d part of a MeshTemplate (triangles/quads), with the corresponding
	// quadtree-based adaptive-refinement and boundary-setup machinery.
	nb::class_<TemplatedMeshBase2dHandle, MeshHandleBase>(m, "TemplatedMeshBase2d")
		.def(nb::init<>())
		.def("_set_problem",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self, pyoomph::Problem *p, pyoomph::DynamicJITCode *inst)
			 { self->_set_problem(p, inst); }), nb::arg("problem"), nb::arg("jitcode").none())
		.def(
			"_get_problem",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self)
			{ return self->get_problem(); }),
			nb::rv_policy::reference)
		.def("set_max_neighbour_finding_tolerance",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self, double tol)
			 {  oomph::Tree::max_neighbour_finding_tolerance() = tol; }), nb::arg("tolerance"), "Sets the geometric tolerance used by oomph-lib's quadtree neighbour-finding algorithm")
		.def("generate_from_template",handle_method<TemplatedMeshBase2dHandle>(&pyoomph::TemplatedMeshBase2d::generate_from_template), nb::arg("template_collection"), "Builds this mesh's elements and nodes from the given 2d domain of a MeshTemplate")
		.def("add_tri_C1",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self,pyoomph::Node *n1,pyoomph::Node *n2,pyoomph::Node *n3){self->add_tri_C1(n1,n2,n3);}), nb::arg("n1"), nb::arg("n2"), nb::arg("n3"), "Adds a linear (C1) triangular element with the given three nodes directly to this mesh")
		.def("add_tri_C1TB",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self,pyoomph::Node *n1,pyoomph::Node *n2,pyoomph::Node *n3,pyoomph::Node *n4=NULL){self->add_tri_C1TB(n1,n2,n3,n4);}), nb::arg("n1"), nb::arg("n2"), nb::arg("n3"), nb::arg("n4")=nullptr, "Adds a linear triangular element with an additional (optional) bubble node with the given nodes directly to this mesh")
		.def("refinement_possible",handle_method<TemplatedMeshBase2dHandle>(&pyoomph::TemplatedMeshBase2d::refinement_possible), "Returns whether adaptive refinement is possible for this mesh (e.g. False if it contains non-refineable elements)")
		.def(
			"refine_uniformly",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self, unsigned int num)
			{for (unsigned int i=0;i<num;i++) self->refine_uniformly(); }),
			"num"_a = 1, "Uniformly refines this mesh the given number of times")
		.def(
			"unrefine_uniformly",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self, unsigned int num)
			{for (unsigned int i=0;i<num;i++) if (self->unrefine_uniformly()) return true; return false; }),
			"num"_a = 1, "Uniformly unrefines this mesh up to the given number of times; returns True if unrefinement was not fully possible (e.g. the coarsest level was reached)")
		.def("setup_tree_forest",handle_method<TemplatedMeshBase2dHandle>(&pyoomph::TemplatedMeshBase2d::setup_tree_forest), "Builds the quadtree forest used for adaptive mesh refinement of this 2d mesh")
		.def("refine_selected_elements",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *m, std::vector<unsigned int> inds)
			 { oomph::Vector<unsigned> oomphvec(inds.size()); for (unsigned int i=0;i<inds.size();i++) oomphvec[i]=inds[i]; m->refine_selected_elements(oomphvec); }), nb::arg("element_indices"), "Refines only the elements at the given indices in this mesh")
		 .def_prop_rw("identication_of_boundary_elements_by_facets",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self)
			 { return self->face_boundary_tags_valid; }),handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self, bool val) { if (val) self->seed_face_boundaries_from_facets(); else self->invalidate_face_boundary_tags(); }), "Controls whether boundary elements are identified from the per-face boundary tags seeded from the mesh template facets (True) or reconstructed from nodal boundary membership (False). Setting it to True re-seeds the tags from the template facets, setting it to False discards them.")
		.def("check_boundary_node_membership",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self)
			 { return self->check_boundary_node_membership_against_face_tags(); }), "Returns (spurious, missing): the number of (node, boundary) pairs where nodal boundary membership disagrees with the per-face boundary tags. spurious are marked but on no tagged face, missing are on a tagged face but not marked. Both should be zero; a nonzero missing in particular indicates a bug rather than something to repair.")
		.def_prop_rw("repair_boundary_node_membership",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self)
			 { return self->repair_boundary_node_membership; }),handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self, bool val) { self->repair_boundary_node_membership = val; }), "Whether nodal boundary membership is corrected against the per-face boundary tags after every adaptation (default True). The refinement rules give a new node the boundaries shared by all its generating nodes, which over-marks whenever an element has two or more faces on the same boundary; on a mesh where each element meets a boundary in a single face the correction removes nothing.")
		.def("facet_adjacency_summary",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self)
			 { return self->facet_adjacency_summary(); }), "Returns [n_facets, n_boundary_facets, n_interior_facets, max_incidence] of the facet-adjacency map (generic neighbour-finding primitive)")
		.def("setup_boundary_element_info",handle_method<TemplatedMeshBase2dHandle>([](pyoomph::TemplatedMeshBase2d *self)
			 { std::ostringstream oss; self->setup_boundary_element_info(oss); }), "(Re-)builds the lookup of which elements are adjacent to which mesh boundary");

	// A mesh built from a 3d part of a MeshTemplate (tets/bricks/...), with the corresponding
	// octree-based adaptive-refinement and boundary-setup machinery.
	nb::class_<TemplatedMeshBase3dHandle, MeshHandleBase>(m, "TemplatedMeshBase3d")
		.def(nb::init<>())
		.def("_set_problem",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self, pyoomph::Problem *p, pyoomph::DynamicJITCode *inst)
			 { self->_set_problem(p, inst); }), nb::arg("problem"), nb::arg("jitcode").none())
		.def(
			"_get_problem",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self)
			{ return self->get_problem(); }),
			nb::rv_policy::reference)
		.def("generate_from_template",handle_method<TemplatedMeshBase3dHandle>(&pyoomph::TemplatedMeshBase3d::generate_from_template), nb::arg("template_collection"), "Builds this mesh's elements and nodes from the given 3d domain of a MeshTemplate")
		.def("refinement_possible",handle_method<TemplatedMeshBase3dHandle>(&pyoomph::TemplatedMeshBase3d::refinement_possible), "Returns whether adaptive refinement is possible for this mesh (e.g. False if it contains non-refineable elements)")
		.def(
			"refine_uniformly",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self, unsigned int num)
			{for (unsigned int i=0;i<num;i++) self->refine_uniformly(); }),
			"num"_a = 1, "Uniformly refines this mesh the given number of times")
		.def(
			"unrefine_uniformly",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self, unsigned int num)
			{ for (unsigned int i=0;i<num;i++) if (self->unrefine_uniformly()) return true; return false; }),
			"num"_a = 1, "Uniformly unrefines this mesh up to the given number of times; returns True if unrefinement was not fully possible (e.g. the coarsest level was reached)")
		.def("setup_tree_forest",handle_method<TemplatedMeshBase3dHandle>(&pyoomph::TemplatedMeshBase3d::setup_tree_forest), "Builds the octree forest used for adaptive mesh refinement of this 3d mesh")
		.def("refine_selected_elements",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *m, std::vector<unsigned int> inds)
			 { oomph::Vector<unsigned> oomphvec(inds.size()); for (unsigned int i=0;i<inds.size();i++) oomphvec[i]=inds[i]; m->refine_selected_elements(oomphvec); }), nb::arg("element_indices"), "Refines only the elements at the given indices in this mesh")
		.def_prop_rw("identication_of_boundary_elements_by_facets",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self)
			 { return self->face_boundary_tags_valid; }),handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self, bool val) { if (val) self->seed_face_boundaries_from_facets(); else self->invalidate_face_boundary_tags(); }), "Controls whether boundary elements are identified from the per-face boundary tags seeded from the mesh template facets (True) or reconstructed from nodal boundary membership (False). Setting it to True re-seeds the tags from the template facets, setting it to False discards them.")
		.def("check_boundary_node_membership",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self)
			 { return self->check_boundary_node_membership_against_face_tags(); }), "Returns (spurious, missing): the number of (node, boundary) pairs where nodal boundary membership disagrees with the per-face boundary tags. spurious are marked but on no tagged face, missing are on a tagged face but not marked. Both should be zero; a nonzero missing in particular indicates a bug rather than something to repair.")
		.def_prop_rw("repair_boundary_node_membership",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self)
			 { return self->repair_boundary_node_membership; }),handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self, bool val) { self->repair_boundary_node_membership = val; }), "Whether nodal boundary membership is corrected against the per-face boundary tags after every adaptation (default True). The refinement rules give a new node the boundaries shared by all its generating nodes, which over-marks whenever an element has two or more faces on the same boundary; on a mesh where each element meets a boundary in a single face the correction removes nothing.")
		.def("facet_adjacency_summary",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self)
			 { return self->facet_adjacency_summary(); }), "Returns [n_facets, n_boundary_facets, n_interior_facets, max_incidence] of the facet-adjacency map (generic neighbour-finding primitive)")
		.def("setup_boundary_element_info",handle_method<TemplatedMeshBase3dHandle>([](pyoomph::TemplatedMeshBase3d *self)
			 { std::ostringstream oss; self->setup_boundary_element_info(oss); }), "(Re-)builds the lookup of which elements are adjacent to which mesh boundary");

	// A mesh of interface elements attached to a boundary of a bulk mesh (e.g. for surface tension,
	// contact lines, or coupling two bulk domains); see pyoomph::InterfaceMesh in mesh.hpp.
	nb::class_<InterfaceMeshHandle, MeshHandleBase>(m, "InterfaceMesh")
		.def("clear_before_adapt",handle_method<InterfaceMeshHandle>(&pyoomph::InterfaceMesh::clear_before_adapt), "Removes this interface mesh's elements before the adjacent bulk mesh is adapted; they are regenerated afterwards by rebuild_after_adapt")
		.def("nullify_selected_bulk_dofs",handle_method<InterfaceMeshHandle>(&pyoomph::InterfaceMesh::nullify_selected_bulk_dofs), "Nullifies the contribution of selected bulk degrees of freedom that are being superseded by this interface's own degrees of freedom")
		.def("_connect_interface_elements_by_kdtree",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self, MeshHandleBase *other)
			 { self->connect_interface_elements_by_kdtree(dynamic_cast<pyoomph::InterfaceMesh *>(other->mesh())); }), nb::arg("other"), "Connects this interface mesh's elements to the spatially closest elements of another interface mesh using a kd-tree search, e.g. to set up two-sided interfaces")
		.def("rebuild_after_adapt",handle_method<InterfaceMeshHandle>(&pyoomph::InterfaceMesh::rebuild_after_adapt), "Regenerates this interface mesh's elements after the adjacent bulk mesh has been adapted")
		.def("get_structural_path_depth",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self) { return self->get_structural_path_depth(); }),
			 "The number of refinement levels between the deepest bulk element this interface hangs off and its root")
		.def("get_interface_element_structural_keys",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self, unsigned width)
			 {
			 auto v=self->get_interface_element_structural_keys(width);
			 return vector_to_ndarray(v); }), nb::arg("width")=0,
			 "For every element of this interface, in local element order, the root element index in the undistributed base "
			 "mesh, the refinement path packed into `width` words (0: as many as needed here) and the face index in the bulk "
			 "element, as a flat array of (2+width)*nelement entries. A face "
			 "element has no refinement tree of its own, so this addresses it through the bulk element it is attached to; the "
			 "result is independent of the partition, which is what lets a state file written on one number of processes be "
			 "read on another. Entries are -1 when the base element indices have not been assigned yet.")
		.def("get_discontinuous_unrestored_elements",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self)
			 { return self->get_discontinuous_unrestored_elements(); }), "Indices of the elements whose own discontinuous fields the last transfer - after an adaptation or a remeshing - could neither take from the old mesh nor fill from a recovery expression (Equations.set_facet_recovery), i.e. the ones left at zero. Describes that last transfer, not the current values, so it is unchanged by a subsequent solve")
		.def("get_own_nodal_dg_fields",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self)
			 { return self->get_own_nodal_dg_fields(); }), "Names and spaces of the nodal discontinuous (D1/D2/...) fields this interface mesh declares itself, as opposed to the ones it merely reads from the bulk domain it sits on. Empty if there are none")
		.def("interpolate_discontinuous_data_from",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self, MeshHandleBase *old)
			 { self->interpolate_discontinuous_data_from(dynamic_cast<pyoomph::InterfaceMesh *>(old->mesh())); }), nb::arg("old"), "Transfers this interface mesh's own discontinuous fields - DL, D0 and the nodal DG spaces - including their time history, from the corresponding interface mesh of a superseded mesh after a remeshing. Elements that receive nothing are filled from their recovery expressions (Equations.set_facet_recovery) or else left at zero and listed by get_discontinuous_unrestored_elements()")
		.def("set_opposite_interface_offset_vector",handle_method<InterfaceMeshHandle>(&pyoomph::InterfaceMesh::set_opposite_interface_offset_vector), nb::arg("offset"), "Sets a constant coordinate offset applied when matching this interface to its opposite side (e.g. for periodic geometries)")
		.def("get_opposite_interface_offset_vector",handle_method<InterfaceMeshHandle>(&pyoomph::InterfaceMesh::get_opposite_interface_offset_vector), "Returns the coordinate offset applied when matching this interface to its opposite side")
		.def("update_zeta_in_buffer",handle_method<InterfaceMeshHandle>(&pyoomph::InterfaceMesh::update_zeta_in_buffer), "Updates the buffered intrinsic (zeta) coordinates of the interface nodes, used for locating the opposite side of a two-sided interface")
		.def("update_equation_remapping",handle_method<InterfaceMeshHandle>(&pyoomph::InterfaceMesh::update_equation_remapping), "Updates the mapping between this interface's local equation numbers and the global equation numbers after the dof numbering has changed")
		// get_bulk_mesh is NOT bound: with the MeshHandle machinery there is no bare pyoomph::Mesh*
		// nanobind type to return it as any more, and the Python InterfaceMesh wrapper already
		// stores the parent mesh directly (self._parent), which get_bulk_mesh() just returns.
		.def(
			"_get_problem",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self)
			{ return self->get_problem(); }),
			nb::rv_policy::reference)
		.def("_set_problem",handle_method<InterfaceMeshHandle>([](pyoomph::InterfaceMesh *self, pyoomph::Problem *p, pyoomph::DynamicJITCode *inst)
			 { self->_set_problem(p, inst); }), nb::arg("problem"), nb::arg("jitcode").none())
		//  .def(nb::init<pyoomph::Problem*>());
		.def(nb::init<>());

	m.def("jit_library_is_loaded", &pyoomph::jit_library_is_loaded, nb::arg("filename"),
		  "Whether some Problem in this process currently has the named JIT-compiled shared library loaded. dlopen dedupes by inode, so a second Problem that resolves an element code to an already-loaded path silently gets the first Problem's compiled equations; ask this before compiling and choose a different path instead.");
	m.def("set_tolerance_for_singular_jacobian", [](double tol)
		  { oomph::FiniteElement::Tolerance_for_singular_jacobian = tol; }, nb::arg("tolerance"), "Sets the tolerance below which the local coordinate-to-Eulerian Jacobian of an element is considered singular (raising an error)");
	// set_interpolate_new_interface_dofs and set_use_eigen_Z2_error_estimators used to write a
	// process-wide static and are now Problem methods (see Problem.set_* in nanobind/problem.cpp):
	// Problem.remesh_handler_during_multistep switches interface-dof interpolation off and on again
	// around its remesh, which with two Problems alive also switched it for the other one.
	m.def("set_detect_inverted_elements", [](bool on)
		  { pyoomph::BulkElementBase::detect_inverted_elements = on; }, nb::arg("on"), "Globally controls whether an element that has turned inside out raises an error while its shape buffer is filled, i.e. whether the signed determinant of the Eulerian mapping dx/ds is required to be strictly positive at every integration point. Only applies where that mapping is square (element dimension equal to nodal dimension); interface elements have no orientation and are skipped. Off by default. When on, adaptive time stepping and arclength continuation catch the error and retry with a smaller step instead of continuing on a folded mesh; the check costs roughly 2% of the assembly time while enabled and nothing while disabled");
	m.def("get_detect_inverted_elements", []()
		  { return pyoomph::BulkElementBase::detect_inverted_elements; }, "Whether an inverted element raises an error during assembly (see set_detect_inverted_elements)");

	// --- Conforming refinement across coupled domain interfaces (see refinement_coupling.hpp) ------
	// Both entry points take the coupled interfaces as a plain list of
	// (bulk mesh A, boundary name A, bulk mesh B, boundary name B, offset A->B) and are stateless.
	// Deliberately so: the interface MESHES are destroyed and rebuilt on every adapt, and the bulk
	// meshes themselves are replaced by remeshing, so nothing here may outlive a single call.
	m.def("_enforce_interface_conformity", [](const std::vector<std::tuple<MeshHandleBase *, std::string, MeshHandleBase *, std::string, std::vector<double>>> &conns, unsigned max_rounds)
		  {
			std::vector<pyoomph::CoupledInterfacePair> pairs;
			for (const auto &c : conns)
			{
				pyoomph::CoupledInterfacePair p;
				p.meshA = std::get<0>(c) ? std::get<0>(c)->mesh() : NULL;
				p.bnameA = std::get<1>(c);
				p.meshB = std::get<2>(c) ? std::get<2>(c)->mesh() : NULL;
				p.bnameB = std::get<3>(c);
				p.offset = std::get<4>(c);
				pairs.push_back(p);
			}
			unsigned n_vertex_balance = 0;
			const unsigned n_repaired = pyoomph::enforce_interface_conformity(pairs, max_rounds, &n_vertex_balance);
			return std::make_pair(n_repaired, n_vertex_balance); },
		  nb::arg("connections"), nb::arg("max_rounds") = 40,
		  "Refines the coarser side of every coupled interface until both sides carry identical boundary facets, interleaved with each mesh's own 2:1 balancing and with the vertex-connected balance closure; returns (elements refined to repair facet conformity, elements refined by the vertex closure)");

	m.def("_harmonise_adapt_selection", [](const std::vector<std::tuple<MeshHandleBase *, std::string, MeshHandleBase *, std::string, std::vector<double>>> &conns, unsigned max_rounds)
		  {
			std::vector<pyoomph::CoupledInterfacePair> pairs;
			for (const auto &c : conns)
			{
				pyoomph::CoupledInterfacePair p;
				p.meshA = std::get<0>(c) ? std::get<0>(c)->mesh() : NULL;
				p.bnameA = std::get<1>(c);
				p.meshB = std::get<2>(c) ? std::get<2>(c)->mesh() : NULL;
				p.bnameB = std::get<3>(c);
				p.offset = std::get<4>(c);
				pairs.push_back(p);
			}
			return pyoomph::harmonise_adapt_selection(pairs, max_rounds); },
		  nb::arg("connections"), nb::arg("max_rounds") = 40,
		  "Reconciles the pending refine/unrefine flags of the two sides of every coupled interface, to be called between Mesh._adapt_select and Mesh._adapt_execute; returns the number of flag changes made");

	m.def("_check_interface_conformity", [](const std::vector<std::tuple<MeshHandleBase *, std::string, MeshHandleBase *, std::string, std::vector<double>>> &conns, const std::string &when, int mode)
		  {
			std::vector<pyoomph::CoupledInterfacePair> pairs;
			for (const auto &c : conns)
			{
				pyoomph::CoupledInterfacePair p;
				p.meshA = std::get<0>(c) ? std::get<0>(c)->mesh() : NULL;
				p.bnameA = std::get<1>(c);
				p.meshB = std::get<2>(c) ? std::get<2>(c)->mesh() : NULL;
				p.bnameB = std::get<3>(c);
				p.offset = std::get<4>(c);
				pairs.push_back(p);
			}
			return pyoomph::check_interface_conformity(pairs, when, mode); },
		  nb::arg("connections"), nb::arg("when") = "", nb::arg("mode") = 1,
		  "Counts boundary facets of a coupled interface that have no counterpart on the opposite side; mode 0 silent, 1 report, 2 throw. Collective: every process must call it");

	// Reshape a flat vector into an (n, ncol) numpy array owned by Python.
	auto tracer_matrix = [](const std::vector<double> &v, size_t ncol) -> nb::ndarray<nb::numpy, double>
	{
		double *dest = new double[v.size() ? v.size() : 1];
		for (size_t i = 0; i < v.size(); i++)
			dest[i] = v[i];
		nb::capsule owner(dest, [](void *p) noexcept { delete[] (double *)p; });
		if (!ncol)
			return nb::ndarray<nb::numpy, double>(dest, {(size_t)0}, owner);
		return nb::ndarray<nb::numpy, double>(dest, {v.size() / ncol, ncol}, owner);
	};

	nb::class_<pyoomph::TracerCollection>(m, "TracerCollection")
		.def(nb::init<std::string>())
		.def("_set_mesh", [](pyoomph::TracerCollection *self, MeshHandleBase *mesh_h)
			 { self->set_mesh(mesh_h->mesh()); },
			 "Attaches this collection to a mesh. The mesh may be a bulk domain (codimension 0) or an interface of one (codimension 1); on an interface the tracers are advected tangentially and co-move with it normally")
		.def("_set_num_payloads", &pyoomph::TracerCollection::set_num_payloads,
			 "Declares how many path-integrated scalars each particle carries; must match what the generated code registered")
		.def("_advect_all", &pyoomph::TracerCollection::advect_all,
			 "Advects every particle through one accepted timestep, using adaptive Runge-Kutta sub-steps over the time-interpolated mesh configuration")
		.def("_relocate_all", &pyoomph::TracerCollection::relocate_all, nb::arg("time_level") = 0,
			 "Re-derives every particle's element and local coordinate from its stored position, in the mesh configuration at the given nodal time-history level. Needed after adaptation or remeshing; particles that no longer lie in the mesh are dropped")
		.def("_save_state", [](pyoomph::TracerCollection *t, bool with_history)
			 {std::vector<double> pos; std::vector<long long> ids; t->_save_state(pos,ids,with_history); return std::make_tuple(vector_to_ndarray(pos),vector_to_ndarray(ids)); },
			 nb::arg("with_history") = true,
			 "Serialises positions/payloads and (id, tag) pairs of all particles, for checkpointing. With with_history, the rolling position history the trail plots read is written as well, which makes the (id, tag) array three entries per particle and appends the samples to the position array")
		.def("_load_state", [](pyoomph::TracerCollection *t, std::vector<double> pos, std::vector<long long> ids, bool with_history)
			 { t->_load_state(pos, ids, with_history); },
			 nb::arg("positions"), nb::arg("ids"), nb::arg("with_history") = true,
			 "Replaces all particles by those of a previously saved state, restoring their identities and, if it is in the data, their position history. with_history must match what _save_state was called with")
		.def("_set_transfer_interface", &pyoomph::TracerCollection::set_transfer_interface,
			 "Registers that particles crossing the given mesh boundary are handed over to another collection instead of being dropped")
		.def("get_wraps_last_step", &pyoomph::TracerCollection::get_wraps_last_step,
			 "How many particles the last advection re-injected at a periodic image lying in this process's own part of the mesh")
		.def("get_pins_last_step", &pyoomph::TracerCollection::get_pins_last_step,
			 "How many particles the last advection pinned to the end of their interface, having run out of local coordinate there with no neighbouring domain to hand them to")
		.def("get_reinjections_last_step", &pyoomph::TracerCollection::get_reinjections_last_step,
			 "How many particles the last advection took over from another process's periodic wrap, because the image was not in that process's mesh. Disjoint from get_wraps_last_step(), and zero in a serial run")
		.def("_add_periodic_wrap", &pyoomph::TracerCollection::add_periodic_wrap, nb::arg("shift"),
			 "Declares the domain periodic by the given shift vector: a particle leaving the mesh is re-injected at its position plus the shift, if that lands inside, and finishes the rest of its timestep there. Registering the same shift twice is a no-op")
		.def("_clear_periodic_wraps", &pyoomph::TracerCollection::clear_periodic_wraps,
			 "Removes all periodic wraps registered with _add_periodic_wrap")
		.def("get_periodic_wraps", [](pyoomph::TracerCollection *coll)
			 { return coll->get_periodic_wraps(); },
			 "The shift vectors registered as periodic images of this domain")
		.def(
			"add_tracer", [](pyoomph::TracerCollection *coll, const std::vector<double> &pos, int tag,
							 const std::vector<double> &payload)
			{ return (long long)coll->add_tracer(pos, tag, payload); },
			nb::arg("position"), nb::arg("tag") = 0, nb::arg("payload") = std::vector<double>(),
			"Adds one particle at a physical position and returns its globally unique id, or 0 if the position does not lie in the mesh")
		.def(
			"add_tracers_collective", [](pyoomph::TracerCollection *coll, const std::vector<double> &pos,
										 const std::vector<int> &tags, const std::vector<double> &payload)
			{ return coll->add_tracers_collective(pos, tags, payload); },
			nb::arg("positions"), nb::arg("tags") = std::vector<int>(), nb::arg("payload") = std::vector<double>(),
			"COLLECTIVE. Adds one particle per candidate position, given as a flat array. Every process must pass the same candidates; each ends up on exactly one process and gets an identity derived from its index, so the particle set does not depend on how the mesh is partitioned. Returns how many candidates lay outside the mesh everywhere")
		.def("remove_tracer", [](pyoomph::TracerCollection *coll, long long id)
			 { return coll->remove_tracer((pyoomph::TracerId)id); }, nb::arg("id"),
			 "Removes the particle with this id; returns whether one was found")
		.def("nlocal_dead", &pyoomph::TracerCollection::nlocal_dead,
			 "Number of particles that have left this process's mesh but whose trail is still fading. They are not part of the simulation any more - not advected, not gathered, not written to a state file - and are forgotten once their trail has aged out of the history window")
		.def("get_dead_ids", [](pyoomph::TracerCollection *coll)
			 { return coll->get_dead_ids(); },
			 "Identities of the particles whose trail is still fading. Local, never gathered: a dead particle is in nobody's mesh, so no process can be said to own it. get_history() still answers for them, which is what a trail plot needs")
		.def("nglobal", [](pyoomph::TracerCollection *coll) { return coll->nglobal(); },
			 "COLLECTIVE. Number of particles over all processes")
		.def("gather_positions", [tracer_matrix](pyoomph::TracerCollection *coll)
			 { return tracer_matrix(coll->gather_positions(), coll->get_coordinate_dimension()); },
			 "COLLECTIVE. Positions of every process's particles, sorted by identity, so the result is the same on every process and independent of the partitioning")
		.def("gather_payloads", [tracer_matrix](pyoomph::TracerCollection *coll)
			 { return tracer_matrix(coll->gather_payloads(), coll->get_num_payloads()); },
			 "COLLECTIVE. Path-integrated scalars of every process's particles, in the same order as gather_positions()")
		.def("gather_ids", [](pyoomph::TracerCollection *coll)
			 { return vector_to_ndarray(coll->gather_ids()); },
			 "COLLECTIVE. Identities of every process's particles, ascending")
		.def("gather_tags", [](pyoomph::TracerCollection *coll)
			 { return vector_to_ndarray(coll->gather_tags()); },
			 "COLLECTIVE. Tags of every process's particles, in the same order as gather_positions()")
		.def("clear", &pyoomph::TracerCollection::clear, "Removes all particles")
		.def("nlocal", &pyoomph::TracerCollection::nlocal, "Number of particles held by this process")
		.def("get_codimension", &pyoomph::TracerCollection::get_codimension,
			 "0 for tracers in a bulk domain, 1 for tracers confined to an interface")
		.def("get_coordinate_dimension", &pyoomph::TracerCollection::get_coordinate_dimension,
			 "Number of spatial components of a particle position, i.e. the nodal dimension of the mesh. On an interface this is one more than the element dimension")
		.def("get_relocations_last_step", &pyoomph::TracerCollection::get_relocations_last_step,
			 "How many particles had to be located from scratch during the last advection, i.e. were holding an element pointer the mesh had invalidated by adapting or remeshing. Zero on a step where the mesh did not change")
		.def("step_statistics", &pyoomph::TracerCollection::step_statistics,
			 "One-line summary of the last advection: particle count, sub-steps taken and rejected, element changes, particles lost")
		.def_rw("rtol", &pyoomph::TracerCollection::rtol,
				"Relative tolerance of the adaptive sub-step controller, in units of the particle position")
		.def_rw("atol", &pyoomph::TracerCollection::atol, "Absolute tolerance of the adaptive sub-step controller")
		.def_rw("history_window", &pyoomph::TracerCollection::history_window,
				"Length of the rolling position history kept for trails, in nondimensional time; 0 disables it")
		.def_rw("history_capacity", &pyoomph::TracerCollection::history_capacity,
				"Maximum number of history samples per particle; the window is additionally limited by this")
		.def_rw("history_min_interval", &pyoomph::TracerCollection::history_min_interval,
				"Smallest time between two stored history samples; 0 stores every accepted sub-step. Only relevant with history_substeps, where the sub-step density is chosen by the error controller and is typically far higher than a trail needs - over a hundred samples per timestep at a tight rtol. The sample that closes a timestep is always kept, so the head of a trail is the particle's current position")
		.def_rw("history_substeps", &pyoomph::TracerCollection::history_substeps,
				"Record a history sample at every accepted adaptive sub-step instead of once per timestep. The sub-step positions are computed by the integrator anyway, so this only stores what would otherwise be discarded, and it is what turns a trail from a polyline through the timestep endpoints into a resolved trajectory. The samples are not equally spaced in time: the adaptive controller takes short sub-steps exactly where the path curves most, which is where a polyline is worst. Costs one ring-buffer write per sub-step and fills history_capacity faster, so raise that alongside it")
		.def_rw("time_interpolation_order", &pyoomph::TracerCollection::time_interpolation_order,
				"Order of the in-step Lagrange interpolation of the nodal positions: 1 uses two history levels, 2 uses three, -1 takes the best the stored history allows")
		.def_rw("fixed_substeps", &pyoomph::TracerCollection::fixed_substeps,
				"If positive, uses this many uniform sub-steps per timestep instead of the error controller. Only useful for order-of-convergence tests")
		.def_rw("max_substeps", &pyoomph::TracerCollection::max_substeps,
				"Hard upper bound on the sub-steps one particle may take within one timestep. Exceeding it throws: it is a backstop against a runaway, not a budget to be spent")
		.def_rw("max_migration_rounds", &pyoomph::TracerCollection::max_migration_rounds,
				"Hard upper bound on the rounds of MPI migration and periodic re-injection per timestep. Exceeding it throws, since a particle still unfinished by then is bouncing between processes")
		.def_rw("max_periodic_wraps", &pyoomph::TracerCollection::max_periodic_wraps,
				"How many times one particle may be re-injected at a periodic image within a single timestep")
		.def("get_positions", [tracer_matrix](pyoomph::TracerCollection *coll)
			 { return tracer_matrix(coll->get_positions(), coll->get_coordinate_dimension()); },
			 "Current physical positions, one row per particle")
		.def("get_payloads", [tracer_matrix](pyoomph::TracerCollection *coll)
			 { return tracer_matrix(coll->get_payloads(), coll->get_num_payloads()); },
			 "Path-integrated scalars, one row per particle")
		.def("get_ids", [](pyoomph::TracerCollection *coll)
			 { return vector_to_ndarray(coll->get_ids()); },
			 "Globally unique, never-recycled identity of each particle, in the same order as get_positions()")
		.def("get_tags", [](pyoomph::TracerCollection *coll)
			 { return vector_to_ndarray(coll->get_tags()); },
			 "User tag of each particle, in the same order as get_positions()")
		.def("get_history", [tracer_matrix](pyoomph::TracerCollection *coll, long long id)
			 { return tracer_matrix(coll->get_history_of((pyoomph::TracerId)id), 1 + coll->get_coordinate_dimension()); },
			 nb::arg("id"),
			 "Rolling position history of one particle as rows of (time, position...), oldest first. Empty unless history_window was set");
	 
	 
	 delete py_decl_OomphData;
	 delete py_decl_MeshHandleBase;
	 delete py_decl_GeneralisedElement;
}
