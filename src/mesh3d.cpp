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



#include "mesh.hpp"
#include "nodes.hpp"
#include "meshtemplate.hpp"
#include "problem.hpp"
#include "elements.hpp"
#include "mesh3d.hpp"
#include <array>

#include "Telements.h"
// #include "unstructured_two_d_mesh_geometry_base.h"

#include "exception.hpp"

namespace pyoomph
{


	// True only if every element in the mesh is a brick (h-refinement via an OcTreeForest is only
	// implemented for pure-brick meshes). Also issues a one-off warning (per mesh) if adaptive
	// refinement was requested but the mesh contains non-brick (e.g. tetrahedral) elements.
	bool TemplatedMeshBase3d::refinement_possible()
	{
		// h-refinement via the OcTree hierarchy is implemented for pure-brick meshes and (branch
		// mixed_adapt) pure-tetrahedron meshes (a tet refines 1->8, reusing the OcTree's 8-son
		// bookkeeping, with geometric node-sharing/hanging). Mixed brick+tet is not yet supported.
		// One cast per element for all five questions: element_family() is cached on the element,
		// whereas each of the four dynamic_casts this used to do walks the virtual-inheritance diamond
		// (~1500 cycles a piece) - and it did them twice, once here and once in the allRefinable loop
		// below, which is now folded into the same pass.
		bool allQ = true, allT = true, allW = true, allP = true;
		bool allRefinable = true; // every element is a refineable family: brick/tet/wedge/pyramid
		for (unsigned int i = 0; i < this->nelement(); i++)
		{
			pyoomph::BulkElementBase *be = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(i));
			BulkElementBase::ElementFamily fam = (be ? be->element_family() : BulkElementBase::EF_OTHER);
			bool is_brick = (fam == BulkElementBase::EF_BRICK);
			bool is_tet = (fam == BulkElementBase::EF_SIMPLEX);
			bool is_wedge = (fam == BulkElementBase::EF_WEDGE);
			bool is_pyramid = (fam == BulkElementBase::EF_PYRAMID);
			allQ = allQ && is_brick;
			allT = allT && is_tet;
			allW = allW && is_wedge;
			allP = allP && is_pyramid;
			allRefinable = allRefinable && (is_brick || is_tet || is_wedge || is_pyramid);
		}
		// Pure-brick, pure-tet, or (branch mixed_adapt) pure-wedge meshes refine 1->8 via the OcTree; a
		// wedge refines its triangular cross-section 1->4 and its extrusion 1->2 (shape-closed). A pure-
		// pyramid mesh refines with HETEROGENEOUS offspring (1 pyramid -> 6 pyramids + 4 tets), so its
		// leaves become a mix of pyramids and tets after the first level.
		//
		// A MIXED mesh -- any combination of bricks, tets, wedges and pyramids -- also refines: all four
		// families key their new interface nodes into one shared weight-augmented registry (via
		// RefineablePyramidElement::Mixed_forest_active), so elements of different shapes sharing a face (a
		// brick meets a pyramid base / wedge side on a QUAD; a tet meets a wedge/pyramid on a TRIANGLE) produce
		// one shared node, not a torn pair. In a mixed mesh a brick refines through the registry
		// (build_as_brick_son) rather than oomph-lib's native octree node-reuse.
		if (allQ || allT || allW || allP || allRefinable)
		{
			return true;
		}
		else
		{
			if (this->max_refinement_level() && !issued_tri_refinement_warning && !this->problem->is_quiet())
			{
				std::cerr << "WARNING: Mixed-element 3d mesh -> cannot be adaptive yet. Requires cross-shape facet neighbouring for mixed meshes" << std::endl;
				issued_tri_refinement_warning = true;
			}
			return false;
		}
	}

	// Tetrahedral hanging nodes are now installed PER ELEMENT by oomph's adapt loop, fully topologically:
	// RefineableTElement<3>::setup_hanging_nodes (geometric slot -1) and setup_hang_for_value (the separate
	// C1/C2 value slots, driven from BulkElementTetra3dC2::further_setup_hanging_nodes, which also applies the
	// C1(TB) mid-node rule) -- each via tet_hang_face / tet_hang_edge (OcTree neighbour finders + the exact
	// affine map + interpolating_basis). oomph's complete_hanging_nodes then flattens the recursive master
	// chains (an earlier explicit mesh-level re-flatten here was not only redundant once the install moved
	// into the hooks -- it ran AFTER complete_hanging_nodes and could corrupt an already-correct scheme).
	// So this pass has nothing left to do for tets; it replaced the former mesh-level geometric facet-
	// adjacency passes. Being per-element, the scheme now also covers refinement paths that bypass this
	// pyoomph pass entirely -- refine_selected_elements / custom_adapt (the tet analogue of the 2d fix).
	void TemplatedMeshBase3d::post_adapt_setup_hanging_nodes()
	{
		bool ran_generative_pass = false;
		// --- Cross-shape 2:1 hanging for the registry-based families (tet, wedge, pyramid): pure OR mixed. --
		// After non-uniform refinement a 2:1 interface has a finer neighbour whose extra face nodes must hang
		// on the coarser leaf's interpolation. One generative, position-based pass (NOT locate_zeta): for
		// every leaf element and every face, walk the face's fine lattice (step h=0.5/(nnode_1d-1)), map each
		// point to physical x via interpolated_x, look the node up by position, and hang it on THIS (coarse)
		// element's interpolating_basis via mixed_hang_node_at. It is shape-agnostic on the finer side (it
		// only needs the node's position), so it handles ANY combination: a coarse pyramid (4 tri + 1 quad
		// face), tet (4 tri) or wedge (2 tri + 3 quad) with a finer neighbour of any shape -- a tet meets a
		// wedge/pyramid on a triangle, a wedge meets a pyramid on a triangle (cap<->tri face) or quad
		// (side<->base). The pyramid's triangular faces meet at the apex (s2=1) where the 1/(1-s2) shape is
		// singular, so lattice points with a non-finite image are skipped (only the apex VERTEX, never a hang
		// node at s2<=0.5). This subsumes the former separate pure-pyramid (M3c) and pure-wedge (M2) passes.
		{
			bool has_pyr = false, has_wedge = false, has_brick = false, has_tet = false, all_reg = true;
			for (unsigned int ie = 0; ie < this->nelement(); ie++)
			{
				const bool isp = (dynamic_cast<oomph::RefineablePyramidElement *>(this->element_pt(ie)) != nullptr);
				const bool isw = (dynamic_cast<oomph::RefineableWedgeElement *>(this->element_pt(ie)) != nullptr);
				const bool isb = (dynamic_cast<oomph::BrickElementBase *>(this->element_pt(ie)) != nullptr);
				const bool ist = (dynamic_cast<oomph::TElementBase *>(this->element_pt(ie)) != nullptr);
				has_pyr = has_pyr || isp;
				has_wedge = has_wedge || isw;
				has_brick = has_brick || isb;
				has_tet = has_tet || ist;
				all_reg = all_reg && (isp || isw || isb || ist);
			}
			// Pure-tet meshes use the per-element OcTree hooks and pure-brick meshes oomph-lib's octree hanging;
			// this generative pass runs for a pure wedge/pyramid mesh OR any MIXED refineable mesh (>=2 of
			// {brick,tet,wedge,pyramid}) -- where find_neighbours is skipped so ALL hanging comes from here.
			const int nfam = (has_pyr ? 1 : 0) + (has_wedge ? 1 : 0) + (has_brick ? 1 : 0) + (has_tet ? 1 : 0);
			if (all_reg && (has_pyr || has_wedge || nfam >= 2))
			{
				// Face tables (corner local coords). Pyramid vertices 0(0,0,0)1(1,0,0)2(1,1,0)3(0,1,0)4(0,0,1)
				// apex; tet vertices 0(0,0,0)1(1,0,0)2(0,1,0)3(0,0,1). Matching get_vertex_nodes_of_face.
				struct PFace { bool quad; int nc; double c[4][3]; };
				static const PFace PYR_FACES[5] = {
					{false, 3, {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 0, 0}}}, // 0 tri s1=0
					{false, 3, {{1, 0, 0}, {1, 1, 0}, {0, 0, 1}, {0, 0, 0}}}, // 1 tri s0=1-s2
					{false, 3, {{1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}}, // 2 tri s1=1-s2
					{false, 3, {{0, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}}, // 3 tri s0=0
					{true,  4, {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}}};// 4 quad base s2=0
				static const PFace TET_FACES[4] = {
					{false, 3, {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}}, // 0
					{false, 3, {{0, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}}, // 1
					{false, 3, {{0, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 0, 0}}}, // 2
					{false, 3, {{1, 0, 0}, {0, 1, 0}, {0, 0, 0}, {0, 0, 0}}}};// 3
				// Wedge: (s0,s1)=triangular cross-section, s2=extrusion. 2 tri caps + 3 quad sides
				// (see BulkElementWedge3dC1::get_vertex_nodes_of_face).
				static const PFace WEDGE_FACES[5] = {
					{false, 3, {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 0}}}, // 0 bottom tri s2=0
					{false, 3, {{0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {0, 0, 0}}}, // 1 top tri s2=1
					{true,  4, {{0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}}}, // 2 quad s0=0
					{true,  4, {{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}}}, // 3 quad s1=0
					{true,  4, {{1, 0, 0}, {0, 1, 0}, {0, 1, 1}, {1, 0, 1}}}};// 4 quad hypotenuse s0+s1=1
				// Brick: local coords in [-1,1]^3; 6 quad faces at s0/s1/s2 = -+1 (a mixed-mesh brick reaches
				// this pass; a pure-brick mesh uses oomph-lib's own octree hanging instead).
				static const PFace BRICK_FACES[6] = {
					{true, 4, {{-1, -1, -1}, {-1, 1, -1}, {-1, 1, 1}, {-1, -1, 1}}}, // s0=-1
					{true, 4, {{1, -1, -1}, {1, 1, -1}, {1, 1, 1}, {1, -1, 1}}},     // s0=+1
					{true, 4, {{-1, -1, -1}, {1, -1, -1}, {1, -1, 1}, {-1, -1, 1}}}, // s1=-1
					{true, 4, {{-1, 1, -1}, {1, 1, -1}, {1, 1, 1}, {-1, 1, 1}}},     // s1=+1
					{true, 4, {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}}}, // s2=-1
					{true, 4, {{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}}};    // s2=+1

				for (unsigned int in = 0; in < this->nnode(); in++) this->node_pt(in)->set_nonhanging();
				const double scale = 1e8;
				std::map<std::array<long long, 3>, oomph::Node *> node_at;
				for (unsigned int in = 0; in < this->nnode(); in++)
				{
					oomph::Node *n = this->node_pt(in);
					node_at[{(long long)std::llround(n->x(0) * scale), (long long)std::llround(n->x(1) * scale), (long long)std::llround(n->x(2) * scale)}] = n;
				}

				const int ncont = this->nelement() ? (int)dynamic_cast<oomph::RefineableElement *>(this->element_pt(0))->ncont_interpolated_values() : 0;
				for (unsigned int ie = 0; ie < this->nelement(); ie++)
				{
					BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
					oomph::RefineableElement *re = dynamic_cast<oomph::RefineableElement *>(this->element_pt(ie));
					oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(this->element_pt(ie));
					if (!be || !re || !fe || !re->tree_pt() || !re->tree_pt()->is_leaf()) continue;
					const bool is_pyr = (dynamic_cast<oomph::RefineablePyramidElement *>(this->element_pt(ie)) != nullptr);
					const bool is_wedge = (dynamic_cast<oomph::RefineableWedgeElement *>(this->element_pt(ie)) != nullptr);
					const bool is_brick = (dynamic_cast<oomph::BrickElementBase *>(this->element_pt(ie)) != nullptr);
					const PFace *FACES = is_pyr ? PYR_FACES : (is_wedge ? WEDGE_FACES : (is_brick ? BRICK_FACES : TET_FACES));
					const int nfaces = is_brick ? 6 : ((is_pyr || is_wedge) ? 5 : 4);
					const unsigned n1d = fe->nnode_1d();
					const int steps = 2 * ((int)n1d - 1);
					if (steps < 1) continue;
					const double h = 1.0 / steps;
					for (int f = 0; f < nfaces; f++)
					{
						const PFace &F = FACES[f];
						for (int iu = 0; iu <= steps; iu++)
							for (int iv = 0; iv <= steps; iv++)
							{
								const double u = iu * h, v = iv * h;
								if (!F.quad && u + v > 1.0 + 1e-12) continue; // tri face: barycentric u+v<=1
								oomph::Vector<double> s(3), x(3);
								for (int d = 0; d < 3; d++)
								{
									if (F.quad)
										s[d] = (1 - u) * (1 - v) * F.c[0][d] + u * (1 - v) * F.c[1][d] + u * v * F.c[2][d] + (1 - u) * v * F.c[3][d];
									else
										s[d] = F.c[0][d] + u * (F.c[1][d] - F.c[0][d]) + v * (F.c[2][d] - F.c[0][d]);
								}
								be->interpolated_x(s, x);
								if (!std::isfinite(x[0]) || !std::isfinite(x[1]) || !std::isfinite(x[2])) continue; // apex (s2=1)
								std::array<long long, 3> key = {(long long)std::llround(x[0] * scale), (long long)std::llround(x[1] * scale), (long long)std::llround(x[2] * scale)};
								auto it = node_at.find(key);
								if (it == node_at.end()) continue;
								oomph::Node *H = it->second;
								be->mixed_hang_node_at(H, re, s, -1);
								for (int val = 0; val < ncont; val++) be->mixed_hang_node_at(H, re, s, val);
							}
					}
				}
				ran_generative_pass = true;
			}
		}

#ifdef OOMPH_HAS_MPI
		// The pass above starts by clearing EVERY node's hang, halo copies included, and can only re-derive
		// a hang whose coarse element this rank holds. oomph's adapt has already synchronised the halo
		// hanging status (TreeBasedRefineableMeshBase::synchronise_hanging_nodes, plus our
		// additional_synchronise_hanging_nodes for masters this rank lacks) - but BEFORE this pass, which
		// then wiped it. A halo node whose coarse neighbour lives only on its owner was left non-hanging
		// with the constrained equation number, i.e. frozen at whatever value it held: measured on two
		// pyramid domains coupled across a plane, rank 0 tied the lower side to those frozen halo copies
		// of the upper side's hanging edge midpoints and converged to u=0 there instead of u=0.5. So
		// synchronise once more, after the pass. Collective: decided on the GLOBAL flag, since a rank of a
		// mixed mesh may hold no wedge or pyramid at all and skip the pass.
		if (this->is_mesh_distributed() && this->communicator_pt())
		{
			MPI_Comm comm = this->communicator_pt()->mpi_comm();
			int ran_local = ran_generative_pass ? 1 : 0, ran_any = 0;
			MPI_Allreduce(&ran_local, &ran_any, 1, MPI_INT, MPI_MAX, comm);
			if (ran_any)
			{
				unsigned ncont_local = 0, ncont_global = 0;
				if (this->nelement() > 0)
					ncont_local = dynamic_cast<oomph::RefineableElement *>(this->element_pt(0))->ncont_interpolated_values();
				MPI_Allreduce(&ncont_local, &ncont_global, 1, MPI_UNSIGNED, MPI_MAX, comm);
				this->synchronise_hanging_nodes(ncont_global);
			}
		}
#endif
	}

	// Enforce 2:1 refinement balancing for tetrahedral meshes (see header). Iteratively refine any
	// leaf tet that has a node at the quarter point (t=0.25 or 0.75) of one of its edges -- which
	// means a neighbour is >=2 refinement levels finer than it -- until no such tet remains. Each
	// refinement round uses oomph-lib's refine_selected_elements (full, correct rebuild).
	// Quantized centroid of an element: a rank-independent key, so a selection made on one process can be
	// recognised on another that holds the same element as a halo copy.
	static std::array<long long, 3> element_centroid_key(oomph::GeneralisedElement *ge, double scale)
	{
		oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(ge);
		std::array<long long, 3> key = {0, 0, 0};
		if (!fe || !fe->nnode()) return key;
		const unsigned n = fe->nnode();
		for (unsigned d = 0; d < 3; d++)
		{
			double c = 0.0;
			for (unsigned k = 0; k < n; k++) c += fe->node_pt(k)->x(d);
			key[d] = (long long)std::llround((c / n) * scale);
		}
		return key;
	}

	void TemplatedMeshBase3d::enforce_refinement_balance()
	{
		bool has_simplexlike = false;
		for (unsigned int ie = 0; ie < this->nelement() && !has_simplexlike; ie++)
			if (dynamic_cast<oomph::TElementBase *>(this->element_pt(ie)) || dynamic_cast<oomph::RefineableWedgeElement *>(this->element_pt(ie)) ||
				dynamic_cast<oomph::RefineablePyramidElement *>(this->element_pt(ie)))
				has_simplexlike = true;
		if (!has_simplexlike) return; // brick/hex meshes: oomph-lib's tree bounds the level difference itself

		const double scale = 1e8;
		const int max_rounds = 40; // safety bound; convergence is bounded by max_refinement_level()
		for (int round = 0; round < max_rounds; round++)
		{
			// Quantized set of all node positions, for O(1) "does a node exist here?" lookups.
			std::set<std::array<long long, 3>> positions;
			for (unsigned int in = 0; in < this->nnode(); in++)
			{
				oomph::Node *n = this->node_pt(in);
				positions.insert({(long long)std::llround(n->x(0) * scale), (long long)std::llround(n->x(1) * scale), (long long)std::llround(n->x(2) * scale)});
			}

			oomph::Vector<unsigned> to_refine;
			for (unsigned int ie = 0; ie < this->nelement(); ie++)
			{
				oomph::TElementBase *tet = dynamic_cast<oomph::TElementBase *>(this->element_pt(ie));
				oomph::RefineableWedgeElement *wedge = dynamic_cast<oomph::RefineableWedgeElement *>(this->element_pt(ie));
				oomph::RefineablePyramidElement *pyr = dynamic_cast<oomph::RefineablePyramidElement *>(this->element_pt(ie));
				oomph::BrickElementBase *brick = dynamic_cast<oomph::BrickElementBase *>(this->element_pt(ie));
				oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(this->element_pt(ie));
				// Bricks are candidates too, but only in a mixed mesh: a pure-brick mesh returns above
				// (has_simplexlike is false) and is balanced by oomph-lib's own tree.
				if ((!tet && !wedge && !pyr && !brick) || !fe) continue;
				oomph::RefineableElement *re = dynamic_cast<oomph::RefineableElement *>(this->element_pt(ie));
				if (re && re->refinement_level() >= this->max_refinement_level()) continue; // cannot refine further
				// This element's edges as vertex-index pairs: a tet's 6, a wedge's 9 (2 tri caps + 3
				// verticals), or a pyramid's 8 (4 base + 4 lateral to the apex). Only genuine edges (not face
				// diagonals), so a node at their 1/2^nnode_1d quarter-point signals a neighbour >=2 levels
				// finer (see the C1:1/4, C2:1/8 note below).
				static const int TET_E[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
				static const int WEDGE_E[9][2] = {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}};
				static const int PYR_E[8][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 4}, {1, 4}, {2, 4}, {3, 4}};
				// Brick vertices (vertex_node_pt) in tensor order 000,100,010,110,001,101,011,111; its 12 edges
				// are the 4 bottom + 4 top + 4 vertical edges (no face/body diagonals).
				static const int BRICK_E[12][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}, {4, 5}, {5, 7}, {7, 6}, {6, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
				const int(*E)[2] = tet ? TET_E : (wedge ? WEDGE_E : (pyr ? PYR_E : BRICK_E));
				const int nE = tet ? 6 : (wedge ? 9 : (pyr ? 8 : 12));
				// The edge-fraction whose presence signals a neighbour >=2 levels finer. A 1-level
				// neighbour subdivides the edge at its midpoint (t=1/2) and, for order p>=2 (e.g. C2),
				// additionally places the sub-edges' own mid-nodes at t=1/4, 3/4 -- so the finest node a
				// 2:1-allowed neighbour produces is at t=1/2^nnode_1d. A node at that fraction therefore
				// means the neighbour is >=2 levels finer. C1 (nnode_1d=2): 1/4; C2 (nnode_1d=3): 1/8.
				const double frac = 1.0 / (double)(1u << fe->nnode_1d());
				const double fracs[2] = {frac, 1.0 - frac};
				bool imbalanced = false;
				for (int e = 0; e < nE && !imbalanced; e++)
				{
					oomph::Node *va = fe->vertex_node_pt(E[e][0]);
					oomph::Node *vb = fe->vertex_node_pt(E[e][1]);
					for (int fi = 0; fi < 2; fi++)
					{
						std::array<long long, 3> q;
						for (int d = 0; d < 3; d++)
							q[d] = (long long)std::llround((va->x(d) + fracs[fi] * (vb->x(d) - va->x(d))) * scale);
						if (positions.count(q)) { imbalanced = true; break; }
					}
				}
				if (imbalanced) to_refine.push_back(ie);
			}
			// On a DISTRIBUTED mesh this selection must be made globally, not per rank. Each rank can only
			// see its own elements plus a halo layer, so a rank may fail to select a HALO copy of an element
			// that its owner selects -- leaving behind a coarse parent whose sons exist on every other rank.
			// That stale halo element then makes the tet face-neighbour finder report a genuinely coarser
			// neighbour where there is none, so a 2:1 hang is installed that does not exist globally, the
			// hanging sets diverge between ranks, and with them the global equation numbering
			// (dev_docs/adaptive_refinement.md §8.2). The loop bound was rank-local too, so ranks could
			// even run different numbers of rounds around the collective inside refine_selected_elements.
			//
			// Fix both: union the selected elements across all processes (keyed by quantized centroid, the
			// same shape- and rank-independent key style used for node positions above), re-select locally
			// from that union, and terminate on the GLOBAL set being empty so every rank runs the same
			// rounds and enters refine_selected_elements together -- even with nothing of its own to refine.
			bool global_empty = (to_refine.size() == 0);
#ifdef OOMPH_HAS_MPI
			if (this->is_mesh_distributed() && this->communicator_pt())
			{
				MPI_Comm mc = this->communicator_pt()->mpi_comm();
				int nproc = 1;
				MPI_Comm_size(mc, &nproc);
				std::vector<long long> mine;
				mine.reserve(3 * to_refine.size());
				for (unsigned int k = 0; k < to_refine.size(); k++)
				{
					std::array<long long, 3> c = element_centroid_key(this->element_pt(to_refine[k]), scale);
					mine.push_back(c[0]); mine.push_back(c[1]); mine.push_back(c[2]);
				}
				int mycount = (int)mine.size();
				std::vector<int> counts(nproc, 0), displs(nproc, 0);
				MPI_Allgather(&mycount, 1, MPI_INT, &counts[0], 1, MPI_INT, mc);
				int total = 0;
				for (int i = 0; i < nproc; i++) { displs[i] = total; total += counts[i]; }
				std::vector<long long> all((size_t)std::max(total, 1));
				MPI_Allgatherv(mycount ? &mine[0] : NULL, mycount, MPI_LONG_LONG,
							   &all[0], &counts[0], &displs[0], MPI_LONG_LONG, mc);
				std::set<std::array<long long, 3>> global_sel;
				for (int i = 0; i + 2 < total; i += 3)
					global_sel.insert({all[i], all[i + 1], all[i + 2]});
				global_empty = global_sel.empty();
				to_refine.clear();
				if (!global_empty)
					for (unsigned int ie = 0; ie < this->nelement(); ie++)
						if (global_sel.count(element_centroid_key(this->element_pt(ie), scale)))
							to_refine.push_back(ie);
			}
#endif
			if (global_empty) break;
			this->refine_selected_elements(to_refine); // flags + full adapt_mesh rebuild
		}
	}

	// Overload used by the generic (oomph-lib) interface: discards the documentation output.
	void TemplatedMeshBase3d::setup_boundary_element_info()
	{
		std::ostringstream oss;
		setup_boundary_element_info(oss);
	}

	// Build Boundary_element_pt / Face_index_at_boundary for a (possibly mixed brick/tet) 3d mesh.
	// Normally the single, shape-neutral identification from the per-element face boundary tags,
	// which is exact on arbitrarily refined meshes; only untagged meshes use the brick- and
	// tet-specific legacy helpers below.
	void TemplatedMeshBase3d::setup_boundary_element_info(std::ostream &outfile)
	{

		unsigned nbound = nboundary();

		Boundary_element_pt.clear();
		Face_index_at_boundary.clear();
		Boundary_element_pt.resize(nbound);
		Face_index_at_boundary.resize(nbound);

		// Unified, shape-neutral identification from the per-element face boundary tags; see
		// TemplatedMeshBase::setup_boundary_element_info_from_face_tags. Meshes without tags fall
		// back to the legacy per-shape reconstruction below.
		if (face_boundary_tags_valid)
		{
			setup_boundary_element_info_from_face_tags();
			Lookup_for_elements_next_boundary_is_setup = true;
			return;
		}

		setup_boundary_element_info_bricks(outfile);
		setup_boundary_element_info_tris(outfile);
		Lookup_for_elements_next_boundary_is_setup = true;
	}

	// Legacy (non-facet-based) boundary-element detection for the brick elements of the mesh: for every
	// brick element, tabulate which of its nodes lie on which boundaries, then use that per-node
	// boundary-membership pattern (via boundary_identifier, counting how many of a face's 4 corner
	// nodes agree on a given +/-x/y/z face indicator) to work out which local face(s) of the element
	// coincide with a boundary. Skips non-brick elements (handled separately by the tet counterpart).
	void TemplatedMeshBase3d::setup_boundary_element_info_bricks(std::ostream &outfile)
	{
		bool doc = false;
		if (outfile)
			doc = true;
		unsigned nbound = nboundary();
		if (doc)
		{
			outfile << "The number of boundaries is " << nbound << "\n";
		}
		Boundary_element_pt.clear();
		Face_index_at_boundary.clear();
		Boundary_element_pt.resize(nbound);
		Face_index_at_boundary.resize(nbound);
		oomph::Vector<oomph::Vector<oomph::FiniteElement *>> vector_of_boundary_element_pt;
		vector_of_boundary_element_pt.resize(nbound);
		// For each (boundary, element) pair, collects one signed direction indicator
		// per corner node of that element which lies on the boundary; a face is only
		// confirmed once all 4 corners belonging to it contribute the same indicator.
		oomph::MapMatrixMixed<unsigned, oomph::FiniteElement *, oomph::Vector<int> *> boundary_identifier;
		oomph::Vector<oomph::Vector<int> *> tmp_vect_pt;

		unsigned nel = nelement();
		for (unsigned e = 0; e < nel; e++)
		{
			oomph::FiniteElement *fe_pt = finite_element_pt(e);
			if (!dynamic_cast<oomph::BrickElementBase *>(fe_pt))
			{
				continue;
			} // Don't do this on tris
			if (doc)
				outfile << "Element: " << e << " " << fe_pt << std::endl;
			unsigned nnode_1d = fe_pt->nnode_1d();
			// Loop over all nodes of the element in the 3d tensor-product node ordering
			for (unsigned i0 = 0; i0 < nnode_1d; i0++)
			{
				for (unsigned i1 = 0; i1 < nnode_1d; i1++)
				{
					for (unsigned i2 = 0; i2 < nnode_1d; i2++)
					{
						unsigned j = i0 + i1 * nnode_1d + i2 * nnode_1d * nnode_1d;
						std::set<unsigned> *boundaries_pt = 0;
						fe_pt->node_pt(j)->get_boundaries_pt(boundaries_pt);
						if (boundaries_pt != 0)
						{
							for (std::set<unsigned>::iterator it = boundaries_pt->begin(); it != boundaries_pt->end(); ++it)
							{
								unsigned boundary_id = *it;
								oomph::Vector<oomph::FiniteElement *>::iterator b_el_it =
									std::find(vector_of_boundary_element_pt[*it].begin(),
											  vector_of_boundary_element_pt[*it].end(),
											  fe_pt);

								if (b_el_it == vector_of_boundary_element_pt[*it].end())
								{
									vector_of_boundary_element_pt[*it].push_back(fe_pt);
								}

								if (boundary_identifier(boundary_id, fe_pt) == 0)
								{
									oomph::Vector<int> *tmp_pt = new oomph::Vector<int>;
									tmp_vect_pt.push_back(tmp_pt);
									boundary_identifier(boundary_id, fe_pt) = tmp_pt;
								}

								// Only corner nodes (vertices of the brick) can identify a whole face;
								// each corner belongs to exactly 3 of the 6 faces, so push one signed
								// indicator per relevant local direction (+/-1 for x, +/-2 for y, +/-3 for z).
								if (((i0 == 0) || (i0 == nnode_1d - 1)) && ((i1 == 0) || (i1 == nnode_1d - 1)) && ((i2 == 0) || (i2 == nnode_1d - 1)))
								{
									(*boundary_identifier(boundary_id, fe_pt)).push_back(1 * (2 * i0 / (nnode_1d - 1) - 1));
									(*boundary_identifier(boundary_id, fe_pt)).push_back(2 * (2 * i1 / (nnode_1d - 1) - 1));
									(*boundary_identifier(boundary_id, fe_pt)).push_back(3 * (2 * i2 / (nnode_1d - 1) - 1));
								}
							}
						}
					}
				}
			}
		}

		// For each element found to touch a boundary, tally how many corner nodes
		// contributed each possible face indicator; an indicator that was contributed
		// by all 4 corners of a face confirms that face lies entirely on the boundary.
		for (unsigned i = 0; i < nbound; i++)
		{
			// Loop over elements on given boundary
			typedef oomph::Vector<oomph::FiniteElement *>::iterator IT;
			for (IT it = vector_of_boundary_element_pt[i].begin();
				 it != vector_of_boundary_element_pt[i].end();
				 it++)
			{
				oomph::FiniteElement *fe_pt = (*it);
				std::map<int, unsigned> count;
				for (int ii = 0; ii < 3; ii++)
				{
					for (int sign = -1; sign < 3; sign += 2)
					{
						count[(ii + 1) * sign] = 0;
					}
				}

				unsigned n_indicators = (*boundary_identifier(i, fe_pt)).size();
				for (unsigned j = 0; j < n_indicators; j++)
				{
					count[(*boundary_identifier(i, fe_pt))[j]]++;
				}

				int indicator = -10;

				// A face has 4 corners, so an indicator seen exactly 4 times means
				// that whole face lies on boundary i; record it as a boundary face.
				for (int ii = 0; ii < 3; ii++)
				{
					for (int sign = -1; sign < 3; sign += 2)
					{
						if (count[(ii + 1) * sign] == 4)
						{
							indicator = (ii + 1) * sign;
							Boundary_element_pt[i].push_back(*it);
							Face_index_at_boundary[i].push_back(indicator);
						}
					}
				}
			}
		}

		// Free the per-(boundary,element) indicator vectors allocated above via
		// boundary_identifier (they were collected in tmp_vect_pt since the map
		// itself does not own them).
		unsigned n = tmp_vect_pt.size();
		for (unsigned i = 0; i < n; i++)
		{
			delete tmp_vect_pt[i];
		}
	}

	// Legacy (non-facet-based) boundary-element detection for the tetrahedral elements of the mesh
	// (despite the name "tris", these are the 4-noded tets of a 3d mesh, analogous to the triangle
	// case in 2d). For each tet, each of its 4 faces is checked by intersecting the boundary-index
	// sets of its 3 corner nodes: if all three nodes share exactly one common boundary, that face is
	// recorded as lying on that boundary (a face shared by more than one boundary triggers a warning,
	// as it indicates a degenerate/too-coarse mesh).
	void TemplatedMeshBase3d::setup_boundary_element_info_tris(std::ostream &)
	{
		unsigned nel = nelement();
		unsigned nbound = nboundary();
		oomph::Vector<oomph::Vector<oomph::FiniteElement *>> vector_of_boundary_element_pt;
		vector_of_boundary_element_pt.resize(nbound);
		// Matrix map for working out the fixed face for elements on boundary
		oomph::MapMatrixMixed<unsigned, oomph::FiniteElement *, int> face_identifier;
		oomph::Vector<std::set<unsigned> *> boundaries_pt(4, 0);

		for (unsigned e = 0; e < nel; e++)
		{
			// Get pointer to element
			oomph::FiniteElement *fe_pt = finite_element_pt(e);
			if (!dynamic_cast<oomph::TElementBase *>(fe_pt))
				continue; // Only on triangles
			// Only include 3D elements! Some meshes contain interface elements too.
			if (fe_pt->dim() == 3)
			{
				for (unsigned i = 0; i < 4; i++)
				{
					fe_pt->node_pt(i)->get_boundaries_pt(boundaries_pt[i]);
				}
				oomph::Vector<std::set<unsigned>> face(4);

				// Face 3 connnects points 0, 1 and 2
				if (boundaries_pt[0] && boundaries_pt[1] && boundaries_pt[2])
				{
					std::set<unsigned> aux;

					std::set_intersection(boundaries_pt[0]->begin(), boundaries_pt[0]->end(),
										  boundaries_pt[1]->begin(), boundaries_pt[1]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  aux, aux.begin()));

					std::set_intersection(aux.begin(), aux.end(),
										  boundaries_pt[2]->begin(), boundaries_pt[2]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  face[3], face[3].begin()));
				}

				if (boundaries_pt[0] && boundaries_pt[1] && boundaries_pt[3])
				{
					std::set<unsigned> aux;

					std::set_intersection(boundaries_pt[0]->begin(), boundaries_pt[0]->end(),
										  boundaries_pt[1]->begin(), boundaries_pt[1]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  aux, aux.begin()));

					std::set_intersection(aux.begin(), aux.end(),
										  boundaries_pt[3]->begin(), boundaries_pt[3]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  face[2], face[2].begin()));
				}

				// Face 1 connects points 0, 2 and 3
				if (boundaries_pt[0] && boundaries_pt[2] && boundaries_pt[3])
				{
					std::set<unsigned> aux;

					std::set_intersection(boundaries_pt[0]->begin(), boundaries_pt[0]->end(),
										  boundaries_pt[2]->begin(), boundaries_pt[2]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  aux, aux.begin()));

					std::set_intersection(aux.begin(), aux.end(),
										  boundaries_pt[3]->begin(), boundaries_pt[3]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  face[1], face[1].begin()));
				}

				// Face 0 connects points 1, 2 and 3
				if (boundaries_pt[1] && boundaries_pt[2] && boundaries_pt[3])
				{
					std::set<unsigned> aux;

					std::set_intersection(boundaries_pt[1]->begin(), boundaries_pt[1]->end(),
										  boundaries_pt[2]->begin(), boundaries_pt[2]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  aux, aux.begin()));

					std::set_intersection(aux.begin(), aux.end(),
										  boundaries_pt[3]->begin(), boundaries_pt[3]->end(),
										  std::insert_iterator<std::set<unsigned>>(
											  face[0], face[0].begin()));
				}

				// We now know whether any faces lay on the boundaries
				for (unsigned i = 0; i < 4; i++)
				{
					// How many boundaries are there
					unsigned count = 0;

					// The number of the boundary
					int boundary = -1;

					// Loop over all the members of the set and add to the count
					// and set the boundary
					for (std::set<unsigned>::iterator it = face[i].begin();
						 it != face[i].end(); ++it)
					{
						++count;
						boundary = *it;
					}

					// If we're on more than one boundary, this is weird, so die
					if (count > 1)
					{
						std::ostringstream error_stream;
						fe_pt->output(error_stream);
						error_stream << "Face " << i << " is on " << count << " boundaries.\n";
						error_stream << "This is rather strange.\n";
						error_stream << "Your mesh may be too coarse or your tet mesh\n";
						error_stream << "may be screwed up. I'm skipping the automated\n";
						error_stream << "setup of the elements next to the boundaries\n";
						error_stream << "lookup schemes.\n";
						oomph::OomphLibWarning(
							error_stream.str(),
							OOMPH_CURRENT_FUNCTION,
							OOMPH_EXCEPTION_LOCATION);
					}

					// If we have a boundary then add this to the appropriate set
					if (boundary >= 0)
					{

						// Does the pointer already exits in the vector
						oomph::Vector<oomph::FiniteElement *>::iterator b_el_it =
							std::find(vector_of_boundary_element_pt[static_cast<unsigned>(boundary)].begin(),
									  vector_of_boundary_element_pt[static_cast<unsigned>(boundary)].end(),
									  fe_pt);

						// Only insert if we have not found it (i.e. got to the end)
						if (b_el_it == vector_of_boundary_element_pt[static_cast<unsigned>(boundary)].end())
						{
							vector_of_boundary_element_pt[static_cast<unsigned>(boundary)].push_back(fe_pt);
						}

						// Also set the fixed face
						face_identifier(static_cast<unsigned>(boundary), fe_pt) = i;
					}
				}

				// Now we set the pointers to the boundary sets to zero
				for (unsigned i = 0; i < 4; i++)
				{
					boundaries_pt[i] = 0;
				}
			}
		}

		// Now copy everything across into permanent arrays
		//-------------------------------------------------

		// Loop over boundaries
		//---------------------
		for (unsigned i = 0; i < nbound; i++)
		{
			// Number of elements on this boundary (currently stored in a set)
			unsigned nel = vector_of_boundary_element_pt[i].size();
			unsigned e_count = Face_index_at_boundary[i].size();
			Face_index_at_boundary[i].resize(e_count + nel);

			typedef oomph::Vector<oomph::FiniteElement *>::iterator IT;
			for (IT it = vector_of_boundary_element_pt[i].begin();
				 it != vector_of_boundary_element_pt[i].end();
				 it++)
			{
				// Recover pointer to element
				oomph::FiniteElement *fe_pt = *it;

				// Add to permanent storage
				Boundary_element_pt[i].push_back(fe_pt);

				Face_index_at_boundary[i][e_count] = face_identifier(i, fe_pt);

				// Increment counter
				e_count++;
			}
		}
	}

	// Find all "internal facets" of a 3d mesh, i.e. element faces shared by two bulk elements (as
	// opposed to faces on an outer mesh boundary), and pair each element/face with its neighbour on
	// the far side. Used to assemble DG-type interior-facet terms and to carry fields on the
	// "_internal_facets_" skeleton.
	//
	// Unlike the 1d/2d overrides this is built on the generic build_facet_adjacency() primitive
	// (vertex-node set of a face -> incident (element, face index) pairs), which is shape-neutral and
	// therefore handles tets, bricks, wedges, pyramids and mixed meshes in one go -- the face indices
	// it reports ARE the values construct_face_element() expects (see Possible_Face_Indices). That
	// same primitive is the designated replacement for the 2d version's "Mixed meshes here"
	// limitation, which is why the 2d hanging-node branch is left alone rather than generalised here.
	//
	// CONFORMING meshes only. Under 2:1 refinement a coarse face and the four fine faces facing it
	// have different vertex sets, so the adjacency map would silently report all five as boundary
	// facets and the skeleton would come out missing exactly the interesting facets; the explicit
	// hanging/refinement-level check below turns that into an error instead. The 2d version's
	// quadtree branch (with opposite_already_at_index and shared coarse opposite elements) is what a
	// 3d adaptive version would have to mirror.
	void TemplatedMeshBase3d::fill_internal_facet_buffers(std::vector<BulkElementBase *> &internal_elements, std::vector<int> &internal_face_dir, std::vector<BulkElementBase *> &opposite_elements, std::vector<int> &opposite_face_dir, std::vector<int> &opposite_already_at_index)
	{
		internal_elements.clear();
		internal_face_dir.clear();
		opposite_elements.clear();
		opposite_face_dir.clear();
		opposite_already_at_index.clear();

		const std::string nonconforming_msg = "Interior facets of a 3d mesh can currently only be enumerated on a conforming (non-adapted) mesh. Spatial adaptivity together with interior-facet terms or fields on '_internal_facets_' is not supported in 3d yet.";
		oomph::TreeBasedRefineableMeshBase *tbself = dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this);
		if (tbself && tbself->forest_pt())
		{
			unsigned milev = 0, malev = 0;
			tbself->get_refinement_levels(milev, malev);
			if (milev < malev) throw_runtime_error(nonconforming_msg);
		}
		for (unsigned int in = 0; in < this->nnode(); in++)
		{
			if (this->node_pt(in)->is_hanging()) throw_runtime_error(nonconforming_msg);
		}

		FacetAdjacencyMap adj = this->build_facet_adjacency();

		auto face_key = [](BulkElementBase *el, int face_id)
		{
			std::set<pyoomph::Node *> key;
			for (pyoomph::Node *n : el->get_vertex_nodes_of_face(face_id))
			{
				if (n->is_a_copy()) n = static_cast<pyoomph::Node *>(n->copied_node_pt());
				key.insert(n);
			}
			return key;
		};

		// Emit in element/face order rather than by iterating adj: it keys on node POINTERS, so its
		// iteration order follows heap addresses and therefore differs from process to process.
		// oomph-lib splits the element list of a NON-distributed problem by index across ranks and
		// assumes every rank sees the same list; with a rank-dependent facet order the ranks would
		// assemble different subsets of the interior facets (the 2d version carries the same note,
		// where that double-counted some DG contributions and dropped others).
		for (unsigned int ie = 0; ie < this->nelement(); ie++)
		{
			BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
			if (!be) continue;
			for (int face_id : be->get_possible_face_indices())
			{
				std::set<pyoomph::Node *> key = face_key(be, face_id);
				if (key.empty()) continue;
				const auto &attached = adj.at(key);
				if (attached.size() == 1) continue; // Exterior facet
				if (attached.size() > 2)
				{
					throw_runtime_error("Found a facet with " + std::to_string(attached.size()) + " attached element faces. " + nonconforming_msg);
				}
				// The NEAR side (the one the facet element is attached to, whose outward normal the facet
				// terms use) must come out the same on every rank: distributed, the two elements can sit
				// on different ranks and neither consults the other. Local element order alone would only
				// agree because Mesh::distribute() happens to re-add the retained elements in their
				// original order; the structural index says it outright, and coincides with local order
				// while the mesh is whole.
				unsigned nearside = (Mesh::compare_structural_order(attached[0].first, attached[1].first) > 0 ? 1 : 0);
				const auto &near = attached[nearside];
				const auto &far = attached[1 - nearside];
				if (near.first != be || near.second != face_id) continue; // Emitted from the other side
				internal_elements.push_back(near.first);
				internal_face_dir.push_back(near.second);
				opposite_elements.push_back(far.first);
				opposite_face_dir.push_back(far.second);
				// No 2:1 hanging facets on a conforming mesh, so no opposite element is ever shared.
				opposite_already_at_index.push_back(-1);
			}
		}
	}

}
