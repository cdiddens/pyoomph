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


#include "mesh.hpp"
#include "pointlocator.hpp"
#include "meshtemplate.hpp"
#include "exception.hpp"
#include <array>
#include <cassert>
#include <chrono>
#include <functional>
#include <set>

#include "elements.hpp"
#include "elements_concrete.hpp"
#include "problem.hpp"
#include "expressions.hpp"
#include <cln/float.h>
#include "codegen.hpp"
#include "kdtree.hpp"

#include "timestepper.hpp"

#include "missing_masters.h"
#include "missing_masters.hpp"

using namespace oomph;

namespace pyoomph
{
  bool Mesh::report_interpolation_timing = false;

  typedef double (*InitialConditionFctPt)(const double &t);


  // Determine how many "elemental index" entries to_numpy will need to write per element (nelem is
  // set to the total number of sub-elements across the mesh, e.g. after triangle tessellation of
  // quads/hanging regions), and return the maximum number of local node indices any single
  // (sub-)element needs. Also assigns each element a unique _numpy_index used later by to_numpy.
  // If tesselate_tri is set and the mesh has hanging nodes (differing refinement levels), coarser
  // elements must be informed about how their finer neighbours subdivide them for consistent plotting
  // (inform_coarser_neighbors_for_tesselated_numpy) before the per-element sub-element counts are summed.
  int Mesh::get_num_numpy_elemental_indices(bool tesselate_tri, unsigned &nelem, bool discontinuous) // Gets the number of required elemental indices
  {
    return this->get_num_numpy_elemental_indices(tesselate_tri, nelem, discontinuous, NULL);
  }

  // As above, but optionally also records, for each of the nelem output rows, the index of the mesh
  // element it stems from. The two must be produced by the same pass: an element's sub-element count
  // depends on the hanging-neighbour information gathered below, so a second, independent loop over
  // the elements would be one more thing that can silently drift out of sync with to_numpy's rows.
  int Mesh::get_num_numpy_elemental_indices(bool tesselate_tri, unsigned &nelem, bool discontinuous, std::vector<int> *source_element_indices)
  {
    unsigned nelement = this->nelement();

    unsigned cnt=0;
    for (unsigned int ne = 0; ne < nelement; ne++)
    {
/*
#ifdef OOMPH_HAS_MPI
      if (this->element_pt(ne)->is_halo()) continue; // Skip halo elements, as they will be handled by the owning process
#endif
*/
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      be->_numpy_index = cnt++;
      be->_tess_hang_scoord.clear(); // fresh per tesselated-numpy pass (populated by inform_coarser below)
    }
    std::vector<std::vector<std::set<oomph::Node *>>> additional_elemental_tri_nodes(nelement);
    if (tesselate_tri && !discontinuous)
    {
      unsigned milev = 0, malev = 0;
      oomph::TreeBasedRefineableMeshBase *tbself = dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this);
      if (tbself)
        tbself->get_refinement_levels(milev, malev);
      if (milev < malev)
      {
        for (unsigned int ne = 0; ne < nelement; ne++)
        {
          dynamic_cast<BulkElementBase *>(this->element_pt(ne))->inform_coarser_neighbors_for_tesselated_numpy(additional_elemental_tri_nodes);
        }
      }
    }

    int res = 0;
    nelem = 0;
    if (source_element_indices)
      source_element_indices->clear();
    for (unsigned int ne = 0; ne < nelement; ne++)
    {
/*
#ifdef OOMPH_HAS_MPI
      if (this->element_pt(ne)->is_halo()) continue; // Skip halo elements, as they will be handled by the owning process
#endif
*/
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      unsigned nsubelem = 0;
      res = std::max(res, be->get_num_numpy_elemental_indices(tesselate_tri, nsubelem, additional_elemental_tri_nodes));
      nelem += nsubelem;
      if (source_element_indices)
        source_element_indices->insert(source_element_indices->end(), nsubelem, (int)ne);
    }
    return res;
  }

  // For each element row that to_numpy(tesselate_tri, ..., discontinuous) produces, the index of the
  // mesh element it was generated from. Needed because the rows are sub-elements, not elements: with
  // tesselate_tri a quad becomes two triangles (more if hanging neighbours force extra ones), so the
  // rows cannot be zipped with element_pt() -- which is what any per-element decision on the Python
  // side (halo filtering, in particular) has to go through.
  std::vector<int> Mesh::get_numpy_element_source_indices(bool tesselate_tri, bool discontinuous)
  {
    std::vector<int> res;
    unsigned nelem = 0;
    this->get_num_numpy_elemental_indices(tesselate_tri, nelem, discontinuous, &res);
    return res;
  }

  // --- Partition-independent addressing of elements and nodes -------------------------------------
  //
  // State files must not contain anything rank-local, so elements are addressed by (index of their
  // root in the undistributed base mesh, path through the refinement tree) and nodes by the smallest
  // such address among the elements holding them. See dev_docs/distributed_state_files.md.

  // The root element of e, or e itself on a mesh that was never refined (no tree).
  static BulkElementBase *root_element_of(oomph::GeneralisedElement *e)
  {
    oomph::RefineableElement *re = dynamic_cast<oomph::RefineableElement *>(e);
    if (!re || !re->tree_pt())
      return dynamic_cast<BulkElementBase *>(e);
    // Checked rather than assumed: a tree whose Root_pt was never filled in reports NULL here, and
    // dereferencing it segfaults somewhere unrelated. Returning NULL instead surfaces as the explicit
    // "elements without a global base index" error when a state file is written.
    oomph::TreeRoot *root = re->tree_pt()->root_pt();
    if (!root || !root->object_pt())
      return NULL;
    return dynamic_cast<BulkElementBase *>(root->object_pt());
  }

  static std::vector<int> refinement_path_of(oomph::GeneralisedElement *e); // defined below

  // The path of e from its tree root, one digit (son index) per level, root -> leaf. Empty for a root.
  static std::vector<unsigned char> digit_path_of(oomph::GeneralisedElement *e)
  {
    std::vector<unsigned char> digits;
    for (int step : refinement_path_of(e))
      digits.push_back((unsigned char)step);
    return digits;
  }

  unsigned Mesh::structural_key_width(unsigned depth)
  {
    const unsigned L = BulkElementBase::TREE_PATH_LEVELS_PER_WORD;
    return depth == 0 ? 1 : (depth + L - 1) / L;
  }

  // Append the path as `width` words: each is 1 followed by up to TREE_PATH_LEVELS_PER_WORD digits,
  // son s stored as s + 1 in base TREE_PATH_BASE (see elements.hpp). A word with no digits left is 1,
  // so a key can be widened by appending 1s, and a path of at most 15 levels packs to exactly the
  // single-word path of state file format 0.1.7.
  void Mesh::pack_structural_path(const std::vector<unsigned char> &digits, unsigned width, std::vector<std::int64_t> &out)
  {
    const unsigned L = BulkElementBase::TREE_PATH_LEVELS_PER_WORD;
    if (digits.size() > (size_t)L * width)
      throw_runtime_error("Internal error: a refinement path of " + std::to_string(digits.size()) + " levels does not fit into " + std::to_string(width) + " key words");
    for (unsigned w = 0; w < width; w++)
    {
      std::int64_t word = 1;
      for (size_t i = (size_t)w * L; i < std::min(digits.size(), (size_t)(w + 1) * L); i++)
      {
        if (digits[i] + 1 > BulkElementBase::TREE_PATH_MAX_SONS)
          throw_runtime_error("Too many sons to pack into a refinement path");
        word = word * BulkElementBase::TREE_PATH_BASE + (digits[i] + 1);
      }
      out.push_back(word);
    }
  }

  namespace
  {
    // splitmix64. Any decent 64-bit mixer would do; this one is short, has no table and is exactly
    // reproducible across compilers, which is what matters -- two processes must digest the same input
    // to the same 128 bits or the two sides of an interface stop recognising each other.
    inline unsigned long long topo_mix64(unsigned long long x)
    {
      x += 0x9E3779B97F4A7C15ULL;
      x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
      x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
      return x ^ (x >> 31);
    }

    inline void topo_absorb(std::array<unsigned long long, 2> &acc, unsigned long long v)
    {
      acc[0] = topo_mix64(acc[0] ^ v);
      acc[1] = topo_mix64(acc[1] + v + 0x165667B19E3779F9ULL);
    }

    const double TOPO_WEIGHT_SCALE = 16777216.0; // 2^24
  }

  // See the declaration in nodes.hpp. Throws on a non-dyadic weight rather than rounding: a son's nodes
  // sit at dyadic points of its father whatever the family, so anything else means the assumption this
  // identity rests on is broken, and a silently rounded weight would make one side's key differ from the
  // other's.
  bool topo_weight_is_dyadic(double w)
  {
    const double scaled = w * TOPO_WEIGHT_SCALE;
    return std::fabs(scaled - (double)std::llround(scaled)) <= 1e-6;
  }

  long long topo_weight_exact(double w)
  {
    const double scaled = w * TOPO_WEIGHT_SCALE;
    const long long q = (long long)std::llround(scaled);
    if (std::fabs(scaled - (double)q) > 1e-6)
    {
      throw_runtime_error("Cannot build a topological node identity: the C1 shape weight " + std::to_string(w) +
                          " is not an exact dyadic. See dev_docs/interface_refinement_coupling.md section 15.");
    }
    return q;
  }

  std::array<unsigned long long, 2> topo_digest_of_template_index(std::size_t template_index)
  {
    // +1 so template node 0 does not digest to something that could collide with the "unset" state.
    std::array<unsigned long long, 2> acc = {0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL};
    topo_absorb(acc, (unsigned long long)template_index + 1ULL);
    if (!acc[0] && !acc[1]) acc[0] = 1ULL; // {0,0} is the sentinel; never hand it out
    return acc;
  }

  std::array<unsigned long long, 2> topo_digest_of_expansion(std::vector<std::pair<std::size_t, double>> &expansion)
  {
    // Canonical form first: sorted by template index, weights of repeated indices summed, zeros dropped.
    // Two domains reach the same point through different elements and in a different order, so nothing
    // that depends on the order of assembly may survive into the digest.
    std::sort(expansion.begin(), expansion.end());
    std::vector<std::pair<std::size_t, double>> merged;
    for (auto &e : expansion)
    {
      if (!merged.empty() && merged.back().first == e.first) merged.back().second += e.second;
      else merged.push_back(e);
    }
    std::array<unsigned long long, 2> acc = {0xA4093822299F31D0ULL, 0x082EFA98EC4E6C89ULL};
    for (auto &e : merged)
    {
      if (std::fabs(e.second) < 1e-13) continue;
      topo_absorb(acc, (unsigned long long)e.first + 1ULL);
      topo_absorb(acc, (unsigned long long)topo_weight_exact(e.second));
    }
    if (!acc[0] && !acc[1]) acc[0] = 1ULL;
    expansion.swap(merged);
    return acc;
  }

  // Deterministic identity for a point whose C1 description is not dyadic (a centroid bubble). Quantised
  // the same way on both sides -- the shape function is evaluated at the same local coordinate, so the
  // doubles are bit-identical -- but never compared against a refinement-created node, which is why an
  // approximate quantisation is acceptable here and not above.
  std::array<unsigned long long, 2> topo_digest_of_opaque_expansion(std::vector<std::pair<std::size_t, double>> expansion)
  {
    std::sort(expansion.begin(), expansion.end());
    std::array<unsigned long long, 2> acc = {0x9216D5D98979FB1BULL, 0xD1310BA698DFB5ACULL};
    for (auto &e : expansion)
    {
      if (std::fabs(e.second) < 1e-13) continue;
      topo_absorb(acc, (unsigned long long)e.first + 1ULL);
      topo_absorb(acc, (unsigned long long)std::llround(e.second * TOPO_WEIGHT_SCALE));
    }
    if (!acc[0] && !acc[1]) acc[0] = 1ULL;
    return acc;
  }

  std::array<unsigned long long, 2> topo_digest_of_corner_set(const std::vector<std::size_t> &sorted_corners)
  {
    std::array<unsigned long long, 2> acc = {0x452821E638D01377ULL, 0xBE5466CF34E90C6CULL};
    topo_absorb(acc, (unsigned long long)sorted_corners.size());
    for (std::size_t c : sorted_corners) topo_absorb(acc, (unsigned long long)c + 1ULL);
    if (!acc[0] && !acc[1]) acc[0] = 1ULL;
    return acc;
  }

  // See the header. Walks the elements in order of increasing refinement level, so a father's nodes are
  // always resolved before its sons' are needed.
  void Mesh::assign_interface_topological_ids()
  {
    refresh_topological_interface_key_setting();
    const unsigned nel = this->nelement();
    if (!nel)
    {
      interface_topological_ids_complete = true;
      return;
    }
    // Group by refinement level rather than sorting: the levels are small integers and the common case
    // is that there is nothing left to do at all - which is decided by looking, not by a cache. There used
    // to be one, keyed on the node and element counts, and it was wrong: the conformity repair merges
    // sons and then refines the same fathers back, which restores both counts exactly while every rebuilt
    // node is new and unset (measured on a split tet box, 128 sons merged and rebuilt). The positions then
    // quietly stood in for the missing ids.
    unsigned maxlevel = 0;
    bool any_unset_leaf_node = false;
    std::vector<BulkElementBase *> els;
    els.reserve(nel);
    for (unsigned e = 0; e < nel; e++)
    {
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(e));
      if (!be) continue;
      els.push_back(be);
      maxlevel = std::max(maxlevel, be->refinement_level());
      for (unsigned l = 0; l < be->nnode() && !any_unset_leaf_node; l++)
        if (!static_cast<pyoomph::Node *>(be->node_pt(l))->has_interface_topological_id()) any_unset_leaf_node = true;
    }
    if (!any_unset_leaf_node)
    {
      interface_topological_ids_complete = true;
      return;
    }
    // The ancestors of the leaves are swept too. A refinement by more than one level between two sweeps
    // (RefineToLevel(3) on an unrefined mesh, or the conformity repair refining twice) creates nodes on
    // the intermediate levels whose elements were never leaves when a sweep ran: their sons then found
    // their father's corners unset and stayed unset themselves, and the interface matching quietly fell
    // back to comparing positions. The fathers still hold their nodes (bar the orphaned interior ones,
    // which are null and skipped), so resolving them level by level is enough.
    std::vector<BulkElementBase *> sweep(els);
    {
      std::set<BulkElementBase *> seen(els.begin(), els.end());
      for (size_t i = 0; i < sweep.size(); i++)
      {
        BulkElementBase *f = dynamic_cast<BulkElementBase *>(sweep[i]->father_element_pt());
        if (f && seen.insert(f).second) sweep.push_back(f);
      }
    }

    bool complete = true;
    for (unsigned lvl = 0; lvl <= maxlevel; lvl++)
    {
      for (BulkElementBase *be : sweep)
      {
        if (be->refinement_level() != lvl) continue;
        // Any node still unset here has to be resolved from the father; a level-0 element's nodes come
        // from the mesh generator and are stamped there.
        bool any_unset = false;
        for (unsigned l = 0; l < be->nnode(); l++)
          if (be->node_pt(l) && !static_cast<pyoomph::Node *>(be->node_pt(l))->has_interface_topological_id()) { any_unset = true; break; }
        if (!any_unset) continue;

        BulkElementBase *father = dynamic_cast<BulkElementBase *>(be->father_element_pt());
        if (!father) { complete = false; continue; }
        // Every refineable shape reports its son -> father map now - wedges, pyramids and the tets of a
        // pyramid included (BulkElementBase::mixed_split_nodal_s_in_father). Asking first is kept for a
        // shape added later without one: the node then stays unset, and the interface matching raises
        // on it by name instead of quietly comparing positions.
        if (!be->can_report_nodal_s_in_father()) { complete = false; continue; }
        const std::vector<unsigned> &c1map = father->get_nodal_space_index_to_element_index_map()[SPACE_INDEX_C1];
        if (c1map.empty()) { complete = false; continue; }

        oomph::Shape psi(c1map.size());
        for (unsigned l = 0; l < be->nnode(); l++)
        {
          pyoomph::Node *n = static_cast<pyoomph::Node *>(be->node_pt(l));
          if (!n || n->has_interface_topological_id()) continue;
          oomph::Vector<double> sfather;
          be->get_nodal_s_in_father(l, sfather);
          father->shape_at_s_C1(sfather, psi);
          // Compose the father's C1 corners' TEMPLATE expansions, not their digests. The expansion is
          // the canonical form and the only one that does not depend on the level at which this node
          // happened to be created -- see pyoomph::Node::interface_topological_expansion for the
          // quarter-edge point that reaches a C2 domain and a C1 domain by different routes.
          std::vector<std::pair<std::size_t, double>> expansion;
          bool resolvable = true;
          for (unsigned m = 0; m < c1map.size(); m++)
          {
            if (std::fabs(psi[m]) < 1e-12) continue;
            pyoomph::Node *fn = static_cast<pyoomph::Node *>(father->node_pt(c1map[m]));
            const std::vector<std::pair<std::size_t, double>> &fe = fn->get_interface_topological_expansion();
            if (fe.empty()) { resolvable = false; break; } // opaque, or not resolved yet
            for (auto &t : fe) expansion.push_back(std::make_pair(t.first, t.second * psi[m]));
          }
          if (!resolvable || expansion.empty()) { complete = false; continue; }
          // A bubble node sits at a centroid, so its C1 weights are thirds or sixths -- not dyadic, and
          // not something any refinement ever produces. Those get an OPAQUE identity: deterministic, but
          // deliberately outside the comparable set. That is safe because only C1 CORNERS ever enter an
          // expansion or a facet key, and a bubble is never one of those.
          bool dyadic = true;
          for (auto &t : expansion)
            if (!topo_weight_is_dyadic(t.second)) { dyadic = false; break; }
          if (!dyadic)
          {
            n->set_interface_topological_expansion(std::vector<std::pair<std::size_t, double>>());
            n->set_interface_topological_id(topo_digest_of_opaque_expansion(expansion));
            continue;
          }
          const std::array<unsigned long long, 2> id = topo_digest_of_expansion(expansion);
          n->set_interface_topological_expansion(expansion);
          n->set_interface_topological_id(id);
        }
      }
    }

    // A node that is still unset after the sweep (e.g. rebuilt by the missing-master machinery rather
    // than by a refinement this rank performed) marks the mesh incomplete. That is a diagnostic: the
    // interface matching raises on an unset id rather than comparing it, or falling back to positions.
    for (BulkElementBase *be : els)
      for (unsigned l = 0; l < be->nnode(); l++)
        if (!static_cast<pyoomph::Node *>(be->node_pt(l))->has_interface_topological_id()) { complete = false; break; }
    interface_topological_ids_complete = complete;
  }

  // Number the root elements in their current order. Must run BEFORE the problem is distributed,
  // while the mesh still holds all of them - afterwards each rank only sees its own share and would
  // number them 0..n_local, which is exactly the rank-local numbering this is meant to avoid.
  void Mesh::assign_global_base_element_indices()
  {
    oomph::TreeBasedRefineableMeshBase *tb = dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this);
    if (tb && tb->forest_pt())
    {
      unsigned ntree = tb->forest_pt()->ntree();
      for (unsigned i = 0; i < ntree; i++)
      {
        BulkElementBase *be = dynamic_cast<BulkElementBase *>(tb->forest_pt()->tree_pt(i)->object_pt());
        if (be)
          be->global_base_index = (long)i;
      }
    }
    else
    {
      for (unsigned i = 0; i < this->nelement(); i++)
      {
        BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(i));
        if (be)
          be->global_base_index = (long)i;
      }
    }
    // Stamp every element with the number of ITS root, not only the roots with their own. The pair
    // that addresses an element is (root index, path), and the root half used to be looked up through
    // the tree at write time - which stops working the moment the mesh is distributed, since a leaf
    // this rank keeps may belong to a root it does not. Doing it here, while the mesh is whole, is the
    // only place the answer is available for every element.
    for (unsigned i = 0; i < this->nelement(); i++)
    {
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(i));
      if (!be) continue;
      BulkElementBase *root = root_element_of(this->element_pt(i));
      be->global_root_index = (root ? root->global_base_index : -1);
      be->global_root_path = digit_path_of(this->element_pt(i));
      be->global_root_path_stamped = true;
    }
  }

  // (root index, path words...) for every element, in local element order, the path packed into
  // `width` words as pack_structural_path does. width 0 means as many as the deepest element here
  // needs (structural_key_width(get_structural_path_depth())). Elements without a root index get -1.
  std::vector<std::int64_t> Mesh::get_element_structural_keys(unsigned width)
  {
    if (!width)
      width = structural_key_width(this->get_structural_path_depth());
    std::vector<std::int64_t> res;
    res.reserve((size_t)(1 + width) * this->nelement());
    std::vector<unsigned char> digits;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      std::int64_t root = -1;
      if (!element_structural_key(this->element_pt(ie), root, digits))
      {
        root = -1;
        digits = digit_path_of(this->element_pt(ie));
      }
      res.push_back(root);
      pack_structural_path(digits, width, res);
    }
    return res;
  }

  // The number of levels of the deepest element's structural path, 0 for an unrefined mesh.
  unsigned Mesh::get_structural_path_depth()
  {
    size_t depth = 0;
    std::vector<unsigned char> digits;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      std::int64_t root = -1;
      if (!element_structural_key(this->element_pt(ie), root, digits))
        digits = digit_path_of(this->element_pt(ie));
      depth = std::max(depth, digits.size());
    }
    return (unsigned)depth;
  }

  // The refinement path of e, read root -> leaf, as one entry per level (the index of the element
  // within its father's sons). Empty for an unrefined element. Digit-wise rather than packed, because
  // the packed form of get_element_structural_keys() does not COMPARE correctly: path*16+(s+1) makes a
  // deep element numerically larger than a shallow one that precedes it in the tree.
  static std::vector<int> refinement_path_of(oomph::GeneralisedElement *e)
  {
    std::vector<int> steps;
    oomph::RefineableElement *re = dynamic_cast<oomph::RefineableElement *>(e);
    if (!re || !re->tree_pt())
      return steps;
    for (oomph::Tree *t = re->tree_pt(); t->father_pt(); t = t->father_pt())
    {
      oomph::Tree *f = t->father_pt();
      int which = -1;
      for (unsigned s = 0; s < f->nsons(); s++)
      {
        if (f->son_pt(s) == t)
        {
          which = (int)s;
          break;
        }
      }
      if (which < 0)
        throw_runtime_error("Refinement tree is inconsistent: an element is not among its father's sons");
      steps.push_back(which);
    }
    std::reverse(steps.begin(), steps.end()); // collected leaf -> root
    return steps;
  }

  // The one place an element's partition-independent address is formed. Interface meshes reach it
  // through their bulk element (InterfaceMesh::get_interface_element_structural_keys) and the bulk
  // list through get_element_structural_keys(), so both see the stamp and neither has to know that
  // Problem::distribute() has re-rooted the tree underneath them.
  bool Mesh::element_structural_key(oomph::GeneralisedElement *e, std::int64_t &root_index, std::vector<unsigned char> &path)
  {
    BulkElementBase *be = dynamic_cast<BulkElementBase *>(e);
    if (be && be->global_root_index >= 0 && be->global_root_path_stamped)
    {
      root_index = be->global_root_index;
      path = be->global_root_path;
      return true;
    }
    BulkElementBase *r = root_element_of(e);
    if (!r || r->global_base_index < 0)
      return false;
    root_index = r->global_base_index;
    path = digit_path_of(e);
    return true;
  }

  int Mesh::compare_structural_order(oomph::GeneralisedElement *a, oomph::GeneralisedElement *b)
  {
    if (a == b)
      return 0;
    BulkElementBase *ra = root_element_of(a), *rb = root_element_of(b);
    if (!ra || !rb || ra->global_base_index < 0 || rb->global_base_index < 0)
      return 0; // undecidable, see the declaration
    if (ra->global_base_index != rb->global_base_index)
      return (ra->global_base_index < rb->global_base_index ? -1 : 1);
    std::vector<int> pa = refinement_path_of(a), pb = refinement_path_of(b);
    for (unsigned i = 0; i < std::min(pa.size(), pb.size()); i++)
    {
      if (pa[i] != pb[i])
        return (pa[i] < pb[i] ? -1 : 1);
    }
    // One path is a prefix of the other: the father precedes its sons in a preorder walk. Two leaves
    // of one tree cannot be in that relation, so this only arises if a and b are not both leaves.
    if (pa.size() != pb.size())
      return (pa.size() < pb.size() ? -1 : 1);
    return 0;
  }

  // Refinement tree of every root this mesh holds, as a preorder walk of son counts (0 for a leaf),
  // with the roots ascending by global index. Describing a tree by its shape rather than by oomph's
  // level-wise element numbers keeps it independent of how many elements the other ranks hold, so the
  // same description can be replayed on any partition (and serially).
  //
  // Built from the STAMPED addresses (element_structural_key), not from a live walk of the tree. A
  // live walk cannot answer this on a distributed mesh that was already refined when it was
  // distributed: Problem::distribute() re-roots the forest at whatever the leaves were then (see
  // global_root_path in elements.hpp), so the live root of a kept leaf is an element that never went
  // through assign_global_base_element_indices() and reports global_base_index == -1. Every such
  // tree used to land in the single map entry -1, merging the signatures of unrelated roots under the
  // sentinel, which _sorted_records then reported as "two processes describe different refinement
  // trees for root element -1". Measured on droplet_spread_marangoni_and_gravity.py at 4 ranks:
  // one tree per rank, all four keyed -1. The stamp survives both the distribution and the
  // refinement afterwards, so it is the only thing that still says where a leaf sits.
  //
  // What a rank can therefore report is the part of each tree it holds: the paths of its own
  // elements (halo copies included) and their ancestors. A rank that holds only part of a tree
  // reports that part as a tree of its own, with the subtrees it does not hold appearing as leaves;
  // the union over the ranks, taken in _sorted_records, is the whole tree. Serially the set is
  // complete to begin with and the result is bit-identical to the old live walk, so the file format
  // is unchanged.
  //
  // One pass over the elements for all roots together: doing it per root meant re-scanning the whole
  // element vector to find that root, which is quadratic and dominated the writing of a state file
  // (222 ms of 228 ms on a 900-element mesh).
  void Mesh::get_all_refinement_signatures(std::vector<std::int64_t> &roots, std::vector<int> &lengths, std::vector<int> &data)
  {
    roots.clear();
    lengths.clear();
    data.clear();
    typedef std::vector<unsigned char> Path;
    std::map<std::int64_t, std::set<Path>> paths_of_root; // ordered, so the roots come out ascending
    Path p;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      std::int64_t r = -1;
      if (!element_structural_key(this->element_pt(ie), r, p))
        continue; // unaddressable, exactly as the old live-root lookup skipped a rootless element
      std::set<Path> &present = paths_of_root[r];
      // Insert the element and then its ancestors. Stopping at the first path already present keeps
      // this linear in the number of elements rather than in elements x depth.
      while (true)
      {
        if (!present.insert(p).second || p.empty())
          break;
        p.pop_back();
      }
    }
    for (auto &entry : paths_of_root)
    {
      const std::set<Path> &present = entry.second;
      roots.push_back(entry.first);
      size_t before = data.size();
      // Number of sons of each present path: one more than the highest son index present below it.
      std::map<Path, int> nsons;
      for (const Path &q : present)
      {
        if (q.empty())
          continue;
        Path father(q.begin(), q.end() - 1);
        int &ns = nsons[father];
        ns = std::max(ns, (int)q.back() + 1);
      }
      // Preorder walk. Recursion depth is the tree depth, not the number of elements.
      Path cur;
      std::function<void()> walk = [&]()
      {
        auto it = nsons.find(cur);
        int ns = (it == nsons.end() ? 0 : it->second);
        data.push_back(ns);
        for (int s = 0; s < ns; s++)
        {
          cur.push_back((unsigned char)s);
          walk();
          cur.pop_back();
        }
      };
      walk(); // path {} is the ancestor of every element of this root, so it is always present
      lengths.push_back((int)(data.size() - before));
    }
  }

  // Node indices (into this mesh's node_pt ordering) of every element's nodes, padded with -1 to the
  // widest element. Together with the element keys this gives every node an address.
  std::vector<int> Mesh::get_element_node_indices(unsigned &stride)
  {
    std::map<oomph::Node *, unsigned> nodemap;
    this->fill_node_map(nodemap);
    stride = 0;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
      stride = std::max(stride, dynamic_cast<oomph::FiniteElement *>(this->element_pt(ie))->nnode());
    std::vector<int> res((size_t)this->nelement() * stride, -1);
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(this->element_pt(ie));
      for (unsigned j = 0; j < fe->nnode(); j++)
      {
        auto it = nodemap.find(fe->node_pt(j));
        if (it != nodemap.end())
          res[(size_t)ie * stride + j] = (int)it->second;
      }
    }
    return res;
  }

  // Nodal state (positions at all history levels, Lagrangian coordinates, values at all history
  // levels) in node_pt order, with the length of each node's block - unlike _save_state, which uses
  // the traversal-dependent get_node_reordering and therefore cannot be addressed from outside.
  void Mesh::save_nodal_state(std::vector<double> &data, std::vector<int> &lengths)
  {
    data.clear();
    lengths.clear();
    lengths.reserve(this->nnode());
    for (unsigned ni = 0; ni < this->nnode(); ni++)
    {
      pyoomph::Node *n = static_cast<pyoomph::Node *>(this->node_pt(ni));
      size_t before = data.size();
      unsigned ntstor = n->ntstorage();
      for (unsigned iv = 0; iv < n->ndim(); iv++)
        for (unsigned ti = 0; ti < ntstor; ti++)
          data.push_back(n->variable_position_pt()->value(ti, iv));
      for (unsigned iv = 0; iv < n->nlagrangian(); iv++)
        data.push_back(n->xi(iv));
      for (unsigned iv = 0; iv < n->nvalue(); iv++)
        for (unsigned ti = 0; ti < ntstor; ti++)
          data.push_back(n->value(ti, iv));
      lengths.push_back((int)(data.size() - before));
    }
  }

  void Mesh::load_nodal_state(const std::vector<double> &data, const std::vector<int> &lengths)
  {
    if (lengths.size() != this->nnode())
      throw_runtime_error("Nodal state has " + std::to_string(lengths.size()) + " entries, but the mesh has " + std::to_string(this->nnode()) + " nodes");
    size_t s = 0;
    for (unsigned ni = 0; ni < this->nnode(); ni++)
    {
      pyoomph::Node *n = static_cast<pyoomph::Node *>(this->node_pt(ni));
      size_t before = s;
      unsigned ntstor = n->ntstorage();
      for (unsigned iv = 0; iv < n->ndim(); iv++)
        for (unsigned ti = 0; ti < ntstor; ti++)
          n->variable_position_pt()->set_value(ti, iv, data[s++]);
      for (unsigned iv = 0; iv < n->nlagrangian(); iv++)
        n->xi(iv) = data[s++];
      for (unsigned iv = 0; iv < n->nvalue(); iv++)
        for (unsigned ti = 0; ti < ntstor; ti++)
          n->set_value(ti, iv, data[s++]);
      if ((int)(s - before) != lengths[ni])
        throw_runtime_error("Nodal state block " + std::to_string(ni) + " has the wrong length: the node now stores " + std::to_string(s - before) + " values, the state file has " + std::to_string(lengths[ni]));
    }
  }

  // Elemental state: internal data at all history levels, plus the two geometric reference scalars.
  void Mesh::save_elemental_state(std::vector<double> &data, std::vector<int> &lengths)
  {
    data.clear();
    lengths.clear();
    lengths.reserve(this->nelement());
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      size_t before = data.size();
      for (unsigned ied = 0; ied < e->ninternal_data(); ied++)
        for (unsigned iv = 0; iv < e->internal_data_pt(ied)->nvalue(); iv++)
          for (unsigned t = 0; t < e->internal_data_pt(ied)->ntstorage(); t++)
            data.push_back(e->internal_data_pt(ied)->value(t, iv));
      data.push_back(e->initial_cartesian_nondim_size);
      data.push_back(e->initial_quality_factor);
      lengths.push_back((int)(data.size() - before));
    }
  }

  void Mesh::load_elemental_state(const std::vector<double> &data, const std::vector<int> &lengths)
  {
    if (lengths.size() != this->nelement())
      throw_runtime_error("Elemental state has " + std::to_string(lengths.size()) + " entries, but the mesh has " + std::to_string(this->nelement()) + " elements");
    size_t s = 0;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      for (unsigned ied = 0; ied < e->ninternal_data(); ied++)
        for (unsigned iv = 0; iv < e->internal_data_pt(ied)->nvalue(); iv++)
          for (unsigned t = 0; t < e->internal_data_pt(ied)->ntstorage(); t++)
            e->internal_data_pt(ied)->set_value(t, iv, data[s++]);
      e->initial_cartesian_nondim_size = data[s++];
      e->initial_quality_factor = data[s++];
    }
  }

  // Refine the elements with the given local indices (one level). Used to replay a refinement
  // signature; each rank replays only what applies to the roots it holds.
  void Mesh::refine_selected_elements_by_index(const std::vector<unsigned> &indices)
  {
    oomph::TreeBasedRefineableMeshBase *tb = dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this);
    if (!tb)
      throw_runtime_error("Cannot refine this mesh: it is not tree-based");
    oomph::Vector<unsigned> v(indices.size());
    for (size_t i = 0; i < indices.size(); i++)
      v[i] = indices[i];
    tb->refine_selected_elements(v);
  }

  // Row indices, in the node ordering to_numpy uses, of the nodes this mesh shares with process p.
  // Entry j corresponds to entry j of process p's own list for this rank: oomph-lib builds
  // Shared_node_pt in a matched order on both sides (Mesh::setup_shared_node_scheme), which makes
  // this the exact node correspondence needed to merge the per-rank meshes into a global one - no
  // geometric tolerance involved.
  std::vector<int> Mesh::get_shared_node_numpy_indices(unsigned p)
  {
#ifdef OOMPH_HAS_MPI
    std::map<oomph::Node *, unsigned> nodemap;
    this->fill_node_map(nodemap);
    unsigned n = this->nshared_node(p);
    std::vector<int> res(n, -1);
    for (unsigned j = 0; j < n; j++)
    {
      auto it = nodemap.find(this->shared_node_pt(p, j));
      if (it != nodemap.end())
        res[j] = (int)it->second;
    }
    return res;
#else
    return std::vector<int>();
#endif
  }

  void Mesh::bump_topology_generation()
  {
    topology_generation++;
  }

  Mesh::~Mesh()
  {
  }

  // Sanity-check the tree forest's neighbour information (if this is a tree-based refineable mesh);
  // throws/reports via oomph-lib's own check_all_neighbours if something is inconsistent.
  void Mesh::check_integrity()
  {
    if (dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this) && dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this)->forest_pt())
    {

      oomph::DocInfo docinfo;
      docinfo.disable_doc();
      dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this)->forest_pt()->check_all_neighbours(docinfo);
    }
    
  }

  // Re-derive the nodal positions of every element that carries a macro element from that macro
  // element's mapping. The Python side used to loop the elements itself, crossing the nanobind
  // boundary three times per element (element_pt, get_macro_element, map_nodes_on_macro_element);
  // on a 250k-element mesh that alone was most of Problem.map_nodes_on_macro_elements().
  void Mesh::map_nodes_on_macro_elements()
  {
    const unsigned nel = this->nelement();
    for (unsigned ie = 0; ie < nel; ie++)
    {
      auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      if (el && el->macro_elem_pt())
        el->map_nodes_on_macro_element();
    }
  }

  // Number of nodes; if discontinuous is set, counts per-element node copies (sum of each element's
  // own nnode()) rather than the mesh's shared/unique node count - used for DG-style (discontinuous)
  // field output where every element has its own private copy of each node.
  unsigned Mesh::count_nnode(bool discontinuous)
  {
    if (!discontinuous)
      return this->nnode();
    else
    {
      unsigned res = 0;
      for (unsigned ie = 0; ie < this->nelement(); ie++)
        res += dynamic_cast<oomph::FiniteElement *>(this->element_pt(ie))->nnode();
      return res;
    }
  }
  // Copy over the (common-length prefix of the) dirichlet_active flags from an old mesh, e.g. when
  // this mesh was just (re)created during remeshing and should keep which Dirichlet conditions were active.
  void Mesh::_setup_information_from_old_mesh(Mesh *old)
  {
    for (unsigned int i = 0; i < std::min(this->dirichlet_active.size(), old->dirichlet_active.size()); i++)
    {
      this->dirichlet_active[i] = old->dirichlet_active[i];
    }
  }

  void Mesh::boundary_coordinates_bool(unsigned boundary_index, bool value)
  {
    Boundary_coordinate_exists[boundary_index] = value;
  }

  void Mesh::set_boundary_zeta_period(unsigned boundary_index, double period)
  {
    if (period > 0.0)
      boundary_zeta_periods[boundary_index] = period;
    else
      boundary_zeta_periods.erase(boundary_index);
  }

  double Mesh::get_boundary_zeta_period(unsigned boundary_index) const
  {
    auto it = boundary_zeta_periods.find(boundary_index);
    return (it == boundary_zeta_periods.end() ? 0.0 : it->second);
  }

  // Positions of the nodes a transfer could not give a value to. Printed rather than counted,
  // because "3 nodes got nothing" is not actionable and "the three nodes at these coordinates got
  // nothing" is - they are almost always in one identifiable place, a corner or a boundary the two
  // meshes disagree about.
  static std::string describe_node_positions(const std::vector<std::vector<double>> &pos, unsigned max_shown = 12)
  {
    std::ostringstream oss;
    for (unsigned i = 0; i < pos.size() && i < max_shown; i++)
    {
      oss << (i ? ", " : "") << "(";
      for (unsigned d = 0; d < pos[i].size(); d++)
        oss << (d ? ", " : "") << pos[i][d];
      oss << ")";
    }
    if (pos.size() > max_shown)
      oss << ", ... and " << (pos.size() - max_shown) << " more";
    return oss.str();
  }

  // Which nodes one call of nodal_interpolate_from is responsible for.
  //
  // boundary_index < 0 is the bulk pass: it does the interior and leaves every boundary node to the
  // per-boundary passes. On an INTERFACE mesh a boundary index only selects the zeta query, and all
  // of that mesh's nodes are meant.
  //
  // On a BULK mesh with a boundary index - the branch the interpolator takes for a boundary that has
  // no interface mesh, "corners to another domain" - only the nodes ON that boundary are meant. That
  // restriction was missing, so the call walked the whole mesh: it re-did every node, and for the
  // ones it could not locate it OVERWROTE, with a nearest-node blend, the values the interface
  // passes had just transferred correctly. Running last, it undid their work. It also made the
  // diagnostics unreadable, reporting sixteen failures for a boundary with two nodes on it.
  static bool node_is_in_scope(oomph::Node *n, int boundary_index, bool on_interface_mesh)
  {
    if (boundary_index < 0)
      return !n->is_on_boundary();   // the per-boundary passes own the boundary nodes
    if (on_interface_mesh)
      return true;
    return n->is_on_boundary((unsigned)boundary_index);
  }

  std::string Mesh::get_full_domain_path()
  {
    if (this->nelement())
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(0));
      if (e && e->get_jit_code() && e->get_jit_code()->get_func_table() &&
          e->get_jit_code()->get_func_table()->domain_name)
      {
        return std::string(e->get_jit_code()->get_func_table()->domain_name);
      }
    }
    return "<unnamed mesh>";
  }

  std::string InterfaceMesh::get_full_domain_path()
  {
    const std::string parent = (bulkmesh ? bulkmesh->get_full_domain_path() : std::string("<detached>"));
    return parent + "/" + interfacename;
  }

  std::string Mesh::get_boundary_name_or_index(unsigned boundary_index)
  {
    if (boundary_index < boundary_names.size() && !boundary_names[boundary_index].empty())
      return boundary_names[boundary_index];
    std::ostringstream oss;
    oss << "boundary " << boundary_index;
    return oss.str();
  }

  bool Mesh::is_boundary_coordinate_defined(unsigned boundary_index)
  {
    return boundary_index < Boundary_coordinate_exists.size() && Boundary_coordinate_exists[boundary_index];
  }

  // Serialize the full nodal state (position/Lagrangian coordinates and field values, at all history
  // time levels) of every node into a flat meshdata buffer, in the mesh's canonical old-ordering
  // (get_node_reordering), so it can later be restored via _load_state (e.g. for checkpointing).
  void Mesh::_save_state(std::vector<double> &meshdata)
  {
    bool old_ordering = true;
    oomph::Vector<oomph::Node *> nodes;
    this->get_node_reordering(nodes, old_ordering);

    meshdata.clear();
    for (auto nii : nodes)
    {
      pyoomph::Node *n = static_cast<pyoomph::Node *>(nii);
      unsigned ntstor = n->ntstorage();
      for (unsigned int iv = 0; iv < n->ndim(); iv++)
      {
        for (unsigned int ti = 0; ti < ntstor; ti++)
        {
          meshdata.push_back(n->variable_position_pt()->value(ti, iv));
        }
      }
      for (unsigned int iv = 0; iv < n->nlagrangian(); iv++)
      {
        meshdata.push_back(n->xi(iv));
      }
      for (unsigned int iv = 0; iv < n->nvalue(); iv++)
      {
        for (unsigned int ti = 0; ti < ntstor; ti++)
        {
          meshdata.push_back(n->value(ti, iv));
        }
      }
    }

    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      for (unsigned int ied = 0; ied < e->ninternal_data(); ied++)
      {
        for (unsigned int iv = 0; iv < e->internal_data_pt(ied)->nvalue(); iv++)
        {
          for (unsigned int t = 0; t < e->internal_data_pt(ied)->ntstorage(); t++)
          {
            meshdata.push_back(e->internal_data_pt(ied)->value(t, iv));
          }
        }
      }
      meshdata.push_back(e->initial_cartesian_nondim_size);
      meshdata.push_back(e->initial_quality_factor);
    }
  }

  // Inverse of _save_state: restore nodal positions/Lagrangian coordinates/field values and elemental
  // internal data from a flat meshdata buffer, reading it back in the exact same order it was written.
  void Mesh::_load_state(const std::vector<double> &meshdata)
  {
    size_t s = 0;
    bool old_ordering = true;
    oomph::Vector<oomph::Node *> nodes;
    this->get_node_reordering(nodes, old_ordering);

    //for (unsigned nii = 0; nii < this->nnode(); nii++)
    //{
    //  pyoomph::Node *n = static_cast<pyoomph::Node *>(this->node_pt(nii));
    for (auto * nn : nodes)
    {
      pyoomph::Node *n = static_cast<pyoomph::Node *>(nn);
      unsigned ntstor = n->ntstorage();
      for (unsigned int iv = 0; iv < n->ndim(); iv++)
      {
        for (unsigned int ti = 0; ti < ntstor; ti++)
        {
          n->variable_position_pt()->set_value(ti, iv, meshdata[s++]);
        }
      }
      for (unsigned int iv = 0; iv < n->nlagrangian(); iv++)
      {
        n->xi(iv) = meshdata[s++];
      }
      for (unsigned int iv = 0; iv < n->nvalue(); iv++)
      {
        for (unsigned int ti = 0; ti < ntstor; ti++)
        {
          n->set_value(ti, iv, meshdata[s++]);
        }
      }
    }
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      for (unsigned int ied = 0; ied < e->ninternal_data(); ied++)
      {
        for (unsigned int iv = 0; iv < e->internal_data_pt(ied)->nvalue(); iv++)
        {
          for (unsigned int t = 0; t < e->internal_data_pt(ied)->ntstorage(); t++)
          {
            e->internal_data_pt(ied)->set_value(t, iv, meshdata[s++]);
          }
        }
      }
      e->initial_cartesian_nondim_size = meshdata[s++];
      e->initial_quality_factor = meshdata[s++];
    }
  }

  // See declaration in mesh.hpp.
  unsigned check_halo_element_consistency(oomph::Mesh *mesh_pt, const std::string &stage,
                                          const oomph::Vector<double> *errors, bool throw_on_mismatch)
  {
    unsigned n_bad = 0;
#ifdef OOMPH_HAS_MPI
    if (!mesh_pt || !mesh_pt->is_mesh_distributed() || !mesh_pt->communicator_pt()) return 0;

    oomph::OomphCommunicator *comm_pt = mesh_pt->communicator_pt();
    MPI_Comm mc = comm_pt->mpi_comm();
    int n_proc = comm_pt->nproc();
    int my_rank = comm_pt->my_rank();
    if (n_proc < 2) return 0;

    // cx, cy, cz, refinement level, to_be_refined, sons_to_be_unrefined, error
    const unsigned NPER = 7;
    const unsigned MAX_REPORTED = 8; // Per process pair; enough to see the pattern, not a flood

    // errors, when given, is indexed by the mesh's element numbering.
    std::map<oomph::GeneralisedElement *, double> err_of;
    if (errors)
      for (unsigned int e = 0; e < mesh_pt->nelement() && e < errors->size(); e++)
        err_of[mesh_pt->element_pt(e)] = (*errors)[e];

    std::vector<double> mine(NPER);
    // Describe one element as NPER doubles.
    std::function<void(oomph::GeneralisedElement *, double *)> pack =
        [&](oomph::GeneralisedElement *ge, double *into)
    {
      oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(ge);
      into[0] = into[1] = into[2] = 0.0;
      if (fe && fe->nnode())
      {
        unsigned nn = fe->nnode();
        for (unsigned k = 0; k < nn; k++)
          for (unsigned d = 0; d < fe->node_pt(k)->ndim() && d < 3; d++)
            into[d] += fe->node_pt(k)->x(d);
        for (unsigned d = 0; d < 3; d++) into[d] /= nn;
      }
      oomph::RefineableElement *re = dynamic_cast<oomph::RefineableElement *>(ge);
      into[3] = (re ? (double)re->refinement_level() : -1.0);
      into[4] = (re ? (re->to_be_refined() ? 1.0 : 0.0) : -1.0);
      into[5] = (re ? (re->sons_to_be_unrefined() ? 1.0 : 0.0) : -1.0);
      into[6] = (err_of.count(ge) ? err_of[ge] : -1.0);
    };

    std::ostringstream report;

    // Same communication order oomph-lib uses for its own halo exchanges: my halo-with-d goes to d, where
    // it meets d's haloed-with-me. Both sides therefore walk their lists in the same order.
    for (int d = 0; d < n_proc; d++)
    {
      if (d != my_rank) // Send the halo copies I hold of d's elements back to d
      {
        oomph::Vector<oomph::GeneralisedElement *> halo_el(mesh_pt->halo_element_pt(d));
        unsigned n = halo_el.size();
        std::vector<double> buf(n * NPER);
        for (unsigned e = 0; e < n; e++) pack(halo_el[e], &buf[e * NPER]);
        MPI_Send(&n, 1, MPI_UNSIGNED, d, 91, mc);
        if (n) MPI_Send(&buf[0], (int)buf.size(), MPI_DOUBLE, d, 92, mc);
      }
      else // Compare what everyone else holds against the originals I own
      {
        for (int dd = 0; dd < n_proc; dd++)
        {
          if (dd == d) continue;
          oomph::Vector<oomph::GeneralisedElement *> haloed_el(mesh_pt->haloed_element_pt(dd));
          unsigned n_remote = 0;
          MPI_Status status;
          MPI_Recv(&n_remote, 1, MPI_UNSIGNED, dd, 91, mc, &status);
          std::vector<double> buf(n_remote * NPER);
          if (n_remote) MPI_Recv(&buf[0], (int)buf.size(), MPI_DOUBLE, dd, 92, mc, &status);

          if (n_remote != haloed_el.size())
          {
            n_bad++;
            report << "  [" << stage << "] process " << my_rank << " vs " << dd
                   << ": list length mismatch -- " << haloed_el.size() << " haloed elements here, "
                   << n_remote << " halo copies there. The distributed meshes have diverged.\n";
          }

          unsigned n_cmp = std::min((unsigned)haloed_el.size(), n_remote);
          unsigned n_pos = 0, n_lvl = 0, n_ref = 0, n_unref = 0, n_err = 0, n_shown = 0;
          for (unsigned e = 0; e < n_cmp; e++)
          {
            pack(haloed_el[e], &mine[0]);
            double *theirs = &buf[e * NPER];
            double dist2 = 0.0;
            for (unsigned k = 0; k < 3; k++) dist2 += (mine[k] - theirs[k]) * (mine[k] - theirs[k]);
            bool bad_pos = (sqrt(dist2) > 1e-9);
            bool bad_lvl = (mine[3] != theirs[3]);
            bool bad_ref = (mine[4] != theirs[4]);
            bool bad_unref = (mine[5] != theirs[5]);
            bool bad_err = (errors && fabs(mine[6] - theirs[6]) > 1e-12 * (1.0 + fabs(mine[6])));
            if (bad_pos) n_pos++;
            if (bad_lvl) n_lvl++;
            if (bad_ref) n_ref++;
            if (bad_unref) n_unref++;
            if (bad_err) n_err++;
            if ((bad_pos || bad_lvl || bad_ref || bad_unref || bad_err) && n_shown < MAX_REPORTED)
            {
              n_shown++;
              report << "  [" << stage << "] process " << my_rank << " vs " << dd << ", entry " << e
                     << ":\n      owned at (" << mine[0] << "," << mine[1] << "," << mine[2]
                     << ") level " << mine[3] << " refine " << mine[4] << " unrefine " << mine[5]
                     << " error " << mine[6] << "\n      copy  at (" << theirs[0] << "," << theirs[1]
                     << "," << theirs[2] << ") level " << theirs[3] << " refine " << theirs[4]
                     << " unrefine " << theirs[5] << " error " << theirs[6] << "\n";
            }
          }
          unsigned n_here = n_pos + n_lvl + n_ref + n_unref + n_err;
          n_bad += n_here;
          if (n_here)
            report << "  [" << stage << "] process " << my_rank << " vs " << dd << ": " << n_cmp
                   << " elements compared -- " << n_pos << " position, " << n_lvl << " level, " << n_ref
                   << " refine-flag, " << n_unref << " unrefine-flag, " << n_err
                   << " error mismatches"
                   << (n_shown < (n_pos + n_lvl + n_ref + n_unref + n_err) ? " (first few shown)" : "")
                   << "\n";
        }
      }
    }

    // Only the process that OWNS an element sees the disagreement about it, so without this every rank
    // but one would sail past a failure -- and in throwing mode the detecting rank would raise while the
    // others blocked in the next collective. An asymmetric throw is the very failure mode this check
    // exists to prevent, so agree on the verdict before acting on it.
    unsigned global_bad = n_bad;
    MPI_Allreduce(&n_bad, &global_bad, 1, MPI_UNSIGNED, MPI_SUM, mc);

    if (global_bad)
    {
      std::ostringstream msg;
      msg << "Halo consistency check failed at stage '" << stage << "': " << global_bad
          << " inconsistencies across all processes (" << n_bad << " detected on process " << my_rank
          << "). The processes do not agree about the elements they share, so adaptation and equation "
          << "numbering will diverge between them.\n"
          << report.str();
      if (throw_on_mismatch) throw_runtime_error(msg.str());
      // Report from every process, so the run does not look clean on the ranks that own nothing contested.
      std::cout << "pyoomph WARNING: " << msg.str() << std::flush;
    }
    n_bad = global_bad;
#endif
    return n_bad;
  }

  // See declaration in mesh.hpp.
  int TemplatedMeshBase::halo_consistency_check_mode()
  {
    // The environment does not change during a run, so only look at it once.
    static int mode = -1;
    if (mode < 0)
    {
      mode = 0;
      const char *v = getenv("PYOOMPH_CHECK_HALO_CONSISTENCY");
      if (v)
      {
        std::string s(v);
        if (s == "2" || s == "throw" || s == "raise") mode = 2;
        else if (s == "1" || s == "warn" || s == "report") mode = 1;
        else if (s != "" && s != "0" && s != "off")
        {
          std::cout << "pyoomph WARNING: ignoring PYOOMPH_CHECK_HALO_CONSISTENCY='" << s
                    << "'; expected one of 0/off, 1/warn/report, 2/throw." << std::endl;
        }
      }
    }
#ifdef OOMPH_HAS_MPI
    // The check is collective. If it were enabled on some processes and not others, the ones running it
    // would block in MPI_Recv forever -- a diagnostic that hangs the run is worse than no diagnostic, so
    // take the strictest mode anyone asked for and have everyone use it.
    if (this->is_mesh_distributed() && this->communicator_pt() && this->communicator_pt()->nproc() > 1)
    {
      int agreed = mode;
      MPI_Allreduce(&mode, &agreed, 1, MPI_INT, MPI_MAX, this->communicator_pt()->mpi_comm());
      return agreed;
    }
#endif
    return mode;
  }

  // See declaration in mesh.hpp.
  // See the declaration in mesh.hpp. Mirrors how oomph's own adapt() arrives at these numbers:
  // n_refine counts elements flagged for refinement, n_unrefine counts the SONS that are about to be
  // merged away (one per leaf whose father is selected, which sums to n_sons per selected father).
  void TemplatedMeshBase::recount_pending_adaptation()
  {
    pending_n_refine = 0;
    pending_n_unrefine = 0;
    for (unsigned long e = 0; e < this->nelement(); e++)
    {
      oomph::RefineableElement *el = dynamic_cast<oomph::RefineableElement *>(this->element_pt(e));
      if (!el) continue;
      if (el->to_be_refined()) pending_n_refine++;
      oomph::Tree *father = (el->tree_pt() ? el->tree_pt()->father_pt() : NULL);
      if (father && father->object_pt())
      {
        oomph::RefineableElement *fel = dynamic_cast<oomph::RefineableElement *>(father->object_pt());
        if (fel && fel->sons_to_be_unrefined()) pending_n_unrefine++;
      }
    }
  }

  void TemplatedMeshBase::synchronise_elemental_errors(oomph::Vector<double> &errs)
  {
#ifdef OOMPH_HAS_MPI
    if (!this->is_mesh_distributed() || !this->communicator_pt()) return;

    oomph::OomphCommunicator *comm_pt = this->communicator_pt();
    MPI_Comm mc = comm_pt->mpi_comm();
    int n_proc = comm_pt->nproc();
    int my_rank = comm_pt->my_rank();
    if (n_proc < 2) return;

    // errs is indexed by this mesh's element numbering; we address elements by pointer.
    std::map<oomph::GeneralisedElement *, unsigned> index_of;
    for (unsigned int e = 0; e < this->nelement() && e < errs.size(); e++)
      index_of[this->element_pt(e)] = e;

    // Two passes, and it has to be two. The obvious "owner wins" single pass is not enough, because an
    // error override is not always computed on the rank that OWNS the element it applies to. An
    // interface element pushes its error onto the bulk element behind it -- including, at a coupled
    // interface, the bulk element of the OPPOSITE domain. Two coupled domains share no nodes, so the
    // partitioner treats them as disconnected components and cuts them independently: the rank holding
    // the interface element routinely holds only a halo copy of that opposite bulk element. Owner-wins
    // would discard the override there, silently, on every rank.
    //
    // So reduce instead of copy. The quantity IS a maximum (elemental_error_max_override), so the
    // reduction is a max, and it is idempotent:
    //   pass 0  halo -> haloed : every copy's value reaches the owner, which takes the max
    //   pass 1  haloed -> halo : the owner's (now maximal) value goes back out to every copy
    // The lists are built by walking the same root elements' trees, so they correspond entry by entry;
    // pass 0 sends along halo_element_pt(p) and is received into haloed_element_pt(sender), which is
    // exactly the mirror of pass 1.
    for (int pass = 0; pass < 2; pass++)
    {
      const int tag_n = (pass == 0 ? 81 : 83), tag_v = (pass == 0 ? 82 : 84);
      for (int iproc = 0; iproc < n_proc; iproc++)
      {
        if (iproc != my_rank)
        {
          oomph::Vector<oomph::GeneralisedElement *> src(
              pass == 0 ? this->halo_element_pt(iproc) : this->haloed_element_pt(iproc));
          unsigned n = src.size();
          std::vector<double> buf(n);
          for (unsigned e = 0; e < n; e++)
          {
            std::map<oomph::GeneralisedElement *, unsigned>::iterator it = index_of.find(src[e]);
            buf[e] = (it == index_of.end() ? -1.0 : errs[it->second]);
          }
          MPI_Send(&n, 1, MPI_UNSIGNED, iproc, tag_n, mc);
          if (n) MPI_Send(&buf[0], (int)n, MPI_DOUBLE, iproc, tag_v, mc);
        }
        else
        {
          for (int send_rank = 0; send_rank < n_proc; send_rank++)
          {
            if (send_rank == iproc) continue;
            oomph::Vector<oomph::GeneralisedElement *> dst(
                pass == 0 ? this->haloed_element_pt(send_rank) : this->halo_element_pt(send_rank));
            unsigned n_remote = 0;
            MPI_Status status;
            MPI_Recv(&n_remote, 1, MPI_UNSIGNED, send_rank, tag_n, mc, &status);
            std::vector<double> buf(n_remote);
            if (n_remote) MPI_Recv(&buf[0], (int)n_remote, MPI_DOUBLE, send_rank, tag_v, mc, &status);

            if (n_remote != dst.size())
            {
              // The two element lists no longer correspond, so there is no way to tell which error
              // belongs to which element. That means the meshes have already diverged; imposing
              // anything here would be guesswork, so leave the errors alone and say so.
              std::cout << "pyoomph WARNING: cannot synchronise elemental errors between process "
                        << my_rank << " and " << send_rank << ": " << dst.size()
                        << " elements here but " << n_remote << " there (pass " << pass << "). "
                        << "The distributed meshes have diverged; adaptation may be inconsistent."
                        << std::endl;
              continue;
            }
            for (unsigned e = 0; e < n_remote; e++)
            {
              if (buf[e] < 0.0) continue; // The sender could not resolve this element
              std::map<oomph::GeneralisedElement *, unsigned>::iterator it = index_of.find(dst[e]);
              if (it == index_of.end()) continue;
              errs[it->second] = (pass == 0 ? std::max(errs[it->second], buf[e]) : buf[e]);
            }
          }
        }
      }
    }
#endif
  }

  // See the declaration in mesh.hpp for why these live here rather than in the Python equation classes
  // that state them.
  void Mesh::apply_refinement_directives()
  {
    if (refinement_directives.empty()) return;
    oomph::RefineableMeshBase *rm = dynamic_cast<oomph::RefineableMeshBase *>(this);
    if (!rm) return; // a non-refineable mesh has no thresholds to express the directive in

    // The same two magic values the Python criteria used. "must refine" is far above the refinement
    // threshold so that nothing else can outvote it; "may not unrefine" sits between the two thresholds,
    // which is what tells oomph to leave the element exactly as it is.
    const double must_refine = 100.0 * rm->max_permitted_error();
    const double may_not_unrefine = 0.5 * (rm->max_permitted_error() + rm->min_permitted_error());

    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(ie));
      if (!el) continue;
      for (const RefinementDirective &d : refinement_directives)
      {
        if (d.kind == RefinementDirective::ToLevel)
        {
          if (d.level >= 0)
          {
            // The refinement LEVEL is a property of the bulk element. A directive stated on an interface
            // ("... @ 'domain/boundary'") is registered on the interface mesh, whose elements are face
            // elements with no level of their own, so walk up to the bulk element they hang off. More
            // than one step for an interface of an interface.
            pyoomph::BulkElementBase *blk = el;
            while (true)
            {
              InterfaceElementBase *ie_el = blk->as_interface_element();
              if (!ie_el) break;
              pyoomph::BulkElementBase *parent = dynamic_cast<pyoomph::BulkElementBase *>(ie_el->bulk_element_pt());
              if (!parent) break;
              blk = parent;
            }
            oomph::RefineableElement *re = dynamic_cast<oomph::RefineableElement *>(blk);
            if (re && (int)re->refinement_level() >= d.level)
            {
              el->elemental_error_max_override = std::max(el->elemental_error_max_override, may_not_unrefine);
              continue; // deep enough already
            }
          }
          el->elemental_error_max_override = std::max(el->elemental_error_max_override, must_refine);
        }
        else if (d.kind == RefinementDirective::MaxElementSize)
        {
          const double size = el->size();
          if (size > d.max_size)
            el->elemental_error_max_override = std::max(el->elemental_error_max_override, must_refine);
          else
          {
            // One unrefinement multiplies the size by 2^dim. If that would immediately put the element
            // back over the threshold, refuse the unrefinement instead of oscillating.
            const double grown = size * (double)(1u << el->dim());
            if (grown > d.max_size)
              el->elemental_error_max_override = std::max(el->elemental_error_max_override, may_not_unrefine);
          }
        }
      }
    }
  }

  // Find elements that do not share a facet with the boundary
  void Mesh::enlarge_elemental_error_max_override_to_only_nodal_connected_elems(unsigned bind)
  {
    // This spreads a boundary element's refine flag to elements that touch the boundary only at a vertex,
    // to force refinement rather than leave a 2:1 hang on the boundary. In a PYRAMID forest that is both
    // unnecessary (post_adapt_setup_hanging_nodes now hangs boundary sub-faces too) and harmful: all 6
    // pyramids of a cube share its boundary edges, so the spread cascades and a selective refinement
    // collapses to uniform. Skip it there and let the cross-shape hanging handle the boundary interface.
    // The pyramid test and the sweep below used to be two separate passes, i.e. two dynamic_casts per
    // element down the virtual-inheritance diamond. One pass, one cast: the family comes off the
    // element itself (BulkElementBase::element_family()). The pyramid check must still complete before
    // anything is collected, hence the two-stage loop rather than doing the work inline.
    std::vector<pyoomph::BulkElementBase *> all_elems;
    all_elems.reserve(this->nelement());
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(ie));
      if (!el)
        continue;
      if (el->element_family() == pyoomph::BulkElementBase::EF_PYRAMID)
        return;
      all_elems.push_back(el);
    }

    std::set<pyoomph::BulkElementBase *> elems_with_boundnodes;
    for (pyoomph::BulkElementBase *el : all_elems)
    {
      for (unsigned int in = 0; in < el->nnode(); in++)
      {
        if (el->node_pt(in)->is_on_boundary(bind))
        {
          elems_with_boundnodes.insert(el);
          break;
        }
      }
    }
    std::map<oomph::Node *, std::vector<pyoomph::BulkElementBase *>> facet_elems_at_node;
    // Remove the elements which share a facet with the boundary
    for (unsigned int bi = 0; bi < this->nboundary_element(bind); bi++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->boundary_element_pt(bind, bi));
      if (!el)
        continue;
      elems_with_boundnodes.erase(el);
      for (unsigned int in = 0; in < el->nvertex_node(); in++)
      {
        oomph::Node *vn = el->vertex_node_pt(in);
        if (vn->is_on_boundary(bind))
        {
          if (!facet_elems_at_node.count(vn))
          {
            facet_elems_at_node[vn] = {el};
          }
          else
          {
            facet_elems_at_node[vn].push_back(el);
          }
        }
      }
    }

    for (pyoomph::BulkElementBase *el : elems_with_boundnodes)
    {
      for (unsigned int in = 0; in < el->nvertex_node(); in++)
      {
        oomph::Node *vn = el->vertex_node_pt(in);
        if (vn->is_on_boundary(bind) && facet_elems_at_node.count(vn))
        {
          for (pyoomph::BulkElementBase *f_el : facet_elems_at_node[vn])
          {
            el->elemental_error_max_override = std::max(el->elemental_error_max_override, f_el->elemental_error_max_override);
          }
        }
      }
    }
  }

  // Under MPI, periodic boundary conditions are implemented via "copy" nodes (is_a_copy()) that alias
  // a master node possibly owned by a different process. If an element on this process touches such a
  // copy node, the element(s) owning the corresponding master node must be kept as halo elements on
  // this process too (set_must_be_kept_as_halo), otherwise the master's data would not be available
  // locally: Data::~Data turns every surviving copy into a deep, no-longer-periodic node without so
  // much as a warning, and the periodicity would simply vanish. This walks all boundary
  // elements/nodes, finds copy nodes, locates a boundary element that owns the master node, and flags
  // both sides as must-keep-halo. One element per side is enough - it only has to keep the node
  // alive and reachable - which is why both searches below stop at the first hit.
  // This is also what the other half of the fix relies on: in the vendored oomph-lib a copy node is
  // kept out of the shared/halo/haloed schemes entirely (the two sides of a seam are at opposite ends
  // of the domain, so no partitioning can pair them up), and the master is then the only node of the
  // pair the halo exchange reaches - it has to exist wherever the copy does. Stubbing this function
  // out fails 6 of the tests in tests/test_mpi_periodic.py, so the dependency is not theoretical.
  // See dev_docs/distributed_periodic_bc.md.
  void Mesh::ensure_halos_for_periodic_boundaries()
  {
#ifdef OOMPH_HAS_MPI
    // No is_mesh_distributed() early-out: this runs from actions_before_distribute(), i.e. before
    // the mesh has ever been distributed, so the flag is always false here.
    for (unsigned int ib = 0; ib < this->nboundary(); ib++)
    {
      unsigned nbe = this->nboundary_element(ib);
      for (unsigned int ie = 0; ie < nbe; ie++)
      {
        auto *be = dynamic_cast<BulkElementBase *>(this->boundary_element_pt(ib, ie));
        for (unsigned int in = 0; in < be->nnode(); in++)
        {
          auto *n = be->node_pt(in);
          if (n->is_on_boundary(ib) && n->is_a_copy())
          {
            auto *master = n->copied_node_pt();
            for (unsigned int ib2 = 0; ib2 < this->nboundary(); ib2++)
            {
              if (master->is_on_boundary(ib2))
              {
                unsigned nbe2 = this->nboundary_element(ib2);
                for (unsigned int ie2 = 0; ie2 < nbe2; ie2++)
                {
                  auto *be2 = dynamic_cast<BulkElementBase *>(this->boundary_element_pt(ib2, ie2));
                  if (be2->get_node_number(master) != -1)
                  {
                    be2->set_must_be_kept_as_halo();
                    be->set_must_be_kept_as_halo();
                    break;
                  }
                }
                break;
              }
            }
          }
        }
      }
    }
#endif
  }

  // Periodic boundaries alias one node's value storage onto another's (see
  // ensure_halos_for_periodic_boundaries above). Several code paths - notably adaptation of a
  // distributed mesh - are not valid in the presence of such nodes and use this to refuse.
  bool Mesh::has_periodic_nodes() const
  {
    unsigned nnod = this->nnode();
    for (unsigned int i = 0; i < nnod; i++)
    {
      if (this->node_pt(i)->is_a_copy()) return true;
    }
    return false;
  }

  // make_periodic() aliases only a node's VALUES, never its positions - oomph-lib says so itself in
  // the warning in BoundaryNode<SolidNode>::make_periodic - so a periodic copy's position dofs are
  // its own. Under MPI the copy is deliberately kept out of the halo scheme (it owns no values, and
  // the two sides of a seam are too far apart for any partition to pair them), which is exactly what
  // independent position dofs would have needed. Reports whether any such dof exists, so the
  // combination can be refused rather than silently numbered on several ranks at once.
  // Reads equation numbers, so it only says anything after assign_eqn_numbers(); on a rank where the
  // node is a halo the dofs read as pinned, hence the caller reduces over ranks.
  bool Mesh::has_periodic_position_dofs() const
  {
    unsigned nnod = this->nnode();
    for (unsigned int i = 0; i < nnod; i++)
    {
      oomph::Node *n = this->node_pt(i);
      if (!n->is_a_copy()) continue;
      oomph::Data *pos = static_cast<pyoomph::Node *>(n)->variable_position_pt();
      for (unsigned int j = 0; j < pos->nvalue(); j++)
      {
        if (pos->eqn_number(j) >= 0) return true;
      }
    }
    return false;
  }

  // List the names of the named integral expressions defined in this mesh's JIT-compiled element code
  // (looked up via the first element, since all elements of a mesh share the same code).
  // Taken from the mesh's own jitcode, NOT from element 0. The list must be the same on every rank:
  // each name costs one MPI_Allreduce in evaluate_integral_function, and the output loop drives that
  // reduction once per name. Reading it off element 0 meant a rank whose local part of an interface
  // mesh is empty answered with an empty list and performed none of those reductions, while the ranks
  // that did hold elements performed all of them -- so the two fell out of step inside Problem.output()
  // and deadlocked, one rank still reducing observables and the other already in save_state's alltoall
  // (nacl_capillary_evaporation.py under --distribute, found by the tutorial harness). The guard in
  // evaluate_integral_function ("Can't skip out here, since it might run into an MPI call later") was
  // defeated one level up: the loop it protects never ran at all.
  std::vector<std::string> Mesh::list_integral_functions()
  {
    if (!this->jitcode)
      return std::vector<std::string>();
    return this->jitcode->get_code_gen()->get_integral_expressions();
  }

  // List the names of the local (per-point, non-integrated) expressions defined in this mesh's
  // JIT-compiled element code.
  std::vector<std::string> Mesh::list_local_expressions()
  {
    // Same source as list_integral_functions above, and for the same reason: what a mesh DECLARES
    // does not depend on how many of its elements this rank happens to hold.
    if (!this->jitcode)
      return std::vector<std::string>();
    return this->jitcode->get_code_gen()->get_local_expressions();
  }

  // Refine a local-coordinate guess s for the extremum of the local expression `index` within element
  // be, by Newton iteration on the gradient of the (JIT-evaluated) expression: builds the gradient and
  // Hessian by central finite differences and solves for the Newton step; falls back to leaving s
  // unchanged for a step if the Hessian solve fails (e.g. singular/indefinite Hessian). Used to polish
  // the coarse maximum/minimum found by evaluate_extremum's initial per-element/per-node scan.
  double improve_extremum_by_newton(BulkElementBase *be, unsigned index, oomph::Vector<double> &s)
  {
    double val=be->eval_extremum_expression_at_s(index,s); //Update value
    if (!be->dim()) return val; // Cannot optimize a point
    oomph::Vector<double> grad(be->dim());
    oomph::Vector<double> spert(s.size());
    oomph::DenseDoubleMatrix hess(be->dim(), be->dim());
    unsigned maxiter = 10;
    double eps=1e-8;
    for (unsigned int it = 0; it < maxiter; it++)
    {
      
      for (unsigned int i =0;i<s.size();i++)  spert[i]=s[i];
      for (unsigned int i=0;i<s.size();i++)
      {        
        spert[i]=s[i]+eps;
        double valpert=be->eval_extremum_expression_at_s(index,spert);
        spert[i]=s[i]-eps;
        double valpertm=be->eval_extremum_expression_at_s(index,spert);
        grad[i]=(valpert-valpertm)/(2*eps);
        spert[i]=s[i];
        hess(i,i)=(valpert-2*val+valpertm)/(eps*eps);           
        for (unsigned int j=i+1;j<s.size();j++)
        {          
            spert[i]+=eps;
            spert[j]+=eps;
            double fpp=be->eval_extremum_expression_at_s(index,spert);
            spert[j]=s[j]-eps;
            double fpm=be->eval_extremum_expression_at_s(index,spert);
            spert[i]=s[i]-eps;
            double fmm=be->eval_extremum_expression_at_s(index,spert);
            spert[j]=s[j]+eps;
            double fmp=be->eval_extremum_expression_at_s(index,spert);
            spert[i]=s[i];
            spert[j]=s[j];            
            hess(i,j)=hess(j,i)=1.0/(4*eps*eps)*(fpp-fpm-fmp+fmm);                   
        }
      }
      try
      {
        hess.solve(grad);
      }        
      catch (oomph::OomphLibError& error)
      {        
        error.disable_error_message();
#ifdef PARANOID
      oomph::oomph_info << "Error in linear solve for improving extremum!" << std::endl;                   
#endif
      }
    // Add the correction to the local coordinates
      std::vector<double> old_s(s.size());
      for (unsigned i = 0; i < s.size(); i++)
      {
        //std::cout << "  CHANGING s" << i << "from "  << s[i] << " by  " << grad[i] << std::endl;
        s[i] -= grad[i];
      }
      if (!be->local_coord_is_valid(s))
      {
        //std::cout << " PUSHING  S BACK" << std::endl;
        be->move_local_coord_back_into_element(s);
      }
              
      //std::cout << "CHANGED VALUE FROM " << val << " TO " ;
      val=be->eval_extremum_expression_at_s(index,s); //Update value
      //std::cout << val << std::endl;
    }
    return val;
  }
  

  // Find the extremum (sign=+1: maximum, sign=-1: minimum) of the named local expression over the
  // whole mesh: coarse search by sampling every element at its integration points and its nodes,
  // keeping the largest sign*value seen (extreme_element/extreme_local_coords track where), then
  // polish the best candidate with a local Newton refinement (improve_extremum_by_newton) - keeping
  // the improved value only if it is not worse than the coarse one. If flags bit 0 is set, the result
  // is multiplied by the expression's declared physical unit/scale factor (dimensional output).
  GiNaC::ex Mesh::evaluate_extremum(std::string name,int sign,BulkElementBase *& extreme_element,oomph::Vector<double> &extreme_local_coords,unsigned flags)
  {
    unsigned nelement = this->nelement();
    if (!nelement)
    {
      extreme_element=NULL;
      return 0;
    }
    int index = dynamic_cast<BulkElementBase *>(this->element_pt(0))->get_jit_code()->get_extremum_function_index(name);
    if (index < 0) throw_runtime_error("Extremum function " + name + " not defined on this mesh");
    // Get some reference to start with
    extreme_element=dynamic_cast<BulkElementBase *>(this->element_pt(0));
    extreme_local_coords.resize(extreme_element->dim());
    extreme_element->local_coordinate_of_node(0,extreme_local_coords);
    double extreme_value = sign*extreme_element->eval_extremum_expression_at_s(index,extreme_local_coords);
    
    // Go for a Gauss-Legendre sampling (not sure whether it is the best idea)
    for (unsigned int ne = 0; ne < nelement; ne++)
    {
      //std::cout << "ITERATING " << ne << " OF " << nelement  << std::endl << std::flush;
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      unsigned nintpt = be->integral_pt()->nweight();
      for (unsigned int ipt = 0; ipt < nintpt; ipt++)
      {
        
        oomph::Vector<double> s(be->dim());
        for (unsigned int i = 0; i < be->dim(); i++)
        {
          s[i] = be->integral_pt()->knot(ipt, i);
        }
        double val = sign*be->eval_extremum_expression_at_s(index,s);
        if (val > extreme_value)
        {
          extreme_value = val;
          extreme_element=be;
          extreme_local_coords=s;
        }
      }
      // And also sample the nodes directly
      for (unsigned int in = 0; in < be->nnode(); in++)
      {
        oomph::Vector<double> s;
        be->local_coordinate_of_node(in,s);
        double val = sign*be->eval_extremum_expression_at_s(index,s);
        if (val > extreme_value)
        {
          extreme_value = val;
          extreme_element=be;
          extreme_local_coords=s;
        }
      }
    }

    extreme_value *= sign;
    
    // TODO: Improve the extremum by a Newton or gradient descent or something. Mind leaving the element and mind the boundary
    //std::cout << "ENTERING IMPROVEMENT  " << extreme_local_coords.size() << std::endl;
    double improved=improve_extremum_by_newton(extreme_element,index,extreme_local_coords);
    if (sign*improved<sign*extreme_value)
    {
      //std::cout << "IMPROVEMENT FAILED " << improved << "  " << extreme_value << std::endl;
    }
    else
    {
      //std::cout << "IMPROVEMENT SUCCEEDED " << improved << "  " << extreme_value << std::endl;
      extreme_value=improved;
    }
    

    
    if (flags & 1)
    {
      GiNaC::ex factor_and_unit = dynamic_cast<BulkElementBase *>(this->element_pt(0))->get_jit_code()->get_code_gen()->get_extremum_expression_unit_factor(name);
      return factor_and_unit*extreme_value;
      
    }
    else
    {
      return extreme_value;
    }
    
    
  }

  GiNaC::ex Mesh::evaluate_integral_function(std::string name)
  {
    unsigned nelement = this->nelement();
    // The index comes from the mesh's own code, not from element 0: this function must run on EVERY
    // rank, including one whose local part of the mesh is empty, because of the MPI_Allreduce below.
    // The line this replaces read
    //     if (!nelement) index=0; //Can't skip out here, since it might run into an MPI call later
    //      index= dynamic_cast<BulkElementBase *>(this->element_pt(0))->...
    // with no braces and no else, so the element_pt(0) dereference happened even when nelement==0 and
    // an empty rank segfaulted instead of taking the branch that was written for it. Unreachable until
    // list_integral_functions() stopped answering with an empty list on such a rank, which is what let
    // it live.
    int index = this->jitcode ? this->jitcode->get_integral_function_index(name) : -1;
    if (index < 0)
      throw_runtime_error("Integral function " + name + " not defined on this mesh");
    double res = 0.0;
    bool distributed = this->is_mesh_distributed();
    for (unsigned int ne = 0; ne < nelement; ne++)
    {
#ifdef OOMPH_HAS_MPI
      if (this->element_pt(ne)->is_halo())
        continue;
#endif
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      res += be->eval_integral_expression(index);
    }
#ifdef OOMPH_HAS_MPI
    if (distributed)
    {
      double sum = 0;
      MPI_Allreduce(&res, &sum, 1, MPI_DOUBLE, MPI_SUM, this->communicator_pt()->mpi_comm());
      res = sum;
    }
#endif
    
    GiNaC::ex factor_and_unit = this->jitcode->get_code_gen()->get_integral_expression_unit_factor(name);
    //GiNaC::ex factor_and_unit = dynamic_cast<BulkElementBase *>(this->element_pt(0))->get_jit_code()->get_code_gen()->get_integral_expression_unit_factor(name);
    return factor_and_unit * res;
  }

  void Mesh::ensure_external_data()
  {
    unsigned nelement = this->nelement();
    for (unsigned int ne = 0; ne < nelement; ne++)
    {
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      be->ensure_external_data();
    }
  }

  // (Re)build the interface mesh imesh from this bulk mesh's boundary/internal facets, wrapping each
  // relevant bulk element face in a FaceElement created from the JIT-compiled interface code jitcode.
  // intername is either a real boundary name (interface attached to that boundary) or the sentinel
  // "_internal_facets_" (interface elements attached to internal facets between bulk elements, e.g.
  // for DG jump terms - obtained via fill_internal_facet_buffers). All old elements/nodes of imesh are
  // discarded first. If the interface code defines a local expression called "__interface_constraint",
  // it is evaluated at the element midpoint and elements are skipped unless the constraint is positive
  // (used to build interfaces only where some user-defined condition holds, e.g. contact regions).
  // For internal facets, a matching "opposite" FaceElement is generated on the far side of each facet
  // (reusing already-built opposite elements shared by several smaller facets, via
  // opposite_already_at_index) and linked via set_opposite_interface_element, so the interface element
  // can access fields from both sides of the facet. Finally rebuild/boundary information on imesh is refreshed.
  void Mesh::generate_interface_elements(std::string intername, Mesh *imesh, DynamicJITCode *interface_jitcode)
  {
    unsigned bind, nbe;
    bool internal_facets;
    if (intername == "_internal_facets_")
    {
      internal_facets = true;
    }
    else
    {
      bind = this->get_boundary_index(intername);
      internal_facets = false;
      nbe = this->nboundary_element(bind);
    }

    BulkElementBase::JITCodeScope __jit_scope1(interface_jitcode);
    dynamic_cast<InterfaceMesh *>(imesh)->set_rebuild_information(this, intername, interface_jitcode);

    unsigned n_element = imesh->nelement();
    for (unsigned e = 0; e < n_element; e++)
    {
      delete imesh->element_pt(e);
    }
    imesh->flush_element_and_node_storage(); //TODO: This keeps the nodes alive
    for (unsigned i = 0; i < dynamic_cast<InterfaceMesh *>(imesh)->opposite_interior_facets.size(); i++)
      delete dynamic_cast<InterfaceMesh *>(imesh)->opposite_interior_facets[i];
    dynamic_cast<InterfaceMesh *>(imesh)->opposite_interior_facets.clear();

    int restriction_index = -1;
    for (unsigned int i = 0; i < interface_jitcode->get_func_table()->numlocal_expressions; i++)
    {
      if (std::string(interface_jitcode->get_func_table()->local_expressions_names[i]) == "__interface_constraint")
      {
        restriction_index = i;
        break;
      }
    }

    std::vector<BulkElementBase *> internal_elements, opposite_elements;
    std::vector<int> internal_face_dir, opposite_face_dir, opposite_already_at_index;
    if (internal_facets)
    {
      this->fill_internal_facet_buffers(internal_elements, internal_face_dir, opposite_elements, opposite_face_dir, opposite_already_at_index);
      nbe = internal_elements.size();
    }

    auto gen_face_elem = [interface_jitcode,internal_facets](BulkElementBase *be, int fi)->oomph::FaceElement *
    {
      oomph::FaceElement *fe = be->construct_face_element(interface_jitcode,fi);      
      if (interface_jitcode->get_func_table()->integration_order)
      {
        dynamic_cast<BulkElementBase *>(fe)->set_integration_order(interface_jitcode->get_func_table()->integration_order);
      }

      if (!internal_facets)
      {
        for (unsigned int in=0;in<fe->nnode();in++)
        {
          oomph::Node *n = fe->node_pt(in);
          if (!dynamic_cast<oomph::BoundaryNodeBase*>(n)) 
          {
            std::ostringstream oss;
            oss  << "Node " << " at index " << in << " ptr: " << n << " in interface element " << fe << " is not a boundary node. Bulk element was " << be << " of type index " << be->get_meshio_type_index() << " and face index was " << fi << std::endl << "Interface nodes are located at:" << std::endl;
            for (unsigned int in2=0;in2<fe->nnode();in2++)
            {
              oomph::Node *n2 = fe->node_pt(in2);
              oss << "  Node " << in2 << " ptr: " << n2 << " at ";
              for (unsigned int iv=0;iv<n2->ndim();iv++)
              {
                oss << n2->x(iv) << (iv+1 < n2->ndim()  ? ", " : "");
              }
              oss << " is boundary node: " << dynamic_cast<oomph::BoundaryNodeBase*>(n2) << std::endl;
            }
            oss << "Boundary is " << interface_jitcode->get_file_name() << std::endl;
            throw_runtime_error(oss.str());
            delete fe;
            return NULL; // Do not create such elements...
          }
        }
      }

      //dynamic_cast<BulkElementBase *>(fe)->fill_element_info(true); // This makes somehow problems with adaptivity

      return fe;
    };

    std::vector<oomph::FaceElement *> generated_opposite_face_elems;

    for (unsigned int ei = 0; ei < nbe; ei++)
    {
      BulkElementBase *be;
      int fi;
      if (internal_facets)
      {
        be = internal_elements[ei];
        fi = internal_face_dir[ei];
      }
      else
      {
        be = dynamic_cast<BulkElementBase *>(this->boundary_element_pt(bind, ei));
        fi = this->face_index_at_boundary(bind, ei);
      }
      oomph::FaceElement *fe = gen_face_elem(be, fi);
      if (!fe) continue;

      if (restriction_index >= 0)
      {
        //std::cout << "RESTRALL " << dynamic_cast<BulkElementBase *>(fe)->get_eleminfo()->alloced << std::endl;
        if (!be->get_eleminfo()->alloced) 
        {
          be->fill_element_info(true);
        }
        if (be->get_eleminfo()->alloced)
        {
          if (!dynamic_cast<BulkElementBase *>(fe)->get_eleminfo()->alloced) 
          {
            dynamic_cast<BulkElementBase *>(fe)->fill_element_info(true);
          }
          //std::cout << "RESTR " << dynamic_cast<BulkElementBase *>(fe)->get_eleminfo()->bulk_eleminfo << " ELEMINFO " << be->get_eleminfo() << " NODAL COORDS " << be->get_eleminfo()->nodal_coords << std::endl;
          double restriction = dynamic_cast<BulkElementBase *>(fe)->eval_local_expression_at_midpoint(restriction_index);
          if (restriction <= 0)
          {
            delete fe;
            continue;
          }
        }
      }

      if (!internal_facets)
      {
        fe->set_boundary_number_in_bulk_mesh(bind);
      }
      else
      {
        oomph::FaceElement *ofe;
        if (opposite_already_at_index[ei] >= 0)
        {
          ofe = generated_opposite_face_elems[opposite_already_at_index[ei]]; // Reuse the opposite face elements if multiple smaller elements share this one
        }
        else
        {
          ofe = gen_face_elem(opposite_elements[ei], opposite_face_dir[ei]);
          dynamic_cast<InterfaceElementBase *>(ofe)->set_as_internal_facet_opposite_dummy();
          // opposite_interior_facets owns and later deletes these; only register a
          // NEWLY created opposite element. A reused ofe (many small elements sharing
          // one large opposite face, as arises on a 2:1 non-conforming interior facet
          // after tree-based refinement) is already registered -- pushing it again put
          // a duplicate pointer in the delete list and double-freed it in
          // InterfaceMesh::~InterfaceMesh.
          dynamic_cast<InterfaceMesh *>(imesh)->opposite_interior_facets.push_back(ofe);
        }
        generated_opposite_face_elems.push_back(ofe);
        dynamic_cast<InterfaceElementBase *>(fe)->set_opposite_interface_element(dynamic_cast<BulkElementBase *>(ofe),std::vector<double>());
      }

      imesh->add_element_pt(fe);
    }
    dynamic_cast<InterfaceMesh *>(imesh)->set_rebuild_information(this, intername, interface_jitcode);
    dynamic_cast<InterfaceMesh *>(imesh)->setup_boundary_information(this);
  }

  // Build a map from field name to its finite-element space (e.g. "C2", "C1", "DL", "D0"), by
  // inspecting the JIT-compiled code's function table of this mesh's first element. Discontinuous
  // (DL/D0) fields are always taken from this mesh directly; continuous/DG fields are collected by
  // walking up through bulk meshes for InterfaceMesh objects (prefixing the resulting space name with
  // "../" once per bulk-mesh level, since interface fields are actually defined on the bulk domain).
  // If the code has moving nodes, also reports synthetic "mesh_x"/"mesh_y"/"mesh_z" pseudo-fields for
  // the mesh deformation, in the dominant nodal space.
  std::map<std::string, std::string> Mesh::get_field_information() // first: names, second: list of spaces (C2,C1,DL,D0), but also (../C2 etc for elements defined on bulk domains)
  {
    if (!this->nelement())
      return std::map<std::string, std::string>();
    auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    auto *ft = el->get_jit_code()->get_func_table();
    // auto *ci = el->get_jit_code();

    std::map<std::string, std::string> res;
    for (unsigned int i = 0; i < ft->info_DL.numfields; i++)
    {
      res[ft->info_DL.fieldnames[i]] = "DL";
    }
    for (unsigned int i = 0; i < ft->info_D0.numfields; i++)
    {
      res[ft->info_D0.fieldnames[i]] = "D0";
    }

    Mesh *current = this;
    std::string prefix = "";
    while (current)
    {
      auto *cel = dynamic_cast<BulkElementBase *>(current->element_pt(0));
      auto *cft = cel->get_jit_code()->get_func_table();
      if (!dynamic_cast<InterfaceMesh *>(current))
      {
        for (unsigned int si = 0; si < cft->num_present_continuous_spaces; si++)
        {
          auto * space_info=cft->present_continuous_spaces[si];
          for (unsigned int i = 0; i < space_info->numfields_basebulk; i++)
          {
            res[space_info->fieldnames[i]] = prefix + std::string(space_info->space_name);
          }
        }


        for (unsigned int si=0;si<cft->num_present_dg_spaces;si++)
        {
          auto * space_info=cft->present_dg_spaces[si];
          for (unsigned int i = 0; i < space_info->numfields_basebulk; i++)
          {
            res[space_info->fieldnames[i]] = prefix + std::string(space_info->space_name);
          }
        }
        

        if (cft->moving_nodes)
        {
          for (unsigned int i = 0; i < cel->nodal_dimension(); i++)
          {
            std::vector<std::string> suffix = {"x", "y", "z"};
            res["mesh_" + suffix[i]] = prefix + std::string(cft->dominant_space);
          }
        }
        current = NULL;
      }
      else
      {
        for (unsigned int si = 0; si < cft->num_present_continuous_spaces; si++)
        {
          auto * space_info=cft->present_continuous_spaces[si];
          for (unsigned int i = space_info->numfields_bulk; i < space_info->numfields; i++)
          {
            res[space_info->fieldnames[i]] = prefix + std::string(space_info->space_name);
          }
        }
        

        for (unsigned int si=0;si<cft->num_present_dg_spaces;si++)
        {
          auto * space_info=cft->present_dg_spaces[si];
          for (unsigned int i = space_info->numfields_bulk; i < space_info->numfields; i++)
          {
            res[space_info->fieldnames[i]] = prefix + std::string(space_info->space_name);
          }
        }


        current = dynamic_cast<InterfaceMesh *>(current)->get_bulk_mesh();
        prefix = "../" + prefix;
      }
    }

    return res;
  }

  // Pin every dof of this mesh's fields (nodal position, continuous/DG/DL/D0 values), optionally
  // restricted by name: mustpin(name) is true when (only_dofs is empty or name is in only_dofs) and
  // name is not in ignore_dofs. First resolves the requested field names to concrete index sets per
  // storage kind (posindices for nodal position/mesh-motion dofs, valindices for base-bulk continuous
  // fields, add_indices for interface-only continuous fields via interface_dof_indices, DGindices per
  // DG space, DLindices/D0indices for internal DL/D0 data), then loops over all elements/nodes and
  // pins the corresponding Data. ignore_continuous_at_interfaces lists boundary indices at which
  // continuous (valindices) dofs must be left unpinned even if otherwise selected - used to keep
  // interface-coupling dofs free.
  void Mesh::pin_all_my_dofs(std::set<std::string> only_dofs, std::set<std::string> ignore_dofs, std::set<unsigned> ignore_continuous_at_interfaces)
  {
    // throw_runtime_error("Implement");
    if (!this->nelement())
      return;
    auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    auto *ft = el->get_jit_code()->get_func_table();
    auto mustpin = [&](std::string name)
    {
      if (only_dofs.empty())
      {
        return !ignore_dofs.count(name);
      }
      else
      {
        return only_dofs.count(name) && (!ignore_dofs.count(name));
      }
    };

    std::set<unsigned> posindices;
    std::vector<std::string> dir_suffix = {"x", "y", "z"};
    for (unsigned int i = 0; i < el->nodal_dimension(); i++)
    {
      if (mustpin("mesh_" + dir_suffix[i]))
        posindices.insert(i);
    }
    std::set<unsigned> valindices;
    std::set<unsigned> add_indices;
    for (unsigned int si = 0; si < ft->num_present_continuous_spaces; si++)
    {
      auto * space_info=ft->present_continuous_spaces[si];
      for (unsigned int i = 0; i < space_info->numfields_basebulk; i++)
      {
        if (mustpin(space_info->fieldnames[i]))
          valindices.insert(i + space_info->buffer_offset_basebulk);
      }
      for (unsigned int i = space_info->numfields_basebulk; i < space_info->numfields; i++)
      {
        if (mustpin(space_info->fieldnames[i]))
          add_indices.insert(space_info->interface_dof_indices[i - space_info->numfields_basebulk]);
      }
    }
    
    

    std::map<unsigned, std::set<unsigned>> DGindices;
    for (unsigned int si=0;si<ft->num_present_dg_spaces;si++)
    {
      auto * space_info=ft->present_dg_spaces[si];
      std::set<unsigned> & DGindices_for_space=DGindices[space_info->space_index];
      for (unsigned int i = 0; i < space_info->numfields; i++)
      {
        if (mustpin(space_info->fieldnames[i]))
          DGindices_for_space.insert(i);
      }
    }


    std::set<unsigned> DLindices;
    for (unsigned int i = 0; i < ft->info_DL.numfields; i++) // BUGFIX: loop previously started at numfields (i.e. never ran), so DL fields were never collected/pinned
    {
      if (mustpin(ft->info_DL.fieldnames[i]))
        DLindices.insert(i);
    }
    std::set<unsigned> D0indices;
    for (unsigned int i = 0; i < ft->info_D0.numfields; i++)
    {
      if (mustpin(ft->info_D0.fieldnames[i]))
      {
        D0indices.insert(i);
      }
    }

    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      // Conti fields
      for (unsigned int in = 0; in < el->nnode(); in++)
      {
        pyoomph::Node *n = static_cast<pyoomph::Node *>(el->node_pt(in));
        for (unsigned ind : posindices)
          n->variable_position_pt()->pin(ind);
        for (unsigned ind : valindices)
        {
          bool must_pin_me = true;
          for (auto b : ignore_continuous_at_interfaces)
          {
            if (n->is_on_boundary(b))
            {
              must_pin_me = false;
              break;
            }
          }
          if (must_pin_me)
            n->pin(ind);
        }
        for (unsigned ind : add_indices)
        {
          bool must_pin_me = true;
          for (auto b : ignore_continuous_at_interfaces)
          {
            if (n->is_on_boundary(b))
            {
              must_pin_me = false;
              break;
            }
          }
          if (!must_pin_me)
            continue;
          int find = n->additional_value_index(ind);
          if (find < 0)
            throw_runtime_error("Missing additional entry in this node");
          n->pin(find);
        }
      }

      const std::vector<std::vector<unsigned>> & space_to_element_nodes=el->get_nodal_space_index_to_element_index_map();

      for (auto & [space_index, indices] : DGindices)
      {
        for (unsigned ind : indices)
        {
          oomph::Data *dgdata = el->get_DG_nodal_data(space_index,ind);
          for (unsigned ni = 0; ni < el->get_eleminfo()->nnode_of_space[space_index]; ni++)
          {
            bool must_pin_me = true;
            oomph::Node *n = el->node_pt(space_to_element_nodes[space_index][ni]);
            for (auto b : ignore_continuous_at_interfaces)
            {
              if (n->is_on_boundary(b))
              {
                must_pin_me = false;
                break;
              }
            }
            if (!must_pin_me)
              continue;
            dgdata->pin(el->get_DG_node_index(space_index, ind, ni));
          }
        }
      }
      

      for (unsigned ind : D0indices)
      {
        el->internal_data_pt(ind + ft->info_D0.internal_offset_new)->pin(0);
      }
      for (unsigned ind : DLindices)
      {
        for (unsigned v = 0; v < el->internal_data_pt(ind + ft->info_DL.internal_offset_new)->nvalue(); v++)
          el->internal_data_pt(ind + ft->info_DL.internal_offset_new)->pin(v);
      }
    }
  }

  // Not yet implemented on the base Mesh class (always throws); presumably meant to classify each dof
  // by type into typarr, analogous to describe_global_dofs.
  void Mesh::fill_dof_types(int *)
  {
    throw_runtime_error("Implement");
  }

  // Build a map from node pointer to its index in this mesh's Node_pt array.
  void Mesh::fill_node_map(std::map<oomph::Node *, unsigned> &nodemap)
  {
    for (unsigned int i = 0; i < this->nnode(); i++)
    {
      nodemap[this->node_pt(i)] = i;
    }
  }

  // Inverse of fill_node_map: returns nodes indexed in the same order fill_node_map would assign. If
  // discontinuous is set, returns one entry per element-local node (with duplicates for shared nodes,
  // matching count_nnode(true)'s per-element numbering) instead of the mesh's unique node list.
  std::vector<oomph::Node *> Mesh::fill_reversed_node_map(bool discontinuous)
  {
    std::vector<oomph::Node *> result;
    result.reserve(this->nnode());
    if (discontinuous)
    {
      for (unsigned int ei = 0; ei < this->nelement(); ei++)
      {
        oomph::FiniteElement *el = dynamic_cast<oomph::FiniteElement *>(this->element_pt(ei));
        for (unsigned int en = 0; en < el->nnode(); en++)
        {
          result.push_back(el->node_pt(en));
        }
      }
    }
    else
    {
      for (unsigned int i = 0; i < this->nnode(); i++)
      {
        result.push_back(this->node_pt(i));
      }
    }
    return result;
  }

  // Look up (or, if not yet present, create) the local index assigned to the named interface-only dof
  // on this mesh; indices are assigned sequentially in first-seen order.
  unsigned Mesh::resolve_interface_dof_id(std::string n)
  {
    if (!interface_dof_ids.count(n))
    {
      interface_dof_ids[n] = interface_dof_ids.size();
    }
    return interface_dof_ids[n];
  }

  // Like resolve_interface_dof_id, but purely a lookup: returns -1 if n has not been registered yet.
  int Mesh::has_interface_dof_id(std::string n)
  {
    if (!interface_dof_ids.count(n))
    {
      return -1;
    }
    return interface_dof_ids[n];
  }

  // Bind this mesh to its owning Problem and JIT-compiled element code. On first binding (when
  // dirichlet_active is still empty), initializes the per-dof Dirichlet-active flags from the code's
  // default Dirichlet_set (which fields are Dirichlet-constrained by default in the generated code).
  void Mesh::_set_problem(Problem *p, DynamicJITCode *code)
  {
    problem = p;
    #ifdef OOMPH_HAS_MPI
    //This only for distributed meshes
    /*if (p->is_distributed())
    {
      this->set_communicator_pt(p->communicator_pt());
    }*/
    #endif
    jitcode = code;
    if (code && dirichlet_active.empty())
    {
      dirichlet_active.resize(code->get_func_table()->Dirichlet_set_size, false);
      for (unsigned int i = 0; i < code->get_func_table()->Dirichlet_set_size; i++)
      {
        //    std::cout << "SETTING " << code->get_file_name() << " INDEX " << i << " to "  << (code->get_func_table()->Dirichlet_set[i] ? "true" : "false") << std::endl;
        dirichlet_active[i] = code->get_func_table()->Dirichlet_set[i];
      }
    }
  }

  // Currently unimplemented (always throws); the commented-out code below sketches the intended
  // approach: locate each zeta coordinate in the mesh with a MeshPointLocator and
  // evaluate/interpolate all fields there, optionally applying output_scales, marking entries whose
  // zeta could not be located in masked_lines.
  std::vector<std::vector<double>> Mesh::get_values_at_zetas(const std::vector<std::vector<double>> &, std::vector<bool> &, bool)
  {
    throw_runtime_error("Implement");
    /*
    auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    auto *ft = el->get_jit_code()->get_func_table();
    unsigned numfields = el->nodal_dimension() + ft->numfields_C2TB + ft->numfields_C2 + ft->numfields_C1TB + ft->numfields_C1 + ft->info_DL.numfields + ft->info_D0.numfields;
    std::vector<std::vector<double>> result(zetas.size(), std::vector<double>(numfields, 0.0));

    double spatial_scale = (with_scales && output_scales.count("spatial") ? output_scales["spatial"] : 1.0);
    std::vector<double> scales(numfields, 1.0);
    if (with_scales)
    {
      for (auto &fi : el->get_jit_code()->get_nodal_field_indices())
      {
        scales[fi.second] = (output_scales.count(fi.first) ? output_scales[fi.first] : 1.0);
      }
      for (auto &fi : el->get_jit_code()->get_elemental_field_indices())
      {
        scales[ft->numfields_C2TB + ft->numfields_C2 + ft->numfields_C1TB + ft->numfields_C1 + fi.second] = (output_scales.count(fi.first) ? output_scales[fi.first] : 1.0);
      }
    }

    masked_lines.resize(zetas.size(), false);
    LocatorSetup lsetup;
    lsetup.space = LocatorSpace::Lagrangian;
    MeshPointLocator locator(this, lsetup);
    for (unsigned int zi = 0; zi < zetas.size(); zi++)
    {
      oomph::Vector<double> zet(zetas[zi].size());
      for (unsigned int j = 0; j < zetas[zi].size(); j++)
      {
        zet[j] = zetas[zi][j];
      }
      zet.resize(el->dim(), 0.0);

      oomph::GeomObject *res_go = NULL;
      oomph::Vector<double> s(el->dim(), 1.0 / 3.0);
      // locator.locate_batch(...) over the whole zetas list, resolved per entry
      BulkElementBase *srcelem = dynamic_cast<BulkElementBase *>(res_go);
      if (!srcelem)
        masked_lines[zi] = true;
      else
      {
        masked_lines[zi] = false;
        std::vector<double> C2, C1, DL, D0;
        oomph::Vector<double> xpos(el->nodal_dimension(), 0.0);
        srcelem->interpolated_x(0, s, xpos);
        srcelem->get_interpolated_fields_C2(s, C2, 0);
        srcelem->get_interpolated_fields_C1(s, C1, 0);
        srcelem->get_interpolated_fields_DL(s, DL, 0);
        srcelem->get_interpolated_fields_D0(s, D0, 0);
        //    result[zi].resize(xpos.size()+C2.size()+C1.size());
        for (unsigned int j = 0; j < xpos.size(); j++)
          result[zi][j] = spatial_scale * xpos[j];
        for (unsigned int j = 0; j < C2.size(); j++)
          result[zi][xpos.size() + j] = scales[j] * C2[j];
        for (unsigned int j = 0; j < C1.size(); j++)
          result[zi][xpos.size() + C2.size() + j] = scales[j + C2.size()] * C1[j];
        for (unsigned int j = 0; j < DL.size(); j++)
          result[zi][xpos.size() + C2.size() + C1.size() + j] = scales[j + C2.size() + C1.size()] * DL[j];
        for (unsigned int j = 0; j < D0.size(); j++)
          result[zi][xpos.size() + C2.size() + C1.size() + DL.size() + j] = scales[j + C2.size() + C1.size() + DL.size()] * D0[j];
      }
    }

    return result;
    */
  }

  // Evaluate the local expression `index` at every node of the mesh. In continuous (non-discontinuous)
  // mode, a node shared by several elements gets the average of the per-element evaluations at that
  // node (accumulated in res/denom and divided at the end); in discontinuous mode, one value per
  // element-local node occurrence is kept instead (no averaging), matching count_nnode(true)'s
  // ordering. The result is scaled by output_scales[exprname] unless nondimensional is requested.
  std::vector<double> Mesh::evaluate_local_expression_at_nodes(unsigned index, bool nondimensional, bool discontinuous)
  {
    std::map<oomph::Node *, unsigned> nodemap;
    this->fill_node_map(nodemap);
    std::vector<double> res(nodemap.size(), 0.0);
    std::vector<double> denom(nodemap.size(), 0.0);

    unsigned cnt = 0;
    for (unsigned int ne = 0; ne < this->nelement(); ne++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      for (unsigned int nn = 0; nn < e->nnode(); nn++)
      {
        double add = e->eval_local_expression_at_node(index, nn);
        // if (denom[nindex]>0.2)  std::cout << " REEVAL EXPR. NEW " << add << "  OLD " << res[nindex]/denom[nindex] << " based on " << denom[nindex]  << std::endl;
        if (discontinuous)
        {
          if (cnt >= res.size())
          {
            res.push_back(add);
          }
          else
          {
            res[cnt] = add;
          }
          cnt++;
        }
        else
        {
          unsigned nindex = nodemap[e->node_pt(nn)];
          res[nindex] += add;
          denom[nindex] += 1.0;
        }
      }
    }
    // normalize
    std::string exprname = this->list_local_expressions()[index];
    double scale = (output_scales.count(exprname) && (!nondimensional) ? output_scales[exprname] : 1.0);

    if (discontinuous)
    {
      for (unsigned int ni = 0; ni < res.size(); ni++)
      {
        res[ni] *= scale;
      }
    }
    else
    {
      for (unsigned int ni = 0; ni < nodemap.size(); ni++)
      {
        if (denom[ni] > 0)
          res[ni] *= scale / denom[ni];
      }
    }
    return res;
  }

  // See the declaration for why the positions matter as much as the values here.
  void Mesh::interpolate_hanging_values()
  {
    for (unsigned int i = 0; i < this->nelement(); i++)
    {
      if (BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(i)))
        be->interpolate_hang_values();
    }
  }

  // Export the entire mesh into flat, pre-allocated buffers suitable for wrapping as numpy arrays
  // (used by the Python output/plotting layer). All buffers must already be sized according to a
  // prior call to get_num_numpy_elemental_indices()/count_nnode(discontinuous) etc.
  //  - xbuffer: one row of length contstride per node (or, if discontinuous, per element-local node
  //    occurrence, following fill_reversed_node_map's ordering), containing, in order: nodal Eulerian
  //    position, Lagrangian position, base-bulk continuous field values, DG field values, additional
  //    interface-only continuous field values, and (for meshes with a well-defined normal, e.g.
  //    codim-1 interfaces) the unit normal - all at time-history index history_index and scaled by
  //    output_scales unless nondimensional is set.
  //  - eleminds/elemtypes: per-element (or, if tesselate_tri, per sub-triangle) connectivity into
  //    xbuffer's rows and a type code describing the element's shape, for plotting libraries that need
  //    an explicit topology (e.g. matplotlib/VTK-style triangulated meshes).
  //  - D0_data/DL_data: separately, the internal (not nodal) D0/DL field values, one row per element.
  // DG fields and interface normals are not stored per-node in the underlying data structures, so
  // (unless discontinuous, which keeps one value per element already) they are accumulated by summing
  // each element's contribution at a shared node and dividing by the number of contributing elements
  // (dg_denom) - i.e. an arithmetic average across elements meeting at that node, purely for display
  // purposes (this is not a variational/consistent nodal projection).
  void Mesh::to_numpy(double *xbuffer, int *eleminds, unsigned elemstride, int *elemtypes, bool tesselate_tri, bool nondimensional, double *D0_data, double *DL_data, unsigned history_index, bool discontinuous)
  {
    // unsigned nnode=this->count_nnode();
    pyoomph::Node *node0 = this->get_some_node();
    unsigned nodal_dim = node0->ndim();
    BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    unsigned nlagrangian = node0->nlagrangian();
    unsigned nelement = this->nelement();
    auto *ft = be->get_jit_code()->get_func_table();
    for (unsigned int i = 0; i < nelement; i++)
    {
      dynamic_cast<BulkElementBase *>(this->element_pt(i))->interpolate_hang_values();
    }
    // pyoomph::DynamicJITCode * ci=be->get_jit_code();
    unsigned ncontfields = be->ncont_interpolated_values();
    unsigned nDGfields = (be ? be->num_DG_fields(false) : 0);
    unsigned nDGfields_basebulk = (be ? be->num_DG_fields(true) : 0);

    //    std::cout << "MESHOUT " << nDGfields << "  " << nDGfields_basebulk << "   " << naddD1 << "  " << naddD2 << "  " << naddD2TB << "   consistenccy "  << nDGfields-(nDGfields_basebulk+naddD1+naddD2+naddD2TB) << std::endl;

    unsigned nnormal = 0;
        
    if (be->nodal_dimension() == be->dim() + 1 || dynamic_cast<InterfaceMesh *>(this)) // TODO: Also >= ? But what is e.g. the normal of a curved line element in 3d space? Is it the tangent?
    //													XXX MAKE SURE TO ADJUST IT ALSO IN pybind -> to_numpy and in python/output/generic.py indicated by "TODO must agree with the C code"
    {
      nnormal = be->nodal_dimension();
    }

    unsigned nadd_interface=0;
    for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
    {
      auto * space_info=ft->present_continuous_spaces[si];
      nadd_interface+=space_info->numfields-space_info->numfields_basebulk;
    }

    unsigned contstride = nodal_dim + nlagrangian + ncontfields + nDGfields + nadd_interface + nnormal;
    double spatial_scale = (output_scales.count("spatial") && (!nondimensional) ? output_scales["spatial"] : 1.0);
    std::vector<double> nodal_scales(ncontfields + nDGfields + nadd_interface+ nnormal, 1.0);
    for (auto &fi : be->get_jit_code()->get_nodal_field_indices())
    {
      nodal_scales[fi.second] = (output_scales.count(fi.first) && (!nondimensional) ? output_scales[fi.first] : 1.0);
    }

    std::vector<int> add_conti(nadd_interface);
    std::vector<double> add_conti_scales(nadd_interface, 1.0);
    unsigned add_conti_index = 0;
    for (unsigned int si = 0; si < ft->num_present_continuous_spaces; si++)
    {
      auto * space_info=ft->present_continuous_spaces[si];
      for (unsigned int i = space_info->numfields_basebulk; i < space_info->numfields; i++)
      {
        std::string fn = space_info->fieldnames[i];
        add_conti[add_conti_index] = space_info->interface_dof_indices[i-space_info->numfields_basebulk];
        if (add_conti[add_conti_index] < 0)
          throw_runtime_error("Something is wrong with the interface field " + fn);
        add_conti_scales[add_conti_index] = (output_scales.count(fn) && (!nondimensional) ? output_scales[fn] : 1.0);
        add_conti_index++;
      }
    }


    
    std::map<oomph::Node *, unsigned> nodemap;
    this->fill_node_map(nodemap);
    std::vector<oomph::Node *> rev_nodemap = this->fill_reversed_node_map(discontinuous);

    std::vector<double> DG_scales(nDGfields, 1.0);
    unsigned dgoffset = 0;
    for (unsigned int si=0;si<ft->num_present_dg_spaces;si++)
    {
      auto * space_info=ft->present_dg_spaces[si];
      for (unsigned int i = 0; i < space_info->numfields; i++)
      {
        std::string fn = space_info->fieldnames[i];
        DG_scales[dgoffset + i] = (output_scales.count(fn) && (!nondimensional) ? output_scales[fn] : 1.0);
        dgoffset++;
      }
    }
    
    for (unsigned int ni = 0; ni < rev_nodemap.size(); ni++)
    {

      pyoomph::Node *node = static_cast<pyoomph::Node *>(rev_nodemap[ni]);
      for (unsigned nd = 0; nd < nodal_dim; nd++)
      {
        xbuffer[ni * contstride + nd] = node->position(history_index, nd) * spatial_scale;
      }
      for (unsigned nd = 0; nd < nlagrangian; nd++)
      {
        xbuffer[ni * contstride + nd + nodal_dim] = node->xi(nd) * spatial_scale;
      }

      for (unsigned nd = 0; nd < ncontfields; nd++)
      {
        xbuffer[ni * contstride + nd + nodal_dim + nlagrangian] = node->value(history_index, nd) * nodal_scales[nd];
      }


      for (unsigned nd = 0; nd < nadd_interface; nd++)
      {
        int ind = node->additional_value_index(add_conti[nd]);
        if (ind < 0)
          throw_runtime_error("Missing additional entry in this node");
        xbuffer[ni * contstride + nd + ncontfields + nDGfields_basebulk + nodal_dim + nlagrangian] = node->value(history_index, ind) * add_conti_scales[nd];
      }
     
    }

    // DG fields and normals by averaging contributions
    if (nnormal || nDGfields)
    {
      unsigned interface_DG_fields_offset = nDGfields_basebulk + nadd_interface;
      if (!discontinuous)
      {
        // Fill be zero
        for (unsigned int ni = 0; ni < rev_nodemap.size(); ni++)
        {
          if (nnormal)
          {
            for (unsigned nd = 0; nd < be->nodal_dimension(); nd++)
            {
              xbuffer[ni * contstride + nd + ncontfields + nDGfields + nadd_interface + nodal_dim + nlagrangian] = 0.0;
            }
          }
          
          for (unsigned nd = 0; nd <nDGfields_basebulk; nd++)
          {
            xbuffer[ni * contstride + nd + ncontfields + nodal_dim + nlagrangian] = 0.0;
          }
          for (unsigned nd = 0; nd < nDGfields-nDGfields_basebulk; nd++)
          {
            xbuffer[ni * contstride + nd + ncontfields + nodal_dim + nlagrangian + interface_DG_fields_offset] = 0.0;
          }
        }
        std::vector<double> dg_denom(nodemap.size());
        for (unsigned int ne = 0; ne < nelement; ne++)
        {
          BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
          for (unsigned int nn = 0; nn < e->nnode(); nn++)
          {
            oomph::Node *n = e->node_pt(nn);
            dg_denom[nodemap[n]]++;
            oomph::Vector<double> sn(e->dim());
            e->local_coordinate_of_node(nn, sn);
            if (nnormal)
            {
              oomph::Vector<double> normal(be->nodal_dimension());
              e->get_normal_at_s(sn, normal, NULL, NULL);
              for (unsigned nd = 0; nd < normal.size(); nd++)
              {
                xbuffer[nodemap[n] * contstride + nd + ncontfields + nDGfields + nadd_interface + nodal_dim + nlagrangian] += normal[nd];
              }
            }            
            unsigned dg_offset_basebulk=0;
            unsigned dg_offset_interface=0;            
            for (unsigned int si=0;si<ft->num_present_dg_spaces;si++)
            {
              auto * space_info=ft->present_dg_spaces[si];
              oomph::Vector<double> DGdata;
              e->get_DG_fields_at_s(space_info->space_index, history_index, sn, DGdata);
              for (unsigned nd = 0; nd < space_info->numfields; nd++)
              {
                unsigned offs = (nd < space_info->numfields_basebulk ? dg_offset_basebulk  : interface_DG_fields_offset+dg_offset_interface - space_info->numfields_basebulk);
                xbuffer[nodemap[n] * contstride + nd + ncontfields + nodal_dim + nlagrangian + offs] += DGdata[nd] * DG_scales[dg_offset_basebulk+dg_offset_interface+nd];
              }
              dg_offset_basebulk += space_info->numfields_basebulk;
              dg_offset_interface += space_info->numfields - space_info->numfields_basebulk;              
            }            
          }
        }
        if (nnormal)
        {
          // normalize
          for (unsigned int ni = 0; ni < nodemap.size(); ni++)
          {
            double nl = 0.0;
            for (unsigned nd = 0; nd < be->nodal_dimension(); nd++)
            {
              double nc = xbuffer[ni * contstride + nd + ncontfields + nDGfields + nadd_interface + nodal_dim + nlagrangian];
              nl += nc * nc;
            }
            if (nl < 1e-40)
              nl = 0;
            else
              nl = 1.0 / sqrt(nl);
            for (unsigned nd = 0; nd < be->nodal_dimension(); nd++)
            {
              xbuffer[ni * contstride + nd + ncontfields + nadd_interface + nodal_dim + nlagrangian] *= nl;
            }
          }
        }
        for (unsigned int ni = 0; ni < nodemap.size(); ni++)
        {
          for (unsigned nd = 0; nd < nDGfields_basebulk; nd++)
          {
            xbuffer[ni * contstride + nd + ncontfields + nodal_dim + nlagrangian] /= dg_denom[ni];
          }
          for (unsigned nd = 0; nd < nDGfields-nDGfields_basebulk; nd++)
          {
            xbuffer[ni * contstride + nd + ncontfields + nodal_dim + nlagrangian + interface_DG_fields_offset] /= dg_denom[ni];
          }
        }
      }
      // Discontinuous mode
      else
      {
        unsigned cnt = 0;
        for (unsigned int ne = 0; ne < nelement; ne++)
        {
          BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
          for (unsigned int nn = 0; nn < e->nnode(); nn++)
          {
            oomph::Vector<double> sn(e->dim());
            e->local_coordinate_of_node(nn, sn);
            if (nnormal)
            {
              oomph::Vector<double> normal(be->nodal_dimension());
              e->get_normal_at_s(sn, normal, NULL, NULL);
              for (unsigned nd = 0; nd < normal.size(); nd++)
              {
                xbuffer[cnt * contstride + nd + ncontfields + nDGfields + nadd_interface + nodal_dim + nlagrangian] = normal[nd];
              }
            }
            unsigned dg_offset_basebulk=0;
            unsigned dg_offset_interface=0;
            for (unsigned int si=0;si<ft->num_present_dg_spaces;si++)
            {
              auto * space_info=ft->present_dg_spaces[si];
              oomph::Vector<double> DGdata;
              e->get_DG_fields_at_s(space_info->space_index, history_index, sn, DGdata);
              for (unsigned nd = 0; nd < space_info->numfields; nd++)
              {
                unsigned offs = (nd < space_info->numfields_basebulk ? dg_offset_basebulk : interface_DG_fields_offset+dg_offset_interface - space_info->numfields_basebulk);
                xbuffer[cnt * contstride + nd + ncontfields + nodal_dim + nlagrangian + offs] = DGdata[nd] * DG_scales[dg_offset_basebulk + dg_offset_interface+  nd];
              }
              dg_offset_basebulk += space_info->numfields_basebulk;
              dg_offset_interface += space_info->numfields - space_info->numfields_basebulk;
            }
            cnt++;
          }
        }
      }
    }

    unsigned current_subelem = 0;
    unsigned numD0 = be->get_jit_code()->get_func_table()->info_D0.numfields;
    unsigned numDL = be->get_jit_code()->get_func_table()->info_DL.numfields;

    std::vector<double> D_scales(numDL + numD0, 1.0);
    for (auto &fi : be->get_jit_code()->get_elemental_field_indices())
    {
      D_scales[fi.second] = (output_scales.count(fi.first) && (!nondimensional) ? output_scales[fi.first] : 1.0);
    }

    unsigned DL_stride = (be->dim() + 1);

    // Additional nodes due to different refinements:
    for (unsigned int ne = 0; ne < nelement; ne++)
    {
      BulkElementBase *bee = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      bee->_numpy_index = ne;
      bee->_tess_hang_scoord.clear(); // fresh per tesselated-numpy pass (populated by inform_coarser below)
    }
    std::vector<std::vector<std::set<oomph::Node *>>> additional_elemental_tri_nodes(nelement);
    if (tesselate_tri && !discontinuous)
    {
      //      if (discontinuous) throw_runtime_error("Cannot make use tesselate_tri and discontinuous together for Mesh::to_numpy yet");
      unsigned milev = 0, malev = 0;
      oomph::TreeBasedRefineableMeshBase *tbself = dynamic_cast<oomph::TreeBasedRefineableMeshBase *>(this);
      if (tbself)
        tbself->get_refinement_levels(milev, malev);
      if (milev < malev)
      {
        for (unsigned int ne = 0; ne < nelement; ne++)
        {
          dynamic_cast<BulkElementBase *>(this->element_pt(ne))->inform_coarser_neighbors_for_tesselated_numpy(additional_elemental_tri_nodes);
        }
      }
    }

    unsigned ncnt = 0;
    for (unsigned int ne = 0; ne < nelement; ne++)
    {
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ne));
      unsigned nsubelem = 0;

      unsigned nindices = be->get_num_numpy_elemental_indices(tesselate_tri, nsubelem, additional_elemental_tri_nodes); // nindices
      // The type belongs to the output ROW, not to the element: with tesselate_tri an element covers
      // several rows (a Quad9 becomes 8 triangles). Writing it at elemtypes[ne] left every row beyond
      // the element count filled with whatever was in the buffer, and gave the first row of a split
      // element the parent's type although it only carries the sub-element's nodes.
      // Only 2d elements are ever split, and always into linear triangles (see the tesselate_tri
      // branches of BulkElementQuad2d*/Tri2d*::get_num_numpy_elemental_indices), hence type 3.
      int etype = (int)(nsubelem > 1 ? 3 : be->get_meshio_type_index());
      for (unsigned isub = 0; isub < nsubelem; isub++)
        elemtypes[current_subelem + isub] = etype;
      std::vector<unsigned> local_ni_to_elemindex;
      for (unsigned isubelem = 0; isubelem < nsubelem; isubelem++)
      {
        // TODO: This could be reworked: Write all subelements simultaneously => Better performance for the cases where e.g. a split is done
        //		Or: Alternatively: Store the splitting in a global variable, since they are read directly
        be->fill_element_nodal_indices_for_numpy(&(eleminds[elemstride * current_subelem]), isubelem, tesselate_tri, additional_elemental_tri_nodes);
        std::vector<unsigned> local_nindices;
        unsigned int index = 0;
        for (unsigned iind = 0; iind < nindices; iind++)
        {
          oomph::Node *thenode = NULL;
          index = eleminds[elemstride * current_subelem + iind];
          if (index < be->nnode())
          {
            local_nindices.push_back(index);
            thenode = be->node_pt(index);
          }
          else // It must be an addtional node inserted from a finer element
          {
            if (discontinuous)
              throw_runtime_error("Should not end up here:  index of subelem: " + std::to_string(isubelem) + " node index: " + std::to_string(index) + " nelem:" + std::to_string(be->nnode()) + "  current index:" + std::to_string(iind) + "  nindices:" + std::to_string(nindices));
            unsigned cnt = be->nnode();
            for (unsigned int d = 0; d < additional_elemental_tri_nodes[ne].size(); d++)
            {
              for (auto *addnode : additional_elemental_tri_nodes[ne][d])
              {
                if (cnt == index)
                {
                  thenode = addnode;
                  break;
                }
                cnt++;
              }
              if (thenode)
                break;
            }
          }
          eleminds[elemstride * current_subelem + iind] = (discontinuous ? ncnt + index : nodemap[thenode]); // XXX This won't work for discontinuous and tesselate_tri
        }
        // Clear the rest of the buffer to -1
        for (unsigned int iind = nindices; iind < elemstride; iind++)
          eleminds[elemstride * current_subelem + iind] = -1;

        if (!discontinuous)
        {
          std::vector<double> elemental_D0(numD0);
          std::vector<double> elemental_DL(numDL * DL_stride);
          for (unsigned iDL = 0; iDL < numDL; iDL++)
          {
            for (unsigned int i = 0; i < DL_stride; i++)
            {
              elemental_DL[iDL * DL_stride + i] = be->internal_data_pt(iDL)->value(history_index, i) * D_scales[iDL];
            }
          }
          for (unsigned iD0 = 0; iD0 < numD0; iD0++)
          {
            elemental_D0[iD0] = be->internal_data_pt(numDL + iD0)->value(history_index, 0) * D_scales[numDL + iD0];
          }
          for (unsigned iD0 = 0; iD0 < numD0; iD0++)
          {
            *D0_data = elemental_D0[iD0];
            D0_data++;
          }

          for (unsigned iDL = 0; iDL < numDL; iDL++)
          {
            for (unsigned int i = 0; i < DL_stride; i++)
            {
              *DL_data = elemental_DL[iDL * DL_stride + i];
              DL_data++;
            }
          }
        }
        else
        {
          // if (nsubelem!=1) throw_runtime_error("Should not have nsubelem!=1 ("+std::to_string(nsubelem)+") here");
          for (unsigned int in = 0; in < local_nindices.size(); in++)
          {
            oomph::Vector<double> Dvalues;
            oomph::Vector<double> snodal(be->dim());
            be->local_coordinate_of_node(local_nindices[in], snodal);
            be->get_interpolated_discontinuous_values(history_index, snodal, Dvalues);
            unsigned nindex = eleminds[elemstride * current_subelem + in];
            for (unsigned iDL = 0; iDL < numDL; iDL++)
            {
              DL_data[nindex * numDL + iDL] = Dvalues[iDL] * D_scales[iDL];
            }
            for (unsigned iD0 = 0; iD0 < numD0; iD0++)
            {
              D0_data[nindex * numD0 + iD0] = Dvalues[numDL + iD0] * D_scales[numDL + iD0];
              //             *D0_data = Dvalues[numDL+iD0] * D_scales[numDL+iD0];
              //             D0_data++;
            }
          }
        }
        current_subelem++;
      }
      if (discontinuous)
        ncnt += be->nnode();
    }

    // Apply the scaling
  }

  // Compute this mesh's contribution to the global temporal error norm used for adaptive time
  // stepping: for every field with a nonzero temporal_error_scales entry (continuous nodal fields,
  // then internal DL, then internal D0 fields), sum the squared per-dof temporal error estimate
  // (time_stepper_pt()->temporal_error_in_value, weighted by the field's error scale) over all
  // non-pinned dofs, and return the mean square error over all counted dofs (denom). Pinned nodal
  // dofs are excluded since they don't have an independent time-stepping error. Returns 0 if the
  // element code has no temporal estimators or no elements/contributing dofs exist.
  double Mesh::get_temporal_error_norm_contribution()
  {
    if (!this->nelement())
      return 0.0;
    BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    DynamicJITCode *ci = be->get_jit_code();
    auto *ft = ci->get_func_table();
    if (!ft->has_temporal_estimators)
      return 0.0;
    double res = 0.0;
    double denom = 0.0;
    unsigned nnode = this->nnode();
    
    unsigned numcontifields =0;
    for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
    {
      auto * space_info=ft->present_continuous_spaces[si];
      numcontifields+=space_info->numfields_basebulk;
    }     
    for (unsigned int i = 0; i < numcontifields; i++)
    {
      if (ft->temporal_error_scales[i] == 0.0)
        continue;
      for (unsigned n = 0; n < nnode; n++)
      {
        if (!this->node_pt(n)->is_pinned(i))
        {
          double nodal_err = this->node_pt(n)->time_stepper_pt()->temporal_error_in_value(this->node_pt(n), i);
          res += nodal_err * nodal_err * ft->temporal_error_scales[i];
          denom += 1.0;
        }
      }
    }
    for (unsigned int i = 0; i < ft->info_DL.numfields; i++)
    {
      if (ft->temporal_error_scales[i + ft->info_DL.buffer_offset_basebulk] == 0.0)
        continue;
      for (unsigned int j = 0; j < this->nelement(); j++)
      {
        BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(j));
        oomph::Data *d = be->internal_data_pt(i);
        for (unsigned int v = 0; v < d->nvalue(); v++)
        {
          double derr = d->time_stepper_pt()->temporal_error_in_value(d, v);
          res += derr * derr * ft->temporal_error_scales[i + ft->info_DL.buffer_offset_basebulk];
          denom += 1.0;
        }
      }
    }
    for (unsigned int i = 0; i < ft->info_D0.numfields; i++)
    {
      if (ft->temporal_error_scales[i + ft->info_D0.buffer_offset_basebulk] == 0.0)
        continue;
      for (unsigned int j = 0; j < this->nelement(); j++)
      {
        BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(j));
        oomph::Data *d = be->internal_data_pt(i + ft->info_DL.numfields);
        double derr = d->time_stepper_pt()->temporal_error_in_value(d, 0);
        res += derr * derr * ft->temporal_error_scales[i + ft->info_D0.buffer_offset_basebulk];
        denom += 1.0;
      }
    }
    //	std::cout << " RESDENOM " << res << " " << denom << std::endl;
    // TODO: Discont
    if (denom == 0)
      return 0.0;
    return res / denom;
  }

  // Overwrite the Lagrangian coordinates (xi) of every node with its current Eulerian position (x),
  // for all generalized position types - i.e. "freeze" the current deformed shape as the new stress-free
  // reference configuration.
  void Mesh::clear_additional_dof_constraints()
  {
    unsigned long n_node = nnode();
    for (unsigned n = 0; n < n_node; n++)
    {
      Node *node_pt = static_cast<Node *>(Node_pt[n]);
      node_pt->flush_additional_dof_constraints();
    }
  }

  void Mesh::apply_additional_dof_constraints()
  {
    // A mesh that owns its nodes can answer "is anything constrained at all?" from the node list -
    // one pass over nnode() instead of one per element over all its nodes, i.e. ~2.25x fewer visits
    // on a quad C2 mesh, and no per-element setup at all in the (overwhelmingly common) case where
    // no ConstrainFieldsToC1Space/ConstrainPositionsToC1Space is in play. Interface meshes have an
    // empty Node_pt, so they keep taking the element route, where BulkElementBase::
    // setup_additional_dof_constraints() does the same test per element.
    unsigned long n_node = nnode();
    if (n_node)
    {
      bool any = false;
      for (unsigned n = 0; n < n_node; n++)
      {
        if (static_cast<Node *>(Node_pt[n])->get_additional_dof_constraints()) { any = true; break; }
      }
      if (!any)
        return;
    }
    unsigned long n_elem = nelement();
    for (unsigned n = 0; n < n_elem; n++)
    {
      BulkElementBase *el = dynamic_cast<BulkElementBase *>(this->element_pt(n));
      el->setup_additional_dof_constraints();
    }
  }

  // Freeze the Lagrangian (undeformed reference) configuration on exactly the nodes whose Eulerian
  // position the macro map has just placed -- and on no others.
  //
  // The mesh-wide set_lagrangian_nodal_coordinates() below is the right thing for an explicit,
  // opted-in re-bake (remeshing, SetLagrangianToEulerianAfterSolve), but it is the wrong thing during
  // setup: Problem.initialise() applies the Dirichlet conditions BEFORE it maps the nodes on the
  // macro elements, so a mesh-wide xi := x there baked a prescribed boundary position into the
  // reference configuration. Both smoothers write their residual purely in displ = x - X, so
  // displ == 0 then solves the mesh-motion equation exactly with the boundary sitting where it was
  // told: the boundary moved and the interior stayed at exactly its undeformed position, and a value
  // referring to var("lagrangian_*") composed with itself on the next pass. A mesh WITH macro
  // elements never showed it, because map_nodes_on_macro_element() re-derives x from the geometry and
  // undoes the displacement just before the freeze; a plain RectangularQuadMesh has no macro element
  // at all, so nothing undid it. dev_docs/position_dirichlet_mesh_motion.md has the measurements.
  //
  // Restricting the freeze to the macro-mapped nodes keeps what the freeze is for -- the mesh template
  // sets xi := x at construction (meshtemplate.cpp) and only afterwards snaps x onto the curved macro
  // geometry, so on those nodes xi genuinely has to be corrected -- while leaving every other node's
  // reference at the as-built coordinate, which is the only configuration that is neither a Dirichlet
  // value, nor an initial condition, nor a solution.
  unsigned Mesh::freeze_lagrangian_on_macro_mapped_nodes()
  {
    unsigned frozen = 0;
    oomph::Vector<double> r;
    const unsigned long n_el = nelement();
    for (unsigned long e = 0; e < n_el; e++)
    {
      BulkElementBase *el = dynamic_cast<BulkElementBase *>(this->element_pt(e));
      if (!el || !el->macro_elem_pt()) continue;
      const unsigned n_node = el->nnode();
      for (unsigned ni = 0; ni < n_node; ni++)
      {
        if (!el->macro_position_of_node(ni, r)) continue;
        Node *node_pt = dynamic_cast<Node *>(el->node_pt(ni));
        if (!node_pt) continue;
        // Every Lagrangian type and every history level, for the same reason
        // map_nodes_on_macro_element() writes every level: oomph's synchronise_nonhanging_nodes
        // compares them while distributing.
        const unsigned n_lagrangian = node_pt->nlagrangian();
        const unsigned n_lagrangian_type = node_pt->nlagrangian_type();
        for (unsigned k = 0; k < n_lagrangian_type; k++)
          for (unsigned j = 0; j < n_lagrangian; j++)
            node_pt->xi_gen(k, j) = node_pt->x_gen(k, j);
        frozen++;
      }
    }
    return frozen;
  }

  void Mesh::set_lagrangian_nodal_coordinates()
  {
    unsigned long n_node = nnode();
    for (unsigned n = 0; n < n_node; n++)
    {
      Node *node_pt = static_cast<Node *>(Node_pt[n]);
      unsigned n_lagrangian = node_pt->nlagrangian();
      unsigned n_lagrangian_type = node_pt->nlagrangian_type();
      for (unsigned k = 0; k < n_lagrangian_type; k++)
      {
        for (unsigned j = 0; j < n_lagrangian; j++)
        {
          node_pt->xi_gen(k, j) = node_pt->x_gen(k, j);
        }
      }
    }
  }


  // For every integration point of every element of this (new) mesh, locate the corresponding point in
  // oldmesh (via global zeta/Eulerian coordinates) and cache the
  // resulting (old element, old local coordinate) pair in curr_el->coords_oldmesh. This precomputed
  // mapping is later used (e.g. by nodal_interpolate_from/projection) to transfer field values from
  // the old mesh to this mesh's integration points without repeating the (potentially expensive)
  // point-location search for every quantity being transferred.
  void Mesh::prepare_zeta_interpolation(Mesh *oldmesh)
  {
    // Both meshes' elements need their eleminfo allocated before anything reads fields off them.
    // get_interpolated_values() sizes an oomph::Shape from eleminfo.nnode_of_space[...] and then
    // writes the shape functions into it, so on an element whose eleminfo was never filled that is a
    // garbage-sized buffer and the write runs off the end - which showed up only much later as
    // "free(): invalid size" inside the Jacobian assembly. The OLD mesh is the one that matters here:
    // it is past its own setup by the time a projection reads from it, and unlike interpolated_x(),
    // which goes straight to the nodes, get_interpolated_values() cannot do without eleminfo.
    auto ensure_eleminfo = [](Mesh *m) {
      if (!m)
        return;
      for (unsigned ie = 0; ie < m->nelement(); ie++)
      {
        BulkElementBase *e = dynamic_cast<BulkElementBase *>(m->element_pt(ie));
        if (e && !e->get_eleminfo()->alloced)
          e->fill_element_info(true);
      }
    };
    ensure_eleminfo(oldmesh);
    ensure_eleminfo(this);

    // Number of elements.
    const unsigned nelem = this->nelement();

    // Resize and initialise the per-element storage, whichever path fills it.
    for (unsigned el = 0; el < nelem; el++)
    {
      BulkElementBase *curr_el = dynamic_cast<BulkElementBase *>(this->element_pt(el));
      const unsigned n_intpt = curr_el->integral_pt()->nweight();
      const unsigned dim = curr_el->dim();
      curr_el->coords_oldmesh.resize(n_intpt);
      for (unsigned ipt = 0; ipt < n_intpt; ipt++)
      {
        curr_el->coords_oldmesh[ipt].first = NULL;
        curr_el->coords_oldmesh[ipt].second.resize(dim, 0.0);
      }
    }

    // This is the heaviest query in the codebase - one point per integration point per element,
    // so of the order of 1e5-1e6 for a 3d mesh at the dof ceiling - and it is what the locator's
    // batching and per-element seeding were designed around: the points of one element are
    // clustered, so all but the first of them resolve by walking from the previous match.
    std::vector<double> qcoords;
    std::vector<unsigned> qgroups;
    std::vector<std::pair<BulkElementBase *, unsigned>> qwhere; // (element, integration point)

    for (unsigned el = 0; el < nelem; el++)
    {
      BulkElementBase *curr_el = dynamic_cast<BulkElementBase *>(this->element_pt(el));
      // Deliberately does NOT enable the projection residual. The flag no longer clears itself on
      // first assembly, so setting it here would leave it on for good and every later ordinary
      // solve would assemble the projection residual instead of the physics. The driver switches it
      // on around its own solve via set_zeta_projection_enabled().
      const unsigned n_intpt = curr_el->integral_pt()->nweight();
      const unsigned dim = curr_el->dim();
      oomph::Vector<double> s(dim), zeta(dim, 0.0);
      for (unsigned ipt = 0; ipt < n_intpt; ipt++)
      {
        for (unsigned i = 0; i < dim; i++)
          s[i] = curr_el->integral_pt()->knot(ipt, i);
        // The PHYSICAL position of the integration point, not interpolated_zeta. zeta is the
        // Lagrangian coordinate by default, and on a freshly remeshed mesh those need not equal the
        // positions - so the query named a point that is not the integration point, the located
        // (element, local coordinate) named yet another, and the projection's premise that the
        // integrand vanishes where the field is representable failed near curved boundaries.
        curr_el->interpolated_x(0, s, zeta);
        for (unsigned i = 0; i < dim; i++)
          qcoords.push_back(zeta[i]);
        qgroups.push_back(el);
        qwhere.push_back(std::make_pair(curr_el, ipt));
      }
    }

    if (qwhere.empty())
      return;

    LocatorSetup lsetup;
    lsetup.space = LocatorSpace::Eulerian; // physical positions, matching the query above
    const auto t0 = std::chrono::steady_clock::now();
    MeshPointLocator locator(oldmesh, lsetup);
    const unsigned lsetup_dim = locator.get_space_dim();
    const auto t1 = std::chrono::steady_clock::now();
    LocationSet located = locator.locate_batch(qcoords, qwhere.size(), &qgroups);
    const auto t2 = std::chrono::steady_clock::now();
    if (report_interpolation_timing)
    {
      std::cout << "  [locator] " << qwhere.size() << " integration points: index "
                << std::chrono::duration<double>(t1 - t0).count() * 1000.0 << " ms, locate "
                << std::chrono::duration<double>(t2 - t1).count() * 1000.0 << " ms ("
                << located.search_statistics() << ", " << locator.affine_fraction() << ")" << std::endl;
    }

    BulkElementBase *src = NULL;
    std::vector<double> sloc;
    double worst_map = 0.0;
    unsigned n_bad_map = 0;
    std::vector<double> worst_at;
    for (unsigned i = 0; i < qwhere.size(); i++)
    {
      if (!located.resolve_local(i, src, sloc))
        continue; // stays NULL, exactly as an unlocated point did before
      qwhere[i].first->coords_oldmesh[qwhere[i].second].first = src;
      oomph::Vector<double> sv(sloc.size());
      for (unsigned d = 0; d < sloc.size(); d++)
        sv[d] = sloc[d];
      qwhere[i].first->coords_oldmesh[qwhere[i].second].second = sv;

      // The whole projection rests on (old element, old_s) naming the SAME physical point as the
      // integration point it came from. If it does not, a field the new space can represent exactly
      // still comes back wrong, because the integrand (u_new - u_old) no longer vanishes pointwise.
      oomph::Vector<double> back(sv.size(), 0.0);
      src->interpolated_x(0, sv, back);
      double d = 0.0;
      for (unsigned k = 0; k < back.size() && k < lsetup_dim; k++)
      {
        const double diff = back[k] - qcoords[(size_t)i * lsetup_dim + k];
        d += diff * diff;
      }
      d = sqrt(d);
      if (d > worst_map)
      {
        worst_map = d;
        worst_at.assign(qcoords.begin() + (size_t)i * lsetup_dim, qcoords.begin() + (size_t)(i + 1) * lsetup_dim);
      }
      if (d > 1e-8)
        n_bad_map++;
    }
    if (report_interpolation_timing)
    {
      std::cout << "  [locator] integration-point mapping: worst " << worst_map << ", " << n_bad_map
                << " of " << qwhere.size() << " worse than 1e-8";
      if (!worst_at.empty())
      {
        std::cout << ", worst at (";
        for (unsigned k = 0; k < worst_at.size(); k++) std::cout << (k ? ", " : "") << worst_at[k];
        std::cout << ") radius " << sqrt(worst_at[0]*worst_at[0] + (worst_at.size()>1?worst_at[1]*worst_at[1]:0.0));
      }
      std::cout << std::endl;
    }
  }

  void Mesh::set_zeta_projection_enabled(bool yesno)
  {
    for (unsigned el = 0; el < this->nelement(); el++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(el));
      if (e)
        e->enable_zeta_projection = yesno;
    }
  }

  bool Mesh::has_zeta_projection_prepared() const
  {
    if (!this->nelement())
      return false;
    BulkElementBase *e = dynamic_cast<BulkElementBase *>(const_cast<Mesh *>(this)->element_pt(0));
    return e && !e->coords_oldmesh.empty();
  }

  // Update time level for each element.
  void Mesh::set_time_level_for_projection(unsigned time_level)
  {

    // Number of elements.
    const unsigned nelem = this->nelement();

    // Loop through all elements.
    for (unsigned el = 0; el < nelem; el++)
    {

      // Current element
      BulkElementBase *curr_el = dynamic_cast<BulkElementBase *>(this->element_pt(el));

      // Update projection time.
      curr_el->projection_time = time_level;
    }
  }

  void Mesh::prepare_interpolation()
  {
    if (!this->interpolated_lagrangian_coordinates_at_remeshing) this->set_lagrangian_nodal_coordinates();
  }

  // Look up the value slot an interface dof id occupies on a node, without creating one.
  //
  // index_of_first_value_assigned_by_face_element() reads the map with std::map::operator[], which
  // INSERTS a zero for an id the node does not carry - so a field the node knows nothing about is
  // silently written into value slot 0, i.e. over a bulk field. Every node reached by the transfer
  // below should have the dof, but "should" is what produced the defects that transfer already had.
  static bool face_value_index(oomph::BoundaryNodeBase *bn, unsigned interface_dof_id, int &index)
  {
    if (!bn)
      return false;
    std::map<unsigned, unsigned> *m = bn->index_of_first_value_assigned_by_face_element_pt();
    if (!m)
      return false;
    auto entry = m->find(interface_dof_id);
    if (entry == m->end())
      return false;
    index = (int)entry->second;
    return true;
  }

  // This only works in max. 2d well
  //
  // Transfer nodal field values from an old mesh's boundary (old, boundary index oldbind) to this
  // mesh's corresponding boundary (bind) - used e.g. after remeshing a boundary/interface region where
  // a full-mesh nodal_interpolate_from would be inaccurate or too expensive right at the boundary.
  // High-level algorithm:
  //  1. Build a field_map from this mesh's continuous field indices to the old mesh's field indices by
  //     matching field names (only needed if the two meshes use different JIT codes, i.e.
  //     potentially different field sets/ordering).
  //  2. For every node on this mesh's boundary bind, find the nearest and second-nearest node (by
  //     Euclidean distance in physical space) on the old mesh's boundary oldbind. If the nearest match
  //     is farther away than boundary_max_dist (when positive), the node is skipped with a warning.
  //  3. Linearly interpolate the field values between the nearest and second-nearest old node, weighted
  //     inversely by their respective distances (lambda1, lambda2, normalized so lambda1+lambda2=1),
  //     giving a cheap 1d ("along the boundary") linear interpolation without needing explicit
  //     boundary-arclength bookkeeping. Interface-only additional dofs are transferred analogously via
  //     imesh/oldimesh (the corresponding interface meshes), using inter_field_map.
  //  4. only_interface_fields=true does step 3 for the interface-only dofs alone and leaves the bulk
  //     fields as they are; see the declaration in mesh.hpp for why the codim-2 pass needs that.
  void Mesh::nodal_interpolate_along_boundary(Mesh *old, int bind, int oldbind, Mesh *imesh, Mesh *oldimesh, double boundary_max_dist, bool only_interface_fields)
  {
    // Asked before anything else, because it is collective: every rank has to reach it, including
    // the ones whose share of the OLD boundary is empty and which therefore have nothing to match
    // against. This is the remeshing case - old partitioned, new replicated - where this rank's
    // nearest old node can be arbitrarily far from the new node while another rank has one right
    // next to it. See dev_docs/distributed_remeshing.md.
    const bool shared_across_ranks = this->interpolation_is_shared_across_ranks(old);

    // The destination nodes, collected first because they are all this rank is sure to have. Ordered
    // by element and node index rather than by pointer, so that entry k is the same node on every
    // rank - the pooling below addresses them by position in this list, and a std::set of pointers
    // would order them differently in every process.
    std::vector<oomph::Node *> newnodes;
    if (this->nboundary_node(bind)) // Works only if codim 1 wrt. bulk mesh
    {
      newnodes.reserve(this->nboundary_node(bind));
      for (unsigned in = 0; in < this->nboundary_node(bind); in++)
        newnodes.push_back(this->boundary_node_pt(bind, in));
    }
    else // Now this is more complicated: We only have boundary elements defined, codim 2 or higher
    {
      std::set<oomph::Node *> seen;
      for (unsigned ie = 0; ie < this->nboundary_element(bind); ie++)
      {
        pyoomph::BulkElementBase *be = dynamic_cast<pyoomph::BulkElementBase *>(this->boundary_element_pt(bind, ie));
        for (unsigned in = 0; in < be->nnode(); in++)
        {
          oomph::Node *n = be->node_pt(in);
          if (n->is_on_boundary(bind) && seen.insert(n).second)
            newnodes.push_back(n);
        }
      }
    }

    // How far this rank's chosen match was, per destination node; infinite where it has none. The
    // rank with the closest match is the one whose values are worth having.
    std::vector<double> local_dist(newnodes.size(), std::numeric_limits<double>::infinity());

    // A rank holding no part of the old boundary has nothing to match against - and asking its old
    // mesh for element_pt(0) below would be out of bounds. It still owns a full copy of the
    // destination, so it takes part in the pooling and contributes nothing.
    if (old->nelement() && this->nelement())
    {
    //std::cout << "Nodal interpolation along boundary " << bind << std::endl;
    // Bulk field mapping
    BulkElementBase *my_be0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    BulkElementBase *from_be0 = dynamic_cast<BulkElementBase *>(old->element_pt(0));
    auto *my_ci = my_be0->get_jit_code();
    auto *from_ci = from_be0->get_jit_code();
    auto *my_ft = my_ci->get_func_table();
    auto *from_ft = from_ci->get_func_table();
    std::vector<int> field_map;
    unsigned ncontfields=0;
    for (unsigned int si=0;si<my_ft->num_present_continuous_spaces;si++)
    {
      auto * space_info=my_ft->present_continuous_spaces[si];
      ncontfields+=space_info->numfields_basebulk;
    }
    field_map.resize(ncontfields);
    if (my_ci != from_ci)
    {
      if (my_be0->dim() != from_be0->dim())
      {
        throw_runtime_error("Cannot interpolate meshes of different element dimension");
      }
      if (my_be0->nodal_dimension() != from_be0->nodal_dimension())
      {
        throw_runtime_error("Cannot interpolate meshes of different nodal dimension");
      }
      for (unsigned int i = 0; i < field_map.size(); i++)
      {
        field_map[i] = -1;
        // Iterate over the fields and find the same name
        std::string name2find;
        unsigned accu=0;
        for (unsigned int si=0;si<my_ft->num_present_continuous_spaces;si++)
        {
          auto * space_info=my_ft->present_continuous_spaces[si];
          if (i<space_info->numfields_basebulk+accu)
          {
            name2find=space_info->fieldnames[i - accu];
            break;
          }
          accu+=space_info->numfields_basebulk;
        }

        accu=0;
        for (unsigned int si=0;si<from_ft->num_present_continuous_spaces;si++)
        {
          auto * space_info=from_ft->present_continuous_spaces[si];
          for (unsigned int j = 0; j < space_info->numfields_basebulk; j++)
          {
            if (std::string(space_info->fieldnames[j]) == name2find)
            {
              field_map[i] = j + accu;
              break;
            }
          }
          if (field_map[i]>=0) break;
          accu+=space_info->numfields_basebulk;
        }
      }
    }
    else
    {
      for (unsigned int i = 0; i < field_map.size(); i++)
      {
        field_map[i] = i;
      } // Identity
    }

    // Mapping of additional interface fields
    BulkElementBase *my_fe0 = NULL;
    if (imesh && imesh->nelement())
      my_fe0 = dynamic_cast<BulkElementBase *>(imesh->element_pt(0));
    BulkElementBase *from_fe0 = NULL;
    if (oldimesh && oldimesh->nelement())
      from_fe0 = dynamic_cast<BulkElementBase *>(oldimesh->element_pt(0));
    auto *my_fci = (my_fe0 ? my_fe0->get_jit_code() : NULL);
    auto *from_fci = (from_fe0 ? from_fe0->get_jit_code() : NULL);
    auto *my_fft = (my_fci ? my_fci->get_func_table() : NULL);
    auto *from_fft = (from_fci ? from_fci->get_func_table() : NULL);

    bool has_dg=false;
    for (unsigned int si=0;si<my_ft->num_present_dg_spaces;si++)
    {
      auto * space_info=my_ft->present_dg_spaces[si];
      if (space_info->numfields)
      {
        has_dg=true;
        break;
      }
    }

    // my_fft is NULL whenever imesh is empty (a boundary that carries no interface elements on this
    // rank), and this used to dereference it unconditionally.
    if (has_dg || (my_fft && (my_fft->info_DL.numfields || my_fft->info_D0.numfields)))
    {
      std::ostringstream oss;
      oss << "At interface: " << this->domainname ;
      throw_runtime_error("Cannot interpolate discontinuous fields at interfaces yet: " + oss.str());
    }

    // The dofs the interface adds on top of the bulk, matched by name between the two interfaces.
    //
    // Built from my_fft/from_fft - the tables of imesh/oldimesh - not from the BULK tables my_ft and
    // from_ft, which is what this did before: on a bulk mesh a bulk code has numfields ==
    // numfields_basebulk, so the loop found nothing at all and every interface-only field (a
    // surfactant concentration, a Lagrange multiplier) was silently dropped by this transfer. On the
    // codim-2 call the bulk table is the codim-1 interface's, so the codim-2 mesh's own dofs were
    // missed in the same way. Same construction as nodal_interpolate_from further down.
    std::map<unsigned, unsigned> inter_field_map;

    if (my_fft && from_fft)
    {
      std::map<unsigned, std::string> my_interface_dofs;
      for (unsigned int si=0;si<my_fft->num_present_continuous_spaces;si++)
      {
        auto * space_info=my_fft->present_continuous_spaces[si];
        if (!space_info->interface_dof_indices) continue; // never resolved: no interface dofs here
        for (unsigned int i = 0; i < space_info->numfields-space_info->numfields_basebulk; i++)
        {
          std::string name2find = space_info->fieldnames[i+space_info->numfields_basebulk];
          my_interface_dofs[space_info->interface_dof_indices[i]] = name2find;
        }
      }


      std::map<std::string, unsigned> from_interface_dofs;

      for (unsigned int si=0;si<from_fft->num_present_continuous_spaces;si++)
      {
        auto * space_info=from_fft->present_continuous_spaces[si];
        if (!space_info->interface_dof_indices) continue;
        for (unsigned int i = 0; i < space_info->numfields-space_info->numfields_basebulk; i++)
        {
          std::string name2find = space_info->fieldnames[i+space_info->numfields_basebulk];
          from_interface_dofs[name2find] = space_info->interface_dof_indices[i];
        }
      }
      for (const auto& my : my_interface_dofs)
      {
        if (from_interface_dofs.count(my.second))
        {
          inter_field_map[my.first] = from_interface_dofs[my.second]; // Map interface field index
        }
      }
    }

    std::vector<oomph::Node *> oldnodes;
    if (old->nboundary_node(oldbind)) // Works only if codim 1 wrt. bulk mesh
    {
      oldnodes.reserve(old->nboundary_node(oldbind));
      for (unsigned in = 0; in < old->nboundary_node(oldbind); in++)
      {
        oldnodes.push_back(old->boundary_node_pt(oldbind, in));
      }
    }
    else // Now this is more complicated: We only have boundary elements defined, codim 2 or higher
    {
      std::set<oomph::Node *> uniquenodes;
      for (unsigned ie = 0; ie < old->nboundary_element(oldbind); ie++)
      {
        pyoomph::BulkElementBase *be = dynamic_cast<pyoomph::BulkElementBase *>(old->boundary_element_pt(oldbind, ie));
        for (unsigned in = 0; in < be->nnode(); in++)
        {
          if (be->node_pt(in)->is_on_boundary(oldbind))
          {
            uniquenodes.insert(be->node_pt(in));
          }
        }
      }
      for (auto *n : uniquenodes)
      {
        oldnodes.push_back(n);
      }
    }

    // Characteristic size of the OLD boundary's elements, for judging whether a nearest-node match
    // is close enough to be believable. The previous test compared the squared distance against a
    // literal 1.0, which is an absolute length in nondimensional units and therefore says nothing
    // about this mesh: on a domain of size 0.01 it never fires, on one of size 100 it always does.
    double old_elem_size = 0.0;
    if (oldimesh)
    {
      for (unsigned ie = 0; ie < oldimesh->nelement(); ie++)
      {
        oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(oldimesh->element_pt(ie));
        if (!fe || fe->nnode() < 2)
          continue;
        double d2 = 0.0;
        oomph::Node *a = fe->node_pt(0), *b = fe->node_pt(fe->nnode() - 1);
        for (unsigned di = 0; di < a->ndim(); di++)
          d2 += (a->x(di) - b->x(di)) * (a->x(di) - b->x(di));
        old_elem_size = std::max(old_elem_size, sqrt(d2));
      }
    }
    // Two element lengths: far enough that an ordinary remesh never trips it, close enough that a
    // node matched against an unrelated part of the interface does.
    const double suspicious_dist = (old_elem_size > 0.0 ? 2.0 * old_elem_size : -1.0);

    unsigned n_suspicious = 0;
    double worst_dist = 0.0;
    std::vector<std::vector<double>> unset_positions;

    // Under distribution a rank can hold no part of the OLD boundary at all - a corner that sits
    // entirely inside another partition - and that is ordinary rather than an error: it offers no
    // match, and the pooling afterwards takes the values from a rank that has one. Serially an empty
    // old boundary is a real problem, so the per-node diagnostics below still get to report it.
    const bool nothing_to_match = (shared_across_ranks && oldnodes.empty());

    for (unsigned in = 0; in < newnodes.size() && !nothing_to_match; in++)
    {
      oomph::Node *n = newnodes[in];
      oomph::Vector<double> xn = n->position();

      double mindist = 1e40;
      oomph::Node *bestnode = NULL;
      for (unsigned im = 0; im < oldnodes.size(); im++)
      {
        oomph::Node *m = oldnodes[im];
        //     std::cerr << "VALS " << m->nvalue() << " vs " <<  n->nvalue() << std::endl;
        //     if (m->nvalue()<n->nvalue()) continue; //Only take the nodes with the same amount of values //TODO: Also check whether the nodes are on the exact same boundaries
        double dist = 0;
        for (unsigned di = 0; di < xn.size(); di++)
          dist += (xn[di] - m->position()[di]) * (xn[di] - m->position()[di]);
        if (dist < mindist)
        {
          bestnode = m;
          mindist = dist;
        }
      }
      if (bestnode)
      {
        worst_dist = std::max(worst_dist, sqrt(mindist));
      }
      if (suspicious_dist > 0.0 && mindist > suspicious_dist * suspicious_dist)
      {
        n_suspicious++;
        bestnode = NULL;
        mindist = 1e40;
      }
      if (!bestnode)
      {
        std::cerr << "Cannot find a matching boundary node for " << xn[0] << ", " << xn[1] << " NUMOLD " << old->nboundary_node(oldbind) << std::endl;
        std::cerr << "NUMVALS " << n->nvalue() << " BUT FOUND ";
        for (unsigned im = 0; im < oldnodes.size(); im++)
        {
          oomph::Node *m = oldnodes[im];
          std::cerr << " " << m->nvalue();
        }
        std::cerr << std::endl;
        for (unsigned im = 0; im < oldnodes.size(); im++)
        {
          oomph::Node *m = oldnodes[im];
          //			  if (m->nvalue()<n->nvalue()) continue;
          double dist = 0;
          for (unsigned di = 0; di < xn.size(); di++)
            dist += (xn[di] - m->position()[di]) * (xn[di] - m->position()[di]);
          if (dist < mindist)
          {
            bestnode = m;
            mindist = dist;
          }
        }
        //			std::cerr << "BESTDIST " << mindist << "  at " << xn[0] << ", " << xn[1] <<std::endl;
        //      continue;
      } // TODO
      if (boundary_max_dist > 0 && sqrt(mindist) > boundary_max_dist)
      {
        // Nothing is written for this node at all - it keeps whatever it was built with.
        unset_positions.push_back(std::vector<double>(xn.begin(), xn.end()));
        continue;
      }
      // Recorded before the blend, since it is the match this rank is offering the others.
      local_dist[in] = sqrt(mindist);

      double mindist2 = 1e40;
      oomph::Node *bestnode2 = NULL;
      for (unsigned im = 0; im < oldnodes.size(); im++)
      {
        oomph::Node *m = oldnodes[im];
        //		 if (n->nvalue()!=m->nvalue()) continue;
        if (m == bestnode)
          continue;
        double dist = 0;
        for (unsigned di = 0; di < xn.size(); di++)
          dist += (xn[di] - m->position()[di]) * (xn[di] - m->position()[di]);
        if (dist < mindist2)
        {
          mindist2 = dist;
          bestnode2 = m;
        }
      }
      if (!bestnode2)
      {
        mindist2 = mindist;
        bestnode2 = bestnode;
      }
      //			std::cerr << "	BESTDIST1 " << mindist << "  BESTDIST2 " << mindist2 << "  at " << xn[0] << ", " << xn[1] <<std::endl;
      mindist = sqrt(mindist);
      mindist2 = sqrt(mindist2);
      double lambda1 = (mindist > 1e-20 ? mindist2 / (mindist + mindist2) : 1);
      double lambda2 = (mindist > 1e-20 ? mindist / (mindist + mindist2) : 0);

      oomph::BoundaryNodeBase *bestbnode = dynamic_cast<oomph::BoundaryNodeBase *>(bestnode);
      oomph::BoundaryNodeBase *bestbnode2 = dynamic_cast<oomph::BoundaryNodeBase *>(bestnode2);
      oomph::BoundaryNodeBase *bnode = dynamic_cast<oomph::BoundaryNodeBase *>(n);
      //     std::cout << "   NODE AT " << n->x(0) << " " << n->x(1) << "   at " << lambda1 << " times " << bestnode->x(0) << "," << bestnode->x(1) << "   and  "  << lambda2 << " times " << bestnode2->x(0) << "," << bestnode2->x(1) << std::endl;
      if (!bestbnode || !bestbnode2 || !bnode)
      {
        throw_runtime_error("Found a node on a boundary that is not a boundary node");
      }

      //   oomph::Vector<double> xm=bestnode->position();
      for (unsigned int time_ind = 0; time_ind < n->time_stepper_pt()->ntstorage(); time_ind++)
      {
        // Skipped on the codim-2 pass: the per-boundary pass has already put properly interpolated
        // bulk values on this very node, and the blend below is not an interpolation.
        if (!only_interface_fields)
        {
          for (unsigned vi = 0; vi < field_map.size(); vi++)
          { // Do not interpolate lagrange multipiers
            //          std::cerr << "SETTING VALUE " << xm[0] << "," << xm[1]  << " :  " << time_ind << "  " << vi <<"  -> " << bestnode->value(time_ind,vi) << std::endl;
            if (field_map[vi] >= 0)
            {
              n->set_value(time_ind, vi, bestnode->value(time_ind, field_map[vi]) * lambda1 + bestnode2->value(time_ind, field_map[vi]) * lambda2);
            }
          }
        }
        for (auto interfield : inter_field_map)
        {
          int dest_i, src_i1, src_i2;
          if (!face_value_index(bnode, interfield.first, dest_i)) continue;
          if (!face_value_index(bestbnode, interfield.second, src_i1)) continue;
          if (!face_value_index(bestbnode2, interfield.second, src_i2)) continue;
          n->set_value(time_ind, dest_i, bestnode->value(time_ind, src_i1) * lambda1 + bestnode2->value(time_ind, src_i2) * lambda2);
        }
      }

      for (unsigned int time_ind = 1; time_ind < n->time_stepper_pt()->ntstorage(); time_ind++)
      {
        for (unsigned i = 0; i < xn.size(); i++)
          n->x(time_ind, i) = bestnode->x(time_ind, i) * lambda1 + bestnode2->x(time_ind, i) * lambda2;
      }

      if (this->interpolated_lagrangian_coordinates_at_remeshing) // Interpolate also the Lagrangian coordinates
        {
          if (static_cast<pyoomph::Node*>(n)->nlagrangian()!=static_cast<pyoomph::Node*>(bestnode)->nlagrangian())
          {
            throw_runtime_error("Cannot interpolate Lagrangian coordinates if the number of Lagrangian nodes is different");
          }                    
          for (unsigned int i = 0; i < static_cast<pyoomph::Node*>(n)->nlagrangian(); i++)
          {            
            double xl=static_cast<pyoomph::Node*>(bestnode)->lagrangian_position(i)*lambda1+static_cast<pyoomph::Node*>(bestnode2)->lagrangian_position(i)*lambda2;
            //std::cout << "SETTING LAGRANGIAN COORDINATE " << i << " from " << static_cast<pyoomph::Node*>(n)->xi(i) << " to "  << xl << std::endl;
            static_cast<pyoomph::Node*>(n)->xi(i)=xl;
          }
        }
    }

    // This whole routine is a two-nearest-node inverse-distance blend, which is not an
    // interpolation - it is not even linear-exact on a general mesh - and it is reached silently
    // whenever no boundary coordinate is defined. Say when it produced a match that is implausibly
    // far away, rather than letting a wrong value pass as a transferred one.
    const std::string where = (imesh ? imesh->get_full_domain_path()
                                     : this->get_full_domain_path() + "/" + this->get_boundary_name_or_index(bind));
    // Under distribution these counts describe this rank's share of the old boundary, not the
    // transfer: a node matched far away here is usually one that another rank has right next to an
    // old node of its own, and the pooling below is what decides. Reported globally afterwards.
    if (n_suspicious && !shared_across_ranks)
    {
      std::cout << "WARNING: interpolating '" << where
                << "' by nearest-node blending matched " << n_suspicious << " of " << newnodes.size()
                << " nodes to an old node further than " << suspicious_dist
                << " away (two element lengths; worst match " << worst_dist
                << "). Those values come from an unrelated part of the boundary. Assigning a zeta "
                << "coordinate along this boundary avoids the nearest-node path entirely."
                << std::endl;
    }
    if (!unset_positions.empty() && !shared_across_ranks)
    {
      std::cout << "WARNING: interpolating '" << where << "': " << unset_positions.size() << " of "
                << newnodes.size() << " nodes received NO value, because no old node lay within the "
                << "boundary_max_distance of " << boundary_max_dist << ". They keep whatever they "
                << "were built with. Nodes at: " << describe_node_positions(unset_positions) << std::endl;
    }
    } // end of "this rank holds part of the old boundary"

    if (shared_across_ranks)
      this->pool_boundary_interpolation_across_ranks(newnodes, local_dist, oldimesh,
                                                     (imesh ? imesh->get_full_domain_path()
                                                            : this->get_full_domain_path() + "/" + this->get_boundary_name_or_index(bind)));
  }

  // See declaration in mesh.hpp.
  void Mesh::pool_boundary_interpolation_across_ranks(const std::vector<oomph::Node *> &newnodes,
                                                      const std::vector<double> &local_dist,
                                                      Mesh *oldimesh, const std::string &where)
  {
#ifdef OOMPH_HAS_MPI
    MPI_Comm mc = this->get_problem()->communicator_pt()->mpi_comm();
    const int my_rank = this->get_problem()->communicator_pt()->my_rank();

    // Unlike the point-located transfer, every rank produces an answer for every node here - the
    // nearest of ITS old nodes, however far that is. So this is not "who found it" but "who found it
    // closest", and only that rank's blend may stand. MINLOC also settles a tie deterministically,
    // by the lower rank, which matters for the nodes on a partition boundary that several ranks hold
    // at the same distance.
    std::vector<double> best(newnodes.size(), 0.0);
    std::vector<int> owner(newnodes.size(), -1);
    {
      std::vector<double> mine(newnodes.size());
      std::vector<int> mine_rank(newnodes.size());
      for (unsigned k = 0; k < newnodes.size(); k++)
      {
        mine[k] = local_dist[k];
        mine_rank[k] = my_rank;
      }
      // MPI_DOUBLE_INT pairs, packed the way MPI_MINLOC wants them.
      std::vector<std::pair<double, int>> in(newnodes.size()), out(newnodes.size());
      for (unsigned k = 0; k < newnodes.size(); k++)
        in[k] = std::make_pair(mine[k], mine_rank[k]);
      if (!in.empty())
        MPI_Allreduce(&in[0], &out[0], (int)in.size(), MPI_DOUBLE_INT, MPI_MINLOC, mc);
      for (unsigned k = 0; k < newnodes.size(); k++)
      {
        best[k] = out[k].first;
        owner[k] = out[k].second;
      }
    }

    std::vector<double> weights(newnodes.size(), 0.0);
    unsigned n_unmatched = 0;
    for (unsigned k = 0; k < newnodes.size(); k++)
    {
      if (!std::isfinite(best[k]))
      {
        n_unmatched++; // no rank had a usable old node; the node keeps what it was built with
        continue;
      }
      weights[k] = (owner[k] == my_rank) ? 1.0 : 0.0;
    }
    this->pool_node_values_across_ranks(newnodes, weights);

    // Now that the closest match over ALL ranks is known, the "matched implausibly far away" test
    // finally means something. The threshold is the old interface's element size, which is itself
    // per-rank, so take the largest anybody saw.
    double old_elem_size = 0.0;
    if (oldimesh)
    {
      for (unsigned ie = 0; ie < oldimesh->nelement(); ie++)
      {
        oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(oldimesh->element_pt(ie));
        if (!fe || fe->nnode() < 2)
          continue;
        double d2 = 0.0;
        oomph::Node *a = fe->node_pt(0), *b = fe->node_pt(fe->nnode() - 1);
        for (unsigned di = 0; di < a->ndim(); di++)
          d2 += (a->x(di) - b->x(di)) * (a->x(di) - b->x(di));
        old_elem_size = std::max(old_elem_size, sqrt(d2));
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, &old_elem_size, 1, MPI_DOUBLE, MPI_MAX, mc);
    unsigned n_suspicious = 0;
    double worst = 0.0;
    if (old_elem_size > 0.0)
    {
      for (unsigned k = 0; k < newnodes.size(); k++)
      {
        if (!std::isfinite(best[k]))
          continue;
        worst = std::max(worst, best[k]);
        if (best[k] > 2.0 * old_elem_size)
          n_suspicious++;
      }
    }
    // Every rank has the same numbers, so only one of them says so.
    if (my_rank == 0 && (n_suspicious || n_unmatched))
    {
      if (n_suspicious)
        std::cout << "WARNING: interpolating '" << where << "' by nearest-node blending matched "
                  << n_suspicious << " of " << newnodes.size() << " nodes to an old node further than "
                  << 2.0 * old_elem_size << " away (two element lengths; worst match " << worst
                  << "), across all ranks. Those values come from an unrelated part of the boundary."
                  << std::endl;
      if (n_unmatched)
        std::cout << "WARNING: interpolating '" << where << "': " << n_unmatched << " of "
                  << newnodes.size() << " nodes received NO value on any rank. They keep whatever they "
                  << "were built with." << std::endl;
    }
#else
    (void)newnodes; (void)local_dist; (void)oldimesh; (void)where;
#endif
  }

  // Transfer nodal field values (and, if requested, Lagrangian coordinates) from mesh `from` to this
  // mesh, over the whole mesh (boundary_index<0) or restricted to one boundary (boundary_index>=0).
  // Unlike nodal_interpolate_along_boundary's nearest-node matching, this locates each of this mesh's
  // nodes within the `from` mesh by global (Eulerian or, if
  // interpolated_lagrangian_coordinates_at_remeshing, Lagrangian - via zeta_coordinate_type) position
  // using the point locator, and then evaluates/interpolates the `from` element's
  // shape functions at that local coordinate to obtain exact interpolated values, rather than picking
  // the value at a nearby existing node. As in the boundary variant, a field_map translates field
  // indices between the two mesh's JIT-compiled codes (identity if they are the same code),
  // and DG/DL/D0 (discontinuous) fields are not supported (throws if present).
  // See declaration in mesh.hpp. Collective, and deliberately so.
  bool Mesh::interpolation_is_shared_across_ranks(Mesh *from) const
  {
#ifdef OOMPH_HAS_MPI
    // The gate has to be something every rank answers the same way, since it decides whether this
    // rank enters the MPI_Allreduce below: the problem being distributed is a Problem-wide flag, and
    // so is the process count.
    Problem *prob = const_cast<Mesh *>(this)->get_problem();
    if (!prob || !prob->distributed() || !prob->communicator_pt() || prob->communicator_pt()->nproc() <= 1)
      return false;
    // The local answer is not: a rank holding no element of the source cannot say whether the source
    // is partitioned (an interface mesh it has no share of does not carry the flag), and a rank that
    // decided differently from the others would leave them in the pooling collective. Ask everybody.
    int local = (from && from->is_mesh_distributed() && !this->is_mesh_distributed()) ? 1 : 0;
    int any = local;
    MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, prob->communicator_pt()->mpi_comm());
    return any != 0;
#else
    (void)from;
    return false;
#endif
  }

  // See declaration in mesh.hpp.
  std::vector<double> Mesh::pool_node_values_across_ranks(const std::vector<oomph::Node *> &nodes,
                                                          std::vector<double> weights)
  {
#ifdef OOMPH_HAS_MPI
    MPI_Comm mc = this->get_problem()->communicator_pt()->mpi_comm();
    // Everything a transfer writes on a node, pre-multiplied by whether this rank filled it. Only
    // what it writes: a value it never touches is whatever the freshly built mesh carries, which is
    // the same number on every rank, so summing it would be harmless but pointless.
    std::vector<double> values;
    for (unsigned k = 0; k < nodes.size(); k++)
    {
      oomph::Node *n = nodes[k];
      const double have = weights[k];
      for (unsigned t = 0; t < n->time_stepper_pt()->ntstorage(); t++)
        for (unsigned vi = 0; vi < n->nvalue(); vi++)
          values.push_back(have * n->value(t, vi));
      for (unsigned t = 1; t < n->position_time_stepper_pt()->ntstorage(); t++)
        for (unsigned i = 0; i < n->ndim(); i++)
          values.push_back(have * n->x(t, i));
      if (this->interpolated_lagrangian_coordinates_at_remeshing)
      {
        pyoomph::Node *pn = static_cast<pyoomph::Node *>(n);
        for (unsigned i = 0; pn && i < pn->nlagrangian(); i++)
          values.push_back(have * pn->xi(i));
      }
    }
    if (!values.empty())
      MPI_Allreduce(MPI_IN_PLACE, &values[0], (int)values.size(), MPI_DOUBLE, MPI_SUM, mc);
    if (!weights.empty())
      MPI_Allreduce(MPI_IN_PLACE, &weights[0], (int)weights.size(), MPI_DOUBLE, MPI_SUM, mc);

    unsigned pos = 0;
    for (unsigned k = 0; k < nodes.size(); k++)
    {
      oomph::Node *n = nodes[k];
      const double w = weights[k];
      // Nobody had it: leave it exactly as it was, so that whatever the caller does with unplaced
      // nodes still sees them untouched.
      auto take = [&]() { return values[pos++]; };
      for (unsigned t = 0; t < n->time_stepper_pt()->ntstorage(); t++)
        for (unsigned vi = 0; vi < n->nvalue(); vi++)
        {
          double v = take();
          if (w > 0.0)
            n->set_value(t, vi, v / w);
        }
      for (unsigned t = 1; t < n->position_time_stepper_pt()->ntstorage(); t++)
        for (unsigned i = 0; i < n->ndim(); i++)
        {
          double v = take();
          if (w > 0.0)
            n->x(t, i) = v / w;
        }
      if (this->interpolated_lagrangian_coordinates_at_remeshing)
      {
        pyoomph::Node *pn = static_cast<pyoomph::Node *>(n);
        for (unsigned i = 0; pn && i < pn->nlagrangian(); i++)
        {
          double v = take();
          if (w > 0.0)
            pn->xi(i) = v / w;
        }
      }
    }
    return weights;
#else
    (void)nodes;
    return weights;
#endif
  }

  // Defined with the rest of the discontinuous-transfer helpers further down; needed here to address
  // the DL/D0 block of an element that also carries nodal DG fields.
  static unsigned dg_internal_data_offset(const JITFuncSpec_Table_FiniteElement_t *ft);

  // See declaration in mesh.hpp.
  unsigned Mesh::share_interpolation_across_ranks(Mesh *from, int boundary_index, bool interface_case,
                                                  const std::vector<bool> &completed_elements,
                                                  std::set<oomph::Node *> &completed_nodes,
                                                  std::set<oomph::Node *> &missing_nodes)
  {
#ifdef OOMPH_HAS_MPI
    // Not re-checked here: interpolation_is_shared_across_ranks() is itself collective, so asking it
    // a second time from a place only some ranks reach would be the very deadlock it prevents. The
    // caller has established it. The communicator is the Problem's - the source mesh may be one this
    // rank holds no element of, and this one was built after the last distribution and has none.
    MPI_Comm mc = this->get_problem()->communicator_pt()->mpi_comm();

    // The very order the transfer loop visits them in, so that entry k describes the same node on
    // every rank. That holds because this mesh is replicated: same elements, same order, same nodes.
    std::vector<oomph::Node *> nodes;
    {
      std::set<oomph::Node *> seen;
      for (unsigned int ie = 0; ie < this->nelement(); ie++)
      {
        BulkElementBase *deste = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
        for (unsigned int ine = 0; ine < deste->nnode(); ine++)
        {
          oomph::Node *n = deste->node_pt(ine);
          if (!node_is_in_scope(n, boundary_index, interface_case))
            continue;
          if (seen.insert(n).second)
            nodes.push_back(n);
        }
      }
    }

    std::vector<double> weights(nodes.size(), 0.0);
    for (unsigned k = 0; k < nodes.size(); k++)
      weights[k] = completed_nodes.count(nodes[k]) ? 1.0 : 0.0;
    const std::vector<double> node_ranks = this->pool_node_values_across_ranks(nodes, weights);

    // The element-centre transfer of the discontinuous fields, which fails and succeeds independently
    // of the nodes around it.
    //
    // Every internal Data allocate_discontinous_fields() laid out, in its order [DG spaces][DL][D0]
    // (src/elements.cpp). Counting DL and D0 alone would still START at internal data 0, i.e. inside
    // the DG block, as soon as an interface carries a nodal DG field: the DL/D0 values would never be
    // pooled and the leading DG ones would be pooled in their place.
    //
    // ndisc is 0 in every run today, and this loop is therefore dead: nodal_interpolate_from() below
    // refuses ANY mesh that carries a DG, DL or D0 field ("Cannot interpolate DG fields at
    // interfaces yet"), so it never gets as far as calling this. Instrumenting a distributed
    // D1-skeleton remesh confirmed it - the only meshes that reach here are the bulk and the
    // boundary interfaces, all with no internal data at all, and the skeleton itself never comes
    // through this route (it is rebuilt and refilled by _transfer_internal_facet_fields, see
    // pyoomph/meshes/interpolator.py). The indexing is kept correct for the day that gate is
    // narrowed again; it cannot be tested before then.
    std::vector<double> values, elem_weights;
    unsigned ndisc = 0;
    if (this->nelement())
    {
      BulkElementBase *e0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
      auto *ft = e0->get_jit_code()->get_func_table();
      ndisc = dg_internal_data_offset(ft) + ft->info_DL.numfields + ft->info_D0.numfields;
      // A DL block is only allocated where the element has DL "nodes" at all, so the static offsets
      // can overshoot on an element family that has none.
      if (ndisc > e0->ninternal_data())
        ndisc = e0->ninternal_data();
    }
    for (unsigned int ie = 0; ie < this->nelement() && ndisc; ie++)
    {
      double have = (ie < completed_elements.size() && completed_elements[ie]) ? 1.0 : 0.0;
      elem_weights.push_back(have);
      BulkElementBase *deste = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      for (unsigned d = 0; d < ndisc; d++)
      {
        oomph::Data *dat = deste->internal_data_pt(d);
        for (unsigned t = 0; t < dat->time_stepper_pt()->ntstorage(); t++)
          for (unsigned j = 0; j < dat->nvalue(); j++)
            values.push_back(have * dat->value(t, j));
      }
    }
    if (!values.empty())
      MPI_Allreduce(MPI_IN_PLACE, &values[0], (int)values.size(), MPI_DOUBLE, MPI_SUM, mc);
    if (!elem_weights.empty())
      MPI_Allreduce(MPI_IN_PLACE, &elem_weights[0], (int)elem_weights.size(), MPI_DOUBLE, MPI_SUM, mc);

    unsigned pos = 0;
    for (unsigned int ie = 0; ie < this->nelement() && ndisc; ie++)
    {
      double w = elem_weights[ie];
      BulkElementBase *deste = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      for (unsigned d = 0; d < ndisc; d++)
      {
        oomph::Data *dat = deste->internal_data_pt(d);
        for (unsigned t = 0; t < dat->time_stepper_pt()->ntstorage(); t++)
          for (unsigned j = 0; j < dat->nvalue(); j++)
          {
            double v = values[pos++];
            if (w > 0.0)
              dat->set_value(t, j, v / w);
          }
      }
    }

    // Placed by somebody, so it must not go to the nearest-node fallback - nor be counted as a
    // failure by the report at the end, which is about the transfer and not about this partition.
    unsigned rescued = 0;
    for (unsigned k = 0; k < nodes.size(); k++)
    {
      if (node_ranks[k] > 0.0 && !completed_nodes.count(nodes[k]))
      {
        completed_nodes.insert(nodes[k]);
        missing_nodes.erase(nodes[k]);
        rescued++;
      }
    }
    return rescued;
#else
    (void)from; (void)boundary_index; (void)interface_case; (void)completed_elements;
    (void)completed_nodes; (void)missing_nodes;
    return 0;
#endif
  }

  void Mesh::nodal_interpolate_from(Mesh *from, int boundary_index, bool use_boundary_coordinate, bool only_interface_fields)
  {
    this->interpolated_lagrangian_coordinates_at_remeshing=from->interpolated_lagrangian_coordinates_at_remeshing;
    auto old_setting=BulkElementBase::zeta_coordinate_type;
    if (this->interpolated_lagrangian_coordinates_at_remeshing) BulkElementBase::zeta_coordinate_type=1;
    // Asked before any return, because it is collective: every rank has to reach it, including the
    // ones that have nothing to do here.
    const bool shared_across_ranks = this->interpolation_is_shared_across_ranks(from);
    if (!this->nelement() || !from->nelement())
    {
      // A rank holding no element of the source still owns a full copy of the destination (that is
      // what makes this case possible at all), so it has to take part in the pooling below and
      // contribute nothing, or the ranks that do have something will wait for it forever.
      if (shared_across_ranks && this->nelement())
      {
        std::set<oomph::Node *> nothing_completed, nothing_missing;
        std::vector<bool> no_elements(this->nelement(), false);
        // The same interface_case the body derives below - it selects which nodes are in scope, so
        // the two have to agree or the ranks would pack buffers of different lengths.
        share_interpolation_across_ranks(from, boundary_index,
                                         (dynamic_cast<InterfaceMesh *>(this) && boundary_index >= 0),
                                         no_elements, nothing_completed, nothing_missing);
      }
      BulkElementBase::zeta_coordinate_type = old_setting;
      return;
    }
    BulkElementBase *my_be0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    BulkElementBase *from_be0 = dynamic_cast<BulkElementBase *>(from->element_pt(0));
    auto *my_ci = my_be0->get_jit_code();
    auto *from_ci = from_be0->get_jit_code();
    auto *my_ft = my_ci->get_func_table();
    auto *from_ft = from_ci->get_func_table();
    std::vector<int> field_map;
    std::vector<int> field_map_D0;


    bool has_dg=false;
    for (unsigned int si=0;si<my_ft->num_present_dg_spaces;si++)
    {
      auto * space_info=my_ft->present_dg_spaces[si];
      if (space_info->numfields)
      {
        has_dg=true;
        break;
      }
    }

    // This refuses every discontinuous field, DL and D0 included, so the DL/D0 transfer further down
    // and the discontinuous pooling in share_interpolation_across_ranks() are both unreachable. That
    // was not always so: until 41b438f2 ("Completed refactoring of the DG fields") the test was on
    // the nodal DG spaces alone, and a DL or D0 field did travel through a remesh. Widening it here
    // turned that into a hard error, which is where it stands - tests/test_mesh_point_locator.py
    // pins the refusal so that lifting it is a deliberate act, and the code below is kept correct
    // for that day rather than deleted.
    //
    // discontinuous_fields_need_no_transfer is the one way past it, and it is not a lifting of the
    // limitation: it says the destination recomputes those fields itself, so skipping them loses
    // nothing. Without it a domain carrying a single D0 field - a DisjunctDomainMarker's component
    // numbering, say - could not be remeshed at all.
    if (!this->discontinuous_fields_need_no_transfer &&
        (has_dg || my_ft->info_DL.numfields || my_ft->info_D0.numfields))
    {
      throw_runtime_error("Cannot interpolate DG fields at interfaces yet");
    }

    unsigned ncontfields=0;
    for (unsigned int si=0;si<my_ft->num_present_continuous_spaces;si++)
    {
      auto * space_info=my_ft->present_continuous_spaces[si];
      ncontfields+=space_info->numfields_basebulk;
    }
    field_map.resize(ncontfields);

    if (my_ci != from_ci)
    {
      if (my_be0->dim() != from_be0->dim())
      {
        throw_runtime_error("Cannot interpolate meshes of different element dimension");
      }
      if (my_be0->nodal_dimension() != from_be0->nodal_dimension())
      {
        throw_runtime_error("Cannot interpolate meshes of different nodal dimension");
      }
      for (unsigned int i = 0; i < field_map.size(); i++)
      {
        field_map[i] = -1;
        // Iterate over the fields and find the same name

        

        std::string name2find;
        unsigned int accu=0;
        for (unsigned int si=0;si<my_ft->num_present_continuous_spaces;si++)
        {
          auto * space_info=my_ft->present_continuous_spaces[si];
          if (i<space_info->numfields_basebulk+accu)
          {
            name2find=space_info->fieldnames[i-accu];
            break;
          }
          accu+=space_info->numfields_basebulk;
        }

        accu=0;
        for (unsigned int si=0;si<from_ft->num_present_continuous_spaces;si++)
        {
          auto * space_info=from_ft->present_continuous_spaces[si];
          for (unsigned int j = 0; j < space_info->numfields_basebulk; j++)
          {
            if (std::string(space_info->fieldnames[j]) == name2find)
            {
              field_map[i] = j + accu;
              break;
            }
          }
          if (field_map[i]>=0) break;
          accu+=space_info->numfields_basebulk;
        }
      }
    }
    else
    {
      for (unsigned int i = 0; i < field_map.size(); i++)
      {
        field_map[i] = i;
      } // Identity
    }

    std::map<unsigned, unsigned> inter_field_map;
    std::map<unsigned, std::string> old_inter_field_space;

    if (my_ft && from_ft)
    {
      std::map<unsigned, std::string> my_interface_dofs;
      for (unsigned int si=0;si<my_ft->num_present_continuous_spaces;si++)
      {
        auto * space_info=my_ft->present_continuous_spaces[si];
        for (unsigned int i = 0; i < space_info->numfields-space_info->numfields_basebulk; i++)
        {
          std::string name2find = space_info->fieldnames[i+space_info->numfields_basebulk];
          my_interface_dofs[space_info->interface_dof_indices[i]] = name2find;
        }
      }

      std::map<std::string, unsigned> from_interface_dofs;      
      std::map<unsigned, std::string> from_interface_spaces;

      for (unsigned int si=0;si<from_ft->num_present_continuous_spaces;si++)
      {
        auto * space_info=from_ft->present_continuous_spaces[si];
        for (unsigned int i = 0; i < space_info->numfields-space_info->numfields_basebulk; i++)
        {
          std::string name2find = space_info->fieldnames[i+space_info->numfields_basebulk];
          from_interface_dofs[name2find] = space_info->interface_dof_indices[i];
          from_interface_spaces[from_interface_dofs[name2find]] = space_info->space_name;
        }
      }

      for (const auto& my : my_interface_dofs)
      {
        if (from_interface_dofs.count(my.second))
        {
          inter_field_map[my.first] = from_interface_dofs[my.second]; // Map interface field index
          old_inter_field_space[my.first] = from_interface_spaces[inter_field_map[my.first]];
        }
      }
    }


    std::set<oomph::Node *> completed_nodes;
    std::set<oomph::Node *> missing_nodes;

    // Which coordinate space the location happens in. Note this is NOT what the naming suggests:
    // zeta_coordinate_type defaults to 0 = Lagrangian, and is flipped to Eulerian only when
    // interpolated_lagrangian_coordinates_at_remeshing is set. That is deliberate - in the default
    // case prepare_interpolation() has just reset the OLD mesh's Lagrangian coordinates to its
    // Eulerian ones (mesh.cpp: set_lagrangian_nodal_coordinates), so locating in Lagrangian space
    // is locating in Eulerian space; when the Lagrangian coordinates are instead interpolated they
    // are no longer a copy of x, and the location has to use x explicitly.
    LocatorSetup lsetup;
    lsetup.space = (this->interpolated_lagrangian_coordinates_at_remeshing ? LocatorSpace::Eulerian : LocatorSpace::Lagrangian);
    const bool interface_case = (dynamic_cast<InterfaceMesh *>(this) && boundary_index >= 0);
    // With a boundary coordinate the interface is a 1d chart and the match is an exact inversion of
    // it. Without one, the match is the closest point on the old interface geometry instead: the
    // locator sees a codimension-1 source in the position space and switches to projection by
    // itself. That is what lets a 2d interface in 3d work at all, since no chart exists for it.
    const bool by_zeta = (interface_case && use_boundary_coordinate);
    if (by_zeta)
    {
      lsetup.space = LocatorSpace::BoundaryZeta;
      lsetup.boundary_index = boundary_index;
      // A closed loop is periodic in zeta; the period comes from the bulk mesh the boundary belongs
      // to, which is where the assignment recorded it.
      Mesh *bulk_of_this = dynamic_cast<InterfaceMesh *>(this)->get_bulk_mesh();
      const double period = (bulk_of_this ? bulk_of_this->get_boundary_zeta_period(boundary_index) : 0.0);
      if (period > 0.0)
        lsetup.period.assign(1, period);
    }
    {
      // Name the boundary when there is one. Two calls land on the same BULK mesh - the bulk pass
      // with boundary_index < 0, and one pass per boundary that has no interface mesh of its own -
      // and without the name they print identically, which reads as the same work being done twice.
      std::string what = this->get_full_domain_path();
      if (boundary_index >= 0 && !interface_case)
        what += "/" + this->get_boundary_name_or_index((unsigned)boundary_index) + " (boundary nodes only)";
      else if (boundary_index < 0)
        what += " (interior nodes only)";
      std::string how;
      if (by_zeta)
        how = " by its zeta coordinate";
      else if (interface_case)
        how = " by projection onto the old interface";
      std::cout << "Interpolating " << what << " from " << from->get_full_domain_path() << how << std::endl;
    }

    // Pre-locate every node this routine is about to visit, in one batch. Collected in exactly the
    // order and with exactly the filtering of the transfer loop below, so the two agree on which
    // nodes exist; grouped by destination element so the locator's walk can seed each query from
    // the previous match instead of returning to the tree.
    std::map<oomph::Node *, std::pair<BulkElementBase *, oomph::Vector<double>>> prelocated;
    std::unique_ptr<MeshPointLocator> locator;
    {
      std::vector<double> qcoords;
      std::vector<unsigned> qgroups;
      std::vector<oomph::Node *> qnodes;
      std::set<oomph::Node *> seen;
      unsigned qdim = 0;

      for (unsigned int ie = 0; ie < this->nelement(); ie++)
      {
        BulkElementBase *deste = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
        for (unsigned int ine = 0; ine < deste->nnode(); ine++)
        {
          oomph::Node *n = deste->node_pt(ine);
          if (!node_is_in_scope(n, boundary_index, interface_case))
            continue;
          if (seen.count(n))
            continue;
          seen.insert(n);

          oomph::Vector<double> xnode = n->position();
          if (by_zeta)
          {
            xnode.resize(deste->dim());
            n->get_coordinates_on_boundary(boundary_index, xnode);
          }
          if (!qdim)
            qdim = xnode.size();
          for (unsigned d = 0; d < qdim; d++)
            qcoords.push_back(d < xnode.size() ? xnode[d] : 0.0);
          qgroups.push_back(ie);
          qnodes.push_back(n);
        }
      }

      if (!qnodes.empty())
      {
        const auto t0 = std::chrono::steady_clock::now();
        locator.reset(new MeshPointLocator(from, lsetup));
        const auto t1 = std::chrono::steady_clock::now();
        LocationSet located = locator->locate_batch(qcoords, qnodes.size(), &qgroups);
        const auto t2 = std::chrono::steady_clock::now();
        if (report_interpolation_timing)
        {
          std::cout << "  [locator] " << qnodes.size() << " points: index "
                    << std::chrono::duration<double>(t1 - t0).count() * 1000.0 << " ms, locate "
                    << std::chrono::duration<double>(t2 - t1).count() * 1000.0 << " ms ("
                    << located.search_statistics() << ", " << locator->affine_fraction() << ")" << std::endl;
        }
        BulkElementBase *el = NULL;
        std::vector<double> sloc;
        std::vector<unsigned> zeta_missed;
        for (unsigned i = 0; i < qnodes.size(); i++)
        {
          if (located.resolve_local(i, el, sloc))
          {
            oomph::Vector<double> sv(sloc.size());
            for (unsigned d = 0; d < sloc.size(); d++)
              sv[d] = sloc[d];
            prelocated[qnodes[i]] = std::make_pair(el, sv);
          }
          else if (by_zeta)
          {
            zeta_missed.push_back(i);
          }
        }

        // Nodes zeta could not place get a second chance by PROJECTION, before anything falls
        // through to the nearest-node blend.
        //
        // zeta is a chart, and the old and the new mesh only agree on it where both cover the same
        // range. At the end of a boundary - a corner where two differently named boundaries meet -
        // the new mesh can reach a zeta the old one never had, and every node there is then
        // unlocatable however good the locator is. That is not a defect in the chart so much as a
        // property of charts. The geometry, on the other hand, is still there to be projected onto,
        // and a closest point on the old interface is a far better answer than a blend of the two
        // nearest nodes.
        if (!zeta_missed.empty())
        {
          LocatorSetup psetup;
          psetup.space = (this->interpolated_lagrangian_coordinates_at_remeshing ? LocatorSpace::Eulerian
                                                                                 : LocatorSpace::Lagrangian);
          std::vector<double> pcoords;
          unsigned pdim = 0;
          for (unsigned k : zeta_missed)
          {
            oomph::Vector<double> xn = qnodes[k]->position();
            if (!pdim)
              pdim = xn.size();
            for (unsigned d = 0; d < pdim; d++)
              pcoords.push_back(d < xn.size() ? xn[d] : 0.0);
          }
          try
          {
            MeshPointLocator plocator(from, psetup);
            LocationSet plocated = plocator.locate_batch(pcoords, zeta_missed.size());
            unsigned rescued = 0;
            for (unsigned k = 0; k < zeta_missed.size(); k++)
            {
              if (!plocated.resolve_local(k, el, sloc))
                continue;
              oomph::Vector<double> sv(sloc.size());
              for (unsigned d = 0; d < sloc.size(); d++)
                sv[d] = sloc[d];
              prelocated[qnodes[zeta_missed[k]]] = std::make_pair(el, sv);
              rescued++;
            }
            if (rescued)
            {
              std::cout << "  " << rescued << " of " << zeta_missed.size()
                        << " node(s) that the zeta coordinate could not place were located by "
                        << "projecting onto the old interface instead." << std::endl;
            }
          }
          catch (...)
          {
            // The source may not admit a projection locator at all (equal dimensions, say). Leaving
            // these unplaced is no worse than before.
          }
        }
      }
    }

    // shared_across_ranks, asked once at the top of this function, says that we are transferring out
    // of a distributed mesh into a replicated one. This rank can then only place what falls into its
    // own share of the old mesh; everything else is another rank's to place, not a failure, so it
    // must neither be reported per node here nor blended from local nodes below - the ranks pool
    // what each of them found first (share_interpolation_across_ranks).
    std::vector<bool> completed_elements(this->nelement(), false);

    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *deste = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      for (unsigned int ine = 0; ine < deste->nnode(); ine++)
      {
        oomph::Node *n = deste->node_pt(ine);
        if (!node_is_in_scope(n, boundary_index, interface_case))
          continue;
        if (completed_nodes.count(n) || missing_nodes.count(n))
          continue;

        oomph::Vector<double> xnode = n->position();
        if (by_zeta)
        {
          xnode.resize(deste->dim());
          n->get_coordinates_on_boundary(boundary_index, xnode);
        }
        oomph::Vector<double> s(xnode.size(), 0.5 * (deste->s_min() + deste->s_max()));
        BulkElementBase *srcelem = NULL;

        auto pl = prelocated.find(n);
        if (pl != prelocated.end())
        {
          srcelem = pl->second.first;
          s = pl->second.second;
        }
        if (!srcelem)
        {
          if (boundary_index<0 && !shared_across_ranks) std::cerr << "MISSING_BULKONLY_ELEM_AT\t" << xnode[0] << "\t" << xnode[1] << "  " << completed_nodes.size() * 100.0 / this->nnode() << " % done" << std::endl;
          missing_nodes.insert(n);
          continue;
        }

        std::vector<double> shift(deste->nodal_dimension(), 0.0);
        for (unsigned int i = 0; i < deste->nodal_dimension() && !only_interface_fields; i++)
        {
          shift[i] = n->x(i) - srcelem->interpolated_x(s, i);
          //         std::cout << "SHIFT " << i << "  " << shift[i] << " WITH BOUND IND " << boundary_index << std::endl;
        }
        for (unsigned int i = 0; i < deste->nodal_dimension() && !only_interface_fields; i++)
        {
          for (unsigned int time_ind = 1; time_ind < n->position_time_stepper_pt()->ntstorage(); time_ind++)
          {
            n->x(time_ind, i) = srcelem->interpolated_x(time_ind, s, i) + shift[i];
          }
        }

        if (this->interpolated_lagrangian_coordinates_at_remeshing && !only_interface_fields) // Interpolate also the Lagrangian coordinates
        {
          if (srcelem->nlagrangian()!=deste->nlagrangian())
          {
            throw_runtime_error("Cannot interpolate Lagrangian coordinates if the number of Lagrangian nodes is different");
          }                    
          for (unsigned int i = 0; i < srcelem->nlagrangian(); i++)
          {            
            double xl=srcelem->interpolated_xi(s,i);
            //std::cout << "SETTING LAGRANGIAN COORDINATE " << i << " from " << static_cast<pyoomph::Node*>(n)->xi(i) << " to "  << xl << std::endl;
            static_cast<pyoomph::Node*>(n)->xi(i)=xl;
          }
        }

        for (unsigned int time_ind = 0; time_ind < n->time_stepper_pt()->ntstorage(); time_ind++)
        {
          oomph::Vector<double> vals;
          if (!only_interface_fields)
          {
            srcelem->get_interpolated_values(time_ind, s, vals);
          }
          for (unsigned int vi = 0; vi < vals.size(); vi++)
          {
            if (field_map[vi] >= 0)
            {
              n->set_value(time_ind, vi, vals[field_map[vi]]);
            }
          }

          for (auto interfield : inter_field_map)
          {
            int dest_i = dynamic_cast<oomph::BoundaryNodeBase *>(n)->index_of_first_value_assigned_by_face_element(interfield.first);
            double val = dynamic_cast<pyoomph::InterfaceElementBase *>(srcelem)->get_interpolated_interface_field(s, interfield.second, old_inter_field_space[interfield.first], time_ind);
            n->set_value(time_ind, dest_i, val);
          }
        }

        completed_nodes.insert(n);
      }
      // TODO: Internal data
      if ((my_ft->info_DL.numfields || my_ft->info_D0.numfields) && !only_interface_fields)
      {
        auto *ts = deste->internal_data_pt(0)->time_stepper_pt();
        // Find the elem in the center
        oomph::Vector<double> dmpt = deste->get_Eulerian_midpoint_from_local_coordinate(); // TODO: Lagrangian?

        oomph::Vector<double> s(dmpt.size(), 0.5 * (deste->s_min() + deste->s_max()));
        BulkElementBase *srcelem = NULL;

        // The element-centre query for DL/D0. One point per destination element, so it is not
        // batched with the nodal pass above; it reuses the same locator, which is where the cost
        // sits (the index is built once, not once per query). It can still be absent here when no
        // node was in scope at all - an element-wise-only transfer - so build it on demand.
        if (!locator)
          locator.reset(new MeshPointLocator(from, lsetup));
        {
          std::vector<double> centre(dmpt.size());
          for (unsigned d = 0; d < dmpt.size(); d++)
            centre[d] = dmpt[d];
          LocationSet one = locator->locate_batch(centre, 1);
          std::vector<double> sloc;
          if (one.resolve_local(0, srcelem, sloc))
          {
            s.resize(sloc.size());
            for (unsigned d = 0; d < sloc.size(); d++)
              s[d] = sloc[d];
          }
          else
          {
            srcelem = NULL;
          }
        }
        if (!srcelem)
        {
          if (boundary_index<0 && !shared_across_ranks) std::cerr << "MISSING_BULKONLY_ELEM_AT\t" << dmpt[0] << "\t" << dmpt[1] << "  INTERNAL CENTER " << ie * 100.0 / this->nelement() << " % done" << std::endl;
          continue;
        }
        completed_elements[ie] = true;
        // Interpolate all D0 fields
        if (my_ft->info_D0.numfields != from_ft->info_D0.numfields)
        {
          throw_runtime_error("TODO: Field mapping if D0 spaces are different"); // TODO: Field mapping
        }
        if (my_ft->info_DL.numfields != from_ft->info_DL.numfields)
        {
          throw_runtime_error("TODO: Field mapping if DL spaces are different"); // TODO: Field mapping
        }

        // Same offset as in share_interpolation_across_ranks(): allocate_discontinous_fields() lays
        // the internal data out as [DG spaces][DL][D0], so addressing the DL block from index 0
        // would write into the leading DG data instead. Unreachable while the gate at the top of
        // this function refuses DL/D0 outright, and so untested - fixed anyway, because the two
        // places have to agree the day it is lifted.
        const unsigned my_dg_off = dg_internal_data_offset(my_ft);
        for (unsigned int time_ind = 0; time_ind < ts->ntstorage(); time_ind++)
        {
          if (my_ft->info_D0.numfields)
          {
            oomph::Vector<double> vals;
            srcelem->get_interpolated_fields_D0(s, vals, time_ind);
            for (unsigned int vi = 0; vi < vals.size(); vi++)
            {
              deste->internal_data_pt(my_dg_off + my_ft->info_DL.numfields + vi)->set_value(time_ind, 0, vals[vi]); // TODO: Field mapping
            }
          }
          if (my_ft->info_DL.numfields)
          {
            oomph::Vector<double> vals;
            srcelem->get_interpolated_fields_DL(s, vals, time_ind);
            for (unsigned int vi = 0; vi < vals.size(); vi++)
            {
              oomph::Data *dl = deste->internal_data_pt(my_dg_off + vi);
              dl->set_value(time_ind, 0, vals[vi]); // TODO: Field mapping
              for (unsigned int j = 1; j < dl->nvalue(); j++)
              {
                dl->set_value(time_ind, j, 0); // TODO: Field mapping, slopes!
              }
            }
          }
        }

        // throw_runtime_error("TODO: DL data interpolation");
      }
    }

    // Pool what each rank could place, before anything falls through to the blend below: a node this
    // rank could not find is usually one that simply lives in another rank's share of the old mesh,
    // and blending it from local nodes would produce a confident wrong value that the pooling could
    // no longer tell from a real one.
    if (shared_across_ranks)
    {
      unsigned rescued = share_interpolation_across_ranks(from, boundary_index, interface_case,
                                                          completed_elements, completed_nodes, missing_nodes);
      if (rescued && report_interpolation_timing)
        std::cout << "  [mpi] " << rescued << " node(s) were transferred by another rank" << std::endl;
    }

    // Handle the nodes which where not found by nearest nodes.
    //
    // Reaching here at all means locate_zeta could not place the node in the source mesh, and what
    // follows is a two-nearest-node inverse-distance blend - a fallback of much lower quality than
    // the shape-function evaluation above, and quadratic in the mesh size on top. It used to happen
    // silently for boundaries (the cerr below is guarded by boundary_index<0), so count it and
    // report once at the end.
    unsigned n_fallback = 0;
    std::vector<std::vector<double>> unset_positions, fallback_positions;

    // Source nodes for the fallback below. An INTERFACE mesh has no node list of its own - its nodes
    // belong to the bulk and are reachable only through its elements - so from->nnode() is 0 there
    // and the nearest-node search found nothing at all, leaving those nodes with no value rather
    // than a poor one. Gather them from the elements when the list is empty.
    std::vector<oomph::Node *> source_nodes;
    if (from->nnode())
    {
      source_nodes.reserve(from->nnode());
      for (unsigned mi = 0; mi < from->nnode(); mi++)
        source_nodes.push_back(from->node_pt(mi));
    }
    else
    {
      std::set<oomph::Node *> uniq;
      for (unsigned ie = 0; ie < from->nelement(); ie++)
      {
        oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(from->element_pt(ie));
        if (!fe)
          continue;
        for (unsigned in = 0; in < fe->nnode(); in++)
          uniq.insert(fe->node_pt(in));
      }
      source_nodes.assign(uniq.begin(), uniq.end());
    }

    // Under a distributed source the search below must not be answered from this rank's share alone.
    // Nothing above could place these nodes - they lie outside the old geometry on EVERY rank, so
    // the pooling had nothing to hand over - and each rank would then blend from whatever piece of
    // the old mesh it happens to hold, with the re-distribution keeping the owner's copy. That made
    // the answer a function of the partition: on the coalescence bridge, exactly 1.0 serially and
    // 0.758 at four ranks, which was the whole of the drift measured in
    // dev_docs/axisymm_reconnection_coalescence_4.md. So the two nearest source nodes are found
    // GLOBALLY here, which reproduces the serial answer by construction.
    //
    // Halo copies are dropped first, or the same physical source node would be offered by two ranks
    // and could be picked as both the first and the second nearest.
    std::map<oomph::Node *, std::vector<double>> global_blend;
    std::map<oomph::Node *, std::pair<double, double>> global_lambda;
#ifdef OOMPH_HAS_MPI
    if (shared_across_ranks)
    {
      {
        std::vector<oomph::Node *> owned;
        owned.reserve(source_nodes.size());
        for (oomph::Node *m : source_nodes)
          if (!m->is_halo())
            owned.push_back(m);
        source_nodes.swap(owned);
      }

      MPI_Comm mc = this->get_problem()->communicator_pt()->mpi_comm();
      const int myrank = this->get_problem()->communicator_pt()->my_rank();

      // The very order share_interpolation_across_ranks() walks, so that entry k is the same node on
      // every rank. missing_nodes cannot be used for this: it is a set of POINTERS, ordered by the
      // addresses the allocator happened to hand out, which differ from rank to rank.
      std::vector<oomph::Node *> todo;
      {
        std::set<oomph::Node *> seen;
        for (unsigned int ie = 0; ie < this->nelement(); ie++)
        {
          BulkElementBase *deste = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
          for (unsigned int ine = 0; ine < deste->nnode(); ine++)
          {
            oomph::Node *nn = deste->node_pt(ine);
            if (!node_is_in_scope(nn, boundary_index, interface_case))
              continue;
            if (!seen.insert(nn).second)
              continue;
            if (missing_nodes.count(nn) && !completed_nodes.count(nn))
              todo.push_back(nn);
          }
        }
      }

      // One flat buffer per winner, laid out per node as
      //   [have][is_boundary_node][nlagrangian] [ntstorage x field_map] [per interface field: valid,
      //   ntstorage values] [(position ntstorage - 1) x ndim] [nlagrangian]
      // The destination mesh is replicated, so every rank computes the same strides.
      const unsigned nfm = field_map.size(), ninter = inter_field_map.size();
      const unsigned N = todo.size();
      std::vector<unsigned> off(N + 1, 0), ntst(N, 0), post(N, 0), ndimn(N, 0), nlag(N, 0);
      for (unsigned k = 0; k < N; k++)
      {
        oomph::Node *nn = todo[k];
        ntst[k] = nn->time_stepper_pt()->ntstorage();
        post[k] = nn->position_time_stepper_pt()->ntstorage();
        ndimn[k] = nn->ndim();
        nlag[k] = static_cast<pyoomph::Node *>(nn)->nlagrangian();
        off[k + 1] = off[k] + 3 + ntst[k] * nfm + ninter * (1 + ntst[k]) +
                     (post[k] ? (post[k] - 1) * ndimn[k] : 0) + nlag[k];
      }
      const unsigned total = off[N];

      // Each rank's own two nearest, by the same rule the serial search below uses: strictly closer
      // wins, so among equals the first one visited is kept.
      std::vector<oomph::Node *> best1(N, NULL), best2(N, NULL);
      std::vector<double> dd1(N, 1e40), dd2(N, 1e40);
      for (unsigned k = 0; k < N; k++)
      {
        oomph::Vector<double> xnode = todo[k]->position();
        for (oomph::Node *m : source_nodes)
        {
          oomph::Vector<double> xm = m->position();
          double dist = 0;
          for (unsigned di = 0; di < xm.size(); di++)
            dist += (xnode[di] - xm[di]) * (xnode[di] - xm[di]);
          if (dist < dd1[k])
          {
            dd2[k] = dd1[k];
            best2[k] = best1[k];
            dd1[k] = dist;
            best1[k] = m;
          }
          else if (dist < dd2[k])
          {
            dd2[k] = dist;
            best2[k] = m;
          }
        }
      }

      // Two MINLOC rounds. The globally nearest node is somebody's local nearest; the globally
      // second nearest is then either the winner's local second or another rank's local nearest, so
      // offering exactly that in the second round is enough. MINLOC breaks a tie by the lower rank,
      // which is what makes the winner unique.
      struct DistRank { double v; int r; };
      std::vector<DistRank> cand(N), win1(N), win2(N);
      for (unsigned k = 0; k < N; k++) { cand[k].v = dd1[k]; cand[k].r = myrank; }
      if (N)
        MPI_Allreduce(&cand[0], &win1[0], (int)N, MPI_DOUBLE_INT, MPI_MINLOC, mc);
      for (unsigned k = 0; k < N; k++)
      {
        cand[k].v = (win1[k].r == myrank ? dd2[k] : dd1[k]);
        cand[k].r = myrank;
      }
      if (N)
        MPI_Allreduce(&cand[0], &win2[0], (int)N, MPI_DOUBLE_INT, MPI_MINLOC, mc);

      std::vector<double> buf(2 * total, 0.0);
      for (unsigned k = 0; k < N; k++)
      {
        for (unsigned w = 0; w < 2; w++)
        {
          const int winner = (w == 0 ? win1[k].r : win2[k].r);
          const double wd = (w == 0 ? win1[k].v : win2[k].v);
          if (winner != myrank || wd > 1e39)
            continue;
          oomph::Node *m = (w == 0 ? best1[k] : (win1[k].r == myrank ? best2[k] : best1[k]));
          if (!m)
            continue;
          auto *mb = dynamic_cast<oomph::BoundaryNodeBase *>(m);
          pyoomph::Node *mp = static_cast<pyoomph::Node *>(m);
          const unsigned mts = m->time_stepper_pt()->ntstorage();
          const unsigned mpts = m->position_time_stepper_pt()->ntstorage();
          double *pw = &buf[w * total + off[k]];
          unsigned q = 0;
          pw[q++] = 1.0;
          pw[q++] = (mb ? 1.0 : 0.0);
          pw[q++] = (double)mp->nlagrangian();
          for (unsigned t = 0; t < ntst[k]; t++)
            for (unsigned vi = 0; vi < nfm; vi++, q++)
              if (field_map[vi] >= 0 && (unsigned)field_map[vi] < m->nvalue() && t < mts)
                pw[q] = m->value(t, field_map[vi]);
          for (auto interfield : inter_field_map)
          {
            const int src_i = (mb ? mb->index_of_first_value_assigned_by_face_element(interfield.second) : -1);
            pw[q++] = (src_i >= 0 ? 1.0 : 0.0);
            for (unsigned t = 0; t < ntst[k]; t++, q++)
              if (src_i >= 0 && t < mts)
                pw[q] = m->value(t, src_i);
          }
          for (unsigned t = 1; t < post[k]; t++)
            for (unsigned i = 0; i < ndimn[k]; i++, q++)
              if (t < mpts && i < m->ndim())
                pw[q] = m->x(t, i);
          for (unsigned i = 0; i < nlag[k]; i++, q++)
            if (i < mp->nlagrangian())
              pw[q] = mp->lagrangian_position(i);
        }
      }
      if (!buf.empty())
        MPI_Allreduce(MPI_IN_PLACE, &buf[0], (int)buf.size(), MPI_DOUBLE, MPI_SUM, mc);

      for (unsigned k = 0; k < N; k++)
      {
        if (buf[off[k]] <= 0.0)
          continue; // no rank holds a single source node: the node stays unset, as it did serially
        const unsigned stride = off[k + 1] - off[k];
        std::vector<double> pk(2 * stride, 0.0);
        std::copy(buf.begin() + off[k], buf.begin() + off[k + 1], pk.begin());
        double m1 = sqrt(win1[k].v), m2;
        if (buf[total + off[k]] > 0.0)
        {
          std::copy(buf.begin() + total + off[k], buf.begin() + total + off[k + 1], pk.begin() + stride);
          m2 = sqrt(win2[k].v);
        }
        else
        {
          // Exactly one source node in the whole (distributed) old mesh - the serial code's
          // bestnode2 = bestnode.
          std::copy(pk.begin(), pk.begin() + stride, pk.begin() + stride);
          m2 = m1;
        }
        global_lambda[todo[k]] = std::make_pair(m1 > 1e-20 ? m2 / (m1 + m2) : 1.0,
                                                m1 > 1e-20 ? m1 / (m1 + m2) : 0.0);
        global_blend[todo[k]] = pk;
      }
    }
#endif

    for (oomph::Node *n : missing_nodes)
    {
      if (completed_nodes.count(n))
        continue;
      n_fallback++;
      {
        oomph::Vector<double> xf = n->position();
        fallback_positions.push_back(std::vector<double>(xf.begin(), xf.end()));
      }
      oomph::Vector<double> xnode = n->position();
      if (boundary_index<0) std::cerr << "FOUND UNTREATED BULK NODE AT\t" << xnode[0] << "\t" << xnode[1] << std::endl;
      // These are the nodes no element of the old mesh contains, which for a COALESCENCE is exactly
      // the fresh bridge: it is built where there was no liquid at all, so it cannot be located and
      // the located-node branch above never sees it. All they can get is the blend below.

      // Distributed source: the two nearest source nodes were found globally above, and what is
      // applied here is the winners' data rather than this rank's local best guess. Same arithmetic
      // as the serial branch below, read out of the pooled buffer instead of off two node pointers.
      if (shared_across_ranks)
      {
        auto gb = global_blend.find(n);
        if (gb == global_blend.end())
        {
          oomph::Vector<double> xn = n->position();
          unset_positions.push_back(std::vector<double>(xn.begin(), xn.end()));
          continue;
        }
        const unsigned stride = gb->second.size() / 2;
        const double *P1 = &gb->second[0];
        const double *P2 = &gb->second[stride];
        const double l1 = global_lambda[n].first, l2 = global_lambda[n].second;
        const unsigned nts = n->time_stepper_pt()->ntstorage();
        const unsigned pts = n->position_time_stepper_pt()->ntstorage();
        const unsigned nd = n->ndim(), nl = static_cast<pyoomph::Node *>(n)->nlagrangian();
        auto *nb = dynamic_cast<oomph::BoundaryNodeBase *>(n);
        const bool both_boundary = (nb && P1[1] > 0.0 && P2[1] > 0.0);
        unsigned q = 3;
        for (unsigned t = 0; t < nts; t++)
          for (unsigned vi = 0; vi < field_map.size(); vi++, q++)
            if (!only_interface_fields && field_map[vi] >= 0 && vi < n->nvalue())
              n->set_value(t, vi, P1[q] * l1 + P2[q] * l2);
        for (auto interfield : inter_field_map)
        {
          const bool valid = (both_boundary && P1[q] > 0.0 && P2[q] > 0.0);
          q++;
          const int dest_i = (valid ? nb->index_of_first_value_assigned_by_face_element(interfield.first) : -1);
          for (unsigned t = 0; t < nts; t++, q++)
            if (dest_i >= 0)
              n->set_value(t, dest_i, P1[q] * l1 + P2[q] * l2);
        }
        for (unsigned t = 1; t < pts; t++)
          for (unsigned i = 0; i < nd; i++, q++)
            if (!only_interface_fields)
              n->x(t, i) = P1[q] * l1 + P2[q] * l2;
        if (this->interpolated_lagrangian_coordinates_at_remeshing && !only_interface_fields && nl)
        {
          if ((unsigned)P1[2] != nl || (unsigned)P2[2] != nl)
          {
            throw_runtime_error("Cannot interpolate Lagrangian coordinates if the number of Lagrangian nodes is different");
          }
          for (unsigned i = 0; i < nl; i++)
            static_cast<pyoomph::Node *>(n)->xi(i) = P1[q + i] * l1 + P2[q + i] * l2;
        }
        completed_nodes.insert(n);
        continue;
      }

      double mindist = 1e40;
      oomph::Node *bestnode = NULL;
      for (oomph::Node *m : source_nodes)
      {
        oomph::Vector<double> xm = m->position();
        double dist = 0;
        for (unsigned di = 0; di < xm.size(); di++)
          dist += (xnode[di] - xm[di]) * (xnode[di] - xm[di]);
        if (dist < mindist)
        {
          mindist = dist;
          bestnode = m;
        }
      }
      if (bestnode)
      {
        double mindist2 = 1e40;
        oomph::Node *bestnode2 = NULL;
        for (oomph::Node *m : source_nodes)
        {
          if (m == bestnode)
            continue;
          oomph::Vector<double> xm = m->position();
          double dist = 0;
          for (unsigned di = 0; di < xm.size(); di++)
            dist += (xnode[di] - xm[di]) * (xnode[di] - xm[di]);
          if (dist < mindist2)
          {
            mindist2 = dist;
            bestnode2 = m;
          }
        }
        if (!bestnode2)
        {
          mindist2 = mindist;
          bestnode2 = bestnode;
        }
        mindist = sqrt(mindist);
        mindist2 = sqrt(mindist2);
        double lambda1 = (mindist > 1e-20 ? mindist2 / (mindist + mindist2) : 1);
        double lambda2 = (mindist > 1e-20 ? mindist / (mindist + mindist2) : 0);
        oomph::Vector<double> xm = bestnode->position();
        for (unsigned int time_ind = 0; time_ind < n->time_stepper_pt()->ntstorage() && !only_interface_fields; time_ind++)
        {
          for (unsigned vi = 0; vi < std::min((unsigned int)field_map.size(),n->nvalue()); vi++)
          {
            if (field_map[vi] >= 0)
            {
              n->set_value(time_ind, vi, bestnode->value(time_ind, field_map[vi]) * lambda1 + bestnode2->value(time_ind, field_map[vi]) * lambda2);
            }
          }
        }

        // Interface-only dofs. Without this an interface node that could not be located kept
        // whatever it was built with - zero - while its bulk fields were transferred, so the field
        // simply vanished on that node with nothing said. Blended the same way as everything else
        // here, which is crude, but the point of the fallback is to be crude rather than absent.
        if (!inter_field_map.empty())
        {
          auto *bn = dynamic_cast<oomph::BoundaryNodeBase *>(n);
          auto *bb1 = dynamic_cast<oomph::BoundaryNodeBase *>(bestnode);
          auto *bb2 = dynamic_cast<oomph::BoundaryNodeBase *>(bestnode2);
          if (bn && bb1 && bb2)
          {
            for (unsigned int time_ind = 0; time_ind < n->time_stepper_pt()->ntstorage(); time_ind++)
            {
              for (auto interfield : inter_field_map)
              {
                int dest_i = bn->index_of_first_value_assigned_by_face_element(interfield.first);
                int src_i1 = bb1->index_of_first_value_assigned_by_face_element(interfield.second);
                int src_i2 = bb2->index_of_first_value_assigned_by_face_element(interfield.second);
                if (dest_i < 0 || src_i1 < 0 || src_i2 < 0)
                  continue;
                n->set_value(time_ind, dest_i,
                             bestnode->value(time_ind, src_i1) * lambda1 + bestnode2->value(time_ind, src_i2) * lambda2);
              }
            }
          }
        }

        for (unsigned int time_ind = 1; time_ind < n->position_time_stepper_pt()->ntstorage() && !only_interface_fields; time_ind++)
        {
          for (unsigned i = 0; i < xm.size(); i++)
            n->x(time_ind, i) = bestnode->x(time_ind, i) * lambda1 + bestnode2->x(time_ind, i) * lambda2;
        }

        if (this->interpolated_lagrangian_coordinates_at_remeshing && !only_interface_fields) // Interpolate also the Lagrangian coordinates
        {
          if (static_cast<pyoomph::Node*>(n)->nlagrangian()!=static_cast<pyoomph::Node*>(bestnode)->nlagrangian())
          {
            throw_runtime_error("Cannot interpolate Lagrangian coordinates if the number of Lagrangian nodes is different");
          }                    
          for (unsigned int i = 0; i < static_cast<pyoomph::Node*>(n)->nlagrangian(); i++)
          {            
            double xl=static_cast<pyoomph::Node*>(bestnode)->lagrangian_position(i)*lambda1+static_cast<pyoomph::Node*>(bestnode2)->lagrangian_position(i)*lambda2;
            //std::cout << "SETTING LAGRANGIAN COORDINATE " << i << " from " << static_cast<pyoomph::Node*>(n)->xi(i) << " to "  << xl << std::endl;
            static_cast<pyoomph::Node*>(n)->xi(i)=xl;
          }
        }

        completed_nodes.insert(n);
      }
      else
      {
        // No source node at all: this node keeps whatever it was built with.
        oomph::Vector<double> xn = n->position();
        unset_positions.push_back(std::vector<double>(xn.begin(), xn.end()));
      }
    }

    if (n_fallback || !unset_positions.empty())
    {
      // Deliberately does NOT name a boundary. Only boundary_index < 0 skips boundary nodes; with
      // boundary_index >= 0 this routine walks EVERY node of the mesh (that is the only difference
      // the index makes here, besides selecting the zeta query), so blaming the failures on the
      // boundary whose name happened to bring us here reads as "16 nodes of a 2-node boundary".
      std::string where = this->get_full_domain_path();
      if (boundary_index >= 0 && !interface_case)
        where += "/" + this->get_boundary_name_or_index((unsigned)boundary_index);
      std::cout << "WARNING: interpolating " << where << ": " << n_fallback
                << " of " << completed_nodes.size() + n_fallback
                << " node(s) could not be located in the old mesh and fell back to nearest-node "
                << "blending instead of proper interpolation. Nodes at: "
                << describe_node_positions(fallback_positions) << std::endl;
      if (!unset_positions.empty())
      {
        std::cout << "         Of those, " << unset_positions.size() << " received NO value at all "
                  << "and keep whatever they were built with. Nodes at: "
                  << describe_node_positions(unset_positions) << std::endl;
      }
    }

    BulkElementBase::zeta_coordinate_type=old_setting;
  }

  

  // Create new, unattached nodes (not added to any element/mesh storage - just returned to the caller,
  // e.g. for probing/sampling) at the given physical coordinates. For each requested coordinate, the
  // containing element is located by the point locator; if found, the new node's field
  // values and Eulerian position are set at every time-history level by interpolating the source
  // element's shape functions there. If no containing element is found (point outside the mesh), the
  // node is still created (with only its position set) but left without interpolated values.
  // all_as_boundary_nodes selects whether the new nodes are BoundaryNode (needed if they will later be
  // added to a mesh boundary) or plain Node instances.
  std::vector<pyoomph::Node*> Mesh::add_interpolated_nodes_at(const std::vector<std::vector<double> > & coords,bool all_as_boundary_nodes)
  {
    std::vector<pyoomph::Node*> res;
    pyoomph::BulkElementBase* el0=dynamic_cast<pyoomph::BulkElementBase*>(this->element_pt(0));
    pyoomph::Node * n0=static_cast<pyoomph::Node*>(el0->node_pt(0));

    // All the requested points are located in one batch; the index is what costs, and building it
    // once for the whole list rather than once per call is the point.
    LocatorSetup lsetup;
    lsetup.space = LocatorSpace::Lagrangian; // matches zeta_coordinate_type's default, as before
    std::unique_ptr<MeshPointLocator> locator;
    std::unique_ptr<LocationSet> located;
    const unsigned qdim = (coords.empty() ? el0->dim() : coords[0].size());
    if (!coords.empty())
    {
      std::vector<double> flat;
      flat.reserve(coords.size() * qdim);
      for (const auto &coord : coords)
        for (unsigned i = 0; i < qdim; i++)
          flat.push_back(i < coord.size() ? coord[i] : 0.0);
      locator.reset(new MeshPointLocator(this, lsetup));
      located.reset(new LocationSet(locator->locate_batch(flat, coords.size())));
    }

    unsigned coord_index = 0;
    for ( const auto  & coord : coords)
    {
      oomph::Vector<double> s(el0->dim(), 1.0 / 3.0);
      BulkElementBase *srcelem = NULL;
      {
        std::vector<double> sloc;
        if (located->resolve_local(coord_index, srcelem, sloc))
        {
          s.resize(sloc.size());
          for (unsigned d = 0; d < sloc.size(); d++)
            s[d] = sloc[d];
        }
        else
        {
          srcelem = NULL;
        }
      }
      coord_index++;

      pyoomph::Node *newnode;
      if (all_as_boundary_nodes)
      {
        newnode= new pyoomph::BoundaryNode(n0->time_stepper_pt(),el0->nlagrangian(), el0->nnodal_lagrangian_type(), el0->nodal_dimension(), el0->nnodal_position_type(), el0->required_nvalue(0));
      }
      else
      {
        newnode= new pyoomph::Node(n0->time_stepper_pt(),el0->nlagrangian(), el0->nnodal_lagrangian_type(), el0->nodal_dimension(), el0->nnodal_position_type(), el0->required_nvalue(0));	
      }

      for (unsigned i=0;i<coord.size();i++) newnode->x(i)=coord[i]; // Can't do a lot here
      if (srcelem)
      {
        for (unsigned int time_ind = 0; time_ind < n0->time_stepper_pt()->ntstorage(); time_ind++)
        {
          oomph::Vector<double> vals;
          srcelem->get_interpolated_values(time_ind, s, vals);
          for (unsigned int vi = 0; vi < std::min((unsigned)vals.size(),newnode->nvalue()); vi++)
          {
              newnode->set_value(time_ind, vi, vals[vi]);           
          }
          for (unsigned int i = 0; i < newnode->ndim(); i++)
          {
            newnode->x(time_ind, i) = srcelem->interpolated_x(time_ind, s, i);
          }
        }
        
            /*for (unsigned int time_ind = 1; time_ind < n0->position_time_stepper_pt()->ntstorage(); time_ind++)
            {
           
            }*/
        
        
      }
      

      

      res.push_back(newnode);
    }
    return res;
  }

  // The one consumer of LocationSet::evaluate() in the tree, and the reason it exists as a batched
  // call rather than a loop over resolve_local: everything a caller wants at a point is requested
  // up front, so a distributed version costs one collective instead of one per field.
  std::vector<std::vector<double>> Mesh::evaluate_at_points(const std::vector<std::vector<double>> &coords, bool lagrangian, bool with_position, unsigned time_level)
  {
    std::vector<std::vector<double>> result;
    if (coords.empty() || !this->nelement())
      return result;

    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      if (e && !e->get_eleminfo()->alloced)
        e->fill_element_info(true);
    }

    LocatorSetup lsetup;
    lsetup.space = (lagrangian ? LocatorSpace::Lagrangian : LocatorSpace::Eulerian);
    MeshPointLocator locator(this, lsetup);

    const unsigned qdim = coords[0].size();
    std::vector<double> flat;
    flat.reserve(coords.size() * qdim);
    for (const auto &c : coords)
      for (unsigned i = 0; i < qdim; i++)
        flat.push_back(i < c.size() ? c[i] : 0.0);

    EvalRequest what;
    what.continuous_fields = true;
    what.DL_fields = true;
    what.D0_fields = true;
    what.position = with_position;
    what.time_levels.assign(1, time_level);

    LocationSet located = locator.locate_batch(flat, coords.size());
    const unsigned stride = located.values_per_point(what);
    std::vector<double> vals = located.evaluate(what);

    for (unsigned i = 0; i < coords.size(); i++)
    {
      std::vector<double> row;
      if (located.get_handles()[i].is_located())
      {
        row.push_back(1.0);
        row.insert(row.end(), vals.begin() + (size_t)i * stride, vals.begin() + (size_t)(i + 1) * stride);
      }
      else
      {
        row.push_back(0.0);
      }
      result.push_back(row);
    }
    return result;
  }

  std::vector<std::vector<double>> Mesh::locate_points(const std::vector<std::vector<double>> &coords, bool lagrangian)
  {
    std::vector<std::vector<double>> result;
    if (coords.empty() || !this->nelement())
      return result;

    LocatorSetup lsetup;
    lsetup.space = (lagrangian ? LocatorSpace::Lagrangian : LocatorSpace::Eulerian);
    MeshPointLocator locator(this, lsetup);

    const unsigned qdim = coords[0].size();
    std::vector<double> flat;
    flat.reserve(coords.size() * qdim);
    for (const auto &c : coords)
      for (unsigned i = 0; i < qdim; i++)
        flat.push_back(i < c.size() ? c[i] : 0.0);

    LocationSet located = locator.locate_batch(flat, coords.size());
    if (report_interpolation_timing)
    {
      std::cout << "  [locator] " << coords.size() << " probes, "
                << (locator.get_mode() == LocatorMode::Project ? "project" : "invert")
                << " mode, space dim " << locator.get_space_dim() << ", element dim "
                << locator.get_element_dim() << " (" << located.search_statistics() << ", "
                << locator.affine_fraction() << ")" << std::endl;
    }

    BulkElementBase *el = NULL;
    std::vector<double> sloc;
    for (unsigned i = 0; i < coords.size(); i++)
    {
      std::vector<double> row;
      if (located.resolve_local(i, el, sloc))
      {
        row.push_back(1.0);
        row.push_back(located.offset_of(i));
        for (double v : sloc)
          row.push_back(v);
      }
      else
      {
        row.push_back(0.0);
        row.push_back(-1.0);
      }
      result.push_back(row);
    }
    return result;
  }

  // Determine and store the numeric factor by which field fname's raw (nondimensional) values must be
  // multiplied to convert to the physical scale s requested for output: computed as the field's
  // intrinsic scaling (from the generated code) divided by s, with any symbolic placeholders/global
  // parameters resolved to their current numeric values. Throws if the resulting expression is not a
  // pure number (i.e. s has incompatible units/dimension with the field).
  void Mesh::set_output_scale(std::string fname, GiNaC::ex s, DynamicJITCode *_code)
  {
    if (!_code)
    {
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(0));
      _code = be->get_jit_code();
    }
    GiNaC::ex fscale = _code->get_code_gen()->get_scaling(fname);
    GiNaC::ex scale = fscale / s;
    // Expand the scale (to remove any scale factors)
    scale = _code->get_code_gen()->expand_placeholders(scale, "OutputScale", true);
    scale = pyoomph::expressions::replace_global_params_by_current_values(scale);
    try
    {
      GiNaC::numeric num = GiNaC::ex_to<GiNaC::numeric>(scale);
      this->output_scales[fname] = num.to_double();
    }
    catch (const std::runtime_error &error)
    {
      std::ostringstream oss;
      oss << fscale << " vs " << s;
      //   oss << " CONV " << GiNaC::ex_to<GiNaC::numeric>(scale) << std::endl;//  << "  " << GiNaC::ex_to<GiNaC::numeric>(scale).to_double() << std::endl;
      throw std::runtime_error("Cannot set the output scale of '" + fname + "' since the dimensions are not matching : " + oss.str());
    }
  }

  // Fill doftype (indexed by the problem's global equation number) with a type index describing the
  // kind/name of each global dof owned by this mesh, and typnames with the corresponding human-readable
  // names (indexed by that type). Type names are, in order: the mesh's non-standard Dirichlet condition
  // names (skipping the first three reserved slots), then (if the mesh has moving nodes) "mesh_x"/"y"/"z".
  // The actual dof-to-type assignment then walks nodal (continuous-space and DG) dofs, internal DL/D0
  // data, and nodal position dofs, mapping each dof's global equation number (eqn_number) to the field
  // index it corresponds to in the generated code's field ordering (buffer_offset_basebulk/interf).
  // Used for introspection/debugging of the assembled Jacobian's dof structure.
  //
  // Answers for the WHOLE problem (doftype is indexed by the global equation number), but only about
  // the dofs this rank's own elements reach: on a distributed problem the caller has to merge the
  // per-rank answers, see Problem.get_dof_description().
    // The single walk both dof descriptions are built from. See Mesh::DofVisit in mesh.hpp for why
  // there is one rather than one per consumer.
  //
  // The order is element-driven, and a node shared by several elements is reported once per element:
  // both consumers write into a per-equation array, so a repeat is idempotent, and a consumer that
  // needs to attribute a shared dof to exactly ONE element (the dof ordering) wants to see the repeat
  // in order to claim the first.
  void Mesh::visit_global_dofs(const std::function<void(const DofVisit &)> &visit)
  {
    if (!this->nelement()) return;
    DynamicJITCode *ci = dynamic_cast<BulkElementBase *>(this->element_pt(0))->get_jit_code();
    if (!ci) return;
    auto *ft = ci->get_func_table();

    unsigned num_bulk_nodal = 0;
    for (unsigned si = 0; si < ft->num_present_continuous_spaces; si++)
      num_bulk_nodal += ft->present_continuous_spaces[si]->numfields_basebulk;

    DofVisit v;
    v.dg_on_own_facet = true; // only meaningful for DofKind::DG, set per value there
    std::vector<char> own_facet;
    for (unsigned ei = 0; ei < this->nelement(); ei++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
      if (!e) continue;
      v.element = e;
      v.element_index = ei;
      v.element_is_interface = (e->as_interface_element() != NULL);
      v.space_index = 0;
      v.field_in_space = 0;

      for (unsigned nn = 0; nn < e->nnode(); nn++)
      {
        pyoomph::Node *n = static_cast<pyoomph::Node *>(e->node_pt(nn));
        v.node = n;

        // Nodal positions. Only a moving mesh has them as unknowns; on a fixed one their equation
        // numbers are negative and the report never fires, so no guard on ft->moving_nodes is needed.
        v.kind = DofKind::NodalPosition;
        v.data = n->variable_position_pt();
        for (unsigned d = 0; d < n->ndim(); d++)
        {
          const long eq = n->variable_position_pt()->eqn_number(d);
          if (eq < 0) continue;
          v.eqn = eq; v.value_index = d; v.field_index = d;
          visit(v);
        }

        v.kind = DofKind::NodalContinuous;
        v.data = n;
        for (unsigned nv = 0; nv < num_bulk_nodal; nv++)
        {
          const long eq = n->eqn_number(nv);
          if (eq < 0) continue;
          v.eqn = eq; v.value_index = nv; v.field_index = nv;
          visit(v);
        }

        // Interface-only continuous values, in the slots the face element assigned them.
        oomph::BoundaryNodeBase *bn = dynamic_cast<oomph::BoundaryNodeBase *>(n);
        if (bn)
        {
          v.kind = DofKind::NodalInterface;
          for (unsigned si = 0; si < ft->num_present_continuous_spaces; si++)
          {
            auto *space_info = ft->present_continuous_spaces[si];
            for (unsigned f = 0; f < space_info->numfields - space_info->numfields_basebulk; f++)
            {
              const unsigned nv = bn->index_of_first_value_assigned_by_face_element(space_info->interface_dof_indices[f]);
              const long eq = n->eqn_number(nv);
              if (eq < 0) continue;
              v.eqn = eq; v.value_index = nv;
              v.field_index = space_info->buffer_offset_interf + f;
              v.space_index = si; v.field_in_space = f;
              visit(v);
            }
          }
          v.space_index = 0; v.field_in_space = 0;
        }
      }

      v.node = NULL;

      // DG spaces. Reported by (space_index, field_in_space) rather than by a buffer index, because
      // the two consumers do not agree on how to turn one into the other on an interface element.
      v.kind = DofKind::DG;
      for (unsigned si = 0; si < ft->num_present_dg_spaces; si++)
      {
        auto *space_info = ft->present_dg_spaces[si];
        for (unsigned nf = 0; nf < space_info->numfields; nf++)
        {
          oomph::Data *data = e->get_DG_nodal_data(space_info->space_index, nf);
          if (!data) continue;
          v.data = data; v.space_index = space_info->space_index; v.field_in_space = nf;
          v.field_index = nf;
          own_facet.assign(data->nvalue(), 0);
          for (unsigned ni = 0; ni < e->get_eleminfo()->nnode_of_space[space_info->space_index]; ni++)
          {
            const unsigned nj = e->get_DG_node_index(space_info->space_index, nf, ni);
            if (nj < own_facet.size()) own_facet[nj] = 1;
          }
          for (unsigned nj = 0; nj < data->nvalue(); nj++)
          {
            const long eq = data->eqn_number(nj);
            if (eq < 0) continue;
            v.eqn = eq; v.value_index = nj; v.dg_on_own_facet = (own_facet[nj] != 0);
            visit(v);
          }
        }
      }
      v.space_index = 0; v.field_in_space = 0;

      v.kind = DofKind::DL;
      for (unsigned nid = 0; nid < ft->info_DL.numfields; nid++)
      {
        oomph::Data *data = e->internal_data_pt(ft->info_DL.internal_offset_new + nid);
        v.data = data; v.field_index = nid;
        for (unsigned nv = 0; nv < data->nvalue(); nv++)
        {
          const long eq = data->eqn_number(nv);
          if (eq < 0) continue;
          v.eqn = eq; v.value_index = nv;
          visit(v);
        }
      }
      v.kind = DofKind::D0;
      for (unsigned nid = 0; nid < ft->info_D0.numfields; nid++)
      {
        oomph::Data *data = e->internal_data_pt(ft->info_D0.internal_offset_new + nid);
        v.data = data; v.field_index = nid;
        for (unsigned nv = 0; nv < data->nvalue(); nv++)
        {
          const long eq = data->eqn_number(nv);
          if (eq < 0) continue;
          v.eqn = eq; v.value_index = nv;
          visit(v);
        }
      }
    }
  }

  void Mesh::describe_global_dofs(std::vector<int> &doftype, std::vector<std::string> &typnames)
  {
    typnames.clear();
    doftype.clear();
    // The code comes from the mesh itself when the mesh is empty, not from element 0: a distributed
    // mesh has ranks with no elements of it at all - an interface that lies entirely on somebody
    // else - and returning "no dofs and no type names" for those made every LATER mesh's type
    // indices differ from the other ranks', which is exactly what the merge cannot survive. Same
    // reasoning as evaluate_integral_function above.
    DynamicJITCode *ci = NULL;
    if (this->nelement())
      ci = dynamic_cast<BulkElementBase *>(this->element_pt(0))->get_jit_code();
    else
      ci = this->jitcode;
    if (!ci || !problem)
      return;
    doftype.resize(problem->ndof(), -1);

    auto *ft = ci->get_func_table();

    // The type names are the Dirichlet names past the three reserved coordinate slots, with the
    // position types appended at the END under their mesh_* spelling. Hence the two-branch
    // translation from a Dirichlet index in the visitor below.
    if (ft->Dirichlet_set_size >= 3)
    {
      typnames.reserve(ft->Dirichlet_set_size - 3);
      for (unsigned i = 3; i < ft->Dirichlet_set_size; i++)
        typnames.push_back(ft->Dirichlet_names[i]);
    }

    const unsigned moving_node_offset = typnames.size();
    if (ft->moving_nodes)
    {
      if (ft->nodal_dim > 0)
        typnames.push_back("mesh_x");
      if (ft->nodal_dim > 1)
        typnames.push_back("mesh_y");
      if (ft->nodal_dim > 2)
        typnames.push_back("mesh_z");
    }

    // Translate a visit into this function's own type numbering. The field types come first, in
    // Dirichlet-name order past the three reserved coordinate slots; the position types are the ones
    // appended above.
    this->visit_global_dofs([&doftype, ft, moving_node_offset](const DofVisit &v)
                            {
                              int t = -1;
                              switch (v.kind)
                              {
                              case DofKind::NodalPosition:
                                t = (int)(moving_node_offset + v.field_index);
                                break;
                              case DofKind::NodalContinuous:
                              case DofKind::NodalInterface:
                                t = (int)v.field_index;
                                break;
                              case DofKind::DG:
                              {
                                // A facet element labels only the values on its own facet; the rest of
                                // that Data belongs to the bulk element and is labelled there.
                                if (!v.dg_on_own_facet) return;
                                // NOT get_DG_buffer_index(): this has always used the interface
                                // element's formula for every element, which on a bulk element agrees
                                // with the virtual one and on an interface element does not. See
                                // fill_dof_to_global_field_index_buffer for the other choice.
                                auto *space_info = &ft->dg_spaces[v.space_index];
                                t = (int)((v.field_in_space < space_info->numfields_basebulk
                                               ? space_info->buffer_offset_basebulk
                                               : space_info->buffer_offset_interf - space_info->numfields_basebulk) +
                                          v.field_in_space);
                                break;
                              }
                              case DofKind::DL:
                                t = (int)(ft->info_DL.buffer_offset_basebulk + v.field_index);
                                break;
                              case DofKind::D0:
                                t = (int)(ft->info_D0.buffer_offset_basebulk + v.field_index);
                                break;
                              }
                              doftype[v.eqn] = t;
                            });
  }

  pyoomph::Node *Mesh::resolve_copy_master(pyoomph::Node *cpy)
  {
    if (copied_masters.count(cpy))
      return copied_masters[cpy];
    return NULL;
  }

  void Mesh::store_copy_master(pyoomph::Node *cpy, pyoomph::Node *mst)
  {
    copied_masters[cpy] = mst;
  }

  double Mesh::get_output_scale(std::string fname)
  {
    if (this->output_scales.count(fname))
      return this->output_scales[fname];
    else
      return 1.0;
  }

  // Register the symbolic initial-condition expression for fieldname. The expression is first
  // rewritten in terms of nondimensional fields (ReplaceFieldsToNonDimFields) and divided by the
  // field's scaling factor, then sanity-checked by substituting the first node's current
  // coordinates/time and verifying the result evaluates to a plain number (catching ICs that
  // reference undefined symbols or still carry physical units). Finally all base units are set to 1 in
  // the stored expression, since it is meant to be evaluated purely numerically later.
  void Mesh::set_initial_condition(std::string fieldname, GiNaC::ex expression)
  {
    if ((!this->nnode()) || (!this->nelement()))
      return;
    BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    DynamicJITCode *ci = be->get_jit_code();
    int i = ci->get_nodal_field_index(fieldname);
    if (i < 0)
    {
      i = ci->get_discontinuous_field_index(fieldname);
      if (i < 0)
      {
        throw_runtime_error("Cannot set initial condition of unknown field '" + fieldname + "'");
      }
    }

    ReplaceFieldsToNonDimFields repl(ci->get_code_gen(), "InitialCondition");
    initial_conditions[fieldname] = 0 + repl(expression) / ci->get_code_gen()->get_scaling(fieldname);
    // Test if the initial condition is nondimensional and has no free parameters
    auto *n = this->node_pt(0);
    GiNaC::lst subslist;
    subslist.append(pyoomph::expressions::x == n->x(0));
    if (n->ndim() > 1)
    {
      subslist.append(pyoomph::expressions::y == n->x(1));
      if (n->ndim() > 2)
      {
        subslist.append(pyoomph::expressions::z == n->x(2));
      }
    }
    auto *ts = n->time_stepper_pt();
    auto *Time_pt = ts->time_pt();
    subslist.append(pyoomph::expressions::t == Time_pt->time());
    GiNaC::ex subst = initial_conditions[fieldname].subs(subslist);
    try
    {
      subst = subst.evalf();
      GiNaC::numeric num = GiNaC::ex_to<GiNaC::numeric>(subst);
    }
    catch (const std::runtime_error &error)
    {
      std::ostringstream oss;
      oss << subst;
      throw std::runtime_error("Cannot evaluate the following initial condition, since it has unknown variables or units in it: " + oss.str());
    }
    // Simplify the expression by setting all units to unity
    GiNaC::lst sublist;
    for (auto &bu : base_units)
    {
      sublist.append(bu.second == 1);
    }
    initial_conditions[fieldname] = initial_conditions[fieldname].subs(sublist);

    std::cout << "Mesh Initial Condition: " << fieldname << std::endl
              << initial_conditions[fieldname] << std::endl;
  }

  // Helper used by Mesh::setup_initial_conditions to evaluate and assign one dof (nodal field value,
  // internal DL/D0 value, or - if fieldindex<0 - a nodal position component) of a single Data object
  // for every stored time-history level. use_identity requests just copying the dof's current value
  // (an identity "IC" used e.g. to keep a value fixed / re-seed history after a restart) instead of
  // evaluating the actual symbolic expression; when resetting_first_step is set, position dofs at the
  // current time level (t==0) are instead re-seeded from the previous time level's value, so a fresh
  // restart doesn't discard the last known velocity/history information.
  void Generic_SetInitialCondition(BulkElementBase *elempt, oomph::Data *data, DynamicJITCode *ci, int fieldindex, unsigned valindex, double *x_buffer, double *x_lagr, double *normal, bool use_identity, bool resetting_first_step, unsigned icindex)
  {
    auto *ts = data->time_stepper_pt();
    auto *Time_pt = ts->time_pt();
    for (unsigned t = 0; t < Time_pt->ndt(); t++)
    {
      double time_local = Time_pt->time(t);
      double default_val = 0.0; // data->value(t,valindex)
      if (use_identity)
      {
        if (fieldindex < 0 && t == 0 && resetting_first_step)
        {
          default_val = data->value(1, valindex); // Positions from previous step!
        }
        else
        {
          default_val = data->value(t, valindex);
        }
      }
      /*		if (use_identity) {
           std::cout << "POS INIT COND " << t << "  " << default_val << std::endl;
          }*/
      double val = ci->get_func_table()->InitialConditionFunc[icindex](elempt->get_eleminfo(), fieldindex, x_buffer, x_lagr, normal, time_local, 0, default_val);
      //	std::cout  << "INIT COND " << t << "  " << val << std::endl;
      data->set_value(t, valindex, val);
    }

    if (dynamic_cast<oomph::Newmark<2> *>(ts) || dynamic_cast<oomph::NewmarkBDF<2> *>(ts) || dynamic_cast<pyoomph::MultiTimeStepper *>(ts))
    {
      //		std::cout << "NEWMARK" << std::endl;
      unsigned NSTEPS = 2; // TODO: Also NSTEPS=1
      //		if (dynamic_cast<oomph::NewmarkBDF<2>*>(ts)) throw_runtime_error("Cannot set initial condition for NewmarkBDF2 yet");

      pyoomph::MultiTimeStepper *mts = dynamic_cast<pyoomph::MultiTimeStepper *>(ts);
      double U = data->value(0, valindex);
      double U0 = data->value(1, valindex);
      double time_local = Time_pt->time(0);
      double default_val = 0.0;
      //		if (use_identity) default_val=data->value(t,valindex);
      double Udot = ci->get_func_table()->InitialConditionFunc[icindex](elempt->get_eleminfo(), fieldindex, x_buffer, x_lagr, normal, time_local, 1, default_val);    // TODO: Better default value
      double Udotdot = ci->get_func_table()->InitialConditionFunc[icindex](elempt->get_eleminfo(), fieldindex, x_buffer, x_lagr, normal, time_local, 2, default_val); // TODO: Better default value
      //	  std::cout  << "GOT TV " <<  U << "  " << U0 << "  " << Udot << "  " << Udotdot << std::endl;
      oomph::Vector<double> vect(2);
      vect[0] = Udotdot - (mts ? mts->weightNewmark2(2, 0) : ts->weight(2, 0)) * U - (mts ? mts->weightNewmark2(2, 1) : ts->weight(2, 1)) * U0;
      vect[1] = Udot - (mts ? mts->weightNewmark2(1, 0) : ts->weight(1, 0)) * U - (mts ? mts->weightNewmark2(1, 1) : ts->weight(1, 1)) * U0;
      //  std::cout  << "VECT  " <<  vect[0] << "  " << vect[1] <<std::endl;
      oomph::DenseDoubleMatrix matrix(2, 2);

      matrix(0, 0) = (mts ? mts->weightNewmark2(2, NSTEPS + 1) : ts->weight(2, NSTEPS + 1));
      matrix(0, 1) = (mts ? mts->weightNewmark2(2, NSTEPS + 2) : ts->weight(2, NSTEPS + 2));
      matrix(1, 0) = (mts ? mts->weightNewmark2(1, NSTEPS + 1) : ts->weight(1, NSTEPS + 1));
      ;
      matrix(1, 1) = (mts ? mts->weightNewmark2(1, NSTEPS + 2) : ts->weight(1, NSTEPS + 2));
      ;
      // std::cout << "MAT " << matrix(0,0) << "  " << matrix(0,1) << "  |  " << matrix(1,0) << "   " << matrix(1,1) << std::endl;
      if (fabs(matrix(0, 0) * matrix(1, 1) - matrix(1, 0) * matrix(0, 1)) > 1e-14)
      {
        try
        {
          matrix.solve(vect);
          data->set_value(NSTEPS + 1, valindex, vect[0]); // TODO Slopes for DL fields
          data->set_value(NSTEPS + 2, valindex, vect[1]);
        }
        catch (const std::runtime_error &error)
        {
          // The 2x2 determinant was checked above, so a throw here means the solve itself failed.
          // The Newmark slopes are then left at their previous values (which is what this used to do
          // silently) - but say so, because a wrong slope shows up much later as a bad acceleration.
          std::cout << "Warning: could not solve for the Newmark slopes of value index " << valindex
                    << ": " << error.what() << ". Keeping the previous slopes." << std::endl;
        }
      }
    }
  }

  // Defined further down, next to the ElementModeFit/sample_local_coordinates it reuses.
  static void set_DL_initial_condition(BulkElementBase *el, DynamicJITCode *ci, const JITFuncSpec_Table_FiniteElement_t *ft,
                                       double *normal, unsigned icindex);
  static void set_DL_Dirichlet_condition(BulkElementBase *el, const JITFuncSpec_Table_FiniteElement_t *ft, unsigned fieldindex,
                                         double *normal, bool only_update_vals, DirichletParameterDerivativeCollector *collect);

  // Evaluate and assign the named initial-condition set ic_name to every dof of every element in this
  // mesh, at every stored time-history level. If this mesh has a well-defined normal (codim-1, i.e.
  // nodal_dim == element_dim+1), first precomputes an averaged unit nodal normal at every node
  // (accumulated from all adjacent elements' get_normal_at_s and renormalized), so IC expressions can
  // reference the local normal direction. Looks up ic_name in the code's registered IC set
  // (ft->IC_names); if not found, silently does nothing (this mesh's code may simply not define that
  // IC set). The actual per-dof evaluation/assignment is delegated to Generic_SetInitialCondition.
  void Mesh::setup_initial_conditions(bool resetting_first_step, std::string ic_name)
  {
    //  std::cout << "CALLED SET IC  "  << ic_name << std::endl;
    double x_buffer[3] = {0, 0, 0};
    double x_lagr[3] = {0, 0, 0};
    double normal[3] = {0, 0, 0};
    if (!this->nelement())
      return;

    auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    auto *ft = el->get_jit_code()->get_func_table();
    unsigned nodal_dim = el->nodal_dimension();
    unsigned eldim = el->dim();

    // Resolve the IC name FIRST. This test used to sit below the normal precomputation, so a mesh
    // that defines no initial condition under this name - the usual case for all but one domain when
    // several named ICs are in play - still paid a full per-element normal evaluation and built the
    // nodal_normals map before bailing out.
    int ic_index = -1;
    for (unsigned int i = 0; i < ft->num_ICs; i++)
    {
      if (std::string(ft->IC_names[i]) == ic_name)
      {
        ic_index = i;
        break;
      }
    }
    if (ic_index < 0)
      return;

    // Precalculate the normals, they might be relevant
    std::map<pyoomph::Node *, oomph::Vector<double>> nodal_normals;
    if (this->nnode() && nodal_dim == eldim + 1)
    {
      for (unsigned ie = 0; ie < this->nelement(); ie++)
      {
        auto *ele = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
        for (unsigned int in = 0; in < ele->nnode(); in++)
        {
          pyoomph::Node *nodept = static_cast<pyoomph::Node *>(ele->node_pt(in));
          oomph::Vector<double> s(eldim);
          ele->local_coordinate_of_node(in, s);
          oomph::Vector<double> n(nodal_dim);
          ele->get_normal_at_s(s, n, nullptr, nullptr);
          if (!nodal_normals.count(nodept))
          {
            nodal_normals[nodept] = n;
          }
          else
          {
            for (unsigned int id = 0; id < nodal_dim; id++)
              nodal_normals[nodept][id] += n[id];
          }
        }
      }
      for (auto &nn : nodal_normals)
      {
        double sqrl = 0.0;
        for (unsigned int id = 0; id < nodal_dim; id++)
          sqrl += nn.second[id] * nn.second[id];
        sqrl = 1.0 / sqrt(sqrl);
        for (unsigned int id = 0; id < nodal_dim; id++)
          nn.second[id] *= sqrl;
      }
    }

    // std::cout << "IC SETTING " << el->get_jit_code()->get_func_table()->numfields_C2 << "  " << el->get_jit_code()->get_func_table()->numfields_C1 << "  NNODE " << this->nnode() << std::endl;
    // First set the coordinates
    for (unsigned int ni = 0; ni < this->nnode(); ni++)
    {
      pyoomph::Node *nodept = static_cast<pyoomph::Node *>(this->node_pt(ni));
      for (unsigned int i = 0; i < nodept->ndim(); i++)
        x_buffer[i] = nodept->x((resetting_first_step ? 1 : 0), i);
      for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
        x_lagr[i] = nodept->xi(i);
      if (nodal_normals.count(nodept))
      {
        for (unsigned int i = 0; i < nodal_dim; i++)
        {
          normal[i] = nodal_normals[nodept][i];
        }
      }
      else
      {
        for (unsigned int i = 0; i < 3; i++)
          normal[i] = 0;
      }

      for (unsigned int d = 0; d < nodept->ndim(); d++)
      {
        int valindex = -1 - d;
        Generic_SetInitialCondition(el, nodept->variable_position_pt(), el->get_jit_code(), valindex, d, x_buffer, x_lagr, normal, true, resetting_first_step, ic_index);
      }
    }

    for (unsigned int ni = 0; ni < this->nnode(); ni++)
    {
      pyoomph::Node *nodept = static_cast<pyoomph::Node *>(this->node_pt(ni));
      for (unsigned int i = 0; i < nodept->ndim(); i++)
        x_buffer[i] = nodept->x(i);
      for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
        x_lagr[i] = nodept->xi(i);
      if (nodal_normals.count(nodept))
      {
        for (unsigned int i = 0; i < nodal_dim; i++)
        {
          normal[i] = nodal_normals[nodept][i];
        }
      }
      else
      {
        for (unsigned int i = 0; i < 3; i++)
          normal[i] = 0;
      }
      unsigned offset = 0;
      for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
      {
        auto * space_info=ft->present_continuous_spaces[si];
        for (unsigned int fieldindex = 0; fieldindex < space_info->numfields_basebulk; fieldindex++)
        {
          Generic_SetInitialCondition(el, nodept, el->get_jit_code(), fieldindex + offset, fieldindex + offset, x_buffer, x_lagr, normal, true, false, ic_index);
        }
        offset += space_info->numfields_basebulk;
      }      
    }

    for (unsigned int si=0;si<ft->num_present_dg_spaces;si++)
    {
      auto * space_info=ft->present_dg_spaces[si];
      if (!space_info->numfields) continue;
      for (unsigned int ei = 0; ei < this->nelement(); ei++)
      {
        auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
        // Per ELEMENT, not once from element 0: the map is a property of the element's shape, and a
        // mesh can mix shapes. The 3d interior-facet skeleton of a wedge/pyramid mesh does exactly
        // that (triangular caps and quadrilateral sides in one InterfaceMesh), and reading a
        // triangle's map for a quad element indexed past the end of node_pt and segfaulted.
        const std::vector<std::vector<unsigned>> & space_to_elem_node_index = el->get_nodal_space_index_to_element_index_map();
        for (unsigned int ni = 0; ni < el->get_eleminfo()->nnode_of_space[space_info->space_index]; ni++)
        {
          pyoomph::Node *nodept = static_cast<pyoomph::Node *>(el->node_pt(space_to_elem_node_index[space_info->space_index][ni]));
          for (unsigned int i = 0; i < nodept->ndim(); i++)
            x_buffer[i] = nodept->x(i);
          for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
            x_lagr[i] = nodept->xi(i);
          for (unsigned int fieldindex = 0; fieldindex < space_info->numfields; fieldindex++)
          {
            Generic_SetInitialCondition(el, el->get_DG_nodal_data(space_info->space_index, fieldindex), el->get_jit_code(), el->get_DG_buffer_index(space_info->space_index, fieldindex), el->get_DG_node_index(space_info->space_index, fieldindex, ni), x_buffer, x_lagr, normal, true, false, ic_index);
          }
        }        
      }
    }


    if (!this->nnode()) // This happens for interface meshes. Here, we also can eval the normal
    {
      for (unsigned int ei = 0; ei < this->nelement(); ei++)
      {
        auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
        auto *iel = el->as_interface_element();
        for (unsigned int ni = 0; ni < el->nnode(); ni++)
        {
          normal[0] = normal[1] = normal[2] = 0.0;
          if (iel)
          {
            oomph::Vector<double> sinter(iel->ndim(), 0.0);
            iel->local_coordinate_of_node(ni, sinter);
            oomph::Vector<double> nbuff(iel->nodal_dimension(), 0.0);
            iel->get_normal_at_s(sinter, nbuff, NULL, NULL);
            for (unsigned int jnormd = 0; jnormd < iel->nodal_dimension(); jnormd++)
              normal[jnormd] = nbuff[jnormd];
          }
          pyoomph::Node *nodept = static_cast<pyoomph::Node *>(el->node_pt(ni));
          for (unsigned int i = 0; i < nodept->ndim(); i++)
            x_buffer[i] = nodept->x(i);
          for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
            x_lagr[i] = nodept->xi(i);

          for (unsigned int d = 0; d < nodept->ndim(); d++)
          {
            int valindex = -1 - d;
            Generic_SetInitialCondition(el, nodept->variable_position_pt(), el->get_jit_code(), valindex, d, x_buffer, x_lagr, normal, true, resetting_first_step, ic_index);
          }

          for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
          {
            auto * space_info=ft->present_continuous_spaces[si];
            for (unsigned int fieldindex = 0; fieldindex < space_info->numfields_basebulk; fieldindex++)
            {
              Generic_SetInitialCondition(el, nodept, el->get_jit_code(), fieldindex + space_info->buffer_offset_basebulk, fieldindex + space_info->buffer_offset_basebulk, x_buffer, x_lagr, normal, true, false, ic_index);
            }
          }
          for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
          {
            auto * space_info=ft->present_continuous_spaces[si];
            for (unsigned int fieldindex = 0; fieldindex < space_info->numfields-space_info->numfields_basebulk; fieldindex++)
            {              
              unsigned valindex = dynamic_cast<oomph::BoundaryNodeBase *>(nodept)->index_of_first_value_assigned_by_face_element(space_info->interface_dof_indices[fieldindex]);
              Generic_SetInitialCondition(el, nodept, el->get_jit_code(), fieldindex + space_info->buffer_offset_interf, valindex, x_buffer, x_lagr, normal, true, false, ic_index);
            }
          }
        }
      }
    }

    for (unsigned int ei = 0; ei < this->nelement(); ei++)
    {
      auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
      oomph::Vector<double> xcenter = el->get_Eulerian_midpoint_from_local_coordinate();
      oomph::Vector<double> xlagr = el->get_Lagrangian_midpoint_from_local_coordinate();
      for (unsigned int i = 0; i < xcenter.size(); i++)
        x_buffer[i] = xcenter[i];
      for (unsigned int i = 0; i < xlagr.size(); i++)
        x_lagr[i] = xlagr[i];

      // DL is fitted, not sampled at one point: its 1+dim coefficients live in the shape_at_s_DL
      // basis, so a value at the midpoint plus a finite difference along each LOCAL coordinate - which
      // is what this used to do - is not the same thing, and did not reproduce even a linear field.
      // Sampling the IC on a lattice and least-squares fitting it onto that basis does, and reuses the
      // fitter the adaptation/remeshing transfer already uses.
      set_DL_initial_condition(el, el->get_jit_code(), ft, normal, ic_index);

      for (unsigned int i = 0; i < xcenter.size(); i++)
        x_buffer[i] = xcenter[i];
      for (unsigned int i = 0; i < xlagr.size(); i++)
        x_lagr[i] = xlagr[i];
      for (unsigned int fieldindex = 0; fieldindex < el->get_jit_code()->get_func_table()->info_D0.numfields; fieldindex++)
      {
        //        std::cout << "d0 ic " << x_lagr[0] << "  " << x_lagr[1] << "  " << xlagr[0] << "  " << xlagr[1] << std::endl;
        Generic_SetInitialCondition(el, this->element_pt(ei)->internal_data_pt(fieldindex + ft->info_D0.internal_offset_new), el->get_jit_code(), fieldindex + ft->info_D0.buffer_offset_basebulk, 0, x_buffer, x_lagr, normal, false, false, ic_index);
      }
    }
  }

  // d(Dirichlet value)/d(the collector's parameter) of one dof at the current time, or NaN for a pin-only
  // condition, whose value - and hence its derivative - is whatever the dof already holds.
  static double Generic_DirichletConditionDParameter(BulkElementBase *elempt, oomph::Data *data, DynamicJITCode *ci, int fieldindex, double *x_buffer, double *x_lagr, double *normal, DirichletParameterDerivativeCollector *collect)
  {
    auto *ft = ci->get_func_table();
    const double time_local = data->time_stepper_pt()->time_pt()->time(0);
    // A pin-only condition returns default_val untouched, and that is the only way to tell it apart from
    // here without a second table in the generated code. A genuine condition that evaluates to NaN
    // would already have put a NaN into the dof.
    const double probe = ft->DirichletConditionFunc(elempt->get_eleminfo(), fieldindex, x_buffer, x_lagr, normal, time_local, std::numeric_limits<double>::quiet_NaN());
    if (std::isnan(probe))
      return probe;
    if (!ft->Dirichlet_dparameter_status)
      return 0.0;
    for (unsigned int i = 0; i < ft->numglobal_params; i++)
    {
      if (ft->global_paramindices[i] != collect->global_param_index)
        continue;
      if (ft->Dirichlet_dparameter_status[i] == JIT_DIRICHLET_DPARAM_UNAVAILABLE)
      {
        collect->unavailable = true;
        return 0.0;
      }
      if (ft->Dirichlet_dparameter_status[i] != JIT_DIRICHLET_DPARAM_AVAILABLE || !ft->DirichletConditionDParameterFunc)
        return 0.0;
      return ft->DirichletConditionDParameterFunc(elempt->get_eleminfo(), fieldindex, i, x_buffer, x_lagr, normal, time_local);
    }
    return 0.0;
  }

  void Generic_SetDirichletCondition(BulkElementBase *elempt, oomph::Data *data, DynamicJITCode *ci, int fieldindex, unsigned valindex, double *x_buffer, double *x_lagr, double *normal, bool only_update_vals, DirichletParameterDerivativeCollector *collect = NULL)
  {
    if (collect)
    {
      // Only the current time level: a parameter derivative holds the history fixed, as it does for the
      // residual's own dR/dp.
      const double d = Generic_DirichletConditionDParameter(elempt, data, ci, fieldindex, x_buffer, x_lagr, normal, collect);
      if (!std::isnan(d))
        collect->entries[std::make_pair(data, valindex)] = d;
      return;
    }
    auto *ts = data->time_stepper_pt();
    auto *Time_pt = ts->time_pt();
    for (unsigned t = 0; t < Time_pt->ndt(); t++)
    {
      double time_local = Time_pt->time(t);
      double default_val = 0.0; // data->value(t,valindex)
      default_val = data->value(t, valindex);
      double val = ci->get_func_table()->DirichletConditionFunc(elempt->get_eleminfo(), fieldindex, x_buffer, x_lagr, normal, time_local, default_val);
      data->set_value(t, valindex, val);
      if (!only_update_vals)
        data->pin(valindex);
    }
  }

  void Mesh::collect_Dirichlet_parameter_derivatives(DirichletParameterDerivativeCollector &c)
  {
    struct Reset
    {
      Mesh *m;
      ~Reset() { m->dirichlet_dparam_collector = NULL; }
    } reset{this};
    dirichlet_dparam_collector = &c;
    this->setup_Dirichlet_conditions(true);
  }

  // Toggle whether the named Dirichlet condition is currently enforced. "mesh_x"/"y"/"z" are aliased
  // to the generated code's "coordinate_x"/"y"/"z" Dirichlet names (mesh-motion boundary conditions).
  // The name is resolved to an index into dirichlet_active via the code's Dirichlet_names table (using
  // jitcode directly if this mesh has no elements yet, e.g. before the mesh is built).
  void Mesh::set_dirichlet_active(std::string name, bool active)
  {
    int index = -1;
    if (name == "mesh_x")
      name = "coordinate_x";
    if (name == "mesh_y")
      name = "coordinate_y";
    if (name == "mesh_z")
      name = "coordinate_z";
    JITFuncSpec_Table_FiniteElement_t *ft;
    if (!this->nelement())
    {
      if (!jitcode)
        throw_runtime_error("Cannot toggle a Dirichlet active without elements or JIT code."); // Note: throw_runtime_error already expands to a statement ending in ';'
      ft = jitcode->get_func_table();
    }
    else
    {
      auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(0));
      ft = el->get_jit_code()->get_func_table();
    }

    for (unsigned int i = 0; i < ft->Dirichlet_set_size; i++)
    {
      if (ft->Dirichlet_names[i] && std::string(ft->Dirichlet_names[i]) == name)
      {
        index = i;
        break;
      }
    }
    if (index == -1)
      throw_runtime_error("Cannot set a Dirichlet condition active or not for an unknown field " + name);
    // Was an unconditional cout. Harmless when this was only reached once per azimuthal eigensolve,
    // but the mode gate of an eigensolve during bifurcation tracking toggles these per solve.
    if (pyoomph_verbose)
      std::cout << "TOGGLING DIRICHLET ACTIVE AT INDEX " << index << " TO " << active << " CORESPONDING TO " << name << std::endl;
    dirichlet_active[index] = active;
  }

  // Whole-vector accessors for dirichlet_active, used to snapshot and restore the activation state
  // around a probe that mutates it: Problem's mode gate for an eigensolve during bifurcation tracking
  // must call the equations' _before_eigen_solve hooks to learn whether they would need a renumbering,
  // and those hooks have already flipped the flags by the time they answer. Index-based rather than
  // name-based, so no name resolution (and no Dirichlet_names table) is needed to put them back.
  std::vector<bool> Mesh::get_dirichlet_active_flags() const
  {
    return dirichlet_active;
  }

  void Mesh::set_dirichlet_active_flags(const std::vector<bool> &flags)
  {
    if (flags.size() != dirichlet_active.size())
      throw_runtime_error("Cannot restore the Dirichlet activation flags: got " + std::to_string(flags.size()) + " entries for a mesh that has " + std::to_string(dirichlet_active.size()));
    dirichlet_active = flags;
  }

  // Query whether the named Dirichlet condition is currently active; see set_dirichlet_active for the
  // name resolution/aliasing rules.
  bool Mesh::get_dirichlet_active(std::string name)
  {
    int index = -1;
    if (name == "mesh_x")
      name = "coordinate_x";
    if (name == "mesh_y")
      name = "coordinate_y";
    if (name == "mesh_z")
      name = "coordinate_z";
    DynamicJITCode *ci=this->jitcode;
    if (!ci)
    {	
    	auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    	ci=el->get_jit_code();
    }
    auto *ft = ci->get_func_table();
    for (unsigned int i = 0; i < ft->Dirichlet_set_size; i++)
    {
      if (ft->Dirichlet_names[i] && std::string(ft->Dirichlet_names[i]) == name)
      {
        index = i;
        break;
      }
    }
    if (index == -1)
      throw_runtime_error("Cannot get whether a Dirichlet condition is active or not for an unknown field " + name);
    return dirichlet_active[index];
  }

  // Spatial (Eulerian) dimension of this mesh's nodes; falls back to asking the first element directly
  // if the mesh has elements but no nodes yet (e.g. during construction), or 0 if entirely empty.
  unsigned Mesh::get_nodal_dimension()
  {
    if (!this->nnode())
    {
      if (this->nelement())
      {
        return dynamic_cast<BulkElementBase *>(this->element_pt(0))->nodal_dimension();
      }
      else
      {
        return 0;
      }
    }
    return this->node_pt(0)->ndim();
  }

  // Intrinsic (reference-element) dimension of this mesh's elements, or -1 if the mesh has no elements.
  int Mesh::get_element_dimension()
  {
    if (!this->nelement())
      return -1;
    return dynamic_cast<BulkElementBase *>(this->element_pt(0))->dim();
  }

  // Pin dofs that the assembled Jacobian has marked as having an entirely empty row (i.e. dofs that do
  // not actually enter any residual equation), which would otherwise make the linear system singular.
  // Only runs when the Problem has actually flagged such rows (has_empty_jacobian_rows_marked).
  void Mesh::pin_noncontributing_dofs()
  {
    if (!this->nelement()) return;
    if (!this->problem->has_empty_jacobian_rows_marked()) return;
    auto *el0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    auto *ft = el0->get_jit_code()->get_func_table();
    int Doffset = 3;
    unsigned int ncontfields=0;
    for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
    {
      auto * space_info=ft->present_continuous_spaces[si];
      ncontfields+=space_info->numfields_basebulk;
    }
    for (unsigned int ei = 0; ei < this->nelement(); ei++)
    {
      auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
      for (unsigned int ni=0;ni<el->nnode();ni++)
      {
        pyoomph::Node *nodept = static_cast<pyoomph::Node *>(el->node_pt(ni));
        // Handle moving mesh dofs
        for (unsigned int d = 0; d < nodept->ndim(); d++)
        {
          int valindex = -1 - d;                    
          if (problem->is_field_removed_from_dofs_due_to_missing_jacobian_row(ft->dirichlet_field_index_to_global_field_index[valindex + Doffset]))
          {
            nodept->variable_position_pt()->pin(d);
          }
        }

        // Handling continuous bulk dofs
        for (unsigned int fieldindex = 0; fieldindex < ncontfields; fieldindex++)
        {
          if (problem->is_field_removed_from_dofs_due_to_missing_jacobian_row(ft->dirichlet_field_index_to_global_field_index[fieldindex  + Doffset]))
          {
            nodept->pin(fieldindex);            
          }
        }                
      }
      // Handling discontinuous dofs
      for (unsigned int si=0;si<ft->num_present_dg_spaces;si++)
      {
        auto * space_info=ft->present_dg_spaces[si];
        for (unsigned int fieldindex = 0; fieldindex < space_info->numfields; fieldindex++)
        {
          unsigned bindex = el->get_DG_buffer_index(space_info->space_index, fieldindex);
          if (problem->is_field_removed_from_dofs_due_to_missing_jacobian_row(ft->dirichlet_field_index_to_global_field_index[Doffset + bindex]))
          {
            oomph::Data *data = el->get_DG_nodal_data(space_info->space_index, fieldindex);
            for (unsigned int nj = 0; nj < data->nvalue(); nj++) data->pin(nj);            
          }
        }        
      }

      // Handling interface dofs
      if (el->as_interface_element())
      {
          for (unsigned int ni=0;ni<el->nnode();ni++)
          {
            pyoomph::Node *nodept = static_cast<pyoomph::Node *>(el->node_pt(ni));
            for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
            {
              auto * space_info=ft->present_continuous_spaces[si];
              for (unsigned int fieldindex = 0; fieldindex < space_info->numfields-space_info->numfields_basebulk; fieldindex++)
              {              
                unsigned valindex = dynamic_cast<oomph::BoundaryNodeBase *>(nodept)->index_of_first_value_assigned_by_face_element(space_info->interface_dof_indices[fieldindex]);
                if (problem->is_field_removed_from_dofs_due_to_missing_jacobian_row(ft->dirichlet_field_index_to_global_field_index[fieldindex + space_info->buffer_offset_interf + Doffset]))
                {
                  nodept->pin(valindex);
                }
              }
            }
          }
      }
      // Handling elemental dofs
      for (unsigned int fieldindex = 0; fieldindex < ft->info_DL.numfields; fieldindex++)
      {
        if (problem->is_field_removed_from_dofs_due_to_missing_jacobian_row(ft->dirichlet_field_index_to_global_field_index[fieldindex + ft->info_DL.buffer_offset_basebulk + Doffset]))
        {
         oomph::Data *data=this->element_pt(ei)->internal_data_pt(ft->info_DL.internal_offset_new + fieldindex);
         for (unsigned int nj = 0; nj < data->nvalue(); nj++) data->pin(nj);
        }
      }
      for (unsigned int fieldindex = 0; fieldindex < ft->info_D0.numfields; fieldindex++)
      {
        if (problem->is_field_removed_from_dofs_due_to_missing_jacobian_row(ft->dirichlet_field_index_to_global_field_index[fieldindex + ft->info_D0.buffer_offset_basebulk + Doffset]))
        {
         oomph::Data *data=this->element_pt(ei)->internal_data_pt(ft->info_D0.internal_offset_new + fieldindex);
         for (unsigned int nj = 0; nj < data->nvalue(); nj++) data->pin(nj);
        }
      }
    }
  }

  // For every global dof (indexed by its equation number) owned by this mesh's elements/nodes, store
  // in dofs_to_global_field_index[eqn_number] the corresponding global field index, as looked up via
  // the generated code's dirichlet_field_index_to_global_field_index table (Doffset=3 accounts for
  // that table's three reserved leading slots). Covers, in turn: nodal position ("moving mesh") dofs,
  // base-bulk continuous field dofs, DG field dofs, interface-only continuous dofs (only for elements
  // that are actually InterfaceElementBase), and internal DL/D0 dofs. Used to relate raw Newton/linear
  // solver dof indices back to named physical fields (e.g. for Dirichlet-condition bookkeeping).
  void Mesh::fill_dof_to_global_field_index_buffer(std::vector<int> &dofs_to_global_field_index)
  {
    if (!this->nelement()) return;
    auto *el0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    auto *ft = el0->get_jit_code()->get_func_table();
    // The Dirichlet buffer reserves its first three slots for the nodal positions, and it does so in
    // REVERSE: coordinate_x is field index -1, y is -2, z is -3 (see FiniteElementCode's initial
    // condition emitter), so with the +3 offset x lands in slot 2 and z in slot 0.
    const int Doffset = 3;
    this->visit_global_dofs([&dofs_to_global_field_index, ft](const DofVisit &v)
                            {
                              int dirichlet_index;
                              switch (v.kind)
                              {
                              case DofKind::NodalPosition:
                                dirichlet_index = Doffset - 1 - (int)v.field_index;
                                break;
                              case DofKind::NodalInterface:
                                // Only from an interface element. That is what this walk has always
                                // done and it differs from describe_global_dofs, which labels such a
                                // value from any element touching the boundary node; which of the two
                                // is right is a question about the field-index map, not about the
                                // walk, so it is left alone here.
                                if (!v.element_is_interface) return;
                                dirichlet_index = Doffset + (int)v.field_index;
                                break;
                              case DofKind::DG:
                                dirichlet_index = Doffset + (int)v.element->get_DG_buffer_index(v.space_index, v.field_in_space);
                                break;
                              case DofKind::DL:
                                dirichlet_index = Doffset + (int)(ft->info_DL.buffer_offset_basebulk + v.field_index);
                                break;
                              case DofKind::D0:
                                dirichlet_index = Doffset + (int)(ft->info_D0.buffer_offset_basebulk + v.field_index);
                                break;
                              default: // NodalContinuous
                                dirichlet_index = Doffset + (int)v.field_index;
                                break;
                              }
                              dofs_to_global_field_index[v.eqn] =
                                  ft->dirichlet_field_index_to_global_field_index[dirichlet_index];
                            });
  }

  // Applies (or, if only_update_vals, re-evaluates) the Dirichlet conditions marked
  // active in dirichlet_active for every kind of dof this mesh can carry: nodal
  // positions, nodally-interpolated continuous fields, DG fields (owned per-element),
  // interface-only fields living on BoundaryNodeBase value slots, and elemental
  // (DL/D0) dofs. Doffset shifts the dirichlet_active index space so that the
  // position dofs (encoded as negative valindex, -1-d) and the field dofs share one
  // flat array. For meshes without their own nodes (e.g. interface meshes) the
  // per-node loop is skipped and the equivalent work is done per-element instead,
  // additionally evaluating the local normal (needed by some Dirichlet expressions).
  void Mesh::setup_Dirichlet_conditions(bool only_update_vals)
  {
    double x_buffer[3] = {0, 0, 0};
    double x_lagr[3] = {0, 0, 0};
    double normal[3] = {0, 0, 0};
    if (!this->nelement())
      return;
    auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    auto *ft = el->get_jit_code()->get_func_table();
    int Doffset = 3;

    // Every loop below fills the x/xi buffers - and, for the elemental dofs, evaluates two element
    // midpoints - BEFORE testing dirichlet_active, so a mesh with no active condition of a given kind
    // still paid a full per-node/per-element sweep. On a bulk mesh whose Dirichlet conditions all live
    // on its boundary (interface) meshes, which is the common case, that was the entire cost: 2.3 s of
    // the 25 s it took to initialise a 1M-dof Poisson problem, producing nothing. Hence these guards.
    // Nothing outside an "if (dirichlet_active[...])" branch has a side effect, so skipping a kind
    // whose flags are all false is exactly equivalent to running it. Unpinning a condition that was
    // switched off is not this function's job - ensure_dummy_values_to_be_dummy() unpins everything
    // before setup_pinning() gets here.
    bool any_dirichlet_active = false;
    for (unsigned int i = 0; i < dirichlet_active.size(); i++)
      if (dirichlet_active[i]) { any_dirichlet_active = true; break; }
    if (!any_dirichlet_active)
      return;

    bool any_position_active = false;
    for (int d = 0; d < Doffset; d++)
      if (dirichlet_active[Doffset - 1 - d]) { any_position_active = true; break; }

    // Continuous fields: the nodal loop below indexes dirichlet_active by a running offset over the
    // present spaces, the interface-mesh branch by space_info->buffer_offset_basebulk. They agree for
    // the basebulk part, but keep each guard on the indices its own loop uses.
    bool any_continuous_active = false, any_interface_only_active = false;
    {
      unsigned offset = 0;
      for (unsigned int si = 0; si < ft->num_present_continuous_spaces; si++)
      {
        auto *space_info = ft->present_continuous_spaces[si];
        for (unsigned int fieldindex = 0; fieldindex < space_info->numfields_basebulk; fieldindex++)
          if (dirichlet_active[fieldindex + offset + Doffset]) any_continuous_active = true;
        for (unsigned int fieldindex = 0; fieldindex < space_info->numfields_basebulk; fieldindex++)
          if (dirichlet_active[fieldindex + space_info->buffer_offset_basebulk + Doffset]) any_continuous_active = true;
        for (unsigned int fieldindex = 0; fieldindex < space_info->numfields - space_info->numfields_basebulk; fieldindex++)
          if (dirichlet_active[fieldindex + space_info->buffer_offset_interf + Doffset]) any_interface_only_active = true;
        offset += space_info->numfields_basebulk;
      }
    }

    bool any_elemental_active = false;
    for (unsigned int fieldindex = 0; fieldindex < ft->info_DL.numfields; fieldindex++)
      if (dirichlet_active[fieldindex + ft->info_DL.buffer_offset_basebulk + Doffset]) any_elemental_active = true;
    for (unsigned int fieldindex = 0; fieldindex < ft->info_D0.numfields; fieldindex++)
      if (dirichlet_active[fieldindex + ft->info_D0.buffer_offset_basebulk + Doffset]) any_elemental_active = true;

    // Nodal position dofs (Dirichlet conditions on mesh coordinates, e.g. for ALE)
    for (unsigned int ni = 0; any_position_active && ni < this->nnode(); ni++)
    {
      pyoomph::Node *nodept = static_cast<pyoomph::Node *>(this->node_pt(ni));
      for (unsigned int i = 0; i < nodept->ndim(); i++)
        x_buffer[i] = nodept->x(i);
      for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
        x_lagr[i] = nodept->xi(i);

      for (unsigned int d = 0; d < nodept->ndim(); d++)
      {
        int valindex = -1 - d;
        if (dirichlet_active[valindex + Doffset])
        {
          Generic_SetDirichletCondition(el, nodept->variable_position_pt(), el->get_jit_code(), valindex, d, x_buffer, x_lagr, normal, only_update_vals, dirichlet_dparam_collector);
        }
      }
    }

    // Nodally-interpolated continuous field dofs (basebulk part only)
    for (unsigned int ni = 0; any_continuous_active && ni < this->nnode(); ni++)
    {
      pyoomph::Node *nodept = static_cast<pyoomph::Node *>(this->node_pt(ni));
      for (unsigned int i = 0; i < nodept->ndim(); i++)
        x_buffer[i] = nodept->x(i);
      for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
        x_lagr[i] = nodept->xi(i);

      unsigned offset = 0;
      for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
      {
        auto * space_info=ft->present_continuous_spaces[si];
        for (unsigned int fieldindex = 0; fieldindex < space_info->numfields_basebulk; fieldindex++)
        {
          if (dirichlet_active[fieldindex + offset + Doffset])
          {
            Generic_SetDirichletCondition(el, nodept, el->get_jit_code(), fieldindex + offset, fieldindex + offset, x_buffer, x_lagr, normal, only_update_vals, dirichlet_dparam_collector);
          }
        }
        offset += space_info->numfields_basebulk;
      }
    }

    // DG field dofs: unlike continuous fields these are owned per-element (each
    // element has its own copy of the nodal data), so the loop is over elements
    // rather than shared mesh nodes.
    for (unsigned si=0;si<ft->num_present_dg_spaces;si++)
    {
      auto * space_info=ft->present_dg_spaces[si];
      if (!space_info->numfields) continue;
      for (unsigned int ei = 0; ei < this->nelement(); ei++)
      {
        auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
        // Per ELEMENT, not once from element 0 -- see the same fix in setup_initial_conditions above:
        // a mesh can mix element shapes (the 3d interior-facet skeleton of a wedge/pyramid mesh has
        // triangular and quadrilateral face elements side by side) and the map is shape-specific.
        const std::vector<std::vector<unsigned>> & space_to_elem_node_index = el->get_nodal_space_index_to_element_index_map();
        for (unsigned int ni = 0; ni < el->get_eleminfo()->nnode_of_space[space_info->space_index]; ni++)
        {
            pyoomph::Node *nodept = static_cast<pyoomph::Node *>(el->node_pt(space_to_elem_node_index[space_info->space_index][ni]));
            for (unsigned int i = 0; i < nodept->ndim(); i++)
              x_buffer[i] = nodept->x(i);
            for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
              x_lagr[i] = nodept->xi(i);
            for (unsigned int fieldindex = 0; fieldindex < space_info->numfields; fieldindex++)
            {
              unsigned bindex = el->get_DG_buffer_index(space_info->space_index, fieldindex);
              if (dirichlet_active[bindex + Doffset])
              {
                Generic_SetDirichletCondition(el, el->get_DG_nodal_data(space_info->space_index, fieldindex), el->get_jit_code(), bindex, el->get_DG_node_index(space_info->space_index, fieldindex, ni), x_buffer, x_lagr, normal, only_update_vals, dirichlet_dparam_collector);
              }
            }
        }
      }
    }
    


    if (!this->nnode() && (any_position_active || any_continuous_active || any_interface_only_active)) // This happens for interface meshes. Here, we also can access the normal, since we do it on an elemental basis
    {
      // Interface meshes have no nodes of their own (Node_pt is empty), so we
      // instead iterate over the elements' nodes directly, which also lets us
      // compute the outward normal at each node for use in Dirichlet expressions.
      // The normal evaluation is the expensive part, hence the guard above: an interface mesh
      // carrying only elemental (DL/D0) conditions must not pay for it.
      for (unsigned int ei = 0; ei < this->nelement(); ei++)
      {
        auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
        auto *iel = el->as_interface_element();
        for (unsigned int ni = 0; ni < el->nnode(); ni++)
        {
          normal[0] = normal[1] = normal[2] = 0.0;
          if (iel)
          {
            oomph::Vector<double> sinter(iel->ndim(), 0.0);
            iel->local_coordinate_of_node(ni, sinter);
            oomph::Vector<double> nbuff(iel->nodal_dimension(), 0.0);
            iel->get_normal_at_s(sinter, nbuff, NULL, NULL);
            for (unsigned int jnormd = 0; jnormd < iel->nodal_dimension(); jnormd++)
              normal[jnormd] = nbuff[jnormd];
          }

          pyoomph::Node *nodept = static_cast<pyoomph::Node *>(el->node_pt(ni));
          for (unsigned int i = 0; i < nodept->ndim(); i++)
            x_buffer[i] = nodept->x(i);
          for (unsigned int i = 0; i < nodept->nlagrangian(); i++)
            x_lagr[i] = nodept->xi(i);
          for (unsigned int d = 0; d < nodept->ndim(); d++)
          {
            int valindex = -1 - d;
            if (dirichlet_active[valindex + Doffset])
            {
              Generic_SetDirichletCondition(el, nodept->variable_position_pt(), el->get_jit_code(), valindex, d, x_buffer, x_lagr, normal, only_update_vals, dirichlet_dparam_collector);
            }
          }

          for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
          {
            auto * space_info=ft->present_continuous_spaces[si];
            for (unsigned int fieldindex = 0; fieldindex < space_info->numfields_basebulk; fieldindex++)
            {
              if (dirichlet_active[fieldindex + space_info->buffer_offset_basebulk + Doffset])
              {
                Generic_SetDirichletCondition(el, nodept, el->get_jit_code(), fieldindex + space_info->buffer_offset_basebulk, fieldindex + space_info->buffer_offset_basebulk, x_buffer, x_lagr, normal, only_update_vals, dirichlet_dparam_collector);
              }
            }
          }
          
          // Interface-only fields (the part of the space not present in the bulk):
          // these live in extra value slots that FaceElements attach to boundary
          // nodes, so their index must be looked up via index_of_first_value_assigned_by_face_element
          // rather than being a fixed offset.
          for (unsigned int si=0;si<ft->num_present_continuous_spaces;si++)
          {
            auto * space_info=ft->present_continuous_spaces[si];
            for (unsigned int fieldindex = 0; fieldindex < space_info->numfields-space_info->numfields_basebulk; fieldindex++)
            {
              unsigned valindex = dynamic_cast<oomph::BoundaryNodeBase *>(nodept)->index_of_first_value_assigned_by_face_element(space_info->interface_dof_indices[fieldindex]);
              if (dirichlet_active[fieldindex + space_info->buffer_offset_interf + Doffset])
              {
                Generic_SetDirichletCondition(el, nodept, el->get_jit_code(), fieldindex + space_info->buffer_offset_interf, valindex, x_buffer, x_lagr, normal, only_update_vals, dirichlet_dparam_collector);
              }
            }
          }
        }
      }
    }

    // Elemental dofs: D0 evaluated at the element midpoint, DL fitted onto its basis.
    // The two midpoint evaluations are unconditional within the loop body, so without the guard a
    // mesh with no DL/D0 fields at all still evaluated them once per element.
    for (unsigned int ei = 0; any_elemental_active && ei < this->nelement(); ei++)
    {
      auto *el = dynamic_cast<BulkElementBase *>(this->element_pt(ei));
      oomph::Vector<double> xcenter = el->get_Eulerian_midpoint_from_local_coordinate();
      oomph::Vector<double> xlagr = el->get_Lagrangian_midpoint_from_local_coordinate();
      for (unsigned int i = 0; i < xcenter.size(); i++)
        x_buffer[i] = xcenter[i];
      for (unsigned int i = 0; i < xlagr.size(); i++)
        x_lagr[i] = xlagr[i];

      // DL: least-squares fitted onto the DL basis, exactly as the initial condition is - see
      // set_DL_Dirichlet_condition for what the midpoint-plus-slopes scheme it replaced got wrong.
      for (unsigned int fieldindex = 0; fieldindex < ft->info_DL.numfields; fieldindex++)
      {
        if (dirichlet_active[fieldindex + ft->info_DL.buffer_offset_basebulk + Doffset])
          set_DL_Dirichlet_condition(el, ft, fieldindex, normal, only_update_vals, dirichlet_dparam_collector);
      }

      for (unsigned int i = 0; i < xcenter.size(); i++)
        x_buffer[i] = xcenter[i];
      for (unsigned int i = 0; i < xlagr.size(); i++)
        x_lagr[i] = xlagr[i];
      // D0 fields are piecewise-constant, so a single midpoint evaluation suffices
      for (unsigned int fieldindex = 0; fieldindex < ft->info_D0.numfields; fieldindex++)
      {
        if (dirichlet_active[fieldindex + ft->info_D0.buffer_offset_basebulk + Doffset])
        {
          Generic_SetDirichletCondition(el, this->element_pt(ei)->internal_data_pt(ft->info_D0.internal_offset_new + fieldindex), el->get_jit_code(), fieldindex + ft->info_D0.buffer_offset_basebulk, 0, x_buffer, x_lagr, normal, only_update_vals, dirichlet_dparam_collector);
        }
      }
    }
  }


  // ODEStorageMesh has no spatial structure, so it disables adaptation and uses a
  // dummy error estimator only to satisfy PARANOID checks that require a non-NULL one.
  ODEStorageMesh::ODEStorageMesh() : Mesh()
		{
			this->disable_adaptation();
			this->spatial_error_estimator_pt() = new DummyErrorEstimator();
			#ifdef OOMPH_HAS_MPI
			 	//this->set_keep_all_elements_as_halos();
			#endif
		}
		ODEStorageMesh::~ODEStorageMesh()
		{
			this->Element_pt.clear(); // Keep the ODEs alive, they are killed by python
		}

  // Creates a new "0d" pseudo-element wrapping a single ODE, using the code
  // instance's generated residual/Jacobian routines. __CurrentJITCode is the per-thread hook that
  // BulkElementODE0d's constructor reads to know which generated code table it belongs to.
  oomph::GeneralisedElement *ODEStorageMesh::_create_ode_element(oomph::TimeStepper *ts)
  {
    BulkElementBase::JITCodeScope __jit_scope2(this->jitcode);
    oomph::GeneralisedElement *ode = new BulkElementODE0d(this->jitcode, ts);
    this->add_element_pt(ode);
    return ode;
  }

  // Applies a named initial condition to every stored ODE that defines one; ODEs
  // without a matching IC name are silently skipped.
  void ODEStorageMesh::setup_initial_conditions(bool, std::string ic_name)
  {
    double x_buffer[3] = {0, 0, 0};
    double normal[3] = {0, 0, 0};
    for (unsigned int ei = 0; ei < this->nelement(); ei++)
    {
      int ic_index = -1;
      auto *ode = dynamic_cast<BulkElementODE0d *>(this->element_pt(ei));
      auto *ft = ode->get_jit_code()->get_func_table();
      for (unsigned int i = 0; i < ft->num_ICs; i++)
      {
        if (std::string(ft->IC_names[i]) == ic_name)
        {
          ic_index = i;
          break;
        }
      }
      if (ic_index < 0)
        continue;

      for (unsigned int fieldindex = 0; fieldindex < ode->get_jit_code()->get_func_table()->info_D0.numfields; fieldindex++)
      {
        Generic_SetInitialCondition(ode, ode->internal_data_pt(fieldindex), ode->get_jit_code(), fieldindex, 0, x_buffer, x_buffer, normal, false, false, ic_index);
      }
    }
  }

  // ODE dofs have no spatial position, so x_buffer stays at the origin; a dof not
  // (or no longer) marked Dirichlet-active is explicitly unpinned so that toggling
  // dirichlet_active off actually frees the dof again.
  void ODEStorageMesh::setup_Dirichlet_conditions(bool only_update_vals)
  {
    double x_buffer[3] = {0, 0, 0};
    double normal[3] = {0, 0, 0};
    unsigned Doffset = 3;
    for (unsigned int ei = 0; ei < this->nelement(); ei++)
    {
      auto *ode = dynamic_cast<BulkElementODE0d *>(this->element_pt(ei));
      for (unsigned int fieldindex = 0; fieldindex < ode->get_jit_code()->get_func_table()->info_D0.numfields; fieldindex++)
      {
        if (dirichlet_active[fieldindex + Doffset])
        {
          Generic_SetDirichletCondition(ode, ode->internal_data_pt(fieldindex), ode->get_jit_code(), fieldindex, 0, x_buffer, x_buffer, normal, only_update_vals, dirichlet_dparam_collector);
        }
        else if (!only_update_vals)
        {
          ode->internal_data_pt(fieldindex)->unpin(0);
        }
      }
    }
  }

  // Registers a new named ODE element; the name -> element index mapping allows
  // later lookup via get_ODE. Throws if the name is already taken.
  unsigned ODEStorageMesh::add_ODE(std::string name, oomph::GeneralisedElement *ode)
  {
    unsigned res = this->nelement();
    if (name_to_index.count(name))
      throw_runtime_error("ODE with name " + name + " already added");
    this->add_element_pt(ode);
    name_to_index[name] = res;
    return res;
  }

  oomph::GeneralisedElement *ODEStorageMesh::get_ODE(std::string name)
  {
    if (!name_to_index.count(name))
      throw_runtime_error("ODE with name " + name + " not present");
    return this->element_pt(name_to_index[name]);
  }

  // Root-mean-square temporal error estimate (used for adaptive timestepping)
  // accumulated over all unpinned D0 dofs of all ODEs that opted into temporal
  // error estimation, weighted by each dof's configured error scale.
  double ODEStorageMesh::get_temporal_error_norm_contribution()
  {
    if (!this->nelement())
      return 0.0;
    double res = 0.0;
    double denom = 0.0;
    for (unsigned int i = 0; i < this->nelement(); i++)
    {
      auto *ode = dynamic_cast<BulkElementBase *>(this->element_pt(i));
      DynamicJITCode *ci = ode->get_jit_code();
      auto *ft = ci->get_func_table();
      if (!ft->has_temporal_estimators)
        continue;
      unsigned numvars = ft->info_D0.numfields;
      for (unsigned int j = 0; j < numvars; j++)
      {
        if (ft->temporal_error_scales[j] == 0.0)
          continue;
        if (!ode->internal_data_pt(j)->is_pinned(0))
        {
          double nodal_err = ode->internal_data_pt(j)->time_stepper_pt()->temporal_error_in_value(ode->internal_data_pt(j), 0);
          // [j], the FIELD - as the guard four lines up already has it - and not [i], the element.
          // With [i], every variable of a one-element ODE mesh (which is the usual case) was
          // weighted with variable 0's scale, so an ODE that weights more than one variable got the
          // wrong error norm and hence the wrong dt.
          res += nodal_err * nodal_err * ft->temporal_error_scales[j];
          denom += 1.0;
        }
      }
    }

    if (denom == 0)
      return 0.0;
    return res / denom;
  }

  // Interface meshes are built from FaceElements attached to a bulk mesh's boundary
  // and never adapted independently (they follow the bulk mesh's adaptation).
  InterfaceMesh::InterfaceMesh() : Mesh(), code(NULL), bulkmesh(NULL)
  {
    this->disable_adaptation();
    //		this->spatial_error_estimator_pt() = new DummyErrorEstimator();
  }
  InterfaceMesh::~InterfaceMesh()
  {
    for (unsigned i = 0; i < opposite_interior_facets.size(); i++)
      delete opposite_interior_facets[i];
    opposite_interior_facets.clear();
    //	 if (this->spatial_error_estimator_pt()) delete this->spatial_error_estimator_pt();
  }

  // Tells every interface (FaceElement-derived) element to recompute how its local
  // equations map onto the bulk element's global equation numbers, e.g. after the
  // bulk mesh's dof numbering has changed.
  void InterfaceMesh::update_equation_remapping()
  {
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      InterfaceElementBase *ife = dynamic_cast<InterfaceElementBase *>(this->element_pt(ie));
      ife->update_equation_remapping();
    }
  }

  // Writes each node's boundary/zeta coordinate (as seen from the interface) back
  // into the nodal-data buffer slot reserved for it, at the offset that follows the
  // Eulerian, Lagrangian and local-coordinate slots. Needed so the generated code
  // (which reads zeta straight out of that buffer) sees up-to-date values, e.g.
  // after the interface mesh moved or was rebuilt.
  void InterfaceMesh::update_zeta_in_buffer()
  {
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      DynamicJITCode *ci = be->get_jit_code();
      auto *functable = ci->get_func_table();
      auto &eleminfo = *be->get_eleminfo();
      unsigned offset_zeta=eleminfo.nodal_dim + functable->lagr_dim +be->dim(); // This is the offset for the zeta coordinate in the nodal data ( first Eulerian, then Lagrangian, then local coords. Finally zeta coords)
      oomph::Vector<double> zeta(be->dim(), 0.0);
      oomph::Vector<double> sinter(be->dim(), 0.0);
      for (unsigned int in=0;in<be->nnode();in++)
      {
        for (unsigned int iz=0;iz<be->dim();iz++)
        {
          //std::cout << "SETTING ZETA " << in << "  " << iz << " to ["<< offset_zeta+iz <<"]" << be->zeta_nodal(in,0,iz) << std::endl;
          *(be->get_eleminfo()->nodal_coords[in][offset_zeta+iz])=be->zeta_nodal(in,0,iz);
        }
      }
    }
  }

  // For DG fields living on a 1d interface, builds the pairing between each element's
  // "internal" face (touching a vertex it does not own uniquely) and the opposite
  // element/face sharing that vertex, so DG jump terms can be assembled across the
  // interface. Works by walking vertex nodes of every element and matching them up
  // via nodemap: the first element to visit a (possibly copied) vertex node registers
  // itself; the second visit records the pairing in both directions' output vectors.
  // Currently restricted to 1d interfaces (embedded in 2d bulk meshes).
  void InterfaceMesh::fill_internal_facet_buffers(std::vector<BulkElementBase *> &internal_elements, std::vector<int> &internal_face_dir, std::vector<BulkElementBase *> &opposite_elements, std::vector<int> &opposite_face_dir, std::vector<int> &opposite_already_at_index)
  {
    internal_elements.clear();
    internal_face_dir.clear();
    opposite_elements.clear();
    opposite_face_dir.clear();
    opposite_already_at_index.clear();
    std::map<oomph::Node *, std::pair<BulkElementBase *, int>> nodemap;
    std::set<oomph::Node *> completed_nodes;
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      if (be->dim() != 1)
        throw_runtime_error("DG on interfaces only works for 1d interfaces on 2d meshes at the moment");
      for (unsigned int ivn = 0; ivn < be->nvertex_node(); ivn++)
      {
        oomph::Node *npt = be->vertex_node_pt(ivn);
        if (npt->is_a_copy())
        {
          //       std::cout << "IS A COPY  " << npt << " -> " <<  npt->copied_node_pt() << std::endl;
          npt = npt->copied_node_pt();
        }
        if (!nodemap.count(npt))
        {
          if (completed_nodes.count(npt))
            throw_runtime_error("STRANGE, node already completed!");
          nodemap[npt] = std::make_pair(be, (ivn == 0 ? -1 : 1));
        }
        else
        {
          internal_elements.push_back(be);
          internal_face_dir.push_back((ivn == 0 ? -1 : 1));
          opposite_elements.push_back(nodemap[npt].first);
          opposite_face_dir.push_back(nodemap[npt].second);
          opposite_already_at_index.push_back(-1);
          completed_nodes.insert(npt);
        }
      }
    }
  }

  // Same purpose as Mesh::get_temporal_error_norm_contribution / ODEStorageMesh's
  // variant, but for interface fields: nodal contributions are only counted once per
  // node (tracked via handled_nodes_on_conti_spaces, since interface nodes are shared
  // between elements), plus contributions from the interface-only part of continuous
  // spaces (looked up via index_of_first_value_assigned_by_face_element) and from
  // elemental DL/D0 dofs. DG spaces are not yet handled here (see TODO below).
  double InterfaceMesh::get_temporal_error_norm_contribution()
  {
    if (!this->nelement())
      return 0.0;
    BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    DynamicJITCode *ci = be->get_jit_code();
    auto *ft = ci->get_func_table();
    if (!ft->has_temporal_estimators)
      return 0.0;
    double res = 0.0;
    double denom = 0.0;


    std::set<pyoomph::Node *> handled_nodes;
    std::vector<std::set<pyoomph::Node *>> handled_nodes_on_conti_spaces(ft->num_present_continuous_spaces);
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      be = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      const std::vector<std::vector<unsigned>> & node_index_to_elem=be->get_nodal_space_index_to_element_index_map();
      for (unsigned int is=0;is<ft->num_present_continuous_spaces;is++)
      {
        auto * space_info=ft->present_continuous_spaces[is];
        for (unsigned int in=0;in<be->get_eleminfo()->nnode_of_space[space_info->space_index];in++)
        {
          pyoomph::Node *n = static_cast<pyoomph::Node *>(be->node_pt(node_index_to_elem[space_info->space_index][in]));
          if (handled_nodes_on_conti_spaces[is].count(n))
            continue;
          handled_nodes_on_conti_spaces[is].insert(n);
          for (unsigned int j=0;j<space_info->numfields;j++)
          {
            if (ft->temporal_error_scales[j + space_info->buffer_offset_basebulk] == 0.0)
              continue;
            double nodal_err = n->time_stepper_pt()->temporal_error_in_value(n, j + space_info->nodal_offset_basebulk);
            res += nodal_err * nodal_err * ft->temporal_error_scales[j + space_info->buffer_offset_basebulk];
            denom += 1.0;
          }
          for (unsigned int j=0;j<space_info->numfields-space_info->numfields_basebulk;j++)
          {
            if (ft->temporal_error_scales[j + space_info->buffer_offset_interf] == 0.0)
              continue;
            unsigned int interf_id=space_info->interface_dof_indices[j];
            unsigned int valindex=dynamic_cast<oomph::BoundaryNodeBase *>(n)->index_of_first_value_assigned_by_face_element(interf_id);
            double nodal_err = n->time_stepper_pt()->temporal_error_in_value(n, valindex);
            res += nodal_err * nodal_err * ft->temporal_error_scales[j + space_info->buffer_offset_interf];
            denom += 1.0;            
          }
          
          handled_nodes_on_conti_spaces[is].insert(n);
        }
      }

      //TODO: DG Spaces



      for (unsigned int i = 0; i < ft->info_DL.numfields; i++)
      {
        if (ft->temporal_error_scales[i + ft->info_DL.buffer_offset_basebulk] == 0.0)
          continue;
        for (unsigned int j = 0; j < this->nelement(); j++)
        {
          BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(j));
          oomph::Data *d = be->internal_data_pt(i);
          for (unsigned int v = 0; v < d->nvalue(); v++)
          {
            double derr = d->time_stepper_pt()->temporal_error_in_value(d, v);
            res += derr * derr * ft->temporal_error_scales[i + ft->info_DL.buffer_offset_basebulk];
            denom += 1.0;
          }
        }
      }
      for (unsigned int i = 0; i < ft->info_D0.numfields; i++)
      {
        if (ft->temporal_error_scales[i + ft->info_D0.buffer_offset_basebulk] == 0.0)
          continue;
        for (unsigned int j = 0; j < this->nelement(); j++)
        {
          BulkElementBase *be = dynamic_cast<BulkElementBase *>(this->element_pt(j));
          oomph::Data *d = be->internal_data_pt(i + ft->info_DL.numfields);
          double derr = d->time_stepper_pt()->temporal_error_in_value(d, 0);
          res += derr * derr * ft->temporal_error_scales[i + ft->info_D0.buffer_offset_basebulk];
          denom += 1.0;
        }
      }
    }
    //	std::cout << " RESDENOM " << res << " " << denom << std::endl;
    // TODO: Discont
    if (denom == 0)
      return 0.0;
    return res / denom;
  }

  // Falls back from the generic Mesh implementation (which needs an actual node to
  // inspect, and interface meshes may have none) to the code's declared
  // nodal dimension, or finally to the bulk mesh's dimension if no code is set yet.
  unsigned InterfaceMesh::get_nodal_dimension()
  {
    unsigned np = Mesh::get_nodal_dimension();
    if (np)
      return np;
    if (code)
    {
      auto *ft = code->get_func_table();
      return ft->nodal_dim;
    }
    else if (bulkmesh)
    {
      np = bulkmesh->get_nodal_dimension();
    }
    return np;
  }

  // An interface element's dimension is one lower than that of the bulk elements it
  // is attached to (e.g. 1d line elements on a 2d bulk mesh).
  int InterfaceMesh::get_element_dimension()
  {
    int np = Mesh::get_element_dimension();
    if (np >= 0)
      return np;
    else if (bulkmesh)
    {
      np = bulkmesh->get_element_dimension();
      np--;
      if (np < -1)
        np = -1;
    }
    return np;
  }

  // Assigns a contiguous index to every distinct node referenced by this mesh's
  // elements (nodes are shared with the bulk mesh, so an interface mesh has no
  // Node_pt of its own and must enumerate nodes via its elements instead).
  void InterfaceMesh::fill_node_map(std::map<oomph::Node *, unsigned> &nodemap)
  {
    unsigned cnt = 0;
    for (unsigned int i = 0; i < this->nelement(); i++)
    {
      oomph::FiniteElement *FE = dynamic_cast<oomph::FiniteElement *>(this->element_pt(i));
      for (unsigned int j = 0; j < FE->nnode(); j++)
      {
        if (!nodemap.count(FE->node_pt(j)))
        {
          nodemap[FE->node_pt(j)] = cnt++;
        }
      }
    }
  }

  // Inverse of fill_node_map: returns nodes in enumeration order. In discontinuous
  // mode every element's nodes are listed separately (duplicates included, matching
  // per-element/discontinuous output layouts); otherwise each distinct node appears once.
  std::vector<oomph::Node *> InterfaceMesh::fill_reversed_node_map(bool discontinuous)
  {
    std::vector<oomph::Node *> result;
    std::set<oomph::Node *> handled;
    for (unsigned int i = 0; i < this->nelement(); i++)
    {
      oomph::FiniteElement *FE = dynamic_cast<oomph::FiniteElement *>(this->element_pt(i));
      for (unsigned int j = 0; j < FE->nnode(); j++)
      {
        if (discontinuous || (!handled.count(FE->node_pt(j))))
        {
          result.push_back(FE->node_pt(j));
          if (!discontinuous)
            handled.insert(FE->node_pt(j));
        }
      }
    }
    return result;
  }

  // pyoomph builds interface meshes itself, so oomph-lib never sets up a shared node scheme on them
  // and the base class version would return nothing. The nodes are the bulk mesh's nodes, so take the
  // bulk scheme - which both ranks agree on entry by entry - and translate it into this mesh's own
  // node numbering. Bulk nodes this interface does not contain become -1 rather than being dropped:
  // removing them would shift the entries and destroy the correspondence with the other rank's list.
  std::vector<int> InterfaceMesh::get_shared_node_numpy_indices(unsigned p)
  {
#ifdef OOMPH_HAS_MPI
    if (!bulkmesh)
      return std::vector<int>();
    std::map<oomph::Node *, unsigned> nodemap;
    this->fill_node_map(nodemap);
    unsigned n = bulkmesh->nshared_node(p);
    std::vector<int> res(n, -1);
    for (unsigned j = 0; j < n; j++)
    {
      auto it = nodemap.find(bulkmesh->shared_node_pt(p, j));
      if (it != nodemap.end())
        res[j] = (int)it->second;
    }
    return res;
#else
    return std::vector<int>();
#endif
  }

  // Counts nodes touched by this interface mesh's elements: unique nodes (shared
  // between elements) when continuous, or the sum of each element's node count when
  // discontinuous. See class comment on Mesh for why interface meshes need this
  // element-based counting instead of using nnode() directly.
  unsigned InterfaceMesh::count_nnode(bool discontinuous)
  {
    if (!discontinuous)
    {
      std::map<oomph::Node *, bool> counted;
      for (unsigned int i = 0; i < this->nelement(); i++)
      {
        oomph::FiniteElement *FE = dynamic_cast<oomph::FiniteElement *>(this->element_pt(i));
        for (unsigned int j = 0; j < FE->nnode(); j++)
        {
          counted[FE->node_pt(j)] = true;
        }
      }
      return counted.size();
    }
    else
    {
      unsigned res = 0;
      for (unsigned ie = 0; ie < this->nelement(); ie++)
        res += dynamic_cast<oomph::FiniteElement *>(this->element_pt(ie))->nnode();
      return res;
    }
  }

  // Currently disabled/unused feature (kept for reference): would zero out selected
  // bulk residual contributions at boundary nodes touched by this interface, for
  // bulk equations that this interface's code flags for nullification.
  void InterfaceMesh::nullify_selected_bulk_dofs()
  {
    throw_runtime_error("Nullified dofs are deactivated for now... Never used so far");
    /*
    if (!bulkmesh || !bulkmesh->nelement()) return;
    unsigned n_element = this->nelement();
    if (!n_element) return;
    auto * for_ci=dynamic_cast<BulkElementBase*>(bulkmesh->element_pt(0))->get_jit_code(); //Code to nullify the dofs
    auto * my_ci=dynamic_cast<BulkElementBase*>(this->element_pt(0))->get_jit_code(); //My code to nullify the dofs
    for (auto index : my_ci->nullify_bulk_residuals)
    {
      for(unsigned e=0;e<n_element;e++)
      {
       InterfaceElementBase * ielem=dynamic_cast<InterfaceElementBase*>(this->element_pt(e));
       for (unsigned int ni=0;ni<ielem->nnode();ni++)
       {
        auto * bn=dynamic_cast<BoundaryNode*>(ielem->node_pt(ni));
        if (!bn->nullified_dofs.count(for_ci)) bn->nullified_dofs[for_ci]=std::set<int>();
        bn->nullified_dofs[for_ci].insert(index);
       }
      }
    }
    */
  }

  // Destroys all of this interface mesh's own elements (its nodes are shared with
  // the bulk mesh and thus not owned/deleted here) prior to the bulk mesh being
  // adapted; interface elements are always fully rebuilt afterwards rather than
  // incrementally adapted. opposite_interior_facets may contain duplicate pointers
  // (shared between adjacent elements), so a seen-set avoids double deletion.
  void InterfaceMesh::clear_before_adapt()
  {
    // Before anything is deleted: the discontinuous values live in these elements' internal Data and have
    // no other home.
    this->snapshot_discontinuous_data();
    // And the halo/haloed lists point at the very elements about to go, so they have to go first.
    this->clear_halo_element_scheme();
    unsigned n_element = this->nelement();
    for (unsigned e = 0; e < n_element; e++)
    {
      delete this->element_pt(e);
    }
    this->flush_element_and_node_storage();
    std::set<oomph::FiniteElement *> delete_opposite_interior_facets;
    for (unsigned i = 0; i < opposite_interior_facets.size(); i++)
    {
      if (opposite_interior_facets[i] && !delete_opposite_interior_facets.count(opposite_interior_facets[i]))
      {
        delete_opposite_interior_facets.insert(opposite_interior_facets[i]);
        delete opposite_interior_facets[i];
      }
    }
    opposite_interior_facets.clear();
    this->bump_topology_generation();
  }

  // Both the locator and shape_at_s_DL read their buffer sizes out of eleminfo, so an element whose
  // eleminfo was never filled sizes an oomph::Shape from garbage and the write runs off the end.
  // Freshly generated interface elements are exactly that case (this cost a segfault inside
  // restore_discontinuous_data before the guard existed).
  static void ensure_eleminfo_filled(Mesh *m)
  {
    for (unsigned ie = 0; ie < m->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(m->element_pt(ie));
      if (e && !e->get_eleminfo()->alloced)
        e->fill_element_info(true);
    }
  }

  // Number of DG-space internal Data entries preceding the DL ones, which allocate_discontinous_fields
  // lays out as [DG spaces][DL fields][D0 fields].
  static unsigned dg_internal_data_offset(const JITFuncSpec_Table_FiniteElement_t *ft)
  {
    unsigned off = 0;
    for (unsigned i = 0; i < ft->num_present_dg_spaces; i++)
      off += ft->present_dg_spaces[i]->numfields_new;
    return off;
  }

  // The nodal DG spaces (D1/D2/D1TB/D2TB) this interface declares fields on ITSELF, in func-table
  // order. Fields inherited from the bulk are excluded: they are the bulk element's storage, read
  // here through external data, and they travel across an adaptation by the bulk's own father->son
  // route (BulkElementBase::further_build). A space with no nodes on this element - which is how a
  // TB space appears when the geometry never got its bubble node - is skipped, since it has no
  // storage to carry.
  static std::vector<JITFuncSpec_Table_FiniteElement_SpaceInfo_t *>
  own_dg_spaces(const JITFuncSpec_Table_FiniteElement_t *ft, BulkElementBase *e)
  {
    std::vector<JITFuncSpec_Table_FiniteElement_SpaceInfo_t *> res;
    for (unsigned i = 0; i < ft->num_present_dg_spaces; i++)
    {
      auto *si = ft->present_dg_spaces[i];
      if (!si->numfields_new)
        continue;
      if (!e->get_eleminfo()->nnode_of_space[si->space_index])
        continue;
      res.push_back(si);
    }
    return res;
  }

  // Basis functions per direction of a DG space, i.e. its polynomial order plus one: 3 for the
  // second-order spaces (D2/D2TB), 2 for the first-order ones. Drives the sampling density, since the
  // fit has to stay determined on each SON of a refined element, not merely on the element.
  static unsigned dg_space_nmode_1d(unsigned space_index)
  {
    return (space_index == SPACE_INDEX_D2TB || space_index == SPACE_INDEX_D2) ? 3 : 2;
  }

  // Samples every element on a lattice in its own local coordinates, on the CELL CENTRES of an even
  // subdivision rather than on nodes: after one refinement each son must still receive enough points
  // to determine a linear (DL) field on its own, and any lattice point shared by several sons - a
  // father's own nodes, and the midpoint of an odd lattice - arbitrates to one of them and leaves the
  // others empty or, worse, feeds a stranger (see below).
  //
  // The lattice is then shrunk towards the element's centre, so that no sample lies ON the element's
  // boundary. A sample sitting exactly on a shared node/edge belongs to two elements geometrically,
  // and the fields sampled here are DISCONTINUOUS, so letting it arbitrate to the neighbour feeds
  // that neighbour's fit a value from a different element. On the interior-facet skeleton this is not
  // an edge case at all: the facets created inside a refined element END on the surrounding facets,
  // so on the next unrefinement every one of them dropped a sample onto a surviving facet - a
  // constant field came back at ~5/6 of its value after a refine/unrefine round trip.
  // Where a sample point of a facet element sits, in Eulerian coordinates.
  //
  // A POINT facet is read off its single node rather than interpolated. oomph's
  // FaceElement::interpolated_x does not interpolate over the face element itself - it maps the local
  // coordinate into the element the face hangs off and asks that one. For a point interface that
  // element is the LINE interface element it terminates, which is a face element as well and has no
  // oomph-level shape() of its own, so the call lands in a pure virtual slot and aborts the process
  // ("pure virtual method called"). A point has one node and that node is its position anyway.
  static double sample_position(BulkElementBase *e, const oomph::Vector<double> &s, unsigned d)
  {
    return e->dim() ? e->interpolated_x(s, d) : e->node_pt(0)->x(d);
  }

  static void sample_local_coordinates(BulkElementBase *e, std::vector<oomph::Vector<double>> &out,
                                       unsigned nmode_1d = 2)
  {
    out.clear();
    const unsigned edim = e->dim();
    if (!edim) // a point interface has a single location and no local coordinate at all
    {
      out.push_back(oomph::Vector<double>());
      return;
    }
    // The fit needs nmode_1d coefficients per direction, and it must stay determined on a SON of this
    // element and not merely on the element itself - a nodal DG space needs more than DL ("D2" has
    // three per direction), and an underdetermined fit does not fail loudly, it falls back to a
    // constant and quietly drops the linear part of every surviving facet. So the lattice grows with
    // the widest basis present, at nmode_1d+1 points per son.
    //
    // CELL CENTRES of an EVEN lattice, not its nodes: an odd node lattice puts a sample exactly on
    // the midpoint of the element, and on the skeleton that midpoint becomes a NODE of the refined
    // mesh, shared not only by the two sons of this facet but by the brand-new facets that a refined
    // triangle grows inside itself (its midlines end there). The locator is free to hand such a point
    // to any of them, and the new facet it lands on then counts as restored, fits its single foreign
    // sample to a constant, and is neither reported nor recovered - a wrong value that looks
    // transferred. Off the midpoint the ambiguity does not arise: every sample lies strictly inside
    // exactly one son.
    const unsigned NS = 2 * (nmode_1d < 2 ? 2 : nmode_1d) + 2;
    // 0.8 keeps every sample well away from the element boundary. Cell centres already do that in a
    // tensor direction, but not on the hypotenuse of a simplex, which the tensor lattice hits exactly.
    const double shrink = 0.8;
    const double smin = e->s_min(), smax = e->s_max();
    unsigned total = 1;
    for (unsigned d = 0; d < edim; d++)
      total *= NS;
    oomph::Vector<double> centre(edim, 0.0);
    unsigned ncentre = 0;
    for (unsigned k = 0; k < total; k++)
    {
      oomph::Vector<double> s(edim);
      unsigned rem = k;
      for (unsigned d = 0; d < edim; d++)
      {
        s[d] = smin + (smax - smin) * (rem % NS + 0.5) / NS;
        rem /= NS;
      }
      // Discards the ~half of a tensor lattice that falls outside a simplex.
      if (e->local_coord_is_valid(s))
      {
        for (unsigned d = 0; d < edim; d++)
          centre[d] += s[d];
        ncentre++;
        out.push_back(s);
      }
    }
    if (!ncentre)
      return;
    for (unsigned d = 0; d < edim; d++)
      centre[d] /= ncentre;
    // The reference element is convex and the centre is interior to it, so a point pulled towards
    // the centre stays inside - this works for simplices (where clamping per coordinate would not,
    // the hypotenuse being diagonal) just as well as for tensor-product elements.
    for (auto &s : out)
      for (unsigned d = 0; d < edim; d++)
        s[d] = centre[d] + shrink * (s[d] - centre[d]);
  }

  void InterfaceMesh::snapshot_discontinuous_data()
  {
    discontinuous_snapshot.clear();
    if (!code || !this->nelement())
      return;
    auto *ft = code->get_func_table();
    const unsigned nDL = ft->info_DL.numfields, nD0 = ft->info_D0.numfields;

    ensure_eleminfo_filled(this);
    BulkElementBase *e0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    if (!e0 || !e0->ninternal_data())
      return;
    const auto dgspaces = own_dg_spaces(ft, e0);
    if (!nDL && !nD0 && dgspaces.empty())
      return;

    auto &snap = discontinuous_snapshot;
    snap.space_dim = e0->nodal_dimension();
    snap.nDL = nDL;
    snap.nD0 = nD0;
    snap.nDL_modes = e0->get_eleminfo()->nnode_DL;
    snap.ntstorage = e0->internal_data_pt(0)->time_stepper_pt()->ntstorage();
    unsigned nmode_1d = 2; // DL needs two coefficients per direction; a D2 space needs three
    for (auto *si : dgspaces)
    {
      snap.dg_space_index.push_back(si->space_index);
      snap.dg_numfields_new.push_back(si->numfields_new);
      snap.dg_nmodes.push_back(e0->get_eleminfo()->nnode_of_space[si->space_index]);
      nmode_1d = std::max(nmode_1d, dg_space_nmode_1d(si->space_index));
    }

    std::vector<oomph::Vector<double>> slist;
    std::vector<double> vDL, vD0;
    oomph::Vector<double> vDG;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      if (!e)
        continue;
      sample_local_coordinates(e, slist, nmode_1d);
      for (const auto &sloc : slist)
      {
        for (unsigned d = 0; d < snap.space_dim; d++)
          snap.coords.push_back(sample_position(e, sloc, d));
        for (unsigned t = 0; t < snap.ntstorage; t++)
        {
          // Order matches the internal-Data layout [DG][DL][D0], so the fit can walk both together.
          for (auto *si : dgspaces)
          {
            // get_DG_fields_at_s returns the space's inherited-from-bulk fields first and the ones
            // declared here last; only the latter are ours to carry.
            e->get_DG_fields_at_s(si->space_index, t, sloc, vDG);
            for (unsigned f = si->numfields - si->numfields_new; f < si->numfields; f++)
              snap.values.push_back(vDG[f]);
          }
          if (nDL)
          {
            e->get_interpolated_fields_DL(sloc, vDL, t);
            snap.values.insert(snap.values.end(), vDL.begin(), vDL.end());
          }
          if (nD0)
          {
            e->get_interpolated_fields_D0(sloc, vD0, t);
            snap.values.insert(snap.values.end(), vD0.begin(), vD0.end());
          }
        }
      }
    }
  }

  // Solves the small symmetric system A c = b in place by Gaussian elimination with partial
  // pivoting. Returns false on a negligible pivot, which is how an underdetermined fit (fewer
  // sample points in this element than DL modes, or points that happen to be collinear) announces
  // itself; the caller then falls back to a constant.
  static bool solve_small_system(std::vector<double> &A, std::vector<double> &b, unsigned n)
  {
    for (unsigned col = 0; col < n; col++)
    {
      unsigned piv = col;
      for (unsigned r = col + 1; r < n; r++)
        if (std::abs(A[r * n + col]) > std::abs(A[piv * n + col]))
          piv = r;
      if (std::abs(A[piv * n + col]) < 1e-13)
        return false;
      if (piv != col)
      {
        for (unsigned c = 0; c < n; c++)
          std::swap(A[piv * n + c], A[col * n + c]);
        std::swap(b[piv], b[col]);
      }
      for (unsigned r = col + 1; r < n; r++)
      {
        const double f = A[r * n + col] / A[col * n + col];
        if (f == 0.0)
          continue;
        for (unsigned c = col; c < n; c++)
          A[r * n + c] -= f * A[col * n + c];
        b[r] -= f * b[col];
      }
    }
    for (int r = (int)n - 1; r >= 0; r--)
    {
      double acc = b[r];
      for (unsigned c = r + 1; c < n; c++)
        acc -= A[r * n + c] * b[c];
      b[r] = acc / A[r * n + r];
    }
    return true;
  }

  // Least-squares fit of scattered values sampled inside ONE element onto that element's DL basis
  // (or, for D0, just their mean). The geometry-dependent part - the basis at the sample points and
  // the normal matrix built from it - is shared by every field and every time level, so it is built
  // once per element and then reused. Three sources of values feed into this: the snapshot taken
  // before an adaptation, the values pulled from the previous mesh after a remeshing, and the
  // optional recovery expression evaluated on a facet that neither of those could reach.
  struct ElementModeFit
  {
    unsigned nmode = 0, npts = 0;
    std::vector<double> psi_at; // npts x nmode
    std::vector<double> A0;     // nmode x nmode normal matrix
    unsigned n_fallback = 0;

    // `space_index` selects the basis to fit in: -1 is the DL modal basis, otherwise the nodal basis
    // of that DG space. Nothing else differs - both are partitions of unity over the element, which
    // is what makes the constant fallback below correct for either.
    void build(BulkElementBase *e, const std::vector<std::vector<double>> &slocs, int space_index,
               bool need_fit)
    {
      nmode = (space_index < 0 ? e->get_eleminfo()->nnode_DL
                               : e->get_eleminfo()->nnode_of_space[(unsigned)space_index]);
      npts = slocs.size();
      psi_at.assign(npts * (nmode ? nmode : 1), 1.0);
      A0.assign(nmode * nmode, 0.0);
      if (!need_fit || !nmode)
        return;
      for (unsigned p = 0; p < npts; p++)
      {
        oomph::Shape psi(nmode);
        oomph::Vector<double> sv(slocs[p].size());
        for (unsigned d = 0; d < sv.size(); d++)
          sv[d] = slocs[p][d];
        if (space_index < 0)
          e->shape_at_s_DL(sv, psi);
        else
          e->shape_of_space((unsigned)space_index, sv, psi);
        for (unsigned l = 0; l < nmode; l++)
          psi_at[p * nmode + l] = psi[l];
      }
      for (unsigned l = 0; l < nmode; l++)
        for (unsigned m = 0; m < nmode; m++)
        {
          double acc = 0.0;
          for (unsigned p = 0; p < npts; p++)
            acc += psi_at[p * nmode + l] * psi_at[p * nmode + m];
          A0[l * nmode + m] = acc;
        }
    }

    double mean(const std::vector<double> &vals) const
    {
      double m = 0.0;
      for (unsigned p = 0; p < npts; p++)
        m += vals[p];
      return m / npts;
    }

    // vals holds one value per sample point; coeffs comes back with nmode coefficients in whichever
    // basis build() was given.
    void fit(const std::vector<double> &vals, std::vector<double> &coeffs)
    {
      std::vector<double> A = A0;
      coeffs.assign(nmode, 0.0);
      for (unsigned p = 0; p < npts; p++)
        for (unsigned l = 0; l < nmode; l++)
          coeffs[l] += psi_at[p * nmode + l] * vals[p];
      if (!solve_small_system(A, coeffs, nmode))
      {
        // A Lagrange basis is a partition of unity, so every coefficient equal to the mean is
        // exactly the constant field - the right thing to keep when the fit is underdetermined.
        coeffs.assign(nmode, mean(vals));
        n_fallback++;
      }
    }
  };

  // The sample lattice, its physical and Lagrangian positions and the DL fit operator of one element,
  // shared by the initial and the Dirichlet condition so that the two cannot fit differently.
  struct DLSampleFit
  {
    std::vector<std::vector<double>> slocs;
    std::vector<std::array<double, 3>> xs, xis;
    ElementModeFit dlfit;

    bool build(BulkElementBase *el)
    {
      std::vector<oomph::Vector<double>> lattice;
      sample_local_coordinates(el, lattice, 2); // DL is two modes per direction
      slocs.assign(lattice.size(), std::vector<double>());
      for (unsigned p = 0; p < lattice.size(); p++)
        slocs[p].assign(lattice[p].begin(), lattice[p].end());

      dlfit.build(el, slocs, -1, true);
      if (!dlfit.nmode)
        return false;

      // The physical and Lagrangian position of every sample point. nlagrangian is taken from the node,
      // not from the element - see set_DL_initial_condition.
      const unsigned ndim = el->nodal_dimension();
      const unsigned nlagr = static_cast<pyoomph::Node *>(el->node_pt(0))->nlagrangian();
      xs.assign(slocs.size(), {0.0, 0.0, 0.0});
      xis.assign(slocs.size(), {0.0, 0.0, 0.0});
      for (unsigned p = 0; p < slocs.size(); p++)
      {
        oomph::Vector<double> sv(lattice[p]);
        oomph::Vector<double> np(ndim, 0.0);
        el->interpolated_x(sv, np);
        for (unsigned i = 0; i < ndim && i < 3; i++)
          xs[p][i] = np[i];
        // Interpolated from the NODES, not with interpolated_xi: that one loops over the element's
        // nlagrangian(), which is what was zero here in the first place.
        if (nlagr)
        {
          oomph::Shape psi(el->nnode());
          el->shape(sv, psi);
          for (unsigned n = 0; n < el->nnode(); n++)
          {
            auto *nod = static_cast<pyoomph::Node *>(el->node_pt(n));
            for (unsigned i = 0; i < nlagr && i < 3; i++)
              xis[p][i] += psi[n] * nod->xi(i);
          }
        }
      }
      return true;
    }
  };

  // Fills the DL coefficients of one element from an initial condition, by evaluating the IC on a
  // lattice of local sample points and least-squares fitting it onto the DL basis.
  //
  // This replaced a midpoint value plus a finite difference along each local coordinate, which was
  // wrong twice over. The DL coefficients are amplitudes in the shape_at_s_DL basis, not a value and
  // d/ds slopes, so even a linear field - which DL represents exactly - came out with the wrong
  // gradient. And the Lagrangian sample buffer was filled under `i < xlagr.size()`, the size of
  // get_Lagrangian_midpoint_from_local_coordinate(), i.e. the ELEMENT's nlagrangian(): that is zero
  // whenever the equations do not use Lagrangian coordinates, while the nodes still carry xi, so an IC
  // written in terms of lagrangian_x silently evaluated at the origin for every element and produced a
  // uniform field. Both are gone here: the fit is in the real basis, and the samples come from
  // interpolated_xi, bounded by what the nodes actually have.
  static void set_DL_initial_condition(BulkElementBase *el, DynamicJITCode *ci, const JITFuncSpec_Table_FiniteElement_t *ft,
                                       double *normal, unsigned icindex)
  {
    const unsigned nDL = ft->info_DL.numfields;
    if (!nDL || !el->nnode())
      return;

    DLSampleFit sf;
    if (!sf.build(el))
      return;
    const auto &slocs = sf.slocs;
    const auto &xs = sf.xs;
    const auto &xis = sf.xis;
    ElementModeFit &dlfit = sf.dlfit;

    std::vector<double> vals(slocs.size()), coeffs;
    for (unsigned fieldindex = 0; fieldindex < nDL; fieldindex++)
    {
      oomph::Data *d = el->internal_data_pt(fieldindex + ft->info_DL.internal_offset_new);
      auto *ts = d->time_stepper_pt();
      auto *Time_pt = ts->time_pt();
      for (unsigned t = 0; t < Time_pt->ndt(); t++)
      {
        const double time_local = Time_pt->time(t);
        for (unsigned p = 0; p < slocs.size(); p++)
        {
          double xb[3] = {xs[p][0], xs[p][1], xs[p][2]};
          double xl[3] = {xis[p][0], xis[p][1], xis[p][2]};
          vals[p] = ft->InitialConditionFunc[icindex](el->get_eleminfo(), fieldindex + ft->info_DL.buffer_offset_basebulk,
                                                      xb, xl, normal, time_local, 0, 0.0);
        }
        dlfit.fit(vals, coeffs);
        for (unsigned l = 0; l < dlfit.nmode; l++)
          d->set_value(t, l, coeffs[l]);
      }
    }
  }

  // A DirichletBC on a DL field, fitted onto the DL basis like the initial condition above (same lattice,
  // same operator, through DLSampleFit), and every coefficient pinned.
  //
  // This replaced a midpoint value plus one difference quotient per local direction, which assumed a
  // basis of "value at the centre of [s_min,s_max]^dim, d/ds per direction". That is the DL basis only
  // on quads and bricks. Every shape_at_s_DL is [1, s_0, s_1, ...], so the constant is the value at s=0:
  // on a triangle or tet that is a VERTEX, and the scheme put g at s=(0.5,0.5) there - a point on the
  // hypotenuse - and sampled its slopes at points outside the element. Measured with a linear g, which
  // DL represents exactly: relative L2 errors of 0.27 on triangles and 0.85 on tets, while quads, bricks
  // and lines came out exact to roundoff. The initial condition had been moved to the fit for the same
  // reason; this path had been left on the old scheme.
  //
  // The fit is linear in the samples, so the parameter derivative is the fit of the sampled dg/dp, and
  // it agrees with the value by construction.
  static void set_DL_Dirichlet_condition(BulkElementBase *el, const JITFuncSpec_Table_FiniteElement_t *ft, unsigned fieldindex,
                                         double *normal, bool only_update_vals, DirichletParameterDerivativeCollector *collect)
  {
    if (!el->nnode())
      return;
    DLSampleFit sf;
    if (!sf.build(el))
      return;
    oomph::Data *d = el->internal_data_pt(fieldindex + ft->info_DL.internal_offset_new);
    const int dfield = fieldindex + ft->info_DL.buffer_offset_basebulk;
    const unsigned npts = sf.slocs.size();
    std::vector<double> vals(npts), coeffs;
    auto *Time_pt = d->time_stepper_pt()->time_pt();

    // Pin-only: the coefficients stay what they are. Detected as in Generic_DirichletConditionDParameter.
    {
      double xb[3] = {sf.xs[0][0], sf.xs[0][1], sf.xs[0][2]};
      double xl[3] = {sf.xis[0][0], sf.xis[0][1], sf.xis[0][2]};
      if (std::isnan(ft->DirichletConditionFunc(el->get_eleminfo(), dfield, xb, xl, normal, Time_pt->time(0), std::numeric_limits<double>::quiet_NaN())))
      {
        if (!collect && !only_update_vals)
          for (unsigned l = 0; l < sf.dlfit.nmode; l++)
            d->pin(l);
        return;
      }
    }

    if (collect)
    {
      for (unsigned p = 0; p < npts; p++)
      {
        double xb[3] = {sf.xs[p][0], sf.xs[p][1], sf.xs[p][2]};
        double xl[3] = {sf.xis[p][0], sf.xis[p][1], sf.xis[p][2]};
        vals[p] = Generic_DirichletConditionDParameter(el, d, el->get_jit_code(), dfield, xb, xl, normal, collect);
      }
      sf.dlfit.fit(vals, coeffs);
      for (unsigned l = 0; l < sf.dlfit.nmode; l++)
        collect->entries[std::make_pair(d, l)] = coeffs[l];
      return;
    }

    for (unsigned t = 0; t < Time_pt->ndt(); t++)
    {
      const double time_local = Time_pt->time(t);
      for (unsigned p = 0; p < npts; p++)
      {
        double xb[3] = {sf.xs[p][0], sf.xs[p][1], sf.xs[p][2]};
        double xl[3] = {sf.xis[p][0], sf.xis[p][1], sf.xis[p][2]};
        vals[p] = ft->DirichletConditionFunc(el->get_eleminfo(), dfield, xb, xl, normal, time_local, 0.0);
      }
      sf.dlfit.fit(vals, coeffs);
      for (unsigned l = 0; l < sf.dlfit.nmode; l++)
        d->set_value(t, l, coeffs[l]);
    }
    if (!only_update_vals)
      for (unsigned l = 0; l < sf.dlfit.nmode; l++)
        d->pin(l);
  }

  // Local expressions can only be evaluated once the element's (and, for anything reading bulk or
  // opposite-side fields, the neighbouring elements') eleminfo buffers exist. Freshly built facet
  // elements have none of that yet at restore time.
  static void ensure_local_expr_evaluable(BulkElementBase *e)
  {
    if (!e->get_eleminfo()->alloced)
      e->fill_element_info(true);
    InterfaceElementBase *ie = e->as_interface_element();
    if (!ie)
      return;
    if (BulkElementBase *b = dynamic_cast<BulkElementBase *>(ie->bulk_element_pt()))
      ensure_local_expr_evaluable(b);
    if (InterfaceElementBase *o = ie->get_opposite_side())
      ensure_local_expr_evaluable(dynamic_cast<BulkElementBase *>(o));
  }

  // Fits sampled values back onto this mesh's own discontinuous element data, of every space.
  //
  // `snap` carries the values, `per_elem` the assignment "which sample landed in which of THIS mesh's
  // elements, at which local coordinate there" - the only thing the two callers disagree about.
  // restore_discontinuous_data() pushes its OWN pre-adaptation snapshot onto whatever element the
  // locator puts each sample in; interpolate_discontinuous_data_from() pulls the values of a still
  // living old mesh at each new element's own lattice points, restricted to the part of the old mesh
  // that element lies in.
  //
  // Elements that end up with no sample are filled from their __facet_recovery_<field> expressions if
  // every field has one, and otherwise left at zero and listed in discontinuous_unrestored_elements.
  // Returns how many elements were left at zero.
  unsigned InterfaceMesh::fit_discontinuous_data(const DiscontinuousSnapshot &snap, const DiscontinuousSampleMap &per_elem)
  {
    discontinuous_unrestored_elements.clear();
    auto *ft = code->get_func_table();
    const unsigned nDL = ft->info_DL.numfields, nD0 = ft->info_D0.numfields;
    if (!this->nelement())
      return 0;

    // The nodal DG block, ahead of DL/D0 in both the internal Data and the snapshot's value order.
    BulkElementBase *efirst = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    const auto dgspaces = efirst ? own_dg_spaces(ft, efirst)
                                 : std::vector<JITFuncSpec_Table_FiniteElement_SpaceInfo_t *>();
    unsigned nDG = 0, nmode_1d = 2;
    for (auto *si : dgspaces)
    {
      nDG += si->numfields_new;
      nmode_1d = std::max(nmode_1d, dg_space_nmode_1d(si->space_index));
    }

    // Opt-in per-field recovery for facets that receive no samples: a local expression named
    // __facet_recovery_<field> (see Equations.set_facet_recovery) evaluated on the same lattice the
    // snapshot uses and fitted the same way. This is the HDG answer for a facet created inside a
    // refined bulk element - its trace is defined by the bulk solution, not by the old skeleton.
    const unsigned nfield = nDG + nDL + nD0;
    std::vector<int> recovery_index(nfield, -1);
    bool any_recovery = false;
    for (unsigned i = 0; i < ft->numlocal_expressions; i++)
    {
      const std::string nam = ft->local_expressions_names[i];
      if (nam.compare(0, 17, "__facet_recovery_") != 0)
        continue;
      const std::string field = nam.substr(17);
      unsigned base = 0;
      for (auto *si : dgspaces)
      {
        // Only the fields declared at this level are carried, and they are the LAST ones of the space.
        for (unsigned fi = 0; fi < si->numfields_new; fi++)
          if (field == si->fieldnames[si->numfields - si->numfields_new + fi])
          { recovery_index[base + fi] = (int)i; any_recovery = true; }
        base += si->numfields_new;
      }
      for (unsigned fi = 0; fi < nDL; fi++)
        if (field == ft->info_DL.fieldnames[fi]) { recovery_index[nDG + fi] = (int)i; any_recovery = true; }
      for (unsigned fi = 0; fi < nD0; fi++)
        if (field == ft->info_D0.fieldnames[fi]) { recovery_index[nDG + nDL + fi] = (int)i; any_recovery = true; }
    }
    bool recovery_for_all = any_recovery;
    for (unsigned fi = 0; fi < nfield; fi++)
      if (recovery_index[fi] < 0) recovery_for_all = false;
    // An empty assignment means the snapshot is not usable here at all (none taken, taken against
    // different fields, or every sample rejected), so nothing below may read from it.
    const bool use_snapshot = !per_elem.empty();
    const unsigned stride = use_snapshot ? snap.ntstorage * nfield : 0;
    unsigned ntstorage = use_snapshot ? snap.ntstorage : 0;

    const unsigned dg_off = dg_internal_data_offset(ft);
    unsigned n_empty = 0, n_recovered = 0, n_fallback = 0;
    std::vector<std::vector<double>> slocs;
    std::vector<double> vals, coeffs;
    std::vector<oomph::Vector<double>> lattice;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      if (!e)
        continue;
      // Any of the element's discontinuous Data answers this; they share one time stepper. Asking
      // internal_data_pt(dg_off) - the head of the DL/D0 block - ran off the end of the list on an
      // interface that declares nodal DG fields and nothing else, which is precisely the case where
      // there is no DL/D0 block (segfault on the first remesh of a D1-only skeleton).
      if (!ntstorage && e->ninternal_data())
        ntstorage = e->internal_data_pt(0)->time_stepper_pt()->ntstorage();
      auto found = per_elem.find(e);
      const bool from_snapshot = (found != per_elem.end() && !found->second.empty());

      if (!from_snapshot && !any_recovery)
      {
        n_empty++;
        discontinuous_unrestored_elements.push_back(ie);
        continue;
      }

      // The sample locations: where the snapshot's points landed inside this element, or - for a
      // recovered element - the element's own lattice.
      slocs.clear();
      if (from_snapshot)
      {
        for (const auto &pt : found->second)
          slocs.push_back(pt.second);
      }
      else
      {
        sample_local_coordinates(e, lattice, nmode_1d);
        for (const auto &s : lattice)
          slocs.push_back(std::vector<double>(s.begin(), s.end()));
        ensure_local_expr_evaluable(e);
        if (!recovery_for_all)
        {
          n_empty++;
          discontinuous_unrestored_elements.push_back(ie);
        }
        else
          n_recovered++;
      }

      // One fit per basis: the DL modal one, plus the nodal basis of every DG space present. They
      // share the sample locations but not the shape functions, so the normal matrix is built once
      // per basis and reused across that basis's fields and all their time levels.
      ElementModeFit dlfit;
      dlfit.build(e, slocs, -1, nDL > 0);
      std::vector<ElementModeFit> dgfit(dgspaces.size());
      for (unsigned s = 0; s < dgspaces.size(); s++)
        dgfit[s].build(e, slocs, (int)dgspaces[s]->space_index, true);

      // Where field `fi` of the combined [DG][DL][D0] ordering is stored, and how it is fitted.
      // A D0 field has no basis at all - its single value is the mean.
      auto write_field = [&](unsigned fi, const std::vector<double> &v, unsigned t_lo, unsigned t_hi) {
        unsigned base = 0;
        for (unsigned s = 0; s < dgspaces.size(); s++)
        {
          if (fi < base + dgspaces[s]->numfields_new)
          {
            dgfit[s].fit(v, coeffs);
            oomph::Data *d = e->internal_data_pt(dgspaces[s]->internal_offset_new + (fi - base));
            for (unsigned t = t_lo; t < t_hi; t++)
              for (unsigned l = 0; l < dgfit[s].nmode; l++)
                d->set_value(t, l, coeffs[l]);
            return;
          }
          base += dgspaces[s]->numfields_new;
        }
        if (fi < nDG + nDL)
        {
          dlfit.fit(v, coeffs);
          oomph::Data *d = e->internal_data_pt(dg_off + (fi - nDG));
          for (unsigned t = t_lo; t < t_hi; t++)
            for (unsigned l = 0; l < dlfit.nmode; l++)
              d->set_value(t, l, coeffs[l]);
          return;
        }
        const double m = dlfit.mean(v);
        oomph::Data *d = e->internal_data_pt(dg_off + (fi - nDG));
        for (unsigned t = t_lo; t < t_hi; t++)
          d->set_value(t, 0, m);
      };

      if (from_snapshot)
      {
        const auto &pts = found->second;
        for (unsigned t = 0; t < ntstorage; t++)
        {
          for (unsigned fi = 0; fi < nfield; fi++)
          {
            vals.assign(pts.size(), 0.0);
            for (unsigned p = 0; p < pts.size(); p++)
              vals[p] = snap.values[(size_t)pts[p].first * stride + t * nfield + fi];
            write_field(fi, vals, t, t + 1);
          }
        }
      }
      else
      {
        for (unsigned fi = 0; fi < nfield; fi++)
        {
          if (recovery_index[fi] < 0)
            continue;
          vals.assign(slocs.size(), 0.0);
          for (unsigned p = 0; p < slocs.size(); p++)
          {
            oomph::Vector<double> sv(slocs[p].size());
            for (unsigned d = 0; d < sv.size(); d++)
              sv[d] = slocs[p][d];
            vals[p] = e->eval_local_expression_at_s((unsigned)recovery_index[fi], sv);
          }
          // The recovery expression sees the current state only, so the value it produces is written
          // to every time level: a facet that pops into existence with a consistent history has no
          // spurious time derivative at the next step, which zeroed history levels would create.
          write_field(fi, vals, 0, ntstorage);
        }
      }
      n_fallback += dlfit.n_fallback;
      for (const auto &f : dgfit)
        n_fallback += f.n_fallback;
    }
    (void)n_fallback;
    (void)n_recovered;
    return n_empty;
  }

  void InterfaceMesh::restore_discontinuous_data()
  {
    auto &snap = discontinuous_snapshot;
    discontinuous_unrestored_elements.clear();
    if (!this->nelement() || !code)
    {
      snap.clear();
      return;
    }
    auto *ft = code->get_func_table();
    const unsigned nDL = ft->info_DL.numfields, nD0 = ft->info_D0.numfields;
    ensure_eleminfo_filled(this);
    BulkElementBase *e0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    const auto dgspaces = e0 ? own_dg_spaces(ft, e0)
                             : std::vector<JITFuncSpec_Table_FiniteElement_SpaceInfo_t *>();
    if (!nDL && !nD0 && dgspaces.empty())
    {
      snap.clear();
      return;
    }
    // A snapshot taken against a different code describes different fields; there is nothing
    // sensible to fit from it, but the recovery pass below can still do its job. The nodal DG spaces
    // are part of that signature: same field COUNTS but a different space is still a different layout.
    DiscontinuousSnapshot now;
    now.nDL = nDL;
    now.nD0 = nD0;
    for (auto *si : dgspaces)
    {
      now.dg_space_index.push_back(si->space_index);
      now.dg_numfields_new.push_back(si->numfields_new);
      now.dg_nmodes.push_back(e0->get_eleminfo()->nnode_of_space[si->space_index]);
    }
    const bool have_snapshot = !snap.empty() && snap.same_fields_as(now);
    // No snapshot AT ALL is not an adaptation losing data: it is force_remesh() building this
    // skeleton from scratch, where the values arrive afterwards through
    // interpolate_discontinuous_data_from(). Warning here would be both wrong and harmful, since it
    // would consume the once-per-mesh flag before the transfer that can really fail has run.
    const bool warn_if_empty = !snap.empty();

    ensure_eleminfo_filled(this);

    const unsigned npoint = have_snapshot ? snap.coords.size() / snap.space_dim : 0;
    DiscontinuousSampleMap per_elem;
    unsigned n_unplaced = 0;
    if (have_snapshot && e0 && !e0->dim())
    {
      // A POINT interface - the end of a free surface, the corner where two boundaries meet - is
      // matched by position instead of being located. It has no extent to project onto (it is
      // codimension 2 in the surrounding space, which MeshPointLocator refuses outright), and it needs
      // none: an adaptation neither moves nodes nor adds or removes such a corner, so the new point
      // element sits exactly where the old one did and the match is a comparison, not a search.
      for (unsigned ie = 0; ie < this->nelement(); ie++)
      {
        BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
        if (!e || !e->nnode())
          continue;
        for (unsigned i = 0; i < npoint; i++)
        {
          double dist2 = 0.0, scale = 1.0;
          for (unsigned d = 0; d < snap.space_dim; d++)
          {
            const double x = e->node_pt(0)->x(d), dx = x - snap.coords[i * snap.space_dim + d];
            dist2 += dx * dx;
            scale = std::max(scale, std::fabs(x));
          }
          // The node does not move, so this is a round-off tolerance rather than a search radius:
          // it must never reach as far as another corner of the same domain.
          if (dist2 <= 1e-16 * scale * scale)
          {
            per_elem[e].push_back(std::make_pair(i, std::vector<double>()));
            break;
          }
        }
      }
      unsigned n_placed = 0;
      for (const auto &entry : per_elem)
        n_placed += entry.second.size();
      n_unplaced = npoint - n_placed;
    }
    else if (have_snapshot)
    {
      // Eulerian, because adaptation does not move nodes: a sample point taken on the old interface
      // lies on the new one to round-off, and the locator is in Project mode anyway (an interface is
      // codimension 1 in the space its positions live in).
      LocatorSetup lsetup;
      lsetup.space = LocatorSpace::Eulerian;
      // On the interior-facet skeleton the "interface" is a non-manifold soup of facets, and the
      // default projection slack of half an element size is far too generous there: when a bulk
      // element is UNREFINED, the sample points of the facets that lived inside it sit a quarter of
      // the coarse facet's length away from the surviving facets and were happily projected onto
      // them, dragging the fitted value towards whatever those vanishing facets held (typically the
      // zero of a never-recovered facet - a refine/unrefine round trip lost two thirds of a constant
      // field this way). Adaptation does not move nodes, so a sample that genuinely belongs to a
      // surviving facet lies on it to round-off; the only legitimate deviation is the curvature of an
      // interior edge that a macro element repositions on refinement, which is O(h*curvature*h).
      // Points beyond that are dropped and their facet is reported as unrestored - loud and
      // recoverable, rather than silently mixed. A REMESH cannot use this criterion at all, which is
      // what interpolate_discontinuous_data_from() is for.
      if (std::string(ft->domain_name) == "_internal_facets_")
        lsetup.max_projection_offset_factor = 0.02;
      MeshPointLocator locator(this, lsetup);
      LocationSet located = locator.locate_batch(snap.coords, npoint);
      for (unsigned i = 0; i < npoint; i++)
      {
        BulkElementBase *e = NULL;
        std::vector<double> sloc;
        if (located.resolve_local(i, e, sloc) && e)
          per_elem[e].push_back(std::make_pair(i, sloc));
        else
          n_unplaced++;
      }
    }

    const unsigned n_empty = this->fit_discontinuous_data(snap, per_elem);

    // Only n_empty is worth a warning: those elements really are left at zero. Unplaced sample points
    // on their own are the normal outcome of a COARSENING (the facets they came from no longer exist,
    // and deliberately dropping them is what keeps the fit on the surviving facets clean), so warning
    // about them alone would cry wolf on every unrefinement.
    if (n_empty && warn_if_empty && !warned_about_discontinuous_reset)
    {
      warned_about_discontinuous_reset = true;
      std::cout << "WARNING: transferring the discontinuous fields of interface '" << interfacename
                << "' across an adaptation left " << n_empty << " of " << this->nelement()
                << " new element(s) without a single sample point";
      if (n_unplaced)
        std::cout << " (" << n_unplaced << " of " << npoint << " old sample points could not be placed)";
      std::cout << ". Those elements keep the zero they were allocated with. Define a recovery expression"
                << " (Equations.set_facet_recovery) to fill them from the surrounding solution instead." << std::endl;
    }
    snap.clear();
  }

  // The chain of face indices from a bulk element down to one of its (sub)facets, as one long. Given
  // innermost first, the way the walk below collects them.
  //
  // A single index is passed through unchanged: that is the ordinary interface, and its address must
  // stay the one the interior-facet halo scheme and the already written state files use. Deeper chains
  // - an interface OF an interface, e.g. the point where a free surface meets a wall - pack one octal
  // digit per level, outermost first, behind a leading 1 that keeps the depth readable. Face indices
  // may be negative (oomph numbers the faces of a quad or a brick +-1..+-3), so each is zig-zagged
  // into a digit first. The leading 1 puts every packed chain at 8 or above, well clear of the plain
  // face indices, so the two encodings cannot be confused for one another.
  static long pack_face_chain(const std::vector<int> &faces_inner_to_outer)
  {
    if (faces_inner_to_outer.size() == 1)
      return faces_inner_to_outer[0];
    long code = 1;
    for (auto it = faces_inner_to_outer.rbegin(); it != faces_inner_to_outer.rend(); ++it)
    {
      long digit = (*it >= 0 ? 2L * (*it) : -2L * (*it) - 1);
      if (digit > 7)
        throw_runtime_error("Face index " + std::to_string(*it) + " is too large to be packed into an interface element key");
      code = code * 8 + digit;
    }
    return code;
  }

  // The bulk element an interface element ultimately hangs off, with the face index of every level on
  // the way (innermost first). An interface of an interface hangs off a face element, which has no
  // refinement tree and no base index of its own, so asking it for a structural key yields nothing and
  // the state file refused to be written at all. Descend instead until a genuine bulk element is reached.
  static oomph::FiniteElement *interface_bulk_element(oomph::GeneralisedElement *el, std::vector<int> &faces)
  {
    faces.clear();
    InterfaceElementBase *e = dynamic_cast<InterfaceElementBase *>(el);
    if (!e)
      return NULL;
    oomph::FiniteElement *cur = e;
    while (InterfaceElementBase *iel = dynamic_cast<InterfaceElementBase *>(cur))
    {
      faces.push_back(iel->face_index());
      cur = iel->bulk_element_pt();
    }
    return cur;
  }

  unsigned InterfaceMesh::get_structural_path_depth()
  {
    size_t depth = 0;
    std::vector<int> faces;
    std::vector<unsigned char> digits;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      oomph::FiniteElement *bulk = interface_bulk_element(this->element_pt(ie), faces);
      std::int64_t root = -1;
      if (bulk && Mesh::element_structural_key(bulk, root, digits))
        depth = std::max(depth, digits.size());
    }
    return (unsigned)depth;
  }

  // (root index, path words..., face) per element; width as in Mesh::get_element_structural_keys.
  std::vector<std::int64_t> InterfaceMesh::get_interface_element_structural_keys(unsigned width)
  {
    if (!width)
      width = Mesh::structural_key_width(this->get_structural_path_depth());
    std::vector<std::int64_t> res;
    res.reserve((size_t)(2 + width) * this->nelement());
    std::vector<int> faces;
    std::vector<unsigned char> digits;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      oomph::FiniteElement *bulk = interface_bulk_element(this->element_pt(ie), faces);
      std::int64_t root = -1;
      if (bulk && Mesh::element_structural_key(bulk, root, digits))
      {
        res.push_back(root);
        Mesh::pack_structural_path(digits, width, res);
        res.push_back(pack_face_chain(faces));
      }
      else
      {
        for (unsigned k = 0; k < 2 + width; k++)
          res.push_back(-1);
      }
    }
    return res;
  }

  // Carries this interface's own discontinuous fields - DL/D0 and the nodal DG spaces - over from the corresponding interface
  // mesh of a mesh that has just been REPLACED (Problem.force_remesh), rather than adapted. Driven
  // from InternalInterpolator.interpolate(), i.e. once the bulk fields of the new mesh are in place -
  // which is what the recovery expressions below need, since they read the bulk.
  //
  // The direction is the opposite of the adaptation path's. There, the old elements are already gone
  // when the new ones appear, so the only possible transfer is to PUSH a point cloud snapshotted
  // beforehand onto whatever comes out. Here the old mesh is still alive, so each new facet can PULL
  // the values it needs at its OWN sample points - which covers the new skeleton by construction,
  // whereas pushing assigns every old sample to exactly one new facet and therefore leaves a refined
  // skeleton half empty (measured: 42 of 132 facets with nothing at all on a 2x refining remesh).
  //
  // What it cannot inherit from the adaptation path is that path's accept-only-what-lies-on-the-facet
  // rule (2% of an element), because after a remesh nothing lies on anything. Merely widening the
  // slack is not a fix either: in a non-manifold facet soup the nearest old facet within half an
  // element can be one on the far side of a bulk element, carrying an entirely different trace. The
  // criterion is topological instead - every new facet is located in the OLD BULK mesh, and only old
  // facets OF the bulk element(s) it runs through may feed it. Those are exactly the traces
  // surrounding its position. Where that yields nothing the search widens by one ring of face
  // neighbours, and beyond that the element is left to its recovery expression, since a value from
  // further away says more about the search radius than about the solution.
  void InterfaceMesh::interpolate_discontinuous_data_from(InterfaceMesh *old)
  {
    if (!old || old == this || !code || !this->nelement())
      return;
    auto *ft = code->get_func_table();
    const unsigned nDL = ft->info_DL.numfields, nD0 = ft->info_D0.numfields;
    if (!nDL && !nD0 && !ft->num_present_dg_spaces)
      return;
    // own_dg_spaces() reads the per-space node counts out of eleminfo, and a facet element that has
    // just been rebuilt has none yet - so this has to come before the spaces are asked for, not with
    // the rest of the setup below.
    ensure_eleminfo_filled(this);
    BulkElementBase *e0 = dynamic_cast<BulkElementBase *>(this->element_pt(0));
    const auto dgspaces = e0 ? own_dg_spaces(ft, e0)
                             : std::vector<JITFuncSpec_Table_FiniteElement_SpaceInfo_t *>();
    unsigned nDG = 0, nmode_1d = 2;
    for (auto *si : dgspaces)
    {
      nDG += si->numfields_new;
      nmode_1d = std::max(nmode_1d, dg_space_nmode_1d(si->space_index));
    }
    if (!nDL && !nD0 && !nDG)
      return;
    if (!old->code)
      throw_runtime_error("Cannot transfer the discontinuous fields of interface '" + interfacename + "': the previous mesh has no generated code attached");
    auto *oft = old->code->get_func_table();
    // Normally both meshes are driven by the very same code, so this can only fire when the
    // equations were redefined together with the mesh (Problem.redefine_problem).
    std::string mismatch;
    if (oft->info_DL.numfields != nDL || oft->info_D0.numfields != nD0)
      mismatch = "the previous mesh has " + std::to_string(oft->info_DL.numfields) + " DL and " + std::to_string(oft->info_D0.numfields) +
                 " D0 field(s), the new one " + std::to_string(nDL) + " and " + std::to_string(nD0);
    for (unsigned i = 0; i < nDL && mismatch.empty(); i++)
      if (std::string(oft->info_DL.fieldnames[i]) != std::string(ft->info_DL.fieldnames[i]))
        mismatch = "DL field " + std::to_string(i) + " is '" + std::string(oft->info_DL.fieldnames[i]) + "' on the previous mesh and '" + std::string(ft->info_DL.fieldnames[i]) + "' on the new one";
    for (unsigned i = 0; i < nD0 && mismatch.empty(); i++)
      if (std::string(oft->info_D0.fieldnames[i]) != std::string(ft->info_D0.fieldnames[i]))
        mismatch = "D0 field " + std::to_string(i) + " is '" + std::string(oft->info_D0.fieldnames[i]) + "' on the previous mesh and '" + std::string(ft->info_D0.fieldnames[i]) + "' on the new one";
    if (!mismatch.empty())
      throw_runtime_error("Cannot transfer the discontinuous fields of interface '" + interfacename + "' from the previous mesh: " + mismatch +
                          ". They are matched by name and space, in order, and must agree on both sides.");

    if (!old->nelement())
      return; // nothing to take values from; the new facets keep what rebuild_after_adapt left them
    ensure_eleminfo_filled(old); // its elements are evaluated below, not merely searched
    BulkElementBase *oe0 = dynamic_cast<BulkElementBase *>(old->element_pt(0));
    if (!e0 || !oe0 || !oe0->ninternal_data())
      return;
    // The nodal DG spaces have to line up as well - same spaces, same own fields, same node counts -
    // since the pulled block is read positionally, one scalar per own field per space.
    const auto odgspaces = own_dg_spaces(oft, oe0);
    if (odgspaces.size() != dgspaces.size())
      mismatch = "the previous mesh declares " + std::to_string(odgspaces.size()) + " nodal discontinuous space(s) here, the new one " +
                 std::to_string(dgspaces.size());
    for (unsigned s = 0; s < dgspaces.size() && mismatch.empty(); s++)
    {
      if (odgspaces[s]->space_index != dgspaces[s]->space_index || odgspaces[s]->numfields_new != dgspaces[s]->numfields_new)
        mismatch = "nodal discontinuous space " + std::to_string(s) + " is '" + std::string(odgspaces[s]->space_name) +
                   "' with " + std::to_string(odgspaces[s]->numfields_new) + " own field(s) on the previous mesh and '" +
                   std::string(dgspaces[s]->space_name) + "' with " + std::to_string(dgspaces[s]->numfields_new) + " on the new one";
      else if (oe0->get_eleminfo()->nnode_of_space[odgspaces[s]->space_index] != e0->get_eleminfo()->nnode_of_space[dgspaces[s]->space_index])
        mismatch = "the elements of space '" + std::string(dgspaces[s]->space_name) + "' have different node counts on the two meshes";
    }
    if (!mismatch.empty())
      throw_runtime_error("Cannot transfer the discontinuous fields of interface '" + interfacename + "' from the previous mesh: " + mismatch +
                          ". They are matched by name and space, in order, and must agree on both sides.");
    const unsigned sdim = e0->nodal_dimension();
    const unsigned nfield = nDG + nDL + nD0;
    const unsigned ntstorage = oe0->internal_data_pt(0)->time_stepper_pt()->ntstorage();

    // The query points: every new facet's own sample lattice. The same lattice the adaptation
    // snapshot uses, and for the same reason - shrunk towards the centre, so that no point sits on a
    // facet end where it would ask the wrong side of the skeleton. Its density follows the widest DG
    // basis present, exactly as there, so that a facet whose points are partly rejected by the
    // topological filter below still has enough left to determine the fit.
    std::vector<double> probe;
    std::vector<std::vector<double>> probe_s;
    std::vector<unsigned> probe_first(this->nelement() + 1, 0);
    std::vector<oomph::Vector<double>> lattice;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      probe_first[ie] = probe_s.size();
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      if (!e)
        continue;
      sample_local_coordinates(e, lattice, nmode_1d);
      for (const auto &s : lattice)
      {
        probe_s.push_back(std::vector<double>(s.begin(), s.end()));
        for (unsigned d = 0; d < sdim; d++)
          probe.push_back(sample_position(e, s, d));
      }
    }
    probe_first[this->nelement()] = probe_s.size();
    const unsigned npoint = probe_s.size();
    if (!npoint)
      return;

    // Which old BULK element each query point falls in. This is what makes the pull well posed: it
    // says which part of the old skeleton is entitled to answer.
    std::vector<BulkElementBase *> in_old_bulk(npoint, (BulkElementBase *)NULL);
    Mesh *oldbulk = old->get_bulk_mesh();
    if (oldbulk && oldbulk->nelement())
    {
      LocatorSetup bsetup;
      bsetup.space = LocatorSpace::Eulerian;
      MeshPointLocator bulkloc(oldbulk, bsetup);
      LocationSet blocated = bulkloc.locate_batch(probe, npoint);
      std::vector<double> s;
      for (unsigned p = 0; p < npoint; p++)
      {
        BulkElementBase *b = NULL;
        if (blocated.resolve_local(p, b, s) && b)
          in_old_bulk[p] = b;
      }
    }

    // The old traces at those points. Project mode with the default slack: a query point lies inside
    // an old bulk element, not on an old facet, so the offset is genuinely up to half an element.
    LocatorSetup ssetup;
    ssetup.space = LocatorSpace::Eulerian;
    MeshPointLocator skelloc(old, ssetup);
    LocationSet slocated = skelloc.locate_batch(probe, npoint);
    EvalRequest req;
    req.DL_fields = (nDL > 0);
    req.D0_fields = (nD0 > 0);
    req.DG_fields = (nDG > 0);
    for (unsigned t = 0; t < ntstorage; t++)
      req.time_levels.push_back(t);
    const unsigned vpp = slocated.values_per_point(req);
    if (vpp != ntstorage * nfield)
      throw_runtime_error("Internal error transferring the discontinuous fields of interface '" + interfacename + "': the old skeleton evaluates to " +
                          std::to_string(vpp) + " values per point, expected " + std::to_string(ntstorage * nfield));
    std::vector<double> pulled = slocated.evaluate(req);

    // LocationSet::evaluate writes its blocks in one fixed order (continuous, DL, D0, DG), while the
    // fit reads a snapshot in the internal-Data order [DG][DL][D0]. One rotation per time level here,
    // rather than a convention flag on either side.
    if (nDG && (nDL || nD0))
    {
      std::vector<double> level(nfield);
      for (size_t off = 0; off + nfield <= pulled.size(); off += nfield)
      {
        std::copy(pulled.begin() + off, pulled.begin() + off + nfield, level.begin());
        std::copy(level.begin() + (nDL + nD0), level.end(), pulled.begin() + off);
        std::copy(level.begin(), level.begin() + (nDL + nD0), pulled.begin() + off + nDG);
      }
    }

    // Face neighbours in the old bulk mesh, for the widening fallback. An interior facet IS the
    // shared face of the two elements it separates, so the old skeleton already is that adjacency.
    std::map<BulkElementBase *, std::set<BulkElementBase *>> old_neighbours;
    for (unsigned oe = 0; oe < old->nelement(); oe++)
    {
      InterfaceElementBase *ie = dynamic_cast<InterfaceElementBase *>(old->element_pt(oe));
      if (!ie)
        continue;
      BulkElementBase *a = dynamic_cast<BulkElementBase *>(ie->bulk_element_pt());
      InterfaceElementBase *opp = ie->get_opposite_side();
      BulkElementBase *b = (opp ? dynamic_cast<BulkElementBase *>(opp->bulk_element_pt()) : NULL);
      if (a && b)
      {
        old_neighbours[a].insert(b);
        old_neighbours[b].insert(a);
      }
    }

    // Which old facet answered for each query point, as the pair of old bulk elements it separates.
    std::vector<std::pair<BulkElementBase *, BulkElementBase *>> facet_owner(npoint);
    std::vector<double> s_unused;
    unsigned n_unplaced = 0;
    for (unsigned p = 0; p < npoint; p++)
    {
      BulkElementBase *of = NULL;
      if (!slocated.resolve_local(p, of, s_unused) || !of)
      {
        n_unplaced++;
        continue;
      }
      InterfaceElementBase *ife = dynamic_cast<InterfaceElementBase *>(of);
      if (!ife)
        continue;
      InterfaceElementBase *opp = ife->get_opposite_side();
      facet_owner[p] = std::make_pair(dynamic_cast<BulkElementBase *>(ife->bulk_element_pt()),
                                      opp ? dynamic_cast<BulkElementBase *>(opp->bulk_element_pt()) : (BulkElementBase *)NULL);
    }

    DiscontinuousSampleMap per_elem;
    unsigned n_rejected = 0;
    for (unsigned ie = 0; ie < this->nelement(); ie++)
    {
      BulkElementBase *e = dynamic_cast<BulkElementBase *>(this->element_pt(ie));
      if (!e)
        continue;
      std::set<BulkElementBase *> allowed;
      for (unsigned p = probe_first[ie]; p < probe_first[ie + 1]; p++)
        if (in_old_bulk[p])
          allowed.insert(in_old_bulk[p]);
      // Two rounds at most: the old element(s) the facet runs through, then one ring of their face
      // neighbours. An empty `allowed` means the facet is nowhere in the old mesh at all (a remesh
      // may change the geometry itself), and then there is nothing to restrict with.
      std::vector<std::pair<unsigned, std::vector<double>>> kept;
      for (unsigned round = 0; round < 2 && kept.empty(); round++)
      {
        if (round == 1)
        {
          if (allowed.empty())
            break;
          std::set<BulkElementBase *> wider = allowed;
          for (auto *b : allowed)
          {
            auto nb = old_neighbours.find(b);
            if (nb != old_neighbours.end())
              wider.insert(nb->second.begin(), nb->second.end());
          }
          if (wider.size() == allowed.size())
            break;
          allowed.swap(wider);
        }
        for (unsigned p = probe_first[ie]; p < probe_first[ie + 1]; p++)
        {
          const auto &o = facet_owner[p];
          if (!o.first && !o.second)
            continue; // this point found no old facet at all
          if (allowed.empty() || (o.first && allowed.count(o.first)) || (o.second && allowed.count(o.second)))
            kept.push_back(std::make_pair(p, probe_s[p]));
        }
      }
      if (kept.empty())
        n_rejected++;
      else
        per_elem[e] = kept;
    }

    // The pulled values are now laid out the way the fit expects a snapshot to be - time levels
    // outermost, then [DG][DL][D0] - and their positions are the new elements' own lattice points, so
    // the local coordinates handed over are exact rather than projected.
    DiscontinuousSnapshot pulled_snap;
    pulled_snap.space_dim = sdim;
    pulled_snap.nDL = nDL;
    pulled_snap.nD0 = nD0;
    pulled_snap.nDL_modes = e0->get_eleminfo()->nnode_DL;
    for (auto *si : dgspaces)
    {
      pulled_snap.dg_space_index.push_back(si->space_index);
      pulled_snap.dg_numfields_new.push_back(si->numfields_new);
      pulled_snap.dg_nmodes.push_back(e0->get_eleminfo()->nnode_of_space[si->space_index]);
    }
    pulled_snap.ntstorage = ntstorage;
    pulled_snap.coords.swap(probe);
    pulled_snap.values.swap(pulled);

    const unsigned n_empty = this->fit_discontinuous_data(pulled_snap, per_elem);
    if (n_empty && !warned_about_discontinuous_reset)
    {
      warned_about_discontinuous_reset = true;
      std::cout << "WARNING: transferring the discontinuous fields of interface '" << interfacename
                << "' from the previous mesh left " << n_empty << " of " << this->nelement()
                << " new element(s) without a usable value (" << n_rejected
                << " found nothing from the part of the old mesh they lie in, " << n_unplaced << " of " << npoint
                << " sample points found no old facet at all). Those elements keep the zero they were"
                << " allocated with. Define a recovery expression (Equations.set_facet_recovery) to fill them"
                << " from the surrounding solution instead." << std::endl;
    }
  }

  // Populates Boundary_element_pt/Face_index_at_boundary for a 1d interface mesh
  // (points as boundary "faces"): a vertex node of a line element that also lies on
  // one of the parent's possible_bounds boundaries makes that element a boundary
  // element there, with Face_index +/-1 marking the left/right end.
  void InterfaceMesh::setup_boundary_information1d(pyoomph::Mesh *, const std::set<unsigned> &possible_bounds)
  {
    // const unsigned n_bound = nboundary();
    oomph::MapMatrixMixed<unsigned, oomph::FiniteElement *, oomph::Vector<int> *> boundary_identifier;
    const unsigned n_element = nelement();

    /*		    std::cout << "ITNEF " << this->interfacename << std::endl;
                  std::cout << "POSS BOUNDS " ;
            for (auto boundary : possible_bounds) {std::cout << "  " << boundary ;}
            std::cout << std::endl;*/

    for (unsigned e = 0; e < n_element; e++)
    {
      oomph::FiniteElement *fe_pt = finite_element_pt(e);
      if (fe_pt->dim() == 1)
      {
        const unsigned n_node = fe_pt->nnode_1d();
        for (unsigned n = 0; n < n_node; n++)
        {
          std::set<unsigned> *boundaries_pt = 0;
          fe_pt->node_pt(n)->get_boundaries_pt(boundaries_pt);
          if (boundaries_pt != 0)
          {
            std::set<unsigned> mybounds;

            /*		    std::cout << "  ON BOUNDS " ;
                    for (auto boundary : *boundaries_pt) {std::cout << "  " << boundary ;}
                    std::cout << std::endl;*/

            std::set_intersection(boundaries_pt->begin(), boundaries_pt->end(), possible_bounds.begin(), possible_bounds.end(), std::inserter(mybounds, mybounds.begin()));

            /*		    std::cout << "  INTERSECT " ;
                    for (auto boundary : mybounds) {std::cout << "  " << boundary ;}
                    std::cout << std::endl;*/

            for (auto boundary : mybounds)
            {
              Boundary_element_pt[boundary].push_back(fe_pt);
              Face_index_at_boundary[boundary].push_back((n == 0 ? -1 : 1));
            }
          }
        }
      }
    }
  }

  // 2d counterpart of setup_boundary_information1d: for each candidate local face
  // direction of a quad or triangle bulk element (quads: +/-1,+/-2 for the four
  // edges; tris: 0,1,2), intersects the boundary sets of every node on that face
  // with the running set of possible boundaries. What remains after visiting all of
  // the face's nodes is the set of boundaries the whole face lies on.
  void InterfaceMesh::setup_boundary_information2d(pyoomph::Mesh *, const std::set<unsigned> &possible_bounds)
  {
    // const unsigned n_bound = nboundary();
    oomph::MapMatrixMixed<unsigned, oomph::FiniteElement *, oomph::Vector<int> *> boundary_identifier;
    const unsigned n_element = nelement();

    /*		    std::cout << "ITNEF " << this->interfacename << std::endl;
                  std::cout << "POSS BOUNDS " ;
            for (auto boundary : possible_bounds) {std::cout << "  " << boundary ;}
            std::cout << std::endl;*/

    for (unsigned e = 0; e < n_element; e++)
    {
      BulkElementBase *fe_pt = dynamic_cast<BulkElementBase *>(finite_element_pt(e));
      if (!fe_pt)
        continue;
      if (fe_pt->dim() == 2)
      {
        const unsigned n_node = fe_pt->nnode_1d();
        if (dynamic_cast<BulkElementQuad2dC2 *>(fe_pt) || dynamic_cast<BulkElementQuad2dC1 *>(fe_pt))
        {
          std::vector<int> bound_dirs{-1, 1, -2, 2};
          for (int dir : bound_dirs)
          {
            std::set<unsigned> mybounds = possible_bounds;
            for (unsigned n = 0; n < n_node; n++)
            {
              std::set<unsigned> *boundaries_pt = 0;
              fe_pt->boundary_node_pt(dir, n)->get_boundaries_pt(boundaries_pt);
              if (boundaries_pt != 0)
              {
                std::set<unsigned> newinter;
                std::set_intersection(boundaries_pt->begin(), boundaries_pt->end(), mybounds.begin(), mybounds.end(), std::inserter(newinter, newinter.begin()));
                mybounds = newinter;
              }
              else
              {
                mybounds.clear();
                break;
              }
            }

            for (auto boundary : mybounds)
            {
              Boundary_element_pt[boundary].push_back(fe_pt);
              Face_index_at_boundary[boundary].push_back(dir);
            }
          }
        }
        else if (dynamic_cast<BulkElementTri2dC2 *>(fe_pt) || dynamic_cast<BulkElementTri2dC1 *>(fe_pt))
        {
          std::vector<int> bound_dirs{0, 1, 2};
          for (int dir : bound_dirs)
          {
            std::set<unsigned> mybounds = possible_bounds;
            for (unsigned n = 0; n < n_node; n++)
            {
              std::set<unsigned> *boundaries_pt = 0;
              fe_pt->boundary_node_pt(dir, n)->get_boundaries_pt(boundaries_pt);
              if (boundaries_pt != 0)
              {
                std::set<unsigned> newinter;
                std::set_intersection(boundaries_pt->begin(), boundaries_pt->end(), mybounds.begin(), mybounds.end(), std::inserter(newinter, newinter.begin()));
                mybounds = newinter;
              }
              else
              {
                mybounds.clear();
                break;
              }
            }

            for (auto boundary : mybounds)
            {
              Boundary_element_pt[boundary].push_back(fe_pt);
              Face_index_at_boundary[boundary].push_back(dir);
            }
          }
        }
        else
        {
          throw_runtime_error("Unknown element type found here");
        }
      }
    }
  }

  // Top-level driver that sets up this interface mesh's boundary lookup tables by
  // inheriting the parent (bulk) mesh's boundary names/indices, but excluding the
  // "pseudo-boundaries" introduced by this interface and any interface stacked on
  // top of it (interfaces-on-interfaces), since those are not real geometric
  // boundaries of the underlying domain. Dispatches to the 1d/2d helpers depending
  // on element dimensionality.
  void InterfaceMesh::setup_boundary_information(pyoomph::Mesh *parent)
  {
    boundary_names = parent->get_boundary_names(); // Just make a copy of it. However, not all will be non-empty
    this->set_nboundary(boundary_names.size());
    const unsigned n_bound = nboundary();
    // Wipe/allocate storage for arrays
    Boundary_element_pt.clear();
    Face_index_at_boundary.clear();
    Boundary_element_pt.resize(n_bound);
    Face_index_at_boundary.resize(n_bound);
    // std::cout << "SETTING UP BOUNDARY INFO FOR " << interfacename << std::endl;
    // Find out the boundaries that are shared with the parent
    InterfaceMesh *imesh = this;
    // Mesh *root;
    std::set<std::string> to_rem_names;
    // Find the root mesh and mark all interface names to be removed from the boundary look-up
    while (imesh)
    {
      // root = imesh->bulkmesh;
      to_rem_names.insert(imesh->interfacename);
      imesh = dynamic_cast<InterfaceMesh *>(imesh->bulkmesh);
    }
    std::set<unsigned> to_rem_inds;
    for (const auto& n : to_rem_names)
    {
      for (unsigned int j = 0; j < boundary_names.size(); j++)
      {
        if (boundary_names[j] == n)
        {
          to_rem_inds.insert(j);
          break;
        }
      }
    }
    // Collect every "real" boundary index (i.e. not one of the excluded interface
    // pseudo-boundaries) touched by any node of this interface's elements.
    std::set<unsigned> possible_bounds;
    for (unsigned int el = 0; el < this->nelement(); el++)
    {
      oomph::FiniteElement *elem = dynamic_cast<oomph::FiniteElement *>(this->element_pt(el));
      for (unsigned int ni = 0; ni < elem->nnode(); ni++)
      {
        std::set<unsigned> *boundaries_pt = 0;
        elem->node_pt(ni)->get_boundaries_pt(boundaries_pt);
        if (boundaries_pt)
        {
          std::set<unsigned> mybounds;
          std::set_difference(boundaries_pt->begin(), boundaries_pt->end(), to_rem_inds.begin(), to_rem_inds.end(), std::inserter(mybounds, mybounds.begin()));
          for (auto bi : mybounds)
          {
            // Found (possibly) a real boundary
            possible_bounds.insert(bi);
          }
        }
      }
    }

    if (!possible_bounds.empty() && this->nelement())
    {
      /* for (auto bi :possible_bounds)
       {
        std::cout << "IN INTERFACE " << interfacename << "  WE COULD HAVE " << boundary_names[bi] << std::endl;
       }*/
      unsigned dim = dynamic_cast<oomph::FiniteElement *>(this->element_pt(0))->dim();
      if (dim == 1)
      {
        this->setup_boundary_information1d(parent, possible_bounds);
      }
      else if (dim == 0)
      {
        // Makes no sense... Or, probably it does.. when you have e.g. two contact angles and you want to add only on one side... //TODO
      }
      else if (dim == 2)
      {
        this->setup_boundary_information2d(parent, possible_bounds);
      }
      else
      {
        throw_runtime_error("Cannot do this for dimension " + std::to_string(dim) + " yet");
      }
    }

    Lookup_for_elements_next_boundary_is_setup = true;
  }

  // The nodal discontinuous (D1/D2/...) fields THIS interface level declares itself, as
  // "name (space)" entries. [numfields_bulk,numfields) is exactly that set: an interface that merely
  // READS a DG field of the domain it sits on does not own any storage for it, and numfields_bulk
  // rather than numfields_basebulk keeps a field an intermediate interface owns reported on that
  // interface only, not again on every interface of it.
  //
  // A pure query nowadays. It used to be the predicate of three guards (adaptation, remeshing,
  // distribution), all of which are gone: every discontinuous space is carried across a skeleton
  // rebuild now.
  std::vector<std::string> InterfaceMesh::get_own_nodal_dg_fields() const
  {
    std::vector<std::string> res;
    if (!code)
      return res;
    auto *ft = code->get_func_table();
    for (unsigned int i = 0; i < ft->num_present_dg_spaces; i++)
    {
      auto *space_info = ft->present_dg_spaces[i];
      for (unsigned int f = space_info->numfields_bulk; f < space_info->numfields; f++)
        res.push_back(std::string(space_info->fieldnames[f]) + " (" + space_info->space_name + ")");
    }
    return res;
  }

  // Rebuilds this interface mesh from scratch after the bulk mesh has been adapted (interface
  // elements are never incrementally adapted, see clear_before_adapt). The interface's own
  // discontinuous values survive via snapshot_discontinuous_data()/restore_discontinuous_data().
  void InterfaceMesh::rebuild_after_adapt()
  {
    if (code)
    {
      // Nodal DG (D1/D2/...) facet fields used to be refused here, on the grounds that their values
      // sit in per-node slots of the element's internal Data and there was "no get_interpolated_fields_Dx()
      // to sample them with". That was never quite true - BulkElementBase::get_DG_fields_at_s() has
      // always interpolated exactly those slots, it is what the bulk father->son transfer uses - and
      // snapshot_discontinuous_data()/fit_discontinuous_data() now carry them alongside DL/D0, fitting
      // each in its own nodal basis.

      // Interface-owned discontinuous fields used only to be reset to zero here - current value AND time
      // history - because clear_before_adapt() destroys the internal Data holding them. A field its
      // own residual determines algebraically recovered at the next solve, which is why this went
      // unnoticed for a long time; anything carrying history across the adaptation was silently
      // wrong. snapshot_discontinuous_data() sampled them before the deletion, and
      // restore_discontinuous_data() below fits them back on.
    }
    if (!bulkmesh)
    {
      std::ostringstream err_info;      
      err_info<<"Code: "<<code;
      if (code)
      {
        err_info<<", Func table: "<<code->get_func_table();
        err_info<<", Func table name: "<<code->get_func_table()->domain_name;
      }
      throw_runtime_error("bulkmesh was not set, code: "+err_info.str());
    }

    bulkmesh->generate_interface_elements(interfacename, this, code);
    // this->nullify_selected_bulk_dofs();
    this->bump_topology_generation();
    // Only now do the elements to restore into exist.
    this->restore_discontinuous_data();
  }

  // Stores the information needed to (re)build this interface mesh's elements later
  // (via rebuild_after_adapt/generate_interface_elements): which bulk mesh it is
  // attached to, under which boundary/interface name, and which generated code
  // instance defines its fields. Also pre-resolves the interface dof indices.
  void InterfaceMesh::set_rebuild_information(Mesh *_bulkmesh, std::string intername, DynamicJITCode *interface_jitcode)
  {
    bulkmesh = _bulkmesh;
    interfacename = intername;
    code = interface_jitcode;
    auto idofs=code->setup_interface_dof_indices();
    /*for (auto &idof : idofs)
    {
      std::cout << "INTERFACE DOF " << idof.first << "  " << idof.second << std::endl;
    }*/
  }

  // See the declaration in nodes.hpp. Cached rather than read per call because
  // InterfaceElementBase::vertex_match_distance2 asks once per candidate vertex pair, and getenv is a
  // linear scan of the environment. Refreshed by assign_interface_topological_ids(), i.e. once per mesh
  // per adaptation -- without that the value would be frozen at whatever the first query saw, and a test
  // that sets the variable in-process (monkeypatch) would silently measure the wrong build.
  namespace
  {
    int topo_keys_disabled_cache = -1;
  }

  void refresh_topological_interface_key_setting()
  {
    const char *e = getenv("PYOOMPH_DISABLE_TOPOLOGICAL_INTERFACE_KEYS");
    topo_keys_disabled_cache = (e && std::string(e) != "0") ? 1 : 0;
  }

  bool topological_interface_keys_disabled()
  {
    if (topo_keys_disabled_cache < 0) refresh_topological_interface_key_setting();
    return topo_keys_disabled_cache == 1;
  }

  // The same element-for-element pairing as connect_interface_elements_by_kdtree, on the cross-domain
  // topological node identity instead of the positions: exact equality of a 128-bit digest rather than a
  // nearest-neighbour lookup with an epsilon, so it also stops being a question of how far the two sides'
  // vertices have drifted apart under ALE. The caller has checked that every vertex carries an id.
  void InterfaceMesh::connect_interface_elements_topologically(InterfaceMesh *other)
  {
    std::map<std::set<std::pair<unsigned long long, unsigned long long>>, BulkElementBase *> nodes_to_elemB;
    for (unsigned int ieB = 0; ieB < other->nelement(); ieB++)
    {
      BulkElementBase *eB = dynamic_cast<BulkElementBase *>(other->element_pt(ieB));
      std::set<std::pair<unsigned long long, unsigned long long>> ids;
      for (unsigned int inB = 0; inB < eB->nvertex_node(); inB++)
      {
        const std::array<unsigned long long, 2> &id =
            static_cast<pyoomph::Node *>(eB->vertex_node_pt(inB))->get_interface_topological_id();
        ids.insert(std::make_pair(id[0], id[1]));
      }
      nodes_to_elemB[ids] = eB;
    }
    for (unsigned int ieA = 0; ieA < this->nelement(); ieA++)
    {
      BulkElementBase *eA = dynamic_cast<BulkElementBase *>(this->element_pt(ieA));
      std::set<std::pair<unsigned long long, unsigned long long>> ids;
      for (unsigned int inA = 0; inA < eA->nvertex_node(); inA++)
      {
        const std::array<unsigned long long, 2> &id =
            static_cast<pyoomph::Node *>(eA->vertex_node_pt(inA))->get_interface_topological_id();
        ids.insert(std::make_pair(id[0], id[1]));
      }
      auto found = nodes_to_elemB.find(ids);
      if (found == nodes_to_elemB.end())
      {
        pyoomph::Node *n0 = static_cast<pyoomph::Node *>(eA->vertex_node_pt(0));
        std::string posstring = "";
        for (unsigned int d = 0; d < n0->ndim(); d++) posstring += std::to_string(n0->x(d)) + (d + 1 < n0->ndim() ? "," : "");
        // Keep the "Cannot locate opposite" wording of the position-based matcher: it is the phrase that
        // is in every log, test and note about this failure, and the cause is the same one.
        throw_runtime_error("Cannot locate opposite interface element, matching topologically (one of its vertices "
                            "is at x=(" + posstring + ")). The two sides of the interface do not carry the same "
                            "facets, which Problem.check_interface_conformity() reports in detail.");
      }
      BulkElementBase *eB = found->second;
      InterfaceElementBase *iA = eA->as_interface_element();
      InterfaceElementBase *iB = eB->as_interface_element();
      iA->set_opposite_interface_element(iB, this->opposite_offset_vector);
      iB->set_opposite_interface_element(iA, this->reversed_opposite_offset_vector);
    }
  }

  // Pairs up each element of this interface mesh with the geometrically coincident
  // element of `other` (e.g. the same physical interface seen from the two adjacent
  // bulk domains), by matching sets of vertex-node positions via a KD-tree of
  // `other`'s vertex coordinates. Used to set up "opposite" element pointers needed
  // for two-sided interface coupling (e.g. two-phase flow contact conditions).
  void InterfaceMesh::connect_interface_elements_by_kdtree(InterfaceMesh *other)
  {
    if (!this->nelement() || !other->nelement())
      return;
    // Prefer the cross-domain TOPOLOGICAL identity over the positions. The two sides' interface vertices
    // coincide only when both domains can represent the same geometry: a C2 side's interface is a
    // quadratic curve through three nodes, a C1 side's is the chord between two of them, and a refinement
    // then promotes an off-chord midside node to a vertex on one side while creating a chord midpoint on
    // the other -- at which point the KD-tree below reports "Cannot locate opposite node". See
    // pyoomph::Node::interface_topological_id and dev_docs/interface_refinement_coupling.md section 14.3.
    //
    // The offset is what rules the topological path out for a periodic/translated pair: there the two
    // sides are DIFFERENT template facets, related only by the translation, and no topological identity
    // can bridge that. Those keep the KD-tree.
    //
    // A coincident pair is ALWAYS matched topologically; a vertex without an id is an error, not a reason
    // to fall back to positions (InterfaceElementBase::require_interface_topological_id).
    bool topological = !topological_interface_keys_disabled();
    for (double o : this->opposite_offset_vector)
      if (o != 0.0) topological = false;
    if (topological)
    {
      // Resolve first: not every route that creates nodes goes through adapt_finalise() - the state
      // loader replays the refinement with refine_selected_elements_by_index and rebuilds the interfaces
      // straight after. Idempotent, and a no-op once every node has an id.
      for (InterfaceMesh *side : {this, other})
        if (side->get_bulk_mesh()) side->get_bulk_mesh()->assign_interface_topological_ids();
      for (InterfaceMesh *side : {this, other})
        for (unsigned int ie = 0; ie < side->nelement(); ie++)
        {
          BulkElementBase *e = dynamic_cast<BulkElementBase *>(side->element_pt(ie));
          for (unsigned int in = 0; in < e->nvertex_node(); in++)
            InterfaceElementBase::require_interface_topological_id(e->vertex_node_pt(in));
        }
    }
    if (topological)
    {
      connect_interface_elements_topologically(other);
      return;
    }
    std::map<std::set<int>, BulkElementBase *> nodes_to_elemB;

    unsigned ndimB = dynamic_cast<BulkElementBase *>(other->element_pt(0))->nodal_dimension();
    unsigned ndimA = dynamic_cast<BulkElementBase *>(this->element_pt(0))->nodal_dimension();
    KDTree treeB(ndimB);

    // Index every vertex position of `other`'s elements and remember, per element,
    // the set of KD-tree point indices its vertices map to.
    for (unsigned int ieB = 0; ieB < other->nelement(); ieB++)
    {
      BulkElementBase *eB = dynamic_cast<BulkElementBase *>(other->element_pt(ieB));
      std::set<int> indices;
      //    std::cout << "INDICES B " ;
      for (unsigned int inB = 0; inB < eB->nvertex_node(); inB++)
      {
        int ind;
        oomph::Node *nB = eB->vertex_node_pt(inB);
        if (ndimB == 3)
          ind = treeB.add_point_if_not_present(nB->x(0), nB->x(1), nB->x(2));
        else if (ndimB == 2)
          ind = treeB.add_point_if_not_present(nB->x(0), nB->x(1));
        else
          ind = treeB.add_point_if_not_present(nB->x(0));
        indices.insert(ind);
        //  std::cout << ind << "  " ;
      }
      //  std::cout << std::endl;
      nodes_to_elemB[indices] = eB;
    }

    // For each of this mesh's elements, look up the same vertex positions in
    // treeB (point_present, i.e. lookup-only, no insertion) and find the element
    // of `other` with the matching index set, which must be the geometric opposite.
    for (unsigned int ieA = 0; ieA < this->nelement(); ieA++)
    {
      BulkElementBase *eA = dynamic_cast<BulkElementBase *>(this->element_pt(ieA));
      std::set<int> indices;
      //  std::cout << "INDICES A " ;
      for (unsigned int inA = 0; inA < eA->nvertex_node(); inA++)
      {
        int ind;
        oomph::Node *nA = eA->vertex_node_pt(inA);
        if (ndimA == 3)
          ind = treeB.point_present(nA->x(0), nA->x(1), nA->x(2));
        else if (ndimA == 2)
          ind = treeB.point_present(nA->x(0), nA->x(1));
        else
          ind = treeB.point_present(nA->x(0));
        if (ind < 0)
        {
          std::string posstring="";
          for (unsigned int inda=0;inda<ndimA;inda++) posstring+=std::to_string(nA->x(inda))+(inda+1<ndimA ? "," : "");
          throw_runtime_error("Cannot locate opposite node at x=("+posstring+")");
        }
        indices.insert(ind);
        //  std::cout << ind << "  " ;
      }
      //  std::cout << std::endl;
      if (!nodes_to_elemB.count(indices))
      {
        throw_runtime_error("Cannot locate opposite element");
      }
      BulkElementBase *eB = nodes_to_elemB[indices];

      InterfaceElementBase *iA = eA->as_interface_element();
      InterfaceElementBase *iB = eB->as_interface_element();
      iA->set_opposite_interface_element(iB,this->opposite_offset_vector);
      iB->set_opposite_interface_element(iA,this->reversed_opposite_offset_vector);
    }
  }

  // Sets the offset vector used when comparing/relating this interface's geometry to
  // its opposite side (e.g. across a periodic boundary); the reversed copy is the
  // negated vector, used when looking the other way (opposite -> this).
  void InterfaceMesh::set_opposite_interface_offset_vector(const std::vector<double> & offset)
  {
    this->opposite_offset_vector=offset;
    this->reversed_opposite_offset_vector=offset;
    for (unsigned int i=0;i<this->reversed_opposite_offset_vector.size();i++) this->reversed_opposite_offset_vector[i]=-this->reversed_opposite_offset_vector[i];
  }

  ///////
  /*
  BulkNodeIterator::iterator::iterator(Mesh *m) : msh(m), pos(0), access(NodeAccess(m->get_problem())) { access.current_node=dynamic_cast<pyoomph::NodeWithFieldIndicesBase*>(msh->node_pt(pos));}
  BulkNodeIterator::iterator::iterator(Mesh *m,unsigned p) :msh(m), pos(p), access(NodeAccess(m->get_problem())) { access.current_node=dynamic_cast<pyoomph::NodeWithFieldIndicesBase*>(msh->node_pt(pos));}
  BulkNodeIterator::iterator::iterator(Mesh *m,unsigned p,bool Only_For_End) :msh(m), pos(p), access(NodeAccess(m->get_problem())) { access.current_node=NULL;}
  BulkNodeIterator::iterator & BulkNodeIterator::iterator::operator++() { access.current_node=dynamic_cast<pyoomph::NodeWithFieldIndicesBase*>(msh->node_pt(++pos)); return *this; }
  BulkNodeIterator::iterator BulkNodeIterator::begin() { return {mesh}; }
  BulkNodeIterator::iterator BulkNodeIterator::end() { return {mesh,mesh->nnode(),true}; }
  */

  // Leaf-visitor callback (see DynamicTree::dynamic_traverse_leaves in mesh.hpp):
  // if this tree node's element has been flagged for refinement, splits it into its
  // son elements and constructs the corresponding son tree nodes.
  void DynamicTree::dynamic_split_if_required()
  {
    if (Object_pt->to_be_refined())
    {
      oomph::Vector<BulkElementBase *> new_elements_pt;
      auto *beb = dynamic_cast<BulkElementBase *>(Object_pt);
      beb->dynamic_split(new_elements_pt);
      unsigned n_sons = new_elements_pt.size();
      Son_pt.resize(n_sons);
      DynamicTree *father_pt = this;
      for (unsigned i_son = 0; i_son < n_sons; i_son++)
      {
        Son_pt[i_son] = construct_son(new_elements_pt[i_son], father_pt, i_son);
        Son_pt[i_son]->object_pt()->initial_setup();
        // std::cout << "CONSTRUCTED SONS FATHER " << dynamic_cast<BulkElementBase*>(Son_pt[i_son]->object_pt())->father_element_pt() << "   " << father_pt << std::endl;
        // dynamic_cast<BulkElementBase*>(Son_pt[i_son]->object_pt())->father_element_pt()=father_pt;
      }
    }
  }

  ////////////////

  // Registers a freshly created element in the mesh, wires up its node pointers,
  // gives its internal data the same time stepper as the mesh's nodes, and records
  // its initial (undeformed) size/quality as a reference for later quality/ALE
  // computations. The per-element integration order override, if configured in the
  // generated code's func table, is applied here too.
  unsigned TemplatedMeshBase::add_new_element(pyoomph::BulkElementBase *new_el, std::vector<pyoomph::Node *> nodes)
  {
    unsigned res = Element_pt.size();
    Element_pt.push_back(new_el);
    for (unsigned int i = 0; i < new_el->nnode(); i++)
    {
      new_el->node_pt(i) = nodes[i];
    }

    for (unsigned int i = 0; i < new_el->ninternal_data(); i++)
    {
      new_el->internal_data_pt(i)->set_time_stepper(nodes[0]->time_stepper_pt(), false);
    }
    new_el->initial_cartesian_nondim_size = new_el->size();
    new_el->initial_quality_factor = new_el->get_quality_factor();

    // See the same change in BulkElementBase::create_from_template: read the code off the element
    // that was just built rather than off the ambient construction side channel.
    if (new_el->get_jit_code()->get_func_table()->integration_order)
    {
      new_el->set_integration_order(new_el->get_jit_code()->get_func_table()->integration_order);
    }
    return res;
  }

#ifdef OOMPH_HAS_MPI

  // MPI-only: reconciles hanging-node status of halo/haloed nodes across processor
  // boundaries for elements with nonuniformly spaced nodes, and reconstructs any
  // missing halo master nodes so that hanging-node constraints are consistent on
  // every processor. This is a pyoomph-side adaptation of oomph-lib's own
  // Missing_masters_functions machinery (see oomph-lib's synchronise_hanging_nodes);
  // the implementation below closely follows that logic and retains its original
  // inline comments/PARANOID diagnostics.
  void TemplatedMeshBase::additional_synchronise_hanging_nodes(const unsigned &ncont_interpolated_values)
  {
    // Check if additional synchronisation of hanging nodes is disabled
    if (is_additional_synchronisation_of_hanging_nodes_disabled() == true)
    {
      return;
    }

    // This provides all the node-adding helper functions required to reconstruct
    // the missing halo master nodes on this processor
    using namespace Missing_masters_functions;

    double t_start = 0.0;
    double t_end = 0.0;
    if (oomph::Global_timings::Doc_comprehensive_timings)
    {
      t_start = oomph::TimingHelpers::timer();
    }

    // Store number of processors and current process
    MPI_Status status;
    int n_proc = Comm_pt->nproc();
    int my_rank = Comm_pt->my_rank();

#ifdef PARANOID
    // Paranoid check to make sure nothing else is using the
    // external storage. This will need to be changed at some
    // point if we are to use non-uniformly spaced nodes in
    // multi-domain problems.
    bool err = false;
    // Print out external storage
    for (int d = 0; d < n_proc; d++)
    {
      if (d != my_rank)
      {
        // Check to see if external storage is being used by anybody else
        if (nexternal_haloed_node(d) != 0)
        {
          err = true;
          oomph::oomph_info << "Processor " << my_rank << "'s external haloed nodes with processor " << d << " are:" << std::endl;
          for (unsigned i = 0; i < nexternal_haloed_node(d); i++)
          {
            oomph::oomph_info << "external_haloed_node_pt(" << d << "," << i << ") = " << external_haloed_node_pt(d, i) << std::endl;
            oomph::oomph_info << "x = ( " << external_haloed_node_pt(d, i)->x(0) << " , " << external_haloed_node_pt(d, i)->x(1) << " )" << std::endl;
          }
        }
      }
    }
    for (int d = 0; d < n_proc; d++)
    {
      if (d != my_rank)
      {
        // Check to see if external storage is being used by anybody else
        if (nexternal_halo_node(d) != 0)
        {
          err = true;
          oomph::oomph_info << "Processor " << my_rank << "'s external halo nodes with processor " << d << " are:" << std::endl;
          for (unsigned i = 0; i < nexternal_halo_node(d); i++)
          {
            oomph::oomph_info << "external_halo_node_pt(" << d << "," << i << ") = " << external_halo_node_pt(d, i) << std::endl;
            oomph::oomph_info << "x = ( " << external_halo_node_pt(d, i)->x(0) << " , " << external_halo_node_pt(d, i)->x(1) << " )" << std::endl;
          }
        }
      }
    }
    if (err)
    {
      std::ostringstream err_stream;
      err_stream << "There are already some nodes in the external storage"
                 << std::endl
                 << "for this mesh. This bit assumes that nothing else"
                 << std::endl
                 << "uses this storage (for now).";
      throw OomphLibError(
          err_stream.str(),
          OOMPH_CURRENT_FUNCTION,
          OOMPH_EXCEPTION_LOCATION);
    }
#endif

    // Compare the halo and haloed nodes for discrepancies in hanging status

    // Storage for the hanging status of halo/haloed nodes on elements
    oomph::Vector<oomph::Vector<int>> haloed_hanging(n_proc);
    oomph::Vector<oomph::Vector<int>> halo_hanging(n_proc);

    // Storage for the haloed nodes with discrepancies in their hanging status
    // with each processor
    oomph::Vector<std::map<oomph::Node *, unsigned>>
        haloed_hanging_node_with_discrepancy_pt(n_proc);

    if (oomph::Global_timings::Doc_comprehensive_timings)
    {
      t_start = oomph::TimingHelpers::timer();
    }

    // Store number of continuosly interpolated values as int
    int ncont_inter_values = ncont_interpolated_values;

    // Loop over processes: Each processor checks that is haloed nodes
    // with proc d have consistent hanging stats with halo counterparts.
    for (int d = 0; d < n_proc; d++)
    {

      // No halo with self: Setup hang info for my haloed nodes with proc d
      // then get ready to receive halo info from processor d.
      if (d != my_rank)
      {

        // Loop over haloed nodes
        unsigned nh = nhaloed_node(d);
        for (unsigned j = 0; j < nh; j++)
        {
          // Get node
          oomph::Node *nod_pt = haloed_node_pt(d, j);

          // Loop over the hanging status for each interpolated variable
          // (and the geometry)
          for (int icont = -1; icont < ncont_inter_values; icont++)
          {
            // Store the hanging status of this haloed node
            if (nod_pt->is_hanging(icont))
            {
              unsigned n_master = nod_pt->hanging_pt(icont)->nmaster();
              haloed_hanging[d].push_back(n_master);
            }
            else
            {
              haloed_hanging[d].push_back(0);
            }
          }
        }

        // Receive the hanging status information from the corresponding process
        unsigned count_haloed = haloed_hanging[d].size();

#ifdef PARANOID
        // Check that number of halo and haloed data match
        unsigned tmp = 0;
        MPI_Recv(&tmp, 1, MPI_UNSIGNED, d, 0, Comm_pt->mpi_comm(), &status);
        if (tmp != count_haloed)
        {
          std::ostringstream error_stream;
          error_stream << "Number of halo data, " << tmp
                       << ", does not match number of haloed data, "
                       << count_haloed << std::endl;
          throw oomph::OomphLibError(
              error_stream.str(),
              OOMPH_CURRENT_FUNCTION,
              OOMPH_EXCEPTION_LOCATION);
        }
#endif

        // Get the data (if any)
        if (count_haloed != 0)
        {
          halo_hanging[d].resize(count_haloed);
          MPI_Recv(&halo_hanging[d][0], count_haloed, MPI_INT, d, 0,
                   Comm_pt->mpi_comm(), &status);
        }
      }
      else // d==my_rank, i.e. current process: Send halo hanging status
           // to process dd where it's received (see above) and compared
           // and compared against the hang status of the haloed nodes
      {
        for (int dd = 0; dd < n_proc; dd++)
        {
          // No halo with yourself
          if (dd != d)
          {

            // Storage for halo hanging status and counter
            oomph::Vector<int> local_halo_hanging;

            // Loop over halo nodes
            unsigned nh = nhalo_node(dd);
            for (unsigned j = 0; j < nh; j++)
            {
              // Get node
              oomph::Node *nod_pt = halo_node_pt(dd, j);

              // Loop over the hanging status for each interpolated variable
              // (and the geometry)
              for (int icont = -1; icont < ncont_inter_values; icont++)
              {
                // Store hanging status of halo node
                if (nod_pt->is_hanging(icont))
                {
                  unsigned n_master = nod_pt->hanging_pt(icont)->nmaster();
                  local_halo_hanging.push_back(n_master);
                }
                else
                {
                  local_halo_hanging.push_back(0);
                }
              }
            }

            // Send the information to the relevant process
            unsigned count_halo = local_halo_hanging.size();

#ifdef PARANOID
            // Check that number of halo and haloed data match
            MPI_Send(&count_halo, 1, MPI_UNSIGNED, dd, 0, Comm_pt->mpi_comm());
#endif

            // Send data (if any)
            if (count_halo != 0)
            {
              MPI_Send(&local_halo_hanging[0], count_halo, MPI_INT,
                       dd, 0, Comm_pt->mpi_comm());
            }
          }
        }
      }
    }

    if (oomph::Global_timings::Doc_comprehensive_timings)
    {
      t_end = oomph::TimingHelpers::timer();
      oomph::oomph_info << "Time for first all-to-all in additional_synchronise_hanging_nodes(): "
                        << t_end - t_start << std::endl;
      t_start = oomph::TimingHelpers::timer();
    }

    // Now compare equivalent halo and haloed vectors to find discrepancies.
    // It is possible that a master node may not be on either process involved
    // in the halo-haloed scheme; to work round this, we use the shared_node
    // storage scheme, which stores all nodes that are on each pair of processors
    // in the same order on each of the two processors

    // Loop over domains: Each processor checks consistency of hang status
    // of its haloed nodes with proc d against the halo counterpart. Haloed
    // wins if there are any discrepancies.
    for (int d = 0; d < n_proc; d++)
    {
      // No halo with yourself
      if (d != my_rank)
      {
        // Counter for traversing haloed data
        unsigned count = 0;

        // Loop over haloed nodes
        unsigned nh = nhaloed_node(d);
        for (unsigned j = 0; j < nh; j++)
        {
          // Get node
          oomph::Node *nod_pt = haloed_node_pt(d, j);

          // Loop over the hanging status for each interpolated variable
          // (and the geometry)
          for (int icont = -1; icont < ncont_inter_values; icont++)
          {
            // Compare hanging status of halo/haloed counterpart structure

            // Haloed is is hanging and haloed has different number
            // of master nodes (which includes none in which case it isn't
            // hanging)
            if ((haloed_hanging[d][count] > 0) &&
                (haloed_hanging[d][count] != halo_hanging[d][count]))
            {
              // Store this node so it can be synchronised later
              haloed_hanging_node_with_discrepancy_pt[d].insert(
                  std::pair<oomph::Node *, unsigned>(nod_pt, d));
            }
            // Increment counter for number of haloed data
            count++;
          } // end of loop over icont
        } // end of loop over haloed nodes
      }
    } // end loop over all processors

    // Populate external halo(ed) node storage with master nodes of halo(ed)
    // nodes

    // Loop over domains: Each processor checks consistency of hang status
    // of its haloed nodes with proc d against the halo counterpart. Haloed
    // wins if there are any discrepancies.
    for (int d = 0; d < n_proc; d++)
    {
      // No halo with yourself
      if (d != my_rank)
      {
        // Now add haloed master nodes to external storage
        //===============================================

        // Storage for data to be sent
        oomph::Vector<unsigned> send_unsigneds(0);
        oomph::Vector<double> send_doubles(0);

        // Count number of haloed nonmaster nodes for halo process
        unsigned nhaloed_nonmaster_nodes_processed = 0;
        oomph::Vector<unsigned> haloed_nonmaster_node_index(0);

        // Loop over hanging halo nodes with discrepancies
        std::map<oomph::Node *, unsigned>::iterator j;
        for (j = haloed_hanging_node_with_discrepancy_pt[d].begin(); j != haloed_hanging_node_with_discrepancy_pt[d].end(); j++)
        {
          oomph::Node *nod_pt = (*j).first;
          // Find index of this haloed node in the halo storage of processor d
          //(But find in shared node storage in case it is actually haloed on
          // another processor which we don't know about)
          std::vector<oomph::Node *>::iterator it = std::find(Shared_node_pt[d].begin(),
                                                              Shared_node_pt[d].end(),
                                                              nod_pt);
          if (it != Shared_node_pt[d].end())
          {
            // Tell other processor to create this node
            // send_unsigneds.push_back(1);
            nhaloed_nonmaster_nodes_processed++;

            // Tell the other processor where to find this node in its halo node
            // storage
            unsigned index = it - Shared_node_pt[d].begin();
            haloed_nonmaster_node_index.push_back(index);

            // Tell this processor that this node is really a haloed node
            // This also packages up the data which needs to be sent to the
            // processor on which the halo equivalent node lives
            recursively_add_masters_of_external_haloed_node(d, nod_pt, this, ncont_inter_values,
                                                            send_unsigneds, send_doubles);
          }
          else
          {
            throw oomph::OomphLibError(
                "Haloed node not found in haloed node storage",
                OOMPH_CURRENT_FUNCTION,
                OOMPH_EXCEPTION_LOCATION);
          }
        }

        // How much data needs to be sent?
        unsigned send_unsigneds_count = send_unsigneds.size();
        unsigned send_doubles_count = send_doubles.size();

        // Send ammount of data
        MPI_Send(&send_unsigneds_count, 1, MPI_UNSIGNED, d, 0, Comm_pt->mpi_comm());
        MPI_Send(&send_doubles_count, 1, MPI_UNSIGNED, d, 1, Comm_pt->mpi_comm());

        // Send to halo process the number of haloed nodes we processed
        MPI_Send(&nhaloed_nonmaster_nodes_processed, 1, MPI_UNSIGNED, d, 2,
                 Comm_pt->mpi_comm());
        if (nhaloed_nonmaster_nodes_processed > 0)
        {
          MPI_Send(&haloed_nonmaster_node_index[0],
                   nhaloed_nonmaster_nodes_processed, MPI_UNSIGNED, d, 3,
                   Comm_pt->mpi_comm());
        }

        // Send data about external halo nodes
        if (send_unsigneds_count > 0)
        {
          // Only send if there is anything to send
          MPI_Send(&send_unsigneds[0], send_unsigneds_count, MPI_UNSIGNED, d, 4,
                   Comm_pt->mpi_comm());
        }
        if (send_doubles_count > 0)
        {
          // Only send if there is anything to send
          MPI_Send(&send_doubles[0], send_doubles_count, MPI_DOUBLE, d, 5,
                   Comm_pt->mpi_comm());
        }
      }
      else // (d==my_rank), current process
      {
        // Now construct and add halo versions of master nodes to external storage
        //=======================================================================

        // Loop over processors to get data
        for (int dd = 0; dd < n_proc; dd++)
        {
          // Don't talk to yourself
          if (dd != d)
          {
            // How much data to be received
            unsigned nrecv_unsigneds = 0;
            unsigned nrecv_doubles = 0;
            MPI_Recv(&nrecv_unsigneds, 1, MPI_UNSIGNED, dd, 0,
                     Comm_pt->mpi_comm(), &status);
            MPI_Recv(&nrecv_doubles, 1, MPI_UNSIGNED, dd, 1,
                     Comm_pt->mpi_comm(), &status);

            // Get from haloed process the number of halo nodes we need to process
            unsigned nhalo_nonmaster_nodes_to_process = 0;
            MPI_Recv(&nhalo_nonmaster_nodes_to_process, 1, MPI_UNSIGNED, dd, 2,
                     Comm_pt->mpi_comm(), &status);
            oomph::Vector<unsigned> halo_nonmaster_node_index(
                nhalo_nonmaster_nodes_to_process);
            if (nhalo_nonmaster_nodes_to_process != 0)
            {
              MPI_Recv(&halo_nonmaster_node_index[0],
                       nhalo_nonmaster_nodes_to_process, MPI_UNSIGNED, dd, 3,
                       Comm_pt->mpi_comm(), &status);
            }

            // Storage for data to be received
            oomph::Vector<unsigned> recv_unsigneds(nrecv_unsigneds);
            oomph::Vector<double> recv_doubles(nrecv_doubles);

            // Receive data about external haloed equivalent nodes
            if (nrecv_unsigneds > 0)
            {
              // Only send if there is anything to send
              MPI_Recv(&recv_unsigneds[0], nrecv_unsigneds, MPI_UNSIGNED, dd, 4,
                       Comm_pt->mpi_comm(), &status);
            }
            if (nrecv_doubles > 0)
            {
              // Only send if there is anything to send
              MPI_Recv(&recv_doubles[0], nrecv_doubles, MPI_DOUBLE, dd, 5,
                       Comm_pt->mpi_comm(), &status);
            }

            // Counters for flat packed data counters
            unsigned recv_unsigneds_count = 0;
            unsigned recv_doubles_count = 0;

            // Loop over halo nodes with discrepancies in their hanging status
            for (unsigned j = 0; j < nhalo_nonmaster_nodes_to_process; j++)
            {
              // Get pointer to halo nonmaster node which needs processing
              //(But given index is its index in the shared storage)
              oomph::Node *nod_pt = shared_node_pt(dd, halo_nonmaster_node_index[j]);

#ifdef PARANOID
              // Check if we have a MacroElementNodeUpdateNode
              if (dynamic_cast<oomph::MacroElementNodeUpdateNode *>(nod_pt))
              {
                // BENFLAG: The construction of missing master nodes for
                //          MacroElementNodeUpdateNodes does not work as expected.
                //          They require MacroElementNodeUpdateElements to be
                //          created for the missing halo nodes which will be
                //          added. It behaves as expected until duplicate nodes
                //          are pruned at the problem level.
                std::ostringstream err_stream;
                err_stream << "This currently doesn't work for"
                           << std::endl
                           << "MacroElementNodeUpdateNodes because these require"
                           << std::endl
                           << "MacroElementNodeUpdateElements to be created for"
                           << std::endl
                           << "the missing halo nodes which will be added"
                           << std::endl;
                throw oomph::OomphLibError(err_stream.str(),
                                           OOMPH_CURRENT_FUNCTION,
                                           OOMPH_EXCEPTION_LOCATION);
                // OomphLibWarning(err_stream.str(),
                //                 OOMPH_CURRENT_FUNCTION,
                //                 OOMPH_EXCEPTION_LOCATION);
              }
#endif

              // Construct copy of node and add to external halo node storage.
              unsigned loc_p = (unsigned)dd;
              unsigned node_index;
              recursively_add_masters_of_external_halo_node_to_storage<BulkElementBase>(nod_pt, this, loc_p, node_index, ncont_inter_values,
                                                                                        recv_unsigneds_count, recv_unsigneds,
                                                                                        recv_doubles_count, recv_doubles);
            }

          } // end of dd!=d
        } // end of second loop over all processors
      }
    } // end loop over all processors

    if (oomph::Global_timings::Doc_comprehensive_timings)
    {
      t_end = oomph::TimingHelpers::timer();
      oomph::oomph_info
          << "Time for second all-to-all in additional_synchronise_hanging_nodes() "
          << t_end - t_start << std::endl;
      t_start = oomph::TimingHelpers::timer();
    }

    // Populate external halo(ed) node storage with master nodes of halo(ed)
    // nodes [end]

    // Count how many external halo/haloed nodes are added
    unsigned external_halo_count = 0;
    unsigned external_haloed_count = 0;

    // Flag to test whether we attampt to add any duplicate haloed nodes to the
    // shared storage -- if this is the case then we have duplicate halo nodes
    // on another processor but with different pointers and the shared scheme
    // will not be set up correctly
    bool duplicate_haloed_node_exists = false;

    // Loop over all the processors and add the shared nodes
    for (int d = 0; d < n_proc; d++)
    {

      // map of bools for whether the (external) node has been shared,
      // initialised to 0 (false) for each domain d
      std::map<oomph::Node *, bool> node_shared;

      // For all domains lower than the current domain: Do halos first
      // then haloed, to ensure correct order in lookup scheme from
      // the other side
      if (d < my_rank)
      {
        // Do external halo nodes
        unsigned nexternal_halo_nod = nexternal_halo_node(d);
        for (unsigned j = 0; j < nexternal_halo_nod; j++)
        {
          oomph::Node *nod_pt = external_halo_node_pt(d, j);

          // Add it as a shared node from current domain
          if (!node_shared[nod_pt])
          {
            this->add_shared_node_pt(d, nod_pt);
            node_shared[nod_pt] = true;
            external_halo_count++;
          }

        } // end loop over nodes

        // Do external haloed nodes
        unsigned nexternal_haloed_nod = nexternal_haloed_node(d);
        for (unsigned j = 0; j < nexternal_haloed_nod; j++)
        {
          oomph::Node *nod_pt = external_haloed_node_pt(d, j);

          // Add it as a shared node from current domain
          if (!node_shared[nod_pt])
          {
            this->add_shared_node_pt(d, nod_pt);
            node_shared[nod_pt] = true;
            external_haloed_count++;
          }
          else
          {
            duplicate_haloed_node_exists = true;
          }

        } // end loop over nodes
      }

      // If the domain is bigger than the current rank: Do haloed first
      // then halo, to ensure correct order in lookup scheme from
      // the other side
      if (d > my_rank)
      {
        // Do external haloed nodes
        unsigned nexternal_haloed_nod = nexternal_haloed_node(d);
        for (unsigned j = 0; j < nexternal_haloed_nod; j++)
        {
          oomph::Node *nod_pt = external_haloed_node_pt(d, j);

          // Add it as a shared node from current domain
          if (!node_shared[nod_pt])
          {
            this->add_shared_node_pt(d, nod_pt);
            node_shared[nod_pt] = true;
            external_haloed_count++;
          }
          else
          {
            duplicate_haloed_node_exists = true;
          }

        } // end loop over nodes

        // Do external halo nodes
        unsigned nexternal_halo_nod = nexternal_halo_node(d);
        for (unsigned j = 0; j < nexternal_halo_nod; j++)
        {
          oomph::Node *nod_pt = external_halo_node_pt(d, j);

          // Add it as a shared node from current domain
          if (!node_shared[nod_pt])
          {
            this->add_shared_node_pt(d, nod_pt);
            node_shared[nod_pt] = true;
            external_halo_count++;
          }

        } // end loop over nodes

      } // end if (d ...)

    } // end loop over processes

    // Say how many external halo/haloed nodes were added
    oomph::oomph_info << "INFO: " << external_halo_count
                      << " external halo nodes and"
                      << std::endl;
    oomph::oomph_info << "INFO: " << external_haloed_count
                      << " external haloed nodes were added to the shared node scheme"
                      << std::endl;

    // If we added duplicate haloed nodes, throw an error
    if (duplicate_haloed_node_exists)
    {
      // This problem should now be avoided because we are using existing
      // communication methods to locate nodes in this case. The error used
      // to arise as follows:
      //// Let my_rank==A. If this has happened then it means that
      //// duplicate haloed nodes exist on another processor (B). This
      //// problem arises if a master of a haloed node with a discrepancy
      //// is haloed with a different processor (C). A copy is constructed
      //// in the external halo storage on processor (B) because that node
      //// is not found in the (internal) haloed storage on (A) with (B)
      //// but that node already exists on processor (B) in the (internal)
      //// halo storage with processor (C). Thus two copies of this master
      //// node now exist on processor (B).

      std::ostringstream err_stream;
      err_stream << "Duplicate halo nodes exist on another processor!"
                 << std::endl
                 << "(See source code for more detailed explanation)"
                 << std::endl;

      throw oomph::OomphLibError(
          err_stream.str(),
          OOMPH_CURRENT_FUNCTION,
          OOMPH_EXCEPTION_LOCATION);
    }

    if (oomph::Global_timings::Doc_comprehensive_timings)
    {
      t_end = oomph::TimingHelpers::timer();
      oomph::oomph_info
          << "Time for identification of shared nodes in additional_synchronise_hanging_nodes(): "
          << t_end - t_start << std::endl;
    }
  }

#endif

  // Seeds the per-element face boundary tags from the `facets` map (built once from the mesh
  // template by setup_facets_from_template), which records, for each set of vertex nodes forming a
  // facet, which boundaries that facet belongs to. For every element face whose vertices are all
  // boundary nodes, looks up the matching facet entry and verifies all its nodes are actually
  // tagged with each candidate boundary (nodes can end up on multiple boundaries at mixed
  // corners/edges, hence the extra check) before recording the boundary on the element's face.
  //
  // This runs exactly once per mesh generation, on the UNREFINED mesh, where the template's facet
  // topology is by construction exact. Everything after that is handled by forward propagation of
  // the tags onto the son elements at each split (BulkElementBase::dynamic_split), which is what
  // makes the scheme survive both non-uniform refinement and re-rooting/pruning of the tree forest.
  void TemplatedMeshBase::seed_face_boundaries_from_facets()
  {
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(ie));
      if (!el) continue; // e.g. interface/point elements that may live in the same storage
      el->clear_face_boundaries();
      if (facets.empty()) continue;
      for (int face_id : el->get_possible_face_indices())
      {
        std::vector<pyoomph::Node *> el_face_nodes = el->get_vertex_nodes_of_face(face_id);
        if (el_face_nodes.empty()) continue;
        bool may_skip = false;
        for (unsigned int i = 0; i < el_face_nodes.size(); i++)
        {
          if (!dynamic_cast<oomph::BoundaryNodeBase *>(el_face_nodes[i]))
          {
            may_skip = true;
            break;
          }
        }
        if (may_skip) continue;
        std::set<pyoomph::Node *> facet_nodes(el_face_nodes.begin(), el_face_nodes.end());
        auto found = facets.find(facet_nodes);
        if (found == facets.end()) continue;

        // Double-check that every node of this face is really tagged with the candidate boundary
        // before accepting it (a facet's node set can be shared with facets on other boundaries).
        std::vector<unsigned> accepted;
        for (unsigned int boundary_id : found->second)
        {
          may_skip = false;
          for (unsigned int i = 0; i < el_face_nodes.size(); i++)
          {
            if (!dynamic_cast<oomph::BoundaryNodeBase *>(el_face_nodes[i])->is_on_boundary(boundary_id))
            {
              may_skip = true;
              break;
            }
          }
          if (!may_skip) accepted.push_back(boundary_id);
        }
        el->set_face_boundaries(face_id, accepted);
      }
    }
    face_boundary_tags_valid = !facets.empty();
    // The template's own intermediate-node rule intersects the parents' boundary sets
    // (MeshTemplate::add_intermediate_node_unique), which over-marks in exactly the same way
    // refinement does, so the unrefined mesh can already be wrong. Nothing has been distributed at
    // this point, so the local pass is all that is needed here.
    repair_boundary_node_membership_from_face_tags();
    Pending_boundary_membership_removals.clear();
  }

  // Collects, from the per-face boundary tags, the set of nodes that genuinely lie on each boundary,
  // plus the set of nodes for which THIS rank's answer is complete.
  //
  // `truth[b]` is the union of the nodes of every face tagged with boundary b. Halo elements are
  // included: they are evidence like any other element.
  //
  // `decidable` is the nodes of the non-halo elements. If a node lies in at least one non-halo element
  // on a rank, then every element incident to it is present on that rank -- Mesh::distribute() keeps a
  // foreign element as a root halo iff it shares a node with an element of my domain, and the halo
  // pruning keeps it on the same criterion. So for those nodes truth[] is complete and a missing entry
  // really means "not on this boundary". For the rest (nodes reached only through a halo element) this
  // rank cannot tell, and the owner's decision is pushed to it afterwards; see
  // reconcile_boundary_node_membership_across_processes().
  void TemplatedMeshBase::collect_face_tag_node_sets(std::vector<std::set<oomph::Node *>> &truth, std::set<oomph::Node *> &decidable) const
  {
    const unsigned nbound = this->nboundary();
    truth.clear();
    truth.resize(nbound);
    decidable.clear();
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(ie));
      if (!el) continue;
      if (!element_is_halo(el))
      {
        for (unsigned int in = 0; in < el->nnode(); in++) decidable.insert(el->node_pt(in));
      }
      for (const auto &entry : el->get_all_face_boundaries())
      {
        std::vector<oomph::Node *> face_nodes;
        bool have_nodes = false;
        for (unsigned boundary_id : entry.second)
        {
          if (boundary_id >= nbound) continue; // boundary was removed since the tags were seeded
          if (!have_nodes)
          {
            face_nodes = el->get_all_nodes_of_face(entry.first);
            have_nodes = true;
          }
          truth[boundary_id].insert(face_nodes.begin(), face_nodes.end());
        }
      }
    }
  }

  // Whether a node's membership of boundary b may be removed. The truth set is a union of NODE LISTS
  // of tagged faces, and that is not the same as "lies on the boundary": a HANGING node sits inside a
  // coarser element's facet without being one of its nodes, so it belongs to no tagged face while
  // being every bit as much on the boundary. Removing its membership is not a harmless mislabel --
  // when that coarser element is refined later, its new node is created as a plain Node rather than a
  // BoundaryNode (the class is chosen from the generating nodes' memberships and can never be changed
  // afterwards), and the interface mesh then dies with "is not a boundary node".
  //
  // Found the hard way on a non-uniformly adapted tet cube, where four such nodes lost their marks one
  // adapt before the elements around them were refined; see dev_docs/boundary_node_membership.md.
  // Skipping hanging nodes is deliberately conservative: a genuinely spurious mark on a hanging node
  // survives, which is exactly the behaviour there was before any of this, and it stops being hanging
  // (and gets cleaned up) as soon as the neighbourhood conforms.
  static bool may_drop_boundary_membership(oomph::Node *n)
  {
    return !n->is_obsolete() && !n->is_hanging();
  }

  // Counts, without changing anything, the (node, boundary) pairs where nodal boundary membership and
  // the face tags disagree: `spurious` are marked but on no tagged face (what the repair removes),
  // `missing` are on a tagged face but not marked. `missing` must always be zero -- the inheritance
  // rules only ever intersect, so they cannot lose a membership, and a node that arrived as a plain
  // Node can never become a boundary node anyway. A nonzero value therefore means the seeding or one
  // of the nnode_on_face_by_index()/node_index_on_face() tables is wrong, and is a reason to stop
  // rather than to patch: it is the one way this machinery could strip a genuine membership.
  std::pair<unsigned, unsigned> TemplatedMeshBase::check_boundary_node_membership_against_face_tags() const
  {
    if (!face_boundary_tags_valid || !this->nboundary()) return std::make_pair(0u, 0u);
    std::vector<std::set<oomph::Node *>> truth;
    std::set<oomph::Node *> decidable;
    collect_face_tag_node_sets(truth, decidable);
    unsigned spurious = 0, missing = 0;
    for (unsigned b = 0; b < this->nboundary(); b++)
    {
      for (unsigned i = 0; i < Boundary_node_pt[b].size(); i++)
      {
        oomph::Node *n = Boundary_node_pt[b][i];
        // Reports what the repair would act on, hanging nodes included in the exemption -- otherwise a
        // mesh the repair has deliberately left alone would look broken.
        if (may_drop_boundary_membership(n) && decidable.count(n) && !truth[b].count(n)) spurious++;
      }
      for (oomph::Node *n : truth[b])
      {
        if (!n->is_obsolete() && !n->is_on_boundary(b)) missing++;
      }
    }
    return std::make_pair(spurious, missing);
  }

  // Drops every nodal boundary membership that is not backed by a tagged face, and records what was
  // dropped in Pending_boundary_membership_removals so the distributed push can replay it.
  //
  // Why this is needed at all: a new node inherits the boundaries shared by ALL its generating nodes
  // (RefineableTElement<2>::get_boundaries and the tet/wedge/pyramid/brick equivalents; oomph's own
  // RefineableQElement does the same). Two nodes can share a boundary label without the edge between
  // them lying on that boundary, so an element with two or more faces on the SAME boundary mislabels
  // the interior edges joining them, and each mislabelled edge seeds more at the next refinement.
  // The face tags do not have that weakness, so they are used to correct the node labels afterwards.
  // See dev_docs/boundary_node_membership.md.
  unsigned TemplatedMeshBase::repair_boundary_node_membership_from_face_tags()
  {
    Pending_boundary_membership_removals.clear();
    if (!repair_boundary_node_membership || !face_boundary_tags_valid || !this->nboundary()) return 0;
    std::vector<std::set<oomph::Node *>> truth;
    std::set<oomph::Node *> decidable;
    collect_face_tag_node_sets(truth, decidable);

    for (unsigned b = 0; b < this->nboundary(); b++)
    {
      oomph::Vector<oomph::Node *> keep;
      keep.reserve(Boundary_node_pt[b].size());
      for (unsigned i = 0; i < Boundary_node_pt[b].size(); i++)
      {
        oomph::Node *n = Boundary_node_pt[b][i];
        // Obsolete nodes are left alone: prune_dead_nodes() deletes one exactly when it is on no
        // boundary any more, so un-marking here would change what it frees. Hanging nodes are left
        // alone for the reason given at may_drop_boundary_membership().
        if (!may_drop_boundary_membership(n) || !decidable.count(n) || truth[b].count(n))
        {
          keep.push_back(n);
          continue;
        }
        Pending_boundary_membership_removals.push_back(std::make_pair(n, b));
      }
      Boundary_node_pt[b] = keep;
    }
    detach_pending_boundary_memberships();
    return Pending_boundary_membership_removals.size();
  }

  // Detaches the recorded (node, boundary) pairs from the nodes themselves. The is_on_boundary() guard
  // is not optional: PARANOID is off in the default build, so BoundaryNodeBase::remove_from_boundary()
  // skips its own check and dereferences a Boundaries_pt that may already be null.
  void TemplatedMeshBase::detach_pending_boundary_memberships()
  {
    for (const auto &entry : Pending_boundary_membership_removals)
    {
      if (entry.first->is_on_boundary(entry.second)) entry.first->remove_from_boundary(entry.second);
    }
  }

  // Replays the local repair's removals onto the ranks that hold halo copies of the affected elements.
  //
  // Needed because the local pass deliberately leaves undecided every node this rank reaches only
  // through a halo element: the element carrying the tagged face may sit on another rank, so removing
  // it here on the strength of an incomplete truth set could drop a genuine membership. The owner of
  // such an element is by construction decidable for its nodes, so it decides and tells everyone
  // holding a copy. One hop suffices: any node this rank holds lives in some element of this rank,
  // which is either non-halo (decided locally, and correctly) or a halo copy of an element whose owner
  // is included in the exchange below.
  //
  // Nothing else in oomph or pyoomph exchanges boundary membership -- the halo consistency check only
  // compares geometry, level, flags and error -- so without this the ranks would silently disagree,
  // and InterfaceMesh::setup_boundary_information() would then build different numbers of
  // boundary-of-boundary corner elements on the halo and haloed copies of the same element.
  void TemplatedMeshBase::reconcile_boundary_node_membership_across_processes()
  {
#ifdef OOMPH_HAS_MPI
    if (this->is_mesh_distributed() && this->communicator_pt() && this->communicator_pt()->nproc() > 1)
    {
      oomph::OomphCommunicator *comm_pt = this->communicator_pt();
      MPI_Comm mc = comm_pt->mpi_comm();
      const int n_proc = comm_pt->nproc();
      const int my_rank = comm_pt->my_rank();

      std::map<oomph::Node *, std::set<unsigned>> removed_here;
      for (const auto &entry : Pending_boundary_membership_removals) removed_here[entry.first].insert(entry.second);

      // (index into the element list, local node index, boundary). Both sides walk their lists in the
      // same order, exactly as oomph's own halo exchanges do.
      std::vector<unsigned> received;
      std::vector<std::pair<oomph::Node *, unsigned>> to_remove;

      for (int d = 0; d < n_proc; d++)
      {
        if (d != my_rank) // Tell d what I decided about the elements of mine it holds as halos
        {
          oomph::Vector<oomph::GeneralisedElement *> haloed_el(this->haloed_element_pt(d));
          std::vector<unsigned> buf;
          if (!removed_here.empty())
          {
            for (unsigned e = 0; e < haloed_el.size(); e++)
            {
              oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(haloed_el[e]);
              if (!fe) continue;
              for (unsigned n = 0; n < fe->nnode(); n++)
              {
                auto found = removed_here.find(fe->node_pt(n));
                if (found == removed_here.end()) continue;
                for (unsigned b : found->second)
                {
                  buf.push_back(e);
                  buf.push_back(n);
                  buf.push_back(b);
                }
              }
            }
          }
          unsigned n_send = buf.size();
          MPI_Send(&n_send, 1, MPI_UNSIGNED, d, 93, mc);
          if (n_send) MPI_Send(&buf[0], (int)n_send, MPI_UNSIGNED, d, 94, mc);
        }
        else // Collect everyone else's decisions about the elements I hold as halos
        {
          for (int dd = 0; dd < n_proc; dd++)
          {
            if (dd == d) continue;
            unsigned n_recv = 0;
            MPI_Status status;
            MPI_Recv(&n_recv, 1, MPI_UNSIGNED, dd, 93, mc, &status);
            received.resize(n_recv);
            if (n_recv) MPI_Recv(&received[0], (int)n_recv, MPI_UNSIGNED, dd, 94, mc, &status);
            if (!n_recv) continue;
            oomph::Vector<oomph::GeneralisedElement *> halo_el(this->halo_element_pt(dd));
            for (unsigned k = 0; k + 2 < n_recv; k += 3)
            {
              if (received[k] >= halo_el.size()) continue; // lists diverged; the halo check reports that
              oomph::FiniteElement *fe = dynamic_cast<oomph::FiniteElement *>(halo_el[received[k]]);
              if (!fe || received[k + 1] >= fe->nnode()) continue;
              oomph::Node *nod_pt = fe->node_pt(received[k + 1]);
              if (received[k + 2] < this->nboundary() && nod_pt->is_on_boundary(received[k + 2]))
                to_remove.push_back(std::make_pair(nod_pt, received[k + 2]));
            }
          }
        }
      }

      if (!to_remove.empty())
      {
        std::set<std::pair<oomph::Node *, unsigned>> drop(to_remove.begin(), to_remove.end());
        std::set<unsigned> touched;
        for (const auto &entry : drop) touched.insert(entry.second);
        for (unsigned b : touched)
        {
          oomph::Vector<oomph::Node *> keep;
          keep.reserve(Boundary_node_pt[b].size());
          for (unsigned i = 0; i < Boundary_node_pt[b].size(); i++)
          {
            if (!drop.count(std::make_pair(Boundary_node_pt[b][i], b))) keep.push_back(Boundary_node_pt[b][i]);
          }
          Boundary_node_pt[b] = keep;
        }
        Pending_boundary_membership_removals.assign(drop.begin(), drop.end());
        detach_pending_boundary_memberships();
      }
    }
#endif
    Pending_boundary_membership_removals.clear();
  }

  // Drops every face tag and marks them invalid, so setup_boundary_element_info() falls back to the
  // legacy node-membership reconstruction. For meshes whose element set is replaced by something
  // that carries no facet information.
  void TemplatedMeshBase::invalidate_face_boundary_tags()
  {
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(ie));
      if (el) el->clear_face_boundaries();
    }
    face_boundary_tags_valid = false;
  }

  // THE boundary-element identification: shape-, order- and dimension-neutral, and exact on
  // arbitrarily (non-uniformly) refined meshes, because it only reads the per-face boundary tags
  // that were seeded from the template and inherited through every split. No nodal boundary
  // membership is consulted, so an interior face whose vertices all happen to lie on one boundary
  // (a corner triangle's third edge; a quad in a channel whose opposite walls share a name) is
  // never mistaken for a boundary face.
  void TemplatedMeshBase::setup_boundary_element_info_from_face_tags()
  {
    unsigned nbound = nboundary();
    Boundary_element_pt.clear();
    Face_index_at_boundary.clear();
    Boundary_element_pt.resize(nbound);
    Face_index_at_boundary.resize(nbound);

    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(ie));
      if (!el) continue;
      for (const auto &entry : el->get_all_face_boundaries())
      {
        const int face_id = entry.first;
        for (unsigned boundary_id : entry.second)
        {
          if (boundary_id >= nbound) continue; // boundary was removed since the tags were seeded
          Boundary_element_pt[boundary_id].push_back(el);
          Face_index_at_boundary[boundary_id].push_back(face_id);
        }
      }
    }
  }

  void TemplatedMeshBase::setup_boundary_element_info(std::ostream &)
  {
    setup_boundary_element_info_from_face_tags();
  }



  // Groups the current active bulk elements by the vertex-node set of each facet, returning for
  // every facet the (element, local face index) pairs incident on it. Shape- and
  // split-scheme-neutral neighbour-finding primitive for the generic refinement engine; see the
  // declaration in mesh.hpp and dev_docs/adaptive_refinement.md.
  TemplatedMeshBase::FacetAdjacencyMap TemplatedMeshBase::build_facet_adjacency() const
  {
    FacetAdjacencyMap adj;
    for (unsigned int ie = 0; ie < this->nelement(); ie++)
    {
      pyoomph::BulkElementBase *el = dynamic_cast<pyoomph::BulkElementBase *>(this->element_pt(ie));
      if (!el) continue; // Skip anything that is not a bulk element (should not occur here)
      for (int face_id : el->get_possible_face_indices())
      {
        std::vector<pyoomph::Node *> face_nodes = el->get_vertex_nodes_of_face(face_id);
        if (face_nodes.empty()) continue; // e.g. 0d "point" faces that carry no vertex set
        std::set<pyoomph::Node *> key;
        for (pyoomph::Node *n : face_nodes)
        {
          // Periodic boundaries are realised as "copy" nodes aliasing a master (see
          // ensure_halos_for_periodic_boundaries); keying on the master makes the two sides of the
          // periodic seam one facet with incidence 2 rather than two unrelated boundary facets. The
          // 1d/2d interior-facet enumerators resolve copies for exactly this reason. On a
          // non-periodic mesh is_a_copy() is false everywhere and nothing changes.
          if (n->is_a_copy()) n = static_cast<pyoomph::Node *>(n->copied_node_pt());
          key.insert(n);
        }
        adj[key].push_back(std::make_pair(el, face_id));
      }
    }
    return adj;
  }

  // {n_facets, n_boundary_facets, n_interior_facets, max_incidence}. See declaration for semantics.
  std::vector<unsigned> TemplatedMeshBase::facet_adjacency_summary() const
  {
    FacetAdjacencyMap adj = build_facet_adjacency();
    unsigned n_boundary = 0, n_interior = 0, max_incidence = 0;
    for (const auto &kv : adj)
    {
      unsigned incidence = kv.second.size();
      if (incidence == 1) n_boundary++;
      else if (incidence == 2) n_interior++;
      if (incidence > max_incidence) max_incidence = incidence;
    }
    return {static_cast<unsigned>(adj.size()), n_boundary, n_interior, max_incidence};
  }

  // Builds the `facets` lookup (vertex-node-set -> boundary indices) used by the
  // facet-based setup_boundary_element_info above, from the mesh template's own
  // facet records. bound_map translates template-local boundary indices to this
  // mesh's boundary indices (see TemplatedMeshBase3d::generate_from_template).
  // A template facet is skipped if any of its nodes has no corresponding oomph node,
  // is not a boundary node, or if the intersection of its recorded boundaries with
  // the still-common boundary set (across all nodes visited so far) becomes empty --
  // in that case the facet does not correspond to a real, single boundary anymore.
  void TemplatedMeshBase::setup_facets_from_template(MeshTemplate *templ,const std::vector<int> & bound_map)
  {
      facets.clear();

      for (unsigned int i=0;i<templ->get_nodes().size();i++)
      {
        //MeshTemplateNode *tnode = templ->get_nodes()[i];
        //pyoomph::Node *onode = static_cast<pyoomph::Node *>(tnode->oomph_node);
        /*std::cout << "Template Node " << i << " is on boundaries: ";
        for (unsigned b : tnode->on_boundaries)
        {
          std::cout << bound_map[b] << " ";
        }         std::cout << std::endl;
        std::cout << "Template Node " << i << " has oomph node pointer: " << onode << std::endl;        
        if (onode)
        {
          std::cout << "oomph Node " << i << " is on boundaries: ";
          oomph::BoundaryNodeBase *bn = dynamic_cast<oomph::BoundaryNodeBase *>(onode);
          if (bn)
          {
            std::set<unsigned int> * boundaries;
            bn->get_boundaries_pt(boundaries);
            for (unsigned int boundary_id : * boundaries)
            {
              std::cout << boundary_id << " ";
            }
          }
        }
         std::cout << std::endl;*/

      }

      std::vector<MeshTemplateFacet *> templ_facets = templ->get_facets();
      std::vector<MeshTemplateNode *> templ_nodes = templ->get_nodes();
      //std::cout << "Number of facets in template: " << templ_facets.size() << std::endl;
      for (auto *tfacet : templ_facets)
      {
        std::set<pyoomph::Node *> facet_nodes;        
        std::set<unsigned int> facet_boundaries;
        bool skip_facet=false;
        for (unsigned int b : tfacet->on_boundaries)
        {
          facet_boundaries.insert(bound_map[b]);
        }        
        
        /*std::cout << "Processing facet with nodes: ";
        for (nodeindex_t nindex : tfacet->nodeinds)
        {
          std::cout << nindex << " ";
        }        std::cout << " and boundaries: ";
        for (unsigned int boundary_id : facet_boundaries)
        {
          std::cout << boundary_id << " ";
        }        std::cout << std::endl;*/

        for (nodeindex_t nindex : tfacet->nodeinds)
        {
          pyoomph::Node *tnode = static_cast<pyoomph::Node *>(templ_nodes[nindex]->oomph_node);
          oomph::BoundaryNodeBase *bn = dynamic_cast<oomph::BoundaryNodeBase *>(tnode);
          if (!bn || !tnode)
          {
            skip_facet=true;
            break;
          }
          
          
          std::set<unsigned int> *boundaries_pt;
          bn->get_boundaries_pt(boundaries_pt);
          if (!boundaries_pt) {
            skip_facet=true;
            break;
          }          
          /*
          std::cout << "Node " << nindex << " is on boundaries: ";
          for (unsigned int boundary_id : *boundaries_pt)
          {
            std::cout << boundary_id << " ";
          }          std::cout << std::endl;
          std::cout << "Intersecting with facet boundaries: ";
          for (unsigned int boundary_id : facet_boundaries)
          {            std::cout << boundary_id << " ";
          }          std::cout << std::endl;
          */
          std::set<unsigned int> intersection;
          std::set_intersection(facet_boundaries.begin(), facet_boundaries.end(),
                                boundaries_pt->begin(), boundaries_pt->end(),
                                std::inserter(intersection, intersection.begin()));

          /*std::cout << "Intersection afterwards is: ";
          for (unsigned int boundary_id : intersection)
          {            std::cout << boundary_id << " ";
          }          std::cout << std::endl;*/

          if (intersection.empty())
          {
            skip_facet = true;
            break;
          }
          facet_boundaries = intersection;
         
          if (tnode)
          {
            facet_nodes.insert(tnode);
          }
        }
        if (!skip_facet)
        {
          for (unsigned int boundary_id : facet_boundaries)
          {                      
            facets[facet_nodes].push_back(boundary_id);
          }
        }
      }
  }


}
