#ifndef VINA_HF_SCORER_H
#define VINA_HF_SCORER_H

#include <string>
#include <vector>
#include <array>
#include "model.h"

struct hf_weights {
	fl w_hb_dir;
	fl w_weak_hb;
	fl w_pi_stack;
	fl w_cation_pi;
	fl w_halogen;
	fl w_salt_bridge;
	fl w_buried_polar;
	fl w_sinkhorn;
	fl w_lrt_if;
	fl w_metal_coord;

	hf_weights()
		: w_hb_dir(0.0818),
		  w_weak_hb(0.0385),
		  w_pi_stack(0.0732),
		  w_cation_pi(0.0),
		  w_halogen(0.0052),
		  w_salt_bridge(0.0385),
		  w_buried_polar(0.0397),
		  w_sinkhorn(0.3099),
		  w_lrt_if(0.1098),
		  w_metal_coord(0.0) {}

	bool load_from_file(const std::string& path);
};

struct hf_features {
	fl e_vina;
	fl e_hb_dir;
	fl e_weak_hb;
	fl e_pi_stack;
	fl e_cation_pi;
	fl e_halogen;
	fl e_salt_bridge;
	fl e_buried_polar;
	fl e_sinkhorn;
	fl e_lrt_if;
	fl e_metal_coord;
	fl total;

	hf_features()
		: e_vina(0), e_hb_dir(0), e_weak_hb(0), e_pi_stack(0),
		  e_cation_pi(0), e_halogen(0), e_salt_bridge(0),
		  e_buried_polar(0), e_sinkhorn(0), e_lrt_if(0), e_metal_coord(0), total(0) {}
};

struct hf_scorer {
	struct halogen_info {
		sz h_idx;
		sz c_idx;
		fl r_vdw;
	};
	struct metal_info {
		sz rec_idx;
		vec pos;
		vecv donor_dirs;
	};

	// Pocket receptor state
	vecv rec_xyz;
	std::vector<sz> rec_xs;
	std::vector<fl> rec_charges;
	std::vector<metal_info> rec_metals;
	vecv rec_parent_dir;
	std::vector<bool> rec_has_parent;

	vecv ring_centers;
	vecv ring_normals;
	std::vector<bool> ring_is_amide;

	vecv hotspot_xyz;
	std::vector<int> hotspot_types;
	std::vector<fl> hotspot_weights;

	vecv ca_xyz;
	std::vector<sz> atom_to_ca;
	std::vector<fl> anm_cov; // (3*N_ca) x (3*N_ca) row-major
	std::vector<fl> anm_eigvals; // lowest <=3 positive eigenvalues
	std::vector<fl> anm_eigvecs; // [mode * dim + r], normalized modes
	std::vector<unsigned char> rec_is_sc; // 1 for side-chain, 0 for backbone (N,CA,C,O,OXT)

	// Ligand topology (indexed over heavy movable atoms 0..n_lig_heavy-1)
	sz n_lig_heavy;
	std::vector<sz> heavy_to_model;
	std::vector<sz> lig_xs;
	std::vector<fl> lig_charges;
	std::vector<int> lig_parent_idx;
	std::vector< std::vector<sz> > lig_aromatic_rings;
	std::vector<halogen_info> lig_halogens;
	std::vector<bool> lig_is_polar_no;
	std::vector<int> lig_pharma_types;

	hf_weights weights;
	bool initialized;

	hf_scorer() : n_lig_heavy(0), initialized(false) {}

	void init(const model& m, const vec& corner1, const vec& corner2, const hf_weights& w);

	vecv extract_lig_heavy_xyz(const model& m) const;

	void eval_vina_intermolecular(const vecv& lig_xyz, fl& e_out, vecv* f_rec_out, vecv* g_lig_out) const;
	void eval_vina_on_rec(const vecv& custom_rec_xyz, const vecv& lig_xyz, fl& e_out, vecv* f_rec_out, vecv* g_lig_out) const;

	void build_anm_ensemble_states(
		const model& m,
		const vec& corner1,
		const vec& corner2,
		fl cutoff_r,
		szv& rec_indices_out,
		int& n_states_out,
		std::vector<float>& states_xyz_out,
		std::vector<float>& state_weights_out,
		fl amplitude = 1.2
	) const;

	hf_features evaluate(const vecv& lig_xyz, fl vina_anchor, fl vina_base_vec) const;
	hf_features evaluate_relaxed(const vecv& lig_xyz, fl vina_anchor, fl vina_base_vec) const;
	hf_features evaluate_anchored(const vecv& lig_xyz, fl vina_anchor, bool lrt_relax = false) const;

	// March & Willcox (2012) (6+K)-DOF Trust-Region MF-RBF optimization around out's initial pose
	bool refine_mf_rbf(model& m, output_type& out, fl vina_anchor, int max_hf_evals = 16, fl delta_init = 0.45,
	                   const precalculate* prec = nullptr, fl v_intra = 1000.0, int max_torsions = 0, bool use_lrt_relax = false) const;

private:
	hf_features evaluate_with_rec(const vecv& use_rec_xyz, const vecv& lig_xyz, fl vina_anchor, fl vina_base_vec, fl strain_e, bool skip_scalar_lrt) const;
	static void find_aromatic_rings_56(const model& m, const std::vector<sz>& heavy_to_model, const std::vector<int>& model_to_heavy, std::vector< std::vector<sz> >& rings_out);
};

#endif
