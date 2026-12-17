/*

   Copyright (c) 2006-2010, The Scripps Research Institute

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

   Author: Dr. Oleg Trott <ot14@columbia.edu>, 
           The Olson Lab, 
           The Scripps Research Institute

*/

#include <algorithm> // fill, etc
#include <cmath>
#include <cstring>

#if 0 // use binary cache
	// for some reason, binary archive gives four huge warnings in VC2008
	#include <boost/archive/binary_oarchive.hpp>
	#include <boost/archive/binary_iarchive.hpp>
	typedef boost::archive::binary_iarchive iarchive;
	typedef boost::archive::binary_oarchive oarchive;
#else // use text cache
	#include <boost/archive/text_oarchive.hpp>
	#include <boost/archive/text_iarchive.hpp>
	typedef boost::archive::text_iarchive iarchive;
	typedef boost::archive::text_oarchive oarchive;
#endif 

#include <boost/serialization/split_member.hpp>
#include <boost/filesystem/fstream.hpp>
#include <boost/static_assert.hpp>
#include "cache.h"
#include "file.h"
#include "szv_grid.h"
#include "gpu_grid.h"

namespace {
inline unsigned char is_sc_atom_name(const char* raw_name) {
	std::string s(raw_name ? raw_name : "");
	size_t b = s.find_first_not_of(" \t\r\n");
	if(b == std::string::npos) return 1;
	size_t e = s.find_last_not_of(" \t\r\n");
	s = s.substr(b, e - b + 1);
	if(s == "N" || s == "CA" || s == "C" || s == "O" || s == "OXT") return 0;
	return 1;
}
}

cache::cache(const std::string& scoring_function_version_, const grid_dims& gd_, fl slope_, atom_type::t atom_typing_used_) 
: scoring_function_version(scoring_function_version_), gd(gd_), slope(slope_), atu(atom_typing_used_), grids(num_atom_types(atom_typing_used_)) {}

fl cache::eval      (const model& m, fl v) const { // needs m.coords
	fl e = 0;
	sz nat = num_atom_types(atu);

	VINA_FOR(i, m.num_movable_atoms()) {
		const atom& a = m.atoms[i];
		sz t = a.get(atu);
		if(t >= nat) continue;
		const grid& g = grids[t];
		assert(g.initialized());
		e += g.evaluate(m.coords[i], slope, v);
	}
	return e;
}

fl cache::eval_deriv(      model& m, fl v) const { // needs m.coords, sets m.minus_forces
	fl e = 0;
	sz nat = num_atom_types(atu);

	VINA_FOR(i, m.num_movable_atoms()) {
		const atom& a = m.atoms[i];
		sz t = a.get(atu);
		if(t >= nat) { m.minus_forces[i].assign(0); continue; }
		const grid& g = grids[t];
		assert(g.initialized());
		vec deriv;
		e += g.evaluate(m.coords[i], slope, v, deriv);
		m.minus_forces[i] = deriv;
	}
	return e;
}

#if 0 // No longer doing I/O of the cache
void cache::read(const path& p) {
	ifile in(p, std::ios::binary);
	iarchive ar(in);
	ar >> *this;
}

void cache::write(const path& p) const {
	ofile out(p, std::ios::binary);
	oarchive ar(out);
	ar << *this;
}
#endif

template<class Archive>
void cache::save(Archive& ar, const unsigned version) const {
	ar & scoring_function_version;
	ar & gd;
	ar & atu;
	ar & grids;
}

template<class Archive>
void cache::load(Archive& ar, const unsigned version) {
	std::string name_tmp;       ar & name_tmp;       if(name_tmp != scoring_function_version) throw energy_mismatch();
	grid_dims   gd_tmp;         ar &   gd_tmp;       if(!eq(gd_tmp, gd))                    throw grid_dims_mismatch();
	atom_type::t atu_tmp;       ar &  atu_tmp;       if(atu_tmp != atu)                       throw cache_mismatch();

	ar & grids;
}

void cache::populate(const model& m, const precalculate& p, const szv& atom_types_needed, bool display_progress, fl dro_bfactor,
                     bool use_gpu, fl soft_cap, fl lse_beta,
                     int n_states, const float* states_xyz, const float* state_weights,
                     const szv* state_rec_indices) {
	szv needed;
	VINA_FOR_IN(i, atom_types_needed) {
		sz t = atom_types_needed[i];
		if(!grids[t].initialized()) {
			needed.push_back(t);
			grids[t].init(gd);
		}
	}
	if(needed.empty())
		return;
	flv affinities(needed.size());

	sz nat = num_atom_types(atu);

	grid& g = grids[needed.front()];

	const fl cutoff_sqr = p.cutoff_sqr();

	const bool use_lse = (n_states > 1 && states_xyz != NULL && state_rec_indices != NULL && lse_beta > 0);
	const int eff_states = use_lse ? n_states : 1;

	if((use_gpu && !p.has_kb() && vina_gpu_available()) || use_lse || soft_cap > 0) {
		const fl rad_pad = std::sqrt(cutoff_sqr) + fl(4.5);
		const vec lo(gd[0].begin - rad_pad, gd[1].begin - rad_pad, gd[2].begin - rad_pad);
		const vec hi(gd[0].end   + rad_pad, gd[1].end   + rad_pad, gd[2].end   + rad_pad);

		szv local_indices;
		const szv& rec_idx = (state_rec_indices != NULL) ? *state_rec_indices : local_indices;
		if(state_rec_indices == NULL) {
			VINA_FOR_IN(i, m.grid_atoms) {
				const atom& a = m.grid_atoms[i];
				if(a.get(atu) >= nat) continue;
				if(a.coords[0] >= lo[0] && a.coords[0] <= hi[0] &&
				   a.coords[1] >= lo[1] && a.coords[1] <= hi[1] &&
				   a.coords[2] >= lo[2] && a.coords[2] <= hi[2]) {
					local_indices.push_back(i);
				}
			}
		}

		const int n_rec = int(rec_idx.size());
		std::vector<float> local_states_xyz;
		const float* sxyz_ptr = states_xyz;
		if(!use_lse || states_xyz == NULL) {
			local_states_xyz.resize(size_t(n_rec > 0 ? n_rec : 1) * 3, 0.0f);
			VINA_FOR(k, n_rec) {
				const vec& c = m.grid_atoms[rec_idx[k]].coords;
				local_states_xyz[3 * k + 0] = float(c[0]);
				local_states_xyz[3 * k + 1] = float(c[1]);
				local_states_xyz[3 * k + 2] = float(c[2]);
			}
			sxyz_ptr = &local_states_xyz[0];
		}

		std::vector<int> rec_types(n_rec > 0 ? n_rec : 1, 0);
		std::vector<float> rec_bf(n_rec > 0 ? n_rec : 1, 0.0f);
		std::vector<unsigned char> rec_sc(n_rec > 0 ? n_rec : 1, 1);
		std::vector<float> bfs_pkt;
		bfs_pkt.reserve(n_rec > 0 ? n_rec : 1);
		VINA_FOR(k, n_rec) {
			const atom& a = m.grid_atoms[rec_idx[k]];
			rec_types[k] = int(a.get(atu));
			rec_bf[k] = float(a.bfactor);
			rec_sc[k] = is_sc_atom_name(a.atom_name);
			bfs_pkt.push_back(float(a.bfactor));
		}
		float bf_floor = 20.0f;
		if(!bfs_pkt.empty()) {
			std::nth_element(bfs_pkt.begin(), bfs_pkt.begin() + bfs_pkt.size() / 2, bfs_pkt.end());
			bf_floor = std::max(20.0f, bfs_pkt[bfs_pkt.size() / 2]);
		}
		std::vector<float> rec_bf_eff(n_rec > 0 ? n_rec : 1, 0.0f);
		VINA_FOR(k, n_rec) {
			float ex = rec_bf[k] - bf_floor;
			rec_bf_eff[k] = (ex > 0.0f) ? (20.0f + ex) : 0.0f;
		}

		const int nx = int(g.m_data.dim0());
		const int ny = int(g.m_data.dim1());
		const int nz = int(g.m_data.dim2());
		const size_t n_vox = size_t(nx) * size_t(ny) * size_t(nz);
		const vec init_v = g.index_to_argument(0, 0, 0);
		const vec step_v = g.index_to_argument(1, 1, 1) - init_v;

		if(use_gpu && !p.has_kb() && vina_gpu_available()) {
			std::vector<float> table_fast = p.export_fast_table(nat);
			std::vector<int> needed_i(needed.size());
			VINA_FOR_IN(j, needed) needed_i[j] = int(needed[j]);
			std::vector<double> host_out(needed.size() * n_vox, 0.0);

			int rc = vina_gpu_populate_grids(
				nx, ny, nz,
				float(init_v[0]), float(init_v[1]), float(init_v[2]),
				float(step_v[0]), float(step_v[1]), float(step_v[2]),
				int(nat), int(p.num_pts()),
				float(cutoff_sqr), float(p.get_factor()),
				&table_fast[0],
				eff_states, n_rec,
				sxyz_ptr, state_weights,
				&rec_types[0], &rec_bf_eff[0], &rec_sc[0],
				int(needed_i.size()), &needed_i[0],
				float(dro_bfactor), float(soft_cap), float(lse_beta),
				&host_out[0]
			);
			if(rc == 0) {
				VINA_FOR_IN(j, needed) {
					double* dst = grids[needed[j]].m_data.data_ptr();
					if(dst) std::memcpy(dst, &host_out[j * n_vox], n_vox * sizeof(double));
				}
				return;
			}
		}

		// CPU path when soft_cap > 0 or use_lse is requested without GPU
		if(use_lse || soft_cap > 0) {
			const int max_s = (eff_states <= 16) ? eff_states : 16;
			VINA_FOR(x, g.m_data.dim0()) {
				VINA_FOR(y, g.m_data.dim1()) {
					VINA_FOR(z, g.m_data.dim2()) {
						vec probe_coords = g.index_to_argument(x, y, z);
						VINA_FOR_IN(j, needed) {
							const sz t2 = needed[j];
							double state_e[16];
							for(int s = 0; s < max_s; ++s) state_e[s] = 0.0;
							VINA_FOR(k, n_rec) {
								const sz t1 = sz(rec_types[k]);
								if(t1 >= nat) continue;
								fl rho = 0;
								fl bf = fl(rec_bf_eff[k]);
								if(dro_bfactor > 0 && bf > fl(20.0))
									rho = std::min(fl(0.30), dro_bfactor * std::sqrt((bf - fl(20.0)) / (fl(8.0) * pi * pi)));
								const bool do_dro = (rho > fl(0.02));
								const bool can_sc = (soft_cap > 0 && rec_sc[k] != 0);
								const sz pair_idx = p.index_permissive(t1, t2);
								for(int s = 0; s < max_s; ++s) {
									size_t off = (size_t(s) * size_t(n_rec) + size_t(k)) * 3;
									vec ac(sxyz_ptr[off], sxyz_ptr[off + 1], sxyz_ptr[off + 2]);
									fl r2 = vec_distance_sqr(ac, probe_coords);
									if(r2 > cutoff_sqr) continue;
									if(do_dro) {
										const fl r = std::sqrt(r2);
										const fl r_m = (r > rho) ? (r - rho) : fl(0);
										const fl r_p = r + rho;
										fl em = p.eval_fast(pair_idx, r_m * r_m);
										fl e0 = p.eval_fast(pair_idx, r2);
										fl ep = (r_p * r_p <= cutoff_sqr) ? p.eval_fast(pair_idx, r_p * r_p) : fl(0);
										if(can_sc) {
											if(em > 0) em = soft_cap * std::tanh(em / soft_cap);
											if(e0 > 0) e0 = soft_cap * std::tanh(e0 / soft_cap);
											if(ep > 0) ep = soft_cap * std::tanh(ep / soft_cap);
										}
										fl e_dro = fl(0.25) * em + fl(0.50) * e0 + fl(0.25) * ep;
										if(e0 <= fl(0.0) && e_dro > e0) e_dro = fl(0.50) * (e0 + ep);
										state_e[s] += e_dro;
									} else {
										fl e0 = p.eval_fast(pair_idx, r2);
										if(can_sc && e0 > 0) e0 = soft_cap * std::tanh(e0 / soft_cap);
										state_e[s] += e0;
									}
								}
							}
							double out_v = state_e[0];
							if(use_lse) {
								double emin = state_e[0];
								for(int s = 1; s < max_s; ++s) if(state_e[s] < emin) emin = state_e[s];
								double acc = 0.0;
								for(int s = 0; s < max_s; ++s) {
									double ws = (state_weights != NULL) ? double(state_weights[s]) : (1.0 / double(max_s));
									acc += ws * std::exp(-double(lse_beta) * (state_e[s] - emin));
								}
								out_v = emin - std::log(std::max(acc, 1e-30)) / double(lse_beta);
							}
							grids[t2].m_data(x, y, z) = fl(out_v);
						}
					}
				}
			}
			return;
		}
	}

	fl bf_floor_cpu = fl(20.0);
	if(dro_bfactor > 0) {
		std::vector<fl> bfs;
		bfs.reserve(m.grid_atoms.size());
		const fl rad_pad = std::sqrt(cutoff_sqr) + fl(4.5);
		VINA_FOR_IN(i, m.grid_atoms) {
			const atom& a = m.grid_atoms[i];
			if(a.get(atu) >= nat) continue;
			if(a.coords[0] >= gd[0].begin - rad_pad && a.coords[0] <= gd[0].end + rad_pad &&
			   a.coords[1] >= gd[1].begin - rad_pad && a.coords[1] <= gd[1].end + rad_pad &&
			   a.coords[2] >= gd[2].begin - rad_pad && a.coords[2] <= gd[2].end + rad_pad) {
				bfs.push_back(a.bfactor);
			}
		}
		if(!bfs.empty()) {
			std::nth_element(bfs.begin(), bfs.begin() + bfs.size() / 2, bfs.end());
			bf_floor_cpu = std::max(fl(20.0), bfs[bfs.size() / 2]);
		}
	}

	grid_dims gd_reduced = szv_grid_dims(gd);
	szv_grid ig(m, gd_reduced, cutoff_sqr);

	VINA_FOR(x, g.m_data.dim0()) {
		VINA_FOR(y, g.m_data.dim1()) {
			VINA_FOR(z, g.m_data.dim2()) {
				std::fill(affinities.begin(), affinities.end(), 0);
				vec probe_coords; probe_coords = g.index_to_argument(x, y, z);
				const szv& possibilities = ig.possibilities(probe_coords);
				VINA_FOR_IN(possibilities_i, possibilities) {
					const sz i = possibilities[possibilities_i];
					const atom& a = m.grid_atoms[i];
					const sz t1 = a.get(atu);
					if(t1 >= nat) continue;
					const fl r2 = vec_distance_sqr(a.coords, probe_coords);
					if(r2 <= cutoff_sqr) {
						fl rho = 0;
						if(dro_bfactor > 0 && a.bfactor > bf_floor_cpu) {
							rho = std::min(fl(0.30), dro_bfactor * std::sqrt((a.bfactor - bf_floor_cpu) / (fl(8.0) * pi * pi)));
						}
						if(rho > fl(0.02)) {
							const fl r = std::sqrt(r2);
							const fl r_m = (r > rho) ? (r - rho) : fl(0);
							const fl r2_m = r_m * r_m;
							const fl r_p = r + rho;
							const fl r2_p = r_p * r_p;
							const bool p_ok = (r2_p <= cutoff_sqr);
							VINA_FOR_IN(j, needed) {
								const sz t2 = needed[j];
								assert(t2 < nat);
								fl e0 = 0, em = 0, ep = 0;
								if(p.has_kb()) {
									em = p.eval_fast_kb(a.rec_kb, t2, r2_m, t1);
									e0 = p.eval_fast_kb(a.rec_kb, t2, r2, t1);
									ep = p_ok ? p.eval_fast_kb(a.rec_kb, t2, r2_p, t1) : fl(0);
								}
								else {
									const sz type_pair_index = triangular_matrix_index_permissive(num_atom_types(atu), t1, t2);
									em = p.eval_fast(type_pair_index, r2_m);
									e0 = p.eval_fast(type_pair_index, r2);
									ep = p_ok ? p.eval_fast(type_pair_index, r2_p) : fl(0);
								}
								fl e_dro = fl(0.25) * em + fl(0.50) * e0 + fl(0.25) * ep;
								if(e0 <= fl(0.0) && e_dro > e0) e_dro = fl(0.50) * (e0 + ep);
								affinities[j] += e_dro;
							}
						}
						else {
							VINA_FOR_IN(j, needed) {
								const sz t2 = needed[j];
								assert(t2 < nat);
								if(p.has_kb()) {
									affinities[j] += p.eval_fast_kb(a.rec_kb, t2, r2, t1);
								}
								else {
									const sz type_pair_index = triangular_matrix_index_permissive(num_atom_types(atu), t1, t2);
									affinities[j] += p.eval_fast(type_pair_index, r2);
								}
							}
						}
					}
				}
				VINA_FOR_IN(j, needed) {
					sz t = needed[j];
					assert(t < nat);
					grids[t].m_data(x, y, z) = affinities[j];
				}
			}
		}
	}
}
