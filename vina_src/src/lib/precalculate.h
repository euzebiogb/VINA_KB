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

#ifndef VINA_PRECALCULATE_H
#define VINA_PRECALCULATE_H

#include <fstream>
#include <stdint.h>
#include <string>
#include <vector>
#include "scoring_function.h"
#include "matrix.h"

struct precalculate_element {
	precalculate_element(sz n, fl factor_) : fast(n, 0), smooth(n, pr(0, 0)), factor(factor_) {}
	fl eval_fast(fl r2) const {
		assert(r2 * factor < fast.size());
		sz i = sz(factor * r2);  // r2 is expected < cutoff_sqr, and cutoff_sqr * factor + 1 < n, so no overflow
		assert(i < fast.size()); 
		return fast[i];
	}
	pr eval_deriv(fl r2) const {
		fl r2_factored = factor * r2;
		assert(r2_factored + 1 < smooth.size());
		sz i1 = sz(r2_factored); 
		sz i2 = i1 + 1; // r2 is expected < cutoff_sqr, and cutoff_sqr * factor + 1 < n, so no overflow
		assert(i1 < smooth.size());
		assert(i2 < smooth.size());
		fl rem = r2_factored - i1;
		assert(rem >= -epsilon_fl);
		assert(rem < 1 + epsilon_fl);
		const pr& p1 = smooth[i1];
		const pr& p2 = smooth[i2];
		fl e   = p1.first  + rem * (p2.first  - p1.first);
		fl dor = p1.second + rem * (p2.second - p1.second); 
		return pr(e, dor);
	}
	void init_from_smooth_fst(const flv& rs) {
		sz n = smooth.size();
		VINA_CHECK(rs.size() == n);
		VINA_CHECK(fast.size() == n);
		VINA_FOR(i, n) {
			// calculate dor's
			fl& dor = smooth[i].second;
			if(i == 0 || i == n-1)
				dor = 0;
			else {
				fl delta = rs[i+1] - rs[i-1];
				fl r = rs[i];
				dor = (smooth[i+1].first - smooth[i-1].first) / (delta * r);
			}
			// calculate fast's from smooth.first's
			fl f1 = smooth[i].first;
			fl f2 = (i+1 >= n) ? 0 : smooth[i+1].first;
			fast[i] = (f2 + f1) / 2;
		}
	}
	sz min_smooth_fst() const {
		sz tmp = 0; // returned if smooth.empty()
		VINA_FOR_IN(i_inv, smooth) {
			sz i = smooth.size() - i_inv - 1; // i_inv < smooth.size()  => i_inv + 1 <= smooth.size()
			if(i_inv == 0 || smooth[i].first < smooth[tmp].first)
				tmp = i;
		}
		return tmp;
	}
	void widen_smooth_fst(const flv& rs, fl left, fl right) {
		flv tmp(smooth.size(), 0); // the new smooth[].first's
		sz min_index = min_smooth_fst();
		VINA_CHECK(min_index < rs.size()); // won't hold for n == 0
		VINA_CHECK(rs.size() == smooth.size());
		fl optimal_r   = rs[min_index];
		VINA_FOR_IN(i, smooth) {
			fl r = rs[i];
			if     (r < optimal_r - left ) r += left;
			else if(r > optimal_r + right) r -= right;
			else                           r = optimal_r;

			if(r < 0) r = 0;
			if(r > rs.back()) r = rs.back();

			tmp[i] = eval_deriv(sqr(r)).first;
		}
		VINA_FOR_IN(i, smooth)
			smooth[i].first = tmp[i];
	}
	void widen(const flv& rs, fl left, fl right) {
		widen_smooth_fst(rs, left, right);
		init_from_smooth_fst(rs);
	}
	flv fast;
	prv smooth; // [(e, dor)]
	fl factor;
};

struct precalculate {
	precalculate(const scoring_function& sf, fl v = max_fl, fl factor_ = 32) : // sf should not be discontinuous, even near cutoff, for the sake of the derivatives
		m_cutoff_sqr(sqr(sf.cutoff())),
		n(sz(factor_ * m_cutoff_sqr) + 3),  // sz(factor * r^2) + 1 <= sz(factor * cutoff_sqr) + 2 <= n-1 < n  // see assert below
		factor(factor_),

		data(num_atom_types(sf.atom_typing_used()), precalculate_element(n, factor_)),
		m_atom_typing_used(sf.atom_typing_used()),
		m_has_kb(false),
		m_kb_residual(false),
		m_kb_n_rec(0),
		m_kb_n_lig(0) {

		VINA_CHECK(factor > epsilon_fl);
		VINA_CHECK(sz(m_cutoff_sqr*factor) + 1 < n); // cutoff_sqr * factor is the largest float we may end up converting into sz, then 1 can be added to the result
		VINA_CHECK(m_cutoff_sqr*factor + 1 < n);

		flv rs = calculate_rs();

		VINA_FOR(t1, data.dim())
			VINA_RANGE(t2, t1, data.dim()) {
				precalculate_element& p = data(t1, t2);
				// init smooth[].first
				VINA_FOR_IN(i, p.smooth)
					p.smooth[i].first = (std::min)(v, sf.eval(t1, t2, rs[i]));

				// init the rest
				p.init_from_smooth_fst(rs);
			}
	}
	fl eval_fast(sz type_pair_index, fl r2) const {
		assert(r2 <= m_cutoff_sqr);
		return data(type_pair_index).eval_fast(r2);
	}
	pr eval_deriv(sz type_pair_index, fl r2) const {
		assert(r2 <= m_cutoff_sqr);
		return data(type_pair_index).eval_deriv(r2);
	}
	bool has_kb() const { return m_has_kb; }
	fl eval_fast_kb(sz rec_kb, sz lig_xs, fl r2, sz rec_xs) const {
		assert(r2 <= m_cutoff_sqr);
		sz rk = (rec_kb < m_kb_n_rec) ? rec_kb : (m_kb_n_rec - 1);
		sz lk = (lig_xs < m_kb_n_lig) ? lig_xs : (m_kb_n_lig - 1);
		fl e = kb_data[rk * m_kb_n_lig + lk].eval_fast(r2);
		if(m_kb_residual)
			e += data(data.index_permissive(rec_xs, lig_xs)).eval_fast(r2);
		return e;
	}
	pr eval_deriv_kb(sz rec_kb, sz lig_xs, fl r2, sz rec_xs) const {
		assert(r2 <= m_cutoff_sqr);
		sz rk = (rec_kb < m_kb_n_rec) ? rec_kb : (m_kb_n_rec - 1);
		sz lk = (lig_xs < m_kb_n_lig) ? lig_xs : (m_kb_n_lig - 1);
		pr res = kb_data[rk * m_kb_n_lig + lk].eval_deriv(r2);
		if(m_kb_residual) {
			pr base = data(data.index_permissive(rec_xs, lig_xs)).eval_deriv(r2);
			res.first += base.first;
			res.second += base.second;
		}
		return res;
	}
	void load_kb_table(const std::string& filename, fl kb_weight, bool residual_mode) {
		std::ifstream in(filename.c_str(), std::ios::binary);
		if(!in) throw std::runtime_error("Could not open KB table file: " + filename);
		char magic[8];
		in.read(magic, 8);
		if(std::string(magic, 8) != "VNKB0001")
			throw std::runtime_error("Invalid VNKB magic header in: " + filename);
		uint32_t n_rec = 0, n_lig = 0, n_pts = 0;
		double cut = 0.0, fac = 0.0;
		in.read(reinterpret_cast<char*>(&n_rec), sizeof(uint32_t));
		in.read(reinterpret_cast<char*>(&n_lig), sizeof(uint32_t));
		in.read(reinterpret_cast<char*>(&n_pts), sizeof(uint32_t));
		in.read(reinterpret_cast<char*>(&cut), sizeof(double));
		in.read(reinterpret_cast<char*>(&fac), sizeof(double));
		VINA_CHECK(n_rec == KB_REC_TYPE_SIZE);
		VINA_CHECK(n_lig == XS_TYPE_SIZE);
		VINA_CHECK(n_pts == n);
		VINA_CHECK(std::abs(fac - factor) < 1e-6);

		std::vector<float> buf(size_t(n_rec) * size_t(n_lig) * size_t(n_pts) * 2);
		in.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(float));
		if(!in) throw std::runtime_error("Truncated VNKB table file: " + filename);

		kb_data.assign(size_t(n_rec) * size_t(n_lig), precalculate_element(n, factor));
		VINA_FOR(rk, n_rec) {
			VINA_FOR(lk, n_lig) {
				precalculate_element& elem = kb_data[rk * n_lig + lk];
				size_t base_off = (size_t(rk) * n_lig + lk) * size_t(n_pts) * 2;
				VINA_FOR(k, n_pts) {
					elem.smooth[k].first  = kb_weight * fl(buf[base_off + 2 * k]);
					elem.smooth[k].second = kb_weight * fl(buf[base_off + 2 * k + 1]);
				}
				VINA_FOR(k, n_pts) {
					fl f1 = elem.smooth[k].first;
					fl f2 = (k + 1 >= n_pts) ? 0 : elem.smooth[k + 1].first;
					elem.fast[k] = (f1 + f2) / 2;
				}
			}
		}
		m_has_kb = true;
		m_kb_residual = residual_mode;
		m_kb_n_rec = n_rec;
		m_kb_n_lig = n_lig;
	}
	sz index_permissive(sz t1, sz t2) const { return data.index_permissive(t1, t2); }
	atom_type::t atom_typing_used() const { return m_atom_typing_used; }
	fl cutoff_sqr() const { return m_cutoff_sqr; }
	sz num_pts() const { return n; }
	fl get_factor() const { return factor; }
	std::vector<float> export_fast_table(sz nat) const {
		std::vector<float> flat(nat * nat * n, 0.0f);
		VINA_FOR(t1, nat) {
			VINA_FOR(t2, nat) {
				const flv& fv = data(data.index_permissive(t1, t2)).fast;
				size_t off = (size_t(t1) * nat + t2) * n;
				VINA_FOR(k, n) flat[off + k] = float(fv[k]);
			}
		}
		return flat;
	}
	void widen(fl left, fl right) {
		flv rs = calculate_rs();
		VINA_FOR(t1, data.dim())
			VINA_RANGE(t2, t1, data.dim())
				data(t1, t2).widen(rs, left, right);
		if(m_has_kb) {
			VINA_FOR_IN(idx, kb_data)
				kb_data[idx].widen(rs, left, right);
		}
	}
private:
	flv calculate_rs() const {
		flv tmp(n, 0);
		VINA_FOR(i, n)
			tmp[i] = std::sqrt(i / factor);
		return tmp;
	}
	fl m_cutoff_sqr;
	sz n;
	fl factor;
	atom_type::t m_atom_typing_used;

	triangular_matrix<precalculate_element> data;
	std::vector<precalculate_element> kb_data;
	bool m_has_kb;
	bool m_kb_residual;
	sz m_kb_n_rec;
	sz m_kb_n_lig;
};

#endif
