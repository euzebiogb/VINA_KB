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

#include "monte_carlo.h"
#include "coords.h"
#include "mutate.h"
#include "quasi_newton.h"

output_type monte_carlo::operator()(model& m, const precalculate& p, const igrid& ig, const precalculate& p_widened, const igrid& ig_widened, const vec& corner1, const vec& corner2, incrementable* increment_me, rng& generator) const {
	output_container tmp;
	this->operator()(m, tmp, p, ig, p_widened, ig_widened, corner1, corner2, increment_me, generator); // call the version that produces the whole container
	VINA_CHECK(!tmp.empty());
	return tmp.front();
}

bool metropolis_accept(fl old_f, fl new_f, fl temperature, rng& generator) {
	if(new_f < old_f) return true;
	const fl acceptance_probability = std::exp((old_f - new_f) / temperature);
	return random_fl(0, 1, generator) < acceptance_probability;
}

void monte_carlo::single_run(model& m, output_type& out, const precalculate& p, const igrid& ig, rng& generator) const {
	conf_size s = m.get_size();
	change g(s);
	vec authentic_v(1000, 1000, 1000);
	out.e = max_fl;
	output_type current(out);
	quasi_newton quasi_newton_par; quasi_newton_par.max_steps = ssd_par.evals;
	VINA_U_FOR(step, num_steps) {
		output_type candidate(current.c, max_fl);
		mutate_conf(candidate.c, m, mutation_amplitude, generator);
		quasi_newton_par(m, p, ig, candidate, g, hunt_cap);
		if(step == 0 || metropolis_accept(current.e, candidate.e, temperature, generator)) {
			quasi_newton_par(m, p, ig, candidate, g, authentic_v);
			current = candidate;
			if(current.e < out.e)
				out = current;
		}
	}
	quasi_newton_par(m, p, ig, out, g, authentic_v);
}

void monte_carlo::many_runs(model& m, output_container& out, const precalculate& p, const igrid& ig, const vec& corner1, const vec& corner2, sz num_runs, rng& generator) const {
	conf_size s = m.get_size();
	VINA_FOR(run, num_runs) {
		output_type tmp(s, 0);
		tmp.c.randomize(corner1, corner2, generator);
		single_run(m, tmp, p, ig, generator);
		out.push_back(new output_type(tmp));
	}
	out.sort();
}

output_type monte_carlo::many_runs(model& m, const precalculate& p, const igrid& ig, const vec& corner1, const vec& corner2, sz num_runs, rng& generator) const {
	output_container tmp;
	many_runs(m, tmp, p, ig, corner1, corner2, num_runs, generator);
	VINA_CHECK(!tmp.empty());
	return tmp.front();
}


inline sz compute_map_elites_niche(const vecv& coords, const vec& corner1, const vec& corner2) {
	if(coords.empty()) return 0;
	vec centroid(0, 0, 0);
	VINA_FOR_IN(i, coords) centroid += coords[i];
	centroid *= (fl(1) / coords.size());

	int bins[3];
	VINA_FOR(k, 3) {
		fl span = std::max(fl(1.0), corner2[k] - corner1[k]);
		fl u = (centroid[k] - corner1[k]) / span;
		int b = int(u * 3);
		if(b < 0) b = 0;
		if(b > 2) b = 2;
		bins[k] = b;
	}
	fl rg2 = 0;
	VINA_FOR_IN(i, coords) rg2 += vec_distance_sqr(coords[i], centroid);
	fl rg = std::sqrt(rg2 / coords.size());
	int spread_bin = (rg > fl(3.6)) ? 1 : 0; // compact vs extended conformer niche
	return sz(((bins[0] * 3 + bins[1]) * 3 + bins[2]) * 2 + spread_bin); // 0..53
}

void monte_carlo::run_wave(model& m, output_container& out, output_type& tmp, fl& best_e, fl& step_scale, bool initialized, unsigned wave_steps, const precalculate& p, const igrid& ig, const vec& corner1, const vec& corner2, incrementable* increment_me, rng& generator) const {
	vec authentic_v(1000, 1000, 1000);
	conf_size s = m.get_size();
	change g(s);
	if(!initialized) {
		tmp.c.randomize(corner1, corner2, generator);
		tmp.e = max_fl;
	}
	quasi_newton quasi_newton_par; quasi_newton_par.max_steps = ssd_par.evals;

	const sz num_niches = 54;
	std::vector<bool> niche_used(use_map_elites ? num_niches : 0, false);
	std::vector<output_type> niche_elites;
	if(use_map_elites) {
		niche_elites.reserve(num_niches);
		VINA_FOR(i, num_niches) niche_elites.push_back(output_type(s, max_fl));
	}

	unsigned win_accept = 0;
	unsigned win_total = 0;

	VINA_U_FOR(step, wave_steps) {
		if(increment_me)
			++(*increment_me);
		output_type candidate = tmp;
		if(use_cma_mutate)
			mutate_conf_cma(candidate.c, m, mutation_amplitude, step_scale, generator);
		else
			mutate_conf(candidate.c, m, mutation_amplitude, generator);

		quasi_newton_par(m, p, ig, candidate, g, hunt_cap);
		++win_total;
		if((!initialized && step == 0) || metropolis_accept(tmp.e, candidate.e, temperature, generator)) {
			++win_accept;
			tmp = candidate;
			m.set(tmp.c);

			if(use_map_elites) {
				vecv tmp_coords = m.get_heavy_atom_movable_coords();
				sz nid = compute_map_elites_niche(tmp_coords, corner1, corner2);
				bool niche_improved = (!niche_used[nid] || tmp.e < niche_elites[nid].e + fl(0.5));
				if(tmp.e < best_e + fl(4.5) || out.size() < num_saved_mins || niche_improved) {
					quasi_newton_par(m, p, ig, tmp, g, authentic_v);
					m.set(tmp.c);
					tmp.coords = m.get_heavy_atom_movable_coords();
					sz post_nid = compute_map_elites_niche(tmp.coords, corner1, corner2);
					if(!niche_used[post_nid] || tmp.e < niche_elites[post_nid].e) {
						niche_used[post_nid] = true;
						niche_elites[post_nid] = tmp;
					}
					add_to_output_container(out, tmp, min_rmsd, sz(36));
					if(tmp.e < best_e)
						best_e = tmp.e;
				}
			}
			else if(tmp.e < best_e || out.size() < num_saved_mins) {
				quasi_newton_par(m, p, ig, tmp, g, authentic_v);
				m.set(tmp.c);
				tmp.coords = m.get_heavy_atom_movable_coords();
				add_to_output_container(out, tmp, min_rmsd, num_saved_mins);
				if(tmp.e < best_e)
					best_e = tmp.e;
			}
		}
		if(use_cma_mutate && win_total >= 25) {
			fl rate = fl(win_accept) / win_total;
			if(rate > fl(0.25)) step_scale = std::min(fl(1.8), step_scale * fl(1.12));
			else if(rate < fl(0.15)) step_scale = std::max(fl(0.3), step_scale * fl(0.88));
			win_accept = 0;
			win_total = 0;
		}
	}
	if(use_map_elites) {
		VINA_FOR(nid, num_niches) {
			if(niche_used[nid])
				add_to_output_container(out, niche_elites[nid], min_rmsd, sz(36));
		}
	}
}

// out is sorted
void monte_carlo::operator()(model& m, output_container& out, const precalculate& p, const igrid& ig, const precalculate& p_widened, const igrid& ig_widened, const vec& corner1, const vec& corner2, incrementable* increment_me, rng& generator) const {
	conf_size s = m.get_size();
	output_type tmp(s, 0);
	fl best_e = max_fl;
	fl step_scale = fl(1.0);
	run_wave(m, out, tmp, best_e, step_scale, false, num_steps, p, ig, corner1, corner2, increment_me, generator);
	VINA_CHECK(!out.empty());
	VINA_CHECK(out.front().e <= out.back().e); // make sure the sorting worked in the correct order
}
