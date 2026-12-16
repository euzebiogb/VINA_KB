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

#include "parallel.h"
#include "parallel_mc.h"
#include "coords.h"
#include "parallel_progress.h"

struct parallel_mc_task {
	model m;
	output_container out;
	output_type current;
	fl best_e;
	fl step_scale;
	bool initialized;
	rng generator;
	parallel_mc_task(const model& m_, int seed)
		: m(m_), current(m_.get_size(), max_fl), best_e(max_fl), step_scale(fl(1.0)), initialized(false), generator(static_cast<rng::result_type>(seed)) {}
};

typedef boost::ptr_vector<parallel_mc_task> parallel_mc_task_container;

struct parallel_mc_aux {
	const monte_carlo* mc;
	const precalculate* p;
	const igrid* ig;
	const precalculate* p_widened;
	const igrid* ig_widened;
	const vec* corner1;
	const vec* corner2;
	parallel_progress* pg;
	parallel_mc_aux(const monte_carlo* mc_, const precalculate* p_, const igrid* ig_, const precalculate* p_widened_, const igrid* ig_widened_, const vec* corner1_, const vec* corner2_, parallel_progress* pg_)
		: mc(mc_), p(p_), ig(ig_), p_widened(p_widened_), ig_widened(ig_widened_), corner1(corner1_), corner2(corner2_), pg(pg_) {}
	void operator()(parallel_mc_task& t) const {
		(*mc)(t.m, t.out, *p, *ig, *p_widened, *ig_widened, *corner1, *corner2, pg, t.generator);
	}
};

struct parallel_mc_wave_aux {
	const monte_carlo* mc;
	const precalculate* p;
	const igrid* ig;
	const vec* corner1;
	const vec* corner2;
	unsigned wave_steps;
	parallel_progress* pg;
	parallel_mc_wave_aux(const monte_carlo* mc_, const precalculate* p_, const igrid* ig_, const vec* corner1_, const vec* corner2_, unsigned wave_steps_, parallel_progress* pg_)
		: mc(mc_), p(p_), ig(ig_), corner1(corner1_), corner2(corner2_), wave_steps(wave_steps_), pg(pg_) {}
	void operator()(parallel_mc_task& t) const {
		mc->run_wave(t.m, t.out, t.current, t.best_e, t.step_scale, t.initialized, wave_steps, *p, *ig, *corner1, *corner2, pg, t.generator);
		t.initialized = true;
	}
};

void apply_svgd_repulsion(parallel_mc_task_container& tasks, const vec& corner1, const vec& corner2) {
	sz n = tasks.size();
	if(n < 2) return;
	std::vector<vec> pos(n, zero_vec);
	std::vector<fl> best_es(n, max_fl);
	sz global_best = 0;
	VINA_FOR(i, n) {
		if(!tasks[i].out.empty()) {
			best_es[i] = tasks[i].out.front().e;
			if(best_es[i] < best_es[global_best]) global_best = i;
		}
		if(!tasks[i].current.c.ligands.empty())
			pos[i] = tasks[i].current.c.ligands[0].rigid.position;
	}
	// Median heuristic bandwidth h
	std::vector<fl> d2s;
	VINA_FOR(i, n)
		VINA_RANGE(j, i + 1, n)
			d2s.push_back(vec_distance_sqr(pos[i], pos[j]));
	fl h2 = fl(4.0);
	if(!d2s.empty()) {
		std::sort(d2s.begin(), d2s.end());
		fl med_d2 = d2s[d2s.size() / 2];
		h2 = std::max(fl(2.25), med_d2 / std::max(fl(1.0), std::log(fl(n))));
	}

	VINA_FOR(i, n) {
		if(i == global_best || tasks[i].current.c.ligands.empty()) continue;
		// Check if particle i is crowding a better-scoring particle within 2.5 A
		bool crowded_by_better = false;
		vec drift(0, 0, 0);
		VINA_FOR(j, n) {
			if(i == j) continue;
			vec diff = pos[i] - pos[j];
			fl d2 = sqr(diff);
			if(d2 < fl(6.25) && best_es[j] <= best_es[i])
				crowded_by_better = true;
			fl k_ij = std::exp(-d2 / (fl(2.0) * h2));
			drift += (k_ij / h2) * diff;
		}
		if(crowded_by_better) {
			fl dn = drift.norm();
			vec step = (dn > epsilon_fl) ? ((fl(3.5) / dn) * drift) : (fl(3.5) * random_inside_sphere(tasks[i].generator));
			vec& p_ref = tasks[i].current.c.ligands[0].rigid.position;
			p_ref += step;
			VINA_FOR(k, 3) {
				if(p_ref[k] < corner1[k]) p_ref[k] = corner1[k] + fl(0.5);
				if(p_ref[k] > corner2[k]) p_ref[k] = corner2[k] - fl(0.5);
			}
			tasks[i].current.c.ligands[0].rigid.orientation = random_orientation(tasks[i].generator);
			tasks[i].current.e = max_fl;
		}
	}
}

void merge_output_containers(const output_container& in, output_container& out, fl min_rmsd, sz max_size) {
	VINA_FOR_IN(i, in)
		add_to_output_container(out, in[i], min_rmsd, max_size);
}

void merge_output_containers(const parallel_mc_task_container& many, output_container& out, fl min_rmsd, sz max_size, bool map_elites) {
	min_rmsd = map_elites ? fl(1.25) : fl(2.0);
	VINA_FOR_IN(i, many)
		merge_output_containers(many[i].out, out, min_rmsd, max_size);
	out.sort();
}

void parallel_mc::operator()(const model& m, output_container& out, const precalculate& p, const igrid& ig, const precalculate& p_widened, const igrid& ig_widened, const vec& corner1, const vec& corner2, rng& generator) const {
	parallel_progress pp;
	parallel_mc_task_container task_container;
	VINA_FOR(i, num_tasks)
		task_container.push_back(new parallel_mc_task(m, random_int(0, 1000000, generator)));
	if(display_progress) 
		pp.init(num_tasks * mc.num_steps);
	if(use_svgd) {
		unsigned w1 = std::max(1u, unsigned(mc.num_steps * 0.35));
		unsigned w2 = std::max(1u, unsigned(mc.num_steps * 0.35));
		unsigned w3 = (mc.num_steps > w1 + w2) ? (mc.num_steps - w1 - w2) : 1u;
		unsigned waves[3] = {w1, w2, w3};
		VINA_FOR(w_idx, 3) {
			parallel_mc_wave_aux wave_aux(&mc, &p, &ig, &corner1, &corner2, waves[w_idx], (display_progress ? (&pp) : NULL));
			parallel_iter<parallel_mc_wave_aux, parallel_mc_task_container, parallel_mc_task, true> iter_inst(&wave_aux, num_threads);
			iter_inst.run(task_container);
			if(w_idx < 2)
				apply_svgd_repulsion(task_container, corner1, corner2);
		}
	}
	else {
		parallel_mc_aux parallel_mc_aux_instance(&mc, &p, &ig, &p_widened, &ig_widened, &corner1, &corner2, (display_progress ? (&pp) : NULL));
		parallel_iter<parallel_mc_aux, parallel_mc_task_container, parallel_mc_task, true> parallel_iter_instance(&parallel_mc_aux_instance, num_threads);
		parallel_iter_instance.run(task_container);
	}
	sz merged_max = use_map_elites ? std::max<sz>(mc.num_saved_mins, 30) : mc.num_saved_mins;
	merge_output_containers(task_container, out, mc.min_rmsd, merged_max, use_map_elites);
}
