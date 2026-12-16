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

#include "mutate.h"

sz count_mutable_entities(const conf& c) {
	sz counter = 0;
	VINA_FOR_IN(i, c.ligands)
		counter += 2 + c.ligands[i].torsions.size();
	VINA_FOR_IN(i, c.flex)
		counter += c.flex[i].torsions.size();
	return counter;
}

// does not set model
void mutate_conf(conf& c, const model& m, fl amplitude, rng& generator) { // ONE OF: 2A for position, similar amp for orientation, randomize torsion
	sz mutable_entities_num = count_mutable_entities(c);
	if(mutable_entities_num == 0) return;
	int which_int = random_int(0, int(mutable_entities_num - 1), generator);
	VINA_CHECK(which_int >= 0);
	sz which = sz(which_int);
	VINA_CHECK(which < mutable_entities_num);

	VINA_FOR_IN(i, c.ligands) {
		if(which == 0) { c.ligands[i].rigid.position += amplitude * random_inside_sphere(generator); return; }
		--which;
		if(which == 0) { 
			fl gr = m.gyration_radius(i); 
			if(gr > epsilon_fl) { // FIXME? just doing nothing for 0-radius molecules. do some other mutation?
				vec rotation; 
				rotation = amplitude / gr * random_inside_sphere(generator); 
				quaternion_increment(c.ligands[i].rigid.orientation, rotation);
			}
			return; 
		}
		--which;
		if(which < c.ligands[i].torsions.size()) { c.ligands[i].torsions[which] = random_fl(-pi, pi, generator); return; }
		which -= c.ligands[i].torsions.size();
	}
	VINA_FOR_IN(i, c.flex) {
		if(which < c.flex[i].torsions.size()) { c.flex[i].torsions[which] = random_fl(-pi, pi, generator); return; }
		which -= c.flex[i].torsions.size();
	}
}

void mutate_conf_cma(conf& c, const model& m, fl amplitude, fl step_scale, rng& generator) {
	fl mode_roll = random_fl(0, 1, generator);
	if(mode_roll < fl(0.25) || c.ligands.empty()) {
		mutate_conf(c, m, amplitude, generator);
		return;
	}
	sz lig_idx = random_sz(0, c.ligands.size() - 1, generator);
	ligand_conf& lc = c.ligands[lig_idx];
	fl gr = m.gyration_radius(lig_idx);
	if(mode_roll < fl(0.65)) {
		// Correlated multi-DOF Gaussian move (translation + orientation + up to 2 torsions)
		fl t_sig = fl(0.65) * step_scale;
		lc.rigid.position += vec(
			random_normal(0, t_sig, generator),
			random_normal(0, t_sig, generator),
			random_normal(0, t_sig, generator)
		);
		if(gr > epsilon_fl) {
			vec rot(
				random_normal(0, t_sig / gr, generator),
				random_normal(0, t_sig / gr, generator),
				random_normal(0, t_sig / gr, generator)
			);
			quaternion_increment(lc.rigid.orientation, rot);
		}
		if(!lc.torsions.empty()) {
			sz k_moves = std::min<sz>(2, lc.torsions.size());
			VINA_FOR(k, k_moves) {
				sz ti = random_sz(0, lc.torsions.size() - 1, generator);
				lc.torsions[ti] += random_normal(0, fl(0.65) * step_scale, generator);
			}
		}
	}
	else {
		// Concerted crankshaft / multi-torsion correlated move
		if(lc.torsions.size() >= 2) {
			sz t1 = random_sz(0, lc.torsions.size() - 1, generator);
			sz t2 = random_sz(0, lc.torsions.size() - 1, generator);
			fl delta = random_normal(0, fl(0.85) * step_scale, generator);
			lc.torsions[t1] += delta;
			if(t2 != t1) lc.torsions[t2] -= fl(0.8) * delta;
			lc.rigid.position += fl(0.35) * step_scale * random_inside_sphere(generator);
		}
		else {
			lc.rigid.position += fl(0.5) * amplitude * step_scale * random_inside_sphere(generator);
			if(gr > epsilon_fl) {
				vec rot = (fl(0.5) * amplitude * step_scale / gr) * random_inside_sphere(generator);
				quaternion_increment(lc.rigid.orientation, rot);
			}
		}
	}
}
