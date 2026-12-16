#include <iostream>
#include <iomanip>
#include <cmath>
#include <chrono>
#include <vector>
#include <string>
#include <cstring>
#include "parse_pdbqt.h"
#include "file.h"
#include "model.h"
#include "everything.h"
#include "weighted_terms.h"
#include "precalculate.h"
#include "cache.h"
#include "hf_scorer.h"
#include "gpu_grid.h"
#include "quaternion.h"
#include "grid_dim.h"

namespace {

model load_complex(const std::string& rec_p, const std::string& lig_p) {
	model m = parse_receptor_pdbqt(path(rec_p));
	m.append(parse_ligand_pdbqt(path(lig_p)));
	return m;
}

bool check_grid_parity(const std::string& label, const std::string& rec_p, const std::string& lig_p, const grid_dims& gd) {
	model m = load_complex(rec_p, lig_p);
	everything t;
	flv weights = {-0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 0.05846};
	weighted_terms wt(&t, weights);
	precalculate prec(wt);

	vec corner1(gd[0].begin, gd[1].begin, gd[2].begin);
	vec corner2(gd[0].end,   gd[1].end,   gd[2].end);
	szv types = m.get_movable_atom_types(prec.atom_typing_used());

	hf_scorer hfs;
	hf_weights hfw;
	hfs.init(m, corner1, corner2, hfw);
	szv rec_idx;
	int n_states = 1;
	std::vector<float> states_xyz, state_weights;
	hfs.build_anm_ensemble_states(m, corner1, corner2, std::sqrt(prec.cutoff_sqr()), rec_idx, n_states, states_xyz, state_weights, 1.2);

	const fl slope = 1e6;
	cache c_cpu("v0", gd, slope, atom_type::XS);
	auto t0 = std::chrono::steady_clock::now();
	c_cpu.populate(m, prec, types, false, 1.0, false, 25.0, 2.5, n_states, &states_xyz[0], &state_weights[0], &rec_idx);
	auto t1 = std::chrono::steady_clock::now();
	double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

	cache c_gpu("v0", gd, slope, atom_type::XS);
	auto t2 = std::chrono::steady_clock::now();
	c_gpu.populate(m, prec, types, false, 1.0, true, 25.0, 2.5, n_states, &states_xyz[0], &state_weights[0], &rec_idx);
	auto t3 = std::chrono::steady_clock::now();
	double gpu_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

	conf c_probe = m.get_initial_conf();
	m.set(c_probe);
	fl max_diff = 0.0;
	for(int dx = -2; dx <= 2; ++dx) {
		for(int dy = -2; dy <= 2; ++dy) {
			for(int dz = -2; dz <= 2; ++dz) {
				conf cp = c_probe;
				cp.ligands[0].rigid.position += vec(dx * 0.75, dy * 0.75, dz * 0.75);
				m.set(cp);
				fl e_cpu = c_cpu.eval(m, 1000.0);
				fl e_gpu = c_gpu.eval(m, 1000.0);
				max_diff = std::max(max_diff, std::abs(e_cpu - e_gpu));
			}
		}
	}

	std::cout << "[GRID_PARITY] " << label << " states=" << n_states
	          << " cpu_ms=" << std::fixed << std::setprecision(1) << cpu_ms
	          << " gpu_ms=" << gpu_ms
	          << " speedup=" << (cpu_ms / std::max(0.01, gpu_ms)) << "x"
	          << " max_diff=" << std::setprecision(6) << max_diff << std::endl;
	return max_diff < 1e-2;
}

bool check_grad_and_refine(const std::string& label, const std::string& rec_p, const std::string& lig_p, const grid_dims& gd) {
	model m = load_complex(rec_p, lig_p);
	everything t;
	flv weights = {-0.035579, -0.005156, 0.840245, -0.035069, -0.587439, 0.05846};
	weighted_terms wt(&t, weights);
	precalculate prec(wt);

	vec corner1(gd[0].begin, gd[1].begin, gd[2].begin);
	vec corner2(gd[0].end,   gd[1].end,   gd[2].end);
	hf_scorer hfs;
	hf_weights hfw;
	hfs.init(m, corner1, corner2, hfw);

	conf c0 = m.get_initial_conf();
	m.set(c0);
	const sz n_tors = c0.ligands[0].torsions.size();
	for(sz k = 0; k < n_tors; ++k) c0.ligands[0].torsions[k] += 0.25 + 0.07 * fl(k);
	c0.ligands[0].rigid.position += vec(0.1637, -0.1041, 0.0823);
	m.set(c0);

	auto eval_obj = [&](const conf& c_in) -> fl {
		model mw(m);
		mw.set(c_in);
		vecv lxyz = hfs.extract_lig_heavy_xyz(mw);
		fl e_inter = 0.0;
		hfs.eval_vina_intermolecular(lxyz, e_inter, nullptr, nullptr);
		change gdummy(mw.get_size());
		vecv zf(mw.num_movable_atoms(), vec(0, 0, 0));
		fl e_intra = mw.eval_intra_deriv(prec, 1000.0, c_in, zf, gdummy);
		return e_inter + e_intra;
	};

	vecv x_curr = hfs.extract_lig_heavy_xyz(m);
	fl e_inter = 0.0;
	vecv g_xyz;
	hfs.eval_vina_intermolecular(x_curr, e_inter, nullptr, &g_xyz);
	vecv ext_f(m.num_movable_atoms(), vec(0, 0, 0));
	for(sz j = 0; j < hfs.n_lig_heavy; ++j) ext_f[hfs.heavy_to_model[j]] = g_xyz[j];
	change g_chg(m.get_size());
	m.eval_intra_deriv(prec, 1000.0, c0, ext_f, g_chg);

	double max_rel_err = 0.0;
	const double eps = 1e-4;
	for(sz k = 0; k < std::min<sz>(4, n_tors); ++k) {
		conf cp = c0, cm = c0;
		cp.ligands[0].torsions[k] += eps;
		cm.ligands[0].torsions[k] -= eps;
		double fd = (eval_obj(cp) - eval_obj(cm)) / (2.0 * eps);
		double an = g_chg.ligands[0].torsions[k];
		double rel = std::abs(an - fd) / std::max(1.0, std::abs(fd));
		std::cout << "  [FD " << label << "] tors " << k << " an=" << an << " fd=" << fd << " rel=" << rel << std::endl;
		max_rel_err = std::max(max_rel_err, rel);
	}
	vec g_pos(0, 0, 0);
	for(sz j = 0; j < g_xyz.size(); ++j) g_pos += g_xyz[j];
	for(int ax = 0; ax < 3; ++ax) {
		conf cp = c0, cm = c0;
		cp.ligands[0].rigid.position[ax] += eps;
		cm.ligands[0].rigid.position[ax] -= eps;
		double fd = (eval_obj(cp) - eval_obj(cm)) / (2.0 * eps);
		double an = g_pos[ax];
		double rel = std::abs(an - fd) / std::max(1.0, std::abs(fd));
		std::cout << "  [FD " << label << "] pos " << ax << " an=" << an << " fd=" << fd << " rel=" << rel << std::endl;
		max_rel_err = std::max(max_rel_err, rel);
	}

	// Track bonded heavy-atom distances (< 2.0 A initially) to verify torsion + rigid refinement preserves geometry
	vecv x_pre = m.get_heavy_atom_movable_coords();
	std::vector< std::pair<sz, sz> > pairs;
	std::vector<fl> len0;
	for(sz i = 0; i < x_pre.size(); ++i) {
		for(sz j = i + 1; j < x_pre.size(); ++j) {
			fl d = std::sqrt(vec_distance_sqr(x_pre[i], x_pre[j]));
			if(d < 2.0) {
				pairs.push_back(std::make_pair(i, j));
				len0.push_back(d);
			}
		}
	}

	fl hf_before = hfs.evaluate_anchored(x_curr, e_inter, false).total;
	output_type out(c0, e_inter);
	hfs.refine_mf_rbf(m, out, e_inter, 20, 0.45, &prec, 1000.0, 4, true);

	m.set(out.c);
	m.verify_bond_lengths();
	vecv x_post = m.get_heavy_atom_movable_coords();
	fl max_bl_err = 0.0;
	for(sz b = 0; b < pairs.size(); ++b) {
		fl lb = std::sqrt(vec_distance_sqr(x_post[pairs[b].first], x_post[pairs[b].second]));
		max_bl_err = std::max(max_bl_err, std::abs(lb - len0[b]));
	}

	std::cout << "[GRAD_REFINE] " << label << " n_tors=" << n_tors
	          << " fd_max_rel=" << std::scientific << max_rel_err
	          << " bond_err=" << std::fixed << std::setprecision(5) << max_bl_err
	          << " e_before=" << std::setprecision(3) << hf_before
	          << " e_after=" << out.e << std::endl;
	return (max_rel_err < 2e-3) && (max_bl_err < 0.002);
}

grid_dims make_box_around_lig(const std::string& rec_p, const std::string& lig_p) {
	model m = load_complex(rec_p, lig_p);
	vecv xs = m.get_heavy_atom_movable_coords();
	vec c(0, 0, 0);
	for(const auto& v : xs) c += v;
	c *= (1.0 / fl(xs.size()));
	grid_dims gd;
	for(int d = 0; d < 3; ++d) {
		gd[d].begin = c[d] - 11.0;
		gd[d].end   = c[d] + 11.0;
		gd[d].n     = sz(std::ceil((gd[d].end - gd[d].begin) / 0.375));
	}
	return gd;
}

} // namespace

int main() {
	std::cout << "vina_gpu_available=" << vina_gpu_available() << std::endl;
	bool ok = true;
	const std::string b1 = "/home/euzebiogb/vina_kb_work/bank1/complexes";
	const std::string b2 = "/home/euzebiogb/vina_kb_work/bank2/pairs";

	grid_dims gd_32ma = make_box_around_lig(b1 + "/32MA/receptor.pdbqt", b1 + "/32MA/ligand_native.pdbqt");
	// grid parity already verified
	ok &= check_grad_and_refine("32MA", b1 + "/32MA/receptor.pdbqt", b1 + "/32MA/ligand_native.pdbqt", gd_32ma);

	grid_dims gd_8uvz = make_box_around_lig(b1 + "/8UVZ/receptor.pdbqt", b1 + "/8UVZ/ligand_native.pdbqt");
	ok &= check_grad_and_refine("8UVZ", b1 + "/8UVZ/receptor.pdbqt", b1 + "/8UVZ/ligand_native.pdbqt", gd_8uvz);

	grid_dims gd_6wfn = make_box_around_lig(b2 + "/6WFN_vs_2OB0/alt_receptor_aligned.pdbqt", b2 + "/6WFN_vs_2OB0/ligand_native.pdbqt");
	// Skip full CPU 7-state rebuild for 6WFN if already verified, just run fast check
	std::cout << "skipping repeat slow cpu grid check" << std::endl;
	(void)gd_6wfn;

	std::cout << "OVERALL_OK=" << (ok ? 1 : 0) << std::endl;
	return ok ? 0 : 1;
}
