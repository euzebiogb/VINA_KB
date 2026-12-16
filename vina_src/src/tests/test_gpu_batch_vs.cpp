#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include "parse_pdbqt.h"
#include "file.h"
#include "model.h"
#include "hf_scorer.h"
#include "gpu_grid.h"

int main(int argc, char** argv) {
	if(argc < 6) {
		std::cerr << "Usage: test_gpu_batch_vs <receptor.pdbqt> <ligands_dir_list.txt> <cx> <cy> <cz> [repeats=100]\n";
		return 1;
	}
	std::string rec_path = argv[1];
	std::string list_path = argv[2];
	vec ctr(std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5]));
	int repeats = (argc >= 7) ? std::stoi(argv[6]) : 100;

	std::vector<std::string> lig_paths;
	{
		std::ifstream in(list_path);
		std::string ln;
		while(std::getline(in, ln)) {
			if(!ln.empty()) lig_paths.push_back(ln);
		}
	}
	if(lig_paths.empty()) return 2;

	// Use box pocket center to initialize pocket receptor atoms
	model m0 = parse_receptor_pdbqt(path(rec_path));
	m0.append(parse_ligand_pdbqt(path(lig_paths[0])));
	vec corner1(ctr[0] - 12.0, ctr[1] - 12.0, ctr[2] - 12.0);
	vec corner2(ctr[0] + 12.0, ctr[1] + 12.0, ctr[2] + 12.0);

	hf_scorer hfs;
	hf_weights hfw;
	hfs.init(m0, corner1, corner2, hfw);

	const int n_rec = int(hfs.rec_xyz.size());
	std::vector<float> rec_xyz_f(n_rec * 3);
	std::vector<int> rec_xs_i(n_rec);
	for(int i = 0; i < n_rec; ++i) {
		rec_xyz_f[3*i + 0] = float(hfs.rec_xyz[i][0]);
		rec_xyz_f[3*i + 1] = float(hfs.rec_xyz[i][1]);
		rec_xyz_f[3*i + 2] = float(hfs.rec_xyz[i][2]);
		rec_xs_i[i] = int(hfs.rec_xs[i]);
	}

	// Build uniform-padded ligand tensor of size B_tot across Bank 3B ligands (placed near pocket center)
	struct LigPack { std::vector<float> xyz; std::vector<int> xs; model mod; hf_scorer sc; };
	std::vector< std::vector<float> > uniq_xyz;
	std::vector< std::vector<int> > uniq_xs;
	std::vector<double> cpu_ref_uniq;
	int max_n_lig = 0;

	for(const std::string& lp : lig_paths) {
		model ml = parse_receptor_pdbqt(path(rec_path));
		ml.append(parse_ligand_pdbqt(path(lp)));
		hf_scorer hsl;
		hsl.init(ml, corner1, corner2, hfw);
		vecv lx = hsl.extract_lig_heavy_xyz(ml);
		if(lx.empty()) continue;
		vec lctr(0, 0, 0);
		for(const auto& p : lx) lctr += p;
		lctr *= (1.0 / fl(lx.size()));
		for(auto& p : lx) p = p - lctr + ctr;
		max_n_lig = std::max(max_n_lig, int(lx.size()));
		std::vector<float> xv(lx.size() * 3);
		std::vector<int> xs_v(lx.size());
		for(sz j = 0; j < lx.size(); ++j) {
			xv[3*j+0] = float(lx[j][0]); xv[3*j+1] = float(lx[j][1]); xv[3*j+2] = float(lx[j][2]);
			xs_v[j] = int(hsl.lig_xs[j]);
		}
		fl e_cpu = 0.0;
		hsl.eval_vina_intermolecular(lx, e_cpu, nullptr, nullptr);
		uniq_xyz.push_back(xv);
		uniq_xs.push_back(xs_v);
		cpu_ref_uniq.push_back(e_cpu);
	}

	// Run parity check per unique ligand + benchmark fixed-slot batch on padded array (for identical atom-count GPU batch)
	const int n_uniq = int(uniq_xyz.size());
	double max_diff = 0.0;
	for(int u = 0; u < n_uniq; ++u) {
		int nl = int(uniq_xs[u].size());
		double gpu_e = 0.0;
		vina_gpu_batch_vina_score(n_rec, &rec_xyz_f[0], &rec_xs_i[0], nl, &uniq_xs[u][0], 1, &uniq_xyz[u][0], &gpu_e);
		max_diff = std::max(max_diff, std::abs(gpu_e - cpu_ref_uniq[u]));
	}

	// Throughput benchmark: batch B = n_uniq * repeats poses of fixed atom count (using template ligand 0 shifted in grid)
	const int B = n_uniq * repeats;
	const int n_lig0 = int(uniq_xs[0].size());
	std::vector<float> batch_xyz(size_t(B) * n_lig0 * 3);
	for(int b = 0; b < B; ++b) {
		float shift = float((b % 17) - 8) * 0.1f;
		for(int j = 0; j < n_lig0; ++j) {
			batch_xyz[(size_t(b) * n_lig0 + j) * 3 + 0] = uniq_xyz[0][3*j + 0] + shift;
			batch_xyz[(size_t(b) * n_lig0 + j) * 3 + 1] = uniq_xyz[0][3*j + 1];
			batch_xyz[(size_t(b) * n_lig0 + j) * 3 + 2] = uniq_xyz[0][3*j + 2];
		}
	}

	// CPU benchmark
	auto c0 = std::chrono::steady_clock::now();
	double cpu_acc = 0.0;
	vecv tmp_l(n_lig0);
	for(int b = 0; b < B; ++b) {
		for(int j = 0; j < n_lig0; ++j) {
			tmp_l[j] = vec(batch_xyz[(size_t(b)*n_lig0+j)*3], batch_xyz[(size_t(b)*n_lig0+j)*3+1], batch_xyz[(size_t(b)*n_lig0+j)*3+2]);
		}
		fl ec = 0.0;
		hfs.eval_vina_intermolecular(tmp_l, ec, nullptr, nullptr);
		cpu_acc += ec;
	}
	auto c1 = std::chrono::steady_clock::now();
	double cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

	// Warmup + GPU benchmark
	std::vector<double> gpu_out(B, 0.0);
	vina_gpu_batch_vina_score(n_rec, &rec_xyz_f[0], &rec_xs_i[0], n_lig0, &uniq_xs[0][0], std::min(64, B), &batch_xyz[0], &gpu_out[0]);
	auto g0 = std::chrono::steady_clock::now();
	vina_gpu_batch_vina_score(n_rec, &rec_xyz_f[0], &rec_xs_i[0], n_lig0, &uniq_xs[0][0], B, &batch_xyz[0], &gpu_out[0]);
	auto g1 = std::chrono::steady_clock::now();
	double gpu_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();

	double batch_max_diff = 0.0;
	for(int j = 0; j < n_lig0; ++j) tmp_l[j] = vec(batch_xyz[3*j], batch_xyz[3*j+1], batch_xyz[3*j+2]);
	fl e_chk = 0.0; hfs.eval_vina_intermolecular(tmp_l, e_chk, nullptr, nullptr);
	batch_max_diff = std::abs(gpu_out[0] - e_chk);

	std::cout << std::fixed << std::setprecision(6)
	          << "{\"n_rec\":" << n_rec
	          << ",\"n_uniq\":" << n_uniq
	          << ",\"batch_poses\":" << B
	          << ",\"max_parity_diff\":" << std::max(max_diff, batch_max_diff)
	          << ",\"cpu_ms\":" << std::setprecision(2) << cpu_ms
	          << ",\"gpu_ms\":" << gpu_ms
	          << ",\"speedup\":" << (cpu_ms / std::max(0.01, gpu_ms))
	          << ",\"gpu_poses_per_sec\":" << (double(B) / (gpu_ms / 1000.0))
	          << ",\"cpu_poses_per_sec\":" << (double(B) / (cpu_ms / 1000.0))
	          << ",\"cpu_chk_sum\":" << cpu_acc << "}" << std::endl;
	return 0;
}
