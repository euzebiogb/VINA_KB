#include "hf_scorer.h"
#include "atom_constants.h"
#include "quaternion.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <tuple>

namespace {

const fl HF_XS_RADII[17] = {
	1.9, 1.9, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7, 1.7,
	2.0, 2.1, 1.5, 1.8, 2.0, 2.2, 1.2
};

inline bool hf_is_hydrophobic(sz xs) {
	return xs == 0 || (xs >= 12 && xs <= 15);
}
inline bool hf_is_donor(sz xs) {
	return xs == 3 || xs == 5 || xs == 7 || xs == 9 || xs == 16;
}
inline bool hf_is_acceptor(sz xs) {
	return xs == 4 || xs == 5 || xs == 8 || xs == 9;
}

inline vec safe_unit(const vec& v) {
	fl n2 = sqr(v[0]) + sqr(v[1]) + sqr(v[2]);
	if(n2 < 1e-16) return vec(1.0, 0.0, 0.0);
	fl inv = 1.0 / std::sqrt(n2);
	return vec(v[0] * inv, v[1] * inv, v[2] * inv);
}

inline bool hf_is_na_res(const std::string& res) {
	return res == "DA" || res == "DT" || res == "DG" || res == "DC" ||
	       res == "A"  || res == "U"  || res == "G"  || res == "C"  ||
	       res == "DU" || res == "ADE" || res == "GUA" || res == "CYT" || res == "THY" || res == "URA";
}

inline bool hf_is_metal_res(const std::string& res, const std::string& aname) {
	if(res == "ZN" || res == "MN" || res == "MG" || res == "FE" || res == "CA" ||
	   res == "CO" || res == "NI" || res == "CU") return true;
	if(aname == "ZN" || aname == "MN" || aname == "MG" || aname == "FE") return true;
	return false;
}

sz assign_rec_xs_hf(const std::string& res, const std::string& aname) {
	if(hf_is_na_res(res)) {
		if(aname.empty()) return 1;
		char el = aname[0];
		if(el == 'P') return 11;
		if(el == 'O') {
			if(aname == "O2'" || aname == "O2*") return 9; // ribose 2'-OH donor+acceptor
			return 8; // phosphate/carbonyl/ring O_A
		}
		if(el == 'N') {
			if(aname == "N2" || aname == "N4" || aname == "N6") return 3; // exocyclic NH2 donor
			if((res == "G" || res == "DG") && aname == "N1") return 3;    // imino NH donor
			if((res == "U" || res == "T" || res == "DT") && aname == "N3") return 3; // imino NH donor
			if(aname == "N9" || (aname == "N1" && (res == "U" || res == "T" || res == "DT" || res == "C" || res == "DC"))) return 2; // glycosidic N_P
			return 4; // ring N_A acceptor (N1 A/C? N3/N7 A/G)
		}
		return 1; // sugar/base C
	}
	if(aname == "N") return (res != "PRO") ? 3 : 2;
	if(aname == "CA" || aname == "C") return 1;
	if(aname == "O") return 8;
	if(aname.empty()) return 1;
	char el = aname[0];
	if(el == 'C') {
		static const std::set<std::pair<std::string, std::string> > polar_c = {
			{"ARG", "CZ"}, {"ARG", "CD"}, {"ASN", "CG"}, {"ASP", "CG"},
			{"GLN", "CD"}, {"GLU", "CD"}, {"HIS", "CG"}, {"HIS", "CD2"}, {"HIS", "CE1"},
			{"LYS", "CE"}, {"SER", "CB"}, {"THR", "CB"}, {"TRP", "CD1"}, {"TRP", "CE2"},
			{"TYR", "CZ"}, {"CYS", "CB"}
		};
		return polar_c.count(std::make_pair(res, aname)) ? 1 : 0;
	}
	if(el == 'N') {
		if(res == "LYS" && aname == "NZ") return 3;
		if(res == "HIS") return 5;
		if(res == "ASN" || res == "GLN" || res == "ARG" || res == "TRP") return 3;
		return 2;
	}
	if(el == 'O') {
		if((res == "SER" && aname == "OG") || (res == "THR" && aname == "OG1") || (res == "TYR" && aname == "OH"))
			return 9;
		return 8;
	}
	if(el == 'S') return 10;
	return 1;
}

fl lookup_rec_charge_hf(const std::string& res, const std::string& aname) {
	if(res == "ASP" && (aname == "OD1" || aname == "OD2")) return -0.5;
	if(res == "GLU" && (aname == "OE1" || aname == "OE2")) return -0.5;
	if(aname == "OP1" || aname == "OP2" || aname == "O1P" || aname == "O2P") return -0.5;
	if(res == "ARG" && (aname == "NH1" || aname == "NH2")) return 0.5;
	if(res == "ARG" && aname == "NE") return 0.3;
	if(res == "LYS" && aname == "NZ") return 1.0;
	return 0.0;
}

std::string lookup_rec_parent_hf(const std::string& aname) {
	static const std::map<std::string, std::string> pmap = {
		{"N", "CA"}, {"O", "C"},
		{"OG", "CB"}, {"OG1", "CB"}, {"OH", "CZ"},
		{"OD1", "CG"}, {"OD2", "CG"}, {"ND2", "CG"},
		{"OE1", "CD"}, {"OE2", "CD"}, {"NE2", "CD"},
		{"ND1", "CG"}, {"NE1", "CD1"}, {"NZ", "CE"},
		{"NE", "CD"}, {"NH1", "CZ"}, {"NH2", "CZ"},
		{"SG", "CB"}, {"SD", "CG"}
	};
	auto it = pmap.find(aname);
	return (it != pmap.end()) ? it->second : "";
}

// 3x3 symmetric Jacobi eigensolver -> eigenvector of smallest eigenvalue (plane normal)
vec fit_plane_normal_3x3(const vecv& pts, vec& center_out) {
	center_out = vec(0, 0, 0);
	if(pts.empty()) return vec(0, 0, 1);
	for(sz i = 0; i < pts.size(); ++i) center_out += pts[i];
	center_out *= (1.0 / fl(pts.size()));

	fl A[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
	fl V[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
	for(sz k = 0; k < pts.size(); ++k) {
		vec d = pts[k] - center_out;
		for(int i = 0; i < 3; ++i)
			for(int j = 0; j < 3; ++j)
				A[i][j] += d[i] * d[j];
	}
	for(int iter = 0; iter < 30; ++iter) {
		int p = 0, q = 1;
		fl mx = std::abs(A[0][1]);
		if(std::abs(A[0][2]) > mx) { mx = std::abs(A[0][2]); p = 0; q = 2; }
		if(std::abs(A[1][2]) > mx) { mx = std::abs(A[1][2]); p = 1; q = 2; }
		if(mx < 1e-12) break;
		fl app = A[p][p], aqq = A[q][q], apq = A[p][q];
		fl phi = 0.5 * std::atan2(2.0 * apq, aqq - app);
		fl c = std::cos(phi), s = std::sin(phi);
		A[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
		A[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
		A[p][q] = A[q][p] = 0.0;
		for(int r = 0; r < 3; ++r) {
			if(r == p || r == q) continue;
			fl arp = A[r][p], arq = A[r][q];
			A[r][p] = A[p][r] = c * arp - s * arq;
			A[r][q] = A[q][r] = s * arp + c * arq;
		}
		for(int r = 0; r < 3; ++r) {
			fl vrp = V[r][p], vrq = V[r][q];
			V[r][p] = c * vrp - s * vrq;
			V[r][q] = s * vrp + c * vrq;
		}
	}
	int min_col = 0;
	if(A[1][1] < A[min_col][min_col]) min_col = 1;
	if(A[2][2] < A[min_col][min_col]) min_col = 2;
	return safe_unit(vec(V[0][min_col], V[1][min_col], V[2][min_col]));
}

// Householder tridiagonalization + implicit QL for NxN real symmetric matrix (double precision)
void symmetric_eigh(int n, std::vector<double>& z, std::vector<double>& d) {
	// z is n x n row-major input matrix, overwritten with eigenvectors (columns are eigenvectors)
	std::vector<double> e(n, 0.0);
	d.assign(n, 0.0);
	for(int i = n - 1; i >= 1; --i) {
		int l = i - 1;
		double h = 0.0, scale = 0.0;
		if(l > 0) {
			for(int k = 0; k <= l; ++k) scale += std::abs(z[i * n + k]);
			if(scale == 0.0) {
				e[i] = z[i * n + l];
			} else {
				for(int k = 0; k <= l; ++k) {
					z[i * n + k] /= scale;
					h += z[i * n + k] * z[i * n + k];
				}
				double f = z[i * n + l];
				double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
				e[i] = scale * g;
				h -= f * g;
				z[i * n + l] = f - g;
				f = 0.0;
				for(int j = 0; j <= l; ++j) {
					z[j * n + i] = z[i * n + j] / h;
					double gj = 0.0;
					for(int k = 0; k <= j; ++k) gj += z[j * n + k] * z[i * n + k];
					for(int k = j + 1; k <= l; ++k) gj += z[k * n + j] * z[i * n + k];
					e[j] = gj / h;
					f += e[j] * z[i * n + j];
				}
				double hh = f / (h + h);
				for(int j = 0; j <= l; ++j) {
					double f2 = z[i * n + j];
					double g2 = e[j] - hh * f2;
					e[j] = g2;
					for(int k = 0; k <= j; ++k)
						z[j * n + k] -= (f2 * e[k] + g2 * z[i * n + k]);
				}
			}
		} else {
			e[i] = z[i * n + l];
		}
		d[i] = h;
	}
	d[0] = 0.0;
	e[0] = 0.0;
	for(int i = 0; i < n; ++i) {
		int l = i - 1;
		if(d[i] != 0.0) {
			for(int j = 0; j <= l; ++j) {
				double g = 0.0;
				for(int k = 0; k <= l; ++k) g += z[i * n + k] * z[k * n + j];
				for(int k = 0; k <= l; ++k) z[k * n + j] -= g * z[k * n + i];
			}
		}
		d[i] = z[i * n + i];
		z[i * n + i] = 1.0;
		for(int j = 0; j <= l; ++j) z[j * n + i] = z[i * n + j] = 0.0;
	}

	// tqli
	for(int i = 1; i < n; ++i) e[i - 1] = e[i];
	e[n - 1] = 0.0;
	for(int l = 0; l < n; ++l) {
		int iter = 0;
		int m = l;
		do {
			for(m = l; m < n - 1; ++m) {
				double dd = std::abs(d[m]) + std::abs(d[m + 1]);
				if(std::abs(e[m]) + dd == dd) break;
			}
			if(m != l) {
				if(++iter > 60) break;
				double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
				double r = std::hypot(g, 1.0);
				g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
				double s = 1.0, c = 1.0, p = 0.0;
				int i;
				for(i = m - 1; i >= l; --i) {
					double f = s * e[i];
					double b = c * e[i];
					r = std::hypot(f, g);
					e[i + 1] = r;
					if(r == 0.0) {
						d[i + 1] -= p;
						e[m] = 0.0;
						break;
					}
					s = f / r;
					c = g / r;
					g = d[i + 1] - p;
					r = (d[i] - g) * s + 2.0 * c * b;
					p = s * r;
					d[i + 1] = g + p;
					g = c * r - b;
					for(int k = 0; k < n; ++k) {
						double fz = z[k * n + i + 1];
						z[k * n + i + 1] = s * z[k * n + i] + c * fz;
						z[k * n + i] = c * z[k * n + i] - s * fz;
					}
				}
				if(r == 0.0 && i >= l) continue;
				d[l] -= p;
				e[l] = g;
				e[m] = 0.0;
			}
		} while(m != l);
	}
}

fl sinkhorn_log_distance(const std::vector<fl>& C, int M, int N, const std::vector<fl>& a, const std::vector<fl>& b, fl reg = 1.6, int n_iter = 15) {
	if(M <= 0 || N <= 0) return 0.0;
	std::vector<fl> log_a(M), log_b(N), K(M * N);
	for(int i = 0; i < M; ++i) log_a[i] = std::log((std::max)(a[i], fl(1e-12)));
	for(int j = 0; j < N; ++j) log_b[j] = std::log((std::max)(b[j], fl(1e-12)));
	for(int idx = 0; idx < M * N; ++idx) K[idx] = -C[idx] / reg;

	std::vector<fl> u(M, 0.0), v(N, 0.0);
	for(int it = 0; it < n_iter; ++it) {
		for(int i = 0; i < M; ++i) {
			fl mx = -1e30;
			for(int j = 0; j < N; ++j) mx = (std::max)(mx, K[i * N + j] + v[j]);
			fl s = 0.0;
			for(int j = 0; j < N; ++j) s += std::exp((K[i * N + j] + v[j]) - mx);
			u[i] = log_a[i] - (mx + std::log(s));
		}
		for(int j = 0; j < N; ++j) {
			fl mx = -1e30;
			for(int i = 0; i < M; ++i) mx = (std::max)(mx, K[i * N + j] + u[i]);
			fl s = 0.0;
			for(int i = 0; i < M; ++i) s += std::exp((K[i * N + j] + u[i]) - mx);
			v[j] = log_b[j] - (mx + std::log(s));
		}
	}
	fl tot = 0.0;
	for(int i = 0; i < M; ++i)
		for(int j = 0; j < N; ++j)
			tot += std::exp(K[i * N + j] + u[i] + v[j]) * C[i * N + j];
	return tot;
}

void rodrigues_R_and_dR(const fl w[3], fl R[3][3], fl dR[3][3][3]) {
	fl th2 = w[0]*w[0] + w[1]*w[1] + w[2]*w[2];
	fl th = std::sqrt(th2);
	fl K[3][3] = {
		{0.0, -w[2], w[1]},
		{w[2], 0.0, -w[0]},
		{-w[1], w[0], 0.0}
	};
	fl K2[3][3] = {{0}};
	for(int i = 0; i < 3; ++i)
		for(int j = 0; j < 3; ++j)
			for(int k = 0; k < 3; ++k)
				K2[i][j] += K[i][k] * K[k][j];

	static const fl dKs[3][3][3] = {
		{{0, 0, 0}, {0, 0, -1}, {0, 1, 0}},
		{{0, 0, 1}, {0, 0, 0}, {-1, 0, 0}},
		{{0, -1, 0}, {1, 0, 0}, {0, 0, 0}}
	};

	fl a, b;
	if(th < 1e-4) {
		a = 1.0 - th2 / 6.0;
		b = 0.5 - th2 / 24.0;
		for(int i = 0; i < 3; ++i)
			for(int j = 0; j < 3; ++j)
				R[i][j] = ((i == j) ? 1.0 : 0.0) + a * K[i][j] + b * K2[i][j];
		for(int m = 0; m < 3; ++m) {
			fl da = -w[m] / 3.0;
			fl db = -w[m] / 12.0;
			for(int i = 0; i < 3; ++i) {
				for(int j = 0; j < 3; ++j) {
					fl dK2ij = 0.0;
					for(int k = 0; k < 3; ++k)
						dK2ij += dKs[m][i][k] * K[k][j] + K[i][k] * dKs[m][k][j];
					dR[m][i][j] = a * dKs[m][i][j] + da * K[i][j] + b * dK2ij + db * K2[i][j];
				}
			}
		}
	} else {
		fl s = std::sin(th), c = std::cos(th);
		a = s / th;
		b = (1.0 - c) / th2;
		fl da_dth = (th * c - s) / th2;
		fl db_dth = (th * s - 2.0 * (1.0 - c)) / (th2 * th);
		for(int i = 0; i < 3; ++i)
			for(int j = 0; j < 3; ++j)
				R[i][j] = ((i == j) ? 1.0 : 0.0) + a * K[i][j] + b * K2[i][j];
		for(int m = 0; m < 3; ++m) {
			fl dth = w[m] / th;
			for(int i = 0; i < 3; ++i) {
				for(int j = 0; j < 3; ++j) {
					fl dK2ij = 0.0;
					for(int k = 0; k < 3; ++k)
						dK2ij += dKs[m][i][k] * K[k][j] + K[i][k] * dKs[m][k][j];
					dR[m][i][j] = a * dKs[m][i][j] + (da_dth * dth) * K[i][j] + b * dK2ij + (db_dth * dth) * K2[i][j];
				}
			}
		}
	}
}

bool solve_linear_system(int n, std::vector<double>& A, std::vector<double>& b) {
	// Gaussian elimination with partial pivoting, n <= 32
	for(int col = 0; col < n; ++col) {
		int piv = col;
		double best = std::abs(A[col * n + col]);
		for(int r = col + 1; r < n; ++r) {
			double v = std::abs(A[r * n + col]);
			if(v > best) { best = v; piv = r; }
		}
		if(best < 1e-12) return false;
		if(piv != col) {
			for(int c = col; c < n; ++c) std::swap(A[col * n + c], A[piv * n + c]);
			std::swap(b[col], b[piv]);
		}
		double inv = 1.0 / A[col * n + col];
		for(int r = col + 1; r < n; ++r) {
			double f = A[r * n + col] * inv;
			if(f == 0.0) continue;
			for(int c = col; c < n; ++c) A[r * n + c] -= f * A[col * n + c];
			b[r] -= f * b[col];
		}
	}
	for(int r = n - 1; r >= 0; --r) {
		double s = b[r];
		for(int c = r + 1; c < n; ++c) s -= A[r * n + c] * b[c];
		b[r] = s / A[r * n + r];
	}
	return true;
}

void fit_rbf_model(int d, const std::vector< std::vector<fl> >& Z, const std::vector<fl>& errs, std::vector<fl>& c_out, std::vector<fl>& p_out) {
	int m = int(Z.size());
	int N = m + d + 1;
	std::vector<double> M(N * N, 0.0), rhs(N, 0.0);
	for(int i = 0; i < m; ++i) {
		M[i * N + i] = 1e-6;
		for(int j = i + 1; j < m; ++j) {
			double s = 0.0;
			for(int k = 0; k < d; ++k) {
				double dz = double(Z[i][k] - Z[j][k]);
				s += dz * dz;
			}
			double r = std::sqrt(s);
			double r3 = r * r * r;
			M[i * N + j] = M[j * N + i] = r3;
		}
		M[i * N + m] = M[m * N + i] = 1.0;
		for(int k = 0; k < d; ++k)
			M[i * N + (m + 1 + k)] = M[(m + 1 + k) * N + i] = double(Z[i][k]);
		rhs[i] = double(errs[i]);
	}
	c_out.assign(m, 0.0);
	p_out.assign(d + 1, 0.0);
	if(solve_linear_system(N, M, rhs)) {
		for(int i = 0; i < m; ++i) c_out[i] = fl(rhs[i]);
		for(int k = 0; k <= d; ++k) p_out[k] = fl(rhs[m + k]);
	}
}

void eval_rbf_and_grad(int d, const std::vector< std::vector<fl> >& Z, const std::vector<fl>& c, const std::vector<fl>& p, const std::vector<fl>& z, fl& val_out, std::vector<fl>& grad_out) {
	val_out = p[0];
	grad_out.assign(d, 0.0);
	for(int k = 0; k < d; ++k) {
		val_out += p[1 + k] * z[k];
		grad_out[k] = p[1 + k];
	}
	for(size_t i = 0; i < Z.size(); ++i) {
		fl r2 = 0.0;
		for(int k = 0; k < d; ++k) {
			fl dz = z[k] - Z[i][k];
			r2 += dz * dz;
		}
		fl r = std::sqrt(r2);
		val_out += c[i] * r * r * r;
		fl mult = 3.0 * c[i] * r;
		for(int k = 0; k < d; ++k) grad_out[k] += mult * (z[k] - Z[i][k]);
	}
}

} // namespace

void hf_scorer::find_aromatic_rings_56(const model& m, const std::vector<sz>& heavy_to_model, const std::vector<int>& model_to_heavy, std::vector< std::vector<sz> >& rings_out) {
	rings_out.clear();
	sz nh = heavy_to_model.size();
	std::vector< std::vector<sz> > adj(nh);
	for(sz h = 0; h < nh; ++h) {
		sz mi = heavy_to_model[h];
		const atom& a = m.atoms[mi];
		for(sz b = 0; b < a.bonds.size(); ++b) {
			const atom_index& ai = a.bonds[b].connected_atom_index;
			if(!ai.in_grid && ai.i < model_to_heavy.size()) {
				int hn = model_to_heavy[ai.i];
				if(hn >= 0) adj[h].push_back(sz(hn));
			}
		}
	}

	std::set< std::vector<sz> > seen_cycles;
	auto try_add_cycle = [&](const std::vector<sz>& cyc) {
		std::vector<sz> sorted_cyc = cyc;
		std::sort(sorted_cyc.begin(), sorted_cyc.end());
		if(seen_cycles.count(sorted_cyc)) return;
		// Verify aromaticity: count AD_TYPE_A atoms and check ring planarity on initial coords
		int ad_a_cnt = 0;
		bool has_sp3_c = false;
		vecv pts;
		for(sz h : cyc) {
			const atom& a = m.atoms[heavy_to_model[h]];
			if(a.ad == AD_TYPE_A) ++ad_a_cnt;
			if(a.el == EL_TYPE_C && a.ad != AD_TYPE_A && adj[h].size() >= 3) {
				// Could be sp2 C=O or fused sp2 C, or sp3 CH; planarity check below settles it
			}
			pts.push_back(m.coords[heavy_to_model[h]]);
		}
		if(ad_a_cnt == int(cyc.size())) {
			seen_cycles.insert(sorted_cyc);
			rings_out.push_back(cyc);
			return;
		}
		if(ad_a_cnt >= 1 || (cyc.size() <= 6)) {
			vec ctr(0,0,0);
			vec norm = fit_plane_normal_3x3(pts, ctr);
			fl max_dev = 0.0;
			for(sz i = 0; i < pts.size(); ++i) {
				vec d = pts[i] - ctr;
				max_dev = (std::max)(max_dev, std::abs(d[0]*norm[0] + d[1]*norm[1] + d[2]*norm[2]));
			}
			// Check for heteroatoms/aromatic atoms and no saturated tetrahedral CH2 (C with <=2 heavy neighbors, non-AD_A, 2 H-or-bond gaps)
			bool all_sp2_like = (max_dev < 0.08);
			if(all_sp2_like && !has_sp3_c && (ad_a_cnt >= 2 || cyc.size() == 5)) {
				// Reject cyclopropyl / non-aromatic lactones unless N/S/AD_A conjugated
				int het_or_ada = ad_a_cnt;
				for(sz h : cyc) {
					sz el = m.atoms[heavy_to_model[h]].el;
					if(el == EL_TYPE_N || el == EL_TYPE_O || el == EL_TYPE_S) ++het_or_ada;
				}
				if(het_or_ada >= 2) {
					seen_cycles.insert(sorted_cyc);
					rings_out.push_back(cyc);
				}
			}
		}
	};

	// Enumerate 5- and 6-membered simple cycles starting from lowest-index node s
	for(sz s = 0; s < nh; ++s) {
		std::vector<sz> path;
		path.push_back(s);
		std::vector<bool> in_path(nh, false);
		in_path[s] = true;
		auto dfs = [&](auto& self, sz u, int depth) -> void {
			for(sz v : adj[u]) {
				if(v == s && (depth == 5 || depth == 6)) {
					try_add_cycle(path);
					continue;
				}
				if(depth < 6 && v > s && !in_path[v]) {
					in_path[v] = true;
					path.push_back(v);
					self(self, v, depth + 1);
					path.pop_back();
					in_path[v] = false;
				}
			}
		};
		dfs(dfs, s, 1);
	}
}

bool hf_weights::load_from_file(const std::string& path) {
	std::ifstream in(path.c_str());
	if(!in) return false;
	std::string k;
	fl v;
	while(in >> k >> v) {
		if(k == "e_hb_dir") w_hb_dir = v;
		else if(k == "e_weak_hb") w_weak_hb = v;
		else if(k == "e_pi_stack") w_pi_stack = v;
		else if(k == "e_cation_pi") w_cation_pi = v;
		else if(k == "e_halogen") w_halogen = v;
		else if(k == "e_salt_bridge") w_salt_bridge = v;
		else if(k == "e_buried_polar") w_buried_polar = v;
		else if(k == "e_sinkhorn") w_sinkhorn = v;
		else if(k == "e_lrt_if") w_lrt_if = v;
		else if(k == "e_metal_coord") w_metal_coord = v;
	}
	return true;
}

void hf_scorer::init(const model& m, const vec& corner1, const vec& corner2, const hf_weights& w) {
	weights = w;
	rec_xyz.clear(); rec_xs.clear(); rec_charges.clear(); rec_metals.clear();
	rec_parent_dir.clear(); rec_has_parent.clear();
	ring_centers.clear(); ring_normals.clear(); ring_is_amide.clear();
	hotspot_xyz.clear(); hotspot_types.clear(); hotspot_weights.clear();
	ca_xyz.clear(); atom_to_ca.clear(); anm_cov.clear();
	anm_eigvals.clear(); anm_eigvecs.clear(); rec_is_sc.clear();

	vec center = 0.5 * (corner1 + corner2);
	vec box_half = 0.5 * (corner2 - corner1);
	vec half9(box_half[0] + 9.0, box_half[1] + 9.0, box_half[2] + 9.0);
	vec half12(box_half[0] + 12.0, box_half[1] + 12.0, box_half[2] + 12.0);

	typedef std::tuple<char, int, std::string> res_key;
	std::map<res_key, std::map<std::string, vec> > residues;
	std::vector<sz> rec_grid_indices;

	for(sz i = 0; i < m.grid_atoms.size(); ++i) {
		const atom& a = m.grid_atoms[i];
		if(a.el == EL_TYPE_H) continue;
		std::string rname(a.res_name);
		std::string aname(a.atom_name);
		residues[std::make_tuple(a.chain_id, a.res_seq, rname)][aname] = a.coords;
		if(std::abs(a.coords[0] - center[0]) <= half9[0] &&
		   std::abs(a.coords[1] - center[1]) <= half9[1] &&
		   std::abs(a.coords[2] - center[2]) <= half9[2]) {
			rec_grid_indices.push_back(i);
		}
	}

	for(sz idx = 0; idx < rec_grid_indices.size(); ++idx) {
		const atom& a = m.grid_atoms[rec_grid_indices[idx]];
		std::string rname(a.res_name);
		std::string aname(a.atom_name);
		rec_xyz.push_back(a.coords);
		bool is_met = (a.xs == XS_TYPE_Met_D || a.el == EL_TYPE_Met || hf_is_metal_res(rname, aname));
		sz xs = is_met ? XS_TYPE_Met_D : assign_rec_xs_hf(rname, aname);
		rec_xs.push_back(xs);
		rec_charges.push_back(lookup_rec_charge_hf(rname, aname));
		bool is_bb = (aname == "N" || aname == "CA" || aname == "C" || aname == "O" || aname == "OXT" || is_met);
		rec_is_sc.push_back(is_bb ? 0 : 1);
		if(is_met) {
			metal_info mi;
			mi.rec_idx = rec_xyz.size() - 1;
			mi.pos = a.coords;
			rec_metals.push_back(mi);
		}

		std::string pname = lookup_rec_parent_hf(aname);
		bool hp = false;
		vec pdir(1.0, 0.0, 0.0);
		if(!pname.empty()) {
			const auto& rmap = residues[std::make_tuple(a.chain_id, a.res_seq, rname)];
			auto it = rmap.find(pname);
			if(it != rmap.end()) {
				pdir = safe_unit(a.coords - it->second);
				hp = true;
			}
		}
		rec_parent_dir.push_back(pdir);
		rec_has_parent.push_back(hp);
	}

	// Precompute receptor donor coordination vectors around each catalytic metal
	for(sz mi = 0; mi < rec_metals.size(); ++mi) {
		for(sz i = 0; i < rec_xyz.size(); ++i) {
			if(i == rec_metals[mi].rec_idx || rec_xs[i] == XS_TYPE_Met_D) continue;
			sz xi = rec_xs[i];
			if(xi == 2 || xi == 3 || xi == 4 || xi == 5 || xi == 7 || xi == 8 || xi == 9 || xi == 10) {
				vec dv = rec_xyz[i] - rec_metals[mi].pos;
				fl d2 = vec_distance_sqr(rec_xyz[i], rec_metals[mi].pos);
				if(d2 > 1.96 && d2 <= 7.0225) { // 1.40 .. 2.65 A
					rec_metals[mi].donor_dirs.push_back(safe_unit(dv));
				}
			}
		}
	}

	static const std::map<std::string, std::vector<std::string> > arom_map = {
		{"PHE", {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}},
		{"TYR", {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}},
		{"TRP", {"CG", "CD1", "NE1", "CE2", "CD2", "CE3", "CZ2", "CZ3", "CH2"}},
		{"HIS", {"CG", "ND1", "CD2", "CE1", "NE2"}},
		// Nucleic acid purines and pyrimidines (DNA/RNA)
		{"DA",  {"N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"}},
		{"A",   {"N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"}},
		{"DG",  {"N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"}},
		{"G",   {"N1", "C2", "N3", "C4", "C5", "C6", "N7", "C8", "N9"}},
		{"DC",  {"N1", "C2", "N3", "C4", "C5", "C6"}},
		{"C",   {"N1", "C2", "N3", "C4", "C5", "C6"}},
		{"DT",  {"N1", "C2", "N3", "C4", "C5", "C6"}},
		{"T",   {"N1", "C2", "N3", "C4", "C5", "C6"}},
		{"U",   {"N1", "C2", "N3", "C4", "C5", "C6"}},
		{"DU",  {"N1", "C2", "N3", "C4", "C5", "C6"}}
	};

	std::vector< std::pair<fl, vec> > ca_candidates;
	for(auto it = residues.begin(); it != residues.end(); ++it) {
		const std::string& rname = std::get<2>(it->first);
		const auto& rmap = it->second;
		auto ca_it = rmap.find("CA");
		if(ca_it == rmap.end()) ca_it = rmap.find("C4'");
		if(ca_it == rmap.end()) ca_it = rmap.find("C4*");
		if(ca_it == rmap.end()) ca_it = rmap.find("P");
		if(ca_it != rmap.end()) {
			const vec& cax = ca_it->second;
			if(std::abs(cax[0] - center[0]) <= half12[0] &&
			   std::abs(cax[1] - center[1]) <= half12[1] &&
			   std::abs(cax[2] - center[2]) <= half12[2]) {
				fl d = std::sqrt(vec_distance_sqr(cax, center));
				ca_candidates.push_back(std::make_pair(d, cax));
			}
		}
		auto am_it = arom_map.find(rname);
		if(am_it != arom_map.end()) {
			vecv pts;
			for(const std::string& an : am_it->second) {
				auto f = rmap.find(an);
				if(f != rmap.end()) pts.push_back(f->second);
			}
			if(pts.size() >= 5) {
				vec ctr;
				vec norm = fit_plane_normal_3x3(pts, ctr);
				if(std::abs(ctr[0] - center[0]) <= half9[0] &&
				   std::abs(ctr[1] - center[1]) <= half9[1] &&
				   std::abs(ctr[2] - center[2]) <= half9[2]) {
					ring_centers.push_back(ctr);
					ring_normals.push_back(norm);
					ring_is_amide.push_back(false);
				}
			}
		}
		if(rmap.count("CA") && rmap.count("C") && rmap.count("O")) {
			vecv pts = {rmap.at("CA"), rmap.at("C"), rmap.at("O")};
			vec ctr;
			vec norm = fit_plane_normal_3x3(pts, ctr);
			if(std::abs(ctr[0] - center[0]) <= half9[0] &&
			   std::abs(ctr[1] - center[1]) <= half9[1] &&
			   std::abs(ctr[2] - center[2]) <= half9[2]) {
				ring_centers.push_back(ctr);
				ring_normals.push_back(norm);
				ring_is_amide.push_back(true);
			}
		}
	}

	auto in_tight_box = [&](const vec& p) -> bool {
		return std::abs(p[0] - center[0]) <= box_half[0] &&
		       std::abs(p[1] - center[1]) <= box_half[1] &&
		       std::abs(p[2] - center[2]) <= box_half[2];
	};
	for(sz i = 0; i < rec_xyz.size(); ++i) {
		if(std::abs(rec_xyz[i][0] - center[0]) > box_half[0] + 4.0 ||
		   std::abs(rec_xyz[i][1] - center[1]) > box_half[1] + 4.0 ||
		   std::abs(rec_xyz[i][2] - center[2]) > box_half[2] + 4.0) continue;
		sz xi = rec_xs[i];
		if(hf_is_donor(xi) && rec_has_parent[i]) {
			vec proj = rec_xyz[i] + 2.85 * rec_parent_dir[i];
			if(in_tight_box(proj)) { hotspot_xyz.push_back(proj); hotspot_types.push_back(1); }
		}
		if(hf_is_acceptor(xi) && rec_has_parent[i]) {
			vec proj = rec_xyz[i] + 2.85 * rec_parent_dir[i];
			if(in_tight_box(proj)) { hotspot_xyz.push_back(proj); hotspot_types.push_back(0); }
		}
		if(hf_is_hydrophobic(xi)) {
			vec proj = rec_xyz[i] + 3.6 * safe_unit(center - rec_xyz[i]);
			if(in_tight_box(proj)) { hotspot_xyz.push_back(proj); hotspot_types.push_back(3); }
		}
	}
	for(sz j = 0; j < ring_centers.size(); ++j) {
		if(ring_is_amide[j]) continue;
		for(int sgn = -1; sgn <= 1; sgn += 2) {
			vec proj = ring_centers[j] + (3.7 * fl(sgn)) * ring_normals[j];
			if(in_tight_box(proj)) { hotspot_xyz.push_back(proj); hotspot_types.push_back(2); }
		}
	}
	if(hotspot_xyz.empty()) {
		hotspot_xyz.push_back(center);
		hotspot_types.push_back(3);
	}
	hotspot_weights.assign(hotspot_xyz.size(), 1.0 / fl(hotspot_xyz.size()));

	// ANM covariance matrix (closest 55 CAs)
	if(ca_candidates.size() > 55) {
		std::partial_sort(ca_candidates.begin(), ca_candidates.begin() + 55, ca_candidates.end(),
			[](const std::pair<fl, vec>& a, const std::pair<fl, vec>& b) { return a.first < b.first; });
		ca_candidates.resize(55);
	}
	for(sz i = 0; i < ca_candidates.size(); ++i) ca_xyz.push_back(ca_candidates[i].second);
	int n_ca = int(ca_xyz.size());
	if(n_ca >= 4) {
		int dim = 3 * n_ca;
		std::vector<double> H(dim * dim, 0.0);
		for(int a = 0; a < n_ca; ++a) {
			for(int b = a + 1; b < n_ca; ++b) {
				vec r = ca_xyz[a] - ca_xyz[b];
				double d2 = double(r[0])*r[0] + double(r[1])*r[1] + double(r[2])*r[2];
				if(d2 > 0.1 && d2 <= 100.0) {
					for(int p = 0; p < 3; ++p) {
						for(int q = 0; q < 3; ++q) {
							double blk = -double(r[p]) * double(r[q]) / d2;
							H[(3*a + p) * dim + (3*b + q)] = blk;
							H[(3*b + p) * dim + (3*a + q)] = blk;
							H[(3*a + p) * dim + (3*a + q)] -= blk;
							H[(3*b + p) * dim + (3*b + q)] -= blk;
						}
					}
				}
			}
		}
		std::vector<double> evals;
		symmetric_eigh(dim, H, evals);
		std::vector< std::pair<double, int> > modes;
		for(int k = 0; k < dim; ++k) {
			if(evals[k] > 1e-4) modes.push_back(std::make_pair(evals[k], k));
		}
		std::sort(modes.begin(), modes.end());
		if(modes.size() > 30) modes.resize(30);
		anm_cov.assign(dim * dim, 0.0);
		for(const auto& mk : modes) {
			double inv_l = 1.0 / mk.first;
			int col = mk.second;
			for(int r = 0; r < dim; ++r) {
				double vr = H[r * dim + col] * inv_l;
				for(int c = r; c < dim; ++c) {
					double val = vr * H[c * dim + col];
					anm_cov[r * dim + c] += val;
					if(r != c) anm_cov[c * dim + r] += val;
				}
			}
		}
		sz n_keep = std::min<sz>(3, modes.size());
		anm_eigvals.resize(n_keep);
		anm_eigvecs.resize(n_keep * size_t(dim), 0.0);
		for(sz m_idx = 0; m_idx < n_keep; ++m_idx) {
			anm_eigvals[m_idx] = fl(modes[m_idx].first);
			int col = modes[m_idx].second;
			for(int r = 0; r < dim; ++r)
				anm_eigvecs[m_idx * size_t(dim) + r] = fl(H[r * dim + col]);
		}
		atom_to_ca.resize(rec_xyz.size());
		for(sz i = 0; i < rec_xyz.size(); ++i) {
			fl best_d2 = 1e30;
			sz best_ca = 0;
			for(int a = 0; a < n_ca; ++a) {
				fl d2 = vec_distance_sqr(rec_xyz[i], ca_xyz[a]);
				if(d2 < best_d2) { best_d2 = d2; best_ca = sz(a); }
			}
			atom_to_ca[i] = best_ca;
		}
	}

	// Build ligand heavy-atom topology from movable atoms 0..m.num_movable_atoms()-1
	heavy_to_model.clear();
	std::vector<int> model_to_heavy(m.num_movable_atoms(), -1);
	for(sz i = 0; i < m.num_movable_atoms(); ++i) {
		if(m.atoms[i].el != EL_TYPE_H) {
			model_to_heavy[i] = int(heavy_to_model.size());
			heavy_to_model.push_back(i);
		}
	}
	n_lig_heavy = heavy_to_model.size();
	lig_xs.resize(n_lig_heavy);
	lig_charges.assign(n_lig_heavy, 0.0);
	lig_parent_idx.assign(n_lig_heavy, -1);
	lig_is_polar_no.assign(n_lig_heavy, false);
	lig_pharma_types.assign(n_lig_heavy, -1);
	lig_halogens.clear();

	find_aromatic_rings_56(m, heavy_to_model, model_to_heavy, lig_aromatic_rings);
	std::vector<bool> in_arom_ring(n_lig_heavy, false);
	for(const auto& ring : lig_aromatic_rings)
		for(sz h : ring) in_arom_ring[h] = true;

	for(sz h = 0; h < n_lig_heavy; ++h) {
		sz mi = heavy_to_model[h];
		const atom& a = m.atoms[mi];
		// Map Vina AD/XS -> XS matching _assign_rdkit_xs conventions
		lig_xs[h] = a.xs;
		if(a.el == EL_TYPE_N || a.el == EL_TYPE_O) lig_is_polar_no[h] = true;

		std::vector<sz> heavy_nbrs;
		int polar_h_nbrs = 0;
		for(sz b = 0; b < a.bonds.size(); ++b) {
			const atom_index& ai = a.bonds[b].connected_atom_index;
			if(!ai.in_grid && ai.i < model_to_heavy.size()) {
				int hn = model_to_heavy[ai.i];
				if(hn >= 0) heavy_nbrs.push_back(sz(hn));
				else ++polar_h_nbrs;
			}
		}
		if(!heavy_nbrs.empty()) lig_parent_idx[h] = int(heavy_nbrs[0]);

		// Halogens (Cl/Br/I) attached to C
		if((a.el == EL_TYPE_Cl || a.el == EL_TYPE_Br || a.el == EL_TYPE_I) && !heavy_nbrs.empty()) {
			sz c_h = heavy_nbrs[0];
			if(m.atoms[heavy_to_model[c_h]].el == EL_TYPE_C) {
				fl rhal = (a.el == EL_TYPE_Cl) ? 1.75 : ((a.el == EL_TYPE_Br) ? 1.85 : 1.98);
				lig_halogens.push_back({h, c_h, rhal});
			}
		}

		// Ionizable carboxylate oxygen: deg-1 O bonded to C that has two deg-1 O neighbors
		if(a.el == EL_TYPE_O && heavy_nbrs.size() == 1) {
			sz c_h = heavy_nbrs[0];
			sz c_mi = heavy_to_model[c_h];
			if(m.atoms[c_mi].el == EL_TYPE_C) {
				int deg1_o = 0;
				for(sz cb = 0; cb < m.atoms[c_mi].bonds.size(); ++cb) {
					const atom_index& ai2 = m.atoms[c_mi].bonds[cb].connected_atom_index;
					if(!ai2.in_grid && ai2.i < m.atoms.size() && m.atoms[ai2.i].el == EL_TYPE_O) {
						int o_hdeg = 0;
						for(sz ob = 0; ob < m.atoms[ai2.i].bonds.size(); ++ob) {
							const atom_index& oai = m.atoms[ai2.i].bonds[ob].connected_atom_index;
							if(!oai.in_grid && oai.i < m.atoms.size() && m.atoms[oai.i].el != EL_TYPE_H) ++o_hdeg;
						}
						if(o_hdeg == 1) ++deg1_o;
					}
				}
				if(deg1_o == 2) lig_charges[h] = -0.5;
			}
		}

		// Basic aliphatic amine (sp3 N, non-aromatic, all heavy neighbors are C without O/S/N neighbors)
		if(a.el == EL_TYPE_N && !in_arom_ring[h] && a.ad != AD_TYPE_A && !heavy_nbrs.empty() && heavy_nbrs.size() <= 3) {
			bool has_ewg = false;
			for(sz ch : heavy_nbrs) {
				sz c_mi = heavy_to_model[ch];
				if(m.atoms[c_mi].el != EL_TYPE_C || m.atoms[c_mi].ad == AD_TYPE_A) { has_ewg = true; break; }
				for(sz cb = 0; cb < m.atoms[c_mi].bonds.size(); ++cb) {
					const atom_index& cai = m.atoms[c_mi].bonds[cb].connected_atom_index;
					if(!cai.in_grid && cai.i != mi && cai.i < m.atoms.size()) {
						sz nel = m.atoms[cai.i].el;
						if(nel == EL_TYPE_O || nel == EL_TYPE_S || nel == EL_TYPE_N || nel == EL_TYPE_P) {
							has_ewg = true;
							break;
						}
					}
				}
				if(has_ewg) break;
			}
			if(!has_ewg) lig_charges[h] = 0.6;
		}
		if(a.el == EL_TYPE_N && heavy_nbrs.size() == 4) lig_charges[h] = 1.0;

		if(hf_is_donor(lig_xs[h])) lig_pharma_types[h] = 0;
		else if(hf_is_acceptor(lig_xs[h])) lig_pharma_types[h] = 1;
		else if(in_arom_ring[h]) lig_pharma_types[h] = 2;
		else if(hf_is_hydrophobic(lig_xs[h])) lig_pharma_types[h] = 3;
	}
	initialized = true;
}

vecv hf_scorer::extract_lig_heavy_xyz(const model& m) const {
	vecv out;
	out.reserve(n_lig_heavy);
	for(sz h = 0; h < n_lig_heavy; ++h)
		out.push_back(m.coords[heavy_to_model[h]]);
	return out;
}

void hf_scorer::eval_vina_intermolecular(const vecv& lig_xyz, fl& e_out, vecv* f_rec_out, vecv* g_lig_out) const {
	eval_vina_on_rec(rec_xyz, lig_xyz, e_out, f_rec_out, g_lig_out);
}

void hf_scorer::eval_vina_on_rec(const vecv& custom_rec_xyz, const vecv& lig_xyz, fl& e_out, vecv* f_rec_out, vecv* g_lig_out) const {
	e_out = 0.0;
	if(f_rec_out) f_rec_out->assign(custom_rec_xyz.size(), vec(0, 0, 0));
	if(g_lig_out) g_lig_out->assign(n_lig_heavy, vec(0, 0, 0));

	for(sz i = 0; i < custom_rec_xyz.size(); ++i) {
		sz t1 = rec_xs[i];
		fl r1 = HF_XS_RADII[t1];
		bool hyd1 = hf_is_hydrophobic(t1);
		bool don1 = hf_is_donor(t1);
		bool acc1 = hf_is_acceptor(t1);
		const vec& ri = custom_rec_xyz[i];

		for(sz j = 0; j < n_lig_heavy; ++j) {
			vec dvec = lig_xyz[j] - ri;
			fl r2 = sqr(dvec[0]) + sqr(dvec[1]) + sqr(dvec[2]);
			if(r2 <= 0.01 || r2 >= 64.0) continue;
			fl rij = std::sqrt(r2);
			sz t2 = lig_xs[j];
			fl d0 = r1 + HF_XS_RADII[t2];
			fl d = rij - d0;

			fl g1 = std::exp(-sqr(d * 2.0));
			fl dg1 = g1 * (-8.0 * d);
			fl d3 = d - 3.0;
			fl g2 = std::exp(-sqr(d3 * 0.5));
			fl dg2 = g2 * (-0.5 * d3);

			fl rep = (d < 0.0) ? (d * d) : 0.0;
			fl drep = (d < 0.0) ? (2.0 * d) : 0.0;

			bool is_hyd = hyd1 && hf_is_hydrophobic(t2);
			fl hyd = 0.0, dhyd = 0.0;
			if(is_hyd) {
				if(d <= 0.5) hyd = 1.0;
				else if(d < 1.5) { hyd = 1.5 - d; dhyd = -1.0; }
			}
			bool is_hb = (don1 && hf_is_acceptor(t2)) || (acc1 && hf_is_donor(t2));
			fl hb = 0.0, dhb = 0.0;
			if(is_hb) {
				if(d <= -0.7) hb = 1.0;
				else if(d < 0.0) { hb = -d / 0.7; dhb = -1.0 / 0.7; }
			}

			e_out += -0.035579 * g1 - 0.005156 * g2 + 0.840245 * rep - 0.035069 * hyd - 0.587439 * hb;
			if(f_rec_out || g_lig_out) {
				fl de = -0.035579 * dg1 - 0.005156 * dg2 + 0.840245 * drep - 0.035069 * dhyd - 0.587439 * dhb;
				vec force = (de / rij) * dvec;
				if(f_rec_out) (*f_rec_out)[i] += force;
				if(g_lig_out) (*g_lig_out)[j] += force;
			}
		}
	}
}

void hf_scorer::build_anm_ensemble_states(
	const model& m,
	const vec& corner1,
	const vec& corner2,
	fl cutoff_r,
	szv& rec_indices_out,
	int& n_states_out,
	std::vector<float>& states_xyz_out,
	std::vector<float>& state_weights_out,
	fl amplitude
) const {
	rec_indices_out.clear();
	const fl pad = cutoff_r + fl(4.5);
	const vec lo(corner1[0] - pad, corner1[1] - pad, corner1[2] - pad);
	const vec hi(corner2[0] + pad, corner2[1] + pad, corner2[2] + pad);
	sz nat = num_atom_types(m.atom_typing_used());
	VINA_FOR_IN(i, m.grid_atoms) {
		const atom& a = m.grid_atoms[i];
		if(a.get(atom_type::XS) >= nat) continue;
		if(a.coords[0] >= lo[0] && a.coords[0] <= hi[0] &&
		   a.coords[1] >= lo[1] && a.coords[1] <= hi[1] &&
		   a.coords[2] >= lo[2] && a.coords[2] <= hi[2]) {
			rec_indices_out.push_back(i);
		}
	}
	const sz n_rec = rec_indices_out.size();
	const sz n_ca = ca_xyz.size();
	const sz n_modes = (n_ca >= 4) ? anm_eigvals.size() : 0;

	if(n_modes == 0 || n_rec == 0) {
		n_states_out = 1;
		states_xyz_out.resize(std::max<sz>(1, n_rec) * 3, 0.0f);
		state_weights_out.assign(1, 1.0f);
		VINA_FOR(k, n_rec) {
			const vec& c = m.grid_atoms[rec_indices_out[k]].coords;
			states_xyz_out[3 * k + 0] = float(c[0]);
			states_xyz_out[3 * k + 1] = float(c[1]);
			states_xyz_out[3 * k + 2] = float(c[2]);
		}
		return;
	}

	n_states_out = 1 + int(2 * n_modes);
	states_xyz_out.assign(size_t(n_states_out) * n_rec * 3, 0.0f);
	state_weights_out.resize(n_states_out);
	state_weights_out[0] = 0.40f;
	float w_mode = 0.60f / float(2 * n_modes);
	for(int s = 1; s < n_states_out; ++s) state_weights_out[s] = w_mode;

	// State 0: native coordinates
	VINA_FOR(k, n_rec) {
		const vec& c = m.grid_atoms[rec_indices_out[k]].coords;
		states_xyz_out[3 * k + 0] = float(c[0]);
		states_xyz_out[3 * k + 1] = float(c[1]);
		states_xyz_out[3 * k + 2] = float(c[2]);
	}

	// Map each receptor atom within 6 A of a pocket CA to nearest CA
	std::vector<int> atom_ca(n_rec, -1);
	VINA_FOR(k, n_rec) {
		const vec& p = m.grid_atoms[rec_indices_out[k]].coords;
		fl best_d2 = 36.0;
		int best_c = -1;
		for(sz c = 0; c < n_ca; ++c) {
			fl d2 = vec_distance_sqr(p, ca_xyz[c]);
			if(d2 < best_d2) { best_d2 = d2; best_c = int(c); }
		}
		atom_ca[k] = best_c;
	}

	const int dim = int(3 * n_ca);
	for(sz m_idx = 0; m_idx < n_modes; ++m_idx) {
		fl sum_v2 = 0.0;
		for(sz c = 0; c < n_ca; ++c) {
			size_t base = m_idx * size_t(dim) + 3 * c;
			sum_v2 += sqr(anm_eigvecs[base]) + sqr(anm_eigvecs[base + 1]) + sqr(anm_eigvecs[base + 2]);
		}
		fl rms = std::sqrt(sum_v2 / fl(n_ca));
		fl mode_amp = amplitude * ((m_idx == 0) ? fl(1.0) : ((m_idx == 1) ? fl(0.85) : fl(0.70)));
		fl scale_m = (rms > 1e-6) ? (mode_amp / rms) : fl(0.0);

		for(int dir = 0; dir < 2; ++dir) {
			int state_id = 1 + int(2 * m_idx) + dir;
			fl sgn = (dir == 0) ? fl(1.0) : fl(-1.0);
			size_t state_off = size_t(state_id) * n_rec * 3;
			VINA_FOR(k, n_rec) {
				const vec& c0 = m.grid_atoms[rec_indices_out[k]].coords;
				vec disp(0, 0, 0);
				int ca_i = atom_ca[k];
				if(ca_i >= 0) {
					size_t base = m_idx * size_t(dim) + 3 * size_t(ca_i);
					disp = (sgn * scale_m) * vec(anm_eigvecs[base], anm_eigvecs[base + 1], anm_eigvecs[base + 2]);
					fl dn2 = sqr(disp[0]) + sqr(disp[1]) + sqr(disp[2]);
					if(dn2 > 4.0) disp *= (fl(2.0) / std::sqrt(dn2));
				}
				states_xyz_out[state_off + 3 * k + 0] = float(c0[0] + disp[0]);
				states_xyz_out[state_off + 3 * k + 1] = float(c0[1] + disp[1]);
				states_xyz_out[state_off + 3 * k + 2] = float(c0[2] + disp[2]);
			}
		}
	}
}

hf_features hf_scorer::evaluate(const vecv& lig_xyz, fl vina_anchor, fl vina_base_vec) const {
	return evaluate_with_rec(rec_xyz, lig_xyz, vina_anchor, vina_base_vec, 0.0, false);
}

hf_features hf_scorer::evaluate_relaxed(const vecv& lig_xyz, fl vina_anchor, fl vina_base_vec) const {
	fl e0 = 0.0;
	vecv f_rec0;
	eval_vina_on_rec(rec_xyz, lig_xyz, e0, &f_rec0, nullptr);

	vecv rec_rel = rec_xyz;
	fl e_strain = 0.0;
	const fl k_ca = 1.5;
	const fl k_sc = 2.5;

	int n_ca = int(ca_xyz.size());
	std::vector<vec> dr_ca_vec(n_ca, vec(0, 0, 0));
	if(n_ca >= 4 && !anm_cov.empty()) {
		int dim = 3 * n_ca;
		std::vector<fl> f_ca(dim, 0.0);
		for(sz i = 0; i < rec_xyz.size(); ++i) {
			fl nrm = std::sqrt(sqr(f_rec0[i][0]) + sqr(f_rec0[i][1]) + sqr(f_rec0[i][2]));
			fl cap = (nrm > 4.0) ? (4.0 / nrm) : 1.0;
			sz ca = atom_to_ca[i];
			f_ca[3 * ca + 0] += f_rec0[i][0] * cap;
			f_ca[3 * ca + 1] += f_rec0[i][1] * cap;
			f_ca[3 * ca + 2] += f_rec0[i][2] * cap;
		}
		for(int c_i = 0; c_i < n_ca; ++c_i) {
			vec d(0, 0, 0);
			for(int p = 0; p < 3; ++p) {
				int r = 3 * c_i + p;
				fl sum_d = 0.0;
				for(int c = 0; c < dim; ++c) sum_d += anm_cov[r * dim + c] * f_ca[c];
				d[p] = 0.08 * sum_d;
			}
			fl d2 = sqr(d[0]) + sqr(d[1]) + sqr(d[2]);
			if(d2 > 1.44) d *= (fl(1.2) / std::sqrt(d2)); // max 1.2 A per CA
			dr_ca_vec[c_i] = d;
			e_strain += 0.5 * k_ca * (sqr(d[0]) + sqr(d[1]) + sqr(d[2]));
		}
	}

	for(sz i = 0; i < rec_xyz.size(); ++i) {
		vec d_tot(0, 0, 0);
		if(n_ca >= 4 && !atom_to_ca.empty()) d_tot += dr_ca_vec[atom_to_ca[i]];
		if(i < rec_is_sc.size() && rec_is_sc[i] != 0) {
			fl fn = std::sqrt(sqr(f_rec0[i][0]) + sqr(f_rec0[i][1]) + sqr(f_rec0[i][2]));
			if(fn > 0.5) {
				fl step = std::min(fl(0.65), fl(0.035) * fn);
				vec dsc = (step / fn) * f_rec0[i];
				d_tot += dsc;
				e_strain += 0.5 * k_sc * step * step;
			}
		}
		rec_rel[i] += d_tot;
	}

	fl e_rel = 0.0;
	eval_vina_on_rec(rec_rel, lig_xyz, e_rel, nullptr, nullptr);
	if(e_rel + e_strain >= e0) {
		return evaluate_with_rec(rec_xyz, lig_xyz, vina_anchor, vina_base_vec, 0.0, true);
	}
	return evaluate_with_rec(rec_rel, lig_xyz, vina_anchor, vina_base_vec, e_strain, true);
}

hf_features hf_scorer::evaluate_with_rec(const vecv& use_rec_xyz, const vecv& lig_xyz, fl vina_anchor, fl vina_base_vec, fl strain_e, bool skip_scalar_lrt) const {
	hf_features f;
	vecv f_rec;
	fl e_vina_vec = 0.0;
	eval_vina_on_rec(use_rec_xyz, lig_xyz, e_vina_vec, &f_rec, nullptr);
	f.e_vina = vina_anchor + (e_vina_vec - vina_base_vec) + strain_e;

	vecv lig_pdir(n_lig_heavy, vec(0, 0, 0));
	for(sz j = 0; j < n_lig_heavy; ++j) {
		if(lig_parent_idx[j] >= 0)
			lig_pdir[j] = safe_unit(lig_xyz[j] - lig_xyz[lig_parent_idx[j]]);
	}

	std::vector<bool> lig_has_hb(n_lig_heavy, false);
	std::vector<int> n_rec_nbrs(n_lig_heavy, 0);
	fl raw_weak = 0.0;

	for(sz i = 0; i < use_rec_xyz.size(); ++i) {
		sz t1 = rec_xs[i];
		fl q1 = rec_charges[i];
		for(sz j = 0; j < n_lig_heavy; ++j) {
			vec dvec = lig_xyz[j] - use_rec_xyz[i];
			fl d2 = sqr(dvec[0]) + sqr(dvec[1]) + sqr(dvec[2]);
			if(d2 > 20.25) continue; // > 4.5 A
			fl d = std::sqrt(d2);
			++n_rec_nbrs[j];

			sz t2 = lig_xs[j];
			// 1. Directional H-bond
			if(d > 1.5 && d <= 3.9 && ((hf_is_donor(t1) && hf_is_acceptor(t2)) || (hf_is_acceptor(t1) && hf_is_donor(t2)))) {
				vec u_rl = (1.0 / d) * dvec;
				fl cos_rec = rec_has_parent[i] ? (rec_parent_dir[i][0]*u_rl[0] + rec_parent_dir[i][1]*u_rl[1] + rec_parent_dir[i][2]*u_rl[2]) : 0.7;
				fl cos_lig = (lig_parent_idx[j] >= 0) ? (-(lig_pdir[j][0]*u_rl[0] + lig_pdir[j][1]*u_rl[1] + lig_pdir[j][2]*u_rl[2])) : 0.7;
				fl ang_rec = std::min(fl(1.0), std::max(fl(0.0), (cos_rec + 0.15) / 0.85));
				fl ang_lig = std::min(fl(1.0), std::max(fl(0.0), (cos_lig + 0.15) / 0.85));
				fl dist_sc = std::exp(-sqr((d - 2.85) / 0.55)) * std::min(fl(1.0), std::max(fl(0.0), (3.9 - d) / 0.5));
				fl pair_hb = dist_sc * ang_rec * ang_lig;
				f.e_hb_dir -= pair_hb;
				if(pair_hb > 0.15) lig_has_hb[j] = true;
			}
			// 2. Polarized C-H...O weak H-bond (XS == 1 only!)
			if(d > 2.2 && d <= 3.6 && ((t1 == 1 && (t2 == 8 || t2 == 9)) || ((t1 == 8 || t1 == 9) && t2 == 1))) {
				vec u_rl = (1.0 / d) * dvec;
				fl cos_rec = rec_has_parent[i] ? (rec_parent_dir[i][0]*u_rl[0] + rec_parent_dir[i][1]*u_rl[1] + rec_parent_dir[i][2]*u_rl[2]) : 0.5;
				fl cos_lig = (lig_parent_idx[j] >= 0) ? (-(lig_pdir[j][0]*u_rl[0] + lig_pdir[j][1]*u_rl[1] + lig_pdir[j][2]*u_rl[2])) : 0.5;
				fl ang_w = std::min(fl(1.0), std::max(fl(0.0), (cos_rec - 0.25) / 0.75)) *
				           std::min(fl(1.0), std::max(fl(0.0), (cos_lig - 0.25) / 0.75));
				raw_weak += std::exp(-sqr((d - 3.2) / 0.4)) * ang_w;
			}
			// 6. Salt bridge
			fl q2 = lig_charges[j];
			if(d <= 4.5 && std::abs(q1) > 0.1 && std::abs(q2) > 0.1) {
				fl qp = q1 * q2;
				fl dc = std::max(d, fl(2.5));
				f.e_salt_bridge += qp * std::exp(-sqr((dc - 2.9) / 0.8));
				if(qp < 0.0) lig_has_hb[j] = true;
			}
		}
	}
	if(raw_weak > 0.0) f.e_weak_hb = -3.0 * std::tanh(raw_weak / 3.0);

	// 3 & 4. Aromatic rings: pi-stacking & cation-pi
	if(!lig_aromatic_rings.empty()) {
		vecv l_rc(lig_aromatic_rings.size()), l_rn(lig_aromatic_rings.size());
		for(sz b = 0; b < lig_aromatic_rings.size(); ++b) {
			vecv pts;
			for(sz idx : lig_aromatic_rings[b]) pts.push_back(lig_xyz[idx]);
			l_rn[b] = fit_plane_normal_3x3(pts, l_rc[b]);
		}
		for(sz a = 0; a < ring_centers.size(); ++a) {
			for(sz b = 0; b < l_rc.size(); ++b) {
				fl dc = std::sqrt(vec_distance_sqr(ring_centers[a], l_rc[b]));
				if(dc > 5.2) continue;
				fl cth = std::abs(ring_normals[a][0]*l_rn[b][0] + ring_normals[a][1]*l_rn[b][1] + ring_normals[a][2]*l_rn[b][2]);
				fl face_w = std::min(fl(1.0), std::max(fl(0.0), (cth - 0.70) / 0.25)) * std::exp(-sqr((dc - 3.85) / 0.6));
				fl edge_w = std::min(fl(1.0), std::max(fl(0.0), (0.55 - cth) / 0.35)) * std::exp(-sqr((dc - 4.75) / 0.55));
				fl mult = ring_is_amide[a] ? 0.65 : 1.0;
				f.e_pi_stack -= mult * std::max(face_w, fl(0.8) * edge_w);
			}
		}
		for(sz i = 0; i < use_rec_xyz.size(); ++i) {
			if(rec_charges[i] <= 0.2) continue;
			for(sz b = 0; b < l_rc.size(); ++b) {
				fl dc = std::sqrt(vec_distance_sqr(use_rec_xyz[i], l_rc[b]));
				if(dc <= 4.6) f.e_cation_pi -= std::exp(-sqr((dc - 3.8) / 0.6));
			}
		}
	}
	for(sz j = 0; j < n_lig_heavy; ++j) {
		if(lig_charges[j] <= 0.2) continue;
		for(sz a = 0; a < ring_centers.size(); ++a) {
			if(ring_is_amide[a]) continue;
			fl dc = std::sqrt(vec_distance_sqr(lig_xyz[j], ring_centers[a]));
			if(dc <= 4.6) f.e_cation_pi -= std::exp(-sqr((dc - 3.8) / 0.6));
		}
	}

	// 5. Halogen bonds
	for(const auto& hal : lig_halogens) {
		vec cx = safe_unit(lig_xyz[hal.h_idx] - lig_xyz[hal.c_idx]);
		for(sz i = 0; i < use_rec_xyz.size(); ++i) {
			if(!hf_is_acceptor(rec_xs[i])) continue;
			vec dv = use_rec_xyz[i] - lig_xyz[hal.h_idx];
			fl dh = std::sqrt(sqr(dv[0]) + sqr(dv[1]) + sqr(dv[2]));
			if(dh > 2.2 && dh <= hal.r_vdw + 2.05) {
				fl cos_a1 = (dv[0]*cx[0] + dv[1]*cx[1] + dv[2]*cx[2]) / dh;
				fl ang_sc = std::min(fl(1.0), std::max(fl(0.0), (cos_a1 - 0.64) / 0.32));
				fl dst_sc = std::min(fl(1.0), std::max(fl(0.0), (hal.r_vdw + 1.9 - dh) / 0.5));
				f.e_halogen -= ang_sc * dst_sc;
			}
		}
	}

	// 7. Buried unsatisfied polar
	for(sz j = 0; j < n_lig_heavy; ++j) {
		if(lig_is_polar_no[j] && !lig_has_hb[j] && n_rec_nbrs[j] >= 8)
			f.e_buried_polar += std::min(fl(1.0), std::max(fl(0.0), fl(n_rec_nbrs[j] - 7) / 6.0));
	}

	// 8. Sinkhorn Optimal Transport
	std::vector<sz> l_ph;
	for(sz j = 0; j < n_lig_heavy; ++j) if(lig_pharma_types[j] >= 0) l_ph.push_back(j);
	if(!l_ph.empty()) {
		int M = int(hotspot_xyz.size());
		int N = int(l_ph.size());
		std::vector<fl> C_ot(M * N);
		std::vector<fl> b_w(N, 1.0 / fl(N));
		for(int i = 0; i < M; ++i) {
			for(int k = 0; k < N; ++k) {
				fl dg = std::sqrt(vec_distance_sqr(hotspot_xyz[i], lig_xyz[l_ph[k]]));
				fl mis = (hotspot_types[i] != lig_pharma_types[l_ph[k]]) ? 2.5 : 0.0;
				C_ot[i * N + k] = dg + mis;
			}
		}
		f.e_sinkhorn = sinkhorn_log_distance(C_ot, M, N, hotspot_weights, b_w, 1.6, 15);
	}

	// 9. ANM LRT Induced-Fit
	int n_ca = int(ca_xyz.size());
	if(!skip_scalar_lrt && n_ca >= 4 && !anm_cov.empty()) {
		int dim = 3 * n_ca;
		std::vector<fl> f_ca(dim, 0.0);
		for(sz i = 0; i < use_rec_xyz.size(); ++i) {
			fl nrm = std::sqrt(sqr(f_rec[i][0]) + sqr(f_rec[i][1]) + sqr(f_rec[i][2]));
			fl cap = (nrm > 3.0) ? (3.0 / nrm) : 1.0;
			sz ca = atom_to_ca[i];
			f_ca[3*ca + 0] += f_rec[i][0] * cap;
			f_ca[3*ca + 1] += f_rec[i][1] * cap;
			f_ca[3*ca + 2] += f_rec[i][2] * cap;
		}
		fl relax = 0.0;
		for(int r = 0; r < dim; ++r) {
			fl row_dot = 0.0;
			for(int c = 0; c < dim; ++c) row_dot += anm_cov[r * dim + c] * f_ca[c];
			relax += 0.5 * f_ca[r] * row_dot;
		}
		f.e_lrt_if = -2.5 * std::tanh(relax / 10.0);
	}

	// 10. Catalytic Metal-Ligand Coordination (ZBG geometry + bidentate/binuclear bridges)
	if(!rec_metals.empty()) {
		std::vector<int> lig_coord_metals(n_lig_heavy, 0);
		std::vector<int> metal_coord_ligs(rec_metals.size(), 0);
		for(sz mi = 0; mi < rec_metals.size(); ++mi) {
			const vec& mpos = use_rec_xyz[rec_metals[mi].rec_idx];
			for(sz j = 0; j < n_lig_heavy; ++j) {
				sz t2 = lig_xs[j];
				bool is_zbg_atom = (t2 == 10 || t2 == 8 || t2 == 9 || t2 == 4 || t2 == 5 || t2 == 3 || t2 == 7 || lig_charges[j] < -0.1);
				if(!is_zbg_atom) continue;
				vec dvec = lig_xyz[j] - mpos;
				fl d2 = vec_distance_sqr(lig_xyz[j], mpos);
				if(d2 > 9.61) continue; // > 3.10 A
				fl d = std::sqrt(d2);
				fl d0 = (t2 == 10) ? fl(2.30) : fl(2.05);
				fl gd = std::exp(-sqr((d - d0) / 0.35)) * std::min(fl(1.0), std::max(fl(0.0), (fl(3.10) - d) / fl(0.40)));
				fl chg_boost = (lig_charges[j] < -0.1) ? fl(1.15) : fl(1.0);
				fl ang_factor = fl(1.0);
				if(!rec_metals[mi].donor_dirs.empty() && d > 1.0) {
					vec u_ml = (fl(1.0) / d) * dvec;
					fl ang_acc = fl(0.0);
					for(sz k = 0; k < rec_metals[mi].donor_dirs.size(); ++k) {
						fl cth = u_ml[0]*rec_metals[mi].donor_dirs[k][0] +
						         u_ml[1]*rec_metals[mi].donor_dirs[k][1] +
						         u_ml[2]*rec_metals[mi].donor_dirs[k][2];
						// Penalize steric collision behind existing protein ligand (< ~65 deg => cos > 0.42); favor 90-150 deg (cos <= 0.15)
						fl ok = std::min(fl(1.0), std::max(fl(0.0), (fl(0.45) - cth) / fl(0.55)));
						ang_acc += ok;
					}
					ang_factor = fl(0.55) + fl(0.45) * (ang_acc / fl(rec_metals[mi].donor_dirs.size()));
				}
				fl score_ij = gd * chg_boost * ang_factor;
				f.e_metal_coord -= score_ij;
				if(d <= fl(2.75)) {
					++lig_coord_metals[j];
					++metal_coord_ligs[mi];
				}
			}
		}
		for(sz j = 0; j < n_lig_heavy; ++j) {
			if(lig_coord_metals[j] >= 2) f.e_metal_coord -= fl(0.45); // binuclear bridge (2xZn / 2xMn)
		}
		for(sz mi = 0; mi < rec_metals.size(); ++mi) {
			if(metal_coord_ligs[mi] >= 2) f.e_metal_coord -= fl(0.35); // bidentate chelation
		}
	}

	f.total = f.e_vina
		+ weights.w_hb_dir * f.e_hb_dir
		+ weights.w_weak_hb * f.e_weak_hb
		+ weights.w_pi_stack * f.e_pi_stack
		+ weights.w_cation_pi * f.e_cation_pi
		+ weights.w_halogen * f.e_halogen
		+ weights.w_salt_bridge * f.e_salt_bridge
		+ weights.w_buried_polar * f.e_buried_polar
		+ weights.w_sinkhorn * f.e_sinkhorn
		+ weights.w_lrt_if * f.e_lrt_if
		+ weights.w_metal_coord * f.e_metal_coord;
	return f;
}

hf_features hf_scorer::evaluate_anchored(const vecv& lig_xyz, fl vina_anchor, bool lrt_relax) const {
	fl base_vec = 0.0;
	eval_vina_intermolecular(lig_xyz, base_vec, nullptr, nullptr);
	return lrt_relax ? evaluate_relaxed(lig_xyz, vina_anchor, base_vec)
	                 : evaluate(lig_xyz, vina_anchor, base_vec);
}

bool hf_scorer::refine_mf_rbf(model& m, output_type& out, fl vina_anchor, int max_hf_evals, fl delta_init,
                              const precalculate* prec, fl v_intra, int max_torsions, bool use_lrt_relax) const {
	if(!initialized || m.ligands.size() != 1 || !m.flex.empty()) return false;

	m.set(out.c);
	vecv xyz0 = extract_lig_heavy_xyz(m);
	if(xyz0.empty()) return false;

	vec center0(0, 0, 0);
	for(sz j = 0; j < n_lig_heavy; ++j) center0 += xyz0[j];
	center0 *= (1.0 / fl(n_lig_heavy));
	vecv pts0(n_lig_heavy);
	for(sz j = 0; j < n_lig_heavy; ++j) pts0[j] = xyz0[j] - center0;

	// Select top-K active torsions by RMS heavy-atom displacement leverage
	std::vector<sz> sel_tors;
	const sz n_tors = out.c.ligands[0].torsions.size();
	if(max_torsions > 0 && prec != nullptr && n_tors > 0) {
		std::vector< std::pair<fl, sz> > lev;
		model m_probe(m);
		conf c_probe = out.c;
		for(sz t = 0; t < n_tors; ++t) {
			c_probe.ligands[0].torsions[t] = out.c.ligands[0].torsions[t] + fl(0.1);
			m_probe.set(c_probe);
			vecv x_p = extract_lig_heavy_xyz(m_probe);
			fl d2 = 0.0;
			for(sz h = 0; h < n_lig_heavy; ++h) d2 += vec_distance_sqr(x_p[h], xyz0[h]);
			c_probe.ligands[0].torsions[t] = out.c.ligands[0].torsions[t];
			lev.push_back(std::make_pair(d2, t));
		}
		std::sort(lev.begin(), lev.end(), [](const std::pair<fl, sz>& a, const std::pair<fl, sz>& b) {
			return a.first > b.first;
		});
		sz k_keep = std::min<sz>(sz(max_torsions), lev.size());
		for(sz i = 0; i < k_keep; ++i) sel_tors.push_back(lev[i].second);
		std::sort(sel_tors.begin(), sel_tors.end());
	}

	const int K = int(sel_tors.size());
	const int D = 6 + K;
	std::vector<fl> scale(D, 1.0);
	for(int k = 3; k < D; ++k) scale[k] = 0.35;

	const rigid_conf rigid0 = out.c.ligands[0].rigid;
	const flv tors0 = out.c.ligands[0].torsions;
	model m_work(m);
	change g_chg(m_work.get_size());
	vecv zero_forces(m_work.num_movable_atoms(), vec(0, 0, 0));
	const fl e_intra0 = (K > 0) ? m_work.eval_intra_deriv(*prec, v_intra, out.c, zero_forces, g_chg) : fl(0.0);

	auto z_to_conf_xyz = [&](const std::vector<fl>& z, conf& c_out, vecv& xyz_out, fl R_out[3][3], fl dR_out[3][3][3]) {
		rodrigues_R_and_dR(&z[3], R_out, dR_out);
		if(K == 0) {
			xyz_out.resize(n_lig_heavy);
			for(sz j = 0; j < n_lig_heavy; ++j) {
				const vec& p = pts0[j];
				xyz_out[j] = vec(
					R_out[0][0]*p[0] + R_out[0][1]*p[1] + R_out[0][2]*p[2] + center0[0] + z[0],
					R_out[1][0]*p[0] + R_out[1][1]*p[1] + R_out[1][2]*p[2] + center0[1] + z[1],
					R_out[2][0]*p[0] + R_out[2][1]*p[1] + R_out[2][2]*p[2] + center0[2] + z[2]
				);
			}
			return;
		}
		c_out = out.c;
		for(int t = 0; t < K; ++t) c_out.ligands[0].torsions[sel_tors[t]] = tors0[sel_tors[t]] + z[6 + t];
		vec w_v(z[3], z[4], z[5]);
		qt dq = angle_to_quaternion(w_v);
		c_out.ligands[0].rigid.orientation = dq * rigid0.orientation;
		quaternion_normalize(c_out.ligands[0].rigid.orientation);
		vec p_rel = rigid0.position - center0;
		c_out.ligands[0].rigid.position = vec(
			R_out[0][0]*p_rel[0] + R_out[0][1]*p_rel[1] + R_out[0][2]*p_rel[2] + center0[0] + z[0],
			R_out[1][0]*p_rel[0] + R_out[1][1]*p_rel[1] + R_out[1][2]*p_rel[2] + center0[1] + z[1],
			R_out[2][0]*p_rel[0] + R_out[2][1]*p_rel[1] + R_out[2][2]*p_rel[2] + center0[2] + z[2]
		);
		m_work.set(c_out);
		xyz_out = extract_lig_heavy_xyz(m_work);
	};

	auto eval_hf_at = [&](const std::vector<fl>& z, fl lf0_base, fl& lf_out) -> fl {
		conf c_try = out.c;
		vecv x_try;
		fl R[3][3], dR[3][3][3];
		z_to_conf_xyz(z, c_try, x_try, R, dR);
		fl e_inter = 0.0;
		eval_vina_intermolecular(x_try, e_inter, nullptr, nullptr);
		fl d_intra = 0.0;
		if(K > 0) {
			fl e_in = m_work.eval_intra_deriv(*prec, v_intra, c_try, zero_forces, g_chg);
			d_intra = e_in - e_intra0;
		}
		lf_out = e_inter + d_intra;
		fl hf_base = use_lrt_relax
			? evaluate_relaxed(x_try, vina_anchor, lf0_base).total
			: evaluate(x_try, vina_anchor, lf0_base).total;
		return hf_base + d_intra;
	};

	fl lf0 = 0.0;
	eval_vina_intermolecular(xyz0, lf0, nullptr, nullptr);
	fl hf0 = use_lrt_relax
		? evaluate_relaxed(xyz0, vina_anchor, lf0).total
		: evaluate(xyz0, vina_anchor, lf0).total;

	std::vector<fl> z_curr(D, 0.0);
	fl lf_curr = lf0, hf_curr = hf0;
	int hf_evals = 1;

	std::vector< std::vector<fl> > Z_hist;
	std::vector<fl> err_hist;
	Z_hist.push_back(z_curr);
	err_hist.push_back(hf0 - lf0);

	fl step0 = 0.25 * delta_init;
	for(int ax = 0; ax < D && hf_evals < max_hf_evals; ++ax) {
		std::vector<fl> zp(D, 0.0);
		zp[ax] = step0 * scale[ax];
		fl lfp = 0.0;
		fl hfp = eval_hf_at(zp, lf0, lfp);
		++hf_evals;
		Z_hist.push_back(zp);
		err_hist.push_back(hfp - lfp);
		if(hfp < hf_curr) {
			z_curr = zp;
			lf_curr = lfp; hf_curr = hfp;
		}
	}

	const sz loc_cap = sz(D + 8);
	fl delta = delta_init;
	for(int iter = 0; iter < max_hf_evals && hf_evals < max_hf_evals && delta >= 0.04; ++iter) {
		std::vector< std::vector<fl> > Z_loc;
		std::vector<fl> e_loc;
		if(Z_hist.size() > loc_cap) {
			std::vector< std::pair<fl, sz> > dists;
			for(sz i = 0; i < Z_hist.size(); ++i) {
				fl d2 = 0.0;
				for(int k = 0; k < D; ++k) d2 += sqr((Z_hist[i][k] - z_curr[k]) / scale[k]);
				dists.push_back(std::make_pair(d2, i));
			}
			std::sort(dists.begin(), dists.end());
			for(sz k = 0; k < loc_cap; ++k) {
				Z_loc.push_back(Z_hist[dists[k].second]);
				e_loc.push_back(err_hist[dists[k].second]);
			}
		} else {
			Z_loc = Z_hist;
			e_loc = err_hist;
		}

		std::vector<fl> c_rbf, p_lin;
		fit_rbf_model(D, Z_loc, e_loc, c_rbf, p_lin);

		fl e_rbf_curr = 0.0;
		std::vector<fl> g_dummy;
		eval_rbf_and_grad(D, Z_loc, c_rbf, p_lin, z_curr, e_rbf_curr, g_dummy);
		fl m_curr = lf_curr + e_rbf_curr;

		std::vector<fl> lb(D), ub(D);
		for(int k = 0; k < D; ++k) {
			lb[k] = z_curr[k] - delta * scale[k];
			ub[k] = z_curr[k] + delta * scale[k];
		}

		auto eval_surr = [&](const std::vector<fl>& zt, fl& val, std::vector<fl>& grad) {
			conf c_try = out.c;
			vecv x_try;
			fl R[3][3], dR[3][3][3];
			z_to_conf_xyz(zt, c_try, x_try, R, dR);

			fl lf_inter = 0.0;
			vecv g_xyz;
			eval_vina_intermolecular(x_try, lf_inter, nullptr, &g_xyz);

			fl lf_intra = 0.0;
			std::vector<fl> g_lf(D, 0.0);
			for(sz j = 0; j < n_lig_heavy; ++j) {
				g_lf[0] += g_xyz[j][0];
				g_lf[1] += g_xyz[j][1];
				g_lf[2] += g_xyz[j][2];
				vec p;
				if(K == 0) {
					p = pts0[j];
				} else {
					vec shifted = x_try[j] - center0 - vec(zt[0], zt[1], zt[2]);
					p = vec(
						R[0][0]*shifted[0] + R[1][0]*shifted[1] + R[2][0]*shifted[2],
						R[0][1]*shifted[0] + R[1][1]*shifted[1] + R[2][1]*shifted[2],
						R[0][2]*shifted[0] + R[1][2]*shifted[1] + R[2][2]*shifted[2]
					);
				}
				for(int m_k = 0; m_k < 3; ++m_k) {
					vec dp(
						dR[m_k][0][0]*p[0] + dR[m_k][0][1]*p[1] + dR[m_k][0][2]*p[2],
						dR[m_k][1][0]*p[0] + dR[m_k][1][1]*p[1] + dR[m_k][1][2]*p[2],
						dR[m_k][2][0]*p[0] + dR[m_k][2][1]*p[1] + dR[m_k][2][2]*p[2]
					);
					g_lf[3 + m_k] += g_xyz[j][0]*dp[0] + g_xyz[j][1]*dp[1] + g_xyz[j][2]*dp[2];
				}
			}
			if(K > 0) {
				vecv ext_forces(m_work.num_movable_atoms(), vec(0, 0, 0));
				for(sz j = 0; j < n_lig_heavy; ++j) ext_forces[heavy_to_model[j]] = g_xyz[j];
				fl e_in = m_work.eval_intra_deriv(*prec, v_intra, c_try, ext_forces, g_chg);
				lf_intra = e_in - e_intra0;
				for(int t = 0; t < K; ++t) g_lf[6 + t] = g_chg.ligands[0].torsions[sel_tors[t]];
			}

			fl rbf_v = 0.0;
			std::vector<fl> g_rbf;
			eval_rbf_and_grad(D, Z_loc, c_rbf, p_lin, zt, rbf_v, g_rbf);
			val = (lf_inter + lf_intra) + rbf_v;
			grad.resize(D);
			for(int k = 0; k < D; ++k) grad[k] = g_lf[k] + g_rbf[k];
		};

		std::vector<fl> zt = z_curr, g_t(D, 0.0);
		fl f_t = 0.0;
		eval_surr(zt, f_t, g_t);
		fl alpha_bb = 0.05;
		for(int opt_it = 0; opt_it < 24; ++opt_it) {
			fl pg_norm2 = 0.0;
			for(int k = 0; k < D; ++k) {
				fl p_step = std::min(ub[k], std::max(lb[k], zt[k] - g_t[k])) - zt[k];
				pg_norm2 += p_step * p_step;
			}
			if(pg_norm2 < 1e-10) break;

			fl step = alpha_bb;
			bool accepted = false;
			std::vector<fl> z_new(D), g_new(D);
			fl f_new = 0.0;
			for(int ls = 0; ls < 12; ++ls) {
				fl dir_dot = 0.0;
				for(int k = 0; k < D; ++k) {
					z_new[k] = std::min(ub[k], std::max(lb[k], zt[k] - step * g_t[k]));
					dir_dot += g_t[k] * (z_new[k] - zt[k]);
				}
				eval_surr(z_new, f_new, g_new);
				if(f_new <= f_t + 1e-4 * dir_dot) {
					accepted = true;
					break;
				}
				step *= 0.4;
			}
			if(!accepted) break;
			fl sTs = 0.0, sTy = 0.0;
			for(int k = 0; k < D; ++k) {
				fl sk = z_new[k] - zt[k];
				fl yk = g_new[k] - g_t[k];
				sTs += sk * sk;
				sTy += sk * yk;
				zt[k] = z_new[k];
				g_t[k] = g_new[k];
			}
			f_t = f_new;
			alpha_bb = (sTy > 1e-12) ? std::min(fl(2.0), std::max(fl(1e-4), sTs / sTy)) : 0.1;
		}

		fl step_d2 = 0.0;
		for(int k = 0; k < D; ++k) step_d2 += sqr(zt[k] - z_curr[k]);
		if(step_d2 < 1e-8) {
			delta *= 0.5;
			continue;
		}

		fl lf_trial = 0.0;
		fl hf_trial = eval_hf_at(zt, lf0, lf_trial);
		++hf_evals;

		Z_hist.push_back(zt);
		err_hist.push_back(hf_trial - lf_trial);

		fl rbf_trial = 0.0;
		eval_rbf_and_grad(D, Z_loc, c_rbf, p_lin, zt, rbf_trial, g_dummy);
		fl m_trial = lf_trial + rbf_trial;
		fl pred_red = m_curr - m_trial;
		fl act_red = hf_curr - hf_trial;
		fl rho = (pred_red > 1e-6) ? (act_red / pred_red) : ((act_red <= 0.0) ? -1.0 : 1.0);
		if(rho > 0.0 && hf_trial < hf_curr) {
			z_curr = zt;
			lf_curr = lf_trial; hf_curr = hf_trial;
			if(rho > 0.75) delta = std::min(fl(1.0), fl(1.5) * delta);
		} else {
			delta *= 0.5;
		}
	}

	// Update ligand rigid body quaternion, position, and selected torsions
	fl R_opt[3][3], dR_dummy[3][3][3];
	rodrigues_R_and_dR(&z_curr[3], R_opt, dR_dummy);
	vec w_vec(z_curr[3], z_curr[4], z_curr[5]);
	qt dq = angle_to_quaternion(w_vec);
	out.c.ligands[0].rigid.orientation = dq * rigid0.orientation;
	quaternion_normalize(out.c.ligands[0].rigid.orientation);

	vec p_rel = rigid0.position - center0;
	out.c.ligands[0].rigid.position = vec(
		R_opt[0][0]*p_rel[0] + R_opt[0][1]*p_rel[1] + R_opt[0][2]*p_rel[2] + center0[0] + z_curr[0],
		R_opt[1][0]*p_rel[0] + R_opt[1][1]*p_rel[1] + R_opt[1][2]*p_rel[2] + center0[1] + z_curr[1],
		R_opt[2][0]*p_rel[0] + R_opt[2][1]*p_rel[1] + R_opt[2][2]*p_rel[2] + center0[2] + z_curr[2]
	);
	for(int t = 0; t < K; ++t) {
		out.c.ligands[0].torsions[sel_tors[t]] = tors0[sel_tors[t]] + z_curr[6 + t];
	}
	m.set(out.c);
	out.coords = m.get_heavy_atom_movable_coords();
	out.e = hf_curr;
	return true;
}
