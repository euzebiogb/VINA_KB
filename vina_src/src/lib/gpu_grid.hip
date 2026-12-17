#include <hip/hip_runtime.h>
#include <math.h>
#include <stdio.h>
#include "gpu_grid.h"

namespace {

__device__ __constant__ float GPU_XS_RADII[17] = {
	1.9f, // C_H
	1.9f, // C_P
	1.8f, // N_P
	1.8f, // N_D
	1.8f, // N_A
	1.8f, // N_DA
	1.7f, // O_P
	1.7f, // O_D
	1.7f, // O_A
	1.7f, // O_DA
	2.0f, // S_P
	2.1f, // P_P
	1.5f, // F_H
	1.8f, // Cl_H
	2.0f, // Br_H
	2.2f, // I_H
	1.2f  // Met_D
};

__device__ __forceinline__ bool gpu_is_hydrophobic(int t) {
	return (t == 0 || t == 12 || t == 13 || t == 14 || t == 15);
}

__device__ __forceinline__ bool gpu_is_donor(int t) {
	return (t == 3 || t == 5 || t == 7 || t == 9 || t == 16);
}

__device__ __forceinline__ bool gpu_is_acceptor(int t) {
	return (t == 4 || t == 5 || t == 8 || t == 9);
}

__device__ __forceinline__ float eval_table_pt(
	const float* __restrict__ table_fast,
	int nat, int n_pts,
	int t1, int t2,
	float r2, float factor
) {
	int idx = int(factor * r2);
	if(idx < 0) idx = 0;
	if(idx >= n_pts) idx = n_pts - 1;
	return table_fast[(t1 * nat + t2) * n_pts + idx];
}

__global__ void populate_grid_kernel(
	int nx, int ny, int nz,
	float init_x, float init_y, float init_z,
	float step_x, float step_y, float step_z,
	int nat, int n_pts,
	float cutoff_sqr, float factor,
	const float* __restrict__ table_fast,
	int n_states, int n_rec,
	const float* __restrict__ states_xyz,
	const float* __restrict__ state_weights,
	const int* __restrict__ rec_types,
	const float* __restrict__ rec_bfactor,
	const unsigned char* __restrict__ rec_is_sc,
	int n_needed,
	const int* __restrict__ needed_types,
	float dro_bfactor,
	float soft_cap,
	float lse_beta,
	double* __restrict__ out_grids
) {
	size_t n_vox = size_t(nx) * size_t(ny) * size_t(nz);
	size_t vid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
	if(vid >= n_vox) return;

	// Match array3d layout: idx = x + nx * (y + ny * z)
	int x = int(vid % nx);
	size_t rem = vid / nx;
	int y = int(rem % ny);
	int z = int(rem / ny);

	float px = init_x + step_x * float(x);
	float py = init_y + step_y * float(y);
	float pz = init_z + step_z * float(z);

	const float inv_8pi2 = 1.0f / (8.0f * 3.14159265358979323846f * 3.14159265358979323846f);
	const int max_s = (n_states <= 16) ? n_states : 16;
	const bool do_lse = (max_s > 1 && lse_beta > 0.0f);

	for(int j = 0; j < n_needed; ++j) {
		int t2 = needed_types[j];
		float state_e[16];
		for(int s = 0; s < max_s; ++s) state_e[s] = 0.0f;

		for(int i = 0; i < n_rec; ++i) {
			int t1 = rec_types[i];
			if(t1 < 0 || t1 >= nat) continue;

			float rho = 0.0f;
			float bf = rec_bfactor[i];
			if(dro_bfactor > 0.0f && bf > 20.0f) {
				rho = fminf(0.30f, dro_bfactor * sqrtf((bf - 20.0f) * inv_8pi2));
			}
			const bool use_dro = (rho > 0.02f);
			const bool can_soft = (soft_cap > 0.0f && rec_is_sc[i] != 0);

			for(int s = 0; s < max_s; ++s) {
				size_t off = (size_t(s) * size_t(n_rec) + size_t(i)) * 3;
				float dx = states_xyz[off + 0] - px;
				float dy = states_xyz[off + 1] - py;
				float dz = states_xyz[off + 2] - pz;
				float r2 = dx * dx + dy * dy + dz * dz;
				if(r2 > cutoff_sqr) continue;

				float contrib = 0.0f;
				if(use_dro) {
					float r = sqrtf(r2);
					float r_m = (r > rho) ? (r - rho) : 0.0f;
					float r2_m = r_m * r_m;
					float r_p = r + rho;
					float r2_p = r_p * r_p;
					float em = eval_table_pt(table_fast, nat, n_pts, t1, t2, r2_m, factor);
					float e0 = eval_table_pt(table_fast, nat, n_pts, t1, t2, r2, factor);
					float ep = (r2_p <= cutoff_sqr) ? eval_table_pt(table_fast, nat, n_pts, t1, t2, r2_p, factor) : 0.0f;
					if(can_soft) {
						if(em > 0.0f) em = soft_cap * tanhf(em / soft_cap);
						if(e0 > 0.0f) e0 = soft_cap * tanhf(e0 / soft_cap);
						if(ep > 0.0f) ep = soft_cap * tanhf(ep / soft_cap);
					}
					contrib = 0.25f * em + 0.50f * e0 + 0.25f * ep;
					if(e0 <= 0.0f && contrib > e0) {
						contrib = 0.50f * (e0 + ep);
					}
				} else {
					float e0 = eval_table_pt(table_fast, nat, n_pts, t1, t2, r2, factor);
					if(can_soft && e0 > 0.0f) {
						e0 = soft_cap * tanhf(e0 / soft_cap);
					}
					contrib = e0;
				}
				state_e[s] += contrib;
			}
		}

		double final_val = 0.0;
		if(!do_lse) {
			final_val = double(state_e[0]);
		} else {
			float e_min = state_e[0];
			for(int s = 1; s < max_s; ++s) {
				if(state_e[s] < e_min) e_min = state_e[s];
			}
			float acc = 0.0f;
			for(int s = 0; s < max_s; ++s) {
				float w = (state_weights != nullptr) ? state_weights[s] : (1.0f / float(max_s));
				acc += w * expf(-lse_beta * (state_e[s] - e_min));
			}
			final_val = double(e_min - logf(fmaxf(acc, 1e-30f)) / lse_beta);
		}
		out_grids[size_t(j) * n_vox + vid] = final_val;
	}
}

__global__ void batch_vina_score_kernel(
	int n_rec,
	const float* __restrict__ rec_xyz,
	const int* __restrict__ rec_xs,
	int n_lig,
	const int* __restrict__ lig_xs,
	int batch_size,
	const float* __restrict__ batch_lig_xyz,
	double* __restrict__ out_energies
) {
	int b = int(blockIdx.x) * blockDim.x + threadIdx.x;
	if(b >= batch_size) return;

	const float* lxyz = batch_lig_xyz + size_t(b) * size_t(n_lig) * 3;
	double e_total = 0.0;

	for(int i = 0; i < n_rec; ++i) {
		int t1 = rec_xs[i];
		float r1 = GPU_XS_RADII[t1];
		bool hyd1 = gpu_is_hydrophobic(t1);
		bool don1 = gpu_is_donor(t1);
		bool acc1 = gpu_is_acceptor(t1);
		float rx = rec_xyz[3 * i + 0];
		float ry = rec_xyz[3 * i + 1];
		float rz = rec_xyz[3 * i + 2];

		for(int j = 0; j < n_lig; ++j) {
			float dx = lxyz[3 * j + 0] - rx;
			float dy = lxyz[3 * j + 1] - ry;
			float dz = lxyz[3 * j + 2] - rz;
			float r2 = dx * dx + dy * dy + dz * dz;
			if(r2 <= 0.01f || r2 >= 64.0f) continue;

			float rij = sqrtf(r2);
			int t2 = lig_xs[j];
			float d0 = r1 + GPU_XS_RADII[t2];
			float d = rij - d0;

			float g1 = expf(-(d * 2.0f) * (d * 2.0f));
			float d3 = d - 3.0f;
			float g2 = expf(-(d3 * 0.5f) * (d3 * 0.5f));
			float rep = (d < 0.0f) ? (d * d) : 0.0f;

			float hyd = 0.0f;
			if(hyd1 && gpu_is_hydrophobic(t2)) {
				if(d <= 0.5f) hyd = 1.0f;
				else if(d < 1.5f) hyd = 1.5f - d;
			}
			float hb = 0.0f;
			if((don1 && gpu_is_acceptor(t2)) || (acc1 && gpu_is_donor(t2))) {
				if(d <= -0.7f) hb = 1.0f;
				else if(d < 0.0f) hb = -d / 0.7f;
			}
			e_total += double(-0.035579f * g1 - 0.005156f * g2 + 0.840245f * rep - 0.035069f * hyd - 0.587439f * hb);
		}
	}
	out_energies[b] = e_total;
}

} // namespace

extern "C" {

int vina_gpu_available() {
	static int cached = -1;
	if(cached >= 0) return cached;
	int cnt = 0;
	hipError_t err = hipGetDeviceCount(&cnt);
	if(err != hipSuccess || cnt <= 0) {
		cached = 0;
		return 0;
	}
	err = hipSetDevice(0);
	cached = (err == hipSuccess) ? 1 : 0;
	return cached;
}

int vina_gpu_populate_grids(
	int nx, int ny, int nz,
	float init_x, float init_y, float init_z,
	float step_x, float step_y, float step_z,
	int nat, int n_pts,
	float cutoff_sqr, float factor,
	const float* table_fast,
	int n_states, int n_rec,
	const float* states_xyz,
	const float* state_weights,
	const int* rec_types,
	const float* rec_bfactor,
	const unsigned char* rec_is_sc,
	int n_needed, const int* needed_types,
	float dro_bfactor,
	float soft_cap,
	float lse_beta,
	double* out_grids
) {
	if(!vina_gpu_available()) return 1;
	if(nx <= 0 || ny <= 0 || nz <= 0 || n_needed <= 0) return 2;

	size_t n_vox = size_t(nx) * size_t(ny) * size_t(nz);
	size_t table_sz = size_t(nat) * size_t(nat) * size_t(n_pts) * sizeof(float);
	size_t states_sz = size_t(n_states) * size_t(n_rec > 0 ? n_rec : 1) * 3 * sizeof(float);
	size_t sw_sz = size_t(n_states) * sizeof(float);
	size_t rt_sz = size_t(n_rec > 0 ? n_rec : 1) * sizeof(int);
	size_t bf_sz = size_t(n_rec > 0 ? n_rec : 1) * sizeof(float);
	size_t sc_sz = size_t(n_rec > 0 ? n_rec : 1) * sizeof(unsigned char);
	size_t nt_sz = size_t(n_needed) * sizeof(int);
	size_t out_sz = size_t(n_needed) * n_vox * sizeof(double);

	float *d_table = nullptr, *d_states = nullptr, *d_sw = nullptr, *d_bf = nullptr;
	int *d_rt = nullptr, *d_nt = nullptr;
	unsigned char *d_sc = nullptr;
	double *d_out = nullptr;

	hipError_t err = hipSuccess;
	#define HIP_CHK(cmd) do { err = (cmd); if(err != hipSuccess) goto cleanup; } while(0)

	HIP_CHK(hipMalloc(&d_table, table_sz));
	HIP_CHK(hipMalloc(&d_states, states_sz));
	if(state_weights != nullptr) HIP_CHK(hipMalloc(&d_sw, sw_sz));
	HIP_CHK(hipMalloc(&d_rt, rt_sz));
	HIP_CHK(hipMalloc(&d_bf, bf_sz));
	HIP_CHK(hipMalloc(&d_sc, sc_sz));
	HIP_CHK(hipMalloc(&d_nt, nt_sz));
	HIP_CHK(hipMalloc(&d_out, out_sz));

	HIP_CHK(hipMemcpy(d_table, table_fast, table_sz, hipMemcpyHostToDevice));
	if(n_rec > 0) {
		HIP_CHK(hipMemcpy(d_states, states_xyz, states_sz, hipMemcpyHostToDevice));
		HIP_CHK(hipMemcpy(d_rt, rec_types, rt_sz, hipMemcpyHostToDevice));
		HIP_CHK(hipMemcpy(d_bf, rec_bfactor, bf_sz, hipMemcpyHostToDevice));
		HIP_CHK(hipMemcpy(d_sc, rec_is_sc, sc_sz, hipMemcpyHostToDevice));
	}
	if(state_weights != nullptr) HIP_CHK(hipMemcpy(d_sw, state_weights, sw_sz, hipMemcpyHostToDevice));
	HIP_CHK(hipMemcpy(d_nt, needed_types, nt_sz, hipMemcpyHostToDevice));

	{
		const int block = 256;
		const int grid = int((n_vox + block - 1) / block);
		hipLaunchKernelGGL(
			populate_grid_kernel,
			dim3(grid), dim3(block), 0, 0,
			nx, ny, nz,
			init_x, init_y, init_z,
			step_x, step_y, step_z,
			nat, n_pts,
			cutoff_sqr, factor,
			d_table,
			n_states, n_rec,
			d_states, d_sw,
			d_rt, d_bf, d_sc,
			n_needed, d_nt,
			dro_bfactor, soft_cap, lse_beta,
			d_out
		);
		HIP_CHK(hipGetLastError());
		HIP_CHK(hipDeviceSynchronize());
	}
	HIP_CHK(hipMemcpy(out_grids, d_out, out_sz, hipMemcpyDeviceToHost));

cleanup:
	#undef HIP_CHK
	if(d_table) hipFree(d_table);
	if(d_states) hipFree(d_states);
	if(d_sw) hipFree(d_sw);
	if(d_rt) hipFree(d_rt);
	if(d_bf) hipFree(d_bf);
	if(d_sc) hipFree(d_sc);
	if(d_nt) hipFree(d_nt);
	if(d_out) hipFree(d_out);
	return (err == hipSuccess) ? 0 : int(err);
}

int vina_gpu_batch_vina_score(
	int n_rec,
	const float* rec_xyz,
	const int* rec_xs,
	int n_lig,
	const int* lig_xs,
	int batch_size,
	const float* batch_lig_xyz,
	double* out_energies
) {
	if(!vina_gpu_available()) return 1;
	if(n_rec <= 0 || n_lig <= 0 || batch_size <= 0) return 2;

	float *d_rxyz = nullptr, *d_lxyz = nullptr;
	int *d_rxs = nullptr, *d_lxs = nullptr;
	double *d_out = nullptr;

	hipError_t err = hipSuccess;
	#define HIP_CHK(cmd) do { err = (cmd); if(err != hipSuccess) goto cleanup2; } while(0)

	HIP_CHK(hipMalloc(&d_rxyz, size_t(n_rec) * 3 * sizeof(float)));
	HIP_CHK(hipMalloc(&d_rxs, size_t(n_rec) * sizeof(int)));
	HIP_CHK(hipMalloc(&d_lxs, size_t(n_lig) * sizeof(int)));
	HIP_CHK(hipMalloc(&d_lxyz, size_t(batch_size) * size_t(n_lig) * 3 * sizeof(float)));
	HIP_CHK(hipMalloc(&d_out, size_t(batch_size) * sizeof(double)));

	HIP_CHK(hipMemcpy(d_rxyz, rec_xyz, size_t(n_rec) * 3 * sizeof(float), hipMemcpyHostToDevice));
	HIP_CHK(hipMemcpy(d_rxs, rec_xs, size_t(n_rec) * sizeof(int), hipMemcpyHostToDevice));
	HIP_CHK(hipMemcpy(d_lxs, lig_xs, size_t(n_lig) * sizeof(int), hipMemcpyHostToDevice));
	HIP_CHK(hipMemcpy(d_lxyz, batch_lig_xyz, size_t(batch_size) * size_t(n_lig) * 3 * sizeof(float), hipMemcpyHostToDevice));

	{
		const int block = 128;
		const int grid = (batch_size + block - 1) / block;
		hipLaunchKernelGGL(
			batch_vina_score_kernel,
			dim3(grid), dim3(block), 0, 0,
			n_rec, d_rxyz, d_rxs, n_lig, d_lxs, batch_size, d_lxyz, d_out
		);
		HIP_CHK(hipGetLastError());
		HIP_CHK(hipDeviceSynchronize());
	}
	HIP_CHK(hipMemcpy(out_energies, d_out, size_t(batch_size) * sizeof(double), hipMemcpyDeviceToHost));

cleanup2:
	#undef HIP_CHK
	if(d_rxyz) hipFree(d_rxyz);
	if(d_rxs) hipFree(d_rxs);
	if(d_lxs) hipFree(d_lxs);
	if(d_lxyz) hipFree(d_lxyz);
	if(d_out) hipFree(d_out);
	return (err == hipSuccess) ? 0 : int(err);
}

} // extern "C"
