#ifndef VINA_GPU_GRID_H
#define VINA_GPU_GRID_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Check if at least one AMD/HIP GPU device is accessible in the current runtime.
 * Returns 1 if available, 0 otherwise.
 */
int vina_gpu_available();

/**
 * Populate 3D receptor affinity grids on the GPU (AMD RX 9070 XT / HIP).
 * Supports DRO B-factor quadrature, side-chain repulsion soft-capping,
 * and M-state Boltzmann LogSumExp ensemble marginalization.
 * Returns 0 on success, non-zero on HIP error.
 */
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
);

/**
 * Batch-evaluate exact Vina 5-term intermolecular energies on the GPU
 * for B candidate ligand conformations sharing one receptor pocket.
 * out_energies[B] must be pre-allocated by caller.
 * Returns 0 on success, non-zero on error.
 */
int vina_gpu_batch_vina_score(
	int n_rec,
	const float* rec_xyz,
	const int* rec_xs,
	int n_lig,
	const int* lig_xs,
	int batch_size,
	const float* batch_lig_xyz,
	double* out_energies
);

#ifdef __cplusplus
}
#endif

#endif
