/* CPU-only fallback implementation when compiling without AMD ROCm / HIP (USE_ROCM=0). */

#include "gpu_grid.h"

extern "C" {

int vina_gpu_available() {
	return 0;
}

int vina_gpu_populate_grids(
	int, int, int,
	float, float, float,
	float, float, float,
	int, int,
	float, float,
	const float*,
	int, int,
	const float*,
	const float*,
	const int*,
	const float*,
	const unsigned char*,
	int, const int*,
	float,
	float,
	float,
	double*
) {
	return -1;
}

int vina_gpu_batch_vina_score(
	int,
	const float*,
	const int*,
	int,
	const int*,
	int,
	const float*,
	double*
) {
	return -1;
}

} // extern "C"
