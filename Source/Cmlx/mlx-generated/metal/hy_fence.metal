// Match MLX's Metal 3.2 threshold for cross-stream fence kernels.
#if __METAL_VERSION__ >= 320
#include "../../mlx/mlx/backend/metal/kernels/fence.metal"
#endif
