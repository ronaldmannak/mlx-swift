// Copyright © 2026 PicoMLX. All rights reserved.
#pragma once
#include "mlx/c/array.h"

#if defined(__APPLE__) && defined(__BLOCKS__)
#ifdef __cplusplus
extern "C" {
#endif
// The block is executed on the MLX CPU stream. Do not call MLX from it.
// The pointers are borrowed for the call. Initialize every output row.
typedef void (^mlx_route_block)(const uint32_t *ids, uint32_t *rows, size_t count);
void mlx_with_fast_route_fences(void (^body)(void) __attribute__((noescape)));
int mlx_route_rows(mlx_array *out, mlx_array indices, mlx_route_block body);
#ifdef __cplusplus
}
#endif
#endif
