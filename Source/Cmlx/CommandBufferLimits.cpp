// Copyright © 2026 PicoMLX. All rights reserved.

#if defined(__APPLE__)
#include "mlx/config.h"
#include "include/command_buffer_limits.h"

extern "C" void mlx_metal_with_command_buffer_limits(
    int operations, int megabytes, void (^body)(void) __attribute__((noescape))) {
  auto limits = mlx::core::config::scoped_update({
      {"MLX_MAX_OPS_PER_BUFFER", operations},
      {"MLX_MAX_MB_PER_BUFFER", megabytes},
  });
  body();
}
#endif
