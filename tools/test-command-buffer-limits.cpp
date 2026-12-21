// Copyright © 2026 PicoMLX. All rights reserved.

// From the repository root on macOS with submodules checked out:
// xcrun clang++ -std=c++20 -fblocks -ISource/Cmlx/mlx -ISource/Cmlx/include \
//   tools/test-command-buffer-limits.cpp Source/Cmlx/CommandBufferLimits.cpp \
//   Source/Cmlx/mlx/mlx/config.cpp -o /tmp/command-buffer-test && /tmp/command-buffer-test
#include "command_buffer_limits.h"
#include "mlx/config.h"
#include <cassert>
#include <thread>

using namespace mlx::core;

static int operations() {
  return config::get_cached(
      config::MLX_MAX_OPS_PER_BUFFER, "MLX_MAX_OPS_PER_BUFFER", 50);
}

static int megabytes() {
  return config::get_cached(
      config::MLX_MAX_MB_PER_BUFFER, "MLX_MAX_MB_PER_BUFFER", 50);
}

int main() {
  const int ops = operations();
  const int mb = megabytes();
  bool ran = false;
  bool* called = &ran;
  mlx_metal_with_command_buffer_limits(400, 1 << 20, ^{
    *called = true;
    assert(operations() == 400 && megabytes() == (1 << 20));
    mlx_metal_with_command_buffer_limits(120, 80, ^{
      assert(operations() == 120 && megabytes() == 80);
    });
    assert(operations() == 400 && megabytes() == (1 << 20));
    std::thread other([=] { assert(operations() == ops && megabytes() == mb); });
    other.join();
  });
  assert(ran && operations() == ops && megabytes() == mb);
}
