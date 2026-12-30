// Copyright © 2026 PicoMLX. All rights reserved.
#if defined(__APPLE__) && defined(__BLOCKS__)
#include "include/route_rows.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/c/private/array.h"
#include "mlx/primitives.h"
#include "mlx/config.h"
#include <Block.h>

namespace {
using namespace mlx::core;

struct Handler {
  explicit Handler(mlx_route_block fn) : fn(Block_copy(fn)) {}
  ~Handler() { Block_release(fn); }
  mlx_route_block fn;
};

// The ID input and the row output create the two MLX cross-stream fences.
// Keep the block and storage alive until the scheduled task has finished.
class RouteRows final : public UnaryPrimitive {
 public:
  explicit RouteRows(mlx_route_block fn)
      : UnaryPrimitive(default_stream(Device::cpu)),
        handler_(std::make_shared<Handler>(fn)) {}
  const char* name() const override { return "RouteRows"; }
  void eval_cpu(const std::vector<array>& inputs, array& out) override {
    auto& in = inputs[0];
    out.set_data(allocator::malloc(out.nbytes()));
    cpu::get_command_encoder(stream()).dispatch(
        [src = in.data<uint32_t>(), dst = out.data<uint32_t>(),
         input = in.data_shared_ptr(), output = out.data_shared_ptr(),
         n = in.size(), stride = in.strides().back(), handler = handler_]() {
          if (stride == 1) {
            handler->fn(src, dst, n);
          } else {
            std::vector<uint32_t> ids(n);
            for (size_t i = 0; i < n; ++i) {
              ids[i] = src[i * stride];
            }
            handler->fn(ids.data(), dst, n);
          }
        });
  }
  void eval_gpu(const std::vector<array>&, array&) override {
    throw std::logic_error("RouteRows must run on the CPU stream");
  }
 private:
  std::shared_ptr<Handler> handler_;
};
}

extern "C" void mlx_with_fast_route_fences(
    void (^body)(void) __attribute__((noescape))) {
  auto limits = mlx::core::config::scoped_update({{"MLX_METAL_FAST_SYNCH", 1}});
  body();
}

extern "C" int mlx_route_rows(
    mlx_array *out, mlx_array indices, mlx_route_block body) {
  try {
    auto& x = mlx_array_get_(indices);
    if (!body || !out || x.dtype() != mlx::core::uint32 ||
        x.ndim() != 2 || x.shape(0) != 1 || x.shape(1) == 0) {
      return 1;
    }
    mlx_array_set_(*out, mlx::core::array(
        x.shape(), x.dtype(), std::make_shared<RouteRows>(body), {x}));
    return 0;
  } catch (...) {
    return 1;
  }
}
#endif
