// Copyright © 2026 PicoMLX. All rights reserved.

#if defined(__APPLE__)
#include "include/metal_warmup.h"
#include "mlx/backend/metal/metal.h"

namespace metal = mlx::core::metal;

bool mlx_swift_start_warmup(
    const char* key, const void* bytes, size_t size, const char* pin) {
  if (!key || !bytes || !size || size > (32u << 20) || !pin) {
    return false;
  }
  try {
    return metal::start_warmup(
        key, {std::string(static_cast<const char*>(bytes), size), pin});
  } catch (...) {
    return false;
  }
}

void mlx_swift_stop_warmup() {
  metal::stop_warmup();
}

bool mlx_swift_record_warmup(const char* key) {
  try {
    return key && metal::begin_warmup_recording(key);
  } catch (...) {
    return false;
  }
}

void mlx_swift_finish_warmup(
    void* context,
    void (*receive)(void*, const void*, size_t, const char*)) {
  auto profile = metal::finish_warmup_recording();
  if (receive && !profile.bytes.empty()) {
    receive(context, profile.bytes.data(), profile.bytes.size(), profile.sha256.c_str());
  }
}
#endif
