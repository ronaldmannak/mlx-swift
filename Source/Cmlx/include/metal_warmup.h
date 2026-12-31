// Copyright © 2026 PicoMLX. All rights reserved.
#pragma once

#if defined(__APPLE__)
#include "mlx/c/array.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

bool mlx_swift_prepare_inference(unsigned group);
bool mlx_swift_prepare_inference_hint(unsigned hint, unsigned lane);
bool mlx_swift_prepare_custom_kernel(mlx_array output);
bool mlx_swift_start_warmup(
    const char* key, const void* bytes, size_t size, const char* trusted_sha256);
void mlx_swift_stop_warmup(void);
bool mlx_swift_record_warmup(const char* key);
void mlx_swift_finish_warmup(
    void* context,
    void (*receive)(void*, const void*, size_t, const char*));

#ifdef __cplusplus
}
#endif
#endif
