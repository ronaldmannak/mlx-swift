// Copyright © 2026 PicoMLX. All rights reserved.

#pragma once

#if defined(__APPLE__) && defined(__BLOCKS__)
#ifdef __cplusplus
extern "C" {
#endif
void mlx_metal_with_command_buffer_limits(
    int operations, int megabytes, void (^body)(void) __attribute__((noescape)));
#ifdef __cplusplus
}
#endif
#endif
