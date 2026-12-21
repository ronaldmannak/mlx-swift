// Copyright © 2026 PicoMLX. All rights reserved.

#if canImport(Metal)
    import Cmlx

    extension GPU {
        /// Scope Metal command buffer commit thresholds to synchronous encoding on
        /// the calling thread. The closure must include the call to eval or asyncEval.
        public static func withCommandBufferLimits(
            operations: Int32, megabytes: Int32, _ body: () -> Void
        ) {
            precondition(operations > 0 && megabytes > 0)
            mlx_metal_with_command_buffer_limits(operations, megabytes, body)
        }
    }
#endif
