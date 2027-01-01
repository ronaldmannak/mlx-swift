// Copyright © 2026 PicoMLX. All rights reserved.

#if canImport(Metal)
    import Cmlx
    import Foundation

    extension GPU {
        /// Additional compiler hints for a single FP16 inference request.
        public enum MetalInferenceHint: UInt32, CaseIterable, Sendable {
            case prefillChecks = 4
            case fusedElementwise = 1
            case windowAttention = 2
            case greedyDecode = 3
        }

        /// Best-effort compiler hints for FP16 inference with affine INT4
        /// weights (group 128) and 128-wide attention. No model or recorded
        /// shaders are needed. A true result means all requested groups compiled.
        /// Metal controls cache retention. Call off the inference critical path.
        @discardableResult
        public static func prepareMetalInference() async -> Bool {
            await prepareMetalInference(including: Set(MetalInferenceHint.allCases))
        }

        /// Always prepare the base kernels. Use an empty set for the original
        /// profile. Keep prefill ahead of decode and at most four workers active.
        @discardableResult
        public static func prepareMetalInference(including hints: Set<MetalInferenceHint>) async -> Bool {
            await prepareMetalInference(including: hints, customKernels: [])
        }

        /// Each builder must create a fresh lazy Metal kernel output on its worker.
        /// Never pass a live inference graph. No arrays are evaluated or retained.
        @_spi(Pico)
        @discardableResult
        public static func prepareMetalInference(
            including hints: Set<MetalInferenceHint>,
            customKernels: [@Sendable () -> MLXArray]
        ) async -> Bool {
            let plans = inferencePlans(custom: !customKernels.isEmpty)
            return await withTaskGroup(of: Bool.self) { tasks in
                for (group, plan) in plans.enumerated() {
                    tasks.addTask {
                        guard !Task.isCancelled else { return false }
                        // Projection checks run during loading. Let their two workers
                        // start alongside the four base groups instead of waiting for one.
                        var ready = group >= 4 || mlx_swift_prepare_inference(UInt32(group))
                        if !customKernels.isEmpty && group == plans.count - 1 {
                            guard Device.defaultDevice().acceleratorType == .metal else {
                                return false
                            }
                            for build in customKernels {
                                guard !Task.isCancelled else { return false }
                                let output = build()
                                let compiled = withExtendedLifetime(output) {
                                    mlx_swift_prepare_custom_kernel(output.ctx)
                                }
                                if !compiled { ready = false }
                            }
                        }
                        for (hint, lane) in plan where hints.contains(hint) {
                            guard !Task.isCancelled else { return false }
                            if !mlx_swift_prepare_inference_hint(hint.rawValue, lane) {
                                ready = false
                            }
                        }
                        return ready
                    }
                }
                var success = true
                for await prepared in tasks {
                    if !prepared { success = false }
                }
                return success
            }
        }

        /// Finish the deferred window stage without repeating the base kernels.
        /// Call after the initial preparation has completed.
        @_spi(Pico)
        @discardableResult
        public static func prepareMetalWindowAttention() async -> Bool {
            await withTaskGroup(of: Bool.self) { tasks in
                for lane: UInt32 in 0 ..< 4 {
                    tasks.addTask {
                        guard !Task.isCancelled else { return false }
                        return mlx_swift_prepare_inference_hint(
                            MetalInferenceHint.windowAttention.rawValue, lane)
                    }
                }
                var ready = true
                for await result in tasks where !result { ready = false }
                return ready
            }
        }

        /// Prepare a fresh lazy verification output only after the window workers finish.
        /// A failed hint leaves normal on-demand compilation available.
        @_spi(Pico)
        @discardableResult
        public static func prepareMetalWindowAttention(
            verification: @Sendable () -> MLXArray
        ) async -> Bool {
            guard await prepareMetalWindowAttention(), !Task.isCancelled,
                Device.defaultDevice().acceleratorType == .metal
            else { return false }
            let output = verification()
            guard !Task.isCancelled else { return false }
            return withExtendedLifetime(output) {
                mlx_swift_prepare_custom_kernel(output.ctx)
            }
        }

        /// Compile early normalization and gates alongside projection checks.
        /// Window masks are only needed after the first chunk, so let greedy
        /// decode go first to avoid a visible pause after the first token.
        private static func inferencePlans(custom: Bool) -> [[(MetalInferenceHint, UInt32)]] {
            guard custom else {
                return (0 ..< 4).map { lane in
                    MetalInferenceHint.allCases.map { ($0, UInt32(lane)) }
                }
            }
            return [
                [(.prefillChecks, 2), (.greedyDecode, 0), (.windowAttention, 0)],
                [(.prefillChecks, 1), (.greedyDecode, 1), (.windowAttention, 1)],
                [(.greedyDecode, 2), (.windowAttention, 2)],
                [(.fusedElementwise, 2), (.greedyDecode, 3), (.windowAttention, 3)],
                // The boolean checks, signed gathers and both normalization graphs
                // are needed before the first transformer block can finish.
                [(.prefillChecks, 0), (.prefillChecks, 3), (.fusedElementwise, 0), (.fusedElementwise, 3)],
                // The last worker compiles the custom projections before the gate.
                [(.fusedElementwise, 1)],
            ]
        }

        /// Contains executable shader source. Store the pin separately in trusted storage.
        public struct MetalProfile: Sendable {
            public let data: Data
            public let trustedSHA256: String

            public init(data: Data, trustedSHA256: String) {
                self.data = data
                self.trustedSHA256 = trustedSHA256
            }
        }

        /// Retain through the requests that should use prepared shaders.
        /// Release off the main actor, since teardown joins the workers.
        public final class MetalWarmup: Sendable {
            private let active: Bool

            public init?(key: String, profile: MetalProfile) {
                guard !key.utf8.contains(0), profile.trustedSHA256.utf8.count == 64,
                    profile.data.withUnsafeBytes({ buffer in
                        mlx_swift_start_warmup(
                            key, buffer.baseAddress, buffer.count, profile.trustedSHA256)
                    })
                else { return nil }
                active = true
            }

            deinit {
                if active { mlx_swift_stop_warmup() }
            }
        }

        /// Only use during trusted, isolated training. The recorder is process-wide.
        public static func beginMetalRecording(key: String) -> Bool {
            !key.utf8.contains(0) && mlx_swift_record_warmup(key)
        }

        public static func finishMetalRecording() -> MetalProfile? {
            var result: MetalProfile?
            withUnsafeMutablePointer(to: &result) { pointer in
                mlx_swift_finish_warmup(pointer) { context, bytes, count, pin in
                    guard let context, let bytes, let pin else { return }
                    context.assumingMemoryBound(to: MetalProfile?.self).pointee = MetalProfile(
                        data: Data(bytes: bytes, count: count),
                        trustedSHA256: String(cString: pin))
                }
            }
            return result
        }
    }
#endif
