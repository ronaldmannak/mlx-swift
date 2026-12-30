// Copyright © 2026 PicoMLX. All rights reserved.

#if canImport(Metal)
    import Cmlx
    import Foundation

    extension GPU {
        /// Additional compiler hints for a single FP16 inference request.
        public enum MetalInferenceHint: UInt32, CaseIterable, Sendable {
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
            let stages = MetalInferenceHint.allCases.filter(hints.contains)
            return await withTaskGroup(of: Bool.self) { tasks in
                for group: UInt32 in 0 ..< 4 {
                    tasks.addTask {
                        guard !Task.isCancelled else { return false }
                        var ready = mlx_swift_prepare_inference(group)
                        for hint in stages {
                            guard !Task.isCancelled else { return false }
                            if !mlx_swift_prepare_inference_hint(hint.rawValue, group) {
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
