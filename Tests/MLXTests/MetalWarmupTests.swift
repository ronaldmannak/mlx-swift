// Copyright © 2026 PicoMLX. All rights reserved.

#if canImport(Metal)
    @_spi(Pico) import MLX
    import Testing
    import Foundation

    @Suite(.serialized)
    struct MetalBindingTests {
        @Test func invalidMetalProfilesLeaveInferenceUsable() {
            let bad = GPU.MetalProfile(data: Data([0]), trustedSHA256: String(repeating: "0", count: 64))
            #expect(GPU.MetalWarmup(key: "test", profile: bad) == nil)
            #expect(GPU.MetalWarmup(key: "test\0suffix", profile: bad) == nil)
            #expect((MLXArray([1, 2]) + 1).asArray(Int32.self) == [2, 3])
        }

        @Test func nonKernelHintFallsBack() async {
            let ready = await GPU.prepareMetalInference(
                including: [], customKernels: [{ MLXArray([1, 2]) }])
            #expect(!ready)
            #expect((MLXArray([1, 2]) + 3).asArray(Int32.self) == [4, 5])
        }

        @Test func builtInMetalHintsCompile() async {
            #expect(await GPU.prepareMetalInference(including: []))
            #expect(await GPU.prepareMetalInference())
            #expect(await GPU.prepareMetalWindowAttention())
        }

        @Test(arguments: GPU.MetalInferenceHint.allCases)
        func individualHintsPreserveResults(_ hint: GPU.MetalInferenceHint) async {
            let activation: @Sendable (MLXArray, MLXArray) -> MLXArray = compile(shapeless: true) { x, gate in
                x * sigmoid(gate)
            }
            func run() -> [Float] {
                let x = MLXArray([Float(2), -3, 5, 7]).asType(.float16)
                let y = activation(x, x)
                return y[MLXArray([UInt32(3), 1, 0])].asArray(Float.self)
            }
            let before = run()
            #expect(await GPU.prepareMetalInference(including: [hint]))
            #expect(run() == before)
        }
    }
#endif
