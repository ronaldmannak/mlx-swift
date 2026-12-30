// Copyright © 2026 PicoMLX. All rights reserved.

#if canImport(Metal)
    import MLX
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

        @Test func builtInMetalHintsCompile() async {
            #expect(await GPU.prepareMetalInference())
        }
    }
#endif
