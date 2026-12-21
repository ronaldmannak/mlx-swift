// Copyright © 2026 PicoMLX. All rights reserved.

#if canImport(Metal)
    import MLX
    import Testing

    @Test func nestedCommandBufferLimitsEvaluateOnTheCallingThread() {
        var calls = [Int]()
        GPU.withCommandBufferLimits(operations: 400, megabytes: 1 << 20) {
            calls.append(1)
            GPU.withCommandBufferLimits(operations: 20, megabytes: 40) {
                calls.append(2)
                let output = MLXArray([1, 2, 3]) + 1
                asyncEval(output)
                #expect(output.asArray(Int32.self) == [2, 3, 4])
            }
            calls.append(3)
        }
        #expect(calls == [1, 2, 3])
    }
#endif
