// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS) && canImport(Metal)
    import Dispatch
    import Foundation
    import MLX
    import Testing

    /// Run in isolation through tools/bench-projections.py. No opt-in means no MLX work.
    @Suite(.serialized)
    struct ProjectionDispatchBenchmarks {
        private struct Sample: Encodable {
            let projection: String
            let rows, k, n, experts, topK: Int
            let weightSeed, inputSeed: UInt64
            let mode: String
            let groupSize, packedBytes: Int
            let maxAbsoluteError, relativeRMSError, sourceRelativeRMSError: Float
            let elapsedNS: [UInt64]
        }

        private struct Projection {
            let name: String
            let k, n, experts: Int
            var topK: Int { experts == 1 ? 1 : 8 }
        }

        private struct Packed {
            let mode: QuantizationMode
            let group: Int
            let w, scales: MLXArray
            let biases: MLXArray?
            var bytes: Int { w.nbytes + scales.nbytes + (biases?.nbytes ?? 0) }

            init(_ weights: MLXArray, mode: QuantizationMode, group: Int) {
                self.mode = mode
                self.group = group
                (w, scales, biases) = quantized(weights, groupSize: group, bits: 4, mode: mode)
                eval(w, scales)
                if let biases { eval(biases) }
            }

            func unpack() -> MLXArray {
                dequantized(
                    w, scales: scales, biases: biases, groupSize: group, bits: 4,
                    mode: mode, dtype: .float32)
            }
        }

        @Test func sweep() throws {
            let env = ProcessInfo.processInfo.environment
            guard let path = env["MLX_PROJECTION_RESULTS"] else { return }
            try #require(Device.defaultDevice().acceleratorType == .metal)
            let smoke = env["MLX_PROJECTION_SMOKE"] == "1"
            let rows = smoke ? [1, 4] : [1, 2, 3, 4, 6, 8, 16, 32]
            let projections = [
                Projection(name: "dense", k: 2048, n: 2048, experts: 1),
                Projection(name: "gateUp", k: 2048, n: 1024, experts: 16),
                Projection(name: "wide", k: 2048, n: 8192, experts: 1),
                Projection(name: "down", k: 512, n: 2048, experts: 16),
            ]
            var samples = [Sample]()
            for (index, p) in projections.prefix(smoke ? 2 : projections.count).enumerated() {
                let seed = UInt64(8850 + index)
                let shape = p.experts == 1 ? [p.n, p.k] : [p.experts, p.n, p.k]
                let weights = MLXRandom.normal(
                    shape, scale: 1 / Float(p.k).squareRoot(), key: MLXRandom.key(seed)
                ).asType(.float16)
                eval(weights)
                let formats = [
                    Packed(weights, mode: .affine, group: 64),
                    Packed(weights, mode: .mxfp4, group: 32),
                ]
                for m in rows {
                    samples += try measure(
                        p, rows: m, weights: weights, seed: seed, formats: formats,
                        repetitions: smoke ? 3 : 21)
                }
            }
            try JSONEncoder().encode(samples).write(to: URL(fileURLWithPath: path), options: .atomic)
        }

        private func measure(
            _ p: Projection, rows: Int, weights: MLXArray, seed: UInt64, formats: [Packed],
            repetitions: Int
        ) throws -> [Sample] {
            let inputSeed = seed * 100 + UInt64(rows)
            let count = rows * p.topK
            // Down projections have a different activation for each routed expert.
            let inputRows = p.name == "down" ? count : rows
            let x = MLXRandom.normal([inputRows, p.k], key: MLXRandom.key(inputSeed)).asType(.float16)
            let lhs = (0 ..< count).map { inputRows == count ? $0 : $0 / p.topK }
            // Eight distinct, unsorted experts per token with overlap between tokens.
            let rhs: [Int] = (0 ..< count).map { i in
                let first = (i / p.topK) * 3
                return (first + (i % p.topK) * 5) % p.experts
            }
            let tokens = MLXArray(lhs.map { UInt32($0) })
            let experts = MLXArray(rhs.map { UInt32($0) })
            let expanded = x.reshaped([inputRows, 1, p.k])
            eval(x, tokens, experts, expanded)

            func project(_ q: Packed) -> MLXArray {
                if p.experts == 1 {
                    return quantizedMM(
                        x, q.w, scales: q.scales, biases: q.biases, groupSize: q.group,
                        bits: 4, mode: q.mode)
                }
                return gatherQuantizedMM(
                    expanded, q.w, scales: q.scales, biases: q.biases,
                    lhsIndices: tokens, rhsIndices: experts,
                    groupSize: q.group, bits: 4, mode: q.mode)
            }

            // Compute all expert products before indexing, independent of the gather kernel.
            func reference(_ w: MLXArray) -> MLXArray {
                let all = matmul(x.asType(.float32), w.swappedAxes(-1, -2))
                if p.experts == 1 { return all }
                let ids = MLXArray((0 ..< count).map { UInt32(rhs[$0] * inputRows + lhs[$0]) })
                return all.reshaped([-1, p.n]).take(ids, axis: 0).reshaped([count, 1, p.n])
            }

            func relativeRMS(_ output: MLXArray, _ expected: MLXArray) -> Float {
                let delta = output - expected
                return ((delta * delta).mean() / (expected * expected).mean()).item(Float.self)
                    .squareRoot()
            }

            let source = reference(weights.asType(.float32))
            var errors = [(maximum: Float, relative: Float, source: Float)]()
            for q in formats {
                let expected = reference(q.unpack())
                let output = project(q).asType(.float32)
                try #require(output.shape == expected.shape)
                let maximum = MLX.abs(output - expected).max().item(Float.self)
                let relative = relativeRMS(output, expected)
                let fidelity = relativeRMS(output, source)
                try #require(maximum < 0.05 && relative < 0.01 && fidelity.isFinite)
                errors.append((maximum, relative, fidelity))
            }

            // Time fresh, synchronous calls after validation and four warmups per format.
            // Alternate which format goes first to reduce ordering bias.
            var durations = Array(repeating: [UInt64](), count: formats.count)
            for round in 0 ..< (repetitions + 4) {
                for offset in formats.indices {
                    let index = (offset + round) % formats.count
                    let start = DispatchTime.now().uptimeNanoseconds
                    let y = project(formats[index])
                    eval(y)
                    let elapsed = DispatchTime.now().uptimeNanoseconds - start
                    if round >= 4 { durations[index].append(elapsed) }
                }
            }

            return formats.enumerated().map { index, q in
                Sample(
                    projection: p.name, rows: rows, k: p.k, n: p.n, experts: p.experts,
                    topK: p.topK, weightSeed: seed, inputSeed: inputSeed, mode: q.mode.rawValue,
                    groupSize: q.group, packedBytes: q.bytes,
                    maxAbsoluteError: errors[index].maximum,
                    relativeRMSError: errors[index].relative,
                    sourceRelativeRMSError: errors[index].source, elapsedNS: durations[index])
            }
        }
    }
#endif
