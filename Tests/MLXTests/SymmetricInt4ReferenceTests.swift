// Copyright © 2026 PicoMLX. All rights reserved.

#if os(macOS) && arch(arm64)
    import Testing

    /// Test-only reader for tools/symmetric_int4.py. Scales are little-endian FP16.
    private struct SymmetricInt4Reference {
        enum Failure: Error { case malformed, invalidInput }
        let columns: Int
        let group: Int
        let weights: [UInt8]
        let scales: [Float]

        init(columns: Int, group: Int, weights: [UInt8], scaleBytes: [UInt8]) throws {
            guard [32, 64, 128].contains(group), columns > 0, columns % group == 0,
                !weights.isEmpty, weights.count % (columns / 2) == 0,
                scaleBytes.count == weights.count / (group / 2) * 2,
                weights.allSatisfy({ $0 & 15 != 8 && $0 >> 4 != 8 })
            else { throw Failure.malformed }
            self.columns = columns
            self.group = group
            self.weights = weights
            let scales = stride(from: 0, to: scaleBytes.count, by: 2).map { i in
                let bits = UInt16(scaleBytes[i]) | (UInt16(scaleBytes[i + 1]) << 8)
                return Float(Float16(bitPattern: bits))
            }
            guard scales.allSatisfy({ $0.isFinite && $0 > 0 }) else { throw Failure.malformed }
            self.scales = scales
        }

        func project(_ x: [Float], rows: [Int]) throws -> [Float] {
            guard x.count == columns, x.allSatisfy({ $0.isFinite }) else {
                throw Failure.invalidInput
            }
            return try rows.map { row in
                guard row >= 0, row < weights.count / (columns / 2) else {
                    throw Failure.invalidInput
                }
                var result: Float = 0
                for k in x.indices {
                    let i = row * columns + k
                    let code = Int(weights[i / 2] >> (4 * (i % 2))) & 15
                    let signed = code < 8 ? code : code - 16
                    result += Float(signed) * scales[i / group] * x[k]
                }
                return result
            }
        }
    }

    @Test func symmetricInt4PythonFixture() throws {
        // The corresponding Python test encodes these two rows from source weights.
        let packed: [UInt8] = [0x79, 0x1f, 0x20, 0x4e] + Array(repeating: 0, count: 60)
        let matrix = try SymmetricInt4Reference(
            columns: 64, group: 64, weights: packed, scaleBytes: [0, 60, 0, 60])
        let x = (1...64).map { Float($0) }
        let output = try matrix.project(x, rows: [1, 0, 1])
        #expect(output == [0, 38, 0])
    }

    @Test func symmetricInt4GroupBoundaries() throws {
        let packed = [UInt8](repeating: 0x77, count: 16) + [UInt8](repeating: 0x99, count: 16)
        let matrix = try SymmetricInt4Reference(
            columns: 64, group: 32, weights: packed, scaleBytes: [0, 60, 0, 64])
        let output = try matrix.project(Array(repeating: 1, count: 64), rows: [0, 0])
        #expect(output == [-224, -224])
    }
#endif
