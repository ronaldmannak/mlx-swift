import math
import random
import unittest
from symmetric_int4 import SymmetricInt4 as Q


class ReferenceTests(unittest.TestCase):
    def test_wire_layout_and_nearest_even(self):
        row = [-7, 7, -1, 1, 0.5, 1.5, -2.5, 3.5] + [0] * 56
        q = Q.encode([row, [0] * 64])
        self.assertEqual(q.weights, bytes.fromhex("79 1f 20 4e") + bytes(60))
        self.assertEqual(q.scales, bytes.fromhex("00 3c 00 3c"))
        self.assertEqual(q.bits_per_weight, 4.25)
        self.assertEqual(q.unpack()[0][:8], [-7, 7, -1, 1, 0, 2, -2, 4])

    def test_scale_boundaries(self):
        q = Q.encode([[7] * 32 + [-14] * 32, [0] * 32 + [2**-24] * 32], 32)
        self.assertEqual(q.scales, bytes.fromhex("00 3c 00 40 00 3c 01 00"))
        self.assertEqual(q.project([1] * 64, [1, 0, 1]), [32 * 2**-24, -224, 32 * 2**-24])
        self.assertEqual(Q.encode([[65504] * 64]).weights, bytes([0x77] * 32))

    def test_random_projection_and_error(self):
        rng = random.Random(20261231)
        for group in (32, 64, 128):
            matrix = [[rng.uniform(-3, 3) for _ in range(2048)] for _ in range(8)]
            x = [rng.gauss(0, 1) for _ in matrix[0]]
            q = Q.encode(matrix, group)
            expected = []
            for row, (values, dequant) in enumerate(zip(matrix, q.unpack())):
                expected.append(math.fsum(a*b for a, b in zip(x, dequant)))
                for i, (w, approx) in enumerate(zip(values, dequant)):
                    self.assertLessEqual(abs(approx-w), .5*q.scale((row*2048+i)//group))
            for a, b in zip(q.project(x), expected):
                self.assertAlmostEqual(a, b, places=10)
            self.assertEqual(q.project(x, [3, 0, 3]), [q.project(x)[i] for i in (3, 0, 3)])

    def test_invalid(self):
        for matrix in ([], [[]], [[1] * 63], [[1]*64, [0]*32], [[math.inf]*64], [[math.nan]*64]):
            with self.assertRaises(ValueError):
                Q.encode(matrix)
        for data, scales in [(bytes(31), b"ab"), (b"\x08"*32, b"ab"), (bytes(32), bytes(2))]:
            with self.assertRaises(ValueError):
                Q(1, 64, 64, data, scales)
        with self.assertRaises(IndexError):
            Q.encode([[1]*64]).project([1]*64, [-1])


if __name__ == "__main__":
    unittest.main()
