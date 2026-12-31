"""Independent CPU reference for row-grouped symmetric INT4. No MLX dependencies.

A matrix consists of a packed byte plane and an FP16 scale plane, both in
row-major order. The first element occupies the low nibble. Signed two's
complement codes span -7 ... 7. Code -8 is reserved. No bias, no padding.
"""
from dataclasses import dataclass
from math import fsum, isfinite
from struct import pack, unpack_from


def signed(code):
    if code == 8:
        raise ValueError("reserved code -8")
    return code if code < 8 else code - 16


@dataclass(frozen=True)
class SymmetricInt4:
    rows: int
    columns: int
    group: int
    weights: bytes
    scales: bytes

    def __post_init__(self):
        if self.rows < 1 or self.columns < 1 or self.group not in (32, 64, 128) or self.columns % self.group:
            raise ValueError("Expected full groups of 32, 64 or 128 in each row")
        count = self.rows * self.columns
        if len(self.weights) * 2 != count or len(self.scales) != 2 * (count // self.group):
            raise ValueError("Plane length mismatch")
        if any(b & 15 == 8 or b >> 4 == 8 for b in self.weights):
            raise ValueError("Reserved code")
        if not all(0 < self.scale(i) < float("inf") for i in range(count // self.group)):
            raise ValueError("Invalid FP16 scale")

    def scale(self, index):
        return unpack_from("<e", self.scales, index * 2)[0]

    @classmethod
    def encode(cls, matrix, group=64):
        if not matrix or not matrix[0] or group not in (32, 64, 128) or len(matrix[0]) % group:
            raise ValueError("Invalid shape or group")
        packed, scales = bytearray(), bytearray()
        for row in matrix:
            if len(row) != len(matrix[0]) or not all(map(isfinite, row)):
                raise ValueError("Ragged row or nonfinite weight")
            for start in range(0, len(row), group):
                values = row[start:start + group]
                peak = max(map(abs, values))
                if peak > 65504:
                    raise ValueError("Weight outside finite FP16 range")
                # Quantize against the stored scale, including FP16 rounding.
                half = pack("<e", max(2 ** -24, peak / 7) if peak else 1)
                scale = unpack_from("<e", half)[0]
                scales.extend(half)
                codes = [min(7, max(-7, round(x / scale))) & 15 for x in values]
                packed.extend(a | (b << 4) for a, b in zip(codes[::2], codes[1::2]))
        return cls(len(matrix), len(matrix[0]), group, bytes(packed), bytes(scales))

    @property
    def bits_per_weight(self):
        return 8 * (len(self.weights) + len(self.scales)) / (self.rows * self.columns)

    def unpack(self):
        flat = [signed((self.weights[i // 2] >> (4 * (i % 2))) & 15) * self.scale(i // self.group)
                for i in range(self.rows * self.columns)]
        return [flat[i:i + self.columns] for i in range(0, len(flat), self.columns)]

    def project(self, x, selected=None):
        """Compute selected rows of W x without expanding W. Preserve duplicates."""
        if len(x) != self.columns or not all(map(isfinite, x)):
            raise ValueError("Invalid input")
        output = []
        for row in range(self.rows) if selected is None else selected:
            if not 0 <= row < self.rows:
                raise IndexError(row)
            terms = []
            for start in range(0, self.columns, self.group):
                base = row * self.columns + start
                acc = 0.0
                for j in range(0, self.group, 2):
                    pair = self.weights[(base + j) // 2]
                    acc += signed(pair & 15) * x[start + j] + signed(pair >> 4) * x[start + j + 1]
                terms.append(self.scale(base // self.group) * acc)
            output.append(fsum(terms))
        return output
