#!/usr/bin/env python3
"""Independent small-shape checks for the TTK X2 per-group golden."""
import os
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import unittest
import numpy as np
import ml_dtypes

from qbmmv3_kernel_golden import QuantBatchMatmulV3TestSpec, u64_to_deq_scale


def encode_scale(values):
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).copy()
    bits &= np.uint32(0xFFFFE000)
    return bits.astype(np.uint64)


def to_nz(matrix, c0):
    rows, cols = matrix.shape[-2:]
    batch = matrix.shape[:-2]
    result = np.zeros(batch + ((cols + c0 - 1) // c0, (rows + 15) // 16, 16, c0),
                      dtype=matrix.dtype)
    for pos in np.ndindex(batch):
        for row in range(rows):
            for col in range(cols):
                result[pos + (col // c0, row // 16, row % 16, col % c0)] = matrix[pos + (row, col)]
    return result


def scalar_reference(a, b, scale, bias, group_k, trans_a=False, trans_b=False):
    a = np.swapaxes(a, -1, -2) if trans_a else a
    b = np.swapaxes(b, -1, -2) if trans_b else b
    batches = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    a = np.broadcast_to(a, batches + a.shape[-2:])
    b = np.broadcast_to(b, batches + b.shape[-2:])
    scale = np.broadcast_to(scale, batches + scale.shape[-2:])
    out = np.zeros(batches + (a.shape[-2], b.shape[-1]), dtype=np.float32)
    for pos in np.ndindex(out.shape):
        batch, row, col = pos[:-2], pos[-2], pos[-1]
        total = np.float32(0)
        for g in range((a.shape[-1] + group_k - 1) // group_k):
            begin, end = g * group_k, min((g + 1) * group_k, a.shape[-1])
            dot = sum(int(a[batch + (row, k)]) * int(b[batch + (k, col)])
                      for k in range(begin, end))
            group = np.float16(np.float32(dot) * np.float32(scale[batch + (g, col)]))
            total = np.float32(total + np.float32(group))
        if bias is not None:
            total = np.float32(total + np.float32(bias[col]))
        out[pos] = np.float16(total)
    return out.astype(np.float16)


def call_golden(a, b, encoded_scale, bias, group_k, trans_a=False, trans_b=False):
    c0 = 64 if b.dtype == ml_dtypes.int4 else 32
    return QuantBatchMatmulV3TestSpec.golden(
        a, to_nz(b, c0), encoded_scale, bias=bias,
        dtype=1, transpose_x1=trans_a, transpose_x2=trans_b,
        group_size=(1 << 32) | (1 << 16) | group_k,
        input_formats=("ND", "FRACTAL_NZ", "ND", "ND", "ND", "ND"),
        input_ori_shapes=(a.shape, b.shape, encoded_scale.shape, None,
                          bias.shape if bias is not None else None, None),
        output_dtypes=("float16",),
    )[0]


class PerGroupGoldenTest(unittest.TestCase):
    def test_a8w8_bidirectional_broadcast_bias(self):
        a = np.arange(2 * 1 * 16 * 128, dtype=np.int32).reshape(2, 1, 16, 128)
        a = ((a * 7) % 7 - 3).astype(np.int8)
        b = np.arange(1 * 3 * 128 * 32, dtype=np.int32).reshape(1, 3, 128, 32)
        b = ((b * 5) % 7 - 3).astype(np.int8)
        scale = np.broadcast_to(
            np.linspace(0.011, 0.049, 2 * 32, dtype=np.float32).reshape(1, 1, 2, 32),
            (1, 3, 2, 32)).copy()
        packed = encode_scale(scale)
        bias = np.linspace(-0.25, 0.25, 32, dtype=np.float16)
        actual = call_golden(a, b, packed, bias, 64)
        expect = scalar_reference(a, b, u64_to_deq_scale(packed), bias, 64)
        np.testing.assert_array_equal(actual, expect)
        self.assertEqual(actual.shape, (2, 3, 16, 32))

    def test_a8w4_transpose_and_odd_k(self):
        m, k, n = 16, 129, 32
        a = ((np.arange(k * m).reshape(k, m) * 3) % 7 - 3).astype(np.int8)
        b = ((np.arange(n * k).reshape(n, k) * 7) % 16 - 8).astype(ml_dtypes.int4)
        packed = encode_scale(np.linspace(0.01, 0.05, 3 * n,
                                          dtype=np.float32).reshape(3, n))
        bias = np.linspace(-0.125, 0.125, n, dtype=np.float16)
        actual = call_golden(a, b, packed, bias, 64, trans_a=True, trans_b=True)
        expect = scalar_reference(a, b, u64_to_deq_scale(packed), bias, 64, True, True)
        np.testing.assert_array_equal(actual, expect)

    def test_scale_prefix_is_exactly_x2_prefix(self):
        a = np.ones((2, 1, 16, 64), dtype=np.int8)
        b = np.ones((1, 3, 64, 32), dtype=np.int8)
        wrong_scale = encode_scale(np.ones((2, 3, 1, 32), dtype=np.float32) * 0.01)
        with self.assertRaisesRegex(ValueError, "scale shape"):
            call_golden(a, b, wrong_scale, None, 64)

    def test_customize_inputs_keeps_pergroup_fp16_finite(self):
        a = np.ones((16, 128), dtype=np.int8)
        b = np.ones((128, 32), dtype=np.int8)
        dummy = np.zeros((2, 32), dtype=np.uint64)
        np.random.seed(1)
        values = QuantBatchMatmulV3TestSpec.customize_inputs(
            a, b, dummy, dtype=1, group_size=(1 << 32) | (1 << 16) | 64,
            output_dtypes=("float16",),
        )
        decoded = u64_to_deq_scale(values[2])
        self.assertTrue(np.all((decoded > 0.009) & (decoded < 0.051)))


if __name__ == "__main__":
    unittest.main()
