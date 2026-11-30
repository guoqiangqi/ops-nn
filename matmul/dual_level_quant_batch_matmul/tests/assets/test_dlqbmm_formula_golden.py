"""CPU checks for the independent formula golden; run with unittest.

The oracle evaluates one scalar term per K element, with math.fsum. It does
not use the golden's block loops, NZ decoder, or any old operator golden.
"""

import importlib.util
import math
import unittest

import numpy as np

from dlqbmm_formula_golden import (
    DualLevelQuantBatchMatmulTestSpec,
    decode_e8m0,
    decode_fp4_packed,
    formula_reference,
)


def scalar_oracle(inputs, g0, g1):
    a, b, a0, a1, b0, b1, bias = inputs
    result = np.empty((a.shape[0], b.shape[0]), dtype=np.float64)
    for m in range(a.shape[0]):
        for n in range(b.shape[0]):
            terms = []
            for k in range(a.shape[1]):
                j = k // g1
                terms.append(float(a[m, k]) * float(b[n, k]) *
                             float(a0[m, k // g0]) * float(b0[k // g0, n]) *
                             float(a1[m, j // 2, j % 2]) * float(b1[n, j // 2, j % 2]))
            result[m, n] = math.fsum(terms) + (0.0 if bias is None else float(bias[n]))
    return result


def case(m, n, k, g0=512, g1=32, with_bias=True):
    rng = np.random.default_rng(8371 + k)
    fp4_values = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6])
    pairs = (k + 2 * g1 - 1) // (2 * g1)
    groups = (k + g0 - 1) // g0
    return [rng.choice(fp4_values, (m, k)), rng.choice(fp4_values, (n, k)),
            rng.uniform(-2, 2, (m, groups)).astype(np.float32),
            np.exp2(rng.integers(-3, 4, (m, pairs, 2))).astype(np.float32),
            rng.uniform(-2, 2, (groups, n)).astype(np.float32),
            np.exp2(rng.integers(-3, 4, (n, pairs, 2))).astype(np.float32),
            rng.normal(size=n).astype(np.float32) if with_bias else None]


def pack_nz_by_coordinates(matrix, padding=np.nan):
    # Coordinate construction is deliberately independent of transpose/reshape.
    n, k = matrix.shape
    nz = np.full(((k + 63) // 64, (n + 15) // 16, 16, 64), padding, dtype=np.float64)
    for row in range(n):
        for col in range(k):
            nz[col // 64, row // 16, row % 16, col % 64] = matrix[row, col]
    return nz


class FormulaGoldenTests(unittest.TestCase):
    def test_hand_calculated_two_levels_and_bias(self):
        result = formula_reference(
            np.ones((1, 6)), np.ones((1, 6)), np.array([[2., 3.]]),
            np.array([[[1., 2.], [3., np.nan]]]), np.array([[7.], [11.]]),
            np.array([[[4., 5.], [6., np.nan]]]), np.array([5.]),
            level0_group_size=4, level1_group_size=2)
        # 2*7*(2*1*4 + 2*2*5) + 3*11*(2*3*6) + 5 = 1585.
        np.testing.assert_array_equal(result, [[1585.]])

    def test_scalar_oracle_at_group_boundaries(self):
        for k in (1, 2, 30, 32, 33, 58, 64, 66, 510, 512, 514, 576, 798, 1024, 1058):
            for with_bias in (False, True):
                with self.subTest(k=k, bias=with_bias):
                    inputs = case(3, 5, k, with_bias=with_bias)
                    expected = scalar_oracle(inputs, 512, 32)
                    np.testing.assert_allclose(formula_reference(*inputs), expected, rtol=2e-13, atol=2e-10)

    def test_level1_global_pair_lane_with_odd_groups_per_level0(self):
        inputs = case(2, 3, 16, g0=6, g1=2)
        np.testing.assert_allclose(
            formula_reference(*inputs, level0_group_size=6, level1_group_size=2),
            scalar_oracle(inputs, 6, 2), rtol=2e-13, atol=1e-10)

    def test_nz_padding_and_unused_scale_lane_are_ignored(self):
        for k in (2, 30, 58, 514):
            with self.subTest(k=k):
                inputs = case(3, 17, k)
                groups1 = (k + 31) // 32
                if groups1 % 2:
                    inputs[3][:, -1, 1] = np.nan
                    inputs[5][:, -1, 1] = np.nan
                expected = scalar_oracle(inputs, 512, 32)
                inputs[1] = pack_nz_by_coordinates(inputs[1])
                outputs = DualLevelQuantBatchMatmulTestSpec.golden(
                    *inputs, input_formats=("ND", "FRACTAL_NZ"),
                    input_ori_shapes=((3, k), (17, k)), output_dtypes=("float64",))
                self.assertIsInstance(outputs, list)
                self.assertEqual(len(outputs), 1)
                np.testing.assert_allclose(outputs[0], expected, rtol=2e-13, atol=2e-10)

    def test_output_tile_boundaries_and_no_input_mutation(self):
        inputs = case(129, 257, 2)
        original = [value.copy() for value in inputs]
        actual = formula_reference(*inputs)
        np.testing.assert_allclose(actual, scalar_oracle(inputs, 512, 32), rtol=2e-13, atol=2e-10)
        for before, after in zip(original, inputs):
            np.testing.assert_array_equal(before, after)

    def test_bias_added_once_and_zero_scale(self):
        inputs = case(2, 3, 1058)
        inputs[2][:] = 0
        np.testing.assert_array_equal(formula_reference(*inputs), np.broadcast_to(inputs[-1], (2, 3)))

    def test_negative_scale_and_cancellation(self):
        inputs = [np.ones((1, 1024)), np.ones((1, 1024)), np.array([[1., -1.]]),
                  np.ones((1, 16, 2)), np.ones((2, 1)), np.ones((1, 16, 2)), np.array([3.25])]
        np.testing.assert_array_equal(formula_reference(*inputs), [[3.25]])

    def test_fp16_and_promoted_outputs(self):
        inputs = case(2, 3, 58)
        reference = formula_reference(*inputs)
        inputs[1] = pack_nz_by_coordinates(inputs[1])
        for output in ("float16", "float32", "float64"):
            actual = DualLevelQuantBatchMatmulTestSpec.golden(*inputs, output_dtypes=(output,))[0]
            self.assertEqual(actual.dtype, np.dtype(output))
            np.testing.assert_array_equal(actual, reference.astype(output))
        np.testing.assert_array_equal(DualLevelQuantBatchMatmulTestSpec.golden(*inputs)[0],
                                      reference.astype(np.float16))

    @unittest.skipUnless(importlib.util.find_spec("ml_dtypes"), "ml_dtypes is not installed")
    def test_bfloat16_rounding_and_promote_override(self):
        import ml_dtypes
        inputs = [np.ones((1, 1)), np.ones((1, 1)), np.ones((1, 1)),
                  np.ones((1, 1, 2)), np.ones((1, 1)), np.ones((1, 1, 2)), np.array([2.**-8])]
        inputs[1] = pack_nz_by_coordinates(inputs[1])
        actual = DualLevelQuantBatchMatmulTestSpec.golden(*inputs, dtype=27)[0]
        self.assertEqual(actual.dtype, np.dtype(ml_dtypes.bfloat16))
        np.testing.assert_array_equal(actual.astype(np.float64), [[1.]])  # ties to even
        promoted = DualLevelQuantBatchMatmulTestSpec.golden(*inputs, dtype=27, output_dtypes=("float64",))[0]
        np.testing.assert_array_equal(promoted, [[1. + 2.**-8]])

    @unittest.skipUnless(importlib.util.find_spec("en_dtypes"), "en_dtypes is not installed")
    def test_native_fp4_e8m0_dtypes(self):
        import en_dtypes
        inputs = case(3, 5, 66)
        expected = formula_reference(*inputs)
        for index in (0, 1):
            inputs[index] = inputs[index].astype(en_dtypes.float4_e2m1)
        for index in (3, 5):
            inputs[index] = inputs[index].astype(en_dtypes.float8_e8m0)
        np.testing.assert_allclose(formula_reference(*inputs), expected, rtol=2e-13, atol=2e-10)

    @unittest.skipUnless(importlib.util.find_spec("ml_dtypes"), "ml_dtypes is not installed")
    def test_ml_dtypes_fp4_e8m0_and_nz(self):
        import ml_dtypes
        inputs = case(3, 5, 66)
        expected = scalar_oracle(inputs, 512, 32)
        inputs[0] = inputs[0].astype(ml_dtypes.float4_e2m1fn)
        inputs[1] = pack_nz_by_coordinates(inputs[1], padding=0).astype(ml_dtypes.float4_e2m1fn)
        for index in (3, 5):
            inputs[index] = inputs[index].astype(ml_dtypes.float8_e8m0fnu)
        actual = DualLevelQuantBatchMatmulTestSpec.golden(*inputs, output_dtypes=("float64",))[0]
        np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-10)

    def test_all_fp4_codes_and_nibble_order(self):
        packed = np.array([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=np.uint8)
        expected = np.array([[0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]])
        np.testing.assert_array_equal(decode_fp4_packed(packed), expected)
        np.testing.assert_array_equal(decode_fp4_packed(packed.view(np.int8)), expected)
        self.assertTrue(np.signbit(decode_fp4_packed(packed)[0, 8]))

    def test_e8m0_extremes(self):
        codes = np.array([0, 1, 126, 127, 128, 254, 255], dtype=np.uint8)
        expected = np.array([2.**-127, 2.**-126, .5, 1., 2., 2.**127, np.nan])
        np.testing.assert_array_equal(decode_e8m0(codes), expected)
        np.testing.assert_array_equal(decode_e8m0(codes.view(np.int8)), expected)

    def test_invalid_shapes_encodings_attributes(self):
        inputs = case(2, 3, 58)
        for index, replacement in ((0, np.ones((2, 0))), (1, np.ones((3, 60))),
                                   (2, np.ones((2, 2))), (3, np.ones((2, 2, 2))),
                                   (4, np.ones((3, 1))), (5, np.ones((3, 2))),
                                   (6, np.ones((1, 3)))):
            bad = inputs.copy()
            bad[index] = replacement
            with self.subTest(index=index), self.assertRaises(ValueError):
                formula_reference(*bad)
        for g0, g1 in ((0, 32), (512, -1), (33, 32), (512.5, 32), (True, 1)):
            with self.subTest(groups=(g0, g1)), self.assertRaises(ValueError):
                formula_reference(*inputs, level0_group_size=g0, level1_group_size=g1)
        for attrs in ({"transpose_x1": True}, {"transpose_x2": False}, {"dtype": 999},
                      {"level0_group_size": 256}, {"level1_group_size": 16},
                      {"input_ori_shapes": ((2, 58), (3, 64))}, {"output_dtypes": ("int32",)}):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                nz_inputs = inputs.copy()
                nz_inputs[1] = pack_nz_by_coordinates(inputs[1])
                DualLevelQuantBatchMatmulTestSpec.golden(*nz_inputs, **attrs)
        with self.assertRaises(ValueError):
            DualLevelQuantBatchMatmulTestSpec.golden(*inputs)
        with self.assertRaises(ValueError):
            nz_inputs = inputs.copy()
            nz_inputs[1] = pack_nz_by_coordinates(inputs[1])
            DualLevelQuantBatchMatmulTestSpec.golden(
                *nz_inputs, input_formats=("ND", "ND"))
        inputs[0] = np.ones((2, 58), dtype=np.uint8)
        with self.assertRaises(TypeError):
            formula_reference(*inputs)


if __name__ == "__main__":
    unittest.main()
