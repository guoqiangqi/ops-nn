# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regressions for quantization semantics after TTK golden promotion."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


_SPEC_PATH = Path(__file__).resolve().parents[1] / "assets" / "spec.py"
_MODULE_SPEC = importlib.util.spec_from_file_location("qbmm_v3_golden", _SPEC_PATH)
_SPEC = importlib.util.module_from_spec(_MODULE_SPEC)
_MODULE_SPEC.loader.exec_module(_SPEC)


def grouped_reference(a, b, left_scale, right_scale, group_m, group_n, group_k):
    """Sum independently scaled K slices, including broadcast and tail groups."""
    m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
    batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    result = np.zeros(batch + (m, n), dtype=np.float64)
    for start in range(0, k, group_k):
        group = start // group_k
        left = left_scale[..., np.arange(m) // group_m, group]
        right = right_scale[..., group, np.arange(n) // group_n]
        product = np.matmul(
            a[..., start:start + group_k].astype(np.float64),
            b[..., start:start + group_k, :].astype(np.float64),
        )
        result += product * left[..., :, None] * right[..., None, :]
    return result.astype(np.float32)


class E2EGoldenPromotionTest(unittest.TestCase):
    def call_golden(self, values, dtypes, *, promote, **attributes):
        inputs = list(values)
        if promote:
            for i, dtype in enumerate(dtypes[:6]):
                if inputs[i] is None or dtype is None:
                    continue
                if dtype == "float32":
                    inputs[i] = inputs[i].astype(np.float64)
                elif dtype.startswith(("float", "bfloat")) and inputs[i].dtype != np.uint8:
                    inputs[i] = inputs[i].astype(np.float32)
        return _SPEC.TorchNpuQuantMatmulTestSpec.golden(
            *inputs[:3], offset=inputs[3], pertoken_scale=inputs[4], bias=inputs[5],
            tensor_dtypes=dtypes, golden_mode="Promote" if promote else "Enable",
            **attributes,
        )

    def test_perblock_promotion_with_broadcast_and_k_tail(self):
        rng = np.random.default_rng(7)
        for dtype in ("float8_e4m3fn", "float8_e5m2"):
            for group_m in (1, 128):
                with self.subTest(dtype=dtype, group_m=group_m):
                    a = rng.integers(-2, 3, (2, 3, 129)).astype(_SPEC._util.dtype_to_np(dtype))
                    b = rng.integers(-2, 3, (1, 129, 5)).astype(_SPEC._util.dtype_to_np(dtype))
                    left = np.array([1, 2], dtype=np.float32)
                    left = np.broadcast_to(left, (2, (3 + group_m - 1) // group_m, 2))
                    right = np.array([2, 4], dtype=np.float32).reshape(1, 2, 1)
                    expected = grouped_reference(a, b, left, right, group_m, 128, 128)
                    values = [a, b, right, None, left, None]
                    dtypes = (dtype, dtype, "float32", None, "float32", None, "float32")
                    for promote in (False, True):
                        actual = self.call_golden(
                            values, dtypes, promote=promote, output_dtype=6,
                            group_sizes=[group_m, 128, 128],
                        )
                        np.testing.assert_array_equal(actual, expected)

    def test_mx_promotion_with_multi_axis_broadcast_and_k_tail(self):
        rng = np.random.default_rng(11)
        pairs = (
            ("float8_e4m3fn", "float8_e5m2"),
            ("float8_e5m2", "float8_e4m3fn"),
            ("float4_e2m1", "float4_e2m1"),
        )
        for a_dtype, b_dtype in pairs:
            with self.subTest(a_dtype=a_dtype, b_dtype=b_dtype):
                a = rng.integers(-2, 3, (2, 1, 3, 129)).astype(_SPEC._util.dtype_to_np(a_dtype))
                b = rng.integers(-2, 3, (1, 3, 129, 5)).astype(_SPEC._util.dtype_to_np(b_dtype))
                left = np.broadcast_to(np.array([1, 2, 4, 1, 2, 4]), (2, 1, 3, 6))
                right = np.broadcast_to(np.array([4, 2, 1, 4, 2, 1])[:, None], (1, 3, 6, 5))
                expected = grouped_reference(a, b, left, right, 1, 1, 32)
                left_pairs = left.reshape(2, 1, 3, 3, 2).astype(_SPEC._util.np_fp8_e8m0)
                right_pairs = right.reshape(1, 3, 3, 2, 5).swapaxes(-1, -2)
                right_pairs = right_pairs.astype(_SPEC._util.np_fp8_e8m0)
                values = [a, b, right_pairs, None, left_pairs, None]
                dtypes = (a_dtype, b_dtype, "float8_e8m0", None, "float8_e8m0", None, "float32")
                for promote in (False, True):
                    actual = self.call_golden(
                        values, dtypes, promote=promote, output_dtype=6,
                        group_sizes=[1, 1, 32],
                    )
                    np.testing.assert_array_equal(actual, expected)

    def test_floating_bias_keeps_epilogue_placement_after_promotion(self):
        a = np.arange(8, dtype=np.int8).reshape(2, 4) - 3
        b = np.arange(12, dtype=np.int8).reshape(4, 3) - 4
        for bias_dtype, output_dtype, out_code in (
            ("float32", "bfloat16", 15),
            ("bfloat16", "bfloat16", 15),
            ("float16", "float16", 5),
        ):
            for pertoken in (None, np.array([0.5, 2], dtype=np.float32)):
                if bias_dtype == "float16" and pertoken is None:
                    continue
                with self.subTest(bias_dtype=bias_dtype, pertoken=pertoken is not None):
                    scale = np.array([0.5, 1, 2], dtype=np.float32)
                    bias = np.array([7, -3, 11]).astype(_SPEC._util.dtype_to_np(bias_dtype))
                    expected = a.astype(np.int32) @ b.astype(np.int32)
                    expected = expected.astype(np.float32) * scale
                    if pertoken is not None:
                        expected *= pertoken[:, None]
                    expected = (expected + bias.astype(np.float32)).astype(_SPEC._util.dtype_to_np(output_dtype))
                    values = [a, b, scale, None, pertoken, bias]
                    dtypes = ("int8", "int8", "float32", None,
                              "float32" if pertoken is not None else None, bias_dtype, output_dtype)
                    for promote in (False, True):
                        actual = self.call_golden(values, dtypes, promote=promote, output_dtype=out_code)
                        np.testing.assert_array_equal(actual, expected)

    def test_transposed_int4_carrier_unpacks_the_k_axis(self):
        a = np.full((2, 2), 0x11111111, dtype=np.int32)
        b = np.array([[0x22222222] * 2, [0x33333333] * 2, [0x44444444] * 2], dtype=np.int32).T
        values = [a, b, np.ones(3, dtype=np.float32), None, None, None]
        dtypes = ("int32", "int32", "float32", None, None, None, "float16")
        actual = self.call_golden(values, dtypes, promote=True, output_dtype=5, group_sizes=[0, 0, 0])
        np.testing.assert_array_equal(actual, np.array([[32, 48, 64]] * 2, dtype=np.float16))

    def test_int8_customizer_encodes_requant_enable_and_offset(self):
        scale = np.ones(3, dtype=np.int64)
        offset = np.array([-2, 1, 3], dtype=np.float32)
        _SPEC.TorchNpuQuantMatmulTestSpec.customize_inputs(
            np.ones((2, 8), dtype=np.int8), np.ones((8, 3), dtype=np.int8),
            scale, offset=offset, output_dtype=1,
        )
        self.assertTrue(np.all(scale.astype(np.uint64) & np.uint64(1 << 46)))
        np.testing.assert_array_equal(_SPEC._util.u64_to_offset(scale), offset)

    def test_promoted_mx_scales_do_not_convert_packed_fp4_bytes(self):
        # Each 0x22 byte stores two E2M1 values equal to one.
        values = [
            np.full((3, 4), 0x22, dtype=np.uint8),
            np.full((8, 4), 0x22, dtype=np.uint8),
            np.ones((1, 8, 2), dtype=_SPEC._util.np_fp8_e8m0),
            None,
            np.ones((3, 1, 2), dtype=_SPEC._util.np_fp8_e8m0),
            None,
        ]
        dtypes = ("float4_e2m1", "float4_e2m1", "float8_e8m0", None, "float8_e8m0", None, "float32")
        actual = self.call_golden(
            values, dtypes, promote=True, output_dtype=6, group_sizes=[1, 1, 32],
            x1_dtype=296, x2_dtype=296,
        )
        np.testing.assert_array_equal(actual, np.full((3, 8), 8, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
