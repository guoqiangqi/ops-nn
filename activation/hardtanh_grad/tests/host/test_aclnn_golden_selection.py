# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare actual golden entrypoints with CPU forward Hardtanh autograd."""

import importlib.util
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

SOURCE = Path(__file__).resolve().parents[1] / "assets/golden.py"
SPEC = importlib.util.spec_from_file_location("hardtanh_selection_golden", SOURCE)
GOLDEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDEN)
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SHAPES = [(12,), (3, 4), (1, 1, 1, 1, 1, 1, 3, 4)]
BOUNDS = [(-1.0, 1.0), (-2.5, 1.5)]


def numpy_input(tensor):
    if tensor.dtype == torch.bfloat16:
        return tensor.contiguous().view(torch.int16).numpy().view(bfloat16)
    return tensor.numpy()


def shaped_tensor(values, dtype, shape, noncontiguous):
    tensor = torch.tensor(values, dtype=dtype)
    if noncontiguous:
        tensor = torch.stack([tensor, tensor], dim=1)[:, 0]
    return tensor.reshape(shape)


class HardtanhGoldenSelectionTest(unittest.TestCase):
    def assert_case(
        self, features, gradient, lower, upper, scalar_bounds=False, reference=None
    ):
        feature_copy = features.clone()
        gradient_copy = gradient.clone()
        out = torch.full_like(gradient, 17)
        out_copy = out.clone()
        lo = torch.tensor(lower, dtype=features.dtype) if scalar_bounds else lower
        hi = torch.tensor(upper, dtype=features.dtype) if scalar_bounds else upper
        lower = float(np.float32(lo.item() if hasattr(lo, "item") else lo))
        upper = float(np.float32(hi.item() if hasattr(hi, "item") else hi))
        if reference is None:
            reference_input = features.double().detach().requires_grad_(True)
            forward = torch.nn.functional.hardtanh(reference_input, lower, upper)
            reference = torch.autograd.grad(
                forward, reference_input, gradient.double()
            )[0]
            reference = reference.to(gradient.dtype)
        result = GOLDEN.aclnn_hardtanh_backward_golden(
            gradient, features, lo, hi, out, testcase_name="host_selection"
        )
        kernel = GOLDEN.hardtanh_grad_golden(
            numpy_input(features), numpy_input(gradient), min_val=lower, max_val=upper
        )
        self.assertEqual(kernel.dtype, numpy_input(reference).dtype)
        np.testing.assert_array_equal(
            kernel.astype(np.float32), numpy_input(reference).astype(np.float32)
        )
        for actual, saved in [
            (features, feature_copy),
            (gradient, gradient_copy),
            (out, out_copy),
        ]:
            torch.testing.assert_close(actual, saved, rtol=0, atol=0, equal_nan=True)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].dtype, gradient.dtype)
        self.assertEqual(result[0].device, gradient.device)
        self.assertEqual(result[0].shape, gradient.shape)
        torch.testing.assert_close(result[0], reference, rtol=0, atol=0, equal_nan=True)

    def test_nonfinite_gradients_at_finite_features(self):
        cases = product(DTYPES, BOUNDS, SHAPES, [False, True])
        factors = [-0.5, 0, 0.25, 0.5, 0.75, 1, 1.5, 0.25, 0.75, -0.5, 0, 1]
        gradients = [
            np.nan,
            np.inf,
            -np.inf,
            np.nan,
            np.inf,
            -np.inf,
            np.nan,
            4,
            np.nan,
            np.inf,
            np.nan,
            np.nan,
        ]
        for dtype, (lower, upper), shape, noncontiguous in cases:
            with self.subTest(
                dtype=dtype,
                bounds=(lower, upper),
                shape=shape,
                noncontiguous=noncontiguous,
            ):
                features = shaped_tensor(
                    [lower + (upper - lower) * v for v in factors],
                    dtype,
                    shape,
                    noncontiguous,
                )
                gradient = shaped_tensor(gradients, dtype, shape, noncontiguous)
                self.assertEqual(features.is_contiguous(), not noncontiguous)
                self.assert_case(features, gradient, lower, upper)

    def test_finite_controls_and_scalar_parameters(self):
        cases = product(DTYPES, BOUNDS, SHAPES, [False, True], [False, True])
        factors = [-0.5, 0, 0.25, 0.5, 0.75, 1, 1.5, -0.25, 0.125, 0.625, 0.875, 2]
        for dtype, (lower, upper), shape, noncontiguous, scalar_bounds in cases:
            with self.subTest(
                dtype=dtype,
                bounds=(lower, upper),
                shape=shape,
                noncontiguous=noncontiguous,
                scalar_bounds=scalar_bounds,
            ):
                features = shaped_tensor(
                    [lower + (upper - lower) * v for v in factors],
                    dtype,
                    shape,
                    noncontiguous,
                )
                gradient = shaped_tensor(
                    list(range(-6, 6)), dtype, shape, noncontiguous
                )
                self.assert_case(features, gradient, lower, upper, scalar_bounds)

    def test_zero_rank_inputs(self):
        cases = product(DTYPES, [-2, -1, 0, 1, 2], [2, np.nan, np.inf, -np.inf])
        for dtype, value, gradient in cases:
            with self.subTest(dtype=dtype, value=value, gradient=gradient):
                self.assert_case(
                    torch.tensor(value, dtype=dtype),
                    torch.tensor(gradient, dtype=dtype),
                    -1.0,
                    1.0,
                )

    def test_nan_features_retain_gradient_as_kernel_dag_requires(self):
        # The DAG explicitly ORs Compare(NE, x, x) into its Select mask. Do not
        # use forward autograd for this case: its NaN convention differs.
        cases = product(DTYPES, SHAPES, [False, True])
        gradients = [4, np.nan, np.inf, -np.inf, -3, 0] * 2
        for dtype, shape, noncontiguous in cases:
            with self.subTest(dtype=dtype, shape=shape, noncontiguous=noncontiguous):
                features = shaped_tensor([np.nan] * 12, dtype, shape, noncontiguous)
                gradient = shaped_tensor(gradients, dtype, shape, noncontiguous)
                self.assert_case(
                    features, gradient, -1.0, 1.0, reference=gradient.clone()
                )

    def test_decimal_bounds_compare_in_float32(self):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                features = torch.tensor(
                    [0.3, 0.8, 0.25, 0.9, 0.5, float("nan")], dtype=dtype
                )
                gradient = torch.tensor([2, 3, 4, 5, 6, 7], dtype=dtype)
                # NaN self keeps its gradient in the kernel DAG.
                lower = float(np.float32(0.3))
                upper = float(np.float32(0.8))
                values = features.double()
                expected = gradient.clone()
                expected[(values <= lower) | (values >= upper)] = 0
                self.assert_case(features, gradient, 0.3, 0.8, reference=expected)


if __name__ == "__main__":
    unittest.main()
