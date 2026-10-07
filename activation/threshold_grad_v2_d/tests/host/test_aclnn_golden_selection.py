# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the actual ACLNN golden against the independent CPU ATen kernel."""

import importlib.util
import unittest
from itertools import product
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parents[1] / "assets/golden.py"
SPEC = importlib.util.spec_from_file_location("threshold_selection_golden", SOURCE)
GOLDEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDEN)
FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
INT_DTYPES = (torch.int8, torch.uint8, torch.int32)


def tensor_bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


class ThresholdGoldenSelectionTest(unittest.TestCase):
    def assert_case(self, gradient, features, threshold, control=False):
        value = threshold.item() if isinstance(threshold, torch.Tensor) else threshold
        expected = torch.ops.aten.threshold_backward(gradient, features, value)
        out = torch.full_like(expected, 17)
        saved = [tensor_bytes(t) for t in (gradient, features, out)]
        result = GOLDEN.aclnn_threshold_backward_golden(
            gradient,
            features,
            threshold,
            out,
            testcase_name="host_threshold_controls"
            if control
            else "host_threshold_special",
        )
        self.assertEqual([tensor_bytes(t) for t in (gradient, features, out)], saved)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        actual = result[0]
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, gradient.dtype)
        self.assertEqual(actual.device, gradient.device)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        if actual.is_floating_point():
            meaningful = ~expected.isnan()
            self.assertTrue(
                torch.equal(
                    actual.signbit()[meaningful], expected.signbit()[meaningful]
                )
            )

    def test_nonfinite_and_zero_gradients(self):
        for dtype, layout, tensor_threshold in product(
            FLOAT_DTYPES, ("matrix", "transposed", "broadcast", "rank8"), (False, True)
        ):
            with self.subTest(
                dtype=dtype, layout=layout, tensor_threshold=tensor_threshold
            ):
                gradient = torch.tensor(
                    [
                        float("inf"),
                        -float("inf"),
                        float("nan"),
                        -0.0,
                        0.0,
                        -2.0,
                        3.0,
                        float("nan"),
                    ],
                    dtype=dtype,
                ).repeat(3, 1)
                features = torch.tensor([-1.0, 0.0, 1.0], dtype=dtype).reshape(3, 1)
                if layout == "transposed":
                    gradient = gradient.t()
                    features = features.expand(3, 8).t()
                    self.assertFalse(gradient.is_contiguous())
                elif layout == "rank8":
                    shape = (1, 1, 1, 1, 1, 1, 3, 8)
                    gradient = gradient.reshape(shape)
                    features = features.expand(3, 8).reshape(shape)
                elif layout == "matrix":
                    features = features.expand(3, 8).clone()
                threshold = torch.tensor(0.0, dtype=dtype) if tensor_threshold else 0.0
                self.assert_case(gradient, features, threshold)

    def test_zero_rank_inputs(self):
        for dtype, feature, grad in product(
            FLOAT_DTYPES,
            (-1.0, 0.0, 1.0),
            (float("inf"), -float("inf"), float("nan"), -0.0, 0.0, 2.0),
        ):
            with self.subTest(dtype=dtype, feature=feature, grad=grad):
                self.assert_case(
                    torch.tensor(grad, dtype=dtype),
                    torch.tensor(feature, dtype=dtype),
                    0.0,
                )

    def test_finite_controls_and_empty_tensors(self):
        for dtype, shape, threshold, seed in product(
            FLOAT_DTYPES + INT_DTYPES,
            ((12,), (3, 4), (1, 1, 1, 1, 1, 1, 3, 4), (0, 4)),
            (0, 2, 4),
            (0, 17),
        ):
            with self.subTest(dtype=dtype, shape=shape, threshold=threshold, seed=seed):
                generator = torch.Generator().manual_seed(seed)
                if dtype in FLOAT_DTYPES:
                    gradient = (torch.rand(shape, generator=generator) + 0.25).to(dtype)
                    features = (torch.rand(shape, generator=generator) * 10 - 5).to(
                        dtype
                    )
                else:
                    low = 0 if dtype == torch.uint8 else -5
                    gradient = torch.randint(
                        low, 6, shape, generator=generator, dtype=dtype
                    )
                    features = torch.randint(
                        low, 6, shape, generator=generator, dtype=dtype
                    )
                self.assert_case(gradient, features, threshold, control=True)

    def test_regbase_int64_controls_only_use_zero_threshold(self):
        # Public API accepts int64 only on regbase with threshold == 0.
        for shape, seed in product(
            ((12,), (3, 4), (1, 1, 1, 1, 1, 1, 3, 4), (0, 4)), (0, 17)
        ):
            with self.subTest(shape=shape, seed=seed, threshold=0):
                generator = torch.Generator().manual_seed(seed)
                gradient = torch.randint(
                    -5, 6, shape, generator=generator, dtype=torch.int64
                )
                features = torch.randint(
                    -5, 6, shape, generator=generator, dtype=torch.int64
                )
                self.assert_case(gradient, features, 0, control=True)

    def test_nan_features_keep_gradient_like_the_select_kernel(self):
        for dtype, threshold in product(FLOAT_DTYPES, (0, 2)):
            with self.subTest(dtype=dtype, threshold=threshold):
                gradient = torch.tensor([3, float("inf"), float("nan")], dtype=dtype)
                features = torch.full_like(gradient, float("nan"))
                self.assert_case(gradient, features, threshold)

    def test_low_precision_decimal_threshold_compares_in_float32(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                gradient = torch.tensor([2, 3, 4], dtype=dtype)
                features = torch.tensor([0.8, float("nan"), 1.0], dtype=dtype)
                threshold = torch.tensor(0.8, dtype=torch.float32).item()
                expected = torch.ops.aten.threshold_backward(
                    gradient.float(), features.float(), threshold
                ).to(dtype)
                result = GOLDEN.aclnn_threshold_backward_golden(
                    gradient, features, 0.8, torch.empty_like(gradient)
                )[0]
                torch.testing.assert_close(result, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
