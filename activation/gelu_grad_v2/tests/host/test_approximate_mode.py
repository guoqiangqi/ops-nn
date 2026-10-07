#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU tests of the registered Kernel golden against forward GELU autograd."""

import importlib.util
from pathlib import Path
import unittest

from ml_dtypes import bfloat16
import numpy as np
import torch


PATH = Path(__file__).resolve().parents[1] / "assets" / "golden.py"
SPEC = importlib.util.spec_from_file_location("gelu_grad_reference", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
GOLDEN = getattr(MODULE, MODULE.__golden__["kernel"]["gelu_grad_v2"])
DTYPES = (np.float16, bfloat16, np.float32)
VALUES = [-5, -3, -2, -1, -0.25, 0, 0.25, 1, 2, 3, 4, 5]


class ApproximateModeTest(unittest.TestCase):
    def assert_reference(self, dy, x, mode, *, default=False):
        original = (dy.tobytes(), x.tobytes())
        result = GOLDEN(dy, x) if default else GOLDEN(dy, x, approximate=mode)
        forward_input = torch.tensor(x.astype(np.float64), requires_grad=True)
        weight = torch.tensor(dy.astype(np.float64))
        forward = torch.nn.functional.gelu(forward_input, approximate=mode)
        (forward * weight).sum().backward()
        # Preserve the existing none-reference precision for float32 inputs.
        result_dtype = (
            np.dtype(np.float64) if x.dtype == np.dtype(np.float32) else x.dtype
        )
        expected = forward_input.grad.numpy().astype(result_dtype)
        self.assertEqual(result.shape, x.shape)
        self.assertEqual(result.dtype, result_dtype)
        tolerance = {"float16": 8e-4, "bfloat16": 8e-3, "float32": 3e-6}[x.dtype.name]
        np.testing.assert_allclose(
            result.astype(np.float64),
            expected.astype(np.float64),
            rtol=tolerance,
            atol=1e-6,
        )
        self.assertEqual(original, (dy.tobytes(), x.tobytes()))

    def test_both_modes_and_gradient_weights(self):
        for dtype in DTYPES:
            values = np.array(VALUES, dtype=dtype)
            weights = (
                np.ones(12, dtype=dtype),
                np.full(12, -3, dtype=dtype),
                np.linspace(-2.5, 2.5, 12).astype(dtype),
            )
            for mode in ("none", "tanh"):
                for weight in weights:
                    for layout in ("vector", "matrix", "noncontiguous"):
                        x, dy = values, weight
                        if layout == "matrix":
                            x, dy = values.reshape(3, 4), weight.reshape(3, 4)
                        elif layout == "noncontiguous":
                            x, dy = values.reshape(4, 3).T, weight.reshape(4, 3).T
                        with self.subTest(
                            dtype=np.dtype(dtype).name,
                            mode=mode,
                            layout=layout,
                            weight=weight.tolist(),
                        ):
                            self.assert_reference(dy, x, mode)

    def test_default_and_boundary_shapes(self):
        for dtype in DTYPES:
            cases = [
                (np.array(2, dtype=dtype), np.array(-2, dtype=dtype)),
                (np.empty((0, 3), dtype=dtype), np.empty((0, 3), dtype=dtype)),
                (
                    np.ones((1, 2, 1, 3, 1, 1, 1, 2), dtype=dtype),
                    np.array(VALUES, dtype=dtype).reshape(1, 2, 1, 3, 1, 1, 1, 2),
                ),
                (np.zeros(12, dtype=dtype), np.array(VALUES, dtype=dtype)),
                (np.ones(5, dtype=dtype), np.array([-12, -8, 0, 8, 12], dtype=dtype)),
            ]
            for dy, x in cases:
                for mode in ("none", "tanh", "default"):
                    with self.subTest(
                        dtype=np.dtype(dtype).name, mode=mode, shape=x.shape
                    ):
                        self.assert_reference(
                            dy,
                            x,
                            "none" if mode == "default" else mode,
                            default=mode == "default",
                        )

    def test_default_is_exactly_none(self):
        for dtype in DTYPES:
            for shape in ((12,), (3, 4)):
                x = np.array(VALUES, dtype=dtype).reshape(shape)
                dy = np.linspace(-2, 2, 12).astype(dtype).reshape(shape)
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    default = GOLDEN(dy, x)
                    explicit = GOLDEN(dy, x, approximate="none")
                    self.assertEqual(default.dtype, explicit.dtype)
                    self.assertEqual(default.shape, explicit.shape)
                    self.assertEqual(default.tobytes(), explicit.tobytes())


if __name__ == "__main__":
    unittest.main()
