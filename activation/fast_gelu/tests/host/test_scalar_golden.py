# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the actual FastGelu golden with scalar and existing tensor inputs."""

import importlib.util
import unittest
from itertools import product
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

SOURCE = Path(__file__).resolve().parents[1] / "assets/golden.py"
SPEC = importlib.util.spec_from_file_location("fast_gelu_scalar_golden", SOURCE)
GOLDEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDEN)
DTYPES = [np.float16, np.float32, bfloat16]
SHAPES = [(1,), (2, 3), (1, 1, 1, 1, 1, 1, 2, 3)]
EPSILON = {"float16": 2**-10, "float32": 2**-23, "bfloat16": 2**-7}


class FastGeluScalarGoldenTest(unittest.TestCase):
    def assert_golden(self, data):
        original = data.tobytes()
        original_shape = data.shape
        values = torch.from_numpy(data.astype(np.float64).reshape(-1))
        # SiLU(1.702*x) / 1.702 is an independent FP64 forward reference.
        expected = (torch.nn.functional.silu(1.702 * values) / 1.702).numpy()
        expected = expected.astype(data.dtype).reshape(original_shape)
        actual = GOLDEN.fast_gelu_golden(data)
        self.assertEqual(actual.dtype, data.dtype)
        self.assertEqual(actual.shape, original_shape)
        np.testing.assert_allclose(
            actual.astype(np.float32),
            expected.astype(np.float32),
            rtol=4 * EPSILON[data.dtype.name],
            atol=1e-6,
        )
        self.assertEqual(data.shape, original_shape)
        self.assertEqual(data.tobytes(), original)
        zeros = expected.astype(np.float32) == 0
        np.testing.assert_array_equal(
            np.signbit(actual[zeros]), np.signbit(expected[zeros])
        )

    def test_zero_dimensional_inputs(self):
        for dtype, value in product(DTYPES, [-6.0, -1.0, -0.0, 0.0, 1.0, 6.0, 20.0]):
            with self.subTest(dtype=np.dtype(dtype).name, value=value):
                self.assert_golden(np.array(value, dtype=dtype))

    def test_existing_shapes_and_layouts(self):
        for dtype, shape, strided, seed in product(
            DTYPES, SHAPES, [False, True], [0, 17, 42]
        ):
            with self.subTest(
                dtype=np.dtype(dtype).name, shape=shape, strided=strided, seed=seed
            ):
                values = np.random.default_rng(seed).uniform(-6, 6, int(np.prod(shape)))
                data = values.astype(dtype)
                if strided:
                    data = np.stack([data, data], axis=1)[:, 0]
                data = data.reshape(shape)
                if strided and data.size > 1:
                    self.assertFalse(data.flags.c_contiguous)
                self.assert_golden(data)

    def test_empty_tensors_preserve_original_shape(self):
        for dtype, shape in product(DTYPES, ((0,), (2, 0))):
            with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                self.assert_golden(np.empty(shape, dtype=dtype))


if __name__ == "__main__":
    unittest.main(verbosity=2)
