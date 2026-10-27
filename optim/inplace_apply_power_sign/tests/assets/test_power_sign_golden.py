# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Small CPU checks for the TensorFlow resource Golden's state and precision."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "power_sign_golden", Path(__file__).with_name("golden.py")
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


@unittest.skipUnless(
    importlib.util.find_spec("tensorflow"), "TensorFlow dependency unavailable"
)
class PowerSignGoldenTest(unittest.TestCase):
    def inputs(self, dtype):
        return [
            np.array(value, dtype=dtype)
            for value in ([1, -2], [0.5, -0.5], 0.25, 0.0, 0.1, 0.5, [2, -4])
        ]

    def test_resource_updates_are_private_repeatable_and_preserve_output_dtype(
        self,
    ):
        for dtype, output_dtype in [
            (np.float16, np.float16),
            (np.float32, np.float32),
            (np.float64, np.float64),
        ]:
            with self.subTest(dtype=dtype):
                inputs = self.inputs(dtype)
                before = [value.copy() for value in inputs]
                first = golden.InplaceApplyPowerSignTestSpec.golden(*inputs)
                second = golden.InplaceApplyPowerSignTestSpec.golden(*inputs)
                for actual, repeated, expected in zip(
                    first, second, ([0.5, -1], [1.25, -2.25])
                ):
                    self.assertEqual(actual.dtype, np.dtype(output_dtype))
                    np.testing.assert_array_equal(actual, repeated)
                    np.testing.assert_array_equal(actual, expected)
                for value, original in zip(inputs, before):
                    np.testing.assert_array_equal(value, original)

    def test_final_cast_rounds_finite_values_and_preserves_overflow(self):
        inputs = [
            np.zeros(2, dtype=np.float16),
            np.zeros(2, dtype=np.float16),
            np.array(1.5, dtype=np.float16),
            np.array(0, dtype=np.float16),
            np.array(0, dtype=np.float16),
            np.array(0, dtype=np.float16),
            np.array([1.001, 65504], dtype=np.float16),
        ]
        with np.errstate(over="ignore"):
            actual_var, actual_m = golden.InplaceApplyPowerSignTestSpec.golden(*inputs)
            expected = np.array([-1.50146484375, -98256], dtype=np.float16)
        self.assertEqual(actual_var.dtype, np.dtype(np.float16))
        np.testing.assert_array_equal(actual_var, expected)
        self.assertTrue(np.isneginf(actual_var[1]))
        np.testing.assert_array_equal(actual_m, inputs[6])

    def test_mixed_dtypes_and_broadcast_shapes_fail(self):
        inputs = self.inputs(np.float32)
        inputs[2] = inputs[2].astype(np.float64)
        with self.assertRaises(ValueError):
            golden.InplaceApplyPowerSignTestSpec.golden(*inputs)
        inputs = self.inputs(np.float32)
        inputs[6] = inputs[6].reshape(1, 2)
        with self.assertRaises(ValueError):
            golden.InplaceApplyPowerSignTestSpec.golden(*inputs)
        inputs = self.inputs(np.float32)
        inputs[2] = inputs[2].reshape(1, 1)
        with self.assertRaises(ValueError):
            golden.InplaceApplyPowerSignTestSpec.golden(*inputs)


if __name__ == "__main__":
    unittest.main()
