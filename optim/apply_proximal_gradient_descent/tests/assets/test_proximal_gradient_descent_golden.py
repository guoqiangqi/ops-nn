# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU regression checks for resource isolation and nonpositive l1 branching."""

import importlib.util
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "proximal_gradient_descent_golden", Path(__file__).with_name("golden.py")
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


@unittest.skipUnless(
    importlib.util.find_spec("tensorflow"), "TensorFlow dependency unavailable"
)
class ProximalGradientDescentGoldenTest(unittest.TestCase):
    def test_nonpositive_l1_uses_direct_update_and_private_resource(self):
        for dtype, output_dtype in [
            (np.float16, np.float16),
            (np.float32, np.float32),
            (np.float64, np.float64),
        ]:
            for l1 in [0.0, -1.0]:
                with self.subTest(dtype=dtype, l1=l1):
                    inputs = [
                        np.array(value, dtype=dtype)
                        for value in ([2, -2], 0.5, l1, 2, [1, -1])
                    ]
                    before = [value.copy() for value in inputs]
                    first = golden.ApplyProximalGradientDescentTestSpec.golden(*inputs)[
                        0
                    ]
                    second = golden.ApplyProximalGradientDescentTestSpec.golden(
                        *inputs
                    )[0]
                    self.assertEqual(first.dtype, np.dtype(output_dtype))
                    np.testing.assert_array_equal(first, [0.75, -0.75])
                    np.testing.assert_array_equal(first, second)
                    for value, original in zip(inputs, before):
                        np.testing.assert_array_equal(value, original)

    def test_positive_l1_soft_thresholds(self):
        inputs = [
            np.array(value, dtype=np.float32)
            for value in ([2, -2, 0.1], 0.5, 1, 0, [1, -1, 0])
        ]
        result = golden.ApplyProximalGradientDescentTestSpec.golden(*inputs)[0]
        np.testing.assert_array_equal(result, [1, -1, 0])

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Torch dependency unavailable"
    )
    def test_three_party_preserves_promote_precision_and_provider_independence(self):
        import torch

        spec = golden.ApplyProximalGradientDescentTestSpec
        for dtype, promoted_dtype, alpha, delta in [
            (np.float16, np.float32, 2**-6, 2**-6),
            (np.float32, np.float64, 2**-12, 2**-13),
        ]:
            with self.subTest(dtype=dtype):
                inputs = [
                    np.array(value, dtype=dtype)
                    for value in ([1, -1], alpha, 0, 0, [delta, -delta])
                ]
                before = [value.copy() for value in inputs]
                enabled = spec.golden(
                    *inputs, golden_mode="Enable", output_dtypes=[np.dtype(dtype).name]
                )
                promoted = spec.golden(
                    *(value.astype(promoted_dtype) for value in inputs),
                    golden_mode="Promote",
                    output_dtypes=[np.dtype(promoted_dtype).name],
                )
                self.assertIsInstance(enabled, list)
                self.assertIsInstance(promoted, list)
                self.assertEqual(len(enabled), 1)
                self.assertEqual(len(promoted), 1)
                self.assertEqual(enabled[0].dtype, np.dtype(dtype))
                self.assertEqual(promoted[0].dtype, np.dtype(promoted_dtype))
                self.assertEqual(promoted[0].shape, inputs[0].shape)
                # The update is below half an original-dtype ULP. Promote must retain it.
                self.assertFalse(
                    np.array_equal(promoted[0], enabled[0].astype(promoted_dtype))
                )

                tensors = [torch.from_numpy(value.copy()) for value in inputs]
                provider = spec.third_party["torch"]()
                with (
                    mock.patch.object(
                        spec,
                        "golden",
                        side_effect=AssertionError("Provider called Golden"),
                    ),
                    mock.patch.object(
                        torch.Tensor,
                        "numpy",
                        side_effect=AssertionError("Provider used NumPy"),
                    ),
                    mock.patch.object(
                        torch.Tensor,
                        "cpu",
                        side_effect=AssertionError("Provider forced CPU"),
                    ),
                ):
                    third_party = provider(*tensors)
                self.assertIsInstance(third_party, list)
                self.assertEqual(len(third_party), 1)
                self.assertIsInstance(third_party[0], torch.Tensor)
                self.assertEqual(third_party[0].dtype, tensors[0].dtype)
                self.assertEqual(third_party[0].device, tensors[0].device)
                np.testing.assert_array_equal(third_party[0].numpy(), enabled[0])
                for value, tensor, original in zip(inputs, tensors, before):
                    np.testing.assert_array_equal(value, original)
                    np.testing.assert_array_equal(tensor.numpy(), original)


if __name__ == "__main__":
    unittest.main()
