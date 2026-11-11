#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import unittest

import numpy as np
import torch

from golden import act_ulq_clamp_min_grad_golden, _TorchActUlqClampMinGrad


class DynamicGoldenTest(unittest.TestCase):
    def test_dynamic_formula_and_signed_mask(self):
        for dtype in [np.float16, np.float32]:
            for mask_value, mask_dtype, expected in [(False, bool, 6), (True, bool, 8),
                                                       (-2, dtype, 10)]:
                with self.subTest(dtype=dtype, mask=mask_value):
                    arrays = [np.array([2], dtype), np.array([mask_value], mask_dtype),
                              np.array([3], dtype)]
                    cpu = act_ulq_clamp_min_grad_golden(*arrays)[0]
                    third = _TorchActUlqClampMinGrad()(*map(torch.from_numpy, arrays))[0].numpy()
                    np.testing.assert_array_equal(cpu, [expected])
                    np.testing.assert_array_equal(third, [expected])

    def test_promoted_fp32_keeps_fp64_cancellation(self):
        # These are exactly representable FP32 inputs after TTK promotes them to FP64.
        y = np.ones(3, np.float64)
        mask = np.zeros(3, bool)
        loss = np.array([16777216, 1, -16777216], np.float64)
        actual = act_ulq_clamp_min_grad_golden(y, mask, loss)[0]
        self.assertEqual(actual.dtype, np.dtype("float64"))
        np.testing.assert_array_equal(actual, [1])

    def test_fp16_intermediates_do_not_overflow_before_cancellation(self):
        arrays = [np.array([65504, 65504], np.float16), np.zeros(2, bool),
                  np.array([3, -3], np.float16)]
        cpu = act_ulq_clamp_min_grad_golden(*arrays)[0]
        third = _TorchActUlqClampMinGrad()(*map(torch.from_numpy, arrays))[0].numpy()
        np.testing.assert_array_equal(cpu, [0])
        np.testing.assert_array_equal(third, [0])

    def test_empty_reduction_and_error_propagation(self):
        empty = np.empty((0,), np.float32)
        np.testing.assert_array_equal(act_ulq_clamp_min_grad_golden(empty, empty, empty)[0], [0])
        with self.assertRaises(ValueError):
            act_ulq_clamp_min_grad_golden(np.ones(3, np.float32), np.ones(2, bool), np.ones(3, np.float32))


if __name__ == "__main__":
    unittest.main()
