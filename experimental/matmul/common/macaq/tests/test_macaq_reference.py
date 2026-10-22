#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and
# conditions of CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the
# License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A
# PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU checks for the numerical golden used by MACAQ device tests."""

import unittest

import torch

from macaq_reference import (
    check_butterfly_ordering,
    check_precision,
    check_row_precision,
    fp4_codes,
    hadamard_matrix,
    pack_weights,
    quantize_mxfp4,
    rotate_bf16,
)


class MacaqReferenceTest(unittest.TestCase):
    def test_sylvester_ordering_for_every_basis_vector(self):
        check_butterfly_ordering()

    def test_rounding_after_each_butterfly_stage(self):
        torch.manual_seed(17)
        x = torch.randn(4, 32).bfloat16()
        golden = x.clone()
        for stage in range(5):
            groups = golden.reshape(4, -1, 2, 1 << stage)
            a, b = groups[:, :, 0], groups[:, :, 1]
            golden = torch.stack((a + b, a - b), dim=2).reshape(4, 32)
        torch.testing.assert_close(rotate_bf16(x), golden, rtol=0, atol=0)
        self.assertFalse(
            torch.equal(golden, (x.float() @ hadamard_matrix(32)).bfloat16())
        )

    def test_all_signed_midpoints_round_to_even_codes(self):
        values = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        even = torch.tensor([0, 2, 2, 4, 4, 6, 6], dtype=torch.uint8)
        torch.testing.assert_close(fp4_codes(values), even, rtol=0, atol=0)
        torch.testing.assert_close(fp4_codes(-values), even | 8, rtol=0, atol=0)
        torch.testing.assert_close(
            fp4_codes(torch.tensor([0.0, -0.0, 8.0, -8.0])),
            torch.tensor([0, 8, 7, 15], dtype=torch.uint8),
            rtol=0,
            atol=0,
        )

    def test_packed_nibble_order_and_shared_scale(self):
        values = torch.tensor([0.0, -0.5, 1.0, -1.5, 2.0, -3.0, 4.0, -6.0] * 4).reshape(
            1, 32
        )
        packed, scales, decoded = pack_weights(values)
        torch.testing.assert_close(
            packed[0, :4], torch.tensor([0x90, 0xB2, 0xD4, 0xF6], dtype=torch.uint8)
        )
        self.assertEqual(scales.item(), 127)
        torch.testing.assert_close(decoded, values, rtol=0, atol=0)

    def test_zero_and_different_block_scales(self):
        base = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 4)
        blocks = torch.stack((torch.zeros(32), base / 8, -base * 16)).reshape(1, 96)
        _, scales, decoded = pack_weights(blocks)
        torch.testing.assert_close(
            scales, torch.tensor([[0, 124, 131]], dtype=torch.uint8)
        )
        torch.testing.assert_close(decoded, blocks, rtol=0, atol=0)
        torch.testing.assert_close(quantize_mxfp4(blocks), decoded, rtol=0, atol=0)

    def test_precision_gate_rejects_distributed_error(self):
        with self.assertRaises(AssertionError):
            check_precision(torch.full((100,), 1.1), torch.ones(100))

    def test_one_wrong_expert_row_is_not_hidden_by_global_ratio(self):
        golden = torch.ones(1000, 32)
        actual = golden.clone()
        actual[13] += 0.1
        check_precision(actual, golden)
        with self.assertRaises(AssertionError):
            check_row_precision(actual, golden)

    def test_precision_gate_rejects_one_large_outlier(self):
        actual = torch.zeros(1000)
        actual[0] = 1.0
        with self.assertRaises(AssertionError):
            check_precision(actual, torch.zeros(1000))
        self.assertEqual(check_precision(torch.zeros(1000), torch.zeros(1000))[0], 1.0)


if __name__ == "__main__":
    unittest.main()
