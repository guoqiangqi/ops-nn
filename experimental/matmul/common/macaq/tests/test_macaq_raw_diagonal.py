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
"""Check raw diagonal normalization and updates on a nondefault NPU stream."""

import unittest

import ascend_ops_nn
import torch
import torch_npu

from macaq_reference import pack_weights, quantize_mxfp4, rotate_bf16

ascend_ops_nn.__name__
torch_npu.__name__


class RawDiagonalTest(unittest.TestCase):
    def run_diagonal_updates(self, grouped):
        torch.manual_seed(73)
        k, n = (768, 2560) if grouped else (512, 2048)
        experts = 2 if grouped else 1
        rows = torch.ops.ascend_ops_nn.macaq_w4a4_grouped_align(k) if grouped else 16
        x_cpu = (torch.randn(experts * rows, k) * 0.05).bfloat16()
        weights = (torch.randn(experts, n, k) * 0.05).bfloat16()
        encoded = [pack_weights(w) for w in weights]
        packed = torch.stack([item[0] for item in encoded]).npu()
        scales = torch.stack([item[1] for item in encoded]).npu()
        x = x_cpu.npu()
        d = torch.empty((experts, k), dtype=torch.bfloat16, device=x.device)
        routes = torch.arange(experts, dtype=torch.int32).repeat_interleave(rows).npu()
        out = torch.empty((experts * rows, n), dtype=torch.bfloat16, device=x.device)
        base = (
            torch.exp2(torch.linspace(-8, 8, experts * k))
            .reshape(experts, k)
            .bfloat16()
        )
        base[:, ::2].neg_()
        diagonals = [base, base.flip(-1).contiguous(), (base * -0.75).bfloat16()]
        # Complete fixture transfers before consuming them on another stream.
        torch.npu.synchronize()
        previous = torch.npu.current_stream()
        stream = torch.npu.Stream()
        references = []
        with torch.npu.stream(stream):
            for diagonal in diagonals:
                expected = []
                for expert in range(experts):
                    dn = (diagonal[expert].float() * (32**-0.5)).bfloat16()
                    activations = rotate_bf16(
                        x_cpu[expert * rows : (expert + 1) * rows] * dn
                    ).reshape(rows, k)
                    expected.append(
                        (
                            quantize_mxfp4(activations.float()) @ encoded[expert][2].T
                        ).bfloat16()
                    )
                expected = torch.cat(expected)
                references.append(expected)
                d.copy_(diagonal)
                if grouped:
                    torch.ops.ascend_ops_nn.macaq_w4a4_grouped_matmul(
                        x, d, packed, scales, routes, out
                    )
                else:
                    torch.ops.ascend_ops_nn.macaq_w4a4_matmul(
                        x, d[0], packed[0], scales[0], out
                    )
                torch.testing.assert_close(
                    out.cpu(), expected, rtol=1 / 128, atol=1 / 128
                )
        self.assertEqual(torch.npu.current_stream(), previous)
        self.assertFalse(torch.equal(references[0], references[1]))

    def test_dense_updated_raw_diagonal(self):
        self.run_diagonal_updates(False)

    def test_grouped_updated_raw_diagonal(self):
        self.run_diagonal_updates(True)


if __name__ == "__main__":
    unittest.main()
