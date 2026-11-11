# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Algorithm tests; these do not execute or certify the Ascend kernel."""

import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import forward_cache, autograd_weight_gradient, tiled_weight_gradient


class BackwardReferenceTest(unittest.TestCase):
    def test_tail_dtype_and_scaling(self):
        for dtype in (torch.float16, torch.bfloat16):
            for shape in ((1, 1, 1), (7, 13, 9), (129, 17, 257), (3, 4097, 129)):
                n, h, v = shape
                torch.manual_seed(11)
                hidden = (torch.randn(n, h) * 0.1).to(dtype)
                weight = (torch.randn(v, h) * 0.1).to(dtype)
                labels = torch.randint(v, (n,))
                labels[0] = 0
                labels[-1] = v - 1
                maximum, denominator = forward_cache(hidden, weight)
                alpha = torch.tensor(1.0 / 3.5)
                # Both architecture tile sizes must preserve the same mathematical contract.
                a2 = tiled_weight_gradient(
                    hidden,
                    weight,
                    labels,
                    alpha,
                    maximum,
                    denominator,
                    torch.tensor(1.0),
                    token_tile=32,
                )
                a5 = tiled_weight_gradient(
                    hidden,
                    weight,
                    labels,
                    alpha,
                    maximum,
                    denominator,
                    torch.tensor(1.0),
                    token_tile=64,
                )
                torch.testing.assert_close(a2, a5, atol=2e-5, rtol=0.01)
                for upstream in (0.0, 1.0, -2.5):
                    with self.subTest(dtype=dtype, shape=shape, upstream=upstream):
                        alpha, grad = torch.tensor(1.0 / 3.5), torch.tensor(upstream)
                        actual = tiled_weight_gradient(
                            hidden, weight, labels, alpha, maximum, denominator, grad
                        )
                        expected = autograd_weight_gradient(
                            hidden, weight, labels, alpha, grad
                        )
                        # Smoke-test budget for g and final-output rounding, not the formal L2 gate.
                        tolerance = 0.012 if dtype == torch.bfloat16 else 0.002
                        self.assertLessEqual(
                            (actual.float() - expected).abs().max().item(),
                            tolerance * max(1.0, expected.abs().max().item()),
                        )

    def test_chunk_global_alpha(self):
        torch.manual_seed(23)
        hidden = (torch.randn(19, 7) * 0.1).half()
        weight = (torch.randn(11, 7) * 0.1).half()
        labels = torch.randint(11, (19,))
        a, u = torch.tensor(1.0 / 19.0), torch.tensor(-0.75)
        full = autograd_weight_gradient(hidden, weight, labels, a, u)
        parts = [
            autograd_weight_gradient(hidden[i : i + 8], weight, labels[i : i + 8], a, u)
            for i in range(0, 19, 8)
        ]
        torch.testing.assert_close(sum(parts), full, atol=1e-6, rtol=1e-5)

    def test_ignore_index_reference(self):
        torch.manual_seed(43)
        for dtype in [torch.float16, torch.bfloat16]:
            for ignore in [-100, 1, 2**40 + 1, -(2**63)]:
                hidden = (torch.randn(4, 3) * 0.1).to(dtype)
                weight = (torch.randn(5, 3) * 0.1).to(dtype)
                labels = torch.tensor([0, ignore, 2, ignore], dtype=torch.int64)
                maximum, denominator = forward_cache(hidden, weight)
                alpha, grad = torch.tensor(0.5), torch.tensor(-2.5)
                actual = tiled_weight_gradient(
                    hidden,
                    weight,
                    labels,
                    alpha,
                    maximum,
                    denominator,
                    grad,
                    ignore_index=ignore,
                )
                expected = autograd_weight_gradient(
                    hidden, weight, labels, alpha, grad, ignore_index=ignore
                )
                torch.testing.assert_close(
                    actual.float(), expected, atol=0.002, rtol=0.02
                )


if __name__ == "__main__":
    unittest.main()
