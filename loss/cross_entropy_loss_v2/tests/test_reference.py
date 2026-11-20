# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import importlib.util
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location(
    "ce_golden", Path(__file__).with_name("assets") / "golden.py"
)
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)


def test_reference_analytic_and_ignore():
    x = torch.zeros(3, 7)
    target = torch.tensor([1, -100, 6])
    loss, lse, dx = golden.reference(x, target, torch.ones(3))
    torch.testing.assert_close(loss[[0, 2]], torch.full((2,), 7.0).log())
    assert loss[1] == 0 and not dx[1].any()
    torch.testing.assert_close(dx[[0, 2]].sum(1), torch.zeros(2), atol=1e-7, rtol=0)
    assert lse.dtype == torch.float32


def test_reference_finite_difference():
    torch.manual_seed(42)
    x = torch.randn(2, 5, dtype=torch.float64)
    target = torch.tensor([0, 4])
    p = torch.randn_like(x)

    def objective(z):
        return (torch.logsumexp(z, dim=1) - z[torch.arange(2), target]).sum()

    epsilon = 1e-5
    _, _, grad = golden.reference(x, target, torch.ones(2))
    actual = (objective(x + epsilon * p) - objective(x - epsilon * p)) / (2 * epsilon)
    torch.testing.assert_close(actual, (grad * p).sum(), atol=1e-8, rtol=1e-8)


def test_reference_empty_and_output_dtype():
    assert (
        golden.reference(torch.empty(0, 7), torch.empty(0, dtype=torch.long))[0].numel()
        == 0
    )
    loss, _ = golden.reference(
        torch.zeros(1, 7, dtype=torch.bfloat16), torch.tensor([0])
    )
    assert loss.dtype == torch.bfloat16
    assert torch.equal(loss, torch.tensor([7.0]).log().bfloat16())
