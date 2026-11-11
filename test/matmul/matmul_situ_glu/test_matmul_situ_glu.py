# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision and input-contract tests for matmul_situ_glu."""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch_npu  # noqa: F401

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "samples",
        "matmul",
        "matmul_situ_glu",
    ),
)

from matmul_situ_glu import matmul_situ_glu

pytestmark = pytest.mark.npu

_ATOL = 2e-2
_RTOL = 2e-2


def _device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    return torch.device("npu:0")


def _golden(x, weight, beta, linear_beta):
    gate = x.float() @ weight[0].float().T
    up = x.float() @ weight[1].float().T
    situ_a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta > 0.0:
        up_prime = linear_beta * torch.tanh(up / linear_beta)
    else:
        up_prime = up
    return (situ_a * up_prime).to(torch.bfloat16)


def _assert_close(actual, expected, name):
    assert actual.shape == expected.shape, f"{name} shape mismatch"
    assert actual.dtype == expected.dtype, f"{name} dtype mismatch"
    actual = actual.float()
    expected = expected.float()
    diff = (actual - expected).abs()
    limit = _ATOL * max(1.0, expected.abs().max().item())
    assert diff.max().item() <= limit, (
        f"{name} max|err|={diff.max().item():.6e} > {limit:.6e}"
    )
    ok = (diff <= _ATOL) | (diff <= _RTOL * expected.abs())
    assert ok.float().mean().item() >= 0.99, f"{name} matched ratio < 99%"


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            {
                "m": 128,
                "k": 256,
                "n": 128,
                "beta": 1.3,
                "linear_beta": 0.7,
            },
            id="base",
        ),
        pytest.param(
            {
                "m": 100,
                "k": 128,
                "n": 64,
                "beta": 1.0,
                "linear_beta": 0.0,
            },
            id="tail",
        ),
        pytest.param(
            {
                "m": 128,
                "k": 128,
                "n": 64,
                "beta": 1.0,
                "linear_beta": 0.0,
            },
            id="no_mul_linear",
        ),
    ],
)
def test_matmul_situ_glu_precision(spec):
    device = _device()
    torch.manual_seed(20261106)
    m, k, n = spec["m"], spec["k"], spec["n"]
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.randn(2, n, k, dtype=torch.bfloat16, device=device)
    actual = matmul_situ_glu(
        x,
        weight,
        beta=spec["beta"],
        linear_beta=spec["linear_beta"],
    )
    torch.npu.synchronize()
    expected = _golden(
        x.cpu(),
        weight.cpu(),
        spec["beta"],
        spec["linear_beta"],
    )
    _assert_close(actual.cpu(), expected, "y")


def test_matmul_situ_glu_input_contract():
    device = _device()
    x = torch.randn(32, 64, dtype=torch.bfloat16, device=device)
    weight = torch.randn(2, 32, 64, dtype=torch.bfloat16, device=device)

    with pytest.raises(TypeError):
        matmul_situ_glu(x.float(), weight)
    with pytest.raises(ValueError):
        matmul_situ_glu(x, weight.reshape(1, 64, 64))
    with pytest.raises(ValueError):
        matmul_situ_glu(x, weight, beta=0.0)
