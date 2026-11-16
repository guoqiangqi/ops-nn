# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision and input-contract tests for grouped_matmul_situ_glu."""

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
        "grouped_matmul_situ_glu",
    ),
)

from grouped_matmul_situ_glu import (
    grouped_matmul_situ_glu,
    grouped_matmul_situ_glu_infer,
)

pytestmark = pytest.mark.npu

_ATOL = 2e-2
_RTOL = 2e-2


def _device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    return torch.device("npu:0")


def _golden(x, weight, ends, mul_weight, beta, linear_beta):
    m, n = x.shape[0], weight.shape[2]
    experts = weight.shape[0]
    out = torch.zeros((m, n), dtype=torch.float32)
    gate_up = torch.zeros((m, 2, n), dtype=torch.float32)
    begin = 0
    for expert in range(experts):
        end = ends[expert]
        if end > begin:
            x_e = x[begin:end].float()
            gate = x_e @ weight[expert, 0].float().T
            up = x_e @ weight[expert, 1].float().T
            gate_up[begin:end, 0] = gate
            gate_up[begin:end, 1] = up
            situ_a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
            if linear_beta > 0.0:
                up_prime = linear_beta * torch.tanh(up / linear_beta)
            else:
                up_prime = up
            y = situ_a * up_prime
            if mul_weight is not None:
                y = y * mul_weight[begin:end].float().unsqueeze(-1)
            out[begin:end] = y
        begin = end
    return out.to(torch.bfloat16), gate_up.to(torch.bfloat16)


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


def _ends(groups, group_list_type):
    if group_list_type == 1:
        return list(groups)
    total, ends = 0, []
    for count in groups:
        total += count
        ends.append(total)
    return ends


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            {
                "m": 128,
                "k": 256,
                "n": 128,
                "experts": 2,
                "groups": [64, 64],
                "group_list_type": 0,
                "beta": 1.3,
                "linear_beta": 0.7,
                "use_mul": True,
            },
            id="mixed_mul_gate_up",
        ),
        pytest.param(
            {
                "m": 100,
                "k": 256,
                "n": 128,
                "experts": 2,
                "groups": [50, 100],
                "group_list_type": 1,
                "beta": 1.0,
                "linear_beta": 0.0,
                "use_mul": False,
            },
            id="cumsum_tail_no_mul",
        ),
        pytest.param(
            {
                "m": 128,
                "k": 128,
                "n": 64,
                "experts": 1,
                "groups": [128],
                "group_list_type": 0,
                "beta": 1.0,
                "linear_beta": 0.0,
                "use_mul": True,
            },
            id="single_expert",
        ),
        pytest.param(
            {
                "m": 128,
                "k": 256,
                "n": 128,
                "experts": 2,
                "groups": [0, 128],
                "group_list_type": 0,
                "beta": 1.0,
                "linear_beta": 0.0,
                "use_mul": False,
            },
            id="empty_expert",
        ),
    ],
)
def test_grouped_matmul_situ_glu_precision(spec):
    device = _device()
    torch.manual_seed(20261106)
    m, k, n, experts = spec["m"], spec["k"], spec["n"], spec["experts"]
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.randn(experts, 2, n, k, dtype=torch.bfloat16, device=device)
    group_list = torch.tensor(spec["groups"], dtype=torch.int64, device=device)
    mul_weight = (
        torch.rand(m, dtype=torch.float32, device=device) if spec["use_mul"] else None
    )

    result = grouped_matmul_situ_glu(
        x,
        weight,
        group_list,
        mul_weight=mul_weight,
        beta=spec["beta"],
        linear_beta=spec["linear_beta"],
        group_list_type=spec["group_list_type"],
        return_gate_up=True,
    )
    y, gate_up = result
    torch.npu.synchronize()

    ref_y, ref_gate_up = _golden(
        x.cpu(),
        weight.cpu(),
        _ends(spec["groups"], spec["group_list_type"]),
        mul_weight.cpu() if mul_weight is not None else None,
        spec["beta"],
        spec["linear_beta"],
    )
    _assert_close(y.cpu(), ref_y, "y")
    _assert_close(gate_up.cpu(), ref_gate_up, "gate_up")


def test_grouped_matmul_situ_glu_infer_no_gate_up():
    """Inference form returns only y and skips the (M,2,N) cache."""
    device = _device()
    torch.manual_seed(20261106)
    m, k, n, experts = 128, 256, 128, 2
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.randn(experts, 2, n, k, dtype=torch.bfloat16, device=device)
    group_list = torch.tensor([64, 64], dtype=torch.int64, device=device)
    mul_weight = torch.rand(m, dtype=torch.float32, device=device)

    y_infer = grouped_matmul_situ_glu_infer(
        x,
        weight,
        group_list,
        mul_weight=mul_weight,
        beta=1.3,
        linear_beta=0.7,
        group_list_type=0,
    )
    y_train, gate_up = grouped_matmul_situ_glu(
        x,
        weight,
        group_list,
        mul_weight=mul_weight,
        beta=1.3,
        linear_beta=0.7,
        group_list_type=0,
        return_gate_up=True,
    )
    torch.npu.synchronize()

    assert isinstance(y_infer, torch.Tensor)
    assert y_infer.shape == (m, n)
    assert gate_up.shape == (m, 2, n)
    _assert_close(y_infer.cpu(), y_train.cpu(), "y")


def test_grouped_matmul_situ_glu_input_contract():
    device = _device()
    x = torch.randn(32, 64, dtype=torch.bfloat16, device=device)
    weight = torch.randn(1, 2, 32, 64, dtype=torch.bfloat16, device=device)
    group_list = torch.tensor([32], dtype=torch.int64, device=device)

    with pytest.raises(TypeError):
        grouped_matmul_situ_glu(x.float(), weight, group_list)
    with pytest.raises(ValueError):
        grouped_matmul_situ_glu(
            x,
            torch.randn(1, 2, 32, 32, dtype=torch.bfloat16, device=device),
            group_list,
        )
    with pytest.raises(ValueError):
        grouped_matmul_situ_glu(
            x,
            torch.randn(2, 32, 64, dtype=torch.bfloat16, device=device),
            group_list,
        )
    with pytest.raises(ValueError):
        grouped_matmul_situ_glu(x, weight, group_list, beta=0.0)
    with pytest.raises(ValueError):
        grouped_matmul_situ_glu(x, weight, group_list, group_list_type=2)


def test_grouped_matmul_situ_glu_int32_group_list():
    """Kimi/MoonEP emits int32 token counts; the wrapper accepts both dtypes."""
    device = _device()
    torch.manual_seed(20261106)
    m, k, n, experts = 100, 256, 128, 2
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.randn(experts, 2, n, k, dtype=torch.bfloat16, device=device)
    group_list = torch.tensor([50, 100], dtype=torch.int32, device=device)
    result = grouped_matmul_situ_glu(
        x, weight, group_list, group_list_type=1, return_gate_up=True
    )
    torch.npu.synchronize()
    y, gate_up = result
    ref, ref_gate_up = _golden(x.cpu(), weight.cpu(), [50, 100], None, 1.0, 0.0)
    _assert_close(y.cpu(), ref, "y")
    _assert_close(gate_up.cpu(), ref_gate_up, "gate_up")
