# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision and input-contract tests for grouped_matmul_situ_glu_grad."""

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
        "grouped_matmul_situ_glu_grad",
    ),
)

from grouped_matmul_situ_glu_grad import grouped_matmul_situ_glu_grad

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
from grouped_matmul_situ_glu import grouped_matmul_situ_glu

pytestmark = pytest.mark.npu

_ATOL = 2e-2
_RTOL = 2e-2


def _device():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    return torch.device("npu:0")


def _golden(grad_out, down_weight, gate_up, ends, mul_weight, beta, linear_beta):
    m, n = grad_out.shape[0], down_weight.shape[1]
    experts = down_weight.shape[0]
    out = torch.zeros((m, 2, n), dtype=torch.float32)
    mul_grad = torch.zeros((m,), dtype=torch.float32)
    begin = 0
    for expert in range(experts):
        end = ends[expert]
        if end > begin:
            dy_raw = (
                grad_out[begin:end] @ down_weight[expert].transpose(-2, -1)
            ).float()
            gate = gate_up[begin:end, 0].float()
            up = gate_up[begin:end, 1].float()
            if mul_weight is not None:
                dy = dy_raw * mul_weight[begin:end].float().unsqueeze(-1)
            else:
                dy = dy_raw
            gate_clamped = gate.clamp(-8.8, 8.8)
            tanh_gate = torch.tanh(gate_clamped / beta)
            sigmoid_gate = torch.sigmoid(gate_clamped)
            situ_a = beta * tanh_gate * sigmoid_gate
            if linear_beta > 0.0:
                up_clamped = (up / linear_beta).clamp(-8.8, 8.8)
                tanh_up = torch.tanh(up_clamped)
                up_prime = linear_beta * tanh_up
            else:
                tanh_up = None
                up_prime = up
            grad_situ_a = dy * up_prime
            grad_up_prime = dy * situ_a
            grad_gate = (
                grad_situ_a
                * sigmoid_gate
                * (
                    (1.0 - tanh_gate * tanh_gate)
                    + beta * tanh_gate * (1.0 - sigmoid_gate)
                )
            )
            if linear_beta > 0.0:
                grad_up = grad_up_prime * (1.0 - tanh_up * tanh_up)
            else:
                grad_up = grad_up_prime
            if mul_weight is not None:
                mul_grad[begin:end] = (situ_a * up_prime * dy_raw).sum(dim=-1)
            out[begin:end, 0] = grad_gate
            out[begin:end, 1] = grad_up
        begin = end
    return out.to(torch.bfloat16), mul_grad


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
                "kd": 256,
                "n": 128,
                "experts": 2,
                "groups": [64, 64],
                "group_list_type": 0,
                "beta": 1.0,
                "linear_beta": 0.0,
                "use_mul": False,
            },
            id="base",
        ),
        pytest.param(
            {
                "m": 128,
                "kd": 256,
                "n": 128,
                "experts": 2,
                "groups": [64, 128],
                "group_list_type": 1,
                "beta": 1.3,
                "linear_beta": 0.7,
                "use_mul": True,
            },
            id="linear_mul",
        ),
        pytest.param(
            {
                "m": 100,
                "kd": 256,
                "n": 128,
                "experts": 2,
                "groups": [50, 100],
                "group_list_type": 1,
                "beta": 1.0,
                "linear_beta": 0.0,
                "use_mul": True,
            },
            id="cumsum_tail",
        ),
        pytest.param(
            {
                "m": 128,
                "kd": 256,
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
def test_grouped_matmul_situ_glu_grad_precision(spec):
    device = _device()
    torch.manual_seed(20261106)
    m, kd, n, experts = spec["m"], spec["kd"], spec["n"], spec["experts"]
    grad_out = torch.randn(m, kd, dtype=torch.bfloat16, device=device)
    down_weight = torch.randn(experts, n, kd, dtype=torch.bfloat16, device=device)
    gate_up = (torch.randn(m, 2, n, dtype=torch.bfloat16, device=device) * 2.0).clamp(
        -6.0, 6.0
    )
    group_list = torch.tensor(spec["groups"], dtype=torch.int64, device=device)
    mul_weight = (
        torch.rand(m, dtype=torch.float32, device=device) if spec["use_mul"] else None
    )

    actual, actual_mul = grouped_matmul_situ_glu_grad(
        grad_out,
        down_weight,
        gate_up,
        group_list,
        mul_weight=mul_weight,
        beta=spec["beta"],
        linear_beta=spec["linear_beta"],
        group_list_type=spec["group_list_type"],
    )
    torch.npu.synchronize()

    expected, expected_mul = _golden(
        grad_out.cpu(),
        down_weight.cpu(),
        gate_up.cpu(),
        _ends(spec["groups"], spec["group_list_type"]),
        mul_weight.cpu() if mul_weight is not None else None,
        spec["beta"],
        spec["linear_beta"],
    )
    _assert_close(actual.cpu(), expected, "grad_gate_up")
    if mul_weight is None:
        assert actual_mul is None
    else:
        _assert_close(actual_mul.cpu(), expected_mul, "grad_mul")


def test_forward_train_backward_integration():
    """The training forward gate_up order must feed the backward unchanged."""
    device = _device()
    torch.manual_seed(20261106)
    m, k, n, experts = 128, 256, 128, 2
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    weight = torch.randn(experts, 2, n, k, dtype=torch.bfloat16, device=device)
    group_list = torch.tensor([64, 64], dtype=torch.int64, device=device)
    mul_weight = torch.rand(m, dtype=torch.float32, device=device)
    _, gate_up = grouped_matmul_situ_glu(
        x,
        weight,
        group_list,
        mul_weight=mul_weight,
        beta=1.3,
        linear_beta=0.7,
        group_list_type=0,
        return_gate_up=True,
    )
    grad_out = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    down_weight = torch.randn(experts, n, k, dtype=torch.bfloat16, device=device)
    actual, actual_mul = grouped_matmul_situ_glu_grad(
        grad_out,
        down_weight,
        gate_up,
        group_list,
        mul_weight=mul_weight,
        beta=1.3,
        linear_beta=0.7,
        group_list_type=0,
    )
    torch.npu.synchronize()
    expected, expected_mul = _golden(
        grad_out.cpu(),
        down_weight.cpu(),
        gate_up.cpu(),
        [64, 128],
        mul_weight.cpu(),
        1.3,
        0.7,
    )
    _assert_close(actual.cpu(), expected, "grad_gate_up")
    if mul_weight is None:
        assert actual_mul is None
    else:
        _assert_close(actual_mul.cpu(), expected_mul, "grad_mul")


def test_grouped_matmul_situ_glu_grad_inplace():
    """inplace=True writes grad_gate_up over the saved (M,2,N) gate_up."""
    device = _device()
    torch.manual_seed(20261106)
    m, kd, n, experts = 128, 256, 128, 2
    grad_out = torch.randn(m, kd, dtype=torch.bfloat16, device=device)
    down_weight = torch.randn(experts, n, kd, dtype=torch.bfloat16, device=device)
    gate_up_ref = (torch.randn(m, 2, n, dtype=torch.bfloat16, device=device) * 2.0).clamp(
        -6.0, 6.0
    )
    gate_up = gate_up_ref.clone()
    group_list = torch.tensor([64, 64], dtype=torch.int64, device=device)
    mul_weight = torch.rand(m, dtype=torch.float32, device=device)

    actual, actual_mul = grouped_matmul_situ_glu_grad(
        grad_out,
        down_weight,
        gate_up,
        group_list,
        mul_weight=mul_weight,
        beta=1.3,
        linear_beta=0.7,
        group_list_type=0,
        inplace=True,
    )
    torch.npu.synchronize()

    assert actual.data_ptr() == gate_up.data_ptr(), "inplace output must alias gate_up"
    expected, expected_mul = _golden(
        grad_out.cpu(),
        down_weight.cpu(),
        gate_up_ref.cpu(),
        [64, 128],
        mul_weight.cpu(),
        1.3,
        0.7,
    )
    _assert_close(actual.cpu(), expected, "grad_gate_up")
    _assert_close(actual_mul.cpu(), expected_mul, "grad_mul")
    assert not torch.equal(gate_up.cpu(), gate_up_ref.cpu()), "gate_up was not overwritten"


def test_grouped_matmul_situ_glu_grad_input_contract():
    device = _device()
    grad_out = torch.randn(32, 64, dtype=torch.bfloat16, device=device)
    down_weight = torch.randn(2, 32, 64, dtype=torch.bfloat16, device=device)
    gate_up = torch.randn(32, 2, 32, dtype=torch.bfloat16, device=device)
    group_list = torch.tensor([16, 16], dtype=torch.int64, device=device)

    with pytest.raises(TypeError):
        grouped_matmul_situ_glu_grad(grad_out.float(), down_weight, gate_up, group_list)
    with pytest.raises(ValueError):
        grouped_matmul_situ_glu_grad(grad_out, down_weight, gate_up[:, :1, :], group_list)
    with pytest.raises(ValueError):
        grouped_matmul_situ_glu_grad(
            grad_out, down_weight, gate_up, group_list, beta=0.0
        )
    with pytest.raises(ValueError):
        grouped_matmul_situ_glu_grad(
            grad_out, down_weight, gate_up, group_list, group_list_type=2
        )


def test_grouped_matmul_situ_glu_grad_int32_group_list():
    """Kimi/MoonEP emits int32 token counts; the wrapper accepts both dtypes."""
    device = _device()
    torch.manual_seed(20261106)
    m, kd, n, experts = 128, 256, 128, 2
    grad_out = torch.randn(m, kd, dtype=torch.bfloat16, device=device)
    down_weight = torch.randn(experts, n, kd, dtype=torch.bfloat16, device=device)
    gate_up = (torch.randn(m, 2, n, dtype=torch.bfloat16, device=device) * 2).clamp(
        -6.0, 6.0
    )
    group_list = torch.tensor([64, 64], dtype=torch.int32, device=device)
    actual, actual_mul = grouped_matmul_situ_glu_grad(
        grad_out, down_weight, gate_up, group_list, group_list_type=0
    )
    torch.npu.synchronize()
    expected, _ = _golden(
        grad_out.cpu(),
        down_weight.cpu(),
        gate_up.cpu(),
        [64, 128],
        None,
        1.0,
        0.0,
    )
    _assert_close(actual.cpu(), expected, "grad_gate_up")
    assert actual_mul is None
