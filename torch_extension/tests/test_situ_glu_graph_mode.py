# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch
import torch_npu  # noqa: must import before torchair
import torchair
import cann_ops_nn.ops  # noqa: registers schemas + GE converters

from utils.common import compare_results


# ---------------------------------------------------------------------------
# CPU golden references
# ---------------------------------------------------------------------------
def situ_glu_cpu(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True):
    d = x.shape[dim] // 2
    left, right = x.split(d, dim=dim)
    if activate_left:
        gate, up = left, right
    else:
        gate, up = right, left
    gate = gate.to(torch.float32)
    up = up.to(torch.float32)
    situ_a = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta is not None and linear_beta > 0:
        up = linear_beta * torch.tanh(up / linear_beta)
    return (situ_a * up).to(x.dtype)


def situ_glu_grad_cpu(grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True):
    d = x.shape[dim] // 2
    left, right = x.split(d, dim=dim)
    if activate_left:
        gate, up = left, right
    else:
        gate, up = right, left
    gate = gate.to(torch.float32)
    up = up.to(torch.float32)
    grad_y = grad_y.to(torch.float32)
    t = torch.tanh(gate / beta)
    s = torch.sigmoid(gate)
    situ_a = beta * t * s
    up_prime = linear_beta * torch.tanh(up / linear_beta) if linear_beta > 0 else up
    grad_situ_a = grad_y * up_prime
    grad_up_prime = grad_y * situ_a
    grad_gate = grad_situ_a * s * ((1 - t * t) + beta * t * (1 - s))
    grad_up = grad_up_prime * (1 - torch.tanh(up / linear_beta) ** 2) if linear_beta > 0 else grad_up_prime
    grad_gate = grad_gate.to(x.dtype)
    grad_up = grad_up.to(x.dtype)
    if activate_left:
        return torch.cat([grad_gate, grad_up], dim=dim)
    return torch.cat([grad_up, grad_gate], dim=dim)


def _grad_y_for(x, dim=-1):
    d = x.shape[dim] // 2
    y_shape = list(x.shape)
    y_shape[dim if dim >= 0 else dim + len(x.shape)] = d
    return torch.randn(*y_shape, dtype=x.dtype, device=x.device)


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
def _aclgraph_backend():
    cc = torchair.CompilerConfig()
    cc.mode = "npugraph_ex"
    return torchair.get_npu_backend(compiler_config=cc)


def _ge_backend():
    cc = torchair.CompilerConfig()
    return torchair.get_npu_backend(compiler_config=cc)


def _is_op_kernel_unsupported(exc):
    msg = str(exc)
    return "EZ3003" in msg or "Unsupported_Operator" in msg


# ---------------------------------------------------------------------------
# Param sets
# ---------------------------------------------------------------------------
FWD_SHAPES = [(2, 32), (4, 64), (8, 128, 16)]
ACT_FLAGS = [True, False]


# ===========================================================================
# aclgraph (npugraph_ex) mode
# ===========================================================================
@pytest.mark.parametrize("shape", FWD_SHAPES)
@pytest.mark.parametrize("activate_left", ACT_FLAGS)
def test_situ_glu_aclgraph(shape, activate_left):
    x = torch.randn(*shape, dtype=torch.float32).npu()

    def fwd(x):
        return torch.ops.cann_ops_nn.situ_glu(
            x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
        )

    model = torch.compile(fwd, backend=_aclgraph_backend())
    y = model(x)
    y_cpu = situ_glu_cpu(x.cpu(), dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left)
    compare_results(y, y_cpu, torch.float32, name=f"situ_glu_aclgraph_{shape}_{activate_left}")


@pytest.mark.parametrize("shape", FWD_SHAPES)
@pytest.mark.parametrize("activate_left", ACT_FLAGS)
def test_situ_glu_grad_aclgraph(shape, activate_left):
    x = torch.randn(*shape, dtype=torch.float32).npu()
    grad_y = _grad_y_for(x, dim=-1)

    def fwd(grad_y, x):
        return torch.ops.cann_ops_nn.situ_glu_grad(
            grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
        )

    model = torch.compile(fwd, backend=_aclgraph_backend())
    grad_x = model(grad_y, x)
    grad_x_cpu = situ_glu_grad_cpu(
        grad_y.cpu(), x.cpu(), dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    compare_results(grad_x, grad_x_cpu, torch.float32, name=f"situ_glu_grad_aclgraph_{shape}_{activate_left}")


# ===========================================================================
# GE (torchair) mode
# ===========================================================================
@pytest.mark.parametrize("shape", FWD_SHAPES)
@pytest.mark.parametrize("activate_left", ACT_FLAGS)
def test_situ_glu_ge(shape, activate_left):
    x = torch.randn(*shape, dtype=torch.float32).npu()

    def fwd(x):
        return torch.ops.cann_ops_nn.situ_glu(
            x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
        )

    model = torch.compile(fwd, backend=_ge_backend())
    try:
        y = model(x)
    except Exception as e:
        if _is_op_kernel_unsupported(e):
            pytest.skip("GE op kernel for SituGlu not available in current op package (EZ3003)")
        raise
    y_cpu = situ_glu_cpu(x.cpu(), dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left)
    compare_results(y, y_cpu, torch.float32, name=f"situ_glu_ge_{shape}_{activate_left}")


@pytest.mark.parametrize("shape", FWD_SHAPES)
@pytest.mark.parametrize("activate_left", ACT_FLAGS)
def test_situ_glu_grad_ge(shape, activate_left):
    x = torch.randn(*shape, dtype=torch.float32).npu()
    grad_y = _grad_y_for(x, dim=-1)

    def fwd(grad_y, x):
        return torch.ops.cann_ops_nn.situ_glu_grad(
            grad_y, x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
        )

    model = torch.compile(fwd, backend=_ge_backend())
    try:
        grad_x = model(grad_y, x)
    except Exception as e:
        if _is_op_kernel_unsupported(e):
            pytest.skip("GE op kernel for SituGluGrad not available in current op package (EZ3003)")
        raise
    grad_x_cpu = situ_glu_grad_cpu(
        grad_y.cpu(), x.cpu(), dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    compare_results(grad_x, grad_x_cpu, torch.float32, name=f"situ_glu_grad_ge_{shape}_{activate_left}")
