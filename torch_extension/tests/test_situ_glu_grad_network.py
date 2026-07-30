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
import torch_npu
import cann_ops_nn

from utils.common import compare_results


# ---------------------------------------------------------------------------
# Network scenario: dim=-1, beta=4, linear_beta=25, activate_left=True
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
    if linear_beta > 0:
        up_prime = linear_beta * torch.tanh(up / linear_beta)
    else:
        up_prime = up

    grad_situ_a = grad_y * up_prime
    grad_up_prime = grad_y * situ_a

    grad_gate = grad_situ_a * s * ((1 - t * t) + beta * t * (1 - s))
    if linear_beta > 0:
        t_u = torch.tanh(up / linear_beta)
        grad_up = grad_up_prime * (1 - t_u * t_u)
    else:
        grad_up = grad_up_prime

    grad_gate = grad_gate.to(x.dtype)
    grad_up = grad_up.to(x.dtype)
    if activate_left:
        return torch.cat([grad_gate, grad_up], dim=dim)
    else:
        return torch.cat([grad_up, grad_gate], dim=dim)


NETWORK_SHAPES = [
    (1, 4624, 33792),
    (1, 4624, 6144),
    (15908, 3072),
    (16488, 3072),
    (16700, 3072),
    (17180, 3072),
    (17264, 3072),
    (17464, 3072),
    (18600, 3072),
    (18796, 3072),
    (18996, 3072),
    (19124, 3072),
    (19388, 3072),
    (21764, 3072),
    (22116, 3072),
    (27076, 3072),
    (15908, 6144),
    (27076, 6144),
    # dim=-1 trailing-axis precision coverage: 67584 / 12288 (6144 above)
    (1, 4624, 67584),
    (1, 4624, 12288),
    (15908, 12288),
]

ALL_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# Fixed network parameters
NET_DIM = -1
NET_BETA = 4.0
NET_LINEAR_BETA = 25.0
NET_ACTIVATE_LEFT = True


def _make_x(shape, dtype):
    if dtype == torch.float32:
        return torch.randn(*shape, dtype=torch.float32).npu()
    return torch.randn(*shape, dtype=torch.float32).to(dtype).npu()


def _make_grad_y_for(x, dim=-1):
    d = x.shape[dim] // 2
    y_shape = list(x.shape)
    y_shape[dim if dim >= 0 else dim + len(x.shape)] = d
    return torch.randn(*y_shape, dtype=torch.float32).to(x.dtype).npu()


@pytest.mark.parametrize("shape", NETWORK_SHAPES)
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_situ_glu_grad_network(shape, dtype):
    x = _make_x(shape, dtype)
    grad_y = _make_grad_y_for(x, dim=NET_DIM)
    grad_x = torch.ops.cann_ops_nn.situ_glu_grad(
        grad_y, x, dim=NET_DIM, beta=NET_BETA, linear_beta=NET_LINEAR_BETA,
        activate_left=NET_ACTIVATE_LEFT,
    )
    grad_x_cpu = situ_glu_grad_cpu(
        grad_y.cpu(), x.cpu(), dim=NET_DIM, beta=NET_BETA, linear_beta=NET_LINEAR_BETA,
        activate_left=NET_ACTIVATE_LEFT,
    )
    assert grad_x.dtype == x.dtype
    compare_results(grad_x, grad_x_cpu, dtype, name=f"situ_glu_grad_network_{shape}_{dtype}")
