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


@pytest.mark.parametrize("shape", NETWORK_SHAPES)
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_situ_glu_network(shape, dtype):
    x = _make_x(shape, dtype)
    y = torch.ops.cann_ops_nn.situ_glu(
        x, dim=NET_DIM, beta=NET_BETA, linear_beta=NET_LINEAR_BETA,
        activate_left=NET_ACTIVATE_LEFT,
    )
    y_cpu = situ_glu_cpu(
        x.cpu(), dim=NET_DIM, beta=NET_BETA, linear_beta=NET_LINEAR_BETA,
        activate_left=NET_ACTIVATE_LEFT,
    )
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"situ_glu_network_{shape}_{dtype}")
