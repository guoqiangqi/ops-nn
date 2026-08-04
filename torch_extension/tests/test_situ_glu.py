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


@pytest.mark.parametrize("shape", [(2, 32), (4, 64), (8, 128, 16)])
@pytest.mark.parametrize("activate_left", [True, False])
def test_situ_glu_basic(shape, activate_left):
    x = torch.randn(*shape, dtype=torch.float32).npu()
    y = torch.ops.cann_ops_nn.situ_glu(
        x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    y_cpu = situ_glu_cpu(
        x.cpu(), dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    compare_results(y, y_cpu, torch.float32, name="situ_glu_basic")


@pytest.mark.parametrize("beta", [1.0, 2.0, 0.5])
def test_situ_glu_beta(beta):
    x = torch.randn(4, 64, dtype=torch.float32).npu()
    y = torch.ops.cann_ops_nn.situ_glu(x, beta=beta)
    y_cpu = situ_glu_cpu(x.cpu(), beta=beta)
    compare_results(y, y_cpu, torch.float32, name=f"situ_glu_beta_{beta}")


@pytest.mark.parametrize("linear_beta", [0.0, 1.0, 2.0])
def test_situ_glu_linear_beta(linear_beta):
    x = torch.randn(4, 64, dtype=torch.float32).npu()
    y = torch.ops.cann_ops_nn.situ_glu(x, linear_beta=linear_beta)
    y_cpu = situ_glu_cpu(x.cpu(), linear_beta=linear_beta)
    compare_results(y, y_cpu, torch.float32, name=f"situ_glu_linear_beta_{linear_beta}")


def test_situ_glu_default():
    x = torch.randn(2, 32, dtype=torch.float32).npu()
    y = torch.ops.cann_ops_nn.situ_glu(x)
    y_cpu = situ_glu_cpu(x.cpu())
    compare_results(y, y_cpu, torch.float32, name="situ_glu_default")


def test_situ_glu_1d():
    x = torch.randn(64, dtype=torch.float32).npu()
    y = torch.ops.cann_ops_nn.situ_glu(x, dim=0)
    y_cpu = situ_glu_cpu(x.cpu(), dim=0)
    compare_results(y, y_cpu, torch.float32, name="situ_glu_1d")


@pytest.mark.parametrize("shape, dim", [
    ((4, 64), 0),
    ((4, 64), -2),
    ((2, 4, 64), 0),
    ((2, 4, 64), 1),
    ((2, 4, 64), -2),
    ((2, 4, 64), -3),
    ((4, 8, 64), 1),
])
@pytest.mark.parametrize("activate_left", [True, False])
def test_situ_glu_dim(shape, dim, activate_left):
    x = torch.randn(*shape, dtype=torch.float32).npu()
    y = torch.ops.cann_ops_nn.situ_glu(
        x, dim=dim, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    y_cpu = situ_glu_cpu(
        x.cpu(), dim=dim, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    compare_results(y, y_cpu, torch.float32, name=f"situ_glu_dim_{shape}_{dim}_act{activate_left}")


# ---------------------------------------------------------------------------
# Large shapes — all 16 shapes × all dtypes × all scenarios
# ---------------------------------------------------------------------------
LARGE_SHAPES = [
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
]

ALL_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _make_x(shape, dtype):
    if dtype == torch.float32:
        return torch.randn(*shape, dtype=torch.float32).npu()
    return torch.randn(*shape, dtype=torch.float32).to(dtype).npu()


@pytest.mark.parametrize("shape", LARGE_SHAPES)
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("activate_left", [True, False])
def test_situ_glu_large_activate_left(shape, dtype, activate_left):
    x = _make_x(shape, dtype)
    y = torch.ops.cann_ops_nn.situ_glu(
        x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    y_cpu = situ_glu_cpu(
        x.cpu(), dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"large_al_{shape}_{dtype}_{activate_left}")


@pytest.mark.parametrize("shape", LARGE_SHAPES)
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("beta", [1.0, 2.0, 0.5])
def test_situ_glu_large_beta(shape, dtype, beta):
    x = _make_x(shape, dtype)
    y = torch.ops.cann_ops_nn.situ_glu(x, beta=beta)
    y_cpu = situ_glu_cpu(x.cpu(), beta=beta)
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"large_beta_{shape}_{dtype}_{beta}")


@pytest.mark.parametrize("shape", LARGE_SHAPES)
@pytest.mark.parametrize("dtype", ALL_DTYPES)
@pytest.mark.parametrize("linear_beta", [0.0, 1.0, 2.0])
def test_situ_glu_large_linear_beta(shape, dtype, linear_beta):
    x = _make_x(shape, dtype)
    y = torch.ops.cann_ops_nn.situ_glu(x, linear_beta=linear_beta)
    y_cpu = situ_glu_cpu(x.cpu(), linear_beta=linear_beta)
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"large_lb_{shape}_{dtype}_{linear_beta}")


LOW_PRECISION_DTYPES = [torch.float16, torch.bfloat16]


def _to_low_precision(shape, dtype):
    return torch.randn(*shape, dtype=torch.float32).to(dtype).npu()


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
@pytest.mark.parametrize("shape", [(2, 32), (4, 64), (8, 128, 16)])
@pytest.mark.parametrize("activate_left", [True, False])
def test_situ_glu_dtype_basic(dtype, shape, activate_left):
    x = _to_low_precision(shape, dtype)
    y = torch.ops.cann_ops_nn.situ_glu(
        x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    y_cpu = situ_glu_cpu(
        x.cpu(), dim=-1, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    assert y.dtype == x.dtype, f"output dtype {y.dtype} != input dtype {x.dtype}"
    compare_results(y, y_cpu, dtype, name=f"situ_glu_dtype_basic_{dtype}_{shape}_act{activate_left}")


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
@pytest.mark.parametrize("beta", [1.0, 2.0, 0.5])
def test_situ_glu_dtype_beta(dtype, beta):
    x = _to_low_precision((4, 64), dtype)
    y = torch.ops.cann_ops_nn.situ_glu(x, beta=beta)
    y_cpu = situ_glu_cpu(x.cpu(), beta=beta)
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"situ_glu_dtype_beta_{dtype}_{beta}")


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
@pytest.mark.parametrize("linear_beta", [0.0, 1.0, 2.0])
def test_situ_glu_dtype_linear_beta(dtype, linear_beta):
    x = _to_low_precision((4, 64), dtype)
    y = torch.ops.cann_ops_nn.situ_glu(x, linear_beta=linear_beta)
    y_cpu = situ_glu_cpu(x.cpu(), linear_beta=linear_beta)
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"situ_glu_dtype_linear_beta_{dtype}_{linear_beta}")


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_situ_glu_dtype_default(dtype):
    x = _to_low_precision((2, 32), dtype)
    y = torch.ops.cann_ops_nn.situ_glu(x)
    y_cpu = situ_glu_cpu(x.cpu())
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"situ_glu_dtype_default_{dtype}")


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_situ_glu_dtype_1d(dtype):
    x = _to_low_precision((64,), dtype)
    y = torch.ops.cann_ops_nn.situ_glu(x, dim=0)
    y_cpu = situ_glu_cpu(x.cpu(), dim=0)
    assert y.dtype == x.dtype
    compare_results(y, y_cpu, dtype, name=f"situ_glu_dtype_1d_{dtype}")


@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
@pytest.mark.parametrize("shape, dim", [
    ((4, 64), 0),
    ((2, 4, 64), 1),
    ((2, 4, 64), 0),
])
@pytest.mark.parametrize("activate_left", [True, False])
def test_situ_glu_dtype_dim(dtype, shape, dim, activate_left):
    x = _to_low_precision(shape, dtype)
    y = torch.ops.cann_ops_nn.situ_glu(
        x, dim=dim, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    y_cpu = situ_glu_cpu(
        x.cpu(), dim=dim, beta=1.0, linear_beta=0.0, activate_left=activate_left
    )
    assert y.dtype == x.dtype, f"output dtype {y.dtype} != input dtype {x.dtype}"
    compare_results(y, y_cpu, dtype, name=f"situ_glu_dtype_dim_{dtype}_{shape}_{dim}_act{activate_left}")
