# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import numpy as np
import pytest
import torch
import torch_npu

import ascend_ops_nn  # noqa: F401


def swiglu_group_grad_golden(grad_y, x, weight=None, y_origin=None,
                             group_index=None, clamp_limit=0.0):
    grad_y_f = grad_y.float()
    x_f = x.float()
    H = x_f.shape[-1] // 2
    g, u = x_f[..., :H], x_f[..., H:]

    c = float(clamp_limit)
    if c > 0.0:
        g_tilde = torch.clamp(g, max=c)
        u_tilde = torch.clamp(u, min=-c, max=c)
        m_g = (g < c).float()
        m_u = ((u > -c) & (u < c)).float()
    else:
        g_tilde, u_tilde = g, u
        m_g = torch.ones_like(g)
        m_u = torch.ones_like(u)

    outer_shape = g.shape[:-1]
    if group_index is not None:
        trunc = int(group_index.sum().item())
        m_r = torch.zeros(int(np.prod(outer_shape)))
        valid = min(trunc, m_r.numel())
        if valid > 0:
            m_r[:valid] = 1.0
        m_r = m_r.reshape(outer_shape + (1,))
    else:
        m_r = torch.ones(outer_shape + (1,))

    w = weight.float() if weight is not None else torch.ones(outer_shape + (1,))

    s = torch.sigmoid(g_tilde)
    f = g_tilde * s
    silu_prime = s + f - f * s

    dg = grad_y_f * silu_prime * u_tilde * w * m_g * m_r
    du = grad_y_f * f * w * m_u * m_r
    grad_x = torch.cat([dg, du], dim=-1)

    grad_weight = None
    if weight is not None and y_origin is not None:
        grad_weight = (grad_y_f * y_origin.float()).sum(dim=-1, keepdim=True)

    return grad_x, grad_weight


DTYPE_TOLERANCE = {
    torch.float32: (1e-3, 1e-3),
    torch.float16: (1e-2, 1e-2),
    torch.bfloat16: (1e-2, 1e-2),
}

TEST_CONFIGS = [
    (torch.float32,   0.0, False, False,  8, 256, "FP32 no-clamp no-weight"),
    (torch.float16,   5.0, False, False, 16, 128, "FP16 clamp"),
    (torch.bfloat16,  7.0, True,  False,  8, 256, "BF16 clamp+weight"),
    (torch.float32,   3.0, True,  False, 16, 128, "FP32 clamp+weight"),
    (torch.float16,   0.0, False, True,  16, 128, "FP16 group_index"),
    (torch.bfloat16,  5.0, True,  True,   8, 256, "BF16 all features"),
]

TEST_CONFIGS_3D = [
    (torch.float32,   0.0, False, False,  (2, 4),  64, "FP32 3D no-clamp"),
    (torch.float16,   5.0, True,  True,   (2, 8), 128, "FP16 3D all features"),
]


def _build_inputs(dtype, clamp_limit, with_weight, with_group_index, T, H):
    scale = 10.0 if clamp_limit > 0 else 1.0
    torch.manual_seed(42)
    if isinstance(T, tuple):
        grad_y_shape = T + (H,)
        x_shape = T + (2 * H,)
    else:
        grad_y_shape = (T, H)
        x_shape = (T, 2 * H)
    grad_y = torch.randn(*grad_y_shape, dtype=dtype)
    x = torch.randn(*x_shape, dtype=dtype) * scale

    weight = y_origin = None
    if with_weight:
        weight = torch.randn(*grad_y_shape[:-1], 1, dtype=torch.float32)
        y_origin = torch.randn(*grad_y_shape, dtype=dtype)

    group_index = None
    if with_group_index:
        total_rows = 1
        for d in (T if isinstance(T, tuple) else (T,)):
            total_rows *= d
        num_groups = min(4, total_rows)
        cuts = torch.randperm(total_rows - 1)[:num_groups - 1].sort().values
        bounds = torch.cat([torch.tensor([0]), cuts, torch.tensor([total_rows])])
        group_index = (bounds[1:] - bounds[:-1]).to(torch.int64)

    return grad_y, x, weight, y_origin, group_index


def _call_op(grad_y_npu, x_npu, weight_npu, y_origin_npu, group_index_npu, clamp_limit):
    kw = {"clamp_limit": clamp_limit}
    if weight_npu is not None:
        kw["weight"] = weight_npu
        kw["y_origin"] = y_origin_npu
    if group_index_npu is not None:
        kw["group_index"] = group_index_npu
    return torch.ops.ascend_ops_nn.swiglu_group_grad(grad_y_npu, x_npu, **kw)


def _assert_outputs(grad_x_out, grad_w_out, golden_x, golden_w, with_weight, dtype):
    rtol, atol = DTYPE_TOLERANCE[dtype]
    assert torch.allclose(grad_x_out.cpu().float(), golden_x.float(), rtol=rtol, atol=atol), \
        f"grad_x mismatch, max_diff={(grad_x_out.cpu().float() - golden_x.float()).abs().max():.6e}"
    if with_weight:
        assert torch.allclose(grad_w_out.cpu(), golden_w, rtol=rtol, atol=atol), \
            f"grad_weight mismatch, max_diff={(grad_w_out.cpu() - golden_w).abs().max():.6e}"


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
class TestSwigluGroupGradEager:

    @pytest.mark.parametrize("dtype,clamp_limit,with_weight,with_group_index,T,H,desc", TEST_CONFIGS)
    def test_eager(self, dtype, clamp_limit, with_weight, with_group_index, T, H, desc):
        grad_y, x, weight, y_origin, group_index = _build_inputs(
            dtype, clamp_limit, with_weight, with_group_index, T, H)

        dev = "npu:0"
        grad_y_npu = grad_y.to(dev)
        x_npu = x.to(dev)
        weight_npu = weight.to(dev) if weight is not None else None
        y_origin_npu = y_origin.to(dev) if y_origin is not None else None
        group_index_npu = group_index.to(dev) if group_index is not None else None

        grad_x_out, grad_w_out = _call_op(
            grad_y_npu, x_npu, weight_npu, y_origin_npu, group_index_npu, clamp_limit)

        golden_x, golden_w = swiglu_group_grad_golden(
            grad_y, x, weight=weight, y_origin=y_origin,
            group_index=group_index, clamp_limit=clamp_limit)

        _assert_outputs(grad_x_out, grad_w_out, golden_x, golden_w, with_weight, dtype)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU not available")
class TestSwigluGroupGradEager3D:

    @pytest.mark.parametrize("dtype,clamp_limit,with_weight,with_group_index,T,H,desc", TEST_CONFIGS_3D)
    def test_eager_3d(self, dtype, clamp_limit, with_weight, with_group_index, T, H, desc):
        grad_y, x, weight, y_origin, group_index = _build_inputs(
            dtype, clamp_limit, with_weight, with_group_index, T, H)

        dev = "npu:0"
        grad_y_npu = grad_y.to(dev)
        x_npu = x.to(dev)
        weight_npu = weight.to(dev) if weight is not None else None
        y_origin_npu = y_origin.to(dev) if y_origin is not None else None
        group_index_npu = group_index.to(dev) if group_index is not None else None

        grad_x_out, grad_w_out = _call_op(
            grad_y_npu, x_npu, weight_npu, y_origin_npu, group_index_npu, clamp_limit)

        golden_x, golden_w = swiglu_group_grad_golden(
            grad_y, x, weight=weight, y_origin=y_origin,
            group_index=group_index, clamp_limit=clamp_limit)

        _assert_outputs(grad_x_out, grad_w_out, golden_x, golden_w, with_weight, dtype)

    @pytest.mark.parametrize("dtype,clamp_limit,with_weight,with_group_index,T,H,desc", TEST_CONFIGS)
    def test_graph(self, dtype, clamp_limit, with_weight, with_group_index, T, H, desc):
        torchair = pytest.importorskip("torchair")

        grad_y, x, weight, y_origin, group_index = _build_inputs(
            dtype, clamp_limit, with_weight, with_group_index, T, H)

        dev = "npu:0"
        grad_y_npu = grad_y.to(dev)
        x_npu = x.to(dev)
        weight_npu = weight.to(dev) if weight is not None else None
        y_origin_npu = y_origin.to(dev) if y_origin is not None else None
        group_index_npu = group_index.to(dev) if group_index is not None else None

        cl = clamp_limit
        ww = with_weight

        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, grad_y, x, weight=None, y_origin=None, group_index=None):
                kw = {"clamp_limit": cl}
                if ww:
                    kw["weight"] = weight
                    kw["y_origin"] = y_origin
                if group_index is not None:
                    kw["group_index"] = group_index
                return torch.ops.ascend_ops_nn.swiglu_group_grad(grad_y, x, **kw)

        from torchair.configs.compiler_config import CompilerConfig
        config = CompilerConfig()
        config.mode = "reduce-overhead"
        npu_backend = torchair.get_npu_backend(compiler_config=config)

        net = Network().to(dev)
        net = torch.compile(net, fullgraph=True, backend=npu_backend, dynamic=False)
        grad_x_out, grad_w_out = net(grad_y_npu, x_npu, weight_npu, y_origin_npu, group_index_npu)

        golden_x, golden_w = swiglu_group_grad_golden(
            grad_y, x, weight=weight, y_origin=y_origin,
            group_index=group_index, clamp_limit=clamp_limit)

        _assert_outputs(grad_x_out, grad_w_out, golden_x, golden_w, with_weight, dtype)
