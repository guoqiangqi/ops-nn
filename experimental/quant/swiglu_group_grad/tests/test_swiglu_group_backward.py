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


def _torchair_available():
    try:
        from torchair.configs.compiler_config import CompilerConfig  # noqa: F401
        import torchair  # noqa: F401

        return True
    except BaseException:
        return False


def _npu_available():
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def _swiglu_group_backward_ref(grad_y, x, weight=None, y_origin=None, group_index=None, clamp_limit=0.0):
    grad_y_f = grad_y.float()
    x_f = x.float()
    hidden = x_f.shape[-1] // 2
    gate = x_f[..., :hidden]
    up = x_f[..., hidden:]

    if clamp_limit > 0:
        gate_tilde = torch.minimum(gate, torch.tensor(float(clamp_limit), dtype=torch.float32))
        up_tilde = torch.clamp(up, -float(clamp_limit), float(clamp_limit))
        gate_mask = (gate < float(clamp_limit)).float()
        up_mask = ((up > -float(clamp_limit)) & (up < float(clamp_limit))).float()
    else:
        gate_tilde = gate
        up_tilde = up
        gate_mask = torch.ones_like(gate)
        up_mask = torch.ones_like(up)

    total_rows = gate.shape[0]
    if group_index is not None:
        valid_rows = min(int(group_index.sum().item()), total_rows)
        row_mask = torch.zeros((total_rows, 1), dtype=torch.float32)
        row_mask[:valid_rows] = 1.0
    else:
        row_mask = torch.ones((total_rows, 1), dtype=torch.float32)

    weight_f = weight.float() if weight is not None else torch.ones((total_rows, 1), dtype=torch.float32)
    sigmoid = torch.sigmoid(gate_tilde)
    silu = gate_tilde * sigmoid
    silu_grad = sigmoid + silu - silu * sigmoid

    grad_gate = grad_y_f * silu_grad * up_tilde * weight_f * gate_mask * row_mask
    grad_up = grad_y_f * silu * weight_f * up_mask * row_mask
    grad_x = torch.cat([grad_gate, grad_up], dim=-1).to(grad_y.dtype)

    if weight is not None and y_origin is not None:
        grad_weight = torch.sum(grad_y_f * y_origin.float(), dim=-1, keepdim=True)
    else:
        grad_weight = torch.empty((0,), dtype=torch.float32)

    return grad_x, grad_weight


def test_swiglu_group_backward_meta_basic():
    import ascend_ops_nn

    grad_y = torch.empty((8, 128), dtype=torch.float16, device="meta")
    x = torch.empty((8, 256), dtype=torch.float16, device="meta")

    grad_x, grad_weight = torch.ops.ascend_ops_nn.swiglu_group_backward(grad_y, x, clamp_limit=0.0)

    assert grad_x.shape == x.shape
    assert grad_x.dtype == grad_y.dtype
    assert grad_weight.shape == (0,)
    assert grad_weight.dtype == torch.float32


def test_swiglu_group_backward_meta_with_optional_inputs():
    import ascend_ops_nn

    grad_y = torch.empty((8, 128), dtype=torch.float16, device="meta")
    x = torch.empty((8, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((8, 1), dtype=torch.float32, device="meta")
    y_origin = torch.empty((8, 128), dtype=torch.float16, device="meta")
    group_index = torch.empty((2,), dtype=torch.int64, device="meta")

    grad_x, grad_weight = torch.ops.ascend_ops_nn.swiglu_group_backward(
        grad_y,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=5.0,
    )

    assert grad_x.shape == x.shape
    assert grad_weight.shape == weight.shape
    assert grad_weight.dtype == torch.float32


def test_swiglu_group_backward_meta_rejects_invalid_shape():
    import ascend_ops_nn

    grad_y = torch.empty((8, 128), dtype=torch.float16, device="meta")
    x = torch.empty((8, 255), dtype=torch.float16, device="meta")

    with pytest.raises(RuntimeError):
        torch.ops.ascend_ops_nn.swiglu_group_backward(grad_y, x, clamp_limit=0.0)


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
def test_swiglu_group_backward_eager_matches_cpu_without_weight():
    import ascend_ops_nn
    import torch_npu  # noqa: F401

    torch.manual_seed(0)
    device = "npu:0"
    grad_y_cpu = torch.randn((8, 16), dtype=torch.float16)
    x_cpu = torch.randn((8, 32), dtype=torch.float16)

    grad_x, grad_weight = torch.ops.ascend_ops_nn.swiglu_group_backward(
        grad_y_cpu.to(device),
        x_cpu.to(device),
        clamp_limit=0.0,
    )
    ref_grad_x, ref_grad_weight = _swiglu_group_backward_ref(grad_y_cpu, x_cpu, clamp_limit=0.0)

    assert torch.allclose(grad_x.cpu().float(), ref_grad_x.float(), rtol=1e-2, atol=1e-2)
    assert grad_weight.numel() == ref_grad_weight.numel() == 0


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
def test_swiglu_group_backward_eager_matches_cpu_with_optional_inputs():
    import ascend_ops_nn
    import torch_npu  # noqa: F401

    torch.manual_seed(1)
    device = "npu:0"
    grad_y_cpu = torch.randn((8, 16), dtype=torch.float32)
    x_cpu = torch.randn((8, 32), dtype=torch.float32)
    weight_cpu = torch.rand((8, 1), dtype=torch.float32)
    y_origin_cpu = torch.randn((8, 16), dtype=torch.float32)
    group_index_cpu = torch.tensor([4], dtype=torch.int64)

    grad_x, grad_weight = torch.ops.ascend_ops_nn.swiglu_group_backward(
        grad_y_cpu.to(device),
        x_cpu.to(device),
        weight=weight_cpu.to(device),
        y_origin=y_origin_cpu.to(device),
        group_index=group_index_cpu.to(device),
        clamp_limit=3.0,
    )
    ref_grad_x, ref_grad_weight = _swiglu_group_backward_ref(
        grad_y_cpu,
        x_cpu,
        weight=weight_cpu,
        y_origin=y_origin_cpu,
        group_index=group_index_cpu,
        clamp_limit=3.0,
    )

    assert torch.allclose(grad_x.cpu(), ref_grad_x, rtol=1e-3, atol=1e-3)
    assert torch.allclose(grad_weight.cpu(), ref_grad_weight, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
@pytest.mark.skipif(not _torchair_available(), reason="torchair is not available")
def test_swiglu_group_backward_torch_compile_graph_matches_direct():
    import ascend_ops_nn
    import torch_npu  # noqa: F401

    import torchair
    from torchair.configs.compiler_config import CompilerConfig

    class SwigluGroupBackwardNet(torch.nn.Module):
        def forward(self, grad_y, x, weight, y_origin, group_index):
            return torch.ops.ascend_ops_nn.swiglu_group_backward(
                grad_y,
                x,
                weight=weight,
                y_origin=y_origin,
                group_index=group_index,
                clamp_limit=3.0,
            )

    torch.manual_seed(2)
    device = "npu:0"
    grad_y = torch.randn((8, 16), dtype=torch.float16).to(device)
    x = torch.randn((8, 32), dtype=torch.float16).to(device)
    weight = torch.rand((8, 1), dtype=torch.float32).to(device)
    y_origin = torch.randn((8, 16), dtype=torch.float16).to(device)
    group_index = torch.tensor([4], dtype=torch.int64).to(device)

    eager_grad_x, eager_grad_weight = torch.ops.ascend_ops_nn.swiglu_group_backward(
        grad_y,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=3.0,
    )

    config = CompilerConfig()
    config.mode = "reduce-overhead"
    backend = torchair.get_npu_backend(compiler_config=config)
    compiled_net = torch.compile(
        SwigluGroupBackwardNet().to(device),
        fullgraph=True,
        backend=backend,
        dynamic=False,
    )
    graph_grad_x, graph_grad_weight = compiled_net(grad_y, x, weight, y_origin, group_index)

    assert torch.allclose(graph_grad_x.cpu().float(), eager_grad_x.cpu().float(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(graph_grad_weight.cpu(), eager_grad_weight.cpu(), rtol=1e-3, atol=1e-3)
