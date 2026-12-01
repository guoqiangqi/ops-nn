# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib

import pytest
import torch


def _npu_available():
    try:
        importlib.import_module("torch_npu")

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def _load_cann_ops_nn():
    importlib.import_module("cann_ops_nn")


# Locking each schema fragment separately is robust to namespace-prefix /
# whitespace formatting while still failing on any drift in op name, parameter
# name, parameter type, default value, or return-optionality.
_REQUIRED_SCHEMA_FRAGMENTS = (
    "swiglu_group_backward",
    "Tensor grad_output",
    "Tensor x",
    "Tensor? weight=None",
    "Tensor? y_origin=None",
    "Tensor? group_index=None",
    # Matches both "-1." and "-1.0" default renderings across torch versions.
    "float clamp_limit=-1.",
    "(Tensor, Tensor?)",
)


def test_op_registered_under_new_name():
    _load_cann_ops_nn()

    assert hasattr(torch.ops.cann_ops_nn, "swiglu_group_backward"), (
        "dispatcher must expose swiglu_group_backward after rename"
    )


def test_dispatcher_schema_matches_contract():
    _load_cann_ops_nn()

    schema = str(torch.ops.cann_ops_nn.swiglu_group_backward.default._schema)
    missing = [f for f in _REQUIRED_SCHEMA_FRAGMENTS if f not in schema]
    assert not missing, (
        f"schema missing required fragments {missing!r}; full schema: {schema}"
    )


def test_public_activation_export_preserves_backward_name():
    from cann_ops_nn.ops import activation

    assert "swiglu_group_backward" in activation.__all__
    assert not hasattr(torch.ops.cann_ops_nn, "swiglu_group_grad"), (
        "the operator-local package alias must not create a second dispatcher schema"
    )


def test_meta_without_weight_returns_none_grad_weight():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 128), dtype=torch.float16, device="meta")
    x = torch.empty((8, 256), dtype=torch.float16, device="meta")

    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
        grad_output, x, clamp_limit=-1.0
    )

    assert grad_x.shape == x.shape
    assert grad_x.dtype == grad_output.dtype
    assert grad_weight is None


def test_meta_with_weight_and_y_origin_returns_float32_grad_weight():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 128), dtype=torch.float16, device="meta")
    x = torch.empty((8, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((8, 1), dtype=torch.float32, device="meta")
    y_origin = torch.empty((8, 128), dtype=torch.float16, device="meta")
    group_index = torch.empty((2,), dtype=torch.int64, device="meta")

    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
        grad_output,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=5.0,
    )

    assert grad_x.shape == x.shape
    assert grad_x.dtype == grad_output.dtype
    assert grad_weight.shape == weight.shape
    assert grad_weight.dtype == torch.float32


def test_meta_accepts_3d_input_without_optional_pair():
    _load_cann_ops_nn()

    grad_output = torch.empty((2, 4, 16), dtype=torch.bfloat16, device="meta")
    x = torch.empty((2, 4, 32), dtype=torch.bfloat16, device="meta")

    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(grad_output, x)

    assert grad_x.shape == x.shape
    assert grad_x.dtype == grad_output.dtype
    assert grad_weight is None


def test_meta_accepts_3d_input_with_all_optional_inputs():
    _load_cann_ops_nn()

    grad_output = torch.empty((2, 4, 16), dtype=torch.float32, device="meta")
    x = torch.empty((2, 4, 32), dtype=torch.float32, device="meta")
    weight = torch.empty((8,), dtype=torch.float32, device="meta")
    y_origin = torch.empty((2, 4, 16), dtype=torch.float32, device="meta")
    group_index = torch.empty((2,), dtype=torch.int64, device="meta")

    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
        grad_output,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=3.0,
    )

    assert grad_x.shape == x.shape
    assert grad_x.dtype == grad_output.dtype
    assert grad_weight.shape == weight.shape
    assert grad_weight.dtype == torch.float32


def test_meta_rejects_unsupported_dtype():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 16), dtype=torch.int32, device="meta")
    x = torch.empty((8, 32), dtype=torch.int32, device="meta")

    with pytest.raises(RuntimeError, match="grad_output must be"):
        torch.ops.cann_ops_nn.swiglu_group_backward(grad_output, x)


def test_meta_rejects_nan_clamp_limit():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 16), dtype=torch.float16, device="meta")
    x = torch.empty((8, 32), dtype=torch.float16, device="meta")

    with pytest.raises(RuntimeError, match="clamp_limit"):
        torch.ops.cann_ops_nn.swiglu_group_backward(
            grad_output, x, clamp_limit=float("nan")
        )


def test_meta_rejects_zero_hidden_size():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 0), dtype=torch.float16, device="meta")
    x = torch.empty((8, 0), dtype=torch.float16, device="meta")

    with pytest.raises(RuntimeError, match="greater than 0"):
        torch.ops.cann_ops_nn.swiglu_group_backward(grad_output, x)


def test_meta_rejects_empty_group_index():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 16), dtype=torch.float16, device="meta")
    x = torch.empty((8, 32), dtype=torch.float16, device="meta")
    group_index = torch.empty((0,), dtype=torch.int64, device="meta")

    with pytest.raises(RuntimeError, match="must not be empty"):
        torch.ops.cann_ops_nn.swiglu_group_backward(
            grad_output, x, group_index=group_index
        )


def test_meta_accepts_weight_without_y_origin():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 128), dtype=torch.float16, device="meta")
    x = torch.empty((8, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((8, 1), dtype=torch.float32, device="meta")

    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
        grad_output, x, weight=weight
    )

    assert grad_x.shape == x.shape
    assert grad_weight.shape == weight.shape
    assert grad_weight.dtype == torch.float32


def test_meta_rejects_y_origin_without_weight():
    _load_cann_ops_nn()

    grad_output = torch.empty((8, 128), dtype=torch.float16, device="meta")
    x = torch.empty((8, 256), dtype=torch.float16, device="meta")
    y_origin = torch.empty((8, 128), dtype=torch.float16, device="meta")

    with pytest.raises(RuntimeError, match="weight must be provided when y_origin"):
        torch.ops.cann_ops_nn.swiglu_group_backward(grad_output, x, y_origin=y_origin)


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
def test_eager_without_optional_pair_returns_none_grad_weight():
    _load_cann_ops_nn()
    importlib.import_module("torch_npu")

    device = "npu:0"
    grad_output = torch.randn((8, 16), dtype=torch.float16).to(device)
    x = torch.randn((8, 32), dtype=torch.float16).to(device)

    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
        grad_output, x, clamp_limit=-1.0
    )

    assert grad_x.shape == x.shape
    assert grad_x.dtype == grad_output.dtype
    assert grad_weight is None


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
def test_eager_accepts_3d_input_with_all_optional_inputs():
    _load_cann_ops_nn()
    importlib.import_module("torch_npu")

    device = "npu:0"
    grad_output = torch.randn((2, 4, 16), dtype=torch.float16).to(device)
    x = torch.randn((2, 4, 32), dtype=torch.float16).to(device)
    weight = torch.randn((2, 4, 1), dtype=torch.float32).to(device)
    y_origin = torch.randn((2, 4, 16), dtype=torch.float16).to(device)
    group_index = torch.tensor([8], dtype=torch.int64, device=device)

    grad_x, grad_weight = torch.ops.cann_ops_nn.swiglu_group_backward(
        grad_output,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=3.0,
    )

    assert grad_x.shape == x.shape
    assert grad_x.dtype == grad_output.dtype
    assert grad_weight.shape == weight.shape
    assert grad_weight.dtype == torch.float32


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hidden", [1, 16, 128])
@pytest.mark.parametrize("mode", ["none", "weight_only", "both"])
def test_eager_weight_contract_and_values(dtype, hidden, mode):
    import os

    _load_cann_ops_nn()
    device = os.environ.get("SWIGLU_TEST_DEVICE", "npu:0")
    x_cpu = torch.ones((4, 2 * hidden), dtype=dtype)
    x_cpu[:, hidden:] = 0.5
    dy_cpu = torch.ones((4, hidden), dtype=dtype)
    weight_cpu = torch.tensor([[0.0], [2.0], [-1.0], [3.0]])
    weight = weight_cpu.to(device) if mode != "none" else None
    y = torch.full_like(dy_cpu, 7.0).to(device) if mode == "both" else None
    dx, dw = torch.ops.cann_ops_nn.swiglu_group_backward(
        dy_cpu.to(device),
        x_cpu.to(device),
        weight=weight,
        y_origin=y,
        group_index=torch.tensor([3], device=device),
        clamp_limit=1.25,
    )
    reference_x = x_cpu.float().requires_grad_()
    gate, up = reference_x.chunk(2, dim=-1)
    value = torch.nn.functional.silu(gate) * up
    if mode != "none":
        value = value * weight_cpu
    value = value * torch.tensor([[1.0], [1.0], [1.0], [0.0]])
    expected_dx = torch.autograd.grad(value.sum(), reference_x)[0].to(dtype)
    torch.testing.assert_close(dx.cpu(), expected_dx)
    if mode == "none":
        assert dw is None
    else:
        unweighted = torch.nn.functional.silu(x_cpu.float()[:, :hidden]) * 0.5
        expected_dw = (
            torch.full_like(unweighted, 7.0) if mode == "both" else unweighted
        ).sum(-1, keepdim=True)
        expected_dw[-1] = 0.0
        torch.testing.assert_close(dw.cpu(), expected_dw)


@pytest.mark.skipif(not _npu_available(), reason="torch_npu/NPU is not available")
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_eager_registered_autograd_on_device(graph, dtype):
    import os

    _load_cann_ops_nn()
    device = os.environ.get("SWIGLU_TEST_DEVICE", "npu:0")
    forward = torch.ops.cann_ops_nn.swiglu_group.default
    if graph:
        torchair = pytest.importorskip("torchair")
        forward = torch.compile(
            forward, backend=torchair.get_npu_backend(), fullgraph=True
        )
    x = torch.ones((4, 256), dtype=dtype, device=device, requires_grad=True)
    weight = torch.tensor(
        [[0.0], [2.0], [-1.0], [3.0]], device=device, requires_grad=True
    )
    group = torch.tensor([3], device=device)
    forward(x, weight, group, clamp_limit=1.25).sum().backward()
    reference_x = torch.ones((4, 256), requires_grad=True)
    gate, up = reference_x.chunk(2, dim=-1)
    y = torch.nn.functional.silu(gate) * up
    expected_weight = y.detach().to(dtype).float().sum(-1, keepdim=True)
    expected_weight[-1] = 0.0
    reference_y = y * weight.detach().cpu() * torch.tensor([[1.0], [1.0], [1.0], [0.0]])
    expected_x = torch.autograd.grad(reference_y.sum(), reference_x)[0].to(dtype)
    torch.testing.assert_close(x.grad.cpu(), expected_x)
    torch.testing.assert_close(weight.grad.cpu(), expected_weight)
