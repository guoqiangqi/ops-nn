# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Host tests use real dispatcher/autograd registration and a CPU reference backend.

The GE test uses a recording adapter; it does not execute TorchAir on a device.
"""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch


OP_ROOT = Path(__file__).resolve().parents[3]


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def forward_reference(x, weight=None, group_index=None, *, clamp_limit=-1.0):
    gate, up = x.float().chunk(2, dim=-1)
    if clamp_limit > 0:
        gate = gate.clamp(max=clamp_limit)
        up = up.clamp(-clamp_limit, clamp_limit)
    value = torch.nn.functional.silu(gate) * up
    if weight is not None:
        value = value * weight.reshape(value.shape[:-1] + (1,))
    if group_index is not None:
        mask = torch.arange(value.numel() // value.shape[-1]) < group_index.sum()
        value = value * mask.reshape(value.shape[:-1] + (1,))
    return value.to(x.dtype)


@pytest.fixture
def cpu_backend():
    import cann_ops_nn  # noqa: F401

    calls = []
    lib = torch.library.Library("cann_ops_nn", "IMPL", "CPU")
    lib.impl("swiglu_group", forward_reference)

    def backward(
        grad_output,
        x,
        *,
        weight=None,
        y_origin=None,
        group_index=None,
        clamp_limit=-1.0,
    ):
        calls.append((weight, y_origin))
        with torch.enable_grad():
            reference_x = x.detach().float().requires_grad_()
            out = forward_reference(
                reference_x, weight, group_index, clamp_limit=clamp_limit
            )
            grad_x = torch.autograd.grad(out, reference_x, grad_output.float())[0].to(
                x.dtype
            )
        grad_weight = None
        if weight is not None:
            value = y_origin
            if value is None:
                value = forward_reference(
                    x, group_index=group_index, clamp_limit=clamp_limit
                )
            grad_weight = (
                (grad_output.float() * value.float()).sum(-1).reshape(weight.shape)
            )
            if group_index is not None:
                valid = torch.arange(weight.numel()) < group_index.sum()
                grad_weight = torch.where(valid.reshape(weight.shape), grad_weight, 0.0)
        return grad_x, grad_weight

    lib.impl("swiglu_group_backward", backward)
    yield calls
    lib._destroy()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("weight_grad", [None, False, True])
@pytest.mark.parametrize("clamp_limit", [-1.0, 1.25])
def test_registered_autograd(cpu_backend, dtype, weight_grad, clamp_limit):
    torch.manual_seed(16633)
    x = torch.randn(4, 32, dtype=dtype, requires_grad=True)
    weight = (
        None
        if weight_grad is None
        else torch.tensor([[0.0], [2.0], [-0.5], [3.0]], requires_grad=weight_grad)
    )
    group = torch.tensor([1, 2])
    dy = torch.randn(4, 16, dtype=dtype)
    output = torch.ops.cann_ops_nn.swiglu_group(
        x, weight, group, clamp_limit=clamp_limit
    )
    output.backward(dy)
    ref_x = x.detach().float().requires_grad_()
    expected_x = torch.autograd.grad(
        forward_reference(ref_x, weight, group, clamp_limit=clamp_limit),
        ref_x,
        dy.float(),
    )[0]
    torch.testing.assert_close(x.grad, expected_x.to(dtype))
    passed_weight, passed_y = cpu_backend[-1]
    assert passed_weight is weight
    if weight_grad:
        expected_y = forward_reference(
            x.detach(), group_index=group, clamp_limit=clamp_limit
        )
        torch.testing.assert_close(passed_y, expected_y)
        expected_weight = (dy.float() * expected_y.float()).sum(-1, keepdim=True)
        torch.testing.assert_close(weight.grad, expected_weight)
    else:
        assert passed_y is None
        if weight is not None:
            assert weight.grad is None


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("with_y", [False, True])
def test_graph_converter_contract(monkeypatch, weighted, with_y):
    import cann_ops_nn  # noqa: F401

    recorded = {}

    class Ir:
        def __init__(self, _):
            self.outputs = []

        def input(self, *_):
            return self

        optional_input = input
        attr = input

        def output(self, name, _):
            self.outputs.append(name)
            return self

    def ge_op(**kwargs):
        recorded.update(kwargs)
        return "dx" if len(kwargs["outputs"]) == 1 else ("dx", "dw")

    modules = {
        "torchair.ge": {"attr": types.SimpleNamespace(Float=float)},
        "torchair.ge._ge_graph": {"Tensor": object, "TensorSpec": object},
        "torchair._ge_concrete_graph.compat_ir": {"ge_op": ge_op, "IrDef": Ir},
        "torchair._ge_concrete_graph.fx2ge_converter": {
            "register_fx_node_ge_converter": lambda _: lambda f: f
        },
    }
    for name, values in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
    converter = load_source(
        "swiglu_converter_contract",
        OP_ROOT / "torch_extension/graph_convert_swiglu_group_grad.py",
    )
    kwargs = dict(
        weight=object() if weighted else None, y_origin=object() if with_y else None
    )
    if with_y and not weighted:
        with pytest.raises(RuntimeError, match="weight must be provided"):
            converter.convert_swiglu_group_backward("dy", "x", **kwargs)
        assert not recorded
        return
    assert converter.convert_swiglu_group_backward("dy", "x", **kwargs) == (
        "dx",
        "dw" if weighted else None,
    )
    assert (
        recorded["outputs"]
        == recorded["ir"].outputs
        == (["grad_x", "grad_weight"] if weighted else ["grad_x"])
    )
    assert ("y_origin" in recorded["inputs"]) == with_y
    if with_y:
        assert recorded["inputs"]["y_origin"] is kwargs["y_origin"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_y", [False, True])
@pytest.mark.parametrize("clamp", [-1.0, 1.25])
def test_golden_weight_output(dtype, with_y, clamp):
    golden = load_source("swiglu_functional_golden", OP_ROOT / "tests/assets/golden.py")
    torch.manual_seed(16633)
    x = torch.randn(4, 32, dtype=dtype)
    dy = torch.randn(4, 16, dtype=dtype)
    weight = torch.tensor([0.0, 2.0, -0.5, 3.0])
    group = torch.tensor([3])
    # Deliberately unrelated to x: a supplied y_origin must be used as-is.
    supplied = torch.full_like(dy, 7.0) if with_y else None
    result = golden.AclnnSwigluGroupGradTestSpec.golden(
        dy, x, weight, supplied, group, clamp
    )
    assert len(result) == 2 and result[1].shape == weight.shape
    value = (
        supplied.float() if with_y else forward_reference(x.float(), clamp_limit=clamp)
    )
    expected = (dy.float() * value).sum(-1)
    expected[-1] = 0.0
    torch.testing.assert_close(result[1], expected)
    assert result[1][-1].item() == 0.0


def test_golden_rejects_y_only_and_masks_nan_rows():
    golden = load_source("swiglu_nan_golden", OP_ROOT / "tests/assets/golden.py")
    x = np.ones((2, 8), np.float32)
    dy = np.ones((2, 4), np.float32)
    with pytest.raises(ValueError, match="weight must be provided"):
        golden.SwigluGroupGradTestSpec.golden(dy, x, y_origin=dy)
    x[1] = np.nan
    with np.errstate(invalid="ignore"):
        _, dw = golden.SwigluGroupGradTestSpec.golden(
            dy, x, np.ones((2, 1), np.float32), group_index=np.array([1])
        )
    assert dw[1, 0] == 0.0
    assert np.isfinite(dw[0, 0]) and dw[0, 0] != 0.0
