# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""torch.compile/aot_eager coverage required by the autoFuse entry contract."""

import importlib
import os

import pytest
import torch


def _load_package():
    """Load either the custom wheel or the in-tree canonical package."""
    package = os.environ.get("SWIGLU_TORCH_PACKAGE")
    if package:
        importlib.import_module(package)
        return
    try:
        importlib.import_module("cann_ops_nn_custom")
    except ModuleNotFoundError:
        importlib.import_module("cann_ops_nn")


def _npu_available():
    try:
        importlib.import_module("torch_npu")
        return hasattr(torch, "npu") and torch.npu.is_available()
    except (ImportError, RuntimeError):
        return False


def _forward(x, quant_mode=1, output_origin=False):
    return torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        x,
        quant_mode=quant_mode,
        output_origin=output_origin,
    )


def _forward_grouped(x, group_index):
    return torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        x,
        group_index=group_index,
    )


def _assert_output_contract(
    outputs, rows, cols, quant_mode, input_dtype, output_origin=False, batch_shape=()
):
    expected_shapes = [
        (rows, cols),
        (rows, (cols + 63) // 64, 2),
        (rows, cols),
        ((rows + 63) // 64, cols, 2),
        (rows, cols) if output_origin else (0,),
    ]
    if batch_shape:
        expected_shapes = [batch_shape + v if v != (0,) else v for v in expected_shapes]
    expected_dtypes = [
        torch.float8_e4m3fn,
        torch.float8_e8m0fnu,
        torch.float8_e4m3fn,
        torch.float8_e8m0fnu,
        input_dtype,
    ]
    assert [tuple(output.shape) for output in outputs] == expected_shapes
    assert [output.dtype for output in outputs] == expected_dtypes


def test_dispatcher_schema_defaults_to_mode_one():
    _load_package()
    schema = str(
        torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis.default._schema
    )
    assert "int quant_mode=1" in schema


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
def test_retired_mode_five_is_rejected_by_backend():
    _load_package()
    x = torch.empty((4, 256), dtype=torch.float16, device="npu")
    with pytest.raises(
        RuntimeError,
        match=r"(?s)call aclnnSwigluGroupQuantWithDualAxis failed, detail:.*quant_mode",
    ):
        _forward(x, 5)


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_meta_accepts_all_weight_types(weight_dtype):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((3,), dtype=weight_dtype, device="meta")
    group_index = torch.empty((1,), dtype=torch.int64, device="meta")
    outputs = torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        x, weight, group_index
    )
    assert tuple(outputs[0].shape) == (3, 128)


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
def test_backend_rejects_weight_without_group_index():
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="npu")
    weight = torch.empty((3,), dtype=torch.float16, device="npu")
    with pytest.raises(
        RuntimeError,
        match=r"(?s)call aclnnSwigluGroupQuantWithDualAxis failed, detail:.*group_index.*weight",
    ):
        torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(x, weight)


@pytest.mark.parametrize("quant_mode", [1])
def test_aot_eager_fullgraph_uses_meta_contract(quant_mode):
    _load_package()
    compiled = torch.compile(
        lambda x: _forward(x, quant_mode),
        backend="aot_eager",
        fullgraph=True,
    )
    outputs = compiled(torch.empty((6, 256), dtype=torch.float16, device="meta"))
    _assert_output_contract(
        outputs, rows=6, cols=128, quant_mode=quant_mode, input_dtype=torch.float16
    )


def test_grouped_meta_shape_does_not_depend_on_group_values():
    _load_package()
    x = torch.empty((128, 128), dtype=torch.float16, device="meta")
    group_index = torch.empty((3,), dtype=torch.int64, device="meta")
    outputs = _forward_grouped(x, group_index)
    assert [tuple(output.shape) for output in outputs] == [
        (128, 64),
        (128, 1, 2),
        (128, 64),
        (5, 64, 2),
        (0,),
    ]


def test_non_group_exact_64_block_has_no_extra_scale_row():
    _load_package()
    x = torch.empty((128, 128), dtype=torch.float16, device="meta")
    outputs = _forward(x)
    assert tuple(outputs[3].shape) == (2, 64, 2)


def test_meta_output_origin_uses_2d_shape():
    _load_package()
    x = torch.empty((6, 256), dtype=torch.bfloat16, device="meta")
    outputs = _forward(x, output_origin=True)
    _assert_output_contract(
        outputs,
        rows=6,
        cols=128,
        quant_mode=1,
        input_dtype=torch.bfloat16,
        output_origin=True,
    )


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("quant_mode", [1])
def test_aot_eager_npu_matches_eager(quant_mode):
    _load_package()
    x = torch.randn((4, 256), dtype=torch.float16, device="npu")
    expected = _forward(x, quant_mode)
    compiled = torch.compile(
        lambda value: _forward(value, quant_mode),
        backend="aot_eager",
        fullgraph=True,
    )
    actual = compiled(x)
    torch.npu.synchronize()
    assert all(
        torch.equal(result.cpu(), golden.cpu())
        for result, golden in zip(actual, expected)
    )


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
def test_output_origin_is_pre_weight_activation():
    _load_package()
    alpha = 1.3
    bias = 0.7
    limit = 2.0
    x = torch.randn((4, 256), dtype=torch.float16, device="npu")
    weight = torch.randn((4,), dtype=torch.float16, device="npu")
    group_index = torch.tensor([4], dtype=torch.int64, device="npu")
    outputs = torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        x,
        weight,
        group_index,
        output_origin=True,
        alpha=alpha,
        bias=bias,
        clamp_limit=limit,
    )
    a, b = x.float().chunk(2, dim=-1)
    golden = a.clamp(max=limit) * torch.sigmoid(alpha * a.clamp(max=limit))
    golden = golden * (b.clamp(min=-limit, max=limit) + bias)
    torch.npu.synchronize()
    torch.testing.assert_close(
        outputs[4].float().cpu(), golden.cpu(), rtol=1e-2, atol=1e-2
    )


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
def test_aot_eager_dynamic_symbolic_shapes_match_eager():
    _load_package()
    compiled = torch.compile(
        lambda x: _forward(x, 1),
        backend="aot_eager",
        fullgraph=True,
        dynamic=True,
    )
    for shape in ((4, 256), (6, 384)):
        x = torch.randn(shape, dtype=torch.float16, device="npu")
        expected = _forward(x, 1)
        actual = compiled(x)
        torch.npu.synchronize()
        assert all(
            torch.equal(result.cpu(), golden.cpu())
            for result, golden in zip(actual, expected)
        )


@pytest.mark.parametrize("shape", [(2, 33, 256), (2, 3, 64, 256)])
def test_meta_rejects_rank_greater_than_two(shape):
    _load_package()
    x = torch.empty(shape, dtype=torch.bfloat16, device="meta")
    with pytest.raises(RuntimeError, match="2D tensor"):
        _forward(x)


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize(
    "kwargs, error_field",
    [
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": float("nan")}, "alpha"),
        ({"bias": float("inf")}, "bias"),
        ({"clamp_limit": 0.0}, "clamp_limit"),
    ],
)
def test_backend_rejects_invalid_numeric_attributes(kwargs, error_field):
    _load_package()
    x = torch.zeros((4, 256), dtype=torch.float16, device="npu")
    with pytest.raises(
        RuntimeError,
        match=rf"(?s)call aclnnSwigluGroupQuantWithDualAxis failed, detail:.*{error_field}",
    ):
        torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(x, **kwargs)
