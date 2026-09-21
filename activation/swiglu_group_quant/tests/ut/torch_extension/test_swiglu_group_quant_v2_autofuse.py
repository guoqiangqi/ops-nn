# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Torch schema, Meta/Fake and autoFuse coverage for the versioned ACLNN route."""

import importlib
import os

import pytest
import torch


def _load_package():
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


def test_one_torch_schema_exposes_optional_v2_arguments():
    _load_package()
    packet = torch.ops.cann_ops_nn.swiglu_group_quant
    schema = str(packet.default._schema)
    assert packet.overloads() == ["default"]
    assert "int? quant_mode=None" in schema and "bool? round_scale=None" in schema
    assert "float alpha=1." in schema and "float bias=0." in schema
    assert "dim" not in schema and "interleaved" not in schema


@pytest.mark.parametrize(
    "dst_type, expected_dtype, expected_last",
    [
        (292, torch.float8_e4m3fn, 128),
        (291, torch.float8_e5m2, 128),
    ],
)
def test_quant_mode_five_meta_supports_fp8_output_types(
    dst_type, expected_dtype, expected_last
):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.bfloat16, device="meta")
    y, scale, origin = torch.ops.cann_ops_nn.swiglu_group_quant.default(
        x, dst_type=dst_type, quant_mode=5, round_scale=True, alpha=1.702
    )
    assert y.dtype == expected_dtype and tuple(y.shape) == (3, expected_last)
    assert scale.dtype == torch.float8_e8m0fnu and tuple(scale.shape) == (3, 2, 2)
    assert origin.dtype == torch.bfloat16 and tuple(origin.shape) == (0,)


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_quant_mode_five_meta_accepts_all_weight_types(weight_dtype):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((3,), dtype=weight_dtype, device="meta")
    outputs = torch.ops.cann_ops_nn.swiglu_group_quant.default(
        x, weight, quant_mode=5, round_scale=True, alpha=1.702
    )
    assert tuple(outputs[0].shape) == (3, 128)


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16])
def test_quant_mode_five_meta_accepts_low_precision_weight(weight_dtype):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((3,), dtype=weight_dtype, device="meta")
    _, scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant.default(
        x, weight, quant_mode=5, round_scale=True
    )
    assert scale.dtype == torch.float8_e8m0fnu
    assert tuple(scale.shape) == (3, 2, 2)


def test_fp32_weight_without_new_args_keeps_legacy_defaults():
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="meta")
    weight = torch.empty((3,), dtype=torch.float32, device="meta")
    _, scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant.default(x, weight)
    assert scale.dtype == torch.float32
    assert tuple(scale.shape) == (3, 1)


@pytest.mark.parametrize("kwargs", [{"alpha": 1.0}, {"bias": 0.0}])
def test_identity_attrs_keep_torch_legacy_defaults(kwargs):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="meta")
    _, scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant.default(x, **kwargs)
    assert scale.dtype == torch.float32
    assert tuple(scale.shape) == (3, 1)


@pytest.mark.parametrize("dst_type", [296, 297])
def test_quant_mode_one_meta_keeps_fp4_output_contract(dst_type):
    _load_package()
    x = torch.empty((3, 256), dtype=torch.bfloat16, device="meta")
    y, scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant.default(
        x, dst_type=dst_type, quant_mode=1
    )
    assert y.dtype == torch.uint8 and tuple(y.shape) == (3, 64)
    assert scale.dtype == torch.float8_e8m0fnu and tuple(scale.shape) == (3, 2, 2)


def test_quant_mode_one_rejects_nondefault_alpha():
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="meta")
    with pytest.raises(RuntimeError, match="quant_mode=5"):
        torch.ops.cann_ops_nn.swiglu_group_quant.default(x, quant_mode=1, alpha=1.702)


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
def test_quant_mode_one_rejects_low_precision_weight_in_backend():
    _load_package()
    x = torch.empty((3, 256), dtype=torch.float16, device="npu")
    weight = torch.empty((3,), dtype=torch.float16, device="npu")
    with pytest.raises(
        RuntimeError, match=r"(?s)call aclnnSwigluGroupQuant failed, detail:.*weight"
    ):
        torch.ops.cann_ops_nn.swiglu_group_quant.default(
            x, weight, quant_mode=1, round_scale=True
        )


@pytest.mark.parametrize("output_origin", [False, True])
def test_quant_mode_five_aot_eager_fullgraph_uses_meta_contract(output_origin):
    _load_package()
    compiled = torch.compile(
        lambda x: torch.ops.cann_ops_nn.swiglu_group_quant.default(
            x,
            dst_type=292,
            quant_mode=5,
            round_scale=True,
            output_origin=output_origin,
            alpha=1.702,
        ),
        backend="aot_eager",
        fullgraph=True,
    )
    outputs = compiled(torch.empty((6, 256), dtype=torch.float16, device="meta"))
    assert [tuple(value.shape) for value in outputs] == [
        (6, 128),
        (6, 2, 2),
        (6, 128) if output_origin else (0,),
    ]


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
def test_quant_mode_five_rejects_rank_three_in_backend():
    _load_package()
    x = torch.empty((2, 3, 256), dtype=torch.float16, device="npu")
    with pytest.raises(
        RuntimeError,
        match=r"(?s)call aclnnSwigluGroupQuantV2 failed, detail:.*(?:dim num|rank|2D)",
    ):
        torch.ops.cann_ops_nn.swiglu_group_quant.default(
            x, dst_type=292, quant_mode=5, round_scale=True
        )


def test_legacy_mode_keeps_rank_three_contract():
    _load_package()
    x = torch.empty((2, 3, 256), dtype=torch.float16, device="meta")
    y, scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant.default(
        x, dst_type=292, quant_mode=0
    )
    assert tuple(y.shape) == (2, 3, 128)
    assert tuple(scale.shape) == (2, 3, 1)


@pytest.mark.skipif(not _npu_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("quant_mode", [1, 5])
def test_npu_output_matches_meta_contract(quant_mode):
    _load_package()
    x = torch.zeros((3, 256), dtype=torch.float16, device="npu")
    kwargs = dict(
        dst_type=292, quant_mode=quant_mode, round_scale=True, output_origin=True
    )
    expected = torch.ops.cann_ops_nn.swiglu_group_quant.default(x.to("meta"), **kwargs)
    actual = torch.ops.cann_ops_nn.swiglu_group_quant.default(x, **kwargs)
    torch.npu.synchronize()
    assert [(v.shape, v.dtype) for v in actual] == [
        (v.shape, v.dtype) for v in expected
    ]
    assert torch.count_nonzero(actual[2]).item() == 0
