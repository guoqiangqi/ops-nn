# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Device regression: optional pre-weight origin must not change MX quantization."""

import importlib

import pytest
import torch
import torch_npu


@pytest.fixture(scope="module")
def operator():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    try:
        importlib.import_module("cann_ops_nn_custom")
    except ModuleNotFoundError:
        importlib.import_module("cann_ops_nn")
    return torch.ops.cann_ops_nn.swiglu_group_quant.default


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dst_type", [292, 291])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "rows,h", [(1, 128), (129, 128), (65, 384), (4, 512), (4096, 256)]
)
def test_optional_origin_preserves_quantization(
    operator, dtype, dst_type, weight_dtype, rows, h
):
    generator = torch.Generator().manual_seed(20260912)
    x = torch.randn((rows, h * 2), generator=generator).to(dtype).npu()
    weight = torch.linspace(-0.9, 1.1, rows).to(weight_dtype).npu()
    options = dict(
        dst_type=dst_type,
        quant_mode=5,
        block_size=32,
        round_scale=True,
        alpha=1.702,
        bias=1.0,
        clamp_limit=7.0,
        group_index=None,
    )
    without = operator(x, weight, output_origin=False, **options)
    with_origin = operator(x, weight, output_origin=True, **options)
    unweighted = operator(x, output_origin=True, **options)
    assert without[2].numel() == 0
    assert with_origin[2].shape == (rows, h)
    assert with_origin[2].dtype == dtype
    # Compare bytes, including sign-of-zero and scale padding; no tolerance relaxation.
    for actual, expected in zip(with_origin[:2], without[:2]):
        assert torch.equal(
            actual.cpu().view(torch.uint8), expected.cpu().view(torch.uint8)
        )
    # Weight affects quantization, never the optional activation output.
    assert torch.equal(with_origin[2].cpu(), unweighted[2].cpu())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "weight_dtype", [None, torch.float16, torch.bfloat16, torch.float32]
)
@pytest.mark.parametrize("rows,h", [(5, 32), (65, 96), (129, 384)])
def test_mode5_matches_clipped_swiglu_and_dynamic_mx_quant(
    operator, dtype, weight_dtype, rows, h
):
    generator = torch.Generator().manual_seed(20260920 + rows + h)
    x = (torch.randn((rows, h * 2), generator=generator) * 3).to(dtype).npu()
    weight = None
    if weight_dtype is not None:
        weight = torch.linspace(0.1, 1.1, rows).to(weight_dtype).npu()

    a, b = x[..., :h].float(), x[..., h:].float()
    origin = (
        a.clamp(max=7.0)
        * torch.sigmoid(1.702 * a.clamp(max=7.0))
        * (b.clamp(-7.0, 7.0) + 1.0)
    ).to(x.dtype)
    actual_y, actual_scale, actual_origin = operator(
        x,
        weight=weight,
        group_index=None,
        dst_type=292,
        quant_mode=5,
        block_size=32,
        round_scale=True,
        clamp_limit=7.0,
        output_origin=True,
        alpha=1.702,
        bias=1.0,
    )

    torch.testing.assert_close(
        actual_origin.float(), origin.float(), rtol=1e-2, atol=1e-2
    )
    quant_input = actual_origin
    if weight is not None:
        quant_input = (actual_origin.float() * weight.float().reshape(rows, 1)).to(
            x.dtype
        )
    expected_y, expected_scale = torch_npu.npu_dynamic_mx_quant(
        quant_input, dst_type=torch.float8_e4m3fn, scale_alg=1
    )

    assert torch.equal(
        actual_y.cpu().view(torch.uint8), expected_y.cpu().view(torch.uint8)
    )
    assert torch.equal(
        actual_scale.cpu().view(torch.uint8), expected_scale.cpu().view(torch.uint8)
    )
