# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare the grouped fused operator with the documented small-operator Golden."""

import importlib
import math
import os

import pytest
import torch
import torch_npu


DEVICE = int(os.environ.get("SWIGLU_NPU_DEVICE", "0"))


@pytest.fixture(scope="module", autouse=True)
def load_ops():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    torch.npu.set_device(DEVICE)
    importlib.import_module(
        os.environ.get("SWIGLU_TORCH_PACKAGE", "cann_ops_nn_custom")
    )


def clipped_swiglu(x, alpha=1.702, limit=7.0, bias=1.0):
    h = x.shape[-1] // 2
    a = x[:, :h].float().clamp(max=limit)
    b = x[:, h:].float().clamp(min=-limit, max=limit)
    return (a * torch.sigmoid(alpha * a) * (b + bias)).to(x.dtype)


def assert_scale1_equal(actual, expected, rows, h):
    valid_blocks = math.ceil(h / 32)
    actual_bytes = actual.contiguous().view(torch.uint8).cpu().reshape(rows, -1)
    expected_bytes = expected.contiguous().view(torch.uint8).cpu().reshape(rows, -1)
    assert torch.equal(actual_bytes[:, :valid_blocks], expected_bytes[:, :valid_blocks])


def assert_grouped_scale_equal(actual, expected, ends):
    actual_bytes = actual.contiguous().view(torch.uint8).cpu()
    expected_bytes = expected.contiguous().view(torch.uint8).cpu()
    pair_offset = 0
    group_begin = 0
    for group_end in ends:
        block_count = math.ceil((group_end - group_begin) / 32)
        pair_count = math.ceil(block_count / 2)
        actual_group = actual_bytes[pair_offset : pair_offset + pair_count]
        expected_group = expected_bytes[pair_offset : pair_offset + pair_count]
        assert torch.equal(actual_group[..., 0], expected_group[..., 0])
        if block_count % 2 == 0:
            assert torch.equal(actual_group[..., 1], expected_group[..., 1])
        elif pair_count > 1:
            assert torch.equal(actual_group[:-1, ..., 1], expected_group[:-1, ..., 1])
        pair_offset += pair_count
        group_begin = group_end


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "weight_dtype", [None, torch.float16, torch.bfloat16, torch.float32]
)
@pytest.mark.parametrize(
    "rows,h,ends",
    [
        (65, 96, [17, 33, 65]),
        (64, 32, [64]),
        (64, 64, [64]),
        (64, 96, [64]),
        (64, 160, [64]),
        (64, 224, [64]),
        (33, 96, [1, 17, 33]),
        (65, 288, [17, 33, 65]),
        (65, 384, [17, 33, 65]),
    ],
)
@pytest.mark.parametrize("dst_type", [291, 292])
def test_grouped_matches_small_operator_golden(
    dtype, weight_dtype, rows, h, ends, dst_type=292
):
    generator = torch.Generator().manual_seed(20260920 + rows + h)
    x = (
        (torch.randn((rows, h * 2), generator=generator) * 3)
        .to(dtype)
        .to(f"npu:{DEVICE}")
    )
    group_index = torch.tensor(ends, dtype=torch.int64, device=f"npu:{DEVICE}")
    weight = None
    origin = clipped_swiglu(x)
    if weight_dtype is not None:
        weight = torch.linspace(0.1, 1.1, rows).to(weight_dtype).to(f"npu:{DEVICE}")
    actual = torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        x,
        weight=weight,
        group_index=group_index,
        dst_type=dst_type,
        quant_mode=1,
        clamp_limit=7.0,
        output_origin=True,
        alpha=1.702,
        bias=1.0,
    )

    torch.testing.assert_close(actual[4].float(), origin.float(), rtol=1e-2, atol=1e-2)
    quant_input = actual[4]
    if weight is not None:
        quant_input = (actual[4].float() * weight.float().reshape(rows, 1)).to(x.dtype)
    quant_dtype = torch.float8_e5m2 if dst_type == 291 else torch.float8_e4m3fn
    expected_y1, expected_scale1 = torch_npu.npu_dynamic_mx_quant(
        quant_input, dst_type=quant_dtype, scale_alg=1
    )
    expected_y2, expected_scale2 = torch_npu.npu_grouped_dynamic_mx_quant(
        quant_input,
        group_index.to(
            torch.int32
        ),  # Reference V2 API requires INT32; fused input remains INT64.
        round_mode="rint",
        dst_type=quant_dtype,
        blocksize=32,
        scale_alg=1,
    )

    expected = (expected_y1, expected_scale1, expected_y2, expected_scale2)
    for actual_tensor, expected_tensor in zip(actual[:4], expected):
        assert actual_tensor.shape == expected_tensor.shape
    assert torch.equal(
        actual[0].view(torch.uint8).cpu(), expected_y1.view(torch.uint8).cpu()
    )
    assert_scale1_equal(actual[1], expected_scale1, rows, h)
    assert torch.equal(
        actual[2].view(torch.uint8).cpu(), expected_y2.view(torch.uint8).cpu()
    )
    assert_grouped_scale_equal(actual[3], expected_scale2, ends)
