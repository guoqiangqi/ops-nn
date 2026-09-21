#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Keep single-axis mode 5 and dual-axis route 1 byte-identical."""

import importlib
import os

import pytest
import torch


DEVICE = int(os.environ.get("SWIGLU_NPU_DEVICE", "0"))


@pytest.fixture(scope="module", autouse=True)
def load_ops():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    torch.npu.set_device(DEVICE)
    importlib.import_module(
        os.environ.get("SWIGLU_TORCH_PACKAGE", "cann_ops_nn_custom")
    )


CASES = [
    (torch.float16, None, 5, 32, 292, False),
    (torch.bfloat16, None, 7, 64, 291, True),
    (torch.float16, None, 9, 96, 292, True),
    (torch.float16, None, 64, 256, 292, False),
    (torch.bfloat16, None, 65, 384, 291, True),
    (torch.float16, torch.float16, 67, 384, 292, True),
    (torch.bfloat16, torch.bfloat16, 69, 384, 291, True),
    (torch.bfloat16, torch.float32, 71, 384, 292, True),
]


@pytest.mark.parametrize("x_dtype,weight_dtype,rows,cols,dst_type,output_origin", CASES)
def test_single_mode5_matches_dual_route1(
    x_dtype, weight_dtype, rows, cols, dst_type, output_origin
):
    generator = torch.Generator().manual_seed(20260918 + rows)
    x = (
        torch.randn((rows, cols * 2), generator=generator)
        .to(x_dtype)
        .to(f"npu:{DEVICE}")
    )
    weight = None
    group_index = None
    if weight_dtype is not None:
        weight = (
            (torch.rand(rows, generator=generator) + 0.1)
            .to(weight_dtype)
            .to(f"npu:{DEVICE}")
        )
        group_index = torch.tensor(
            [rows // 3, 2 * rows // 3, rows], dtype=torch.int64, device=f"npu:{DEVICE}"
        )

    single = torch.ops.cann_ops_nn.swiglu_group_quant(
        x,
        weight=weight,
        group_index=None,
        dst_type=dst_type,
        quant_mode=5,
        block_size=32,
        round_scale=True,
        clamp_limit=7.0,
        output_origin=output_origin,
        alpha=1.702,
        bias=1.0,
    )
    dual = torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        x,
        weight=weight,
        group_index=group_index,
        dst_type=dst_type,
        quant_mode=1,
        clamp_limit=7.0,
        output_origin=output_origin,
        alpha=1.702,
        bias=1.0,
    )

    # Raw-byte comparison deliberately includes the FP8 sign bit and every scale slot.
    assert torch.equal(
        single[0].cpu().view(torch.uint8), dual[0].cpu().view(torch.uint8)
    )
    assert torch.equal(
        single[1].cpu().view(torch.uint8), dual[1].cpu().view(torch.uint8)
    )
    if output_origin:
        assert torch.equal(
            single[2].cpu().view(torch.uint8), dual[4].cpu().view(torch.uint8)
        )
