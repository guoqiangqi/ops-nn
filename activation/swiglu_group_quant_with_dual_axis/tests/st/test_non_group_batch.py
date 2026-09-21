# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare non-group batch boundaries and scale shapes with actual operators."""

import importlib
import os

import pytest
import torch
import torch_npu


@pytest.mark.parametrize(
    "shape",
    [
        (64, 256),
        (128, 256),
        (65, 192),
        (4096, 256),
        (33, 256),
        (65, 1024),
        (65, 32768),
        (33, 320),
        (65, 768),
        (65, 1280),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dst", [291, 292])
@pytest.mark.parametrize("origin", [False, True])
def test_non_group_matches_operator_composition(shape, dtype, dst, origin):
    importlib.import_module(os.environ.get("SWIGLU_TORCH_PACKAGE", "cann_ops_nn"))
    torch.manual_seed(927)
    x = (torch.randn(shape) * 5).to(dtype).npu()
    f = torch.ops.cann_ops_nn.clipped_swiglu(
        x,
        group_index=None,
        dim=-1,
        alpha=1.702,
        limit=7.0,
        bias=1.0,
        interleaved=False,
        clamp_mode=0,
    )
    expected = torch_npu.npu_dynamic_mx_quant_with_dual_axis(
        f,
        dst_type=torch.float8_e5m2 if dst == 291 else torch.float8_e4m3fn,
        scale_alg=1,
    )
    actual = torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
        x, dst_type=dst, clamp_limit=7.0, alpha=1.702, bias=1.0, output_origin=origin
    )
    for index, (a, b) in enumerate(zip(actual[:4], expected)):
        assert a.shape == b.shape
        a, b = a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        # Exclude only unused tail scale slots; retain every batch boundary.
        if index == 1:
            a = a.flatten(-2)[..., : (f.shape[-1] + 31) // 32]
            b = b.flatten(-2)[..., : (f.shape[-1] + 31) // 32]
        elif index == 3:
            a = a.transpose(-1, -2).flatten(-3, -2)[..., : (f.shape[-2] + 31) // 32, :]
            b = b.transpose(-1, -2).flatten(-3, -2)[..., : (f.shape[-2] + 31) // 32, :]
        assert torch.equal(a.cpu(), b.cpu())
    if origin:
        assert actual[4].shape == f.shape
        assert torch.equal(actual[4].view(torch.uint8).cpu(), f.view(torch.uint8).cpu())
    else:
        assert tuple(actual[4].shape) == (0,)
