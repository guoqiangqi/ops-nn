# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
import ctypes.util
import os

import pytest
import torch

import cann_ops_nn
from cann_ops_nn.ops.activation.swiglu_group import builder as swiglu_group_builder
from cann_ops_nn.ops.activation.swiglu_group_quant import (
    TORCH_NPU_HIFLOAT8,
    TORCH_NPU_FLOAT4_E2M1,
    TORCH_NPU_FLOAT8_E4M3FN,
    builder as swiglu_group_quant_builder,
)


def _can_resolve_symbol(symbol_name):
    search_names = ["libcust_opapi.so", "libopapi.so", "libopapi_nn.so"]
    search_dirs = []
    for env_name in ("LD_LIBRARY_PATH",):
        search_dirs.extend(path for path in os.environ.get(env_name, "").split(":") if path)
    cann_path = os.environ.get("ASCEND_HOME_PATH")
    if cann_path:
        search_dirs.extend([
            os.path.join(cann_path, "lib64"),
            os.path.join(cann_path, "x86_64-linux", "lib64"),
        ])

    for lib_name in search_names:
        candidates = [lib_name]
        found = ctypes.util.find_library(lib_name.removeprefix("lib").removesuffix(".so"))
        if found:
            candidates.append(found)
        candidates.extend(os.path.join(path, lib_name) for path in search_dirs)
        for candidate in candidates:
            try:
                lib = ctypes.CDLL(candidate)
                getattr(lib, symbol_name)
                return True
            except (OSError, AttributeError):
                continue
    return False


def _swiglu_ref(x, weight=None, clamp_limit=-1.0):
    half = x.size(-1) // 2
    left = x[..., :half].float()
    right = x[..., half:].float()
    if clamp_limit > 0:
        left = left.clamp(max=clamp_limit)
        right = right.clamp(min=-clamp_limit, max=clamp_limit)
    out = torch.nn.functional.silu(left) * right
    if weight is not None:
        out = out.reshape(-1, half)
        out = out * weight.reshape(-1, 1).float()
        out = out.reshape(*x.shape[:-1], half)
    return out.to(x.dtype)


def test_ops_are_registered():
    assert hasattr(torch.ops.cann_ops_nn, "swiglu_group")
    assert hasattr(torch.ops.cann_ops_nn, "swiglu_group_quant")
    assert cann_ops_nn is not None


def test_swiglu_group_meta_shape_and_dtype():
    x = torch.empty((2, 3, 512), dtype=torch.float16, device="meta")
    out = torch.ops.cann_ops_nn.swiglu_group(x, clamp_limit=1.0)
    assert out.shape == (2, 3, 256)
    assert out.dtype == torch.float16
    assert out.device.type == "meta"


def test_swiglu_group_quant_meta_block_mx_and_fp4():
    x = torch.empty((2, 512), dtype=torch.float16, device="meta")

    y, y_scale = torch.ops.cann_ops_nn.swiglu_group_quant(x)
    assert y.shape == (2, 256)
    assert y.dtype == torch.float8_e4m3fn
    assert y_scale.shape == (2, 2)
    assert y_scale.dtype == torch.float32

    y, y_scale = torch.ops.cann_ops_nn.swiglu_group_quant(
        x, dst_type=TORCH_NPU_FLOAT8_E4M3FN, quant_mode=1, block_size=32, round_scale=True
    )
    assert y.shape == (2, 256)
    assert y_scale.shape == (2, 4, 2)
    assert y_scale.dtype == torch.float8_e8m0fnu

    y, y_scale = torch.ops.cann_ops_nn.swiglu_group_quant(
        x, dst_type=TORCH_NPU_FLOAT4_E2M1, quant_mode=1, block_size=32, round_scale=True
    )
    assert y.shape == (2, 128)
    assert y.dtype == torch.uint8
    assert y_scale.shape == (2, 4, 2)
    assert y_scale.dtype == torch.float8_e8m0fnu

    group_index = torch.empty((3,), dtype=torch.int64, device="meta")
    y, y_scale = torch.ops.cann_ops_nn.swiglu_group_quant(
        x, group_index=group_index, dst_type=TORCH_NPU_HIFLOAT8, quant_mode=3
    )
    assert y.shape == (2, 256)
    assert y.dtype == torch.uint8
    assert y_scale.shape == (3,)
    assert y_scale.dtype == torch.float32


def test_swiglu_group_quant_meta_rejects_output_origin():
    x = torch.empty((2, 512), dtype=torch.float16, device="meta")
    with pytest.raises(RuntimeError, match="output_origin must be false"):
        torch.ops.cann_ops_nn.swiglu_group_quant(
            x, dst_type=TORCH_NPU_FLOAT8_E4M3FN, output_origin=True
        )


def test_activation_args_after_x_are_keyword_only():
    x = torch.empty((2, 512), dtype=torch.float16, device="meta")
    with pytest.raises(RuntimeError, match="takes 1 positional argument"):
        torch.ops.cann_ops_nn.swiglu_group(x, None)
    with pytest.raises(RuntimeError, match="takes 1 positional argument"):
        torch.ops.cann_ops_nn.swiglu_group_quant(x, None)


def test_activation_jit_builders_load():
    assert hasattr(swiglu_group_builder.load(verbose=False), "swiglu_group")
    assert hasattr(swiglu_group_quant_builder.load(verbose=False), "swiglu_group_quant")


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU is unavailable")
@pytest.mark.skipif(
    not _can_resolve_symbol("aclnnSwigluGroupGetWorkspaceSize"),
    reason="aclnnSwigluGroup is not installed in opapi libraries",
)
def test_swiglu_group_npu_runs():
    x = torch.randn((2, 512), dtype=torch.float16, device="npu")
    weight = torch.rand((2,), dtype=torch.float32, device="npu")
    out = torch.ops.cann_ops_nn.swiglu_group(x, weight=weight, clamp_limit=1.0)
    expected = _swiglu_ref(x.cpu(), weight.cpu(), 1.0)
    torch.npu.synchronize()
    assert out.shape == (2, 256)
    assert torch.allclose(out.cpu(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU is unavailable")
@pytest.mark.skipif(
    not _can_resolve_symbol("aclnnSwigluGroupQuantGetWorkspaceSize"),
    reason="aclnnSwigluGroupQuant is not installed in opapi libraries",
)
def test_swiglu_group_quant_npu_runs():
    x = torch.randn((2, 512), dtype=torch.float16, device="npu")
    y, y_scale = torch.ops.cann_ops_nn.swiglu_group_quant(x)
    torch.npu.synchronize()
    assert y.shape == (2, 256)
    assert y.dtype == torch.float8_e4m3fn
    assert y_scale.shape == (2, 2)
    assert y_scale.dtype == torch.float32
