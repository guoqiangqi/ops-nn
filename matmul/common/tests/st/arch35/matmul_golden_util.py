#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
matmul golden 公共入口（总 util）。

matmul 类算子的 golden 资产只需引用本模块，即可调用全部公共功能函数。
内部按功能类别拆分为：

  matmul_dtype_util      dtype 常量、名称解析与 cast、精度截断
  matmul_rearrange_util  ND/NZ 排布（transdata）、transpose 等结构变换
  matmul_quant_util      量化参数编解码、scale 生成/规整、weight pack/unpack
  matmul_compare_util    isclose / numeric ULP 数据对比

本模块自身保留 torch<->numpy 桥接（torch_to_numpy / to_numpy / write_back /
out_dtype_name）并统一 re-export 上述模块的公共符号。依赖方向为单向
（总入口 -> 功能模块）；功能模块如需调用 torch_to_numpy，采用函数级延迟
导入，避免循环依赖。
"""

import numpy as np
import ml_dtypes

from matmul_dtype_util import (
    np_fp4_e2m1,
    np_fp4_e1m2,
    np_hif8,
    np_mx_scale,
    np_bfloat16,
    np_fp8_e4m3,
    np_fp8_e5m2,
    np_int4,
    dtype_to_str,
    cast_output_dtype,
    torch_dtype_to_str,
    get_dtype_name,
    get_intermediate_dtype,
    truncate,
    hf32_truncate_np,
    e8m0_to_float,
)
from matmul_rearrange_util import (
    transpose_last_two_dims,
    gen_axes_for_transpose,
    detect_transpose_from_strides,
    nz_to_nd,
    nz_to_nd_if_needed,
    get_nz_n0,
    nz_2d_to_nd,
    nd_to_nz,
)
from matmul_quant_util import (
    ceil_div,
    scale_generate,
    f32_2_s9,
    needs_scale_generate,
    sanitize_e8m0_scale,
    u64_to_deq_scale,
    u64_to_offset,
    pack_u64_scale,
    generate_u64_scale,
    decode_u64_scale,
    unpack_groupsize,
    get_effective_group_size,
    pack_group_sizes,
    pack_int32_from_int4,
    pack_int32_from_fp4,
    unpack_int32_to_int4,
    unpack_float_to_fp4,
    FP4_E2M1_TABLE,
)
from matmul_compare_util import (
    isclose_compare,
    numeric_ulp_compare,
)


# ============================================================================
# torch<->numpy conversions
# ============================================================================


def torch_to_numpy(tensor):
    """将 PyTorch tensor 转换为 numpy array，处理 bfloat16 和 float8 等特殊类型。"""
    import torch

    if tensor is None:
        return None

    # If already a numpy array, return as-is
    if isinstance(tensor, np.ndarray):
        return tensor

    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(ml_dtypes.bfloat16)

    _TORCH_FP8_TO_NP = {
        torch.float8_e4m3fn: ml_dtypes.float8_e4m3fn,
        torch.float8_e5m2: ml_dtypes.float8_e5m2,
    }
    if hasattr(torch, "hifloat8"):
        _TORCH_FP8_TO_NP[torch.hifloat8] = np_hif8
    if hasattr(torch, "float8_e8m0"):
        _TORCH_FP8_TO_NP[torch.float8_e8m0] = np_mx_scale
    if hasattr(torch, "float8_e8m0fnu"):
        _TORCH_FP8_TO_NP[torch.float8_e8m0fnu] = np_mx_scale

    np_dt = _TORCH_FP8_TO_NP.get(tensor.dtype)
    if np_dt is not None:
        return tensor.view(torch.uint8).numpy().view(np_dt)
    return tensor.numpy()


# ============================================================================
# Input write-back
# ============================================================================


def write_back(dst, src):
    """将 src 数据 in-place 写回 dst（torch.Tensor 用 copy_，numpy 用 copyto）。

    用于 customize_inputs 场景：框架不捕获返回值时，需要将新生成的数据
    写回原始 tensor/array，使修改对后续 NPU 执行可见。
    """
    import torch

    if isinstance(dst, torch.Tensor):
        if isinstance(src, torch.Tensor):
            dst.copy_(src.to(dst.dtype))
        else:
            dst.copy_(torch.from_numpy(src).to(dst.dtype))
    else:
        if isinstance(src, torch.Tensor):
            src = src.detach().cpu().numpy()
        np.copyto(dst, src.astype(dst.dtype))


def to_numpy(*tensors):
    """将多个输入统一转为 numpy（None 与 ndarray 原样返回）。

    等价于对每个元素调用 torch_to_numpy，便于一次转换多输入。
    """
    return tuple(torch_to_numpy(t) for t in tensors)


def out_dtype_name(out, fallback):
    """返回输出 dtype 名：优先取 out，其次按 fallback 类型解析。

    out 可为 torch.Tensor / numpy.ndarray / None；fallback 为
    numpy.ndarray 或 torch.Tensor。
    """
    if out is not None:
        out_np = torch_to_numpy(out)
        if out_np is not None:
            return dtype_to_str(out_np.dtype)
    if isinstance(fallback, np.ndarray):
        return dtype_to_str(fallback.dtype)
    return torch_dtype_to_str(fallback.dtype)


__all__ = [
    # dtype
    "np_fp4_e2m1",
    "np_fp4_e1m2",
    "np_hif8",
    "np_mx_scale",
    "np_bfloat16",
    "np_fp8_e4m3",
    "np_fp8_e5m2",
    "np_int4",
    "dtype_to_str",
    "cast_output_dtype",
    "torch_dtype_to_str",
    "get_dtype_name",
    "get_intermediate_dtype",
    "truncate",
    "hf32_truncate_np",
    "e8m0_to_float",
    # rearrange
    "transpose_last_two_dims",
    "gen_axes_for_transpose",
    "detect_transpose_from_strides",
    "nz_to_nd",
    "nz_to_nd_if_needed",
    "get_nz_n0",
    "nz_2d_to_nd",
    "nd_to_nz",
    # quant
    "ceil_div",
    "scale_generate",
    "f32_2_s9",
    "needs_scale_generate",
    "sanitize_e8m0_scale",
    "u64_to_deq_scale",
    "u64_to_offset",
    "pack_u64_scale",
    "generate_u64_scale",
    "decode_u64_scale",
    "unpack_groupsize",
    "get_effective_group_size",
    "pack_group_sizes",
    "pack_int32_from_int4",
    "pack_int32_from_fp4",
    "unpack_int32_to_int4",
    "unpack_float_to_fp4",
    "FP4_E2M1_TABLE",
    # compare
    "isclose_compare",
    "numeric_ulp_compare",
    # torch bridge
    "torch_to_numpy",
    "write_back",
    "to_numpy",
    "out_dtype_name",
]
