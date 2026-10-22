#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
rotate_quant kernel golden 实现。

计算流程:
1. 旋转变换: Y = (x.reshape(-1, K) @ rotation).reshape(x.shape), rotation 支持 (K,K) 或 (N/K,K,K)
2. 矩阵乘中间精度 bfloat16 (Fixpipe F322BF16)
3. 可选 clamp: alpha 在 (0,1) 内时, 按 32 一组求 groupMax, Y clamp 到 ±alpha*groupMax
4. MX 量化: group=32, scale=e8m0, 输出 y + scale
"""

import copy
import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)
import matmul_golden_util as _util
sys.path.insert(0, os.path.dirname(__file__))
from rotate_quant_compare import compare_outputs

np_bfloat16 = _util.np_bfloat16
np_fp4_e2m1 = _util.np_fp4_e2m1
np_fp8_e4m3 = _util.np_fp8_e4m3
np_fp8_e5m2 = _util.np_fp8_e5m2
np_mx_scale = _util.np_mx_scale

MXFP4_DST_DTYPE = 40
FP8_E4M3FN_DST_DTYPE = 36
FP8_E5M2_DST_DTYPE = 35

_MX_DTYPE_MAP = {
    "float4_e2m1": np_fp4_e2m1,
    "float8_e4m3fn": np_fp8_e4m3,
    "float8_e5m2": np_fp8_e5m2,
}

_Y_DTYPE_TO_MX = {
    MXFP4_DST_DTYPE: "float4_e2m1",
    FP8_E4M3FN_DST_DTYPE: "float8_e4m3fn",
    FP8_E5M2_DST_DTYPE: "float8_e5m2",
}


# ============================================================================
# MX quantize (numpy implementation, 与 flat_quant 算法一致)
# ============================================================================


def mx_quantize(
    fp_array: np.ndarray,
    mx_ele_dtype: str = "float4_e2m1",
    axis: int = -1,
    block_size: int = 32,
    round_mode: str = "rint",
    scale_alg: int = 0,
    dst_type_max: float = 0,
) -> tuple:
    """quantize BFP16/FP16/FP32 to MX dtypes."""

    def _mx_reshape_to_blocks(fp_array, axis, block_size):
        fp_array = np.expand_dims(fp_array, axis=axis + 1)
        orig_shape = fp_array.shape
        pad = [[0, 0] for _ in range(len(orig_shape))]
        pad_size = orig_shape[axis] % block_size
        pad[axis][1] = block_size - pad_size
        if pad_size > 0:
            fp_array = np.pad(fp_array, pad, "constant")
        padded_shape = fp_array.shape
        reshape = list(padded_shape)
        reshape[axis + 1] = block_size
        reshape[axis] = reshape[axis] // block_size
        fp_array = fp_array.reshape(reshape)
        return fp_array, orig_shape, padded_shape

    def _mx_round_mantissa(fp_array, round_mode):
        if round_mode in ("rint", "even"):
            fp_array = np.rint(fp_array)
        elif round_mode in ("round", "nearest"):
            sign = np.signbit(fp_array)
            rounded_abs = np.floor(
                np.abs(fp_array) + np.array([0.5], dtype=fp_array.dtype)
            )
            fp_array = np.where(sign, -rounded_abs, rounded_abs)
        elif round_mode == "floor":
            fp_array = np.floor(fp_array)
        elif round_mode == "ceil":
            fp_array = np.ceil(fp_array)
        elif round_mode == "trunc":
            fp_array = np.trunc(fp_array)
        else:
            raise Exception(f"Unrecognized round method {round_mode}")
        return fp_array

    def _mx_calculate_share_exp(fp_array, scale_axis, mx_ele_dtype):
        FP32_EXPONENT_BIAS = 127
        FP32_MIN_NORMAL = 2 ** (-FP32_EXPONENT_BIAS + 1)
        ele_emax = 0
        mx_dtype = str(mx_ele_dtype)
        if "float4_e2m1" in mx_dtype:
            ele_emax = 2
        elif "float8_e4m3fn" in mx_dtype:
            ele_emax = 8
        elif "float8_e5m2" in mx_dtype:
            ele_emax = 15
        fp_abs_max = np.max(np.abs(fp_array), axis=scale_axis, keepdims=True)
        res = (
            np.floor(
                np.log2(
                    fp_abs_max.astype(np.float64) + FP32_MIN_NORMAL * (fp_abs_max == 0)
                )
            ).astype(np.float32)
            - ele_emax
        )
        res[fp_abs_max == 0] = -float("inf")
        return res

    def _mx_calculate_share_exp_nv(
        fp_array, scale_axis, mx_ele_dtype, max_norm, subnormal
    ):
        fp_abs_max = np.max(np.abs(fp_array), axis=scale_axis, keepdims=True).astype(
            np.float32
        )
        fp_abs_max_orig = fp_abs_max.copy()
        s_fp32 = fp_abs_max / max_norm
        binary_ints = np.array(s_fp32.view(np.uint32))
        exponent_mask = np.uint32(0x7F800000)
        mantissa_mask = np.uint32(0x007FFFFF)
        exponents = (binary_ints & exponent_mask) >> 23
        exponents_int16 = exponents.astype(np.int16)
        mantissas = binary_ints & mantissa_mask
        condition_1 = (exponents_int16 > 0) & (exponents_int16 < 254) & (mantissas > 0)
        if subnormal:
            condition_2 = (exponents_int16 == 0) & (mantissas > 2**22)
        else:
            condition_2 = False
        exponents_int16 = np.where(
            (condition_1 | condition_2), exponents_int16 + 1, exponents_int16
        )
        res = (exponents_int16 - 127).astype(np.float32)
        res[fp_abs_max_orig == 0] = -float("inf")
        return res

    def _mx_calculate_share_exp_dynamic_dtype_range(
        fp_array, scale_axis, mx_ele_dtype, max_norm, subnormal
    ):
        fp_abs_max = np.max(np.abs(fp_array), axis=scale_axis, keepdims=True).astype(
            np_bfloat16
        )
        binary_ints = np.array(fp_abs_max.view(np.uint16))
        exponent_mask = np.uint16(0x7F80)
        mantissa_mask = np.uint16(0x007F)
        exponents = (binary_ints & exponent_mask) >> 7
        exponents_int16 = exponents.astype(np.int16)
        mantissas = binary_ints & mantissa_mask
        mantissas = mantissas.astype(np.uint16)
        threshold = np.uint16(0x0040) if max_norm == 6 else np.uint16(0x0060)
        condition = mantissas > threshold
        exponents_int16_1 = np.where((condition), exponents_int16 + 1, exponents_int16)
        exponents_int16_1 -= 2
        res = (exponents_int16_1 - 127).astype(np.float32)
        res[exponents_int16 == 255] = float("inf")
        res[fp_abs_max == 0] = -float("inf")
        return res

    def get_dtype_range(dt):
        if "bfloat16" in str(dt):
            return -float.fromhex("0x1.FEp127"), float.fromhex("0x1.FEp127")
        if "uint4" in str(dt):
            return 0, 15
        if "int4" in str(dt):
            return -8, 7
        if "bool" in str(dt):
            return 0, 1
        if "float4_e2m1" in str(dt):
            return -float.fromhex("0x1.8p2"), float.fromhex("0x1.8p2")
        if "float8_e8m0" in str(dt):
            return float.fromhex("0x1.p-127"), float.fromhex("0x1.p127")
        if "float8_e5m2" in str(dt):
            return -float.fromhex("0x1.Cp15"), float.fromhex("0x1.Cp15")
        if "float8_e4m3fn" in str(dt):
            return -float.fromhex("0x1.Cp8"), float.fromhex("0x1.Cp8")
        numpy_dtype = np.dtype(dt)
        if numpy_dtype.kind in "iu":
            numpy_info = np.iinfo(numpy_dtype)
        else:
            numpy_info = np.finfo(numpy_dtype)
        return numpy_info.min, numpy_info.max

    def _mx_quantize_to_element_format(fp_array, share_exp, mx_ele_dtype, round_mode):
        mx_dtype = str(mx_ele_dtype)
        exp_bits = 0
        mantissa_bits = 0
        if "float4_e2m1" in mx_dtype:
            exp_bits = 2
            mantissa_bits = 1
        elif "float8_e4m3fn" in mx_dtype:
            exp_bits = 4
            mantissa_bits = 3
        elif "float8_e5m2" in mx_dtype:
            exp_bits = 5
            mantissa_bits = 2

        max_norm = get_dtype_range(mx_dtype)[1]
        if scale_alg == 1 or (
            scale_alg == 2 and dst_type_max != 6 and dst_type_max != 7
        ):
            ret = fp_array / (2**share_exp)
        else:
            ret = np.where(
                share_exp == -127,
                np.where(fp_array >= 0, 0.0, -0.0),
                fp_array / (2**share_exp),
            )
        private_exp = np.floor(
            np.log2(np.abs(ret.astype(np.float64)) + (ret == 0))
        ).astype(fp_array.dtype, copy=False)
        if "float8_e4m3fn" in mx_dtype or "float8_e5m2" in mx_dtype:
            min_exp = -(2 ** (exp_bits - 1)) + 2
        else:
            min_exp = -(2 ** (exp_bits - 1)) + exp_bits
        private_exp = private_exp.clip(min=min_exp)
        ret = ret / (2**private_exp) * (2**mantissa_bits)
        ret = _mx_round_mantissa(ret, round_mode)
        ret = ret / (2**mantissa_bits) * (2**private_exp)
        np.clip(ret, a_min=-max_norm, a_max=max_norm, out=ret)
        return ret

    def pad_to_even(tensor, axis):
        shape = tensor.shape
        length = shape[axis]
        if length % 2 == 0:
            return tensor
        pad_width = [(0, 0)] * tensor.ndim
        pad_width[axis] = (0, 1)
        padded_tensor = np.pad(
            tensor, pad_width, mode="constant", constant_values=2**-127
        )
        return padded_tensor

    def _mx_undo_reshape_to_blocks(fp_array, axis, orig_shape, padded_shape):
        fp_array = fp_array.reshape(padded_shape)
        if tuple(padded_shape) != tuple(orig_shape):
            slices = [slice(0, x) for x in orig_shape]
            fp_array = fp_array[tuple(slices)]
        fp_array = np.squeeze(fp_array, axis=axis + 1)
        return fp_array

    if not isinstance(fp_array, np.ndarray):
        raise RuntimeError(
            f"Input tensor to be quantized should be numpy array. But got {type(fp_array)}"
        )
    if fp_array.dtype.name not in ("bfloat16", "float16", "float32"):
        raise RuntimeError(
            f"Dtype of input tensor to be quantized is not supported: {fp_array.dtype.name}"
        )
    if mx_ele_dtype not in (
        "float4_e2m1",
        "float8_e4m3fn",
        "float8_e5m2",
    ):
        raise NotImplementedError(f"Not support {mx_ele_dtype} yet!")

    axis = len(fp_array.shape) + axis if axis < 0 else axis
    postAxis = 1
    for dim in fp_array.shape[axis + 1 :]:
        postAxis = postAxis * dim
    fp_array, orig_shape, padded_shape = _mx_reshape_to_blocks(
        fp_array, axis, block_size
    )
    if scale_alg == 0:
        share_exp = _mx_calculate_share_exp(
            fp_array, scale_axis=axis + 1, mx_ele_dtype=mx_ele_dtype
        )
    elif scale_alg == 1:
        if mx_ele_dtype in ("float4_e2m1",):
            raise RuntimeError("scale_alg = 1 is only supported by float8")
        share_exp = _mx_calculate_share_exp_nv(
            fp_array,
            scale_axis=axis + 1,
            mx_ele_dtype=mx_ele_dtype,
            max_norm=get_dtype_range(mx_ele_dtype)[1],
            subnormal=True,
        )
    elif scale_alg == 2:
        if mx_ele_dtype not in ("float4_e2m1"):
            raise RuntimeError("scale_alg = 2 is only supported by float4_e2m1")
        if dst_type_max == 0:
            dst_type_max = 6
        if dst_type_max == 6 or dst_type_max == 7:
            if (
                postAxis < 64
                and axis != (len(orig_shape) - 2)
                and fp_array.dtype.name in ("float16")
            ):
                share_exp = _mx_calculate_share_exp_nv(
                    fp_array,
                    scale_axis=axis + 1,
                    mx_ele_dtype=mx_ele_dtype,
                    max_norm=dst_type_max,
                    subnormal=False,
                )
            else:
                share_exp = _mx_calculate_share_exp_dynamic_dtype_range(
                    fp_array,
                    scale_axis=axis + 1,
                    mx_ele_dtype=mx_ele_dtype,
                    max_norm=dst_type_max,
                    subnormal=False,
                )
        else:
            share_exp = _mx_calculate_share_exp_nv(
                fp_array,
                scale_axis=axis + 1,
                mx_ele_dtype=mx_ele_dtype,
                max_norm=dst_type_max,
                subnormal=False,
            )
    else:
        raise RuntimeError(f"scale_alg is not supported: {scale_alg}")

    scale_emax = 2 ** (8 - 1) - 1  # 8 for E8M0
    share_exp[share_exp > scale_emax] = float("NaN")
    share_exp[share_exp < -scale_emax] = -scale_emax

    ele_array = _mx_quantize_to_element_format(
        fp_array, share_exp, mx_ele_dtype, round_mode
    )
    ele_array = _mx_undo_reshape_to_blocks(ele_array, axis, orig_shape, padded_shape)
    share_exp = np.squeeze(share_exp, axis=axis + 1)
    ele_dtype_np = _MX_DTYPE_MAP[mx_ele_dtype]
    scale_array = 2**share_exp
    if ele_array.dtype.name == "bfloat16":
        ele_array = ele_array.astype("float32", copy=False)
    ele_array = np.nan_to_num(ele_array, nan=0.0, copy=False)
    ele_array = ele_array.astype(ele_dtype_np, copy=False)
    scale_array_pad = pad_to_even(scale_array, axis=axis)

    result_shape = copy.deepcopy(list(scale_array_pad.shape))
    result_shape.append(2)
    result_shape[axis] = scale_array_pad.shape[axis] // 2
    scale_array_pad = scale_array_pad.reshape(result_shape)
    scale_array = scale_array_pad.astype(np_mx_scale, copy=False)

    return ele_array, scale_array


# ============================================================================
# rotate_quant compute functions
# ============================================================================


def _to_numpy(t):
    """torch.Tensor / ndarray → numpy (bf16 等 torch-only dtype 转 ml_dtypes)."""
    if t is None or isinstance(t, np.ndarray):
        return t
    try:
        return np.asarray(t)
    except TypeError:
        import torch

        arr = t.detach().cpu().view(torch.uint16).numpy()
        return arr.view(np_bfloat16)


def _apply_clamp(y_bf16, alpha):
    """alpha 在 (0.0, 1.0) 开区间内时, 按 32 一组 clamp 到 ±alpha*groupMax (bf16 域)."""
    a = float(np.asarray(alpha).reshape(-1)[0])
    if not (0.0 < a < 1.0):
        return y_bf16
    orig_shape = y_bf16.shape
    n = orig_shape[-1]
    rows = int(np.prod(orig_shape[:-1]))
    y = y_bf16.astype(np.float32).reshape(rows, n)
    g = -(-n // 32)
    y_pad = y.reshape(rows * g, 32)
    group_max = np.max(np.abs(y_pad), axis=-1, keepdims=True)
    limit = (group_max * np.float32(a)).astype(np_bfloat16).astype(np.float32)
    y_pad = np.clip(y_pad, -limit, limit)
    return y_pad.reshape(orig_shape).astype(np_bfloat16)


def compute_rotate_mx(
    x,
    rotation,
    alpha=None,
    mx_ele_dtype="float4_e2m1",
    round_mode="rint",
    scale_alg=0,
    dst_type_max=0,
):
    """旋转 + 可选 clamp + MX 量化."""
    x_f = _to_numpy(x).astype(np.float32)
    rot_f = _to_numpy(rotation).astype(np.float32)
    orig_shape = x_f.shape
    n = orig_shape[-1]
    k = rot_f.shape[-1]
    if rot_f.ndim == 3:
        blocks = rot_f.shape[0]
        xb = x_f.reshape(-1, blocks, 1, k)
        y = np.matmul(xb, rot_f[None, :, :, :]).reshape(orig_shape)
    else:
        y = np.matmul(x_f.reshape(-1, k), rot_f).reshape(orig_shape)
    y = y.astype(np_bfloat16)
    if alpha is not None:
        y = _apply_clamp(y, _to_numpy(alpha))
    ele_array, scale_array = mx_quantize(
        y,
        mx_ele_dtype=mx_ele_dtype,
        axis=-1,
        block_size=32,
        round_mode=round_mode,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )
    return [ele_array, scale_array]


# ============================================================================
# TestSpec
# ============================================================================


class RotateQuantTestSpec:
    """rotate_quant 算子的 TestSpec 类。"""

    @staticmethod
    def compare(*outputs, **kwargs):
        """多输出精度比对：ttk 传入顺序为 npu0, npu1, ..., golden0, golden1, ..."""
        return compare_outputs(*outputs, **kwargs)

    @staticmethod
    def golden(
        x,
        rotation,
        alpha=None,
        group_list=None,
        *,
        y_dtype=MXFP4_DST_DTYPE,
        axis=-1,
        round_mode="rint",
        scale_alg=0,
        dst_type_max=0.0,
        trans=False,
        **kwargs,
    ):
        if group_list is not None:
            raise ValueError("This kernel golden requires group_list=None")
        mx_ele_dtype = _Y_DTYPE_TO_MX.get(int(y_dtype), "float4_e2m1")
        return compute_rotate_mx(
            x,
            rotation,
            alpha=alpha,
            mx_ele_dtype=mx_ele_dtype,
            round_mode=str(round_mode),
            scale_alg=int(scale_alg),
            dst_type_max=float(dst_type_max),
        )


__spec__ = {
    "rotate_quant": "RotateQuantTestSpec",
}
