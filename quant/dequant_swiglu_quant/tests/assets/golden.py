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
"""dequant_swiglu_quant 的 TTK 多通路 TestSpec golden。

通路注册（__spec__）：
    dequant_swiglu_quant              -> DequantSwigluQuantKernelSpec   (Kernel / GEIR, numpy 输入)
    aclnnDequantSwigluQuant           -> AclnnDequantSwigluQuantSpec    (ACLNN V1, torch 输入)
    aclnnDequantSwigluQuantV2         -> AclnnDequantSwigluQuantV2Spec  (ACLNN V2, torch 输入)
    torch_npu.npu_dequant_swiglu_quant-> TorchNpuDequantSwigluQuantSpec (PTA/E2E, torch 输入)

参考 docs/aclnnDequantSwigluQuantV2.md 与 op_kernel 实现：
    1. Dequant(仅 int32 x): (+int32 bias) -> f32 -> *weight_scale -> *activation_scale -> (+float bias)
       fp16/bf16 x 视为已反量化, 直接转 f32
    2. SwiGLU(按 swiglu_mode):
       mode 0: glu/linear 前后切分(activate_left 决定方向), y = silu(glu) * linear
       mode 1: 奇偶交错切分, glu=min(glu,L), linear=clip(linear,-L,L),
               y = glu*sigmoid(alpha*glu)*(linear+bias)
       mode 2: 同 mode1 数学, 前后切分
       mode 3: glu=clip(silu(glu), max=L), linear=clip(linear,-L,L), y = glu*linear
    3. Quant:
       static : y = y / quant_scale + quant_offset (scale 输出不被 kernel 写出)
       dynamic: scale = rowMax(|y|) / scalarMax(dst_type); y = y / scale
                (arch35 为真实除法; 基础 kernel 的 int8 路径为乘 1/127, 本 golden 按
                arch35/Ascend950 语义用除法)
    4. 输出 y 的 cast 链(arch35 CastY, 对齐 kernel 逐位):
       int8 : f32 ->(rint, sat [-128,127]) int8
       fp8  : f32 -> fp8 (RNE, 饱和)
       fp4  : f32 -> bfloat16 -> fp4 (round_mode), 两级转换是 kernel 的固有精度路径,
              golden 必须经过 bf16 中间精度才能与 kernel 逐位一致

分组(group_index)语义(对齐 op_kernel/dequant_swiglu_quant.h::Process):
    count <= 0 的组跳过; 组偏移累计达到总行数后剩余组不再计算; 未被覆盖的行 kernel
    不写(out buffer 保持框架预填充值: kernel/aclnn 通路为 1, geir/e2e 通路为 0)。
    该区域属于未定义输出, 由 compare 钩子按 golden 记录的覆盖掩码在两侧同时置 0
    后再比对, 与通路预填充值解耦。

精度判据(compare 钩子, 对齐 TTK quant/requant 标准语义):
    y(int8)          : |diff| <= 1 (round 阶跃边界处的 1 LSB 差异, TTK quant 标准)
    y(fp8/hifloat8)  : 编码视图 |diff| <= 1 ULP, 不匹配率 <= 0.1% (requant 标准)
    y(fp4)           : 编码视图 |diff| <= 1 ULP, 不匹配率 <= 0.1%
    scale(float32)   : mix_tolerance(float32) 档 rtol/atol + matched_ratio >= 0.99;
                       static 量化时 kernel 不写 scale 输出, 跳过该输出比对
"""

__spec__ = {
    "dequant_swiglu_quant": "DequantSwigluQuantKernelSpec",
    "aclnnDequantSwigluQuant": "AclnnDequantSwigluQuantSpec",
    "aclnnDequantSwigluQuantV2": "AclnnDequantSwigluQuantV2Spec",
    "torch_npu.npu_dequant_swiglu_quant": "TorchNpuDequantSwigluQuantSpec",
}

import numpy as np

try:
    from ttk.utilities.dtypes import (
        numpy_bfloat16,
        numpy_float4_e1m2,
        numpy_float4_e2m1,
        numpy_float8_e4m3fn,
        numpy_float8_e5m2,
        numpy_hifloat8,
    )
except ImportError:  # pragma: no cover - fall back to ml_dtypes / en_dtypes directly
    from ml_dtypes import bfloat16 as _bf16_dtype
    from ml_dtypes import float8_e4m3fn as _f8e4m3_dtype
    from ml_dtypes import float8_e5m2 as _f8e5m2_dtype

    def numpy_bfloat16():
        return _bf16_dtype

    def numpy_float8_e4m3fn():
        return _f8e4m3_dtype

    def numpy_float8_e5m2():
        return _f8e5m2_dtype

    def numpy_float4_e2m1():
        try:
            from en_dtypes import float4_e2m1

            return float4_e2m1
        except ImportError:
            from ml_dtypes import float4_e2m1fn

            return float4_e2m1fn

    def numpy_float4_e1m2():
        from en_dtypes import float4_e1m2

        return float4_e1m2

    def numpy_hifloat8():
        from en_dtypes import hifloat8

        return hifloat8


# dst_type (aclnn) -> dynamic quantization scalar max
DT_INT8 = 2
DT_HIFLOAT8 = 34
DT_FLOAT8_E5M2 = 35
DT_FLOAT8_E4M3FN = 36
DT_FLOAT4_E2M1 = 40
DT_FLOAT4_E1M2 = 41

SCALAR_MAX_NUM = {
    DT_INT8: 127.0,
    DT_HIFLOAT8: 32768.0,
    DT_FLOAT8_E5M2: 57344.0,
    DT_FLOAT8_E4M3FN: 448.0,
    DT_FLOAT4_E2M1: 6.0,
    DT_FLOAT4_E1M2: 1.75,
}

# torch_npu.npu_dequant_swiglu_quant 的 dst_type 使用 torch dtype 枚举值,
# 与 aclnn 的 dst_type 编码不同, 需要映射到本 golden 使用的 aclnn 编码。
# 参考 torch_npu/op_plugin/meta/_meta_registrations.py::
# TORCH_DTYPE_ENUM_VALUE_TO_SCALAR_TYPE_MAP
PTA_DST_TYPE_MAP = {
    0: DT_INT8,  # torch.uint8 (无符号量化场景不区分, 按文档 dst_type 仅支持量化类型)
    1: DT_INT8,
    23: DT_FLOAT8_E5M2,
    24: DT_FLOAT8_E4M3FN,
    291: DT_FLOAT8_E5M2,
    292: DT_FLOAT8_E4M3FN,
    296: DT_FLOAT4_E2M1,
    290: DT_HIFLOAT8,
}


def _sigmoid_div(x, alpha):
    # x / (1 + exp(-alpha * x)) == x * sigmoid(alpha * x), keeps the Div form used by the kernel
    with np.errstate(over="ignore", invalid="ignore"):
        return x / (1.0 + np.exp(-alpha * x))


def _is_fp4_dtype(np_dtype):
    return "float4" in str(np_dtype)


def _is_fp8_dtype(np_dtype):
    name = str(np_dtype)
    return "float8" in name or "hifloat8" in name


def _target_np_dtype(dst_type, dtype_name):
    name = str(dtype_name) if dtype_name is not None else ""
    if dst_type == DT_INT8 or name == "int8":
        return np.int8
    if dst_type == DT_FLOAT8_E5M2 or name == "float8_e5m2":
        return numpy_float8_e5m2()
    if dst_type == DT_FLOAT8_E4M3FN or name == "float8_e4m3fn":
        return numpy_float8_e4m3fn()
    if dst_type == DT_FLOAT4_E2M1 or name == "float4_e2m1":
        return numpy_float4_e2m1()
    if dst_type == DT_FLOAT4_E1M2 or name == "float4_e1m2":
        return numpy_float4_e1m2()
    if dst_type == DT_HIFLOAT8 or name == "hifloat8":
        return numpy_hifloat8()
    raise ValueError(
        f"Unsupported dst_type/output dtype: dst_type={dst_type}, dtype_name={name}"
    )


def _fp4_code_table(f4_dtype):
    # fp4 code (uint8, sign-magnitude) -> value table; en_dtypes/ml_dtypes 元素为 1 字节编码
    codes = np.arange(16, dtype=np.uint8)
    vals = np.frombuffer(codes.tobytes(), dtype=f4_dtype).astype(np.float32)
    return codes, vals


def _fp4_round_cast(vals_f32, f4_dtype, round_mode):
    """按 round_mode 将 float32 值舍入到 fp4 网格(输入需已过 bf16 中间精度)。

    astype 默认 RNE 与 kernel CAST_BF16_TO_FP4_RINT 一致; 其余模式在 16 值网格上
    按 floor/ceil/trunc/half-away-from-zero 语义重定位编码。结果为 0 时按输入符号
    规范化 ±0 编码(+0=code0/-0=code8), 与硬件 cast 的符号保持行为一致。
    """
    out = vals_f32.astype(f4_dtype)
    mode = str(round_mode or "rint").strip().lower()
    if mode in ("", "rint"):
        return out
    codes, vals = _fp4_code_table(f4_dtype)
    order = np.argsort(vals, kind="stable")
    sorted_vals = vals[order]
    sorted_codes = codes[order]
    v = np.asarray(vals_f32, dtype=np.float32).reshape(-1)
    finite = np.isfinite(v)
    result = out.reshape(-1).view(np.uint8).copy()
    if finite.any():
        vf = v[finite]
        if mode == "floor":
            idx = np.searchsorted(sorted_vals, vf, side="right") - 1
            idx = np.clip(idx, 0, sorted_vals.size - 1)
            new_codes = sorted_codes[idx].copy()
        elif mode == "ceil":
            idx = np.searchsorted(sorted_vals, vf, side="left")
            idx = np.clip(idx, 0, sorted_vals.size - 1)
            new_codes = sorted_codes[idx].copy()
        elif mode == "trunc":
            idx = np.searchsorted(sorted_vals, np.abs(vf), side="right") - 1
            idx = np.clip(idx, 0, sorted_vals.size - 1)
            new_codes = sorted_codes[idx].copy()
            new_codes = np.where(vf < 0, new_codes + 8, new_codes)
        elif mode == "round":
            hi = np.clip(
                np.searchsorted(sorted_vals, vf, side="left"), 0, sorted_vals.size - 1
            )
            lo = np.clip(hi - 1, 0, sorted_vals.size - 1)
            lo_v, hi_v = sorted_vals[lo], sorted_vals[hi]
            d_lo = np.abs(vf - lo_v)
            d_hi = np.abs(vf - hi_v)
            pick_hi = d_hi < d_lo
            tie = d_hi == d_lo
            pick_hi = pick_hi | (tie & (np.abs(hi_v) > np.abs(lo_v)))
            new_codes = np.where(pick_hi, sorted_codes[hi], sorted_codes[lo])
        else:
            # 未知模式: 保持 RNE 结果
            return out
        # ±0 规范化: 结果值为 0 时按输入符号选 +0(code0)/-0(code8)
        code_to_val = np.zeros(16, dtype=np.float32)
        code_to_val[codes] = vals
        val_at = code_to_val[new_codes & 0xF]
        is_zero = val_at == 0.0
        new_codes = np.where(is_zero & (vf >= 0), 0, new_codes)
        new_codes = np.where(is_zero & (vf < 0), 8, new_codes)
        result[np.flatnonzero(finite)] = new_codes.astype(np.uint8)
    return result.view(f4_dtype).reshape(np.shape(vals_f32))


def _cast_quant(y_scaled, np_dtype, round_mode):
    # int8 输出仅支持 rint(kernel CAST_RINT + 饱和, 见 aclnnDequantSwigluQuantV2.md)
    if np_dtype == np.int8:
        # rowMax=0 行 y=0/0=NaN, 硬件 cast(NaN)->0
        y_scaled = np.where(np.isnan(y_scaled), 0.0, y_scaled)
        return np.clip(np.rint(y_scaled), -128, 127).astype(np.int8)
    y32 = np.asarray(y_scaled, dtype=np.float32)
    if _is_fp4_dtype(np_dtype):
        # kernel(arch35 CastY): f32 -> bfloat16 -> fp4, golden 必须经 bf16 中间精度
        y32 = y32.astype(numpy_bfloat16()).astype(np.float32)
        return _fp4_round_cast(y32, np_dtype, round_mode)
    # fp8/hifloat8: f32 直接 cast (RNE + 饱和)
    return y32.astype(np_dtype)


# torch_npu.npu_dequant_swiglu_quant 的 round_mode 为 int 枚举(0=rint,1=round,
# 2=floor,3=ceil,4=trunc); aclnn 为字符串。统一归一化到字符串名。
_ROUND_MODE_NAMES = {0: "rint", 1: "round", 2: "floor", 3: "ceil", 4: "trunc"}


def _normalize_round_mode(round_mode):
    if round_mode is None:
        return "rint"
    if isinstance(round_mode, int):
        return _ROUND_MODE_NAMES.get(round_mode, "rint")
    return str(round_mode)


def _swiglu_core(x_glu, x_linear, swiglu_mode, clamp_limit, glu_alpha, glu_bias):
    # swiglu_mode 0: y = SiLU(x_glu) * x_linear
    # swiglu_mode 1/2: x_glu clamp(max=L); x_linear clamp(-L,L)+gluBias;
    #                  y = x_glu * sigmoid(gluAlpha * x_glu) * (x_linear + gluBias)
    # swiglu_mode 3: gate = clamp(SiLU(x_glu), max=L); up = clamp(x_linear, -L, L); y = gate * up
    if swiglu_mode == 0:
        return _sigmoid_div(x_glu, 1.0) * x_linear
    if swiglu_mode == 1 or swiglu_mode == 2:
        g = np.minimum(x_glu, clamp_limit)
        lin = np.clip(x_linear, -clamp_limit, clamp_limit)
        return _sigmoid_div(g, glu_alpha) * (lin + glu_bias)
    if swiglu_mode == 3:
        gate = np.minimum(_sigmoid_div(x_glu, 1.0), clamp_limit)
        up = np.clip(x_linear, -clamp_limit, clamp_limit)
        return gate * up
    raise ValueError(f"Unsupported swiglu_mode: {swiglu_mode}")


def _split_glu_linear(xf, swiglu_mode, activate_left):
    # split the activation axis (already the last axis) into glu/linear parts
    half = xf.shape[-1] // 2
    if swiglu_mode == 1:
        return xf[..., 0::2], xf[..., 1::2]
    if activate_left:
        return xf[..., :half], xf[..., half:]
    return xf[..., half:], xf[..., :half]


def _dequant(x_rows, bias_part, weight_scale_part, activation_scale_part):
    # int32 x: (+int bias in int32 domain) -> f32 -> *weight_scale -> *activation_scale -> (+float bias)
    # fp16/bf16 x: already dequantized, cast to f32 directly
    if np.issubdtype(x_rows.dtype, np.integer):
        xw = x_rows
        if bias_part is not None and np.issubdtype(
            np.asarray(bias_part).dtype, np.integer
        ):
            xw = xw + np.asarray(bias_part)
        xf = xw.astype(np.float32)
        if weight_scale_part is not None:
            xf = xf * weight_scale_part
        if activation_scale_part is not None:
            xf = xf * activation_scale_part
        if bias_part is not None and not np.issubdtype(
            np.asarray(bias_part).dtype, np.integer
        ):
            xf = xf + np.asarray(bias_part).astype(np.float32)
        return xf
    return x_rows.astype(np.float32)


def _group_param(param, group_idx, num_groups):
    # resolve a per-group parameter slice:
    #   2D (G, H)/(G, 1): take row group_idx; single-row 2D reuses row 0
    #   1D with length == num_groups: per-group scalar
    #   other 1D (H,) columns or (1,) scalar: broadcast as a whole
    if param is None:
        return None
    if param.ndim == 2:
        return param[group_idx] if param.shape[0] > 1 else param[0]
    if param.shape[0] == num_groups:
        return param[group_idx]
    return param


def _quant_last_axis(yv, is_dynamic, quant_scale_part, quant_offset_part, scalar_max):
    # returns (y_scaled, scale) where scale is None for static quantization
    if not is_dynamic:
        qs = quant_scale_part if quant_scale_part is not None else np.float32(1.0)
        qo = quant_offset_part if quant_offset_part is not None else np.float32(0.0)
        return yv / qs + qo, None
    if quant_scale_part is not None:
        yv = yv * quant_scale_part
    row_max = np.max(np.abs(yv), axis=-1)
    # kernel 无 rowMax=0 保护: scale = 0/scalarMax = 0, y = 0/0 = NaN -> cast 后为 0
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (row_max / scalar_max).astype(np.float32)
        y_scaled = yv / scale[:, None]
    return y_scaled, scale


def _run_last_axis(
    x,
    weight_scale,
    activation_scale,
    bias,
    quant_scale,
    quant_offset,
    group_index,
    swiglu_mode,
    activate_left,
    clamp_limit,
    glu_alpha,
    glu_bias,
    is_dynamic,
    scalar_max,
    bg_value,
):
    raw_shape = x.shape
    x2 = x.reshape(-1, raw_shape[-1])
    rows, width = x2.shape
    half = width // 2

    if weight_scale is not None and weight_scale.ndim == 1:
        weight_scale = weight_scale.reshape(1, -1)
    if bias is not None and bias.ndim == 1:
        bias = bias.reshape(1, -1)
    if activation_scale is not None:
        activation_scale = activation_scale.reshape(-1, 1)

    groups = (
        group_index if group_index is not None else np.array([rows], dtype=np.int64)
    )
    num_groups = groups.shape[0]

    # kernel 不写的行保持 out buffer 预填充值 -> golden 用 bg_value 填充,
    # 同时记录覆盖掩码供 compare 钩子在两侧同时置 0 (与通路预填充值解耦)
    y = np.full((rows, half), bg_value, dtype=np.float32)
    scale = np.full((rows,), bg_value, dtype=np.float32)
    covered = np.zeros((rows,), dtype=bool)
    offset = 0
    for gi in range(num_groups):
        g = int(groups[gi])
        if g <= 0:
            continue
        if offset >= rows:
            break
        end = min(offset + g, rows)
        x_part = x2[offset:end]
        weight_scale_part = (
            weight_scale[gi if weight_scale.shape[0] > 1 else 0]
            if weight_scale is not None
            else None
        )
        activation_scale_part = (
            activation_scale[offset:end]
            if activation_scale is not None
            else None
        )
        bias_part = bias[gi if bias.shape[0] > 1 else 0] if bias is not None else None

        xf = _dequant(x_part, bias_part, weight_scale_part, activation_scale_part)
        x_glu, x_linear = _split_glu_linear(xf, swiglu_mode, activate_left)
        yv = _swiglu_core(
            x_glu, x_linear, swiglu_mode, clamp_limit, glu_alpha, glu_bias
        )

        quant_scale_part = _group_param(quant_scale, gi, num_groups)
        quant_offset_part = _group_param(quant_offset, gi, num_groups)
        y_scaled, group_scale = _quant_last_axis(
            yv, is_dynamic, quant_scale_part, quant_offset_part, scalar_max
        )

        y[offset:end] = y_scaled
        if group_scale is not None:
            scale[offset:end] = group_scale
        covered[offset:end] = True
        offset = end

    y = y.reshape(raw_shape[:-1] + (half,))
    scale = scale.reshape(raw_shape[:-1])
    return y, scale, covered


def _run_not_last_axis(
    x,
    weight_scale,
    activation_scale,
    bias,
    quant_scale,
    quant_offset,
    activate_dim,
    swiglu_mode,
    activate_left,
    clamp_limit,
    glu_alpha,
    glu_bias,
    is_dynamic,
    scalar_max,
):
    raw_shape = x.shape
    x2 = x.reshape(-1, raw_shape[-1])

    if weight_scale is not None and weight_scale.ndim == 1:
        weight_scale = weight_scale.reshape(1, -1)
    if bias is not None and bias.ndim == 1:
        bias = bias.reshape(1, -1)
    if activation_scale is not None:
        activation_scale = activation_scale.reshape(-1, 1)
    if quant_scale is not None and quant_scale.ndim == 1:
        quant_scale = quant_scale.reshape(1, -1)
    if quant_offset is not None and quant_offset.ndim == 1:
        quant_offset = quant_offset.reshape(1, -1)

    # dequant on the 2D view, then restore the raw shape and split along activate_dim
    xf = _dequant(x2, bias, weight_scale, activation_scale)
    xd = xf.reshape(raw_shape)

    halves = np.split(xd, 2, axis=activate_dim)
    if activate_left:
        x_glu, x_linear = halves[0], halves[1]
    else:
        x_glu, x_linear = halves[1], halves[0]
    y = _swiglu_core(x_glu, x_linear, swiglu_mode, clamp_limit, glu_alpha, glu_bias)

    if not is_dynamic:
        qs = quant_scale if quant_scale is not None else np.float32(1.0)
        qo = quant_offset if quant_offset is not None else np.float32(0.0)
        y = y / qs + qo
        scale = np.zeros(y.shape[:-1], dtype=np.float32)
    else:
        if quant_scale is not None:
            y = y * quant_scale
        row_max = np.max(np.abs(y), axis=-1, keepdims=True)
        # kernel 无 rowMax=0 保护: scale = 0/scalarMax = 0, y = 0/0 = NaN -> cast 后为 0
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = (row_max / scalar_max).astype(np.float32)
            y = y / scale
        scale = scale[..., 0]
    return y, scale


def dequant_swiglu_quant_golden(
    x,
    weight_scale=None,
    activation_scale=None,
    bias=None,
    quant_scale=None,
    quant_offset=None,
    group_index=None,
    *,
    activate_left=False,
    quant_mode="static",
    dst_type=DT_INT8,
    round_mode="rint",
    activate_dim=-1,
    swiglu_mode=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    bg_value=0.0,
    **kwargs,
):
    """
    Golden function for dequant_swiglu_quant (all paths share this reference).
    All the tensor parameters (names and order) follow @dequant_swiglu_quant_def.cpp
    without outputs; tensors may be numpy.ndarray or torch.Tensor.

    bg_value: 值填充 group_index 未覆盖行(kernel 不写, 保持 out buffer 预填充值)。
              kernel/aclnn 通路框架预填 1, geir/e2e 通路读回 0; compare 钩子会按
              覆盖掩码在两侧同时置 0, 因此该值只影响掩码缺失时的兜底行为。

    Returns:
        Output tensor list [y, scale]
    """
    x = _to_np(x)
    ndim = x.ndim
    if activate_dim is None:
        activate_dim = -1
    activate_dim = int(activate_dim)
    if activate_dim < 0:
        activate_dim += ndim

    weight_scale = (
        None if weight_scale is None else np.asarray(_to_np(weight_scale)).astype(np.float32)
    )
    activation_scale = (
        None
        if activation_scale is None
        else np.asarray(_to_np(activation_scale)).astype(np.float32)
    )
    bias = None if bias is None else np.asarray(_to_np(bias))
    quant_scale = (
        None if quant_scale is None else np.asarray(_to_np(quant_scale)).astype(np.float32)
    )
    quant_offset = (
        None if quant_offset is None else np.asarray(_to_np(quant_offset)).astype(np.float32)
    )
    group_index = (
        None
        if group_index is None
        else np.asarray(_to_np(group_index)).reshape(-1).astype(np.int64)
    )

    quant_mode_str = str(quant_mode) if quant_mode is not None else "static"
    if quant_mode_str.strip().lower() in ("dynamic", "1"):
        is_dynamic = True
    elif quant_mode_str.strip().lower() in ("static", "0"):
        is_dynamic = False
    else:
        raise ValueError(f"Unsupported quant_mode: {quant_mode}")

    # aclnn 可选属性缺省(空指针)时: dstType 默认 int8(见 aclnnDequantSwigluQuantV2.md)
    dst_type = int(dst_type) if dst_type is not None else DT_INT8
    output_dtypes = kwargs.get("output_dtypes")
    y_dtype_name = str(output_dtypes[0]) if output_dtypes else None
    np_dtype = _target_np_dtype(dst_type, y_dtype_name)
    scalar_max = SCALAR_MAX_NUM.get(dst_type, 127.0)
    round_mode = _normalize_round_mode(round_mode)
    swiglu_mode = int(swiglu_mode) if swiglu_mode is not None else 0
    clamp_limit = float(clamp_limit) if clamp_limit is not None else 7.0
    glu_alpha = float(glu_alpha) if glu_alpha is not None else 1.702
    glu_bias = float(glu_bias) if glu_bias is not None else 1.0
    activate_left = bool(activate_left) if activate_left is not None else False

    covered = None
    if activate_dim == ndim - 1:
        y, scale, covered = _run_last_axis(
            x,
            weight_scale,
            activation_scale,
            bias,
            quant_scale,
            quant_offset,
            group_index,
            swiglu_mode,
            activate_left,
            clamp_limit,
            glu_alpha,
            glu_bias,
            is_dynamic,
            scalar_max,
            bg_value,
        )
    else:
        # 非尾轴场景不允许 group_index(见 aclnnDequantSwigluQuantV2.md 约束)
        y, scale = _run_not_last_axis(
            x,
            weight_scale,
            activation_scale,
            bias,
            quant_scale,
            quant_offset,
            activate_dim,
            swiglu_mode,
            activate_left,
            clamp_limit,
            glu_alpha,
            glu_bias,
            is_dynamic,
            scalar_max,
        )

    y = _cast_quant(y, np_dtype, round_mode)

    # 记录本用例的分组覆盖信息, 供 compare 钩子屏蔽未定义输出区域
    _stash_case(
        kwargs,
        covered,
        is_dynamic,
        _is_fp4_dtype(np_dtype),
    )

    return [y, scale]


def _to_np(t):
    """Normalize numpy / torch (CPU or NPU) input to a numpy ndarray (or None)."""
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    if isinstance(t, (int, float, bool, str, bytes)):
        return t
    import torch

    if isinstance(t, torch.Tensor):
        t = t.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        dtype_str = str(t.dtype)
        if dtype_str == "torch.bfloat16":
            return t.view(torch.int16).numpy().view(numpy_bfloat16())
        if "float8" in dtype_str:
            np_dtype = _target_np_dtype(None, dtype_str.split(".")[-1])
            return t.view(torch.uint8).numpy().view(np_dtype)
        return t.numpy()
    return np.asarray(t)


# ----------------------------------------------------------------------------
# compare 钩子: 屏蔽 group 未覆盖行 + 量化输出 ULP 判据
# ----------------------------------------------------------------------------

# golden -> compare 的每用例上下文(同进程内 golden 先于 compare 执行, 按用例名索引)
_CASE_CTX = {}


def _stash_case(kwargs, covered, is_dynamic, is_fp4=False):
    name = kwargs.get("testcase_name") or "_default"
    if len(_CASE_CTX) > 64:
        _CASE_CTX.clear()
    _CASE_CTX[name] = {
        "covered": covered,
        "is_dynamic": is_dynamic,
        "is_fp4": is_fp4,
    }


def _lookup_case(compare_context):
    if compare_context is None:
        return _CASE_CTX.get("_default")
    name = getattr(compare_context, "testcase_name", None) or "_default"
    return _CASE_CTX.get(name) or _CASE_CTX.get("_default")


def _cmp_arr(t):
    """compare 钩子入参归一化: aclnn 通路传入 torch.Tensor(含 fp8/bf16), 其余为 numpy."""
    if isinstance(t, np.ndarray):
        return t
    try:
        import torch

        if isinstance(t, torch.Tensor):
            return _to_np(t)
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(t)


def _mask_uncovered(arr, covered):
    """返回未覆盖行置 0 后的 (rows, -1) 视图; 无分组信息时原样展平。"""
    arr = _cmp_arr(arr)
    if covered is None:
        return arr.reshape(-1)
    rows = covered.shape[0]
    flat = arr.reshape(rows, -1).copy()
    flat[~covered] = 0
    return flat.reshape(-1)


def _fp4_codes(arr):
    """fp4 数组 -> uint8 编码序列(支持已解包 fp4 dtype 与打包 uint8 两种形态)。"""
    arr = _cmp_arr(arr)
    if arr.dtype == np.uint8:
        # packed: 2 values/byte, low nibble = even index (与 kernel 存储布局一致)
        lo = (arr & 0xF).astype(np.uint8)
        hi = (arr >> 4).astype(np.uint8)
        inter = np.empty(arr.shape + (2,), dtype=np.uint8)
        inter[..., 0] = lo
        inter[..., 1] = hi
        return inter.reshape(-1)
    return np.frombuffer(arr.reshape(-1).tobytes(), dtype=np.uint8)


def _ulp_judge(codes_npu, codes_gold, ratio_limit):
    diff = np.abs(codes_npu.astype(np.int32) - codes_gold.astype(np.int32))
    bad = diff > 1
    total = max(codes_gold.size, 1)
    bad_ratio = float(bad.sum()) / total
    precision = 1.0 - bad_ratio
    return {
        "pass": bool(bad_ratio <= ratio_limit),
        "precision": precision * 100.0,
        "standard": "ulp<=1",
        "error_info": "" if bad_ratio <= ratio_limit else f"mismatch_ratio={bad_ratio:.6f}>{ratio_limit}",
    }


def _scale_judge(scale_npu, scale_gold):
    rtol = 2.0**-10
    atol = 2.0**-16
    a = np.asarray(scale_npu, dtype=np.float64).reshape(-1)
    g = np.asarray(scale_gold, dtype=np.float64).reshape(-1)
    ok = np.isclose(a, g, rtol=rtol, atol=atol)
    matched = float(ok.sum()) / max(ok.size, 1)
    max_err = float(np.max(np.abs(a - g))) if a.size else 0.0
    passed = matched >= 0.99 and max_err <= 1e-2
    return {
        "pass": bool(passed),
        "precision": matched * 100.0,
        "standard": "mix_tolerance",
        "error_info": "" if passed else f"matched_ratio={matched:.4f}, max_abs_err={max_err:.3e}",
    }


def _dsq_compare(y, scale, g_y, g_scale, compare_context=None, **kwargs):
    """TestSpec compare: 先屏蔽 group 未覆盖行(未定义区域), 再按输出 dtype 判定。

    y     : int8 -> |diff|<=1 (quant); fp8/fp4/hifloat8 -> 编码 ULP<=1, 比率 0.1%
    scale : dynamic -> mix_tolerance(float32); static -> kernel 不写, 跳过
    """
    case = _lookup_case(compare_context)
    covered = case.get("covered") if case else None
    is_dynamic = case.get("is_dynamic", True) if case else True
    is_fp4 = bool(case.get("is_fp4")) if case else False

    y_npu = _mask_uncovered(y, covered)
    y_gold = _mask_uncovered(g_y, covered)

    y_arr = _cmp_arr(y)
    g_arr = _cmp_arr(g_y)
    g_dtype = g_arr.dtype
    if g_dtype == np.int8 and y_arr.dtype == np.int8:
        diff = np.abs(y_npu.astype(np.int32) - y_gold.astype(np.int32))
        bad = diff > 1
        bad_ratio = float(bad.sum()) / max(y_gold.size, 1)
        y_result = {
            "pass": bool(bad_ratio <= 0.0),
            "precision": (1.0 - bad_ratio) * 100.0,
            "standard": "quant(|diff|<=1)",
            "error_info": "" if bad_ratio <= 0.0 else f"mismatch_ratio={bad_ratio:.6f}",
        }
    elif is_fp4 or _is_fp4_dtype(g_dtype):
        # _fp4_codes 同时支持解包 fp4 dtype 与打包 uint8 两种形态(掩码后的拷贝)
        y_result = _ulp_judge(_fp4_codes(y_npu), _fp4_codes(y_gold), 0.001)
    elif _is_fp8_dtype(g_dtype):
        codes_npu = y_npu.reshape(-1).view(np.uint8)
        codes_gold = y_gold.reshape(-1).view(np.uint8)
        y_result = _ulp_judge(codes_npu, codes_gold, 0.001)
    else:
        # 兜底: 浮点 y(不应出现) 按 mix_tolerance 语义
        y_result = _scale_judge(y_npu, y_gold)

    if not is_dynamic:
        # static 量化: kernel 不写 scale 输出(out buffer 预填充值无意义), 跳过比对
        scale_result = {
            "pass": True,
            "precision": "SKIPPED",
            "standard": "not-written(static-quant)",
        }
    else:
        scale_result = _scale_judge(
            _mask_uncovered(scale, covered), _mask_uncovered(g_scale, covered)
        )

    return [y_result, scale_result]


# 通路公共精度声明(compare 钩子接管判定; 此处声明用于钩子被绕过时的默认路由)
_TOLERANCE = {
    "int8": {"standard": "quant"},
    "float32": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
    "float8_e4m3fn": {"standard": "mix_tolerance"},
}


# ---- Kernel / GEIR（numpy.ndarray）------------------------------------------------
# GEIR 复用 Kernel 的注册（op_name=dequant_swiglu_quant）；TTK 中 GEIR golden 也走此 golden。
class DequantSwigluQuantKernelSpec:
    """dequant_swiglu_quant 的 Kernel / GEIR 流程 golden（输入为 numpy.ndarray）。"""

    def golden(
        x,
        weight_scale=None,
        activation_scale=None,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=None,
        *,
        activate_left=False,
        quant_mode="static",
        dst_type=DT_INT8,
        round_mode="rint",
        activate_dim=-1,
        swiglu_mode=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        **kwargs,
    ):
        # geir 通路 out buffer 读回 0 -> 未覆盖行兜底 0; compare 钩子会按掩码屏蔽
        return dequant_swiglu_quant_golden(
            x,
            weight_scale,
            activation_scale,
            bias,
            quant_scale,
            quant_offset,
            group_index,
            activate_left=activate_left,
            quant_mode=quant_mode,
            dst_type=dst_type,
            round_mode=round_mode,
            activate_dim=activate_dim,
            swiglu_mode=swiglu_mode,
            clamp_limit=clamp_limit,
            glu_alpha=glu_alpha,
            glu_bias=glu_bias,
            bg_value=0.0,
            **kwargs,
        )

    compare = _dsq_compare
    tolerance = _TOLERANCE


# ---- ACLNN V1: aclnnDequantSwigluQuant(x, ..., activateLeft, quantModeOptional, yOut, scaleOut) ----
class AclnnDequantSwigluQuantSpec:
    """aclnnDequantSwigluQuant 的 ACLNN 流程 golden（输入为 torch.Tensor）。

    参数名与顺序对齐 aclnnDequantSwigluQuantGetWorkspaceSize(不含 workspace/executor)。
    V1 无 dstType/activateDim/swigluMode 等参数: 固定 int8 输出、尾轴切分、swiglu_mode 0。
    """

    def golden(
        x,
        weight_scale=None,
        activation_scale=None,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=None,
        activate_left=False,
        quant_mode="static",
        y_out=None,
        scale_out=None,
        **kwargs,
    ):
        # aclnn 通路 out buffer 预填 dtype(1) -> 未覆盖行兜底 1; compare 钩子会按掩码屏蔽
        return dequant_swiglu_quant_golden(
            x,
            weight_scale,
            activation_scale,
            bias,
            quant_scale,
            quant_offset,
            group_index,
            activate_left=activate_left,
            quant_mode=quant_mode,
            dst_type=DT_INT8,
            round_mode="rint",
            activate_dim=-1,
            swiglu_mode=0,
            bg_value=1.0,
            **kwargs,
        )

    compare = _dsq_compare
    tolerance = _TOLERANCE


# ---- ACLNN V2: aclnnDequantSwigluQuantV2(x, ..., dstType, roundModeOptional, activateDim,
#           swigluMode, clampLimit, gluAlpha, gluBias, yOut, scaleOut) ----
class AclnnDequantSwigluQuantV2Spec:
    """aclnnDequantSwigluQuantV2 的 ACLNN 流程 golden（输入为 torch.Tensor）。"""

    def golden(
        x,
        weight_scale=None,
        activation_scale=None,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=None,
        activate_left=False,
        quant_mode="static",
        dst_type=DT_INT8,
        round_mode="rint",
        activate_dim=-1,
        swiglu_mode=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        y_out=None,
        scale_out=None,
        **kwargs,
    ):
        return dequant_swiglu_quant_golden(
            x,
            weight_scale,
            activation_scale,
            bias,
            quant_scale,
            quant_offset,
            group_index,
            activate_left=activate_left,
            quant_mode=quant_mode,
            dst_type=dst_type,
            round_mode=round_mode,
            activate_dim=activate_dim,
            swiglu_mode=swiglu_mode,
            clamp_limit=clamp_limit,
            glu_alpha=glu_alpha,
            glu_bias=glu_bias,
            bg_value=1.0,
            **kwargs,
        )

    compare = _dsq_compare
    tolerance = _TOLERANCE


# ---- PTA/E2E: torch_npu.npu_dequant_swiglu_quant(x, *, weight_scale=None, ..., glu_bias=1.0) ----
class TorchNpuDequantSwigluQuantSpec:
    """torch_npu.npu_dequant_swiglu_quant 的 PTA(E2E) 流程 golden（输入为 torch.Tensor）。

    差异点(相对 aclnn):
      - quant_mode 为 int 枚举(0=static, 1=dynamic), 需归一化
      - dst_type 为 torch dtype 枚举值(1=int8, 23/291=e5m2, 24/292=e4m3, 296=fp4_e2m1, 290=hifloat8)
      - fp4 输出为打包 uint8(尾轴减半), golden 需同样打包; compare 钩子按 nibble 解包比对
    """

    def golden(
        x,
        weight_scale=None,
        activation_scale=None,
        bias=None,
        quant_scale=None,
        quant_offset=None,
        group_index=None,
        activate_left=False,
        quant_mode=0,
        dst_type=None,
        round_mode=None,
        activate_dim=None,
        swiglu_mode=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        **kwargs,
    ):
        if dst_type is None:
            pta_dst_type = 1  # torch_npu 默认 int8
        else:
            try:
                pta_dst_type = int(dst_type)
            except (TypeError, ValueError):
                pta_dst_type = 1
        aclnn_dst_type = PTA_DST_TYPE_MAP.get(pta_dst_type, DT_INT8)
        if activate_dim is None:
            activate_dim = -1
        round_mode = _normalize_round_mode(round_mode)
        if isinstance(quant_mode, str):
            quant_mode = 1 if quant_mode.strip().lower() == "dynamic" else 0

        results = dequant_swiglu_quant_golden(
            x,
            weight_scale,
            activation_scale,
            bias,
            quant_scale,
            quant_offset,
            group_index,
            activate_left=activate_left,
            quant_mode=quant_mode,
            dst_type=aclnn_dst_type,
            round_mode=round_mode,
            activate_dim=activate_dim,
            swiglu_mode=swiglu_mode,
            clamp_limit=clamp_limit,
            glu_alpha=glu_alpha,
            glu_bias=glu_bias,
            bg_value=0.0,
            **kwargs,
        )
        y, scale = results
        if aclnn_dst_type in (DT_FLOAT4_E2M1, DT_FLOAT4_E1M2):
            y = _pack_fp4(y)
        return [y, scale]

    compare = _dsq_compare
    tolerance = _TOLERANCE


def _pack_fp4(y_fp4):
    """解包 fp4 (1B/element) -> 打包 uint8 (2 values/byte, 尾轴减半)。"""
    codes = np.asarray(y_fp4).reshape(-1).view(np.uint8)
    if codes.size % 2:
        codes = np.concatenate([codes, np.zeros(1, dtype=np.uint8)])
    packed = (codes[0::2] & 0xF) | ((codes[1::2] & 0xF) << 4)
    return packed.reshape(np.asarray(y_fp4).shape[:-1] + (-1,))


# 上库件约定入口(旧版 custom-plugin 加载兼容); 与 __spec__ 指向同一参考实现, 不存在两套真值
__golden__ = {"kernel": {"dequant_swiglu_quant": "dequant_swiglu_quant_golden"}}
