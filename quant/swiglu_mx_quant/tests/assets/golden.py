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
"""swiglu_mx_quant 的 TTK 多通路 TestSpec golden。

通路注册（__spec__）：
    swiglu_mx_quant                -> SwigluMxQuantKernelSpec    (Kernel / GEIR, numpy 输入)
    aclnnSwigluMxQuant             -> AclnnSwigluMxQuantSpec     (ACLNN, torch 输入)
    torch_npu.npu_swiglu_mx_quant  -> TorchNpuSwigluMxQuantSpec  (PTA/E2E, torch 输入)

参考 docs/aclnnSwigluMxQuant.md 与 op_kernel/arch35 实现：

1. SwiGLU(fp32 计算, 结果回填输入 dtype 再抬回 fp32, 对齐 kernel 中间精度):
   mode 0: 前后分半(activateLeft=True: glu=前半, 否则 glu=后半), y = silu(glu) * linear
   mode 1: 奇偶交错切分, glu=min(glu,L), linear=clip(linear,-L,L),
           y = glu*sigmoid(alpha*glu)*(linear+bias)
   mode 2: 前后分半(activateLeft=True: glu=前半, 否则 glu=后半), 同 mode1 数学; 要求 axis=-1
   mode 3: glu=clip(silu(glu), max=L), linear=clip(linear,-L,L), y=glu*linear; 要求 axis=-1
   非尾轴 activateDim 时 swigluMode 必须为 0(接口约束)。

2. DynamicMxQuant(沿 axis 按 block=32 分块, 尾块补 0):
   scaleAlg=0 (OCP): shared_exp = floor(log2(amax)) - emax; mxscale = E8M0(shared_exp);
                     y = cast(V/mxscale, round_mode)
       emax: fp4_e2m1=2, fp4_e1m2=0, fp8_e4m3fn=8, fp8_e5m2=15; 全零块 -> 字节 0
   scaleAlg=1 (CuBLAS, 仅 FP8): S = amax/Amax(dtype); E8M0 指数向上取整(正规数尾数非零
                     或非正规数尾数>0.5 则 +1); R = 2^-E_int; y = cast(V*R, rint)
       Amax: fp8_e4m3fn=448, fp8_e5m2=57344
   round_mode: rint/round/floor(fp8 仅支持 rint)。

3. 输出 y 的 cast 链(对齐 kernel 精度路径):
   fp8 : f32 -> fp8 (RNE, 饱和)
   fp4 : f32 -> bfloat16 -> fp4 (round_mode), bf16 中间精度是 kernel 固有路径

4. mxscale(E8M0) 布局:
   axis 轴 dim = ceil(块数/2)(偶数 pad), 追加尾维 2; pair p 槽位 k 存块 (2p+k) 的字节
   group_index 且 axis=-2(x 必须二维)时: 每组紧凑占用 ceil(rows_g/64) 个 pair 槽,
   分配的 axis dim = y对应轴 // 64 + groupNum, 未写入槽为未定义区域

5. group_index(可选输入; 仅 count 模式 groupMode=0 受支持, kernel 不消费 groupMode):
   每个值 >= 0 且总和 <= 量化总行数; axis=-1 时 kernel 仅用 sum(group_index) 截断
   处理行数(行内量化与分组无关); 未覆盖行/未写入的 scale 槽 kernel 不写, 属未定义区域,
   由 compare 钩子按 golden 记录的覆盖掩码在两侧同时置 0 后再比对。

精度判据(compare 钩子):
    y(fp4/fp8)   : 编码视图 |diff| <= 1 ULP, 不匹配率 <= 0.1%
    mxscale(E8M0): 字节视图 |diff| <= 1, 不匹配率 <= 0.1%
"""

__spec__ = {
    "swiglu_mx_quant": "SwigluMxQuantKernelSpec",
    "aclnnSwigluMxQuant": "AclnnSwigluMxQuantSpec",
    "torch_npu.npu_swiglu_mx_quant": "TorchNpuSwigluMxQuantSpec",
}

import math

import numpy as np

try:
    from ttk.utilities.dtypes import (
        numpy_bfloat16,
        numpy_float4_e1m2,
        numpy_float4_e2m1,
        numpy_float8_e4m3fn,
        numpy_float8_e5m2,
        numpy_float8_e8m0,
    )
except ImportError:  # pragma: no cover - fall back to en_dtypes / ml_dtypes directly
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

    def numpy_float8_e8m0():
        from en_dtypes import float8_e8m0

        return float8_e8m0


# aclnn dst_type 编码
DT_FLOAT8_E5M2 = 35
DT_FLOAT8_E4M3FN = 36
DT_FLOAT4_E2M1 = 40
DT_FLOAT4_E1M2 = 41

# dst_type -> emax(OCP 场景) / Amax(CuBLAS 场景)
DST_TYPE_INFO = {
    DT_FLOAT8_E5M2: (15, 57344.0),
    DT_FLOAT8_E4M3FN: (8, 448.0),
    DT_FLOAT4_E2M1: (2, 6.0),
    DT_FLOAT4_E1M2: (0, 1.75),
}

# torch_npu.npu_swiglu_mx_quant 的 dst_type 为 torch dtype 枚举值, 映射到 aclnn 编码
PTA_DST_TYPE_MAP = {
    23: DT_FLOAT8_E5M2,
    24: DT_FLOAT8_E4M3FN,
    291: DT_FLOAT8_E5M2,
    292: DT_FLOAT8_E4M3FN,
    296: DT_FLOAT4_E2M1,
}

ROUND_MODE_NAMES = {0: "rint", 1: "round", 2: "floor", 3: "ceil", 4: "trunc"}

BLOCK_SIZE = 32


def _prod(seq):
    p = 1
    for v in seq:
        p *= int(v)
    return p


def _sigmoid(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def _normalize_round_mode(round_mode):
    if round_mode is None:
        return "rint"
    if isinstance(round_mode, int) and not isinstance(round_mode, bool):
        return ROUND_MODE_NAMES.get(round_mode, "rint")
    return str(round_mode)


def _np_dtype_of_dst(dst_type):
    if dst_type == DT_FLOAT8_E5M2:
        return numpy_float8_e5m2()
    if dst_type == DT_FLOAT8_E4M3FN:
        return numpy_float8_e4m3fn()
    if dst_type == DT_FLOAT4_E2M1:
        return numpy_float4_e2m1()
    if dst_type == DT_FLOAT4_E1M2:
        return numpy_float4_e1m2()
    raise ValueError(f"Unsupported dst_type: {dst_type}")


def _is_fp4_dtype(np_dtype):
    return "float4" in str(np_dtype)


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
        if "float8_e8m0" in dtype_str:
            # E8M0 无浮点语义, 统一按字节(uint8)参与比较
            return t.view(torch.uint8).numpy()
        if "float8" in dtype_str:
            return t.view(torch.uint8).numpy().view(_np_dtype_of_dst(
                {"float8_e5m2": DT_FLOAT8_E5M2, "float8_e4m3fn": DT_FLOAT8_E4M3FN}[
                    dtype_str.split(".")[-1]
                ]
            ))
        return t.numpy()
    return np.asarray(t)


# ----------------------------------------------------------------------------
# fp4 网格舍入(rint/round/floor/ceil/trunc; ±0 编码按输入符号规范化)
# ----------------------------------------------------------------------------

_FP4_CODE_TABLE_CACHE = {}


def _fp4_code_table(f4_dtype):
    key = str(f4_dtype)
    if key not in _FP4_CODE_TABLE_CACHE:
        codes = np.arange(16, dtype=np.uint8)
        vals = np.frombuffer(codes.tobytes(), dtype=f4_dtype).astype(np.float32)
        _FP4_CODE_TABLE_CACHE[key] = (codes, vals)
    return _FP4_CODE_TABLE_CACHE[key]


def _fp4_round_cast(vals_f32, f4_dtype, round_mode):
    """按 round_mode 将 float32 值舍入到 fp4 网格(输入需已过 bf16 中间精度)。"""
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
            return out
        code_to_val = np.zeros(16, dtype=np.float32)
        code_to_val[codes] = vals
        val_at = code_to_val[new_codes & 0xF]
        is_zero = val_at == 0.0
        new_codes = np.where(is_zero & (vf >= 0), 0, new_codes)
        new_codes = np.where(is_zero & (vf < 0), 8, new_codes)
        result[np.flatnonzero(finite)] = new_codes.astype(np.uint8)
    return result.view(f4_dtype).reshape(np.shape(vals_f32))


def _cast_quant(y_scaled, np_dtype, round_mode):
    """量化后的浮点值 -> 目标低精度类型(对齐 kernel 的 cast 链)。"""
    y32 = np.asarray(y_scaled, dtype=np.float32)
    y32 = np.where(np.isnan(y32), 0.0, y32)
    if _is_fp4_dtype(np_dtype):
        # kernel: f32 -> bfloat16 -> fp4 (round_mode)
        y32 = y32.astype(numpy_bfloat16()).astype(np.float32)
        return _fp4_round_cast(y32, np_dtype, round_mode)
    # fp8: f32 直接 cast (RNE + 饱和); round_mode 仅支持 rint
    return y32.astype(np_dtype)


# ----------------------------------------------------------------------------
# SwiGLU
# ----------------------------------------------------------------------------

def _swiglu(x_fp32, dim_pos, swiglu_mode, activate_left, clamp_limit, glu_alpha, glu_bias):
    """SwiGLU activation (modes 0-3), fp32 in/out。"""
    pre = _prod(x_fp32.shape[:dim_pos]) if dim_pos > 0 else 1
    cut = _prod(x_fp32.shape[dim_pos:])
    xf = x_fp32.reshape(pre, cut).astype(np.float32)
    h = cut // 2

    if swiglu_mode == 0:
        a = xf[:, :h]
        b = xf[:, h:]
        if activate_left:
            res = _sigmoid(a) * a * b
        else:
            res = _sigmoid(b) * a * b
    elif swiglu_mode == 1:
        a = xf[:, 0::2]
        b = xf[:, 1::2]
        a = np.clip(a, None, clamp_limit)
        b = np.clip(b, -clamp_limit, clamp_limit)
        res = a * _sigmoid(glu_alpha * a) * (b + glu_bias)
    elif swiglu_mode == 2:
        a = xf[:, :h]
        b = xf[:, h:]
        if not activate_left:
            a, b = b, a
        a = np.clip(a, None, clamp_limit)
        b = np.clip(b, -clamp_limit, clamp_limit)
        res = a * _sigmoid(glu_alpha * a) * (b + glu_bias)
    elif swiglu_mode == 3:
        a = xf[:, :h]
        b = xf[:, h:]
        if not activate_left:
            a, b = b, a
        a = a * _sigmoid(a)
        a = np.clip(a, None, clamp_limit)
        b = np.clip(b, -clamp_limit, clamp_limit)
        res = a * b
    else:
        raise ValueError(f"Unsupported swiglu_mode: {swiglu_mode}")

    y = np.zeros((pre, h), dtype=np.float32)
    y[:] = res.astype(np.float32)
    out_shape = list(x_fp32.shape)
    out_shape[dim_pos] = out_shape[dim_pos] // 2
    return y.reshape(out_shape)


# ----------------------------------------------------------------------------
# DynamicMxQuant
# ----------------------------------------------------------------------------

def _block_scale(abs_max, dst_type, scale_alg):
    """块 amax -> (E8M0 字节, 量化分母)。"""
    emax, amax_dtype = DST_TYPE_INFO[dst_type]
    if scale_alg == 0:
        safe = np.where(abs_max > 0, abs_max, 1.0)
        shared_exp = np.floor(np.log2(safe)) - emax
        byte = np.clip((shared_exp + 127).astype(np.int32), 0, 255)
        byte = np.where(abs_max <= 0, 0, byte).astype(np.uint8)
        scale_val = np.power(2.0, byte.astype(np.float32) - 127.0)
        scale_val = np.where(abs_max <= 0, 1.0, scale_val)
        return byte, scale_val
    # CuBLAS(仅 FP8): S = amax/Amax, 指数向上取整; R = 1/S_ue8m0 = 2^(127-byte), y = V*R
    # 统一表达为除法: y = V / S_ue8m0, S_ue8m0 = 2^(byte-127)
    s = (abs_max / amax_dtype).astype(np.float32)
    bits = s.view(np.uint32)
    e = (bits >> np.uint32(23)).astype(np.int32)
    m = (bits & np.uint32(0x7FFFFF)).astype(np.int32)
    inc = ((e > 0) & (e < 254) & (m > 0)) | ((e == 0) & (m > 0x400000))
    e = e + inc.astype(np.int32)
    byte = np.where(abs_max <= 0, 0, np.clip(e, 0, 255)).astype(np.uint8)
    scale_val = np.power(2.0, byte.astype(np.float32) - 127.0)
    scale_val = np.where(abs_max <= 0, 1.0, scale_val)
    return byte, scale_val


def _quant_rows(rows_fp32, dst_type, round_mode, scale_alg):
    """axis=-1: 逐行沿尾轴量化。返回 (y[rows, cols], scale_bytes[rows, n_pairs, 2])。"""
    rows, cols = rows_fp32.shape
    n_blocks = math.ceil(cols / BLOCK_SIZE)
    n_pairs = (n_blocks + 1) // 2
    np_dtype = _np_dtype_of_dst(dst_type)

    y_out = np.zeros((rows, cols), dtype=np_dtype)
    scale_pairs = np.zeros((rows, n_pairs, 2), dtype=np.uint8)

    for b in range(n_blocks):
        start = b * BLOCK_SIZE
        end = min(start + BLOCK_SIZE, cols)
        chunk = rows_fp32[:, start:end]
        pad = BLOCK_SIZE - (end - start)
        if pad > 0:
            chunk = np.pad(chunk, ((0, 0), (0, pad)), mode="constant")
        abs_max = np.max(np.abs(chunk), axis=1)
        byte, scale_val = _block_scale(abs_max, dst_type, scale_alg)
        scaled = chunk / scale_val[:, None]
        y_out[:, start:end] = _cast_quant(scaled[:, : end - start], np_dtype, round_mode)
        scale_pairs[:, b // 2, b % 2] = byte

    return y_out, scale_pairs


def _quant_cols(data_2d, dst_type, round_mode, scale_alg):
    """axis=-2: 沿行方向逐列量化。返回 (y[rows, cols], scale_bytes[n_pairs, cols, 2])。"""
    rows, cols = data_2d.shape
    n_blocks = math.ceil(rows / BLOCK_SIZE)
    n_pairs = (n_blocks + 1) // 2
    np_dtype = _np_dtype_of_dst(dst_type)

    y_out = np.zeros((rows, cols), dtype=np_dtype)
    scale_pairs = np.zeros((n_pairs, cols, 2), dtype=np.uint8)

    data_t = np.ascontiguousarray(data_2d.T)  # (cols, rows)
    for b in range(n_blocks):
        start = b * BLOCK_SIZE
        end = min(start + BLOCK_SIZE, rows)
        chunk = data_t[:, start:end]
        pad = BLOCK_SIZE - (end - start)
        if pad > 0:
            chunk = np.pad(chunk, ((0, 0), (0, pad)), mode="constant")
        abs_max = np.max(np.abs(chunk), axis=1)  # (cols,)
        byte, scale_val = _block_scale(abs_max, dst_type, scale_alg)
        scaled = chunk / scale_val[:, None]
        y_out[start:end, :] = _cast_quant(
            scaled[:, : end - start], np_dtype, round_mode
        ).T
        scale_pairs[b // 2, :, b % 2] = byte

    return y_out, scale_pairs


# ----------------------------------------------------------------------------
# 主参考实现
# ----------------------------------------------------------------------------

def swiglu_mx_quant_golden(
    x,
    group_index=None,
    *,
    activate_dim=-1,
    activate_left=False,
    swiglu_mode=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0,
    group_mode=0,
    axis=-1,
    dst_type=DT_FLOAT4_E2M1,
    round_mode="rint",
    scale_alg=0,
    max_dtype_value=0.0,
    bg_value=0.0,
    **kwargs,
):
    """All paths share this reference. 参数名与顺序对齐 op 定义/接口签名(不含输出)。

    bg_value: group_index 未覆盖行/未写入 scale 槽的兜底填充值(该区域属未定义输出,
              compare 钩子会按覆盖掩码在两侧同时置 0)。
    Returns: [y, mxscale]
    """
    x = _to_np(x)
    ndim = x.ndim
    if activate_dim is None:
        activate_dim = -1
    activate_dim = int(activate_dim)
    if activate_dim < 0:
        activate_dim += ndim
    if axis is None:
        axis = -1
    axis = int(axis)
    if axis < 0:
        axis += ndim
    dst_type = int(dst_type) if dst_type is not None else DT_FLOAT4_E2M1
    if dst_type not in DST_TYPE_INFO:
        raise ValueError(f"Unsupported dst_type: {dst_type}")
    round_mode = _normalize_round_mode(round_mode)
    scale_alg = int(scale_alg) if scale_alg is not None else 0
    swiglu_mode = int(swiglu_mode) if swiglu_mode is not None else 0
    activate_left = bool(activate_left) if activate_left is not None else False
    clamp_limit = float(clamp_limit) if clamp_limit is not None else 7.0
    glu_alpha = float(glu_alpha) if glu_alpha is not None else 1.702
    glu_bias = float(glu_bias) if glu_bias is not None else 1.0
    if group_index is not None:
        group_index = np.asarray(_to_np(group_index)).reshape(-1).astype(np.int64)

    x_fp32 = np.asarray(x, dtype=np.float32)
    swiglu_result = _swiglu(
        x_fp32, activate_dim, swiglu_mode, activate_left, clamp_limit, glu_alpha, glu_bias
    )
    # kernel 将 swiglu 结果回填输入 dtype 后再量化
    if "bfloat16" in str(np.asarray(x).dtype):
        swiglu_result = swiglu_result.astype(numpy_bfloat16()).astype(np.float32)
    elif "float16" in str(np.asarray(x).dtype):
        swiglu_result = swiglu_result.astype(np.float16).astype(np.float32)

    y_shape = list(swiglu_result.shape)
    rows_mask = None  # y 的行覆盖掩码(axis=-1: y.shape[:-1] 展平; axis=-2: y 的 axis 维)
    scale_slot_mask = None  # axis=-2 分组时 pair 槽位掩码

    if axis == ndim - 1:
        # ---- axis=-1: 逐行沿尾轴量化 ----
        n = y_shape[-1]
        rows = _prod(y_shape[:-1])
        n_pairs = (math.ceil(n / BLOCK_SIZE) + 1) // 2
        scale_shape = tuple(y_shape[:-1]) + (n_pairs, 2)
        if group_index is not None:
            # kernel(axis_last) 仅用 sum(group_index) 截断处理行数(reduce-sum 原始值;
            # 文档约束每个值 >= 0, 负值属非法输入, 按原始求和建模并夹取到 [0, rows])
            total = int(np.clip(group_index.sum(), 0, rows))
            y = np.full((rows, n), bg_value, dtype=_np_dtype_of_dst(dst_type))
            scale = np.full((rows, n_pairs, 2), bg_value, dtype=np.uint8)
            if total > 0:
                y_part, scale_part = _quant_rows(
                    swiglu_result.reshape(rows, n)[:total], dst_type, round_mode, scale_alg
                )
                y[:total] = y_part
                scale[:total] = scale_part
            rows_mask = np.zeros(rows, dtype=bool)
            rows_mask[:total] = True
        else:
            y, scale = _quant_rows(
                swiglu_result.reshape(rows, n), dst_type, round_mode, scale_alg
            )
        y = y.reshape(y_shape)
        scale = scale.reshape(scale_shape)
    else:
        # ---- axis=-2: 沿行方向逐列量化 ----
        m = y_shape[axis]
        n = y_shape[-1]
        # 统一按 (batch, M, N) 处理: axis 前的维度折叠进 batch, 尾维保持 N
        lead = _prod(y_shape[:axis])
        data = swiglu_result.reshape(lead, m, n)
        if group_index is not None:
            # 分组紧凑布局: 分配 pair 数 = M // 64 + groupNum (kernel/infershape)
            n_pairs_alloc = m // (BLOCK_SIZE * 2) + len(group_index)
            y = np.full((lead, m, n), bg_value, dtype=_np_dtype_of_dst(dst_type))
            scale = np.full((lead, n_pairs_alloc, n, 2), bg_value, dtype=np.uint8)
            rows_mask = np.zeros(m, dtype=bool)
            slot_mask = np.zeros(n_pairs_alloc, dtype=bool)
            start = 0
            slot = 0
            for gv in group_index:
                gv = int(gv)
                if gv <= 0:
                    continue
                end = min(start + gv, m)
                if end > start:
                    for b in range(lead):
                        y_part, scale_part = _quant_cols(
                            data[b, start:end, :], dst_type, round_mode, scale_alg
                        )
                        y[b, start:end, :] = y_part
                        npair_g = scale_part.shape[0]
                        scale[b, slot : slot + npair_g, :, :] = scale_part
                    rows_mask[start:end] = True
                    slot_mask[slot : slot + (math.ceil(gv / BLOCK_SIZE) + 1) // 2] = True
                    slot += (math.ceil(gv / BLOCK_SIZE) + 1) // 2
                start = end
                if start >= m:
                    break
            scale_slot_mask = slot_mask
        else:
            n_pairs = (math.ceil(m / BLOCK_SIZE) + 1) // 2
            y = np.zeros((lead, m, n), dtype=_np_dtype_of_dst(dst_type))
            scale = np.zeros((lead, n_pairs, n, 2), dtype=np.uint8)
            for b in range(lead):
                y[b], scale[b] = _quant_cols(
                    data[b], dst_type, round_mode, scale_alg
                )
        y = y.reshape(y_shape)
        scale_shape = (
            tuple(y_shape[:axis]) + (scale.shape[1],) + tuple(y_shape[axis + 1 :]) + (2,)
        )
        scale = scale.reshape(scale_shape)

    # 输出 dtype: mxscale 为 E8M0(kernel/aclnn CSV dtype); PTA 通路 npu 侧为 uint8 字节,
    # compare 钩子统一按字节视图比较, golden 侧用 E8M0 dtype 表达语义
    scale_dtype = numpy_float8_e8m0()
    scale = np.ascontiguousarray(scale).view(scale_dtype)

    _stash_case(kwargs, rows_mask, scale_slot_mask, _is_fp4_dtype(_np_dtype_of_dst(dst_type)))

    return [y, scale]


# ----------------------------------------------------------------------------
# compare 钩子: 屏蔽未定义区域 + 量化输出 ULP 判据
# ----------------------------------------------------------------------------

# golden -> compare 的每用例上下文(同进程内 golden 先于 compare 执行, 按用例名索引)
_CASE_CTX = {}


def _stash_case(kwargs, rows_mask, slot_mask, is_fp4):
    name = kwargs.get("testcase_name") or "_default"
    if len(_CASE_CTX) > 64:
        _CASE_CTX.clear()
    _CASE_CTX[name] = {
        "rows_mask": rows_mask,
        "slot_mask": slot_mask,
        "is_fp4": is_fp4,
    }


def _lookup_case(compare_context):
    if compare_context is None:
        return _CASE_CTX.get("_default")
    name = getattr(compare_context, "testcase_name", None) or "_default"
    return _CASE_CTX.get(name) or _CASE_CTX.get("_default")


def _cmp_arr(t):
    """compare 入参归一化: aclnn/pta 通路可能传入 torch.Tensor(含 fp8/bf16)。"""
    if isinstance(t, np.ndarray):
        return t
    try:
        import torch

        if isinstance(t, torch.Tensor):
            return _to_np(t)
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(t)


def _mask_rows(arr, mask):
    """按行掩码将未覆盖行置 0(行 = 前导维度展平); 无掩码时原样展平。"""
    arr = _cmp_arr(arr)
    if mask is None:
        return arr.reshape(-1)
    rows = mask.shape[0]
    flat = arr.reshape(rows, -1).copy()
    flat[~mask] = 0
    return flat.reshape(-1)


def _fp4_codes(arr):
    """fp4 数组 -> uint8 编码序列(支持解包 fp4 dtype 与打包 uint8 两种形态)。"""
    arr = _cmp_arr(arr)
    if arr.dtype == np.uint8:
        lo = (arr & 0xF).astype(np.uint8)
        hi = (arr >> 4).astype(np.uint8)
        inter = np.empty(arr.shape + (2,), dtype=np.uint8)
        inter[..., 0] = lo
        inter[..., 1] = hi
        return inter.reshape(-1)
    return np.frombuffer(arr.reshape(-1).tobytes(), dtype=np.uint8)


def _byte_codes(arr):
    """任意低精度数组 -> uint8 字节视图(fp8/e8m0 1B; fp4 解包后 1B/元素)。"""
    arr = _cmp_arr(arr)
    if arr.dtype == np.uint8:
        return arr.reshape(-1)
    return arr.reshape(-1).view(np.uint8)


def _ulp_judge(codes_npu, codes_gold, ratio_limit, label):
    diff = np.abs(codes_npu.astype(np.int32) - codes_gold.astype(np.int32))
    bad = diff > 1
    total = max(codes_gold.size, 1)
    bad_ratio = float(bad.sum()) / total
    return {
        "pass": bool(bad_ratio <= ratio_limit),
        "precision": (1.0 - bad_ratio) * 100.0,
        "standard": f"ulp<=1({label})",
        "error_info": "" if bad_ratio <= ratio_limit else f"mismatch_ratio={bad_ratio:.6f}>{ratio_limit}",
    }


def _smq_compare(y, mxscale, g_y, g_mxscale, compare_context=None, **kwargs):
    """TestSpec compare: 屏蔽 group 未定义区域后按输出 dtype 判定。"""
    case = _lookup_case(compare_context)
    rows_mask = case.get("rows_mask") if case else None
    slot_mask = case.get("slot_mask") if case else None
    is_fp4 = bool(case.get("is_fp4")) if case else False

    # y: 行掩码(axis=-1 分组时行=前导维展平; axis=-2 分组时行=axis 维, 需先移轴)
    y_arr = _cmp_arr(y)
    g_arr = _cmp_arr(g_y)
    if rows_mask is not None and case is not None:
        y_flat = _mask_generic_rows(y_arr, rows_mask, case)
        g_flat = _mask_generic_rows(g_arr, rows_mask, case)
    else:
        y_flat, g_flat = y_arr, g_arr

    if is_fp4 or _is_fp4_dtype(g_arr.dtype):
        y_result = _ulp_judge(_fp4_codes(y_flat), _fp4_codes(g_flat), 0.001, "fp4")
    else:
        y_result = _ulp_judge(
            _byte_codes(y_flat), _byte_codes(g_flat), 0.001, "fp8"
        )

    # mxscale: E8M0 字节比较; axis=-2 分组时按 pair 槽位掩码屏蔽
    s_arr = _bytes_keep_shape(mxscale)
    gs_arr = _bytes_keep_shape(g_mxscale)
    if slot_mask is not None:
        s_bytes = _mask_scale_slots(s_arr, slot_mask)
        gs_bytes = _mask_scale_slots(gs_arr, slot_mask)
    elif rows_mask is not None:
        s_bytes = _mask_rows(s_arr, rows_mask)
        gs_bytes = _mask_rows(gs_arr, rows_mask)
    else:
        s_bytes, gs_bytes = s_arr.reshape(-1), gs_arr.reshape(-1)
    s_result = _ulp_judge(s_bytes, gs_bytes, 0.001, "e8m0")

    return [y_result, s_result]


def _mask_generic_rows(arr, rows_mask, case):
    """y 的行掩码: axis=-1 时行=前导维展平; axis=-2 时行=axis 维(掩码覆盖该维)。"""
    arr = _cmp_arr(arr)
    if rows_mask is None:
        return arr
    rows = rows_mask.shape[0]
    if arr.shape[0] == rows:
        flat = arr.reshape(rows, -1).copy()
        flat[~rows_mask] = 0
        return flat.reshape(-1)
    # axis 维不在最前(3D+): 尝试沿每维匹配 rows; 兜底为不掩码
    for ax in range(arr.ndim):
        if arr.shape[ax] == rows:
            moved = np.moveaxis(arr, ax, 0).reshape(rows, -1).copy()
            moved[~rows_mask] = 0
            return np.ascontiguousarray(
                np.moveaxis(moved.reshape(np.moveaxis(arr, ax, 0).shape), 0, ax)
            ).reshape(-1)
    return arr.reshape(-1)


def _bytes_keep_shape(arr):
    """1 字节低精度数组(e8m0/fp8/fp4/uint8) -> 保持形状的 uint8 字节视图。"""
    arr = _cmp_arr(arr)
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype.itemsize == 1:
        return arr.view(np.uint8)
    return arr


def _mask_scale_slots(arr, slot_mask):
    """axis=-2 分组时 mxscale 的 pair 槽位掩码(槽位维 = 倒数第三维)。"""
    arr = _bytes_keep_shape(arr)
    n_slots = slot_mask.shape[0]
    # mxscale [..., slots, N, 2]: 把 slots 维移到最前
    ax = arr.ndim - 3
    if ax < 0 or arr.shape[ax] != n_slots:
        return arr.reshape(-1)
    moved = np.ascontiguousarray(np.moveaxis(arr, ax, 0))
    flat = moved.reshape(n_slots, -1).copy()
    flat[~slot_mask] = 0
    return flat.reshape(-1)


# 通路公共精度声明(compare 钩子接管判定; 此处声明用于钩子被绕过时的默认路由)
_TOLERANCE = {
    "float32": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
    "float8_e4m3fn": {"standard": "mix_tolerance"},
    "float8_e8m0": {"standard": "mix_tolerance"},
}


# ---- Kernel / GEIR（numpy.ndarray）------------------------------------------------
class SwigluMxQuantKernelSpec:
    """swiglu_mx_quant 的 Kernel / GEIR 流程 golden（输入为 numpy.ndarray）。"""

    def golden(
        x,
        group_index=None,
        *,
        activate_dim=-1,
        activate_left=False,
        swiglu_mode=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        group_mode=0,
        axis=-1,
        dst_type=DT_FLOAT4_E2M1,
        round_mode="rint",
        scale_alg=0,
        max_dtype_value=0.0,
        **kwargs,
    ):
        return swiglu_mx_quant_golden(
            x,
            group_index,
            activate_dim=activate_dim,
            activate_left=activate_left,
            swiglu_mode=swiglu_mode,
            clamp_limit=clamp_limit,
            glu_alpha=glu_alpha,
            glu_bias=glu_bias,
            group_mode=group_mode,
            axis=axis,
            dst_type=dst_type,
            round_mode=round_mode,
            scale_alg=scale_alg,
            max_dtype_value=max_dtype_value,
            bg_value=0.0,
            **kwargs,
        )

    compare = _smq_compare
    tolerance = _TOLERANCE


# ---- ACLNN: aclnnSwigluMxQuant(x, groupIndexOptional, activateDim, activateLeft, swigluMode,
#           clampLimit, gluAlpha, gluBias, groupMode, axis, dstType, roundModeOptional,
#           scaleAlg, maxDtypeValue, yOut, mxscaleOut) ----
class AclnnSwigluMxQuantSpec:
    """aclnnSwigluMxQuant 的 ACLNN 流程 golden（输入为 torch.Tensor）。

    参数名与顺序对齐 aclnnSwigluMxQuantGetWorkspaceSize(不含 workspace/executor)。
    """

    def golden(
        x,
        group_index=None,
        activate_dim=-1,
        activate_left=False,
        swiglu_mode=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        group_mode=0,
        axis=-1,
        dst_type=DT_FLOAT4_E2M1,
        round_mode="rint",
        scale_alg=0,
        max_dtype_value=0.0,
        y_out=None,
        mxscale_out=None,
        **kwargs,
    ):
        return swiglu_mx_quant_golden(
            x,
            group_index,
            activate_dim=activate_dim,
            activate_left=activate_left,
            swiglu_mode=swiglu_mode,
            clamp_limit=clamp_limit,
            glu_alpha=glu_alpha,
            glu_bias=glu_bias,
            group_mode=group_mode,
            axis=axis,
            dst_type=dst_type,
            round_mode=round_mode,
            scale_alg=scale_alg,
            max_dtype_value=max_dtype_value,
            bg_value=1.0,
            **kwargs,
        )

    compare = _smq_compare
    tolerance = _TOLERANCE


# ---- PTA/E2E: torch_npu.npu_swiglu_mx_quant ----
class TorchNpuSwigluMxQuantSpec:
    """torch_npu.npu_swiglu_mx_quant 的 PTA(E2E) 流程 golden（输入为 torch.Tensor）。

    差异点(相对 aclnn): dst_type 为 torch dtype 枚举值(296=fp4_e2m1, 23/291=e5m2,
    24/292=e4m3); fp4 的 y 为打包 uint8(尾轴减半); mxscale 为 uint8 字节。
    """

    def golden(
        x,
        group_index=None,
        activate_dim=-1,
        activate_left=False,
        swiglu_mode=0,
        clamp_limit=7.0,
        glu_alpha=1.702,
        glu_bias=1.0,
        group_mode=0,
        axis=-1,
        dst_type=296,
        round_mode="rint",
        scale_alg=0,
        max_dtype_value=0,
        **kwargs,
    ):
        if dst_type is None:
            pta_dst_type = 296
        else:
            try:
                pta_dst_type = int(dst_type)
            except (TypeError, ValueError):
                pta_dst_type = 296
        aclnn_dst_type = PTA_DST_TYPE_MAP.get(pta_dst_type, DT_FLOAT4_E2M1)

        results = swiglu_mx_quant_golden(
            x,
            group_index,
            activate_dim=activate_dim,
            activate_left=activate_left,
            swiglu_mode=swiglu_mode,
            clamp_limit=clamp_limit,
            glu_alpha=glu_alpha,
            glu_bias=glu_bias,
            group_mode=group_mode,
            axis=axis,
            dst_type=aclnn_dst_type,
            round_mode=round_mode,
            scale_alg=scale_alg,
            max_dtype_value=max_dtype_value,
            bg_value=0.0,
            **kwargs,
        )
        y, scale = results
        if aclnn_dst_type in (DT_FLOAT4_E2M1, DT_FLOAT4_E1M2):
            y = _pack_fp4(y)
        # mxscale: golden 为 E8M0 dtype, pta npu 侧为 uint8 字节 -> 统一输出 uint8 字节
        scale = np.ascontiguousarray(scale).view(np.uint8)
        return [y, scale]

    compare = _smq_compare
    tolerance = _TOLERANCE


def _pack_fp4(y_fp4):
    """解包 fp4 (1B/element) -> 打包 uint8 (2 values/byte, 尾轴减半)。"""
    codes = np.asarray(y_fp4).reshape(-1).view(np.uint8)
    if codes.size % 2:
        codes = np.concatenate([codes, np.zeros(1, dtype=np.uint8)])
    packed = (codes[0::2] & 0xF) | ((codes[1::2] & 0xF) << 4)
    return packed.reshape(np.asarray(y_fp4).shape[:-1] + (-1,))


# 上库件约定入口(旧版 custom-plugin 加载兼容); 与 __spec__ 指向同一参考实现, 不存在两套真值
__golden__ = {"kernel": {"swiglu_mx_quant": "swiglu_mx_quant_golden"}}
