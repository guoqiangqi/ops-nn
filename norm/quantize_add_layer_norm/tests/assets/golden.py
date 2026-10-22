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

"""TTK kernel golden for QuantizeAddLayerNorm (numpy reference, in-repo).

契约要点(与 SE 规格及 910 系 single_row_kernel 量化段一致):
  1. 残差次序固定左结合:x = (x1 + x2) + bias,加法在 float32 域;
  2. 统计量与归一化在 float32 域;
  3. 量化前低精度回转:norm 先按 RTNE 舍入到 x1 的 dtype(fp16/bf16)再回 float32
     (fp32 恒等)——950 arch35 曾缺失该步导致 22 条 binary_equal 失败,本 golden
     即该契约的仓内回归锚点;
  4. y = clip(round(norm' / scales + zero_points)) 到 int8(RTNE 取整)。

配套用例:tests/st/arch35/ttk_kernel_quantize_add_layer_norm_st.csv
(y 输出建议 precision_tolerances=(0,0) 严格比对,x 输出按 dtype 给容差)。
"""

import numpy as np

__golden__ = {"kernel": {"quantize_add_layer_norm": "quantize_add_layer_norm_golden"}}


def _is_bfloat16(arr):
    return "bfloat16" in str(arr.dtype).lower()


def _as_f32(arr):
    """任意数值输入上转到 float32。

    Promote 模式下 scales 可能以 float64 送入(设备侧收到的是同一 f64 源经
    RTNE 舍入的 f32,astype 即同等舍入,构成正确的设备仿真)。
    """
    if arr.dtype == np.float32:
        return arr
    if arr.dtype in (np.float16, np.float32, np.float64) or _is_bfloat16(arr):
        return arr.astype(np.float32)
    raise TypeError("unsupported input dtype: %s" % arr.dtype)


# SE 联合 dtype 表:(x1 实收 dtype, scales 实收 dtype) -> 逻辑低精度类型 t。
# Promote 时 TTK 把输入提升一级喂给 golden(fp16 行 -> f32/f64,bf16 行 -> 全 f32,
# kwargs golden_mode == "Promote"),t 须按提升后的组合反查;
# 非 Promote(12 列 kernel csv 路径)输入即声明 dtype,直接查表。
try:
    import ml_dtypes as _ml_dtypes

    _BF16 = _ml_dtypes.bfloat16
except ImportError:  # 无 ml_dtypes 环境仍可跑 f16/f32 路径
    _BF16 = None


# 表键用 dtype 名字符串:np.dtype('float32') 与 np.float32 哈希不同,dtype 对象
# 作 dict 键会静默 miss。值里的 "bfloat16" 哨兵延迟到 _resolve_t 才要求 ml_dtypes。
_PROMOTE_TABLE = {
    ("float32", "float64"): np.float16,
    ("float64", "float64"): np.float32,
    ("float32", "float32"): "bfloat16",
}
_DIRECT_TABLE = {
    ("float16", "float32"): np.float16,
    ("float16", "float16"): np.float16,
    ("float32", "float32"): np.float32,
    ("bfloat16", "bfloat16"): "bfloat16",
    ("bfloat16", "float32"): "bfloat16",
}


def _resolve_t(t):
    if isinstance(t, str):  # "bfloat16"
        if _BF16 is None:
            raise TypeError("bfloat16 路径需要 ml_dtypes")
        return _BF16
    return t


def _logical_t(x1, scales, promote):
    key = (str(x1.dtype), str(scales.dtype))
    table = _PROMOTE_TABLE if promote else _DIRECT_TABLE
    t = table.get(key)
    if t is None:
        raise ValueError(
            "输入 (x1=%s, scales=%s) 不符合 SE 联合 dtype 表(promote=%s)"
            % (x1.dtype, scales.dtype, promote)
        )
    return _resolve_t(t)


def _roundtrip_f32_to_like(norm_f32, like):
    """量化前低精度回转:float32 --RTNE--> like.dtype --float32。fp32 恒等。

    float16/bfloat16 的 astype 均为 RTNE(bfloat16 需 ml_dtypes,与 TTK 依赖一致);
    其它 dtype 直接报错——尤其不做 uint16 静默转换(float->uint16 的 astype 会
    截断成整数,不构成任何舍入语义)。
    """
    dt = like.dtype
    if dt == np.float32:
        return norm_f32
    if dt == np.float16 or _is_bfloat16(like):
        return norm_f32.astype(dt).astype(np.float32)
    raise TypeError("unsupported roundtrip dtype: %s" % dt)


def _store_as_t(arr_f32, like):
    """float32 数值按 RTNE 落到 like.dtype 的存储形态(x 输出)。"""
    return _roundtrip_f32_to_like(arr_f32, like).astype(like.dtype)


def quantize_add_layer_norm_golden(
    x1,
    x2,
    gamma,
    beta,
    bias,
    scales,
    zero_points=None,  # inputs(optional)
    dtype=2,  # attrs
    axis=-1,
    epsilon=1e-5,
    additional_output=True,
    **kwargs,
):
    """
    Golden function for QuantizeAddLayerNorm.
    All the parameters (names and order) follow @quantize_add_layer_norm_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [y(int8), x(实收 dtype 容器;数值为 t 舍入后的残差和)]
    """
    promote = str(kwargs.get("golden_mode", "")).strip().lower() == "promote"
    t = _logical_t(x1, scales, promote)
    if dtype != 2 or axis != -1:
        raise ValueError("公开正常域要求 dtype=2(int8)、axis=-1(per-channel div)")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon 必须为有限正数")
    d = x1.shape[-1]
    if x2.shape != x1.shape:
        raise ValueError("x2 shape 必须等于 x1")
    if gamma.shape != (d,) or beta.shape != (d,):
        raise ValueError("gamma/beta shape 必须为 (D,)")
    if bias.shape != x1.shape and bias.shape != (d,):
        raise ValueError("bias shape 必须为 x1 或 (D,)")
    if scales.shape != (d,):
        raise ValueError("scales shape 必须为 (D,)")
    if zero_points is not None and zero_points.shape != (d,):
        raise ValueError("zero_points shape 必须为 (D,)")
    for name, inp in (
        ("x1", x1),
        ("x2", x2),
        ("gamma", gamma),
        ("beta", beta),
        ("bias", bias),
        ("scales", scales),
        ("zero_points", zero_points),
    ):
        if inp is not None and not bool(np.isfinite(_as_f32(inp)).all()):
            raise ValueError("非有限输入(%s)没有公开 INT8 验收契约" % name)
    if bool((_as_f32(scales) == 0).any()):
        raise ValueError("scales 不得为零")

    x1f = _as_f32(x1)
    summed = (x1f + _as_f32(x2)) + _as_f32(bias)  # 左结合 (x1 + x2) + bias
    mean = summed.mean(axis=-1, keepdims=True)
    var = ((summed - mean) ** 2).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + np.float32(epsilon))
    norm = (summed - mean) * rstd * _as_f32(gamma) + _as_f32(beta)

    # 契约步:量化前低精度回转到逻辑类型 t(fp32 恒等;缺失该步表现为 y 逐位 ±1
    # 偏差)。astype 即 RTNE(fp16/bf16);不做 uint16 静默转换(float->uint16 的
    # astype 是整数截断,不构成舍入语义)。
    norm_t = norm.astype(t).astype(np.float32)

    q = norm_t / _as_f32(scales)
    if zero_points is not None:
        q = q + _as_f32(zero_points)
    y = np.clip(np.rint(q), -128, 127).astype(np.int8)

    # x 侧做设备逐位仿真:按设备实际收到的 t 输入求和(左结合、fp32 域)再 RTNE
    # 落到 t——与设备 x(CAST_RINT)逐位一致;Promote 时容器上转回收到的 dtype。
    def _dev_in(a):
        return a if not promote else a.astype(t)

    summed_dev = (_as_f32(_dev_in(x1)) + _as_f32(_dev_in(x2))) + _as_f32(_dev_in(bias))
    x = summed_dev.astype(t)
    if promote:
        x = x.astype(x1.dtype)
    return [y, x]


__spec__ = {"quantize_add_layer_norm": "QuantizeAddLayerNormTestSpec"}


class QuantizeAddLayerNormTestSpec:
    """TTK kernel 模式 --plugin 接口(双接口:与上方 __golden__ 共用同一实现)。

    y 判据 binary_equal 是回转契约的护栏本体;x 为 float 输出按 dtype 给容差。
    """

    tolerance = {
        "int8": {"standard": "binary_equal"},
        "float16": {"standard": "mix_tolerance", "rtol": 1e-3, "atol": 1e-3},
        "float32": {"standard": "mix_tolerance", "rtol": 1e-5, "atol": 1e-5},
        "bfloat16": {"standard": "mix_tolerance", "rtol": 1e-3, "atol": 1e-3},
    }

    @staticmethod
    def golden(
        x1,
        x2,
        gamma,
        beta,
        bias,
        scales,
        zero_points=None,
        *,
        dtype=2,
        axis=-1,
        epsilon=1e-5,
        additional_output=True,
        **kwargs,
    ):
        y, x = quantize_add_layer_norm_golden(
            x1,
            x2,
            gamma,
            beta,
            bias,
            scales,
            zero_points,
            dtype=dtype,
            axis=axis,
            epsilon=epsilon,
            additional_output=additional_output,
            **kwargs,
        )
        return [y, x]
