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


def _declared_dtype(name):
    name = str(name)
    if name == "float16":
        return np.float16
    if name == "float32":
        return np.float32
    if "bfloat16" in name:
        try:
            import ml_dtypes

            return ml_dtypes.bfloat16
        except ImportError as exc:
            raise TypeError("bfloat16 input requires ml_dtypes") from exc
    raise TypeError("unsupported declared dtype: %s" % name)


def _coerce_declared(t, declared):
    """TTK 全表头路径可能把 fp16/fp32 输入以 float64(未降精度)送入 golden,
    按声明的 input_dtypes 矫正到设备实际收到的 dtype(模拟设备侧输入 cast)。"""
    if t is None or declared in (None, "None", ""):
        return t
    name = str(declared)
    if t.dtype == np.float64 and name != "float64":
        return t.astype(_declared_dtype(name))
    return t


def _as_f32(arr):
    """任意输入 dtype(float32/float16/bfloat16)上转到 float32。"""
    if arr.dtype == np.float32:
        return arr
    if arr.dtype == np.float16 or _is_bfloat16(arr):
        return arr.astype(np.float32)
    raise TypeError("unsupported input dtype: %s" % arr.dtype)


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
        [y(int8), x(x1 dtype)]
    """
    declared = tuple(kwargs.get("input_dtypes") or ())
    if declared:
        x1, x2, gamma, beta, bias, scales = (
            _coerce_declared(t, declared[i])
            for i, t in enumerate((x1, x2, gamma, beta, bias, scales))
        )
        zero_points = _coerce_declared(
            zero_points, declared[6] if len(declared) > 6 else None
        )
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
    for name, t in (
        ("x1", x1),
        ("x2", x2),
        ("gamma", gamma),
        ("beta", beta),
        ("bias", bias),
        ("scales", scales),
        ("zero_points", zero_points),
    ):
        if t is not None and not bool(np.isfinite(_as_f32(t)).all()):
            raise ValueError("非有限输入(%s)没有公开 INT8 验收契约" % name)
    if bool((_as_f32(scales) == 0).any()):
        raise ValueError("scales 不得为零")

    x1f = _as_f32(x1)
    summed = (x1f + _as_f32(x2)) + _as_f32(bias)  # 左结合 (x1 + x2) + bias
    mean = summed.mean(axis=-1, keepdims=True)
    var = ((summed - mean) ** 2).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + np.float32(epsilon))
    norm = (summed - mean) * rstd * _as_f32(gamma) + _as_f32(beta)

    # 契约步:量化前低精度回转(fp32 恒等;缺失该步表现为 y 逐位 ±1 偏差)
    norm_t = _roundtrip_f32_to_like(norm, x1)

    q = norm_t / _as_f32(scales)
    if zero_points is not None:
        q = q + _as_f32(zero_points)
    y = np.clip(np.rint(q), -128, 127).astype(np.int8)
    x = _store_as_t(summed, x1)  # x 数值来自 fp32 残差和(按 t 存储)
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
