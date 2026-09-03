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
TTK TestSpec for l2_normalize (kernel / GEIR 通路, arch35/Ascend950).

golden —— FP64 真值，numpy 直译 spec math_semantics.formula（canndev 公式）：

    axes = 负轴按 rank 转正后的轴集合（空 = 不归约）
    s    = sum(x^2, axis=axes, keepdims=True)   当 axes 为空时 s = x^2（逐元素，不归约）
    den  = sqrt(max(s, eps))                    ★ 先 max 后 sqrt（eps 位于 sqrt 内部）
    y    = x / den                              分母 keepdims 广播回 x.shape

红线（REQUIREMENTS §4.3 / TEST.md §6.2）：
    * eps 语义为平方和下限、在 sqrt 内部生效；PyTorch F.normalize 的公式
      x/max(sqrt(Σx²),eps) 把 eps 放在 sqrt 外部，语义不同，严禁用 F.normalize 充当 golden。
    * 空 axis 不归约（s = x²），禁止隐式替换为全轴归约或默认轴 1。
    * 多轴按集合归约并 keepdims=true；负轴先按 rank 转正。

golden 返回 FP64（对拍 / 精度比对域，对齐同族 l2_normalize_grad 先例）：被测算子负责输出侧
cast 回输入 dtype（y.dtype = x.dtype 由测试工程结构断言）。fp16 验收容差 atol=rtol=2^-9
（spec numerical_tolerance.per_dtype）已覆盖 fp16 输出侧舍入（半 ulp ≈ 2^-11）。

锁定 Golden 域（spec math_semantics.applicability.locked_golden_domain）：输入值有限、eps 有限、
FP32 中间量有限、分母 > 0、非空 Tensor。域外（NaN/±Inf/零分母/空 Tensor）属 pending_device_probe，
automatic_golden_generation: forbidden —— 本 golden 不得用于域外输入。

Canonical IO order (l2_normalize_def.cpp / REG_OP(L2Normalize)):
    inputs : x（ND, rank 1-8, float16/float32）
    outputs: y（同 x dtype/shape）
    attrs  : axis(OPTIONAL ListInt={}), eps(OPTIONAL Float=1e-4)
"""

import numpy as np

# Spec.tolerance 只认官方四标准：stat_rel_err / binary_equal / cross_check / quant。
# 本算子 golden 为自含 FP64 canndev 公式（非三方对标），用 stat_rel_err 走 CSV 容差列
# （precision_tolerances=rtol,atol + absolute_precision=max_abs_error 双门槛）。
_TOL = {
    "float32": {"standard": "stat_rel_err", "level": "L1"},
    "float16": {"standard": "stat_rel_err", "level": "L1"},
}


def _resolve_axes(axis, rank):
    """负轴按 rank 转正；None/空列表 → 空轴集合（不归约）。"""
    if axis is None:
        return ()
    if isinstance(axis, (int, np.integer)):
        axis = [int(axis)]
    vals = [int(a) for a in axis]
    return tuple(a + rank if a < 0 else a for a in vals)


def compute_golden_fp64(x, axis=None, eps=1e-4):
    """FP64 canndev 公式 golden。x: np.ndarray(float16/float32)；返回 float64 ndarray（同 shape）。

    用作：TTK __golden__ 插件真值 + C++ ST 测试（tests/st）的独立参考实现对拍来源。
    """
    xf = np.asarray(x).astype(np.float64)
    axes = _resolve_axes(axis, xf.ndim)
    sq = xf * xf
    if len(axes) > 0:
        s = np.sum(sq, axis=axes, keepdims=True)
    else:
        s = sq  # 空 axis：不归约（Reduce DSL 恒等路径，s = x²）
    den = np.sqrt(np.maximum(s, eps))  # ★ 先 max 后 sqrt（eps 在 sqrt 内部，红线）
    return xf / den


def _attr(kwargs, name, default):
    v = kwargs.get(name)
    if v is None:
        attrs = kwargs.get("attributes")
        if isinstance(attrs, dict):
            v = attrs.get(name)
    return default if v is None else v


class L2NormalizeSpec:
    """kernel / GEIR 通路 spec：golden 收 numpy.ndarray、返 list[np.ndarray]（FP64 真值）。"""

    def golden(x, **kwargs):
        axis = _attr(kwargs, "axis", ())
        eps = float(_attr(kwargs, "eps", 1e-4))
        return [compute_golden_fp64(x, axis=axis, eps=eps)]

    tolerance = _TOL


def l2_normalize_golden(x, **kwargs):
    """保留 __golden__ 约定入口（上库件，签名照 def.cpp），与 Spec 共用同一实现。"""
    return L2NormalizeSpec.golden(x, **kwargs)[0]


__spec__ = {"l2_normalize": "L2NormalizeSpec"}
__golden__ = {"kernel": {"l2_normalize": "l2_normalize_golden"}}

# 【不存在】aclnn 通路：REQUIREMENTS §5 明确本算子不新增 aclnn（无 aclnnL2Normalize 基线）。
# 【不存在】e2e 通路：torch_npu 无 L2Normalize 正向引用（REQUIREMENTS §1.2 三仓调研）。
