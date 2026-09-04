#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details on how to use this file.
# You shall not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""
lp_norm_reduce kernel 级 golden（numpy 独立实现，TTK kernel 模式插件）。

语义规范（真值来源）:
- docs/spec.yaml            math_semantics.formula / numerical_stability / dtype_policy
- docs/TEST.md              §9 golden 语义规范 / §12.5 禁止项
- docs/REQUIREMENTS.md      §4.5 p 分支语义 / §8.1.7 空输入边界 / §8.1.9 中间精度

核心语义（7 分支 TemplateNum，y = Σ|x|^p，不开 p 次根、不夹 epsilon）:
    p == 2147483647 (INT_MAX, +inf 映射)  -> y = max|x|            (P_INF)
    p == -2147483648 (INT_MIN, -inf 映射) -> y = min|x|            (P_NINF)
    p == 0                                 -> y = 非零元素计数      (P0，0^0 按计数语义记 0)
    p == 1 / 2 / 3 / 其他（含负 p）        -> y = Σ|x|^p            (P1/P2/P3/P_OTHER)
开 p 次根与 epsilon 夹紧是 LpNormUpdate 的职责（功能红线，本 golden 不做）。

axes 语义: 空 axes -> 全轴归约（numpy axis=None）；负轴 a -> a % rank 归一
（与 canndev axis+dim_num 同效）后**保序去重**再归约——canndev find-成员判断天然
去重语义，[-1,1] 同轴异写归一后亦去重（spec attributes.axes，评审建议 A）。
禁止用 torch 求和类 API 直拍重复 axes（torch 2.7.1 对重复 dim 抛 RuntimeError，
TEST.md §9 关键约束 1），本实现轴处理完全独立。

空 Tensor × p=±inf 报错域（issue_20260904 决议 Option 2，TEST.md §9 伪代码 #2）:
    p ∈ {INT_MAX, INT_MIN} 且（任一归约维长度 == 0 或（axes 为空且 totalNum == 0））
    -> 本 golden 防御性抛 ValueError（与 tiling 期 OP_LOGE + GRAPH_FAILED 行为一致，
       TTK 侧由 L2 用例看护）。域外（如非归约维空 (0,4)×[-1]）正常归约输出空
       Tensor，不报错（spec b8/b8c）。0 维输入 totalNum==1 不触发（spec b2）。

数值口径: FP16/BF16 输入升 FP32 计算累加（spec dtype_policy.accumulator_dtype=
float32 / numerical_stability.promote_to_fp32_accumulation），最终一次 cast 回
原 dtype（对照 kernel RINT 舍入，超出表示域按 IEEE -> ±inf）；负 p 且含 0 元素时
0 的负幂 = inf，不报错（spec extreme_inputs e3）。

epsilon 在 reduce 段不参与任何计算（REQUIREMENTS §4.3/§8.1.1，属性仅为对齐
REG_OP 契约保留）——本函数接受但忽略其取值。
"""

import numpy as np

__golden__ = {"kernel": {"lp_norm_reduce": "lp_norm_reduce_golden"}}

# ±inf 经 INT_MAX/INT_MIN 映射传入（canndev TBE 同款判断，REQUIREMENTS §8.1.5）
P_POS_INF = 2147483647  # INT_MAX -> +inf
P_NEG_INF = -2147483648  # INT_MIN -> -inf


def _normalize_axes(axes, ndim):
    """axes 归一（负轴 a -> a + rank）+ 保序去重。

    空 axes -> None（全轴归约，对应 numpy axis=None）。
    归一 + 去重语义等效 tuple(dict.fromkeys(a % rank for a in axes))；
    np.unique 的排序去重与保序去重对归约结果等价（归约对轴序不敏感，spec formula 注）。
    契约域外 axes（a < -rank 或 a >= rank，spec machine_constraint 域 [-rank, rank)）
    -> 防御性抛 ValueError（行为未定义，宁可响亮失败不静默算错）。
    rank=0 契约域为空（0 维输入仅允许 axes 空，spec b2），非空 axes 抛错。
    """
    if axes is None:
        return None
    if isinstance(axes, (int, np.integer)):  # 容错单值写法
        axes = (axes,)
    axes = tuple(int(a) for a in axes)
    if len(axes) == 0:
        return None
    if ndim == 0:
        raise ValueError(
            f"lp_norm_reduce golden: non-empty axes {axes} invalid for 0-dim input (rank=0)"
        )
    normalized = []
    for a in axes:
        if a < -ndim or a >= ndim:
            raise ValueError(
                f"lp_norm_reduce golden: axes value {a} out of range "
                f"[-{ndim}, {ndim}) for rank={ndim}"
            )
        n = a % ndim  # 负轴 a+rank、正轴不变（ndim > 0 时成立）
        if n not in normalized:  # 保序去重（[-1,1] 归一后亦去重）
            normalized.append(n)
    return tuple(normalized)


def _check_empty_input_inf(shape, p, norm_axes):
    """空 Tensor × p=±inf 报错前置检查（issue_20260904 决议 Option 2 口径）。

    报错域 = 任一归约维长度 == 0 或（axes 为空且 totalNum == 0），且
    p ∈ {INT_MAX, INT_MIN}；域外不报错（非归约维空 (0,4)×[-1] 逐行归约 0 行
    -> 输出空 Tensor，spec b8c；求和类分支空输入 -> 0，sum 单位元，spec b3/b6）。
    """
    if p != P_POS_INF and p != P_NEG_INF:
        return
    if norm_axes is None:
        # 全量归约：totalNum == 0 即报错（0 维输入 totalNum==1 不触发）
        total_num = 1
        for d in shape:
            total_num *= int(d)
        if total_num == 0:
            raise ValueError(
                f"lp_norm_reduce golden: cannot reduce the whole empty tensor "
                f"(totalNum==0) when p is ±inf (p={p}, shape={shape})"
            )
    else:
        empty_dims = [a for a in norm_axes if shape[a] == 0]
        if empty_dims:
            raise ValueError(
                f"lp_norm_reduce golden: cannot reduce over empty dimension(s) "
                f"{empty_dims} when p is ±inf (p={p}, shape={shape})"
            )


def lp_norm_reduce_golden(x, *, p=2, axes=(), keepdim=False, epsilon=1e-12, **kwargs):
    """Golden for lp_norm_reduce. Parameters follow @lp_norm_reduce_def.cpp without outputs.

    Args:
        x: 输入 tensor（numpy.ndarray；fp16/fp32 或 ml_dtypes bfloat16）
        p: Int 属性，默认 2；±inf 经 INT_MAX/INT_MIN 映射传入
        axes: ListInt 属性，默认空（全轴归约）；负轴归一 + 保序去重
        keepdim: Bool 属性，默认 False
        epsilon: Float 属性（默认 1e-12），reduce 段不参与计算（忽略）
        **kwargs: TTK 元信息（{input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name, golden_mode 等）

    Returns:
        numpy.ndarray: y = Σ|x|^p，dtype 恒等于输入 x（V1 契约红线）
    """
    orig_dtype = x.dtype
    shape = tuple(int(d) for d in x.shape)
    ndim = len(shape)

    # 1) 有效归约轴集：归一 + 保序去重；空 -> None（全轴）
    norm_axes = _normalize_axes(axes, ndim)

    # 2) 空 Tensor × ±inf 前置检查（决议 Option 2 报错域，防御性抛错）
    _check_empty_input_inf(shape, p, norm_axes)

    # 3) 分支计算（FP32 域：FP16/BF16 输入升 FP32，spec accumulator_dtype）
    xf = x if orig_dtype == np.dtype(np.float32) else x.astype(np.float32)
    abs_x = np.abs(xf)
    with np.errstate(
        all="ignore"
    ):  # 负 p 遇 0 -> inf、上溢 -> inf、NaN 传播均为预期路径
        if p == P_POS_INF:  # P_INF: y = max|x|（选择语义无累加误差）
            res = np.max(abs_x, axis=norm_axes, keepdims=keepdim)
        elif p == P_NEG_INF:  # P_NINF: y = min|x|
            res = np.min(abs_x, axis=norm_axes, keepdims=keepdim)
        elif p == 0:  # P0: 非零元素计数（0^0 按计数语义记 0，非 numpy 默认 1）
            # 计数在 FP32 域累加（<= 2^24 精确）后一次 cast 回原 dtype，对齐 kernel
            # Compare+Select -> ReduceSum(fp32) -> Cast 链路；在 fp16 精确整数域
            # （<= 2048）与 spec formula 的 astype(x.dtype) 写法逐位一致
            res = np.sum(
                (abs_x != 0).astype(np.float32), axis=norm_axes, keepdims=keepdim
            )
        else:  # P1/P2/P3/P_OTHER（含负 p）: y = Σ|x|^p
            # p 的整数比较分派已在上方消耗 INT_MAX/INT_MIN，此处 p 为有限整数
            res = np.sum(abs_x ** np.float32(p), axis=norm_axes, keepdims=keepdim)

    # 4) 输出 cast 回原 dtype（对照 kernel RINT 舍入；超表示域按 IEEE -> ±inf）
    with np.errstate(all="ignore"):
        return res.astype(orig_dtype, copy=False)
