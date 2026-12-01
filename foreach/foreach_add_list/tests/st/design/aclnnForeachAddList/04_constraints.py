#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""aclnnForeachAddList 约束模块（TensorList 逐元素一致 + alpha dtype 映射 + numel=1）"""

from solver import solves, Candidates, NOT_APPLICABLE
from solver.tags import tag

# ===== 约束追溯表 =====
# R1 (x1列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain（x1.dtype 单值因子，列表成员自动全同） → 无需函数
# R2 (x2列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain（x2.dtype 由 @solves 单值推导） → 无需函数
# R3 (x2数据类型、数据格式与x1一致)  条件因子: 无  → @solves 等值复制 → solve_x2_dtype
# R4 (x2的shape与x1一致，逐元素)  条件因子: 无  → @solves 等值复制 → solve_x2_shape_list
# R5 (out列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain → 无需函数
# R6 (out数据类型、数据格式与x1一致)  条件因子: 无  → @solves 等值复制 → solve_out_dtype
# R7 (out的shape与x1一致，逐元素)  条件因子: 无  → @solves 等值复制 → solve_out_shape_list
# R8 (alpha数据类型与x1数据类型对应)  条件因子: x1.dtype  → @solves [映射表] → solve_alpha_dtype
# R9 (alpha元素个数为1)  条件因子: 无  → @solves [Candidates 枚举] → solve_alpha_shape
# R10 (x1、x2、out中Tensor维度0-8维)  条件因子: 无  → factor-domain（x1.dimensions [0..8]） → 无需函数
# R11 (x1、x2、alpha、out数据类型在支持范围内)  条件因子: 无  → factor-domain → 无需函数
# R12 (x1、x2、alpha、out空指针校验161001)  条件因子: 无  → 运行时指针校验，无法因子化（见03 EX说明） → 无需函数
# R13 (x2列表长度与x1一致)  条件因子: 无  → @solves 等值复制 → solve_x2_length
# R14 (out列表长度与x1一致)  条件因子: 无  → @solves 等值复制 → solve_out_length
# R15 (alpha不支持空Tensor)  条件因子: 无  → factor-domain（alpha.shape 由 R9 枚举保证 numel=1；support_empty_tensor=false 触发引擎 L2 空 tensor 异常） → 无需函数
# ===== 追溯表结束 =====

# R8 映射表（来源: 01_parameter_description.md R8 原文）
ALPHA_DTYPE_MAP = {
    "float32": ["float32"],  # x1=FLOAT32 → 与 x1 保持一致
    "float16": ["float16"],  # x1=FLOAT16 → 与 x1 保持一致
    "int32": ["int32"],  # x1=INT32 → 与 x1 保持一致
    "bfloat16": ["float32"],  # x1=BFLOAT16 → 支持 FLOAT32
    "int16": ["int32"],  # x1=INT16 → 支持 INT32
    "int8": ["int32"],  # x1=INT8 → 支持 INT32
    "uint8": ["int32"],  # x1=UINT8 → 支持 INT32
}

# C10 子场景 ID（来源: 03_scenario_enumeration.md C10）
_C10_TAG = {
    "float32": "C10-S1",
    "float16": "C10-S2",
    "int32": "C10-S3",
    "bfloat16": "C10-S4",
    "int16": "C10-S5",
    "int8": "C10-S6",
    "uint8": "C10-S7",
}


@solves("x2.dtype", sources=["x1.dtype"])
def solve_x2_dtype(x1_dtype):
    """R3: x2 数据类型与 x1 一致（等值复制）。"""
    return x1_dtype


@solves("x2.shape_list", sources=["x1.shape_list"])
def solve_x2_shape_list(x1_shape_list):
    """R4: x2 的 shape 与 x1 逐元素一致（列表长度一致）。"""
    assert isinstance(x1_shape_list, list), "x1.shape_list 必须为列表"
    return [list(s) for s in x1_shape_list]


@solves("x2.length", sources=["x1.length"])
def solve_x2_length(x1_length):
    """R13: x2 列表长度与 x1 一致。"""
    return x1_length


@solves("out.dtype", sources=["x1.dtype"])
def solve_out_dtype(x1_dtype):
    """R6: out 数据类型与 x1 一致。"""
    return x1_dtype


@solves("out.shape_list", sources=["x1.shape_list"])
def solve_out_shape_list(x1_shape_list):
    """R7: out 的 shape 与 x1 逐元素一致。"""
    assert isinstance(x1_shape_list, list), "x1.shape_list 必须为列表"
    return [list(s) for s in x1_shape_list]


@solves("out.length", sources=["x1.length"])
def solve_out_length(x1_length):
    """R14: out 列表长度与 x1 一致。"""
    return x1_length


@solves("alpha.dtype", sources=["x1.dtype"])
def solve_alpha_dtype(x1_dtype):
    """R8: alpha 数据类型与 x1 对应（文档映射表；异常 dtype 兜底 float32）。"""
    cands = ALPHA_DTYPE_MAP.get(x1_dtype)
    if not cands:
        # EX 场景（x1.dtype 不在支持范围）兜底，保证用例可生成，违规由 validate 捕获
        return "float32"
    tag("scenario", _C10_TAG.get(x1_dtype, "C10-S0"))
    if len(cands) == 1:
        return cands[0]
    return Candidates(cands)


@solves("alpha.shape", sources=[])
def solve_alpha_shape():
    """R9: alpha 元素个数为 1（枚举 0/1/2/3 维单元素形态）。"""
    return Candidates([[], [1], [1, 1], [1, 1, 1]])


@solves("alpha.dimensions", sources=["alpha.shape"])
def solve_alpha_dimensions(alpha_shape):
    """R9 派生: alpha 维度数与 shape 一致。"""
    if alpha_shape is None:
        return NOT_APPLICABLE
    return len(alpha_shape)


# ===== validate_constraints（循环 dispatch，杜绝漏调）=====
def _numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def _validate_r1(case):
    """R1: x1 列表内所有 Tensor 数据类型保持一致。（dtype 为列表级单值因子，列表成员自动全同；检查 dtype 在支持域内）"""
    v = []
    d = case.get("x1.dtype")
    if d is not None and d not in (
        "float32",
        "float16",
        "bfloat16",
        "int32",
        "int16",
        "int8",
        "uint8",
    ):
        v.append("R1")
    return v


def _validate_r2(case):
    """R2: x2 列表内所有 Tensor 数据类型保持一致（x2.dtype 与 x1.dtype 等值）。"""
    v = []
    d1, d2 = case.get("x1.dtype"), case.get("x2.dtype")
    if d1 is not None and d2 is not None and d1 != d2:
        v.append("R2")
    return v


def _validate_r3(case):
    """R3: x2 数据类型、数据格式与 x1 一致。"""
    v = []
    d1, d2 = case.get("x1.dtype"), case.get("x2.dtype")
    if d1 is not None and d2 is not None and d1 != d2:
        v.append("R3")
    f1, f2 = case.get("x1.format"), case.get("x2.format")
    if f1 is not None and f2 is not None and f1 != f2:
        v.append("R3")
    return v


def _validate_r4(case):
    """R4: x2 的 shape 与 x1 一致（逐元素，列表长度一致）。"""
    v = []
    s1, s2 = case.get("x1.shape_list"), case.get("x2.shape_list")
    if (
        s1 is not None
        and s2 is not None
        and [list(x) for x in s1] != [list(x) for x in s2]
    ):
        v.append("R4")
    return v


def _validate_r5(case):
    """R5: out 列表内所有 Tensor 数据类型保持一致（out.dtype 与 x1.dtype 等值）。"""
    v = []
    d1, do = case.get("x1.dtype"), case.get("out.dtype")
    if d1 is not None and do is not None and d1 != do:
        v.append("R5")
    return v


def _validate_r6(case):
    """R6: out 数据类型、数据格式与 x1 一致。"""
    v = []
    d1, do = case.get("x1.dtype"), case.get("out.dtype")
    if d1 is not None and do is not None and d1 != do:
        v.append("R6")
    f1, fo = case.get("x1.format"), case.get("out.format")
    if f1 is not None and fo is not None and f1 != fo:
        v.append("R6")
    return v


def _validate_r7(case):
    """R7: out 的 shape 与 x1 一致（逐元素）。"""
    v = []
    s1, so = case.get("x1.shape_list"), case.get("out.shape_list")
    if (
        s1 is not None
        and so is not None
        and [list(x) for x in s1] != [list(x) for x in so]
    ):
        v.append("R7")
    return v


def _validate_r8(case):
    """R8: alpha 数据类型与 x1 数据类型对应（文档映射表）。"""
    v = []
    d1, da = case.get("x1.dtype"), case.get("alpha.dtype")
    if d1 is None or da is None:
        return v
    cands = ALPHA_DTYPE_MAP.get(d1)
    if cands is None:
        # x1.dtype 本身非法已由 R11 捕获
        return v
    if da not in cands:
        v.append("R8")
    if da not in ("float32", "float16", "int32"):
        v.append("R8")
    return v


def _validate_r9(case):
    """R9: alpha 元素个数为 1。"""
    v = []
    s = case.get("alpha.shape")
    if s is None:
        return v
    if not isinstance(s, (list, tuple)):
        v.append("R9")
        return v
    if _numel(s) != 1:
        v.append("R9")
    return v


def _validate_r10(case):
    """R10: x1、x2、out 中 Tensor 维度 0-8 维。"""
    v = []
    for p in ("x1", "x2", "out"):
        d = case.get(f"{p}.dimensions")
        if d is None:
            continue
        if not isinstance(d, int) or d < 0 or d > 8:
            v.append("R10")
            continue
        sl = case.get(f"{p}.shape_list")
        if isinstance(sl, (list, tuple)) and any(
            len(s) != d for s in sl if isinstance(s, (list, tuple))
        ):
            v.append("R10")
    # alpha 亦为 0-8 维 Tensor（文档"维度(shape) 0-8"）
    ad = case.get("alpha.dimensions")
    if ad is not None and (not isinstance(ad, int) or ad < 0 or ad > 8):
        v.append("R10")
    return v


def _validate_r11(case):
    """R11: x1、x2、alpha、out 数据类型在支持范围内。"""
    v = []
    domain = ("float32", "float16", "bfloat16", "int32", "int16", "int8", "uint8")
    for p in ("x1", "x2", "out"):
        d = case.get(f"{p}.dtype")
        if d is not None and d not in domain:
            v.append("R11")
    da = case.get("alpha.dtype")
    if da is not None and da not in ("float32", "float16", "int32"):
        v.append("R11")
    return v


def _validate_r12(case):
    """R12: 空指针校验（161001）——运行时指针行为，因子层无对应取值，恒通过。"""
    return []


def _validate_r13(case):
    """R13: x2 列表长度与 x1 一致。"""
    v = []
    l1, l2 = case.get("x1.length"), case.get("x2.length")
    if l1 is not None and l2 is not None and l1 != l2:
        v.append("R13")
    return v


def _validate_r14(case):
    """R14: out 列表长度与 x1 一致。"""
    v = []
    l1, lo = case.get("x1.length"), case.get("out.length")
    if l1 is not None and lo is not None and l1 != lo:
        v.append("R14")
    return v


def _validate_r15(case):
    """R15: alpha 不支持空 Tensor（元素个数为 0 即空，由 R9 numel 校验覆盖）。"""
    v = []
    s = case.get("alpha.shape")
    if isinstance(s, (list, tuple)) and _numel(s) == 0:
        v.append("R15")
    return v


def validate_constraints(case):
    violations = []
    for r in (
        "R1",
        "R2",
        "R3",
        "R4",
        "R5",
        "R6",
        "R7",
        "R8",
        "R9",
        "R10",
        "R11",
        "R12",
        "R13",
        "R14",
        "R15",
    ):
        violations.extend(globals()[f"_validate_{r.lower()}"](case))
    return violations
