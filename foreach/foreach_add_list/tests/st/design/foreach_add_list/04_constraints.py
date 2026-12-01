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
"""foreach_add_list 约束模块（kernel/REG_OP：TensorList 逐元素一致 + def.cpp 950 段 alpha 配对）"""

from solver import solves, Candidates, NOT_APPLICABLE
from solver.tags import tag

# ===== 约束追溯表 =====
# R1 (x1列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain（x1.dtype 单值因子） → 无需函数
# R2 (x2列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain（x2.dtype 由 @solves 单值推导） → 无需函数
# R3 (x2数据类型、数据格式与x1一致)  条件因子: 无  → @solves 等值复制 → solve_x2_dtype
# R4 (x2的shape与x1一致，逐元素)  条件因子: 无  → @solves 等值复制 → solve_x2_shape_list
# R5 (y列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain → 无需函数
# R6 (y数据类型、数据格式与x1一致)  条件因子: 无  → @solves 等值复制 → solve_y_dtype
# R7 (y的shape与x1一致，逐元素)  条件因子: 无  → @solves 等值复制 → solve_y_shape_list
# R8 (alpha数据类型与x1配对，def.cpp 950段)  条件因子: x1.dtype  → @solves [配对表+F16双候选] → solve_alpha_dtype
# R9 (alpha元素个数为1)  条件因子: 无  → @solves [Candidates 枚举] → solve_alpha_shape
# R10 (x1、x2、y中Tensor维度0-8维)  条件因子: 无  → factor-domain → 无需函数
# R11 (x1、x2、alpha、y数据类型在支持范围内)  条件因子: 无  → factor-domain → 无需函数
# R12 (x2列表长度与x1一致)  条件因子: 无  → @solves 等值复制 → solve_x2_length
# R13 (y列表长度与x1一致)  条件因子: 无  → @solves 等值复制 → solve_y_length
# ===== 追溯表结束 =====

# R8 配对表（来源: def.cpp 950 段 tensor_dtype_list_ascend950 × scalar_tensor_dtype_list_ascend950 逐位配对）
# {F16→F16, F16→F32(RegBase特例), F32→F32, I32→I32, BF16→F32, I16→I32, I8→I32, U8→I32}
ALPHA_DTYPE_MAP = {
    "float16": ["float16", "float32"],  # F16 x1 → F16/F32 alpha（RegBase 特例）
    "float32": ["float32"],
    "int32": ["int32"],
    "bfloat16": ["float32"],
    "int16": ["int32"],
    "int8": ["int32"],
    "uint8": ["int32"],
}

# C10 子场景 ID（来源: 03_scenario_enumeration.md C10）
_C10_TAG = {
    "float16": "C10-S1",
    "float32": "C10-S2",
    "int32": "C10-S3",
    "bfloat16": "C10-S4",
    "int16": "C10-S5",
    "int8": "C10-S6",
    "uint8": "C10-S7",
}

_X_DTYPE_DOMAIN = ("float16", "float32", "int32", "bfloat16", "int16", "int8", "uint8")
_ALPHA_DTYPE_DOMAIN = ("float16", "float32", "int32")


@solves("x2.dtype", sources=["x1.dtype"])
def solve_x2_dtype(x1_dtype):
    """R3: x2 数据类型与 x1 一致。"""
    return x1_dtype


@solves("x2.shape_list", sources=["x1.shape_list"])
def solve_x2_shape_list(x1_shape_list):
    """R4: x2 的 shape 与 x1 逐元素一致。"""
    assert isinstance(x1_shape_list, list), "x1.shape_list 必须为列表"
    return [list(s) for s in x1_shape_list]


@solves("x2.length", sources=["x1.length"])
def solve_x2_length(x1_length):
    """R12: x2 列表长度与 x1 一致。"""
    return x1_length


@solves("y.dtype", sources=["x1.dtype"])
def solve_y_dtype(x1_dtype):
    """R6: y 数据类型与 x1 一致。"""
    return x1_dtype


@solves("y.shape_list", sources=["x1.shape_list"])
def solve_y_shape_list(x1_shape_list):
    """R7: y 的 shape 与 x1 逐元素一致。"""
    assert isinstance(x1_shape_list, list), "x1.shape_list 必须为列表"
    return [list(s) for s in x1_shape_list]


@solves("y.length", sources=["x1.length"])
def solve_y_length(x1_length):
    """R13: y 列表长度与 x1 一致。"""
    return x1_length


@solves("alpha.dtype", sources=["x1.dtype"])
def solve_alpha_dtype(x1_dtype):
    """R8: alpha dtype 与 x1 按 def.cpp 950 段配对（F16 双候选）。"""
    cands = ALPHA_DTYPE_MAP.get(x1_dtype)
    if not cands:
        # EX 场景（x1.dtype 不在支持范围）兜底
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
    """R1: x1 列表内所有 Tensor 数据类型保持一致。"""
    v = []
    d = case.get("x1.dtype")
    if d is not None and d not in _X_DTYPE_DOMAIN:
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
    """R5: y 列表内所有 Tensor 数据类型保持一致（y.dtype 与 x1.dtype 等值）。"""
    v = []
    d1, dy = case.get("x1.dtype"), case.get("y.dtype")
    if d1 is not None and dy is not None and d1 != dy:
        v.append("R5")
    return v


def _validate_r6(case):
    """R6: y 数据类型、数据格式与 x1 一致。"""
    v = []
    d1, dy = case.get("x1.dtype"), case.get("y.dtype")
    if d1 is not None and dy is not None and d1 != dy:
        v.append("R6")
    f1, fy = case.get("x1.format"), case.get("y.format")
    if f1 is not None and fy is not None and f1 != fy:
        v.append("R6")
    return v


def _validate_r7(case):
    """R7: y 的 shape 与 x1 一致（逐元素）。"""
    v = []
    s1, sy = case.get("x1.shape_list"), case.get("y.shape_list")
    if (
        s1 is not None
        and sy is not None
        and [list(x) for x in s1] != [list(x) for x in sy]
    ):
        v.append("R7")
    return v


def _validate_r8(case):
    """R8: alpha 数据类型与 x1 配对（def.cpp 950 段）。"""
    v = []
    d1, da = case.get("x1.dtype"), case.get("alpha.dtype")
    if d1 is None or da is None:
        return v
    cands = ALPHA_DTYPE_MAP.get(d1)
    if cands is None:
        return v
    if da not in cands:
        v.append("R8")
    if da not in _ALPHA_DTYPE_DOMAIN:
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
    """R10: x1、x2、y 中 Tensor 维度 0-8 维。"""
    v = []
    for p in ("x1", "x2", "y"):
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
    ad = case.get("alpha.dimensions")
    if ad is not None and (not isinstance(ad, int) or ad < 0 or ad > 8):
        v.append("R10")
    return v


def _validate_r11(case):
    """R11: x1、x2、alpha、y 数据类型在支持范围内。"""
    v = []
    for p in ("x1", "x2", "y"):
        d = case.get(f"{p}.dtype")
        if d is not None and d not in _X_DTYPE_DOMAIN:
            v.append("R11")
    da = case.get("alpha.dtype")
    if da is not None and da not in _ALPHA_DTYPE_DOMAIN:
        v.append("R11")
    return v


def _validate_r12(case):
    """R12: x2 列表长度与 x1 一致。"""
    v = []
    l1, l2 = case.get("x1.length"), case.get("x2.length")
    if l1 is not None and l2 is not None and l1 != l2:
        v.append("R12")
    return v


def _validate_r13(case):
    """R13: y 列表长度与 x1 一致。"""
    v = []
    l1, ly = case.get("x1.length"), case.get("y.length")
    if l1 is not None and ly is not None and l1 != ly:
        v.append("R13")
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
    ):
        violations.extend(globals()[f"_validate_{r.lower()}"](case))
    return violations
