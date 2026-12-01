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
"""aclnnForeachAddListV2 约束模块（TensorList 逐元素一致 + aclScalar alpha dtype 映射，950 段）"""

from solver import solves, Candidates
from solver.tags import tag

# ===== 约束追溯表 =====
# R1 (x1列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain（x1.dtype 单值因子，列表成员自动全同） → 无需函数
# R2 (x2列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain（x2.dtype 由 @solves 单值推导） → 无需函数
# R3 (x2数据类型、数据格式与x1一致)  条件因子: 无  → @solves 等值复制 → solve_x2_dtype
# R4 (x2的shape与x1一致，逐元素)  条件因子: 无  → @solves 等值复制 → solve_x2_shape_list
# R5 (out列表内所有Tensor数据类型一致)  条件因子: 无  → factor-domain → 无需函数
# R6 (out数据类型、数据格式与x1一致)  条件因子: 无  → @solves 等值复制 → solve_out_dtype
# R7 (out的shape与x1一致，逐元素)  条件因子: 无  → @solves 等值复制 → solve_out_shape_list
# R8 (alpha数据类型与x1数据类型对应，950段)  条件因子: x1.dtype  → @solves [映射表+Candidates] → solve_alpha_dtype
# R9 (x1/x2/out列表个数上限256)  条件因子: 无  → factor-domain（length_ranges [[1,256]]） → 无需函数
# R10 (x1、x2、out中Tensor维度0-8维)  条件因子: 无  → factor-domain（x1.dimensions [0..8]） → 无需函数
# R11 (x1、x2、alpha、out数据类型在支持范围内)  条件因子: 无  → factor-domain → 无需函数
# R12 (x1、x2、alpha、out空指针校验161001)  条件因子: 无  → 运行时指针校验，无法因子化（见03 EX说明） → 无需函数
# R13 (x2列表长度与x1一致)  条件因子: 无  → @solves 等值复制 → solve_x2_length
# R14 (out列表长度与x1一致)  条件因子: 无  → @solves 等值复制 → solve_out_length
# ===== 追溯表结束 =====

# R8 映射表（来源: 01_parameter_description.md R8，950 系列产品段）
ALPHA_DTYPE_MAP = {
    "float32": ["float32", "float64"],  # x1=FLOAT32 → 支持 FLOAT32、DOUBLE
    "bfloat16": ["float32", "float64"],  # x1=BFLOAT16 → 支持 FLOAT32、DOUBLE
    "float16": [
        "float16",
        "float32",
        "float64",
    ],  # x1=FLOAT16 → 支持 FLOAT16、FLOAT32、DOUBLE（950 段）
    "int32": ["int32", "int64"],  # x1=INT32 → 支持 INT32、INT64
    "int16": ["int32", "int64"],  # x1=INT16 → 支持 INT32、INT64
    "int8": ["int32", "int64"],  # x1=INT8 → 支持 INT32、INT64
    "uint8": ["int32", "int64"],  # x1=UINT8 → 支持 INT32、INT64
}

# C10 子场景 ID（来源: 03_scenario_enumeration.md C10）
_C10_TAG = {
    "float32": "C10-S1",
    "bfloat16": "C10-S2",
    "float16": "C10-S3",
    "int32": "C10-S4",
    "int16": "C10-S5",
    "int8": "C10-S6",
    "uint8": "C10-S7",
}

# R11 支持域
_X_DTYPE_DOMAIN = ("float32", "float16", "bfloat16", "int32", "int16", "int8", "uint8")
_ALPHA_DTYPE_DOMAIN = ("float32", "float16", "int32", "float64", "int64")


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
    """R8: alpha(aclScalar) 数据类型与 x1 对应（950 段映射表，多候选）。"""
    cands = ALPHA_DTYPE_MAP.get(x1_dtype)
    if not cands:
        # EX 场景（x1.dtype 不在支持范围）兜底，保证用例可生成，违规由 validate 捕获
        return "float32"
    tag("scenario", _C10_TAG.get(x1_dtype, "C10-S0"))
    if len(cands) == 1:
        return cands[0]
    return Candidates(cands)


# ===== validate_constraints（循环 dispatch，杜绝漏调）=====
def _validate_r1(case):
    """R1: x1 列表内所有 Tensor 数据类型保持一致。（dtype 为列表级单值因子；检查 dtype 在支持域内）"""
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
    """R8: alpha 数据类型与 x1 数据类型对应（950 段映射表）。"""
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
    return v


def _validate_r9(case):
    """R9: x1、x2、out 支持包含的最大 Tensor 个数均为 256（length ∈ [1,256]）。"""
    v = []
    for p in ("x1", "x2", "out"):
        length_val = case.get(f"{p}.length")
        if length_val is None:
            continue
        if not isinstance(length_val, int) or length_val < 1 or length_val > 256:
            v.append("R9")
            continue
        sl = case.get(f"{p}.shape_list")
        if isinstance(sl, (list, tuple)) and len(sl) != length_val:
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
    return v


def _validate_r11(case):
    """R11: x1、x2、alpha、out 数据类型在支持范围内。"""
    v = []
    for p in ("x1", "x2", "out"):
        d = case.get(f"{p}.dtype")
        if d is not None and d not in _X_DTYPE_DOMAIN:
            v.append("R11")
    da = case.get("alpha.dtype")
    if da is not None and da not in _ALPHA_DTYPE_DOMAIN:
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
    ):
        violations.extend(globals()[f"_validate_{r.lower()}"](case))
    return violations
