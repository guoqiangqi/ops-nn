# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""ReverseSequence 约束模块（kernel 模式）

追溯表条件因子列从 01_parameter_description.md 原文复制。
"""

from solver import solves
from solver.tags import tag
import random

# ===== 约束追溯表 =====
# R1 (y.dtype与x一致) 条件因子: 无 → @solves → solve_y_dtype
# R2 (轴约束∈[0,rank)且≠) 条件因子: 无 → @solves → solve_seq_dim_value, solve_batch_dim_value
# R3 (seq_lengths长度=batch维长度) 条件因子: 无 → @solves → solve_x_shape, solve_seq_lengths_shape
# R4 (seq_lengths值域[0,seq维长度]) 条件因子: 无 → @solves → solve_seq_lengths_value_range
# R5 (y.shape=x.shape) 条件因子: 无 → @solves → solve_y_shape
# ===== 追溯表结束 =====


def _parse_range(vr):
    if isinstance(vr, list) and vr and isinstance(vr[0], list):
        return int(vr[0][0]), int(vr[0][1])
    return int(vr[0]), int(vr[1])


_MAX_TENSOR_ELEMS = 1 << 24


@solves("_rank.value", sources=["_rank.value_range"])
def solve_rank_value(rank_range):
    """x 维度数（2-8）"""
    lo, hi = _parse_range(rank_range)
    return random.randint(max(2, lo), max(2, hi))


@solves(
    "seq_dim.value",
    sources=[
        "_seq_mode.value",
        "_seq_hi.value_range",
        "_rank.value",
        "_batch_mode.value",
    ],
)
def solve_seq_dim_value(seq_mode, seq_hi_range, rank, batch_mode):
    """R2: seq_dim ∈ [0, rank)；_seq_mode=0 时取 0（首轴）"""
    if seq_mode == 0:
        value = 0
    else:
        lo, hi = _parse_range(seq_hi_range)
        hi = min(hi, rank - 1)
        value = random.randint(max(1, lo), max(1, hi))
    if value == 0:
        tag("_tag_axis_scenario", "C2-S2")
    elif value >= 3:
        tag("_tag_axis_scenario", "C2-S4")
    else:
        tag("_tag_axis_scenario", "C2-S1")
    return value


@solves(
    "batch_dim.value",
    sources=[
        "_batch_mode.value",
        "_batch_hi.value_range",
        "_rank.value",
        "seq_dim.value",
    ],
)
def solve_batch_dim_value(batch_mode, batch_hi_range, rank, seq_dim):
    """R2: batch_dim ∈ [0, rank) 且 ≠ seq_dim；_batch_mode=0 时取默认 0（若与 seq_dim 冲突则取 1）"""
    if batch_mode == 0:
        value = 0 if seq_dim != 0 else 1
    else:
        lo, hi = _parse_range(batch_hi_range)
        hi = min(hi, rank - 1)
        cands = [v for v in range(max(1, lo), max(1, hi) + 1) if v != seq_dim]
        value = random.choice(cands) if cands else (0 if seq_dim != 0 else 1)
    if abs(value - seq_dim) == 1:
        tag(
            "_tag_axis_scenario",
            "C2-S1" if value < seq_dim or seq_dim == 0 else "C2-S1",
        )
    elif value >= 2 and seq_dim >= 2:
        tag("_tag_axis_scenario", "C2-S4")
    else:
        tag("_tag_axis_scenario", "C2-S3")
    return value


@solves(
    "x.shape",
    sources=["_rank.value", "_batch_len.value", "seq_dim.value", "batch_dim.value"],
)
def solve_x_shape(rank, batch_len, seq_dim, batch_dim):
    """R3: x 形状，batch 维 = batch_len，其余维 1~32，总元素数 ≤ 2^24"""
    shape = [random.randint(1, 32) for _ in range(rank)]
    shape[batch_dim] = int(batch_len)
    p = 1
    for d in shape:
        p *= d
    while p > _MAX_TENSOR_ELEMS:
        i = random.randrange(rank)
        if i != batch_dim and shape[i] > 1:
            shape[i] = max(1, shape[i] // 2)
            p = 1
            for d in shape:
                p *= d
    return shape


@solves("seq_lengths.shape", sources=["_batch_len.value", "_et_mode.value"])
def solve_seq_lengths_shape(batch_len, et_mode):
    """R3: seq_lengths 长度 = batch 维长度（EX 异常模式 9 下 +1 制造不匹配）"""
    if et_mode == 9:
        return [int(batch_len) + 1]
    return [int(batch_len)]


@solves(
    "seq_lengths.value_range", sources=["x.shape", "seq_dim.value", "_et_mode.value"]
)
def solve_seq_lengths_value_range(x_shape, seq_dim, et_mode):
    """R4: seq_lengths 数据值域 = [0, seq维长度]（EX 异常模式 8 下 = [d+1, d+1] 越界）"""
    if not isinstance(x_shape, list) or not x_shape:
        return [0, 0]
    d = x_shape[seq_dim]
    if et_mode == 8:
        return [d + 1, d + 1]
    return [0, d]


@solves("y.shape", sources=["x.shape"])
def solve_y_shape(x_shape):
    """R5: y.shape = x.shape"""
    return list(x_shape)


@solves("y.dtype", sources=["x.dtype"])
def solve_y_dtype(x_dtype):
    """R1: y.dtype 与 x.dtype 一致"""
    return x_dtype


# ===== validate_constraints（循环 dispatch，杜绝漏调）=====
def validate_constraints(case):
    violations = []
    for r in ("R1", "R2", "R3", "R4", "R5"):
        violations.extend(globals()[f"_validate_{r.lower()}"](case))
    return violations


def _validate_r1(case):
    """R1: y.dtype 与 x.dtype 一致"""
    violations = []
    x_dtype = case.get("x.dtype")
    y_dtype = case.get("y.dtype")
    if x_dtype is not None and y_dtype is not None and x_dtype != y_dtype:
        violations.append("R1_dtype_mismatch")
    return violations


def _validate_r2(case):
    """R2: rank ∈ [2,8]；seq_dim/batch_dim ∈ [0, rank) 且 ≠"""
    violations = []
    x_shape = case.get("x.shape")
    seq_dim = case.get("seq_dim.value")
    batch_dim = case.get("batch_dim.value")
    if not isinstance(x_shape, list) or not x_shape:
        return violations
    rank = len(x_shape)
    if not (2 <= rank <= 8):
        violations.append("R2_rank_out_of_range")
        return violations
    if seq_dim is None or batch_dim is None:
        return violations
    if not (0 <= seq_dim < rank) or not (0 <= batch_dim < rank):
        violations.append("R2_axis_out_of_range")
    elif seq_dim == batch_dim:
        violations.append("R2_axis_equal")
    return violations


def _validate_r3(case):
    """R3: seq_lengths 长度 = x.shape[batch_dim]"""
    violations = []
    x_shape = case.get("x.shape")
    sl_shape = case.get("seq_lengths.shape")
    batch_dim = case.get("batch_dim.value")
    if (
        not isinstance(x_shape, list)
        or not isinstance(sl_shape, list)
        or batch_dim is None
    ):
        return violations
    if not (len(sl_shape) == 1 and sl_shape[0] == x_shape[batch_dim]):
        violations.append("R3_length_mismatch")
    return violations


def _validate_r4(case):
    """R4: seq_lengths 数据值域 ∈ [0, x.shape[seq_dim]]"""
    violations = []
    x_shape = case.get("x.shape")
    seq_dim = case.get("seq_dim.value")
    vr = case.get("seq_lengths.value_range")
    if (
        not isinstance(x_shape, list)
        or seq_dim is None
        or not isinstance(vr, list)
        or len(vr) != 2
    ):
        return violations
    lo, hi = vr[0], vr[1]
    if lo != 0 or hi > x_shape[seq_dim]:
        violations.append("R4_value_out_of_range")
    return violations


def _validate_r5(case):
    """R5: y.shape = x.shape"""
    violations = []
    x_shape = case.get("x.shape")
    y_shape = case.get("y.shape")
    if isinstance(x_shape, list) and isinstance(y_shape, list):
        if x_shape != y_shape:
            violations.append("R5_shape_mismatch")
    return violations
