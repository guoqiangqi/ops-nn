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
"""NonZero 约束实现（kernel / REG_OP 模式）。

来源: 01_parameter_description.md（op_graph/non_zero_proto.h + op_host/non_zero_def.cpp + README.md）
"""

from solver import solves

try:
    from solver.tags import tag
except Exception:  # 兼容无 tags 模块环境

    def tag(name, value):
        return None

# ===== 约束追溯表 =====
# R1 (y.dtype ∈ {INT64, INT32})  条件因子: 无  → factor-domain（y.dtype 域 int64/int32）→ 02_test_factors.yaml
# R2 (x.dimensions ∈ [0,8])  条件因子: 无  → factor-domain（dimensions 域 [0..8]）→ 02_test_factors.yaml
# R3 (y.dimensions = 2)  条件因子: 无  → factor-domain（y.dimensions=[2]）→ 02_test_factors.yaml
# R4 (y.shape 依 transpose: false→[numel,D], true→[D,numel])  条件因子: transpose  → @solves solve_y_shape [模式3: shape 计算 + 条件分支]
# R5 (数值语义: 0/±0 判零, 非零/inf/nan 判非零)  条件因子: 无  → DEFAULT_VALUE_RANGES 数据分布场景（无参数间组合约束, 无需约束函数）→ 03 场景枚举 C2
# R6 (transpose 两分支均覆盖)  条件因子: 无  → factor-domain（transpose.value [true,false]）→ 02_test_factors.yaml
# R7 (tiling 分支覆盖: 小/大 mask × full load × dim1-8)  条件因子: 无  → 03 场景枚举 C3（shape 分层设计, 非因子组合约束）
# R8 (非 950 产品输入单维 ≤ INT32_MAX)  条件因子: 无  → 产品隔离原则, 950 不生效（03 BD-S8 设计说明）
# R9 (输出实测 ≤ 2GB / workspace 关注 Device 内存)  条件因子: 无  → 03 BD-S8 设计说明（无法因子层校验）
# ===== 追溯表结束 =====


@solves("y.shape", sources=["x.shape", "transpose.value"])
def solve_y_shape(x_shape, transpose_value):
    """R4: y 常规按最大输出申请——transpose=false → [numel, D]；true → [D, numel]。

    执行后实际 view shape 为 [N, D] / [D, N]（N 为实际非零元素个数, 动态）。
    """
    shape = list(x_shape) if x_shape is not None else []
    numel = 1
    for d in shape:
        numel *= int(d)
    dim = len(shape)
    if bool(transpose_value):
        return [dim, numel]
    return [numel, dim]


# ===== validate_constraints（循环 dispatch，杜绝漏调）=====
def _validate_r1(case):
    """R1: y.dtype ∈ {INT64, INT32}。"""
    if case.get("y.dtype") not in ("int64", "int32"):
        return ["R1"]
    return []


def _validate_r2(case):
    """R2: x.dimensions ∈ [0, 8] 且与 x.shape 一致。"""
    dims = case.get("x.dimensions")
    shape = case.get("x.shape")
    if not isinstance(dims, int) or not (0 <= dims <= 8):
        return ["R2"]
    if shape is not None and len(list(shape)) != dims:
        return ["R2"]
    return []


def _validate_r3(case):
    """R3: y.dimensions = 2 且与 y.shape 一致。"""
    dims = case.get("y.dimensions")
    shape = case.get("y.shape")
    if dims != 2:
        return ["R3"]
    if shape is not None and len(list(shape)) != 2:
        return ["R3"]
    return []


def _validate_r4(case):
    """R4: y.shape 依 transpose 计算。"""
    x_shape = case.get("x.shape")
    y_shape = case.get("y.shape")
    transpose_value = case.get("transpose.value")
    if x_shape is None or y_shape is None:
        return []
    numel = 1
    for d in list(x_shape):
        numel *= int(d)
    dim = len(list(x_shape))
    expected = [dim, numel] if bool(transpose_value) else [numel, dim]
    if [int(v) for v in list(y_shape)] != expected:
        return ["R4"]
    return []


def validate_constraints(case):
    """反向安全网：逐条校验 R1~R4。

    # R5 数值语义（0/±0 判零, 非零/inf/nan 判非零）无参数间组合约束,
    #    由 DEFAULT_VALUE_RANGES 数据分布场景覆盖（03 场景枚举 C2）, 不做反向校验。
    # R6 transpose 两分支由 factor-domain 覆盖（02 transpose.value [true,false]）。
    # R7 tiling 分支覆盖为 shape 分层设计目标（03 场景枚举 C3）, 非因子组合约束, 不做反向校验。
    # R8 产品条件约束（非 950 产品输入单维 ≤ INT32_MAX）按产品隔离原则对目标产品 950 不生效,
    #    03 BD-S8 仅设计说明, 不做反向校验。
    # R9 输出容量约束（实测 ≤ 2GB / workspace）无法在因子层反向校验, 03 BD-S8 仅设计说明。
    """
    violations = []
    for r in ("R1", "R2", "R3", "R4"):
        violations.extend(globals()[f"_validate_{r.lower()}"](case))
    return violations
