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
"""aclnnNonzeroV2 约束实现（V2 接口，转置布局）。

来源: 01_parameter_description.md（docs/aclnnNonzeroV2.md + op_api/aclnn_nonzero_v2.cpp 交叉验证）
"""

from solver import solves

try:
    from solver.tags import tag
except Exception:  # 兼容无 tags 模块环境

    def tag(name, value):
        return None

# ===== 约束追溯表 =====
# R1 (out.dtype 必须为 INT64)  条件因子: 无  → factor-domain（out.dtype 域仅含 int64）→ 02_test_factors.yaml
# R2 (self.dimensions ∈ [0,8])  条件因子: 无  → factor-domain（dimensions 域 [0..8]）→ 02_test_factors.yaml
# R3 (out.dimensions 语义为 2, 代码上界 8)  条件因子: 无  → factor-domain（out.dimensions=[2]）→ 02_test_factors.yaml
# R4 (out.shape = [D, numel(self)])  条件因子: 无  → @solves solve_out_shape [模式3: shape 计算]
# R5 (数值语义: 0/±0 判零, 非零/inf/nan 判非零)  条件因子: 无  → DEFAULT_VALUE_RANGES 数据分布场景（无参数间组合约束, 无需约束函数）→ 03 场景枚举 C2
# R6 (A2/A3/910/310p 输入单维 ≤ INT32_MAX)  条件因子: 无  → 产品隔离原则, 950 不生效（03 BD-S6 设计说明）
# R7 (输出实测 ≤ 2GB / Device 内存)  条件因子: 无  → 03 BD-S6/EX-S7 设计说明（无法因子层校验）
# ===== 追溯表结束 =====


@solves("out.shape", sources=["self.shape"])
def solve_out_shape(self_shape):
    """R4: out 常规按最大输出申请——shape=[D, numel(self)]（转置布局）。

    执行后实际 view shape 为 [D, N]（N 为实际非零元素个数, 动态）。
    """
    shape = list(self_shape) if self_shape is not None else []
    numel = 1
    for d in shape:
        numel *= int(d)
    return [len(shape), numel]


# ===== validate_constraints（循环 dispatch，杜绝漏调）=====
def _validate_r1(case):
    """R1: out.dtype 必须为 INT64。"""
    if case.get("out.dtype") != "int64":
        return ["R1"]
    return []


def _validate_r2(case):
    """R2: self.dimensions ∈ [0, 8] 且与 self.shape 一致。"""
    dims = case.get("self.dimensions")
    shape = case.get("self.shape")
    if not isinstance(dims, int) or not (0 <= dims <= 8):
        return ["R2"]
    if shape is not None and len(list(shape)) != dims:
        return ["R2"]
    return []


def _validate_r3(case):
    """R3: out.dimensions 语义为 2 且与 out.shape 一致。"""
    dims = case.get("out.dimensions")
    shape = case.get("out.shape")
    if dims != 2:
        return ["R3"]
    if shape is not None and len(list(shape)) != 2:
        return ["R3"]
    return []


def _validate_r4(case):
    """R4: out.shape = [D, numel(self)]。"""
    self_shape = case.get("self.shape")
    out_shape = case.get("out.shape")
    if self_shape is None or out_shape is None:
        return []
    numel = 1
    for d in list(self_shape):
        numel *= int(d)
    expected = [len(list(self_shape)), numel]
    if [int(v) for v in list(out_shape)] != expected:
        return ["R4"]
    return []


def validate_constraints(case):
    """反向安全网：逐条校验 R1~R4。

    # R5 数值语义（0/±0 判零, 非零/inf/nan 判非零）无参数间组合约束,
    #    由 DEFAULT_VALUE_RANGES 数据分布场景覆盖（03 场景枚举 C2）, 不做反向校验。
    # R6 产品条件约束（A2/A3/910/310p 输入单维 ≤ INT32_MAX）按产品隔离原则对目标产品 950 不生效,
    #    03 BD-S6 仅设计说明, 不做反向校验。
    # R7 输出容量约束（实测 ≤ 2GB / Device 内存）无法在因子层反向校验,
    #    03 BD-S6/EX-S7 仅设计说明, 不做反向校验。
    """
    violations = []
    for r in ("R1", "R2", "R3", "R4"):
        violations.extend(globals()[f"_validate_{r.lower()}"](case))
    return violations
