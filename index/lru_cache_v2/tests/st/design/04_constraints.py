# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""lru_cache_v2 约束模块（步骤 3 产出）。

来源: tests/st/design/01_parameter_description.md（R1~R12 为不可变规范）
"""

import random

from solver import solves
from solver.tags import tag

# ===== 约束追溯表 =====
# R1 (tag 长度为 64 的正整数倍)  条件因子: 无 → @solves → solve_tag_shape
# R2 (set_num 为 2 的幂)  条件因子: 无 → @solves → solve_set_num_value
# R3 (cache 长度 = tag_num × embedding_dim)  条件因子: 无 → @solves → solve_cache_shape
# R4 (data 2 维且 embedding_dim ≥ 1)  条件因子: 无 → @solves → solve_data_shape
# R5 (pre_route_count 为 2 的幂且 ≥ 1)  条件因子: 无 → @solves → solve_pre_route_count_value
# R6 (index_list 值域 [0, N))  条件因子: 无 → @solves → solve_index_list_value_range_int32 / solve_index_list_value_range_int64
# R7 (tag 值域 [0, N))  条件因子: 无 → @solves → solve_tag_value_range_int32 / solve_tag_value_range_int64
# R8 (index/tag/is_last_call 整型宽度一致)  条件因子: 无 → @solves → solve_tag_dtype / solve_is_last_call_dtype
# R9 (data 与 cache 浮点 dtype 一致)  条件因子: 无 → @solves → solve_cache_dtype
# R10 (输出 shape/dtype 公式)  条件因子: 无 → @solves → solve_index_offset_list_shape / solve_not_in_cache_index_list_shape / solve_index_offset_list_dtype / solve_not_in_cache_index_list_dtype / solve_not_in_cache_number_dtype
# R12 (int32 路径偏移范围 (tag_num − 1) × embedding_dim ≤ 2³¹ − 1)  条件因子: index_list.dtype → @solves → solve_index_offset_list_value_range_int32
# R11 (is_last_call 三场景)  条件因子: 无 → @solves [场景分支: S1 增量=0 / S2 收尾=1 / S3 其他值=2 按增量] → solve_is_last_call_value_range_int32 / solve_is_last_call_value_range_int64
# ===== 追溯表结束 =====

_POWERS_OF_TWO = [1, 2, 4, 8, 16, 32, 64]


def _norm_segments(value_range):
    """兼容 [[lo,hi]]、[lo,hi] 与多段 [[lo,hi],...] 三种传入形态。"""
    if not isinstance(value_range, (list, tuple)):
        return []
    if value_range and all(isinstance(x, (list, tuple)) for x in value_range):
        return [list(x) for x in value_range]
    if len(value_range) >= 2:
        return [list(value_range[:2])]
    return []


# R2: set_num 从值域采样 2 的幂（域值溯源: _set_num.value_range）
@solves("_set_num.value", sources=["_set_num.value_range"])
def solve_set_num_value(value_range):
    segments = _norm_segments(value_range)
    assert segments, f"invalid value_range: {value_range!r}"
    lo, hi = segments[0]
    candidates = [v for v in _POWERS_OF_TWO if lo <= v <= hi]
    assert candidates, f"no power of two in [{lo}, {hi}]"
    set_num = random.choice(candidates)
    assert 1 <= set_num <= 64 and (set_num & (set_num - 1)) == 0
    return set_num


# R1: tag_num = 64 × set_num
@solves("tag.shape", sources=["_set_num.value"])
def solve_tag_shape(set_num_value):
    tag_num = 64 * set_num_value
    assert tag_num > 0 and tag_num % 64 == 0
    return [tag_num]


# R4: data = [N, embedding_dim]
@solves("data.shape", sources=["_rows.value", "_emb.value"])
def solve_data_shape(rows_value, emb_value):
    assert rows_value >= 1 and emb_value >= 1
    return [rows_value, emb_value]


# R3: cache 长度 = tag_num × embedding_dim
@solves("cache.shape", sources=["tag.shape", "data.shape"])
def solve_cache_shape(tag_shape, data_shape):
    tag_num = tag_shape[0]
    emb = data_shape[-1]
    cache_len = tag_num * emb
    assert cache_len == tag_num * emb and cache_len >= 64
    return [cache_len]


# R5: pre_route_count 从值域采样 2 的幂（域值溯源: pre_route_count.value_range_int64）
@solves("pre_route_count.value", sources=["pre_route_count.value_range_int64"])
def solve_pre_route_count_value(value_range):
    segments = _norm_segments(value_range)
    assert segments, f"invalid value_range: {value_range!r}"
    lo, hi = segments[0]
    candidates = [v for v in _POWERS_OF_TWO if lo <= v <= hi]
    assert candidates, f"no power of two in [{lo}, {hi}]"
    value = random.choice(candidates)
    assert value >= 1 and (value & (value - 1)) == 0
    return value


# R6: index_list 值域 [0, N)
@solves("index_list.value_range_int32", sources=["data.shape"])
def solve_index_list_value_range_int32(data_shape):
    rows = data_shape[0]
    assert rows >= 1
    return [[0, rows - 1]]


@solves("index_list.value_range_int64", sources=["data.shape"])
def solve_index_list_value_range_int64(data_shape):
    rows = data_shape[0]
    assert rows >= 1
    return [[0, rows - 1]]


# R7: tag 值域 [0, N)
@solves("tag.value_range_int32", sources=["data.shape"])
def solve_tag_value_range_int32(data_shape):
    rows = data_shape[0]
    assert rows >= 1
    return [[0, rows - 1]]


@solves("tag.value_range_int64", sources=["data.shape"])
def solve_tag_value_range_int64(data_shape):
    rows = data_shape[0]
    assert rows >= 1
    return [[0, rows - 1]]


# R8: 整型宽度一致
@solves("tag.dtype", sources=["index_list.dtype"])
def solve_tag_dtype(index_list_dtype):
    return index_list_dtype


@solves("is_last_call.dtype", sources=["index_list.dtype"])
def solve_is_last_call_dtype(index_list_dtype):
    return index_list_dtype


# R9: data 与 cache 浮点 dtype 一致
@solves("cache.dtype", sources=["data.dtype"])
def solve_cache_dtype(data_dtype):
    return data_dtype


# R10: 输出 shape/dtype 公式
@solves("index_offset_list.shape", sources=["index_list.shape"])
def solve_index_offset_list_shape(index_list_shape):
    return list(index_list_shape)


@solves("not_in_cache_index_list.shape", sources=["index_list.shape"])
def solve_not_in_cache_index_list_shape(index_list_shape):
    return list(index_list_shape)


@solves("index_offset_list.dtype", sources=["index_list.dtype"])
def solve_index_offset_list_dtype(index_list_dtype):
    return index_list_dtype


@solves("not_in_cache_index_list.dtype", sources=["index_list.dtype"])
def solve_not_in_cache_index_list_dtype(index_list_dtype):
    return index_list_dtype


# R12: int32 路径下 index_offset_list 的元素偏移 (tag_num − 1) × embedding_dim 不得超过 INT32_MAX
#      （tiling 同样拒绝；当前测试因子上界 4095 × 256 远未触及，此断言防止值域扩大后生成非法用例）
@solves(
    "index_offset_list.value_range_int32",
    sources=["index_list.dtype", "tag.shape", "data.shape"],
)
def solve_index_offset_list_value_range_int32(index_list_dtype, tag_shape, data_shape):
    assert index_list_dtype in ("int32", "int64")
    max_offset = (tag_shape[0] - 1) * data_shape[-1]
    if index_list_dtype == "int32":
        assert max_offset <= 2**31 - 1, (
            f"(tag_num - 1) * embedding_dim = {max_offset} exceeds INT32_MAX on the int32 path"
        )
    return [[-1, max_offset]]


@solves("not_in_cache_number.dtype", sources=["index_list.dtype"])
def solve_not_in_cache_number_dtype(index_list_dtype):
    return index_list_dtype


# R11: is_last_call 三场景（控制类型 C；与 TBE 一致：仅 is_last_call == 1 收尾，
#      0 以及其他任何值都按增量处理。S3 用 2 作"非 0 非 1"的代表值，守住 == 1 这条边界）
LAST_CALL_SCENARIOS = (
    (0, "C11-S1-incremental", [[0, 0]]),  # 0：正常增量访问
    (1, "C11-S2-flush", [[1, 1]]),  # 1：收尾，cache 按 tag 全量回写
    (2, "C11-S3-other-incremental", [[2, 2]]),  # 2：非 0 非 1 → 增量（不得当作收尾）
)


def _last_call_range(scenario):
    for value, name, rng in LAST_CALL_SCENARIOS:
        if scenario == value:
            tag("last_call_mode", name)
            return rng
    raise ValueError(
        f"unknown _last_call_scenario {scenario!r}; expected one of {[v for v, _, _ in LAST_CALL_SCENARIOS]}"
    )


@solves("is_last_call.value_range_int32", sources=["_last_call_scenario.value"])
def solve_is_last_call_value_range_int32(scenario):
    return _last_call_range(scenario)


@solves("is_last_call.value_range_int64", sources=["_last_call_scenario.value"])
def solve_is_last_call_value_range_int64(scenario):
    return _last_call_range(scenario)


# ===== validate_constraints（循环 dispatch，杜绝漏调）=====
def validate_constraints(case):
    violations = []
    for r in ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11"):
        violations.extend(globals()[f"_validate_{r.lower()}"](case))
    return violations


def _is_power_of_two(v):
    return v >= 1 and (v & (v - 1)) == 0


def _validate_r1(case):
    """R1: tag 长度为 64 的正整数倍（tag_num > 0 且 tag_num % 64 == 0）"""
    violations = []
    tag_shape = case.get("tag.shape")
    if tag_shape is None:
        return violations
    tag_num = tag_shape[0]
    if tag_num <= 0 or tag_num % 64 != 0:
        violations.append("R1_tag_size_not_multiple_of_64")
    return violations


def _validate_r2(case):
    """R2: set_num 为 2 的幂（set_num = tag_num / 64）"""
    violations = []
    tag_shape = case.get("tag.shape")
    if tag_shape is None:
        return violations
    tag_num = tag_shape[0]
    if tag_num <= 0 or tag_num % 64 != 0:
        return violations  # 已由 R1 报告
    set_num = tag_num // 64
    if not _is_power_of_two(set_num):
        violations.append("R2_set_num_not_power_of_two")
    return violations


def _validate_r3(case):
    """R3: cache 长度等于 tag_num × embedding_dim（embedding_dim = data.shape[-1]）"""
    violations = []
    cache_shape = case.get("cache.shape")
    tag_shape = case.get("tag.shape")
    data_shape = case.get("data.shape")
    if cache_shape is None or tag_shape is None or data_shape is None:
        return violations
    if len(cache_shape) != 1 or len(data_shape) != 2:
        return violations  # 维度问题由 R4/异常路径报告
    expect = tag_shape[0] * data_shape[-1]
    if cache_shape[0] != expect:
        violations.append("R3_cache_size_mismatch")
    return violations


def _validate_r4(case):
    """R4: data 为 2 维 [N, embedding_dim]，N ≥ 1，embedding_dim ≥ 1"""
    violations = []
    data_shape = case.get("data.shape")
    if data_shape is None:
        return violations
    if len(data_shape) != 2 or min(data_shape) < 1:
        violations.append("R4_data_rank_or_dim_invalid")
    return violations


def _validate_r5(case):
    """R5: pre_route_count 为 2 的幂且 ≥ 1"""
    violations = []
    value = case.get("pre_route_count.value")
    if value is None:
        return violations
    if not _is_power_of_two(int(value)):
        violations.append("R5_pre_route_count_not_power_of_two")
    return violations


def _validate_r6(case):
    """R6: index_list 元素值域为 [0, N)，N = data.shape[0]"""
    violations = []
    data_shape = case.get("data.shape")
    if data_shape is None:
        return violations
    rows = data_shape[0]
    for key in ("index_list.value_range_int32", "index_list.value_range_int64"):
        rng = case.get(key)
        if rng is None:
            continue
        for lo, hi in rng:
            if lo < 0 or hi > rows - 1:
                violations.append("R6_index_list_value_range_invalid")
                break
    return violations


def _validate_r7(case):
    """R7: tag 元素值域为 [0, N)，N = data.shape[0]"""
    violations = []
    data_shape = case.get("data.shape")
    if data_shape is None:
        return violations
    rows = data_shape[0]
    for key in ("tag.value_range_int32", "tag.value_range_int64"):
        rng = case.get(key)
        if rng is None:
            continue
        for lo, hi in rng:
            if lo < 0 or hi > rows - 1:
                violations.append("R7_tag_value_range_invalid")
                break
    return violations


def _validate_r8(case):
    """R8: index_list / tag / is_last_call 整型宽度一致（注册组合仅同宽）"""
    violations = []
    idx_dtype = case.get("index_list.dtype")
    tag_dtype = case.get("tag.dtype")
    last_dtype = case.get("is_last_call.dtype")
    if idx_dtype is None:
        return violations
    if tag_dtype is not None and tag_dtype != idx_dtype:
        violations.append("R8_tag_dtype_mismatch")
    if last_dtype is not None and last_dtype != idx_dtype:
        violations.append("R8_is_last_call_dtype_mismatch")
    return violations


def _validate_r9(case):
    """R9: data 与 cache 浮点 dtype 一致"""
    violations = []
    data_dtype = case.get("data.dtype")
    cache_dtype = case.get("cache.dtype")
    if data_dtype is None or cache_dtype is None:
        return violations
    if data_dtype != cache_dtype:
        violations.append("R9_cache_dtype_mismatch")
    return violations


def _validate_r10(case):
    """R10: 输出 shape/dtype 公式（offset/misslist = index_list.shape 同 dtype；number = [1] 同 dtype；in-place 输出沿用输入）"""
    violations = []
    idx_shape = case.get("index_list.shape")
    idx_dtype = case.get("index_list.dtype")
    if idx_shape is not None:
        for name in ("index_offset_list", "not_in_cache_index_list"):
            shape = case.get(f"{name}.shape")
            if shape is not None and list(shape) != list(idx_shape):
                violations.append(f"R10_{name}_shape_mismatch")
    if idx_dtype is not None:
        for name in (
            "index_offset_list",
            "not_in_cache_index_list",
            "not_in_cache_number",
        ):
            dtype = case.get(f"{name}.dtype")
            if dtype is not None and dtype != idx_dtype:
                violations.append(f"R10_{name}_dtype_mismatch")
    num_shape = case.get("not_in_cache_number.shape")
    if num_shape is not None and list(num_shape) != [1]:
        violations.append("R10_not_in_cache_number_shape_not_one")
    return violations


def _validate_r11(case):
    """R11: is_last_call 功能双场景（值域段为场景一 [[0,0]] 或场景二 [[1,255]]）"""
    violations = []
    for key in ("is_last_call.value_range_int32", "is_last_call.value_range_int64"):
        rng = case.get(key)
        if rng is None:
            continue
        if list(rng) not in ([[0, 0]], [[1, 1]], [[2, 2]]):
            violations.append("R11_is_last_call_range_invalid")
    return violations
