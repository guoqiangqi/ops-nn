#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Static MVNV2 arch35 route attribution used by formal-suite coverage checks."""

from dataclasses import dataclass

CORE_NUM = 64
UB_SIZE = 253952
BLOCK_SIZE = 32
CACHE_LINE_SIZE = 256
CACHE_BUF_UB = 16 * 1024


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _ceil_align(value, alignment):
    return _ceil_div(value, alignment) * alignment


def _floor_align(value, alignment):
    return value // alignment * alignment


def normalize_axes(axes):
    if not axes:
        return [0, 2, 3]
    return [axis + 4 if axis < 0 else axis for axis in axes]


def _fuse(shape, axes):
    reduced = set(normalize_axes(axes))
    items = [(dim, index in reduced) for index, dim in enumerate(shape) if dim != 1]
    if not items:
        items = [(1, False)]
    fused = []
    for dim, is_reduced in items:
        if fused and fused[-1][1] == is_reduced:
            fused[-1] = (fused[-1][0] * dim, is_reduced)
        else:
            fused.append((dim, is_reduced))
    if fused[0][1]:
        fused.insert(0, (1, False))
    if not any(is_reduced for _, is_reduced in fused):
        if len(fused) == 1 and fused[0][0] == 1:
            fused.append((1, True))
        else:
            fused[:0] = [(1, False), (1, True)]
    return [dim for dim, _ in fused]


def _tile_a_feasible(pattern, dtype):
    element_bytes = 4 if dtype == "float32" else 2
    align_elements = BLOCK_SIZE // element_bytes
    reduce_rows = pattern[1]
    last_a = pattern[2]
    target_chunks = max(1, min(last_a, _ceil_div(CORE_NUM, pattern[0])))
    small_fp16 = dtype == "float16" and reduce_rows <= 64
    max_cols = 64
    if small_fp16:
        bytes_per_col = reduce_rows * (element_bytes + 8) + 12 * 4
        max_cols = max(1, min(1024, (UB_SIZE - 4096) // bytes_per_col))
    stat_slots = 12 if small_fp16 else 268
    cols = max(1, min(max_cols, _ceil_div(last_a, target_chunks)))
    while True:
        pitch = _ceil_align(cols, align_elements)
        stats_bytes = max(4096, _ceil_align((stat_slots * pitch + 64) * 4, BLOCK_SIZE))
        tmp_bytes = (
            _ceil_align(reduce_rows * pitch * 4, BLOCK_SIZE)
            if small_fp16
            else _ceil_align((pitch + 64) * 4, BLOCK_SIZE)
        )
        rows = max(
            1,
            min(
                4095,
                reduce_rows,
                (UB_SIZE - stats_bytes - 2 * tmp_bytes - 4096)
                // (pitch * element_bytes),
            ),
        )
        if reduce_rows > 64 or rows >= reduce_rows or pitch <= align_elements:
            return reduce_rows > 64 or rows >= reduce_rows
        cols = pitch - align_elements


@dataclass(frozen=True)
class Route:
    family: str
    implementation: str
    used_cores: int
    r_group_count: int


def attribute(shape, axes, dtype):
    if len(shape) != 4 or any(dim < 0 for dim in shape):
        raise ValueError(
            "route attribution requires a concrete non-negative rank-4 shape"
        )
    if any(dim == 0 for dim in shape):
        return Route("empty", "no_kernel", 1, 0)

    pattern = _fuse(shape, axes)
    axis_num = len(pattern)
    tail_r = axis_num % 2 == 0
    element_bytes = 4 if dtype == "float32" else 2

    reduce_rows_5 = pattern[1] * pattern[3] if axis_num == 5 else 0
    outer_a_5 = pattern[0] * pattern[2] if axis_num == 5 else 0
    split_reduction = reduce_rows_5 > 1000000 and outer_a_5 < CORE_NUM
    if (
        dtype == "float16"
        and axis_num == 5
        and reduce_rows_5 >= 20000
        and pattern[4] <= 64
        and not split_reduction
    ):
        return Route(
            "rara5",
            "ProcessRara5WorkItem",
            min(outer_a_5 * _ceil_div(pattern[4], min(pattern[4], 64)), CORE_NUM),
            0,
        )

    if axis_num == 3 and not tail_r:
        reduce_rows = pattern[1]
        last_a = pattern[2]
        trailing_max_rows = (UB_SIZE - 14 * 256 * 4) // (256 * 4)
        trailing_aligned = (last_a % 256) % (BLOCK_SIZE // 4) == 0
        trailing_bytes = reduce_rows * 256 * 4 + 2 * 256 * 4 + 12 * 256 * 4
        if (
            dtype == "float32"
            and 8 <= reduce_rows <= trailing_max_rows
            and last_a >= 256
            and trailing_aligned
            and trailing_bytes <= UB_SIZE
        ):
            return Route("trailingA", "ProcessTrailingATile", 1, 0)
        if not (dtype == "float32" and reduce_rows >= 4096) and _tile_a_feasible(
            pattern, dtype
        ):
            if dtype == "float16" and reduce_rows == 2:
                implementation = "ProcessTileR2Fp16"
            elif dtype == "float16" and reduce_rows <= 64:
                implementation = "ProcessTileSmallRFp16"
            elif reduce_rows <= 64:
                implementation = "ProcessTileSmallR"
            else:
                implementation = "ProcessTileWorkItem"
            return Route("tileA", implementation, min(pattern[0] * last_a, CORE_NUM), 0)

    if (
        dtype == "float32"
        and axis_num == 2
        and tail_r
        and pattern[1] == 2
        and pattern[0] >= 4
        and pattern[0] % 2 == 0
    ):
        return Route("tailR2", "ProcessTailR2", 1, 0)

    a_last = ((axis_num - 1) // 2) * 2
    r_last = ((axis_num - 2) // 2) * 2 + 1
    block_elements = BLOCK_SIZE // element_bytes
    max_inner_a = CACHE_LINE_SIZE // element_bytes
    total_a = 1
    for index in range(0, axis_num, 2):
        total_a *= pattern[index]
    a_target = min(max_inner_a, _ceil_div(total_a, CORE_NUM)) if tail_r else max_inner_a

    def compute_a(target):
        inner_aligned = 1
        split = a_last
        while pattern[split] * inner_aligned < target and split >= 2:
            inner_aligned *= (
                _ceil_align(pattern[split], block_elements)
                if split == a_last and not tail_r
                else pattern[split]
            )
            split -= 2
        factor = min(_ceil_div(target, inner_aligned), pattern[split])
        factor_aligned = (
            _ceil_align(factor, block_elements)
            if split == a_last and not tail_r
            else factor
        )
        return split, factor, factor_aligned, inner_aligned

    a_split, a_factor, a_factor_aligned, inner_a_aligned = compute_a(a_target)
    a_unit = a_factor_aligned * inner_a_aligned

    ub_available = UB_SIZE - CACHE_BUF_UB - 2 * (256 - BLOCK_SIZE)
    bytes_per_r = 2 * element_bytes + 8
    r_capacity_max = (ub_available - a_unit * element_bytes) // (a_unit * bytes_per_r)
    inner_r_aligned = 1
    r_split = r_last
    while (
        r_split == axis_num - 1
        and pattern[r_split] * inner_r_aligned <= r_capacity_max
        and r_split >= 3
    ):
        inner_r_aligned *= (
            _ceil_align(pattern[r_split], block_elements)
            if tail_r and r_split == r_last
            else pattern[r_split]
        )
        r_split -= 2
    r_capacity = r_capacity_max // inner_r_aligned
    r_factor = min(r_capacity, pattern[r_split])
    if (
        tail_r
        and r_split == r_last
        and _ceil_align(r_factor, block_elements) > r_capacity
    ):
        r_factor = _floor_align(r_capacity, block_elements)
    r_factor = max(1, r_factor)
    r_factor_aligned = (
        _ceil_align(r_factor, block_elements)
        if tail_r and r_split == r_last
        else r_factor
    )

    if r_factor == pattern[r_split] and r_split < 3:
        before = (a_split, a_factor, a_factor_aligned, inner_a_aligned)
        coeff = r_factor_aligned * inner_r_aligned * bytes_per_r + element_bytes
        expanded_target = min(ub_available // coeff, CACHE_BUF_UB // 4)
        if expanded_target > a_target:
            expanded = compute_a(expanded_target)
            unit = expanded[2] * expanded[3] * r_factor_aligned * inner_r_aligned
            planned = max(_ceil_align(unit * element_bytes, BLOCK_SIZE), 32)
            planned += 2 * max(_ceil_align(unit * 4, 256), 32) + CACHE_BUF_UB
            a_split, a_factor, a_factor_aligned, inner_a_aligned = (
                expanded if planned <= UB_SIZE else before
            )

    a_chunks = _ceil_div(pattern[a_split], a_factor)
    outer_a = 1
    for index in range(0, a_split, 2):
        outer_a *= pattern[index]
    a_loops = outer_a * a_chunks
    outer_r = 1
    for index in range(1, r_split, 2):
        outer_r *= pattern[index]
    r_loops = outer_r * _ceil_div(pattern[r_split], r_factor)
    use_group = a_loops <= CORE_NUM // 2 and r_loops > 1
    if (
        axis_num == 3
        and not tail_r
        and pattern[0] == 1
        and a_loops == 1
        and pattern[2] > 1
    ):
        use_group = False
    if not use_group:
        return Route("generic", "ProcessGroup", min(a_loops, CORE_NUM), 0)

    total_outer = a_loops * r_loops
    blocks = _ceil_div(total_outer, max(1, _ceil_div(total_outer, CORE_NUM)))
    ceil_blocks = _ceil_align(blocks, a_loops)
    floor_blocks = _floor_align(blocks, a_loops)
    blocks = ceil_blocks if ceil_blocks <= CORE_NUM else floor_blocks
    blocks = max(a_loops, min(blocks, CORE_NUM))
    blocks = max(a_loops, blocks // a_loops * a_loops)
    group_count = blocks // a_loops
    implementation = (
        "ProcessFlatRGroup" if axis_num == 2 and pattern[0] == 1 else "ProcessGroup2D"
    )
    return Route("generic", implementation, blocks, group_count)


def verify():
    witnesses = [
        ((0, 3, 4, 5), [0, 2, 3], "float32", "no_kernel"),
        ((2, 64, 32, 4), [1], "float16", "ProcessTileSmallRFp16"),
        ((1, 2, 1, 16), [1], "float16", "ProcessTileR2Fp16"),
        ((2, 64, 32, 4), [1], "float32", "ProcessTileSmallR"),
        ((2, 65, 32, 4), [1], "float32", "ProcessTileWorkItem"),
        ((200, 3, 200, 32), [0, 2], "float16", "ProcessRara5WorkItem"),
        ((4, 1, 1, 2), [3], "float32", "ProcessTailR2"),
        ((2, 16, 16, 264), [1], "float32", "ProcessTrailingATile"),
        ((1, 1, 1, 60002), [0, 2, 3], "float32", "ProcessFlatRGroup"),
        ((8, 20000, 1, 1), [1], "float32", "ProcessGroup2D"),
        ((1, 1, 1, 41), [0, 2, 3], "float32", "ProcessGroup"),
        ((2000, 3, 600, 32), [0, 2], "float16", "ProcessGroup2D"),
    ]
    for shape, axes, dtype, expected in witnesses:
        route = attribute(shape, axes, dtype)
        actual = route.implementation
        if actual != expected:
            raise AssertionError(
                f"{shape} {axes} {dtype}: expected {expected}, got {actual}"
            )
        if expected == "ProcessRara5WorkItem" and route.used_cores != 3:
            raise AssertionError(
                f"{shape} {axes} {dtype}: expected rara5 used_cores=3, got {route.used_cores}"
            )
    print(f"route witnesses: {len(witnesses)}/{len(witnesses)}")


if __name__ == "__main__":
    verify()
