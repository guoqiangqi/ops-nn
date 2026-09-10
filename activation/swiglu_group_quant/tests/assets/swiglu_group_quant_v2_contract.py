# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#!/usr/bin/env python3
"""Pure-CPU shape and physical-scale contract for SwigluGroupQuantV2."""

from typing import NamedTuple, Optional, Sequence, Tuple


class Geometry(NamedTuple):
    dim: int
    rows: int
    cols: int


class Grouping(NamedTuple):
    keep: int
    groups: int


class OutputShapes(NamedTuple):
    y1: Tuple[int, ...]
    scale1: Tuple[int, ...]
    y2: Tuple[int, ...]
    scale2: Tuple[int, ...]
    origin: Tuple[int, ...]


class UbBudget(NamedTuple):
    input_queues: int
    interleaved_queue: int
    fp32_u: int
    y_queues: int
    scale1_queue: int
    reciprocal1: int
    scale2_queue: int
    reciprocal2: int
    weight_queue: int
    guard: int

    @property
    def total(self) -> int:
        return sum(self)


def _checked_product(values: Sequence[int]) -> int:
    result = 1
    for value in values:
        if not isinstance(value, int) or value <= 0:
            raise ValueError("all x dimensions must be positive integers")
        if result > ((1 << 63) - 1) // value:
            raise OverflowError("canonical shape exceeds int64")
        result *= value
    return result


def canonical_geometry(shape: Sequence[int], dim: int) -> Geometry:
    rank = len(shape)
    if rank < 1:
        raise ValueError("x rank must be at least one")
    if not isinstance(dim, int) or dim < -rank or dim >= rank:
        raise ValueError(f"dim {dim} is out of range for rank {rank}")
    normalized_dim = dim % rank
    _checked_product(shape)
    if shape[normalized_dim] % 2:
        raise ValueError("x split dimension must be even")
    rows = _checked_product(shape[:normalized_dim]) if normalized_dim else 1
    flattened_split = _checked_product(shape[normalized_dim:])
    return Geometry(normalized_dim, rows, flattened_split // 2)


def grouping(rows: int, counts: Optional[Sequence[int]]) -> Grouping:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if counts is None:
        return Grouping(rows, 1)
    if not counts:
        raise ValueError("group_index must be non-empty")
    keep = 0
    for count in counts:
        if not isinstance(count, int) or count < 0:
            raise ValueError("group counts must be non-negative integers")
        if count > rows - keep:
            raise ValueError("sum(group_index) must not exceed canonical rows")
        keep += count
    if keep == 0:
        raise ValueError("sum(group_index) must be positive")
    return Grouping(keep, len(counts))


def scale2_pair_rows(keep: int, groups: int) -> int:
    if keep <= 0 or groups <= 0:
        raise ValueError("keep and groups must be positive")
    return keep // 64 + groups


def scale2_group_offsets(counts: Sequence[int]) -> Tuple[int, ...]:
    offsets = []
    start = 0
    for group, count in enumerate(counts):
        if not isinstance(count, int) or count < 0:
            raise ValueError("group counts must be non-negative integers")
        offsets.append(start // 64 + group)
        if count > (1 << 63) - 1 - start:
            raise OverflowError("group prefix exceeds int64")
        start += count
    return tuple(offsets)


def output_shapes(keep: int, cols: int, groups: int, quant_mode: int) -> OutputShapes:
    if keep <= 0 or cols <= 0 or groups <= 0:
        raise ValueError("keep, cols and groups must be positive")
    if quant_mode not in (1, 4):
        raise ValueError("quant_mode must be 1 or 4")
    y_shape = (keep, cols)
    scale1_shape = (keep, (cols + 63) // 64, 2)
    empty = (0,)
    if quant_mode == 1:
        return OutputShapes(y_shape, scale1_shape, empty, empty, empty)
    return OutputShapes(
        y_shape,
        scale1_shape,
        y_shape,
        (scale2_pair_rows(keep, groups), cols, 2),
        empty,
    )


def ub_budget(
    quant_mode: int, *, interleaved: bool, weight: bool, rows: int = 64, cols: int = 128
) -> UbBudget:
    """Mirror every V2 InitBuffer, including queue depth and 32-byte alignment."""
    if quant_mode not in (1, 4) or rows <= 0 or cols <= 0:
        raise ValueError("invalid V2 UB configuration")

    def align32(value: int) -> int:
        return (value + 31) // 32 * 32

    single = quant_mode == 1
    return UbBudget(
        input_queues=(4 if single else 2) * rows * cols * 2,
        interleaved_queue=(4 if single else 2) * rows * cols * 2 if interleaved else 0,
        fp32_u=align32(rows * cols * 4),
        y_queues=2 * align32(rows * cols),
        scale1_queue=(2 if single else 1) * align32(rows * ((cols + 31) // 32 + 1)),
        reciprocal1=align32(rows * align32(((cols + 7) // 8) * 4)),
        scale2_queue=0 if single else align32(2 * cols),
        reciprocal2=0 if single else align32(2 * align32(cols * 4)),
        weight_queue=(2 if single else 1) * align32(rows * 4) if weight else 0,
        guard=8192,
    )
