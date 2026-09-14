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
"""Pure-CPU shape and physical-scale contract for SwigluGroupQuantWithDualAxis."""

from typing import NamedTuple, Optional, Sequence, Tuple


class Geometry(NamedTuple):
    dim: int
    rows: int
    cols: int


class Grouping(NamedTuple):
    rows: int
    groups: int


class OutputShapes(NamedTuple):
    y1: Tuple[int, ...]
    scale1: Tuple[int, ...]
    y2: Tuple[int, ...]
    scale2: Tuple[int, ...]
    origin: Tuple[int, ...]


class UbBudget(NamedTuple):
    input_queues: int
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
    if dim != -1:
        raise ValueError("only dim=-1 is supported")
    _checked_product(shape)
    if shape[-1] % 2:
        raise ValueError("x split dimension must be even")
    rows = _checked_product(shape[:-1]) if rank > 1 else 1
    return Geometry(rank - 1, rows, shape[-1] // 2)


def grouping(rows: int, endpoints: Optional[Sequence[int]]) -> Grouping:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if endpoints is None:
        return Grouping(rows, 1)
    if not endpoints:
        raise ValueError("group_index must be non-empty")
    previous = 0
    for endpoint in endpoints:
        if not isinstance(endpoint, int) or endpoint < previous or endpoint > rows:
            raise ValueError("group_index must contain non-decreasing cumsum endpoints")
        previous = endpoint
    if previous != rows:
        raise ValueError("the final group_index endpoint must equal canonical rows")
    return Grouping(rows, len(endpoints))


def scale2_pair_rows(rows: int, groups: int, has_group: bool) -> int:
    if rows <= 0 or groups <= 0:
        raise ValueError("rows and groups must be positive")
    return rows // 64 + groups if has_group else (rows + 63) // 64


def scale2_group_offsets(endpoints: Sequence[int]) -> Tuple[int, ...]:
    offsets = []
    start = 0
    for group, endpoint in enumerate(endpoints):
        if not isinstance(endpoint, int) or endpoint < start:
            raise ValueError("group endpoints must be non-decreasing integers")
        offsets.append(start // 64 + group)
        start = endpoint
    return tuple(offsets)


def output_shapes(rows: int, cols: int, groups: int, quant_mode: int, *, has_group: bool = True) -> OutputShapes:
    if rows <= 0 or cols <= 0 or groups <= 0:
        raise ValueError("rows, cols and groups must be positive")
    if quant_mode != 5:
        raise ValueError("quant_mode must be 5")
    y_shape = (rows, cols)
    scale1_shape = (rows, (cols + 63) // 64, 2)
    return OutputShapes(
        y_shape,
        scale1_shape,
        y_shape,
        (scale2_pair_rows(rows, groups, has_group), cols, 2),
        (0,),
    )


def ub_budget(quant_mode: int, *, weight: bool, rows: int = 64, cols: int = 128) -> UbBudget:
    """Mirror every V2 InitBuffer, including queue depth and 32-byte alignment."""
    if quant_mode != 5 or rows <= 0 or cols <= 0:
        raise ValueError("invalid V2 UB configuration")

    def align32(value: int) -> int:
        return (value + 31) // 32 * 32

    return UbBudget(
        input_queues=4 * rows * cols * 2,
        fp32_u=align32(rows * cols * 4),
        y_queues=2 * align32(rows * cols),
        scale1_queue=((rows * ((cols + 31) // 32 + 1) + 63) // 64) * 256,
        reciprocal1=align32(rows * align32(((cols + 7) // 8) * 4)),
        scale2_queue=align32(2 * cols),
        reciprocal2=0,
        weight_queue=align32(rows * 4) if weight else 0,
        guard=8192,
    )
