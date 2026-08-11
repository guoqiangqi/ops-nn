#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Generate deterministic Ascend 950 InplaceAdd precision and conflict suites."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


DTYPES = (
    "float16",
    "float32",
    "bfloat16",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "complex32",
    "complex64",
)

HEADER = (
    "testcase_name",
    "op_name",
    "input_shapes",
    "input_dtypes",
    "input_formats",
    "output_shapes",
    "output_dtypes",
    "output_formats",
    "attributes",
    "input_data_ranges",
    "precision_tolerances",
    "absolute_precision",
    "output_inplace_indexes",
    "output_shape_unknown_indexes",
    "is_enabled",
    "remark",
    "soc_series",
    "priority",
    "dump_file_prefix",
    "manual_input_binaries",
    "manual_golden_binaries",
)

SMALL_R = (2, 3, 7, 15, 16, 17, 31, 33, 63, 65)
MEDIUM_R = (64, 127, 128, 129, 255, 256, 257, 511, 512, 513)
LARGE_R = (1023, 1024, 1025, 1536, 2047, 2048, 2051)
FLOAT_DTYPES = ("float16", "float32", "bfloat16", "complex32", "complex64")
EXTRA_SPECIAL_DTYPES = ("float16", "bfloat16", "complex32", "complex64")
INTEGER_DTYPES = (
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
)


@dataclass(frozen=True)
class Case:
    name: str
    dtype: str
    rank: int
    n: int
    k: int
    tail: tuple[int, ...]
    pattern: str
    remark: str

    @property
    def x_shape(self) -> tuple[int, ...]:
        return (self.n, *self.tail)

    @property
    def v_shape(self) -> tuple[int, ...]:
        return (self.k, *self.tail)

    @property
    def inner_size(self) -> int:
        product = 1
        for dim in self.tail:
            product *= dim
        return product


def make_tail(
    rank: int, inner_size: int, salt: int, zero_axis: int | None = None
) -> tuple[int, ...]:
    if rank == 1:
        if inner_size != 1:
            raise ValueError("rank-1 cases always have inner_size=1")
        return ()
    dims = [1] * (rank - 1)
    if inner_size == 0:
        tail_zero_axis = salt % len(dims) if zero_axis is None else zero_axis - 1
        if not 0 <= tail_zero_axis < len(dims):
            raise ValueError(f"zero_axis must be in [1, {rank - 1}]")
        dims[tail_zero_axis] = 0
        if len(dims) > 1:
            dims[(tail_zero_axis + 1) % len(dims)] = 3
        return tuple(dims)

    remainder = inner_size
    factors = (2, 3, 5, 7)
    pos = salt % len(dims)
    for factor in factors:
        if remainder % factor == 0 and remainder > factor:
            dims[pos] *= factor
            remainder //= factor
            pos = (pos + 1) % len(dims)
    dims[pos] *= remainder
    return tuple(dims)


def add_case(
    cases: list[Case],
    dtype: str,
    rank: int,
    n: int,
    k: int,
    inner_size: int,
    pattern: str,
    remark: str,
    zero_axis: int | None = None,
) -> None:
    seq = len(cases) + 1
    tail = make_tail(rank, inner_size, seq + DTYPES.index(dtype), zero_axis)
    name = f"inplace_add_reg500_{seq:04d}_{dtype}_r{rank}_{pattern}"
    cases.append(Case(name, dtype, rank, n, k, tail, pattern, remark))


def safe_ranges(dtype: str, n: int) -> tuple[tuple[float | int, float | int], ...]:
    index_bound = max(n * 3 + 1, 8)
    if dtype.startswith("uint"):
        value_range = (0, 4)
    elif dtype.startswith("int"):
        value_range = (-4, 4)
    else:
        value_range = (-2, 2)
    return (value_range, (-index_bound, index_bound), value_range)


def tolerance(dtype: str) -> tuple[float, float]:
    if dtype.startswith("int") or dtype.startswith("uint"):
        return (0, 0)
    if dtype in {"float16", "bfloat16", "complex32"}:
        return (0.001, 0.001)
    if dtype == "float32":
        return (0.0001, 1.52587890625e-5)
    return (0.0001, 0.0001)


def row(case: Case) -> dict[str, object]:
    rtol, atol = tolerance(case.dtype)
    return {
        "testcase_name": case.name,
        "op_name": "inplace_add",
        "input_shapes": repr((case.x_shape, (case.k,), case.v_shape)),
        "input_dtypes": repr((case.dtype, "int32", case.dtype)),
        "input_formats": repr(("ND", "ND", "ND")),
        "output_shapes": repr((case.x_shape,)),
        "output_dtypes": repr((case.dtype,)),
        "output_formats": repr(("ND",)),
        "attributes": repr({}),
        "input_data_ranges": repr(safe_ranges(case.dtype, case.n)),
        "precision_tolerances": repr(((rtol, 0),)),
        "absolute_precision": atol,
        "output_inplace_indexes": repr((0,)),
        "output_shape_unknown_indexes": repr(()),
        "is_enabled": True,
        "remark": case.remark,
        "soc_series": repr(("Ascend950",)),
        "priority": 1,
        "dump_file_prefix": "",
        "manual_input_binaries": repr(()),
        "manual_golden_binaries": repr(()),
    }


def build_cases() -> list[Case]:
    cases: list[Case] = []

    # Keep 396 generic cross-product cases, reserving 20 slots for directed
    # floating-special and safe integer-endpoint replacements at the same ranks.
    for dtype_idx, dtype in enumerate(DTYPES):
        for rank in range(1, 9):
            for variant in range(4):
                if dtype in EXTRA_SPECIAL_DTYPES and (rank, variant) in {
                    (2, 0),
                    (4, 1),
                    (8, 2),
                }:
                    continue
                if (
                    dtype in INTEGER_DTYPES
                    and rank == 1 + dtype_idx % 8
                    and variant == 3
                ):
                    continue
                salt = dtype_idx * 32 + rank * 4 + variant
                if rank == 1:
                    inner_size = 1
                elif variant == 0:
                    inner_size = SMALL_R[salt % len(SMALL_R)]
                elif variant == 1:
                    inner_size = MEDIUM_R[salt % len(MEDIUM_R)]
                elif variant == 2:
                    inner_size = LARGE_R[salt % len(LARGE_R)]
                else:
                    inner_size = (17, 33, 65, 129, 257, 513, 1025, 2051)[salt % 8]

                requested_n = (5, 17, 127, 2048)[variant]
                max_n = max(3, 262144 // max(inner_size, 1))
                n = max(3, min(requested_n + (salt % 5), max_n))
                if variant == 0:
                    k, pattern = 1, "sequential"
                elif variant == 1:
                    k, pattern = 2, "negative"
                elif variant == 2:
                    k, pattern = 2, "wrapped"
                else:
                    k, pattern = min(n, 17), "spread"
                add_case(
                    cases,
                    dtype,
                    rank,
                    n,
                    k,
                    inner_size,
                    pattern,
                    "dtype-rank scheduling cross product",
                )

    # Every floating/complex dtype covers NaN and both infinity signs. Float32
    # keeps the three historical cases below; these twelve replace generic
    # cases for the other four dtypes without changing dtype/rank counts.
    for dtype in EXTRA_SPECIAL_DTYPES:
        for rank, inner_size, pattern, remark in (
            (2, 8, "nan", "NaN propagation"),
            (4, 21, "pos_inf", "positive infinity propagation"),
            (8, 33, "neg_inf", "negative infinity propagation"),
        ):
            add_case(cases, dtype, rank, 4, 1, inner_size, pattern, remark)

    # Each integer dtype covers min/max without relying on arithmetic overflow:
    # row 0 computes dtype_min + 0 and row 1 computes 0 + dtype_max.
    for dtype in INTEGER_DTYPES:
        dtype_idx = DTYPES.index(dtype)
        rank = 1 + dtype_idx % 8
        add_case(
            cases,
            dtype,
            rank,
            4,
            2,
            1 if rank == 1 else SMALL_R[dtype_idx % len(SMALL_R)],
            "integer_endpoints",
            "dtype min/max with zero update operand",
        )

    # 65 empty/modulo/value-path cases: one of each category for every dtype.
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 1 + dtype_idx % 8
        add_case(
            cases,
            dtype,
            rank,
            7,
            0,
            1 if rank == 1 else SMALL_R[dtype_idx % len(SMALL_R)],
            "k0",
            "K=0 identity",
        )
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 1 + (dtype_idx + 3) % 8
        add_case(
            cases,
            dtype,
            rank,
            0,
            0,
            1 if rank == 1 else SMALL_R[(dtype_idx + 2) % len(SMALL_R)],
            "n0_k0",
            "N=0 and K=0 legal empty input",
        )
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 2 + dtype_idx % 7
        add_case(
            cases,
            dtype,
            rank,
            7,
            2,
            0,
            "r0",
            "zero tail product early return",
            zero_axis=rank - 1,
        )
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 1 + (dtype_idx + 5) % 8
        add_case(
            cases,
            dtype,
            rank,
            7,
            2,
            1 if rank == 1 else MEDIUM_R[dtype_idx % len(MEDIUM_R)],
            "int32_limits",
            "INT32_MIN and INT32_MAX mathematical modulo",
        )
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 1 + (dtype_idx + 1) % 8
        add_case(
            cases,
            dtype,
            rank,
            11,
            2,
            1 if rank == 1 else SMALL_R[(dtype_idx + 4) % len(SMALL_R)],
            "first_last_v_zero",
            "first and last row with zero updates",
        )

    # Four floating special-value cases.
    add_case(cases, "float32", 2, 4, 1, 8, "nan", "NaN propagation")
    add_case(cases, "float32", 3, 4, 1, 21, "pos_inf", "positive infinity propagation")
    add_case(cases, "float32", 4, 4, 1, 30, "neg_inf", "negative infinity propagation")
    add_case(
        cases, "float16", 2, 1, 1, 17, "fp16_overflow", "float16 overflow propagation"
    )

    # Fifteen explicit kernel scheduling and shape boundaries.
    for idx, inner_size in enumerate((1023, 1024, 1025, 2047, 2048, 2051)):
        dtype = DTYPES[idx]
        rank = 2 + idx
        add_case(
            cases,
            dtype,
            rank,
            32,
            2,
            inner_size,
            "reverse",
            f"SIMT row boundary R={inner_size}",
        )
    for idx, n in enumerate((1023, 1024, 1025, 2048, 4096)):
        dtype = DTYPES[6 + idx]
        rank = 1 if idx == 0 else 2
        inner_size = 1 if rank == 1 else 8
        add_case(
            cases,
            dtype,
            rank,
            n,
            2,
            inner_size,
            "first_last",
            f"multicore row boundary N={n}",
        )
    for idx, n in enumerate((1, 2, 3, 17)):
        dtype = DTYPES[9 + idx]
        rank = 2 + idx
        add_case(
            cases,
            dtype,
            rank,
            n,
            n,
            33 + idx * 16,
            "reverse",
            f"dense unique updates K=N={n}",
        )

    if len(cases) != 500:
        raise AssertionError(f"expected 500 cases, got {len(cases)}")
    return cases


def build_conflict_safety_cases() -> list[Case]:
    """Build one safety-only duplicate-index case for every data dtype."""
    cases: list[Case] = []
    patterns = ("explicit_duplicate", "mod_collision", "k_gt_n")
    inner_sizes = (1, 2, 7, 17, 33, 65, 129)
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 1 + dtype_idx % 8
        n = 1 + dtype_idx % 7
        k = n + 1 + dtype_idx % 3
        tail = make_tail(
            rank,
            1 if rank == 1 else inner_sizes[dtype_idx % len(inner_sizes)],
            dtype_idx,
        )
        pattern = patterns[dtype_idx % len(patterns)]
        cases.append(
            Case(
                name=f"inplace_add_conflict_safety_{dtype_idx + 1:02d}_{dtype}_r{rank}_{pattern}",
                dtype=dtype,
                rank=rank,
                n=n,
                k=k,
                tail=tail,
                pattern=pattern,
                remark="duplicate normalized indices; safety-only, golden disabled",
            )
        )
    return cases


def validate(cases: list[Case]) -> dict[str, object]:
    names = [case.name for case in cases]
    if len(names) != len(set(names)):
        raise AssertionError("testcase names must be unique")

    for case in cases:
        if case.dtype not in DTYPES or not 1 <= case.rank <= 8:
            raise AssertionError(case)
        if len(case.x_shape) != case.rank or len(case.v_shape) != case.rank:
            raise AssertionError(case)
        if case.n < 0 or case.k < 0 or case.k > case.n:
            raise AssertionError(case)
        if case.v_shape[0] != case.k or case.x_shape[1:] != case.v_shape[1:]:
            raise AssertionError(case)

    dtype_counts = Counter(case.dtype for case in cases)
    rank_counts = Counter(case.rank for case in cases)
    pattern_counts = Counter(case.pattern for case in cases)
    zero_tail_axis_counts = Counter(
        axis
        for case in cases
        if case.inner_size == 0
        for axis, dim in enumerate(case.x_shape)
        if axis > 0 and dim == 0
    )
    inner_sizes = sorted({case.inner_size for case in cases})
    n_values = sorted({case.n for case in cases})
    if set(dtype_counts) != set(DTYPES) or min(dtype_counts.values()) < 38:
        raise AssertionError(dtype_counts)
    if set(rank_counts) != set(range(1, 9)) or min(rank_counts.values()) < 52:
        raise AssertionError(rank_counts)
    required_patterns = {
        "k0",
        "n0_k0",
        "r0",
        "int32_limits",
        "negative",
        "wrapped",
        "spread",
        "integer_endpoints",
    }
    if not required_patterns.issubset(pattern_counts):
        raise AssertionError(pattern_counts)
    if not {0, 1, 17, 1023, 1024, 1025, 2047, 2048, 2051}.issubset(inner_sizes):
        raise AssertionError(inner_sizes)
    if not set(range(1, 8)).issubset(zero_tail_axis_counts):
        raise AssertionError(zero_tail_axis_counts)
    if not {0, 1, 1023, 1024, 1025, 2048, 4096}.issubset(n_values):
        raise AssertionError(n_values)
    special_counts = {
        dtype: sum(
            case.dtype == dtype and case.pattern in {"nan", "pos_inf", "neg_inf"}
            for case in cases
        )
        for dtype in FLOAT_DTYPES
    }
    if any(count != 3 for count in special_counts.values()):
        raise AssertionError(special_counts)
    endpoint_dtypes = {
        case.dtype for case in cases if case.pattern == "integer_endpoints"
    }
    if endpoint_dtypes != set(INTEGER_DTYPES):
        raise AssertionError(endpoint_dtypes)

    return {
        "total": len(cases),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "rank_counts": {str(key): value for key, value in sorted(rank_counts.items())},
        "pattern_counts": dict(sorted(pattern_counts.items())),
        "zero_tail_axis_counts": {
            str(key): value for key, value in sorted(zero_tail_axis_counts.items())
        },
        "inner_sizes": inner_sizes,
        "n_values": n_values,
        "empty_case_counts": {
            "k0": sum(case.k == 0 for case in cases),
            "n0_k0": sum(case.n == 0 and case.k == 0 for case in cases),
            "r0": sum(case.inner_size == 0 for case in cases),
        },
        "multicore_candidates": sum(
            (case.n + case.k) * case.inner_size > 1024 for case in cases
        ),
        "wide_row_cases": sum(case.inner_size > 1024 for case in cases),
        "dense_k_equals_n": sum(case.k == case.n and case.n > 0 for case in cases),
        "floating_special_counts": special_counts,
        "integer_endpoint_dtypes": sorted(endpoint_dtypes),
    }


def validate_conflict_safety_cases(cases: list[Case]) -> dict[str, object]:
    if len(cases) != len(DTYPES):
        raise AssertionError(f"expected {len(DTYPES)} conflict cases, got {len(cases)}")
    if len({case.name for case in cases}) != len(cases):
        raise AssertionError("conflict testcase names must be unique")
    if {case.dtype for case in cases} != set(DTYPES):
        raise AssertionError("conflict cases must cover every dtype")
    if any(case.n <= 0 or case.k <= case.n for case in cases):
        raise AssertionError("every conflict case must exercise K > N > 0")
    patterns = Counter(case.pattern for case in cases)
    required_patterns = {"explicit_duplicate", "mod_collision", "k_gt_n"}
    if not required_patterns.issubset(patterns):
        raise AssertionError(patterns)
    return {
        "total": len(cases),
        "dtype_counts": dict(sorted(Counter(case.dtype for case in cases).items())),
        "rank_counts": {
            str(key): value
            for key, value in sorted(Counter(case.rank for case in cases).items())
        },
        "pattern_counts": dict(sorted(patterns.items())),
        "k_gt_n": sum(case.k > case.n > 0 for case in cases),
        "comparison_mode": "golden disabled; execution, memory and metadata only",
    }


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    csv_path = output_dir / "ttk_kernel_inplace_add_regression_500.csv"
    conflict_csv_path = output_dir / "ttk_kernel_inplace_add_conflict_safety.csv"
    coverage_path = output_dir / "ttk_kernel_inplace_add_regression_500_coverage.json"
    cases = build_cases()
    conflict_cases = build_conflict_safety_cases()
    coverage = validate(cases)
    coverage["supplemental_conflict_safety"] = validate_conflict_safety_cases(
        conflict_cases
    )

    with csv_path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row(case) for case in cases)
    with conflict_csv_path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row(case) for case in conflict_cases)
    with coverage_path.open("w", encoding="utf-8") as file_obj:
        json.dump(coverage, file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")

    print(f"generated {csv_path} ({len(cases)} cases)")
    print(f"generated {conflict_csv_path} ({len(conflict_cases)} cases)")
    print(json.dumps(coverage, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
