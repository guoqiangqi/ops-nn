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

"""Generate the deterministic Ascend 950 InplaceAdd GE graph (GEIR) suite.

150 representative cases. A GE graph is built, compiled and executed per case
(~30s each), so this suite deliberately trades the kernel suite's 500-case
density for one representative of every distinct behaviour.

There is exactly one tiling key to cover: ``inplace_add_tiling.cpp`` issues a
single ``SetTilingKey(0)`` and all 13 dtypes share it, so coverage is spent on
the axes that do change behaviour instead - dtype, rank, the per-row / per-core
scheduling split, the index normalization paths, and the empty-tensor early
returns.

The GEIR suite mirrors the kernel suite's scenario analysis but runs each case
through GE graph build + execute instead of the kernel launcher, so two GE-side
constraints shape the case list:

* ``complex32``/``complex64`` are excluded. TTK's GEIR graph builder maps CSV
  dtypes onto GE enums through ``_DTYPE_TO_GE_ENUM``, which has no complex
  entries and silently falls back to ``DT_FLOAT``; a complex case would build a
  float graph and compare it against a complex golden. Both complex dtypes stay
  fully covered by the kernel suite, which does not go through that mapping.
* Only the dtypes that ``ScatterAdd`` does not implement on Ascend 950 are used.
  ``AInplaceAddFusionPass`` retypes the node to ``ScatterAdd`` and keeps the
  rewrite (InplaceAdd -> TensorMove + ScatterAdd) whenever ``CheckOpSupported``
  passes, so for ScatterAdd's dtypes the graph would execute the built-in fused
  pair instead of this operator's binary. Restricting the GEIR suite to the
  remaining dtypes keeps every case an end-to-end check of the deployed
  InplaceAdd kernel. The fused dtypes are still covered by the kernel suite.

Everything else follows the kernel suite: rank 1..8, N/K boundaries, empty
tensors, zero tail axes, negative / wrap-around / INT32-limit indices and dtype
endpoints. Floating specials (NaN/Inf) have no GEIR representative because every
floating dtype is fused away; the kernel suite covers them.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


# ScatterAdd on Ascend 950 supports int32/uint8/int8/float32/float16/bfloat16
# (aic-ascend950-ops-info-nn.json), so those dtypes would be fused away in a GE
# graph. complex32/complex64 have no GE enum in TTK's GEIR builder.
DTYPES = (
    "int16",
    "int64",
    "uint16",
    "uint32",
    "uint64",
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
    name = f"inplace_add_geir150_{seq:03d}_{dtype}_r{rank}_{pattern}"
    cases.append(Case(name, dtype, rank, n, k, tail, pattern, remark))


def safe_ranges(dtype: str, n: int) -> tuple[tuple[int, int], ...]:
    index_bound = max(n * 3 + 1, 8)
    value_range = (0, 4) if dtype.startswith("uint") else (-4, 4)
    return (value_range, (-index_bound, index_bound), value_range)


def row(case: Case) -> dict[str, object]:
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
        # Every GEIR dtype is an integer dtype, so the comparison resolves to
        # binary_equal regardless of the tolerance columns.
        "precision_tolerances": repr(((0, 0),)),
        "absolute_precision": 0,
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

    # 1. dtype x rank scheduling cross product, two scheduling variants per
    #    (dtype, rank) plus a third for the low ranks: 5*8*2 + 5*3 = 95 cases.
    #    The variant picks both the row width (inner_size) and the index pattern,
    #    so every dtype meets narrow / medium / wide rows and every index path.
    for dtype_idx, dtype in enumerate(DTYPES):
        for rank in range(1, 9):
            variants = 3 if rank <= 3 else 2
            for slot in range(variants):
                variant = (dtype_idx + rank + slot) % 4
                salt = dtype_idx * 32 + rank * 4 + slot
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

    # 2. Integer endpoints: dtype min/max reached without relying on overflow.
    for dtype_idx, dtype in enumerate(DTYPES):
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

    # 3. Empty / modulo / value-path families, one of each for every dtype.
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
    # Two zero-tail-axis cases per dtype so axes 1..7 are all exercised.
    for dtype_idx, dtype in enumerate(DTYPES):
        for rank in (2 + dtype_idx % 7, 2 + (dtype_idx + 3) % 7):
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
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 2 + (dtype_idx + 2) % 7
        add_case(
            cases,
            dtype,
            rank,
            9,
            2,
            SMALL_R[(dtype_idx + 6) % len(SMALL_R)],
            "first_last",
            "first and last row updated",
        )

    # 4. SIMT row boundaries: one case per width around the 1024-element split,
    #    rotating the dtype so the boundaries are not all checked on one dtype.
    for idx, inner_size in enumerate((1023, 1024, 1025, 2047, 2048, 2051)):
        dtype = DTYPES[idx % len(DTYPES)]
        rank = 2 + idx % 7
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

    # 5. Multicore row boundaries around the per-core row split.
    for idx, n in enumerate((1023, 1024, 1025, 2048, 4096)):
        dtype = DTYPES[(idx + 1) % len(DTYPES)]
        rank = 1 if idx == 0 else 2 + idx % 4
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

    # 6. Dense unique updates K=N, including the single-row degenerate case.
    for idx, n in enumerate((1, 2, 3, 17)):
        dtype = DTYPES[(idx + 2) % len(DTYPES)]
        rank = 1 + (idx + 2) % 8
        inner_size = 1 if rank == 1 else 33 + idx * 16
        add_case(
            cases,
            dtype,
            rank,
            n,
            n,
            inner_size,
            "reverse",
            f"dense unique updates K=N={n}",
        )

    if len(cases) != 150:
        raise AssertionError(f"expected 150 cases, got {len(cases)}")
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
    dtype_rank_pairs = {(case.dtype, case.rank) for case in cases}
    zero_tail_axis_counts = Counter(
        axis
        for case in cases
        if case.inner_size == 0
        for axis, dim in enumerate(case.x_shape)
        if axis > 0 and dim == 0
    )
    inner_sizes = sorted({case.inner_size for case in cases})
    n_values = sorted({case.n for case in cases})
    if set(dtype_counts) != set(DTYPES) or min(dtype_counts.values()) < 28:
        raise AssertionError(dtype_counts)
    if set(rank_counts) != set(range(1, 9)) or min(rank_counts.values()) < 12:
        raise AssertionError(rank_counts)
    # Every dtype must meet every rank: the 5x8 grid has to be complete.
    if len(dtype_rank_pairs) != len(DTYPES) * 8:
        raise AssertionError(sorted(set(DTYPES) - {d for d, _ in dtype_rank_pairs}))
    required_patterns = {
        "k0",
        "n0_k0",
        "r0",
        "int32_limits",
        "negative",
        "wrapped",
        "spread",
        "sequential",
        "integer_endpoints",
        "first_last",
        "first_last_v_zero",
        "reverse",
    }
    if not required_patterns.issubset(pattern_counts):
        raise AssertionError(pattern_counts)
    if not {0, 1, 17, 1023, 1024, 1025, 2047, 2048, 2051}.issubset(inner_sizes):
        raise AssertionError(inner_sizes)
    if not set(range(1, 8)).issubset(zero_tail_axis_counts):
        raise AssertionError(zero_tail_axis_counts)
    if not {0, 1, 1023, 1024, 1025, 2048, 4096}.issubset(n_values):
        raise AssertionError(n_values)
    endpoint_dtypes = {
        case.dtype for case in cases if case.pattern == "integer_endpoints"
    }
    if endpoint_dtypes != set(DTYPES):
        raise AssertionError(endpoint_dtypes)
    # Every dtype must reach each index path, not just the suite as a whole.
    for index_pattern in ("negative", "wrapped", "spread", "sequential"):
        covered = {case.dtype for case in cases if case.pattern == index_pattern}
        if covered != set(DTYPES):
            raise AssertionError((index_pattern, sorted(covered)))

    return {
        "total": len(cases),
        "mode": "geir (GE graph build + execute)",
        "tiling_keys": {
            "count": 1,
            "note": "inplace_add_tiling.cpp issues a single SetTilingKey(0) shared "
            "by all dtypes, so coverage targets dtype / rank / scheduling / index "
            "paths instead",
        },
        "excluded_dtypes": {
            "complex32/complex64": "TTK GEIR builder has no GE enum mapping; "
            "covered by the kernel suite",
            "float16/float32/bfloat16/int8/int32/uint8": "ScatterAdd supports "
            "them on Ascend 950, so AInplaceAddFusionPass rewrites the node to "
            "TensorMove + ScatterAdd and the InplaceAdd binary would not run; "
            "covered by the kernel suite",
        },
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "rank_counts": {str(key): value for key, value in sorted(rank_counts.items())},
        "dtype_rank_pairs": len(dtype_rank_pairs),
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
        "integer_endpoint_dtypes": sorted(endpoint_dtypes),
    }


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    csv_path = output_dir / "ttk_geir_inplace_add_regression_150.csv"
    coverage_path = output_dir / "ttk_geir_inplace_add_regression_150_coverage.json"
    cases = build_cases()
    coverage = validate(cases)

    with csv_path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row(case) for case in cases)
    with coverage_path.open("w", encoding="utf-8") as file_obj:
        json.dump(coverage, file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")

    print(f"generated {csv_path} ({len(cases)} cases)")
    print(json.dumps(coverage, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
