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

"""Grow the Ascend 950 InplaceAdd kernel regression suite from 500 to 1000 cases.

The first 500 rows are imported verbatim from ``generate_ttk_regression_500`` and
keep their original ``inplace_add_reg500_*`` names, so the recorded 500/500 result
stays valid evidence and only the 500 new rows need a machine. The new rows carry
the ``inplace_add_reg1k_*`` prefix.

The added 500 target the behaviour the first 500 left untouched:

* **Integer wrap-around** (``wrap_*``). ``AddValue`` in ``inplace_add.cpp`` does not
  use ``lhs + rhs`` for signed integers - it adds through the unsigned type and then
  reconstructs the signed value, including a dedicated branch that returns
  ``numeric_limits<T>::min()`` when the unsigned magnitude is exactly
  ``signedMax + 1``. The first 500 deliberately kept operands small, so both the
  overflow branch and the ``INT_MIN`` branch were dead. Constant data ranges
  (``lo == hi``) pin the exact operand pair that reaches them.
* **Core scheduling boundaries** (``core_*``). ``inplace_add_tiling.cpp`` computes
  ``perCoreWork = max(ceil(totalWork / coreNum), 1024)`` and derives
  ``needCoreNum`` from it. Cases sit on ``totalWork`` = 1024 exactly, just past
  it, and far past it; and on ``N < needCoreNum``, where the kernel's flat,
  512B-aligned slice clamps ``start`` to ``total`` on the trailing cores so they
  copy nothing - a path with no representative before.
* **Complex row size** (``crow_*``). ``rowSize = innerSize * ELEMENTS_PER_VALUE`` and
  the SIMT loop strides by ``THREAD_NUM = 1024``. For complex dtypes the component
  count is 2, so the loop boundary lands at ``innerSize`` 512, not 1024. The first
  500 only placed boundaries at ``innerSize`` 1023/1024/1025, which for complex is
  the middle of a stride, never its edge.
* **Unreached plugin branches** (``modulo``, ``x_zero``). ``input.py`` carries index
  and data generators the first 500 never named, so those branches had no coverage.
* **Perf-grade shapes** (``perf_*``). The first 500 is dominated by tiny tensors that
  are launch-latency bound and useless as a performance sample. This band spans
  N x innerSize from 262144x4 to 16x65536 at ~1M elements so the 200-case
  performance subset can be drawn from real work.
* **Seeded random sweep** (``rand_*``). 120 reproducible draws over
  dtype x rank x shape x index pattern, seeded at 20260813, to catch combinations
  no hand-written axis thought of.
* **Float dynamic range** (``fwide_*``). Operands at the top and bottom of each float
  dtype's range, where the first 500 used +/-2 throughout.

Every case still normalizes to unique target rows, so the whole suite is judged
bit-exact; duplicate-index behaviour stays in the separate conflict-safety CSV.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from generate_ttk_regression_500 import (
    DTYPES,
    FLOAT_DTYPES,
    HEADER,
    INTEGER_DTYPES,
    Case,
    build_cases,
    make_tail,
    safe_ranges,
    tolerance,
)

NEW_CASE_TOTAL = 500
COMPLEX_DTYPES = ("complex32", "complex64")
SIGNED_INTEGER_DTYPES = ("int8", "int16", "int32", "int64")
RANDOM_SEED = 20260813

# Data ranges keyed by case name. Only the wrap / float-range families need to
# depart from safe_ranges(); everything else keeps the original small operands.
RANGE_OVERRIDES: dict[str, tuple] = {}

# Bit width per integer dtype, used to pin the exact wrap-around operands.
_INT_BITS = {
    "int8": 8,
    "uint8": 8,
    "int16": 16,
    "uint16": 16,
    "int32": 32,
    "uint32": 32,
    "int64": 64,
    "uint64": 64,
}


def _int_limits(dtype: str) -> tuple[int, int]:
    bits = _INT_BITS[dtype]
    if dtype.startswith("u"):
        return 0, (1 << bits) - 1
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def add_ext_case(
    cases: list[Case],
    dtype: str,
    rank: int,
    n: int,
    k: int,
    inner_size: int,
    pattern: str,
    remark: str,
    zero_axis: int | None = None,
    ranges: tuple | None = None,
) -> None:
    """Append one case using the reg1k naming scheme.

    ``seq`` counts across the whole 1000 so the new names continue where the
    imported 500 stop, and the tail salt keeps matching the original scheme.
    """
    seq = len(cases) + 1
    tail = make_tail(rank, inner_size, seq + DTYPES.index(dtype), zero_axis)
    name = f"inplace_add_reg1k_{seq:04d}_{dtype}_r{rank}_{pattern}"
    if ranges is not None:
        RANGE_OVERRIDES[name] = ranges
    cases.append(Case(name, dtype, rank, n, k, tail, pattern, remark))


def row(case: Case) -> dict[str, object]:
    rtol, atol = tolerance(case.dtype)
    ranges = RANGE_OVERRIDES.get(case.name) or safe_ranges(case.dtype, case.n)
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
        "input_data_ranges": repr(ranges),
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


# ---------------------------------------------------------------------------
# Family 1 - perf-grade shapes (169 cases)
# ---------------------------------------------------------------------------

# (N, innerSize, K selector). All land near 1M elements so a kernel launch is
# dominated by real work rather than by dispatch latency.
PERF_SHAPES = (
    (65536, 16, "half"),
    (4096, 256, "half"),
    (1024, 1024, "half"),
    (256, 4096, "half"),
    (64, 16384, "full"),
    (16, 65536, "full"),
    (262144, 4, "quarter"),
    (2048, 512, "full"),
    (512, 2048, "one"),
    (8192, 128, "half"),
    (128, 8192, "full"),
    (32768, 32, "quarter"),
    (1024, 2048, "half"),
)


def _k_from_selector(n: int, selector: str) -> int:
    if selector == "one":
        return 1
    if selector == "quarter":
        return max(1, n // 4)
    if selector == "half":
        return max(1, n // 2)
    return n


def add_perf_band(cases: list[Case]) -> None:
    for dtype_idx, dtype in enumerate(DTYPES):
        for cfg_idx, (n, inner_size, selector) in enumerate(PERF_SHAPES):
            # innerSize > 1 here, so rank 1 is impossible; ranks 2..8 rotate.
            rank = 2 + (dtype_idx + cfg_idx) % 7
            k = _k_from_selector(n, selector)
            pattern = "spread" if selector in {"half", "quarter"} else "sequential"
            add_ext_case(
                cases,
                dtype,
                rank,
                n,
                k,
                inner_size,
                f"perf_{pattern}",
                f"perf-grade shape N={n} R={inner_size} K={k}",
            )


# ---------------------------------------------------------------------------
# Family 2 - integer wrap-around (64 cases)
# ---------------------------------------------------------------------------


def _wrap_ranges(dtype: str, variant: str) -> tuple:
    """Operand ranges that force a specific branch of ``AddValue``.

    ``lo == hi`` pins a constant operand; the wide forms randomise inside a band
    where every draw still overflows.
    """
    lo, hi = _int_limits(dtype)
    signed = not dtype.startswith("u")
    half = 1 << (_INT_BITS[dtype] - 1)
    span = max(1, (hi - lo) // 64)
    if variant == "hi":
        # Both operands in the top band: every sum exceeds the maximum.
        return (hi - span, hi), (hi - span, hi)
    if variant == "lo":
        # Signed: both deep negative, sum underflows. Unsigned: bottom band, no wrap.
        return (lo, lo + span), (lo, lo + span)
    if variant == "exact":
        # Signed: sum is exactly signedMax+1, the dedicated INT_MIN branch.
        # Unsigned: sum is exactly 2**bits, which must wrap to 0.
        return (half, half), (half, half)
    if variant == "max_plus_one":
        return (hi, hi), (1, 1)
    if variant == "min_minus_one":
        return (lo, lo), (-1, -1) if signed else (hi, hi)
    if variant == "identity_max":
        return (hi, hi), (0, 0)
    if variant == "identity_min":
        return (lo, lo), (0, 0)
    return (hi - span, hi), (1, 1)


WRAP_VARIANTS = (
    ("hi", "both operands near the maximum; every add overflows"),
    ("lo", "both operands near the minimum; signed adds underflow"),
    ("exact", "sum is exactly signedMax+1 (INT_MIN branch) / 2**bits (unsigned zero)"),
    ("max_plus_one", "dtype max plus one wraps to dtype min"),
    ("min_minus_one", "dtype min minus one wraps to dtype max"),
    ("identity_max", "dtype max plus zero stays put"),
    ("identity_min", "dtype min plus zero stays put"),
    ("dense", "every row overflows; K equals N"),
)

WRAP_SHAPES = (
    (3, 2, 1, 1),
    (4, 3, 5, 17),
    (5, 4, 3, 129),
    (6, 5, 2, 1025),
    (7, 6, 9, 33),
    (8, 7, 4, 257),
    (2, 2, 6, 65),
    (5, 8, 7, 2048),
)


def add_wrap_family(cases: list[Case]) -> None:
    for dtype_idx, dtype in enumerate(INTEGER_DTYPES):
        for variant_idx, (variant, remark) in enumerate(WRAP_VARIANTS):
            shape_idx = (dtype_idx + variant_idx) % len(WRAP_SHAPES)
            _, rank, n, inner_size = WRAP_SHAPES[shape_idx]
            if rank == 1:
                inner_size = 1
            k = n if variant == "dense" else min(n, 2)
            x_range, v_range = _wrap_ranges(
                dtype, "hi" if variant == "dense" else variant
            )
            index_bound = max(n * 3 + 1, 8)
            add_ext_case(
                cases,
                dtype,
                rank,
                n,
                k,
                inner_size,
                f"wrap_{variant}",
                remark,
                ranges=(x_range, (-index_bound, index_bound), v_range),
            )


# ---------------------------------------------------------------------------
# Family 3 - core scheduling boundaries (60 cases)
# ---------------------------------------------------------------------------

# (N, K, innerSize, note). totalWork = (N + K) * innerSize decides needCoreNum;
# the kernel then splits N * rowSize flatly across those cores, so how many of
# them find work depends on the 512B-aligned slice, not on a row count.
CORE_SHAPES = (
    (1, 1, 512, "totalWork exactly MIN_ELEMENTS_PER_CORE=1024, single core"),
    (1, 1, 513, "totalWork just over 1024; second core has no row to own"),
    (2, 1, 1024, "needCoreNum 3 over 2 rows; one core returns early"),
    (3, 1, 65536, "huge row work, N far below needCoreNum; most cores idle"),
    (1024, 2, 1, "even row split across cores"),
    (1025, 2, 1, "odd row split; last core takes a short tail"),
)


def add_core_family(cases: list[Case]) -> None:
    for idx in range(60):
        dtype = DTYPES[idx % len(DTYPES)]
        n, k, inner_size, remark = CORE_SHAPES[idx % len(CORE_SHAPES)]
        rank = 2 + (idx // len(CORE_SHAPES)) % 7
        pattern = "sequential" if k == 1 else "first_last"
        add_ext_case(cases, dtype, rank, n, k, inner_size, f"core_{pattern}", remark)


# ---------------------------------------------------------------------------
# Family 4 - complex row-size boundaries (32 cases)
# ---------------------------------------------------------------------------

COMPLEX_INNER = (511, 512, 513, 1023, 1024, 1025, 2047, 2048)


def add_complex_row_family(cases: list[Case]) -> None:
    for dtype_idx, dtype in enumerate(COMPLEX_DTYPES):
        for inner_idx, inner_size in enumerate(COMPLEX_INNER):
            for rank_slot in range(2):
                rank = 2 + (dtype_idx * 4 + inner_idx + rank_slot * 3) % 7
                add_ext_case(
                    cases,
                    dtype,
                    rank,
                    9,
                    2,
                    inner_size,
                    "crow_first_last",
                    f"complex rowSize={inner_size * 2} against THREAD_NUM=1024",
                )


# ---------------------------------------------------------------------------
# Family 5 - input.py branches the first 500 never named (26 cases)
# ---------------------------------------------------------------------------


def add_plugin_branch_family(cases: list[Case]) -> None:
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 1 + (dtype_idx + 2) % 8
        inner_size = 1 if rank == 1 else (7, 65, 257, 1024)[dtype_idx % 4]
        add_ext_case(
            cases,
            dtype,
            rank,
            9,
            2,
            inner_size,
            "modulo",
            "index -1 and N+1 exercise the modulo generator",
        )
    for dtype_idx, dtype in enumerate(DTYPES):
        rank = 1 + (dtype_idx + 6) % 8
        inner_size = 1 if rank == 1 else (3, 33, 513, 2047)[dtype_idx % 4]
        add_ext_case(
            cases,
            dtype,
            rank,
            6,
            4,
            inner_size,
            "x_zero",
            "zeroed base tensor; output is the scattered updates alone",
        )


# ---------------------------------------------------------------------------
# Family 6 - float dynamic range (20 cases)
# ---------------------------------------------------------------------------

FLOAT_RANGES = {
    "float16": ((-60000.0, 60000.0), (0.0, 65504.0), (-65504.0, 0.0), (-1e-4, 1e-4)),
    "bfloat16": ((-3.0e38, 3.0e38), (0.0, 3.0e38), (-3.0e38, 0.0), (-1e-30, 1e-30)),
    "float32": ((-3.0e38, 3.0e38), (0.0, 3.0e38), (-3.0e38, 0.0), (-1e-30, 1e-30)),
    "complex32": ((-60000.0, 60000.0), (0.0, 65504.0), (-65504.0, 0.0), (-1e-4, 1e-4)),
    "complex64": ((-3.0e38, 3.0e38), (0.0, 3.0e38), (-3.0e38, 0.0), (-1e-30, 1e-30)),
}

FLOAT_RANGE_REMARKS = (
    "operands across the full signed dynamic range",
    "non-negative operands at the top of the range",
    "non-positive operands at the bottom of the range",
    "operands at the bottom of the exponent range",
)


def add_float_range_family(cases: list[Case]) -> None:
    for dtype_idx, dtype in enumerate(FLOAT_DTYPES):
        for range_idx, value_range in enumerate(FLOAT_RANGES[dtype]):
            rank = 2 + (dtype_idx + range_idx) % 7
            inner_size = (15, 128, 1024, 2051)[range_idx]
            n = 6
            index_bound = max(n * 3 + 1, 8)
            add_ext_case(
                cases,
                dtype,
                rank,
                n,
                2,
                inner_size,
                "fwide_first_last",
                FLOAT_RANGE_REMARKS[range_idx],
                ranges=(value_range, (-index_bound, index_bound), value_range),
            )


# ---------------------------------------------------------------------------
# Family 7 - large rank-1 shapes (9 cases)
# ---------------------------------------------------------------------------

# Kept at or above 256K elements so these stay usable as performance samples.
RANK1_SHAPES = (
    (1048576, "half"),
    (524288, "quarter"),
    (262144, "full"),
    (1572864, "half"),
    (786432, "full"),
    (2097152, "one"),
    (4194304, "quarter"),
    (327680, "full"),
    (655360, "half"),
)


def add_rank1_family(cases: list[Case]) -> None:
    for idx, (n, selector) in enumerate(RANK1_SHAPES):
        dtype = DTYPES[idx % len(DTYPES)]
        k = _k_from_selector(n, selector)
        pattern = "spread" if selector in {"half", "quarter"} else "sequential"
        add_ext_case(
            cases,
            dtype,
            1,
            n,
            k,
            1,
            f"perf_{pattern}",
            f"rank-1 perf-grade shape N={n} K={k}",
        )


# ---------------------------------------------------------------------------
# Family 8 - seeded random sweep (120 cases)
# ---------------------------------------------------------------------------

RANDOM_INNER_POOL = (
    1,
    2,
    3,
    5,
    7,
    8,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    96,
    127,
    128,
    129,
    192,
    255,
    256,
    257,
    384,
    511,
    512,
    513,
    768,
    1023,
    1024,
    1025,
    1536,
    2047,
    2048,
    2051,
    3072,
    4096,
)
RANDOM_N_POOL = (
    1,
    2,
    3,
    5,
    8,
    13,
    17,
    24,
    31,
    32,
    48,
    63,
    64,
    96,
    127,
    128,
    192,
    255,
    256,
    384,
    511,
    512,
    768,
    1023,
    1024,
    1536,
    2048,
    3072,
    4096,
    8192,
)
# Only patterns whose generated indices stay unique after normalization.
RANDOM_PATTERNS = (
    "sequential",
    "spread",
    "reverse",
    "negative",
    "wrapped",
    "first_last",
)


def add_random_family(cases: list[Case]) -> None:
    rng = random.Random(RANDOM_SEED)
    produced = 0
    while produced < 120:
        dtype = rng.choice(DTYPES)
        rank = rng.randint(1, 8)
        inner_size = 1 if rank == 1 else rng.choice(RANDOM_INNER_POOL)
        n = rng.choice(RANDOM_N_POOL)
        # Keep every draw inside ~2M elements so the suite stays quick to run.
        if n * inner_size > 2_097_152:
            continue
        pattern = rng.choice(RANDOM_PATTERNS)
        if pattern in {"negative", "wrapped", "first_last"}:
            # These generators emit exactly two distinct indices.
            if n < 3:
                continue
            k = 2
        else:
            k = rng.randint(1, min(n, 32))
        add_ext_case(
            cases,
            dtype,
            rank,
            n,
            k,
            inner_size,
            f"rand_{pattern}",
            f"seeded random draw (seed={RANDOM_SEED})",
        )
        produced += 1


def build_extended_cases() -> list[Case]:
    """Return all 1000 cases: the original 500 unchanged, then 500 new ones."""
    cases = build_cases()
    if len(cases) != 500:
        raise AssertionError(
            f"imported base suite must hold 500 cases, got {len(cases)}"
        )
    baseline = [case.name for case in cases]

    add_perf_band(cases)
    add_wrap_family(cases)
    add_core_family(cases)
    add_complex_row_family(cases)
    add_plugin_branch_family(cases)
    add_float_range_family(cases)
    add_rank1_family(cases)
    add_random_family(cases)

    if [case.name for case in cases[:500]] != baseline:
        raise AssertionError("the imported 500 must stay byte-identical")
    if len(cases) != 1000:
        raise AssertionError(f"expected 1000 cases, got {len(cases)}")
    return cases


def validate_full(cases: list[Case]) -> dict[str, object]:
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
        # input.py rebuilds indices from two distinct values for these generators.
        if case.pattern.endswith(("negative", "wrapped", "first_last")) and case.k != 2:
            raise AssertionError(f"{case.name}: two-index generator needs K=2")

    new_cases = cases[500:]
    dtype_counts = Counter(case.dtype for case in cases)
    rank_counts = Counter(case.rank for case in cases)
    pattern_counts = Counter(case.pattern for case in cases)
    if set(dtype_counts) != set(DTYPES) or min(dtype_counts.values()) < 70:
        raise AssertionError(dtype_counts)
    # Rank 1 forces innerSize=1, so it cannot join the perf / complex-row-size /
    # float-range families; it floors lower than the other ranks by construction.
    if set(rank_counts) != set(range(1, 9)) or min(rank_counts.values()) < 80:
        raise AssertionError(rank_counts)

    # Every wrap branch of AddValue must be reached by every integer dtype.
    for variant, _ in WRAP_VARIANTS:
        covered = {
            case.dtype for case in new_cases if case.pattern == f"wrap_{variant}"
        }
        if covered != set(INTEGER_DTYPES):
            raise AssertionError((variant, sorted(covered)))
    # Both complex dtypes must sit on every complex row-size boundary.
    for inner_size in COMPLEX_INNER:
        covered = {
            case.dtype
            for case in new_cases
            if case.pattern == "crow_first_last" and case.inner_size == inner_size
        }
        if covered != set(COMPLEX_DTYPES):
            raise AssertionError((inner_size, sorted(covered)))
    # The previously dead input.py branches must now be named by every dtype.
    for pattern in ("modulo", "x_zero"):
        covered = {case.dtype for case in new_cases if case.pattern == pattern}
        if covered != set(DTYPES):
            raise AssertionError((pattern, sorted(covered)))
    # The performance subset is drawn from here, so the band must be broad enough.
    perf_cases = [case for case in new_cases if case.pattern.startswith("perf_")]
    if len(perf_cases) < 170:
        raise AssertionError(len(perf_cases))
    if {case.dtype for case in perf_cases} != set(DTYPES):
        raise AssertionError(sorted({case.dtype for case in perf_cases}))
    if min(case.n * max(case.inner_size, 1) for case in perf_cases) < 262144:
        raise AssertionError("perf band must stay above 256K elements")

    element_counts = [case.n * max(case.inner_size, 1) for case in cases]
    return {
        "total": len(cases),
        "base_suite": {
            "total": 500,
            "source": "generate_ttk_regression_500.build_cases (imported verbatim)",
            "note": "names unchanged; already recorded 500/500 PASS, not re-run",
        },
        "new_cases": len(new_cases),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "rank_counts": {str(key): value for key, value in sorted(rank_counts.items())},
        "pattern_counts": dict(sorted(pattern_counts.items())),
        "new_family_counts": {
            "perf_band": len(perf_cases),
            "integer_wrap": sum(case.pattern.startswith("wrap_") for case in new_cases),
            "core_scheduling": sum(
                case.pattern.startswith("core_") for case in new_cases
            ),
            "complex_row_size": sum(
                case.pattern == "crow_first_last" for case in new_cases
            ),
            "plugin_branches": sum(
                case.pattern in {"modulo", "x_zero"} for case in new_cases
            ),
            "float_dynamic_range": sum(
                case.pattern == "fwide_first_last" for case in new_cases
            ),
            "random_sweep": sum(case.pattern.startswith("rand_") for case in new_cases),
        },
        "inner_sizes": len({case.inner_size for case in cases}),
        "n_values": len({case.n for case in cases}),
        "max_elements": max(element_counts),
        "range_overrides": len(RANGE_OVERRIDES),
        "tiling_keys": {
            "count": 1,
            "note": (
                "inplace_add_tiling.cpp issues a single SetTilingKey(0); coverage is "
                "spent on dtype, rank, core scheduling, row size and operand range"
            ),
        },
    }


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    cases = build_extended_cases()
    coverage = validate_full(cases)

    full_path = output_dir / "ttk_kernel_inplace_add_regression_1000.csv"
    new_path = output_dir / "ttk_kernel_inplace_add_regression_1000_new500.csv"
    coverage_path = output_dir / "ttk_kernel_inplace_add_regression_1000_coverage.json"

    for path, subset in ((full_path, cases), (new_path, cases[500:])):
        with path.open("w", newline="", encoding="utf-8") as file_obj:
            writer = csv.DictWriter(file_obj, fieldnames=HEADER, lineterminator="\n")
            writer.writeheader()
            writer.writerows(row(case) for case in subset)
    with coverage_path.open("w", encoding="utf-8") as file_obj:
        json.dump(coverage, file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")

    print(f"generated {full_path} ({len(cases)} cases)")
    print(f"generated {new_path} ({len(cases) - 500} cases)")
    print(json.dumps(coverage, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
