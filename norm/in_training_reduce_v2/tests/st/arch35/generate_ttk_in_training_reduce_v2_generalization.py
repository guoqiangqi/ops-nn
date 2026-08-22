#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate the 500-case Ascend950 TTK generalization suite.

The suite is deliberately stratified instead of randomly sampling shapes:

* five formats x two dtypes x 50 cases = 500 cases;
* AR (NCHW/NCDHW/ND) and ARA (NHWC/NDHWC) tiling paths;
* ND rank 2 through rank 8;
* N/C/R values immediately below, at, and above implementation boundaries;
* equal uniform/normal input distributions and finite numeric edge ranges.

The normal inputs are generated deterministically by the TestSpec hook in
``tests/assets/golden.py``.  The CSV remains directly consumable by TTK kernel
and GEIR modes and explicitly carries origin/storage formats for every tensor.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


SEED = 20260822
CASES_PER_COMBINATION = 50
MAX_INPUT_ELEMENTS = 4 * 1024 * 1024
FORMATS = ("NCHW", "NHWC", "NCDHW", "NDHWC", "ND")
DTYPES = ("float16", "float32")
AR_FORMATS = frozenset(("NCHW", "NCDHW", "ND"))
TOLERANCE = (1.52587890625e-05, 0.0009765625)

CSV_FIELDS = (
    "testcase_name",
    "network_name",
    "op_name",
    "input_shapes",
    "input_dtypes",
    "input_formats",
    "output_shapes",
    "output_dtypes",
    "output_formats",
    "input_ori_shapes",
    "input_ori_formats",
    "output_ori_shapes",
    "output_ori_formats",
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

N_BOUNDARIES = (1, 2, 3, 39, 40, 41, 63, 64, 65, 79, 80, 81, 127, 128, 129)
C_BOUNDARIES = (
    1,
    2,
    3,
    7,
    8,
    9,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    255,
    256,
    257,
    511,
    512,
    513,
    1023,
    1024,
    1025,
    4095,
    4096,
    4097,
)

COMMON_LOW_R = (
    (1, "r_min"),
    (2, "r_min_plus"),
    (3, "r_small_odd"),
    (7, "r_align8_minus"),
    (8, "r_align8"),
    (15, "r_align16_minus"),
    (16, "r_align16"),
    (31, "r_align32_minus"),
    (32, "r_align32"),
    (63, "r_vl_minus"),
    (64, "r_vl"),
    (65, "r_vl_plus"),
    (127, "r_2vl_minus"),
    (128, "r_2vl"),
    (129, "r_2vl_plus"),
    (255, "r_pow256_minus"),
    (256, "r_pow256"),
    (257, "r_pow256_plus"),
)

MID_R = (
    (511, "r_pow512_minus"),
    (512, "r_pow512"),
    (513, "r_pow512_plus"),
    (1023, "r_pow1024_minus"),
    (1024, "r_pow1024"),
    (1025, "r_pow1024_plus"),
    (4095, "r_pow4096_minus"),
    (4096, "r_pow4096"),
    (4097, "r_pow4096_plus"),
    (16383, "r_pow16384_minus"),
    (16384, "r_pow16384"),
    (16385, "r_pow16384_plus"),
)

LARGE_R = (
    (65535, "r_pow65536_minus"),
    (65536, "r_pow65536"),
    (65537, "r_pow65536_plus"),
    (66049, "r_257_square"),
    (131071, "r_pow131072_minus"),
    (131072, "r_pow131072"),
    (131073, "r_pow131072_plus"),
    (1048576, "r_pow1048576"),
)

ARA_R_FACTOR_BOUNDARIES = {
    # UB=245760 used by host UT, then UB=253952 observed on Ascend950PR_9579.
    "float16": (
        (476, "ara_ut_rfactor_minus"),
        (477, "ara_ut_rfactor"),
        (478, "ara_ut_rfactor_plus"),
        (492, "ara_device_rfactor_minus"),
        (493, "ara_device_rfactor"),
        (494, "ara_device_rfactor_plus"),
    ),
    "float32": (
        (237, "ara_ut_rfactor_minus"),
        (238, "ara_ut_rfactor"),
        (239, "ara_ut_rfactor_plus"),
        (245, "ara_device_rfactor_minus"),
        (246, "ara_device_rfactor"),
        (247, "ara_device_rfactor_plus"),
    ),
}

AR_FULL_LOAD_BOUNDARIES = {
    # Last full-load R for the two UB sizes, plus one value on each side.
    "float16": (
        (60271, "ar_ut_full_minus"),
        (60272, "ar_ut_full_last"),
        (60273, "ar_ut_subr_first"),
        (62319, "ar_device_full_minus"),
        (62320, "ar_device_full_last"),
        (62321, "ar_device_subr_first"),
    ),
    "float32": (
        (30391, "ar_ut_full_minus"),
        (30392, "ar_ut_full_last"),
        (30393, "ar_ut_subr_first"),
        (31415, "ar_device_full_minus"),
        (31416, "ar_device_full_last"),
        (31417, "ar_device_subr_first"),
    ),
}

VALUE_CLASSES = (
    "zero",
    "one",
    "minus_one",
    "positive",
    "negative",
    "signed_unit",
    "signed_wide",
    "finite_high",
    "min_normal",
    "min_subnormal",
)


@dataclass(frozen=True)
class Profile:
    n: int
    c: int
    r: int
    r_boundary: str


def _r_boundaries(dtype):
    values = (
        COMMON_LOW_R
        + ARA_R_FACTOR_BOUNDARIES[dtype]
        + MID_R
        + AR_FULL_LOAD_BOUNDARIES[dtype]
        + LARGE_R
    )
    if len(values) != CASES_PER_COMBINATION:
        raise AssertionError(f"expected 50 R profiles, got {len(values)}")
    return values


def _profiles(dtype):
    # Large C values pair with small R values; every required boundary remains
    # runnable while the full tensor stays below MAX_INPUT_ELEMENTS.
    c_values = list(reversed(C_BOUNDARIES))
    c_values.extend((1, 2, 3)[index % 3] for index in range(50 - len(c_values)))
    n_values = list(N_BOUNDARIES) + list(N_BOUNDARIES)
    n_values.extend((1, 2, 3)[index % 3] for index in range(50 - len(n_values)))

    profiles = []
    for index, (r_value, r_label) in enumerate(_r_boundaries(dtype)):
        n_value = n_values[index]
        c_value = c_values[index]
        if r_value >= 65535:
            n_value = 1
            c_value = 1
        profile = Profile(n=n_value, c=c_value, r=r_value, r_boundary=r_label)
        if profile.n * profile.c * profile.r > MAX_INPUT_ELEMENTS:
            raise AssertionError(f"profile exceeds memory budget: {profile}")
        profiles.append(profile)
    return profiles


def _prime_factors(value):
    factors = []
    divisor = 2
    while divisor * divisor <= value:
        while value % divisor == 0:
            factors.append(divisor)
            value //= divisor
        divisor += 1
    if value > 1:
        factors.append(value)
    return factors


def _spatial_shape(r_value, axis_count, variant):
    if axis_count == 0:
        if r_value != 1:
            raise AssertionError("rank-2 ND requires R=1")
        return ()
    if variant % 3 == 0:
        return (r_value,) + (1,) * (axis_count - 1)
    if variant % 3 == 1:
        return (1,) * (axis_count - 1) + (r_value,)

    dims = [1] * axis_count
    for factor in reversed(_prime_factors(r_value)):
        target = min(range(axis_count), key=lambda index: (dims[index], index))
        dims[target] *= factor
    shift = variant % axis_count
    return tuple(dims[shift:] + dims[:shift])


def _shape_for(fmt, profile, case_index):
    if fmt == "ND":
        rank = 2 if case_index == 0 else 3 + (case_index - 1) % 6
        spatial = _spatial_shape(profile.r, rank - 2, case_index)
        shape = (profile.n, profile.c) + spatial
    elif fmt == "NCHW":
        spatial = _spatial_shape(profile.r, 2, case_index)
        shape = (profile.n, profile.c) + spatial
    elif fmt == "NHWC":
        spatial = _spatial_shape(profile.r, 2, case_index)
        shape = (profile.n,) + spatial + (profile.c,)
    elif fmt == "NCDHW":
        spatial = _spatial_shape(profile.r, 3, case_index)
        shape = (profile.n, profile.c) + spatial
    elif fmt == "NDHWC":
        spatial = _spatial_shape(profile.r, 3, case_index)
        shape = (profile.n,) + spatial + (profile.c,)
    else:
        raise AssertionError(f"unsupported format {fmt}")
    return shape


def _output_shape(fmt, input_shape):
    output = [1] * len(input_shape)
    output[0] = input_shape[0]
    c_axis = len(input_shape) - 1 if fmt in ("NHWC", "NDHWC") else 1
    output[c_axis] = input_shape[c_axis]
    return tuple(output)


def _value_range(dtype, value_class, r_value):
    ranges = {
        "zero": (0.0, 0.0),
        "one": (1.0, 1.0),
        "minus_one": (-1.0, -1.0),
        "positive": (0.25, 1.25),
        "negative": (-1.25, -0.25),
        "signed_unit": (-0.5, 0.5),
        "signed_wide": (-5.0, 5.0),
    }
    if value_class in ranges:
        return ranges[value_class]
    if value_class == "finite_high":
        if dtype == "float16":
            return (32752.0, 65504.0)
        high = min(1.0e18, math.sqrt(1.0e36 / r_value))
        return (high / 2.0, high)
    if value_class == "min_normal":
        value = 6.103515625e-05 if dtype == "float16" else 1.1754943508222875e-38
        return (-value, value)
    if value_class == "min_subnormal":
        value = 5.960464477539063e-08 if dtype == "float16" else 1.401298464324817e-45
        return (-value, value)
    raise AssertionError(f"unknown value class {value_class}")


def _distribution(case_index):
    # Five blocks of ten cases: each block has 5 uniform + 5 normal.  For any
    # value class, the distribution alternates between blocks (3:2 or 2:3).
    return "uniform" if ((case_index % 10) + (case_index // 10)) % 2 == 0 else "normal"


def _boundary_tags(profile):
    tags = [profile.r_boundary]
    if profile.n in N_BOUNDARIES:
        tags.append(f"n{profile.n}")
    if profile.c in C_BOUNDARIES:
        tags.append(f"c{profile.c}")
    return tags


def _make_row(fmt, dtype, case_index, profile):
    input_shape = _shape_for(fmt, profile, case_index)
    output_shape = _output_shape(fmt, input_shape)
    distribution = _distribution(case_index)
    value_class = VALUE_CLASSES[case_index % len(VALUE_CLASSES)]
    value_range = _value_range(dtype, value_class, profile.r)
    path = "AR" if fmt in AR_FORMATS else "ARA"
    dtype_tag = "f16" if dtype == "float16" else "f32"
    testcase_name = (
        f"itrv2_l1_{fmt.lower()}_{dtype_tag}_{case_index:03d}_"
        f"{distribution}_{profile.r_boundary}_s{SEED}"
    )
    tags = ",".join(_boundary_tags(profile))
    remark = (
        f"L1;path={path};rank={len(input_shape)};distribution={distribution};"
        f"value={value_class};boundaries={tags}"
    )
    return {
        "testcase_name": testcase_name,
        "network_name": "UNKNOWN",
        "op_name": "in_training_reduce_v2",
        "input_shapes": repr((input_shape,)),
        "input_dtypes": repr((dtype,)),
        "input_formats": repr((fmt,)),
        "output_shapes": repr((output_shape, output_shape)),
        "output_dtypes": repr(("float32", "float32")),
        "output_formats": repr(("ND", "ND")),
        "input_ori_shapes": repr((input_shape,)),
        "input_ori_formats": repr((fmt,)),
        "output_ori_shapes": repr((output_shape, output_shape)),
        "output_ori_formats": repr(("ND", "ND")),
        "attributes": "{}",
        "input_data_ranges": repr((value_range,)),
        "precision_tolerances": repr((TOLERANCE, TOLERANCE)),
        "absolute_precision": repr(TOLERANCE[0]),
        "output_inplace_indexes": "()",
        "output_shape_unknown_indexes": "()",
        "is_enabled": "True",
        "remark": remark,
        "soc_series": repr(("Ascend950",)),
        "priority": "1",
        "dump_file_prefix": "",
        "manual_input_binaries": "()",
        "manual_golden_binaries": "()",
    }


def _build_rows():
    rows = []
    for fmt in FORMATS:
        for dtype in DTYPES:
            for case_index, profile in enumerate(_profiles(dtype)):
                rows.append(_make_row(fmt, dtype, case_index, profile))
    return rows


def _literal(row, key):
    # Generated values contain only tuples/scalars.  JSON report construction
    # does not execute external CSV, so eval remains intentionally avoided.
    import ast

    return ast.literal_eval(row[key])


def _validate(rows):
    expected_total = len(FORMATS) * len(DTYPES) * CASES_PER_COMBINATION
    if len(rows) != expected_total:
        raise AssertionError(f"expected {expected_total} rows, got {len(rows)}")
    names = [row["testcase_name"] for row in rows]
    if len(set(names)) != len(names):
        raise AssertionError("duplicate testcase_name")

    groups = defaultdict(list)
    for row in rows:
        fmt = _literal(row, "input_formats")[0]
        dtype = _literal(row, "input_dtypes")[0]
        input_shape = _literal(row, "input_shapes")[0]
        output_shapes = _literal(row, "output_shapes")
        output_dtypes = _literal(row, "output_dtypes")
        output_formats = _literal(row, "output_formats")
        origin_shape = _literal(row, "input_ori_shapes")[0]
        origin_fmt = _literal(row, "input_ori_formats")[0]
        expected_output = _output_shape(fmt, input_shape)

        if input_shape != origin_shape or fmt != origin_fmt:
            raise AssertionError(f"origin/storage mismatch in {row['testcase_name']}")
        if output_shapes != (expected_output, expected_output):
            raise AssertionError(f"bad output shape in {row['testcase_name']}")
        if output_dtypes != ("float32", "float32") or output_formats != ("ND", "ND"):
            raise AssertionError(f"bad fixed output contract in {row['testcase_name']}")
        if math.prod(input_shape) > MAX_INPUT_ELEMENTS:
            raise AssertionError(f"input too large in {row['testcase_name']}")
        if fmt in ("NCHW", "NHWC") and len(input_shape) != 4:
            raise AssertionError(f"bad rank for {fmt}")
        if fmt in ("NCDHW", "NDHWC") and len(input_shape) != 5:
            raise AssertionError(f"bad rank for {fmt}")
        if fmt == "ND" and not 2 <= len(input_shape) <= 8:
            raise AssertionError("bad ND rank")
        groups[(fmt, dtype)].append(row)

    for (fmt, dtype), group in groups.items():
        if len(group) != CASES_PER_COMBINATION:
            raise AssertionError(f"{fmt}/{dtype} has {len(group)} rows")
        profiles = _profiles(dtype)
        if not set(N_BOUNDARIES).issubset(profile.n for profile in profiles):
            raise AssertionError(f"missing N boundary in {fmt}/{dtype}")
        if not set(C_BOUNDARIES).issubset(profile.c for profile in profiles):
            raise AssertionError(f"missing C boundary in {fmt}/{dtype}")
        expected_r = {value for value, _ in _r_boundaries(dtype)}
        if expected_r != {profile.r for profile in profiles}:
            raise AssertionError(f"missing R boundary in {fmt}/{dtype}")

    distribution_counts = Counter(
        "normal" if "_normal_" in row["testcase_name"] else "uniform" for row in rows
    )
    if distribution_counts != Counter({"normal": 250, "uniform": 250}):
        raise AssertionError(f"unbalanced distributions: {distribution_counts}")


def _report(rows):
    combination_counts = Counter()
    format_counts = Counter()
    dtype_counts = Counter()
    path_counts = Counter()
    rank_counts = defaultdict(Counter)
    distribution_counts = Counter()
    value_class_counts = Counter()
    max_elements = 0
    for row in rows:
        fmt = _literal(row, "input_formats")[0]
        dtype = _literal(row, "input_dtypes")[0]
        shape = _literal(row, "input_shapes")[0]
        combination_counts[f"{fmt}/{dtype}"] += 1
        format_counts[fmt] += 1
        dtype_counts[dtype] += 1
        path_counts["AR" if fmt in AR_FORMATS else "ARA"] += 1
        rank_counts[fmt][str(len(shape))] += 1
        distribution = "normal" if "_normal_" in row["testcase_name"] else "uniform"
        distribution_counts[distribution] += 1
        value_class = row["remark"].split("value=", 1)[1].split(";", 1)[0]
        value_class_counts[value_class] += 1
        max_elements = max(max_elements, math.prod(shape))

    return {
        "suite": "in_training_reduce_v2 Ascend950 TTK L1 generalization",
        "seed": SEED,
        "total_cases": len(rows),
        "cases_per_format_dtype": dict(sorted(combination_counts.items())),
        "format_counts": dict(sorted(format_counts.items())),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "expected_tiling_path_counts": dict(sorted(path_counts.items())),
        "rank_counts_by_format": {
            fmt: dict(sorted(counts.items(), key=lambda item: int(item[0])))
            for fmt, counts in sorted(rank_counts.items())
        },
        "input_distribution_counts": dict(sorted(distribution_counts.items())),
        "input_value_class_counts": dict(sorted(value_class_counts.items())),
        "required_n_boundaries_per_combination": list(N_BOUNDARIES),
        "required_c_boundaries_per_combination": list(C_BOUNDARIES),
        "required_r_boundaries_per_dtype": {
            dtype: [value for value, _ in _r_boundaries(dtype)] for dtype in DTYPES
        },
        "fixed_output_contract": {
            "dtypes": ["float32", "float32"],
            "formats": ["ND", "ND"],
            "keepdims": True,
        },
        "maximum_input_elements": max_elements,
        "input_element_budget": MAX_INPUT_ELEMENTS,
        "precision_tolerance_per_output": {
            "atol": TOLERANCE[0],
            "rtol": TOLERANCE[1],
        },
        "normal_input_hook": "tests/assets/golden.py::INTrainingReduceV2KernelSpec.customize_inputs",
        "intentional_exclusions": [
            "zero-sized/negative shapes are expected-failure host UT cases, not L1 precision cases",
            "NaN/Inf propagation belongs to a separate L2 special-value suite",
            "AR grouped sub-R beyond about 2.5e8 elements is host-UT covered because one runnable row needs about 1 GiB",
        ],
    }


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=script_dir / "ttk_in_training_reduce_v2_generalization_500.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=script_dir
        / "ttk_in_training_reduce_v2_generalization_500_coverage.json",
    )
    args = parser.parse_args()

    rows = _build_rows()
    _validate(rows)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with args.report.open("w", encoding="utf-8") as report_file:
        json.dump(_report(rows), report_file, indent=2, sort_keys=True)
        report_file.write("\n")
    print(f"generated {len(rows)} cases: {args.csv}")
    print(f"coverage report: {args.report}")


if __name__ == "__main__":
    main()
