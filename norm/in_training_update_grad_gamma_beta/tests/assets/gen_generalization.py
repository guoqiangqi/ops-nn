#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate deterministic public and internal-observation TTK cases."""

import csv
import random
import sys
from pathlib import Path


HEADER = [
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
]

MASTER_SEED = 20260815
FULL_CASE_COUNT = 1000
LOW_CASE_COUNT = 24
GEIR_CASE_COUNT = 50
PRECISION_CASE_COUNT = 100
CONTRACT_CASE_COUNT = 100
PERFORMANCE_CASE_COUNT = 200
DFX_CASE_NAMES = [
    "zero",
    "nan",
    "single_inf",
    "mixed_inf",
    "finite_pattern",
    "subnormal",
    "cancellation",
    "gamma_zero_beta_pattern",
    "finite_overflow",
]
MAX_CASE_BYTES = 128 * 1024 * 1024
MAX_LARGE_CASE_BYTES = 1024 * 1024 * 1024
PUBLIC_FORMATS = ["NCHW", "NHWC"]
OPERATOR_ROOT = Path(__file__).resolve().parents[2]

# Keep the original 1000-case corpus stable.  These additive suites target
# implementation-derived boundaries that are easy to miss when sampling only
# the public shape axes.  The large suite has its own conservative 1 GiB cap so
# it is runnable on a 32 GiB host without weakening the declared contract.
NORMAL_SUPPLEMENT_CASES = [
    ((4094, 1, 1, 1), "NCHW", "rows_4095_sub"),
    ((4095, 1, 1, 1), "NHWC", "rows_4095_exact"),
    ((4096, 1, 1, 1), "NCHW", "rows_4095_tail"),
    ((4097, 1, 1, 1), "NHWC", "rows_4095_multi_tail"),
    ((7, 1, 1, 440), "NCHW", "cores_56_sub"),
    ((7, 1, 1, 441), "NHWC", "cores_56_enter"),
    ((7, 1, 1, 448), "NCHW", "cores_56_exact_blocks"),
    ((7, 1, 1, 449), "NHWC", "cores_56_remainder"),
    ((7, 1, 1, 56), "NCHW", "cores_8_sub"),
    ((7, 1, 1, 57), "NHWC", "cores_8_enter"),
    ((7, 1, 1, 64), "NCHW", "cores_8_exact_blocks"),
    ((7, 1, 1, 65), "NHWC", "cores_8_remainder"),
    ((7, 1, 1, 120), "NCHW", "cores_16_sub"),
    ((7, 1, 1, 121), "NHWC", "cores_16_enter"),
    ((7, 1, 1, 128), "NCHW", "cores_16_exact_blocks"),
    ((7, 1, 1, 129), "NHWC", "cores_16_remainder"),
    ((7, 1, 1, 504), "NCHW", "cores_64_sub"),
    ((7, 1, 1, 505), "NHWC", "cores_64_enter"),
    ((7, 1, 1, 512), "NCHW", "cores_64_exact_blocks"),
    ((7, 1, 1, 513), "NHWC", "cores_64_remainder"),
    ((7, 1, 1, 568), "NCHW", "cores_72_sub"),
    ((7, 1, 1, 569), "NHWC", "cores_72_enter"),
    ((7, 1, 1, 576), "NCHW", "cores_72_exact_blocks"),
    ((7, 1, 1, 577), "NHWC", "cores_72_remainder"),
    ((3, 1, 1, 3583), "NCHW", "vreg_per_core_sub"),
    ((3, 1, 1, 3584), "NHWC", "vreg_per_core_exact"),
    ((3, 1, 1, 3585), "NCHW", "vreg_per_core_tail"),
]

LARGE_SHAPE_CASES = [
    ((2, 1, 1, 696191), "NCHW", "tile_per_core_sub"),
    ((1, 1, 1, 696192), "NHWC", "tile_per_core_exact"),
    ((1, 1, 1, 696193), "NCHW", "tile_per_core_tail"),
    ((1, 1, 1, 1392384), "NHWC", "tile_two_exact"),
    ((1, 1, 1, 1392391), "NCHW", "tile_two_tail"),
    ((1, 1048576, 1, 1), "NCHW", "axis_d1_large"),
    ((2, 1, 1048576, 1), "NHWC", "axis_d2_large"),
    ((2, 1, 1, 1048577), "NCHW", "axis_d3_large_tail"),
    ((8190, 1, 1, 1), "NCHW", "rows_two_exact"),
    ((65536, 1, 1, 1), "NHWC", "axis_n_large"),
    ((131040, 1, 1, 1), "NCHW", "rows_far_exact"),
    ((48, 1, 1, 262143), "NCHW", "large_n_x_output"),
    ((1, 1, 1, 22278151), "NHWC", "tile_far_tail"),
]


SYSTEMATIC_SHAPES = [
    (1, 1, 1, 1),
    (2, 1, 1, 1),
    (3, 1, 1, 7),
    (7, 1, 1, 8),
    (8, 1, 1, 9),
    (31, 1, 1, 63),
    (64, 1, 1, 64),
    (65, 1, 1, 65),
    (257, 1, 1, 127),
    (2, 1, 1, 647),
    (2, 1, 1, 648),
    (2, 1, 1, 649),
    (3, 2, 5, 7),
    (4, 4, 8, 8),
    (16, 16, 8, 8),
    (1024, 3, 5, 7),
]

N_MENU = [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 257, 513, 1024]
AXIS1_MENU = [1, 2, 3, 4, 5, 7, 8, 16, 31]
AXIS2_MENU = [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32]
AXIS3_MENU = [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 257, 647, 648, 649]
RANGES = [
    "((-1, 1), (-1, 1))",
    "((-100, 100), (-100, 100))",
    "((-0.001, 0.001), (-0.001, 0.001))",
    # Cover both signs at large FP32 magnitudes without generating an ill-conditioned
    # random cancellation problem: gamma is nonnegative and beta is nonpositive.
    "((0, 1e30), (-1e30, 0))",
    "((-1e-30, 1e-30), (-1e-30, 1e-30))",
]


def _elements(shape):
    result = 1
    for dim in shape:
        result *= dim
    return result


def _fits(shape):
    output_shape = (1,) + shape[1:]
    total_elements = 2 * _elements(shape) + 2 * _elements(output_shape)
    return total_elements * 4 <= MAX_CASE_BYTES


def _row(index, shape, tensor_format, value_range, scope="gen"):
    output_shape = (1,) + shape[1:]
    input_shapes = [list(shape), list(shape)]
    output_shapes = [list(output_shape), list(output_shape)]
    tag = f"{tensor_format.lower()}_f32"
    return [
        f"in_training_update_grad_gamma_beta_{scope}{index:04d}_{tag}",
        "UNKNOWN",
        "in_training_update_grad_gamma_beta",
        repr(input_shapes),
        repr(["float32", "float32"]),
        repr([tensor_format, tensor_format]),
        repr(output_shapes),
        repr(["float32", "float32"]),
        repr([tensor_format, tensor_format]),
        repr(input_shapes),
        repr([tensor_format, tensor_format]),
        repr(output_shapes),
        repr([tensor_format, tensor_format]),
        "{}",
        value_range,
        "((0.0001, 0.0001), (0.0001, 0.0001))",
        "(0.0001, 0.0001)",
        "()",
        "()",
        "1",
        f"tiling_key=0; {'public' if tensor_format in PUBLIC_FORMATS else 'internal observation'} {tensor_format}",
        "",
        "",
        "",
        "()",
        "()",
    ]


def generate():
    rng = random.Random(MASTER_SEED)
    cases = []
    seen = set()
    for shape in SYSTEMATIC_SHAPES:
        for tensor_format in PUBLIC_FORMATS:
            case = (shape, tensor_format)
            if _fits(shape) and case not in seen:
                seen.add(case)
                cases.append(case)

    while len(cases) < FULL_CASE_COUNT:
        shape = (
            rng.choice(N_MENU),
            rng.choice(AXIS1_MENU),
            rng.choice(AXIS2_MENU),
            rng.choice(AXIS3_MENU),
        )
        tensor_format = PUBLIC_FORMATS[len(cases) % len(PUBLIC_FORMATS)]
        case = (shape, tensor_format)
        if case in seen or not _fits(shape):
            continue
        seen.add(case)
        cases.append(case)

    return [
        _row(index, shape, tensor_format, RANGES[index % len(RANGES)])
        for index, (shape, tensor_format) in enumerate(cases)
    ]


def _generate_dfx_rows():
    rows = []
    for index, case_name in enumerate(DFX_CASE_NAMES):
        if case_name == "cancellation":
            shape = (257, 1, 1, 65)
        elif case_name == "finite_overflow":
            shape = (2, 1, 1, 64)
        else:
            shape = (3, 2, 2, 4)
        row = _row(index, shape, "NCHW", "((-1, 1), (-1, 1))", scope="dfx")
        row[0] = f"in_training_update_grad_gamma_beta_dfx_{case_name}"
        row[20] = f"tiling_key=0; exact DFX input: {case_name}"
        rows.append(row)
    return rows


def _generate_contract_rows(rows):
    selected = [
        list(row) for row in _select_cross_check_rows(rows, CONTRACT_CASE_COUNT)
    ]
    for row in selected:
        row[20] += "; exact_contract=true"
    return selected


def _generate_internal_observation_rows():
    shapes = [
        (1, 1, 1, 1, 1, 16),
        (2, 1, 1, 1, 1, 16),
        (7, 2, 3, 5, 7, 16),
        (65, 1, 1, 1, 9, 16),
        (257, 2, 1, 3, 5, 16),
        (3, 4, 8, 8, 8, 16),
        (31, 1, 2, 4, 63, 16),
        (1024, 1, 1, 1, 1, 16),
    ]
    return [
        _row(
            index, shape, "NDC1HWC0", RANGES[index % len(RANGES)], scope="internal_ndc"
        )
        for index, shape in enumerate(shapes)
    ]


def _generate_supplement_rows(case_specs, scope, max_case_bytes=MAX_CASE_BYTES):
    rows = []
    for index, (shape, tensor_format, profile) in enumerate(case_specs):
        output_shape = (1,) + shape[1:]
        case_bytes = 8 * (_elements(shape) + _elements(output_shape))
        if case_bytes > max_case_bytes:
            raise ValueError(f"{scope} case exceeds {max_case_bytes} bytes: {shape}")
        row = _row(
            index,
            shape,
            tensor_format,
            RANGES[index % len(RANGES)],
            scope=scope,
        )
        row[0] = (
            f"in_training_update_grad_gamma_beta_{scope}_{profile}_"
            f"{tensor_format.lower()}_f32"
        )
        row[20] = (
            f"tiling_key=0; public {tensor_format}; additive R7 profile={profile}; "
            f"seed={MASTER_SEED}"
        )
        rows.append(row)
    return rows


def _select_evenly(rows, count):
    """Select deterministic coverage across the complete shape/range sequence."""
    if count == 1:
        return rows[:1]
    return [
        rows[round(index * (len(rows) - 1) / (count - 1))] for index in range(count)
    ]


def _select_cross_check_rows(rows, count):
    """Select cross-check cases whose FP32 RMSE square remains representable.

    The functional full set retains the one-sided 1e30 ranges.  TTK cross_check
    currently squares differences in FP32, so those values can overflow the
    comparator's RMSE even when the NPU result exactly matches the FP64 golden.
    """
    representable_rows = [row for row in rows if "1e30" not in row[14]]
    return _select_evenly(representable_rows, count)


def _resolve_under_operator(path):
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(OPERATOR_ROOT)
    except ValueError as error:
        raise ValueError(
            f"output path must stay under operator root: {OPERATOR_ROOT}"
        ) from error
    return resolved


def _write(path, rows):
    safe_path = _resolve_under_operator(path)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    with safe_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)


def main():
    output_dir = _resolve_under_operator(
        sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "../st/arch35"
    )
    rows = generate()
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_full.csv",
        rows,
    )
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_low.csv",
        rows[:LOW_CASE_COUNT],
    )
    _write(
        output_dir / "ttk_geir_in_training_update_grad_gamma_beta.csv",
        _select_cross_check_rows(rows, GEIR_CASE_COUNT),
    )
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_precision.csv",
        _select_cross_check_rows(rows, PRECISION_CASE_COUNT),
    )
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_contract.csv",
        _generate_contract_rows(rows),
    )
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_performance.csv",
        _select_evenly(rows, PERFORMANCE_CASE_COUNT),
    )
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_dfx.csv",
        _generate_dfx_rows(),
    )
    internal_rows = _generate_internal_observation_rows()
    _write(
        output_dir
        / "ttk_kernel_in_training_update_grad_gamma_beta_internal_ndc_observation.csv",
        internal_rows,
    )
    normal_supplement_rows = _generate_supplement_rows(
        NORMAL_SUPPLEMENT_CASES, "r7_normal"
    )
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_r7_normal.csv",
        normal_supplement_rows,
    )
    large_shape_rows = _generate_supplement_rows(
        LARGE_SHAPE_CASES, "r7_large", max_case_bytes=MAX_LARGE_CASE_BYTES
    )
    _write(
        output_dir / "ttk_kernel_in_training_update_grad_gamma_beta_r7_large.csv",
        large_shape_rows,
    )
    print(
        f"generated full={len(rows)}, low={LOW_CASE_COUNT}, geir={GEIR_CASE_COUNT}, "
        f"precision={PRECISION_CASE_COUNT}, contract={CONTRACT_CASE_COUNT}, "
        f"performance={PERFORMANCE_CASE_COUNT}, "
        f"dfx={len(DFX_CASE_NAMES)}, internal_observation={len(internal_rows)}, "
        f"r7_normal={len(normal_supplement_rows)}, r7_large={len(large_shape_rows)}, "
        f"seed={MASTER_SEED}"
    )


if __name__ == "__main__":
    main()
