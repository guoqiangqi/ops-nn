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
"""Generate and validate the exact-500 MVNV2 formal ST inventory."""

import argparse
import ast
import csv
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path

from route_attribution import attribute
from route_attribution import verify as verify_routes

FACTORS = {
    "dtype": ("float16", "float32"),
    "storage": ("NCHW", "dense_ND"),
    "shape_class": (
        "empty",
        "one",
        "small_2_1024",
        "medium_1025_1M",
        "large_1M_16M",
        "huge_gt_16M",
    ),
    "axes_variant": (
        "absent",
        "explicit_empty",
        "canonical_023",
        "single_0",
        "single_1",
        "single_2",
        "single_3",
        "negative_spelling",
        "unsorted_set",
        "duplicate_set",
        "all_four_0123",
    ),
    "eps_class": (
        "absent_default",
        "explicit_1e-9",
        "zero",
        "subnormal_1e-30",
        "small_1e-6",
        "one",
        "large_1e8",
        "dtype_max",
    ),
    "value_class": (
        "empty",
        "uniform_random",
        "positive_finite",
        "negative_finite",
        "mixed_sign",
        "all_zero",
        "constant_finite",
        "signed_zero",
        "subnormal_window",
        "extreme_max_min",
        "contains_nan",
        "contains_inf",
        "mixed_finite_nonfinite",
        "cancellation_sensitive",
    ),
}
SPECIAL_VALUES = FACTORS["value_class"][5:14]
CRITICAL_EPS = ("zero", "subnormal_1e-30", "dtype_max", "absent_default")
SUITE_COUNTS = {
    "main": 246,
    "boundary": 161,
    "geir": 15,
    "exception": 62,
    "geir_exception": 16,
}
FIELDS = (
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
EXCEPTION_FIELDS = FIELDS + (
    "dyn_input_shapes",
    "is_error",
    "expected_stage",
    "expected_status",
    "expected_log_code",
    "expected_diagnostic",
    "constructibility",
    "alternative_witness",
)
GEIR_FIELDS = FIELDS + ("dyn_input_shapes",)


def _resolve_root(value):
    root = Path(value).resolve()
    candidates = [root, root / "norm/mvn_v2/tests/st/arch35", root / "mvnv2/测试用例"]
    for candidate in candidates:
        if (candidate / "ttk_kernel_mvn_v2_st.csv").exists() or (
            candidate / "功能性能"
        ).is_dir():
            return candidate
    raise RuntimeError(f"cannot identify MVNV2 suite layout below {root}")


def _paths(root):
    if (root / "功能性能").is_dir():
        return {
            "main": root / "功能性能/ttk_kernel_mvn_v2_st.csv",
            "boundary": root / "边界数值/ttk_kernel_mvn_v2_boundary_st.csv",
            "exception": root / "异常校验/ttk_kernel_mvn_v2_exception_st.csv",
            "geir": root / "GEIR/ttk_geir_mvn_v2_st.csv",
            "geir_exception": root / "GEIR/ttk_geir_mvn_v2_exception_st.csv",
        }
    return {
        name: root / filename
        for name, filename in {
            "main": "ttk_kernel_mvn_v2_st.csv",
            "boundary": "ttk_kernel_mvn_v2_boundary_st.csv",
            "exception": "ttk_kernel_mvn_v2_exception_st.csv",
            "geir": "ttk_geir_mvn_v2_st.csv",
            "geir_exception": "ttk_geir_mvn_v2_exception_st.csv",
        }.items()
    }


def _tensor(value):
    return repr((tuple(value),))


def _one(value):
    return repr((value,))


def _axes_value(level):
    return {
        "absent": None,
        "explicit_empty": [],
        "canonical_023": [0, 2, 3],
        "single_0": [0],
        "single_1": [1],
        "single_2": [2],
        "single_3": [3],
        "negative_spelling": [-4, -2, -1],
        "unsorted_set": [3, 0, 2],
        "duplicate_set": [0, 0, 2, 3],
        "all_four_0123": [0, 1, 2, 3],
    }[level]


def _eps_value(level, dtype):
    return {
        "absent_default": None,
        "explicit_1e-9": 1e-9,
        "zero": 0.0,
        "subnormal_1e-30": 1e-30,
        "small_1e-6": 1e-6,
        "one": 1.0,
        "large_1e8": 1e8,
        "dtype_max": 65504.0 if dtype == "float16" else 3.4028235e38,
    }[level]


def _attributes(axes_level, eps_level, dtype):
    attrs = {}
    eps = _eps_value(eps_level, dtype)
    axes = _axes_value(axes_level)
    if eps is not None:
        attrs["eps"] = eps
    if axes is not None:
        attrs["axes"] = axes
    return repr(attrs)


def _shape(level, serial=0):
    choices = {
        "empty": ((0, 3, 4, 5), (2, 0, 4, 5), (2, 3, 0, 5), (2, 3, 4, 0)),
        "one": ((1, 1, 1, 1),),
        "small_2_1024": ((1, 1, 1, 2), (2, 3, 4, 5), (1, 4, 8, 16), (4, 4, 4, 4)),
        "medium_1025_1M": (
            (2, 16, 32, 32),
            (8, 16, 32, 32),
            (1, 4096, 1, 16),
            (32, 32, 16, 16),
        ),
        "large_1M_16M": ((16, 64, 128, 128), (32, 64, 64, 64), (64, 32, 64, 64)),
        "huge_gt_16M": ((1, 1, 4096, 4097), (3, 128, 256, 256), (65, 64, 64, 64)),
    }
    values = choices[level]
    return values[serial % len(values)]


def _data_range(level, dtype):
    maximum = 65504.0 if dtype == "float16" else 3.4028235e38
    tiny = 5.96046448e-8 if dtype == "float16" else 1.40129846e-45
    return {
        "empty": (-1, 1),
        "uniform_random": (-4, 4),
        "positive_finite": (0.125, 5),
        "negative_finite": (-5, -0.125),
        "mixed_sign": (-5, 5),
        "all_zero": (0.0, 0.0),
        "constant_finite": (3.5, 3.5),
        "signed_zero": (-0.0, -0.0),
        "subnormal_window": (tiny, tiny * 4, tiny, tiny * 4),
        "extreme_max_min": (-maximum, maximum, -maximum, maximum),
        "contains_nan": (-1, 1, float("nan")),
        "contains_inf": (-1, 1, float("inf"), -float("inf")),
        "mixed_finite_nonfinite": (-1, 1, float("nan"), float("inf"), -float("inf")),
        "cancellation_sensitive": (
            (1000.0, 1001.0, 1000.0, 1001.0)
            if dtype == "float16"
            else (1e8, 1e8 + 16, 1e8, 1e8 + 16)
        ),
    }[level]


def _base_row(
    name,
    shape,
    dtype,
    storage,
    attrs,
    data_range,
    remark="",
    output_shape=None,
    output_dtype=None,
    output_storage=None,
    dyn_shape=None,
    input_storage=None,
    input_ori="NCHW",
    output_ori="NCHW",
):
    storage_format = "ND" if storage == "dense_ND" else "NCHW"
    input_storage = storage_format if input_storage is None else input_storage
    output_shape = shape if output_shape is None else output_shape
    output_dtype = dtype if output_dtype is None else output_dtype
    output_storage = storage_format if output_storage is None else output_storage
    row = {field: "" for field in FIELDS}
    row.update(
        {
            "testcase_name": name,
            "network_name": "UNKNOWN",
            "op_name": "mvnv2",
            "input_shapes": _tensor(shape),
            "input_dtypes": _one(dtype),
            "input_formats": _one(input_storage),
            "output_shapes": _tensor(output_shape),
            "output_dtypes": _one(output_dtype),
            "output_formats": _one(output_storage),
            "input_ori_shapes": _tensor(shape),
            "input_ori_formats": _one(input_ori),
            "output_ori_shapes": _tensor(output_shape),
            "output_ori_formats": _one(output_ori),
            "attributes": attrs,
            "input_data_ranges": _tensor(data_range),
            "output_inplace_indexes": "()",
            "output_shape_unknown_indexes": "()",
            "is_enabled": "True",
            "remark": remark,
            "priority": "0",
            "manual_input_binaries": "()",
            "manual_golden_binaries": "()",
        }
    )
    if dyn_shape is not None:
        row["dyn_input_shapes"] = _tensor(dyn_shape) if dyn_shape else "()"
    return row


def _factor_legal(values):
    data = dict(zip(FACTORS, values))
    return (data["shape_class"] == "empty") == (data["value_class"] == "empty")


def _shape_class(shape):
    if any(dim == 0 for dim in shape):
        return "empty"
    numel = math.prod(shape)
    if numel == 1:
        return "one"
    if numel <= 1024:
        return "small_2_1024"
    if numel <= 1048576:
        return "medium_1025_1M"
    if numel <= 16777216:
        return "large_1M_16M"
    return "huge_gt_16M"


def _derive_factors(row):
    shape = ast.literal_eval(row["input_shapes"])[0]
    dtype = ast.literal_eval(row["input_dtypes"])[0]
    input_format = ast.literal_eval(row["input_formats"])[0]
    input_ori = ast.literal_eval(row["input_ori_formats"])[0]
    if (
        dtype not in FACTORS["dtype"]
        or input_ori != "NCHW"
        or input_format not in ("NCHW", "ND")
    ):
        return None
    attrs = ast.literal_eval(row["attributes"])
    axes = attrs.get("axes")
    axes_level = next(
        (level for level in FACTORS["axes_variant"] if _axes_value(level) == axes), None
    )
    if axes_level is None:
        return None
    eps = attrs.get("eps")
    eps_level = next(
        (level for level in FACTORS["eps_class"] if _eps_value(level, dtype) == eps),
        None,
    )
    if eps_level is None:
        return None
    shape_level = _shape_class(shape)
    if shape_level == "empty":
        value_level = "empty"
    else:
        value_level = next(
            (
                level
                for level in FACTORS["value_class"]
                if level != "empty"
                and _tensor(_data_range(level, dtype)) == row["input_data_ranges"]
            ),
            None,
        )
    if value_level is None:
        return None
    return {
        "dtype": dtype,
        "storage": "dense_ND" if input_format == "ND" else "NCHW",
        "shape_class": shape_level,
        "axes_variant": axes_level,
        "eps_class": eps_level,
        "value_class": value_level,
    }


def _requirements():
    required = set()
    keys = tuple(FACTORS)
    for left, right in itertools.combinations(keys, 2):
        for a, b in itertools.product(FACTORS[left], FACTORS[right]):
            if {left, right} == {"shape_class", "value_class"} and (
                (a == "empty") != (b == "empty")
            ):
                continue
            required.add(("pair", left, a, right, b))
    for values in itertools.product(
        FACTORS["dtype"], FACTORS["shape_class"], FACTORS["axes_variant"]
    ):
        required.add(("T1",) + values)
    for values in itertools.product(
        FACTORS["dtype"], FACTORS["axes_variant"], SPECIAL_VALUES
    ):
        required.add(("T2c",) + values)
    for values in itertools.product(FACTORS["dtype"], CRITICAL_EPS, SPECIAL_VALUES):
        required.add(("T3c",) + values)
    return required


def _covered(values):
    data = dict(zip(FACTORS, values))
    result = set()
    for left, right in itertools.combinations(FACTORS, 2):
        result.add(("pair", left, data[left], right, data[right]))
    result.add(("T1", data["dtype"], data["shape_class"], data["axes_variant"]))
    if data["value_class"] in SPECIAL_VALUES:
        result.add(("T2c", data["dtype"], data["axes_variant"], data["value_class"]))
        if data["eps_class"] in CRITICAL_EPS:
            result.add(("T3c", data["dtype"], data["eps_class"], data["value_class"]))
    return result


def _directed_specs():
    return [
        ("empty", (0, 3, 4, 5), [0, 2, 3], "float32", "no_kernel"),
        ("tile_r2_fp16", (1, 2, 1, 16), [1], "float16", "ProcessTileR2Fp16"),
        ("tile_small_fp16", (2, 64, 32, 4), [1], "float16", "ProcessTileSmallRFp16"),
        ("tile_small_fp32", (2, 64, 32, 4), [1], "float32", "ProcessTileSmallR"),
        ("tile_work", (2, 65, 32, 4), [1], "float32", "ProcessTileWorkItem"),
        ("rara5", (200, 3, 200, 32), [0, 2], "float16", "ProcessRara5WorkItem"),
        ("tail_r2", (4, 1, 1, 2), [3], "float32", "ProcessTailR2"),
        ("trailing_a", (2, 16, 1, 264), [1], "float32", "ProcessTrailingATile"),
        ("flat_group", (1, 1, 1, 60002), [0, 2, 3], "float32", "ProcessFlatRGroup"),
        ("group_2d", (8, 20000, 1, 1), [1], "float32", "ProcessGroup2D"),
        ("group", (1, 1, 1, 41), [0, 2, 3], "float32", "ProcessGroup"),
        ("trailing_r7_fallback", (2, 7, 1, 264), [1], "float32", "ProcessTileSmallR"),
        ("trailing_r8", (2, 8, 1, 264), [1], "float32", "ProcessTrailingATile"),
        ("trailing_r234", (2, 234, 1, 264), [1], "float32", "ProcessTrailingATile"),
        (
            "trailing_r235_fallback",
            (2, 235, 1, 264),
            [1],
            "float32",
            "ProcessTileWorkItem",
        ),
        (
            "trailing_w260_fallback",
            (2, 16, 1, 260),
            [1],
            "float32",
            "ProcessTileSmallR",
        ),
        ("rara5_rows_below", (7, 3, 2857, 32), [0, 2], "float16", "ProcessGroup2D"),
        ("rara5_last_a65", (200, 3, 200, 65), [0, 2], "float16", "ProcessGroup2D"),
        (
            "rara5_split_excluded",
            (2000, 3, 600, 32),
            [0, 2],
            "float16",
            "ProcessGroup2D",
        ),
        ("group_r1000_pin", (1, 1, 1, 1000), [0, 2, 3], "float32", "ProcessGroup"),
    ]


def _baseline_records():
    specs = [
        ("mvnv2_baseline_kernel_fp32_default", (2, 3, 4, 5), "float32"),
        ("mvnv2_baseline_kernel_fp32_variant", (3, 3, 4, 5), "float32"),
        ("mvnv2_baseline_kernel_fp32_negative_dim", (2, 1, 4, 5), "float32"),
        ("mvnv2_baseline_kernel_fp32_rank", (1, 1, 1, 1), "float32"),
        ("mvnv2_baseline_kernel_fp16_2344", (2, 3, 4, 4), "float16"),
        ("mvnv2_baseline_kernel_fp16_2345", (2, 3, 4, 5), "float16"),
    ]
    records = []
    for name, shape, dtype in specs:
        row = _base_row(
            name,
            shape,
            dtype,
            "NCHW",
            repr({"eps": 1e-9, "axes": [0, 2, 3]}),
            (-1, 1),
            "proven exception baseline",
        )
        factors = _derive_factors(row)
        route = attribute(shape, [0, 2, 3], dtype).implementation
        records.append(
            {
                "row": row,
                "factors": factors,
                "route": route,
                "baseline": True,
                "requirements": ["MVN-107"],
            }
        )
    return records


def _success_records():
    keys = tuple(FACTORS)
    candidates = [
        values
        for values in itertools.product(*(FACTORS[key] for key in keys))
        if _factor_legal(values)
    ]
    required = _requirements()
    selected = []
    uncovered = set(required)
    while uncovered:
        best = max(
            candidates,
            key=lambda values: (
                len(_covered(values) & uncovered),
                tuple(map(str, values)),
            ),
        )
        gain = _covered(best) & uncovered
        if not gain:
            raise AssertionError(f"uncoverable obligations: {sorted(uncovered)[:5]}")
        selected.append(best)
        uncovered -= gain
        candidates.remove(best)
    directed_specs = _directed_specs()
    baselines = _baseline_records()
    generated_target = 407 - len(directed_specs) - len(baselines)
    while len(selected) < generated_target:
        counts = {
            dtype: sum(values[0] == dtype for values in selected)
            for dtype in FACTORS["dtype"]
        }
        target_dtype = min(FACTORS["dtype"], key=lambda dtype: (counts[dtype], dtype))
        index = next(
            index
            for index, values in enumerate(candidates)
            if values[0] == target_dtype
        )
        selected.append(candidates.pop(index))

    records = []
    for serial, values in enumerate(selected, 1):
        factor = dict(zip(keys, values))
        shape = _shape(factor["shape_class"], serial)
        axes = _axes_value(factor["axes_variant"])
        route = attribute(shape, axes, factor["dtype"]).implementation
        row = _base_row(
            f"mvnv2_formal_success_{serial:03d}",
            shape,
            factor["dtype"],
            factor["storage"],
            _attributes(factor["axes_variant"], factor["eps_class"], factor["dtype"]),
            _data_range(factor["value_class"], factor["dtype"]),
            f"factors={','.join(values)};route={route}",
        )
        records.append(
            {
                "row": row,
                "factors": factor,
                "route": route,
                "requirements": [
                    "MVN-117",
                    "MVN-118",
                    "MVN-119",
                    "MVN-120",
                    "MVN-121",
                    "MVN-124",
                    "MVN-125",
                ],
            }
        )

    for tag, shape, axes, dtype, expected in directed_specs:
        route = attribute(shape, axes, dtype).implementation
        if route != expected:
            raise AssertionError(
                f"directed route {tag}: expected {expected}, got {route}"
            )
        value_class = "empty" if 0 in shape else "constant_finite"
        data_range = (
            (1.0, 1.0) if tag == "group_r1000_pin" else _data_range(value_class, dtype)
        )
        row = _base_row(
            f"mvnv2_route_{tag}",
            shape,
            dtype,
            "NCHW",
            repr({"eps": 1e-9, "axes": axes}),
            data_range,
            f"directed route={route};threshold={tag}",
        )
        record = {
            "row": row,
            "route": route,
            "threshold": tag,
            "requirements": [
                "MVN-126",
                "MVN-127",
                "MVN-128",
                "MVN-129",
                "MVN-130",
                "MVN-131",
                "MVN-132",
            ],
        }
        factors = _derive_factors(row)
        if factors is not None:
            record["factors"] = factors
        else:
            record["coverage_excluded_reason"] = (
                "directed axes or value range is outside the frozen factor-level domain"
            )
        records.append(record)
    records.extend(baselines)
    if len(records) != 407:
        raise AssertionError(f"kernel success count must be 407, got {len(records)}")
    return records, required


def _geir_records():
    specs = [
        ((2, 3, 4, 5), "float32", [0, 2, 3], (), "static_fp32"),
        ((2, 4, 8, 16), "float16", [0, 2, 3], (), "static_fp16"),
        ((2, 3, 4, 8), "float32", [0, 2], (2, -1, 4, -1), "dynamic_hw"),
        ((4, 5, 7, 9), "float16", [2, 3], (-1, 5, -1, 9), "dynamic_nh"),
        ((8, 1, 16, 32), "float32", [-4, -2, -1], (), "negative_axes"),
        ((2, 7, 11, 13), "float16", [3, 0, 2], (), "unsorted_axes"),
        ((2, 3, 4, 5), "float32", [0, 0, 2, 3], (), "duplicate_axes"),
        ((0, 3, 4, 5), "float16", [0, 2, 3], (), "empty_n"),
        ((2, 0, 4, 5), "float32", [], (), "empty_c"),
        ((2, 3, 0, 5), "float16", [0, 1, 2, 3], (), "empty_h"),
        ((2, 3, 4, 0), "float32", [3], (), "empty_w"),
        ((1, 1, 1, 1), "float16", [0], (), "singleton"),
        ((32, 64, 64, 64), "float32", [0, 2, 3], (), "large"),
        ((1, 4096, 1, 16), "float16", [1], (), "tile_boundary"),
        ((2, 3, 4, 5), "float32", [1], (), "eps_max"),
    ]
    result = []
    for index, (shape, dtype, axes, dyn, tag) in enumerate(specs, 1):
        eps = 3.4028235e38 if tag == "eps_max" else 1e-9
        row = _base_row(
            f"mvnv2_geir_formal_{index:03d}_{tag}",
            shape,
            dtype,
            "NCHW",
            repr({"eps": eps, "axes": axes}),
            (0, 0) if 0 in shape else (-1, 1),
            tag,
            dyn_shape=dyn,
        )
        result.append(
            {
                "row": row,
                "route": "geir",
                "requirements": ["MVN-018", "MVN-111", "MVN-113", "MVN-123"],
            }
        )
    return result


def _failure_constraints():
    names = [f"rank_{rank}" for rank in (0, 1, 2, 3, 5, 6, 7, 8, 9)] + [
        "negative_dim",
        "int64_product_overflow",
    ]
    names += [
        f"dtype_{dtype}"
        for dtype in (
            "bfloat16",
            "bool",
            "complex128",
            "complex64",
            "complex32",
            "float64",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "int4",
            "uint1",
            "hifloat8",
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e8m0",
            "float4_e2m1",
            "float4_e1m2",
        )
    ]
    names += ["output_dtype_float16", "output_dtype_bfloat16"]
    names += [
        f"format_{fmt}"
        for fmt in (
            "FRACTAL_NZ",
            "FRACTAL_Z",
            "HWCN",
            "NC1HWC0",
            "NCDHW",
            "NCL",
            "NDC1HWC0",
            "NDHWC",
            "NHWC",
            "ND_LOGICAL",
        )
    ]
    names += [
        "output_format_conflict",
        "output_shape_conflict",
        "missing_x",
        "unknown_rank",
        "eps_negative",
        "eps_neg_inf",
        "eps_pos_inf",
        "eps_nan",
        "axes_pos_oob",
        "axes_neg_oob",
        "axes_mixed_oob",
        "axes_int64_extreme",
    ]
    if len(names) != 57:
        raise AssertionError(len(names))
    return names


def _failure_row(name, route="kernel", variant=0):
    shape, dtype, storage, axes, eps = (2, 3, 4, 5), "float32", "NCHW", [0, 2, 3], 1e-9
    output_shape, output_dtype, output_storage = shape, dtype, "NCHW"
    input_storage, input_ori, dyn_shape = None, "NCHW", None
    stage, diagnostic = (
        ("operator_tiling", "MVNV2") if route == "kernel" else ("ge_compile", "MVNV2")
    )
    constructibility, alternative_witness = "direct", ""
    if name.startswith("rank_"):
        rank = int(name.split("_")[1])
        shape = () if rank == 0 else (1,) * rank
        output_shape = shape
        diagnostic = "MVNV2 expects 4-D NCHW input"
    elif name == "negative_dim":
        shape = output_shape = (2, -1, 4, 5)
        stage = "ttk_parser"
        diagnostic = "shapelike value should not have negative dim"
        constructibility = "direct_parser"
    elif name == "int64_product_overflow":
        shape = output_shape = (3037000500, 3037000500, 1, 1)
        diagnostic = "input shape product overflows INT64"
        constructibility = "alternative_witness"
        alternative_witness = "registered Host tiling callback UT; tensor materialization is allocation-infeasible"
    elif name.startswith("dtype_"):
        dtype = output_dtype = name[6:]
        diagnostic = "input dtype"
    elif name.startswith("output_dtype_"):
        output_dtype = name[13:]
        diagnostic = "output dtype"
    elif name.startswith("format_"):
        illegal_format = "ND" if name == "format_ND_LOGICAL" else name[7:]
        input_storage = illegal_format
        input_ori = illegal_format
        diagnostic = "input origin format"
    elif name == "output_format_conflict":
        output_storage = "NHWC"
        diagnostic = "output format"
    elif name == "output_shape_conflict":
        output_shape = (2, 3, 4, 6)
        diagnostic = "output dim"
    elif name == "missing_x":
        stage = "ge_graph_validation"
        diagnostic = "required input x"
        constructibility = "alternative_witness"
        alternative_witness = (
            "registered ONNX parser callback UT "
            "OnnxMeanVarianceNormalizationPluginTest.RejectsMissingRequiredInput; "
            "CSV tensor fields are a disabled placeholder"
        )
    elif name == "unknown_rank":
        dyn_shape = (-2,)
        diagnostic = "dynamic rank is not supported"
        if route == "geir":
            stage = "ge_graph_validation"
            constructibility = "direct_geir"
        else:
            stage = "host_callback"
            constructibility = "alternative_witness"
            alternative_witness = (
                "registered callbacks: MvnV2Tiling.RejectsUnknownRankDescriptor rejects [-2]; "
                "MvnV2InferShape.propagates_unknown_rank_descriptor preserves [-2]"
            )
    elif name.startswith("eps_"):
        eps = {
            "eps_negative": -1.0,
            "eps_neg_inf": -float("inf"),
            "eps_pos_inf": float("inf"),
            "eps_nan": float("nan"),
        }[name]
        diagnostic = "eps must be a non-negative finite value"
    elif name.startswith("axes_"):
        axes = {
            "axes_pos_oob": [4],
            "axes_neg_oob": [-5],
            "axes_mixed_oob": [0, 4],
            "axes_int64_extreme": [9223372036854775807],
        }[name]
        diagnostic = "axes["
    if variant:
        shape = tuple(
            3 if index == 0 and dim > 0 else dim for index, dim in enumerate(shape)
        )
        output_shape = shape
    baseline = (
        "mvnv2_geir_formal_001_static_fp32"
        if route == "geir"
        else (
            "mvnv2_baseline_kernel_fp32_variant"
            if variant
            else "mvnv2_baseline_kernel_fp32_negative_dim"
            if name == "negative_dim"
            else "mvnv2_baseline_kernel_fp32_rank"
            if name.startswith("rank_")
            else "mvnv2_baseline_kernel_fp32_default"
        )
    )
    row = _base_row(
        f"mvnv2_{route}_exception_{name}_{variant}",
        shape,
        dtype,
        storage,
        repr({"eps": eps, "axes": axes}),
        (-1, 1),
        f"constraint={name};baseline={baseline};constructibility={constructibility}",
        output_shape=output_shape,
        output_dtype=output_dtype,
        output_storage=output_storage,
        dyn_shape=dyn_shape,
        input_storage=input_storage,
        input_ori=input_ori,
    )
    if route == "geir" and "dyn_input_shapes" not in row:
        row["dyn_input_shapes"] = "()"
    if constructibility == "alternative_witness":
        row["is_enabled"] = "False"
    status = "PARSE_FAILED" if stage == "ttk_parser" else "GRAPH_FAILED"
    code = {
        "ttk_parser": "TTK_PARSE_ERROR",
        "ge_graph_validation": "GE_GRAPH_VALIDATION",
        "ge_compile": "GE_COMPILE_ERROR",
        "host_callback": "HOST_UT_ASSERT",
        "operator_tiling": "EZ9999",
    }[stage]
    row.update(
        {
            "is_error": "True",
            "expected_stage": stage,
            "expected_status": status,
            "expected_log_code": code,
            "expected_diagnostic": diagnostic,
            "constructibility": constructibility,
            "alternative_witness": alternative_witness,
        }
    )
    runtime_reconciliation = (
        "pending" if name in ("missing_x", "unknown_rank") else "not_required"
    )
    return {
        "row": row,
        "constraint": name,
        "route": route,
        "baseline": baseline,
        "constructibility": constructibility,
        "alternative_witness": alternative_witness,
        "runtime_reconciliation": runtime_reconciliation,
        "requirements": [
            "MVN-100",
            "MVN-101",
            "MVN-102",
            "MVN-103",
            "MVN-104",
            "MVN-105",
            "MVN-106",
            "MVN-107",
            "MVN-108",
            "MVN-109",
            "MVN-110",
        ],
    }


def _failure_records():
    constraints = _failure_constraints()
    kernel = [_failure_row(name) for name in constraints]
    kernel += [
        _failure_row(name, variant=1)
        for name in (
            "rank_3",
            "rank_5",
            "dtype_bfloat16",
            "format_NHWC",
            "axes_pos_oob",
        )
    ]
    geir_names = (
        "rank_3",
        "rank_5",
        "dtype_bfloat16",
        "dtype_float64",
        "format_FRACTAL_NZ",
        "format_FRACTAL_Z",
        "format_HWCN",
        "format_NC1HWC0",
        "format_NCDHW",
        "format_NCL",
        "format_NDC1HWC0",
        "format_NDHWC",
        "format_NHWC",
        "missing_x",
        "unknown_rank",
        "output_shape_conflict",
    )
    geir = [_failure_row(name, route="geir") for name in geir_names]
    return kernel, geir


def _csv_bytes(fields, records):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output, fieldnames=fields, lineterminator="\n", extrasaction="raise"
    )
    writer.writeheader()
    for record in records:
        writer.writerow(record["row"])
    return output.getvalue().encode("utf-8")


def _parsed_csv(fields, records):
    return list(
        csv.DictReader(io.StringIO(_csv_bytes(fields, records).decode("utf-8")))
    )


def _row_groups(row):
    return {
        "shape": tuple(
            row[field]
            for field in (
                "input_shapes",
                "output_shapes",
                "input_ori_shapes",
                "output_ori_shapes",
            )
        ),
        "dtype": (row["input_dtypes"], row["output_dtypes"]),
        "input_format": (row["input_formats"], row["input_ori_formats"]),
        "output_format": (row["output_formats"], row["output_ori_formats"]),
        "attrs": row["attributes"],
        "data": row["input_data_ranges"],
        "dyn": row.get("dyn_input_shapes", ""),
    }


def _validate_failure_rows(success_records, failure_records):
    baselines = {
        record["row"]["testcase_name"]: record["row"] for record in success_records
    }
    mutation_group = {
        "negative_dim": "shape",
        "int64_product_overflow": "shape",
        "output_format_conflict": "output_format",
        "output_shape_conflict": "shape",
        "missing_x": "shape",
        "unknown_rank": "dyn",
        "eps_negative": "attrs",
        "eps_neg_inf": "attrs",
        "eps_pos_inf": "attrs",
        "eps_nan": "attrs",
        "axes_pos_oob": "attrs",
        "axes_neg_oob": "attrs",
        "axes_mixed_oob": "attrs",
        "axes_int64_extreme": "attrs",
    }
    for record in failure_records:
        row = record["row"]
        if not all(
            row[field]
            for field in (
                "is_error",
                "expected_stage",
                "expected_status",
                "expected_log_code",
                "expected_diagnostic",
                "constructibility",
            )
        ):
            raise AssertionError(f"incomplete failure metadata: {row['testcase_name']}")
        if record["constructibility"] == "alternative_witness":
            if not record["alternative_witness"] or row["is_enabled"] != "False":
                raise AssertionError(
                    f"invalid alternative witness: {row['testcase_name']}"
                )
            continue
        baseline = baselines.get(record["baseline"])
        if baseline is None:
            raise AssertionError(
                f"missing baseline {record['baseline']} for {row['testcase_name']}"
            )
        constraint = record["constraint"]
        if constraint.startswith("rank_"):
            allowed = "shape"
        elif constraint.startswith(("dtype_", "output_dtype_")):
            allowed = "dtype"
        elif constraint.startswith("format_"):
            allowed = "input_format"
        else:
            allowed = mutation_group[constraint]
        changed = {
            group
            for group, value in _row_groups(row).items()
            if value != _row_groups(baseline)[group]
        }
        if changed != {allowed}:
            raise AssertionError(
                f"{row['testcase_name']}: expected one mutation {allowed}, got {sorted(changed)}"
            )


def _boundary_priority(record):
    factors = _derive_factors(record["row"])
    directed = 1 if "threshold" in record else 0
    special = 1 if factors and factors["value_class"] in SPECIAL_VALUES else 0
    capacity = (
        1
        if factors and factors["shape_class"] in ("large_1M_16M", "huge_gt_16M")
        else 0
    )
    empty = 1 if factors and factors["shape_class"] == "empty" else 0
    baseline = 1 if record.get("baseline") else 0
    return (
        directed,
        capacity,
        special,
        empty,
        -baseline,
        record["row"]["testcase_name"],
    )


def _validate_and_render():
    verify_routes()
    kernel_success, required = _success_records()
    geir = _geir_records()
    kernel_exception, geir_exception = _failure_records()
    boundary = sorted(kernel_success, key=_boundary_priority, reverse=True)[:161]
    boundary_names = {record["row"]["testcase_name"] for record in boundary}
    main = [
        record
        for record in kernel_success
        if record["row"]["testcase_name"] not in boundary_names
    ]
    suites = {
        "main": main,
        "boundary": boundary,
        "geir": geir,
        "exception": kernel_exception,
        "geir_exception": geir_exception,
    }
    for name, expected in SUITE_COUNTS.items():
        if len(suites[name]) != expected:
            raise AssertionError(
                f"{name}: expected {expected}, got {len(suites[name])}"
            )
    all_records = [record for records in suites.values() for record in records]
    names = [record["row"]["testcase_name"] for record in all_records]
    if len(names) != 500 or len(set(names)) != 500:
        raise AssertionError(
            "formal inventory must contain exactly 500 globally unique names"
        )
    rendered = {
        "main": _csv_bytes(FIELDS, main),
        "boundary": _csv_bytes(FIELDS, boundary),
        "geir": _csv_bytes(GEIR_FIELDS, geir),
        "exception": _csv_bytes(EXCEPTION_FIELDS, kernel_exception),
        "geir_exception": _csv_bytes(EXCEPTION_FIELDS, geir_exception),
    }
    parsed_success_rows = (
        _parsed_csv(FIELDS, main)
        + _parsed_csv(FIELDS, boundary)
        + _parsed_csv(GEIR_FIELDS, geir)
    )
    records_by_name = {
        record["row"]["testcase_name"]: record for record in kernel_success + geir
    }
    concrete_factors = []
    for row in parsed_success_rows:
        record = records_by_name[row["testcase_name"]]
        derived = _derive_factors(row)
        if "factors" in record and record["factors"] != derived:
            raise AssertionError(
                f"factor label disagrees with rendered row: {row['testcase_name']}"
            )
        if derived is not None:
            record["factors"] = derived
            concrete_factors.append(derived)
        else:
            record.setdefault(
                "coverage_excluded_reason",
                "rendered axes or value range is outside the frozen factor-level domain",
            )
    covered = set().union(
        *(
            _covered(tuple(factors[key] for key in FACTORS))
            for factors in concrete_factors
        )
    )
    missing = required - covered
    if missing:
        raise AssertionError(f"coverage obligations missing: {sorted(missing)[:5]}")
    coverage_counts = {
        kind: len({cell for cell in covered if cell[0] == kind})
        for kind in ("pair", "T1", "T2c", "T3c")
    }
    expected_coverage_counts = {"pair": 694, "T1": 132, "T2c": 198, "T3c": 72}
    if coverage_counts != expected_coverage_counts:
        raise AssertionError(f"rendered-row coverage mismatch: {coverage_counts}")
    execution_keys = set()
    for suite_name in ("main", "boundary", "geir"):
        for record in suites[suite_name]:
            row = record["row"]
            key = (
                suite_name == "geir",
                row["input_shapes"],
                row["input_dtypes"],
                row["input_formats"],
                row["input_ori_formats"],
                row["attributes"],
                row["input_data_ranges"],
            )
            if key in execution_keys:
                raise AssertionError(
                    f"parameter-identical renamed copy: {row['testcase_name']}"
                )
            execution_keys.add(key)
    constraint_set = {
        record["constraint"] for record in kernel_exception + geir_exception
    }
    if constraint_set != set(_failure_constraints()):
        raise AssertionError("failure denominator is not fully mapped")
    _validate_failure_rows(main + boundary + geir, kernel_exception + geir_exception)
    expected_formats = {
        "FRACTAL_NZ",
        "FRACTAL_Z",
        "HWCN",
        "NC1HWC0",
        "NCDHW",
        "NCL",
        "NDC1HWC0",
        "NDHWC",
        "NHWC",
        "ND",
    }
    rendered_formats = {
        ast.literal_eval(record["row"]["input_ori_formats"])[0]
        for record in kernel_exception + geir_exception
        if record["constraint"].startswith("format_")
    }
    if rendered_formats != expected_formats:
        raise AssertionError(
            f"format rejection rows do not encode all constraints: {sorted(rendered_formats)}"
        )
    required_routes = {spec[4] for spec in _directed_specs()}
    actual_routes = {record["route"] for record in kernel_success}
    if not required_routes <= actual_routes:
        raise AssertionError(
            f"missing routes: {sorted(required_routes - actual_routes)}"
        )
    report = {
        "schema_version": 1,
        "success_cases": 422,
        "failure_cases": 78,
        "total_cases": 500,
        "coverage_source": "independently derived from concrete rendered CSV row fields",
        "factorized_success_rows": len(concrete_factors),
        "pairwise": {"covered": coverage_counts["pair"], "required": 694},
        "critical_three_way": {
            "covered": coverage_counts["T1"]
            + coverage_counts["T2c"]
            + coverage_counts["T3c"],
            "required": 402,
            "T1": coverage_counts["T1"],
            "T2c": coverage_counts["T2c"],
            "T3c": coverage_counts["T3c"],
        },
        "failure_constraints": {
            "covered": 57,
            "required": 57,
            "mapping_source": "rendered mutation versus cited in-suite baseline",
            "single_factor_or_documented_alternative": 78,
            "format_constraints_rendered": 10,
        },
        "threshold_witnesses": sorted(
            record["threshold"] for record in kernel_success if "threshold" in record
        ),
        "constructibility": {
            kind: sum(
                record["constructibility"] == kind
                for record in kernel_exception + geir_exception
            )
            for kind in sorted(
                {
                    record["constructibility"]
                    for record in kernel_exception + geir_exception
                }
            )
        },
        "routes": sorted(actual_routes),
        "suite_counts": SUITE_COUNTS,
    }
    manifest = {
        "schema_version": 2,
        "contract": {
            "logical_format": "NCHW",
            "runtime_rank": 4,
            "dynamic_dimensions": True,
            "dynamic_rank": False,
            "dtypes": ["float16", "float32"],
            "precision_level": "L0",
        },
        "counts": {"success": 422, "failure": 78, "total": 500},
        "coverage_denominators": {
            "pairwise": 694,
            "critical_three_way": 402,
            "failure_constraints": 57,
        },
        "diagnostic_match_rule": "substring_of_rendered",
        "suite_counts": SUITE_COUNTS,
        "suites": [
            {
                "id": "main",
                "path": "功能性能/ttk_kernel_mvn_v2_st.csv",
                "interface": "kernel",
                "tier": "functional",
                "expected": 246,
                "success": 246,
                "failure": 0,
            },
            {
                "id": "boundary",
                "path": "边界数值/ttk_kernel_mvn_v2_boundary_st.csv",
                "interface": "kernel",
                "tier": "boundary",
                "expected": 161,
                "success": 161,
                "failure": 0,
            },
            {
                "id": "exception",
                "path": "异常校验/ttk_kernel_mvn_v2_exception_st.csv",
                "interface": "kernel",
                "tier": "exception",
                "expected": 62,
                "success": 0,
                "failure": 62,
            },
            {
                "id": "geir",
                "path": "GEIR/ttk_geir_mvn_v2_st.csv",
                "interface": "geir",
                "tier": "functional",
                "expected": 15,
                "success": 15,
                "failure": 0,
            },
            {
                "id": "geir_exception",
                "path": "GEIR/ttk_geir_mvn_v2_exception_st.csv",
                "interface": "geir",
                "tier": "exception",
                "expected": 16,
                "success": 0,
                "failure": 16,
            },
        ],
        "onnx": {"included_in_exact_500": False, "manifest": "ONNX/case_manifest.json"},
        "archive_only": [
            "功能性能/board_L0.csv",
            "功能性能/board_L1.csv",
            "功能性能/smoke_baseline.csv",
            "功能性能/mvnv2_cases.csv",
            "边界数值/new_boundary.csv",
            "异常校验/board_L2.csv",
            "专项回归/*.csv",
        ],
        "cases": [
            {
                "name": record["row"]["testcase_name"],
                "suite": suite,
                "interface": "geir" if suite.startswith("geir") else "kernel",
                "tier": "exception"
                if "exception" in suite
                else ("boundary" if suite == "boundary" else "functional"),
                "precision_level": "NOT_APPLICABLE" if "exception" in suite else "L0",
                "expected": "failure" if "exception" in suite else "success",
                "implementation_path": record.get("route", "kernel"),
                "requirements": record["requirements"],
                **({"factors": record["factors"]} if "factors" in record else {}),
                **(
                    {"coverage_excluded_reason": record["coverage_excluded_reason"]}
                    if "coverage_excluded_reason" in record
                    else {}
                ),
                **({"threshold": record["threshold"]} if "threshold" in record else {}),
                **(
                    {
                        "constraint": record["constraint"],
                        "baseline": record["baseline"],
                        "stage": record["row"]["expected_stage"],
                        "status": record["row"]["expected_status"],
                        "code": record["row"]["expected_log_code"],
                        "diagnostic": record["row"]["expected_diagnostic"],
                        "constructibility": record["constructibility"],
                        "alternative_witness": record["alternative_witness"],
                        "runtime_reconciliation": record["runtime_reconciliation"],
                    }
                    if "exception" in suite
                    else {}
                ),
            }
            for suite, records in suites.items()
            for record in records
        ],
    }
    return rendered, manifest, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.environ.get("MVNV2_SUITE_ROOT"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    default_root = (
        script_dir
        if (script_dir / "功能性能").is_dir()
        else script_dir.parent / "st/arch35"
    )
    root = _resolve_root(args.root or default_root)
    paths = _paths(root)
    rendered, manifest, report = _validate_and_render()
    for name, path in paths.items():
        if args.check:
            if not path.exists() or path.read_bytes() != rendered[name]:
                raise AssertionError(f"generated content differs: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(rendered[name])
    if (root / "功能性能").is_dir():
        harness_path = root / "异常校验/harness/dry_run.py"
        if not harness_path.exists():
            raise AssertionError(f"missing exception dry-run harness: {harness_path}")
        manifest["tool_hashes"] = {
            "异常校验/harness/dry_run.py": hashlib.sha256(
                harness_path.read_bytes()
            ).hexdigest()
        }
        formal_names = {case["name"] for case in manifest["cases"]}
        archive_names = set()
        formal_paths = {path.resolve() for path in paths.values()}
        for archive in root.rglob("*.csv"):
            if archive.resolve() in formal_paths:
                continue
            try:
                with archive.open(newline="", encoding="utf-8") as file:
                    reader = csv.DictReader(file)
                    if reader.fieldnames and "testcase_name" in reader.fieldnames:
                        archive_names.update(row["testcase_name"] for row in reader)
            except UnicodeDecodeError:
                continue
        collisions = formal_names & archive_names
        if collisions:
            raise AssertionError(
                f"formal/archive testcase-name collisions: {sorted(collisions)[:5]}"
            )
        outputs = {
            root / "formal_suite.json": json.dumps(
                manifest, ensure_ascii=False, indent=2
            ).encode()
            + b"\n",
            root / "coverage/coverage_report.json": json.dumps(
                report, ensure_ascii=False, indent=2, sort_keys=True
            ).encode()
            + b"\n",
            root / "generate_formal_suite.py": Path(__file__).read_bytes(),
            root / "route_attribution.py": (
                Path(__file__).parent / "route_attribution.py"
            ).read_bytes(),
        }
        for path, content in outputs.items():
            if args.check:
                if not path.exists() or path.read_bytes() != content:
                    raise AssertionError(f"generated content differs: {path}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
    print("suite counts: 246/161/62/15/16; success/failure: 422/78; total: 500")
    print("coverage: pairwise 694/694; critical three-way 402/402; exceptions 57/57")


if __name__ == "__main__":
    main()
