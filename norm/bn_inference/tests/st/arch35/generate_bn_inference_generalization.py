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

"""Generate the deterministic 1000-case BNInference kernel regression set.

The matrix is tied to the Ascend950PR_9579 platform used by this workspace:
56 vector cores, 248 KiB UB and 256-byte vector registers.  In particular,
the channel-first packed boundary is N=112/113, rather than the 128/129
boundary of a 64-vector-core platform.
"""

import csv
from collections import Counter
from math import prod
from pathlib import Path


CASE_COUNT = 1000
MAX_X_ELEMENTS = 4 * 1024 * 1024
VECTOR_CORE_COUNT = 56
CF_PACKED_MAX_Q = 32
CL_PACKED_MAX_C = 8
CL_PACKED_MIN_B = 65536

COLUMNS = [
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

# x, statistics, momentum, affine.  This is the same non-Cartesian table as
# op_host/bn_inference_dtype.h and the canndev BNInference registration.
DTYPE_COMBINATIONS = [
    ("float32", "float32", "float32", "float32"),
    ("float16", "float32", "float32", "float16"),
    ("bfloat16", "float32", "float32", "bfloat16"),
    ("float16", "float16", "float16", "float16"),
    ("float16", "float16", "float32", "float16"),
    ("bfloat16", "bfloat16", "bfloat16", "bfloat16"),
    ("bfloat16", "bfloat16", "float32", "bfloat16"),
    ("float16", "float32", "float32", "float32"),
    ("bfloat16", "float32", "float32", "float32"),
    ("bfloat16", "float16", "float16", "float16"),
    ("float32", "float16", "float16", "float16"),
]

EPSILON_VALUES = (0.0, 1e-5, 1e-4, 1e-3, 0.25)
MOMENTUM_CONTROL_VALUES = (
    ("momctl0", 0.0),
    ("momctl05", 0.5),
    ("momctl1", 1.0),
    ("momctl2", 2.0),
)
PUBLIC_FORMATS = {"NCHW", "NHWC", "NCDHW", "NDHWC", "ND"}
PUBLIC_ORIGIN_FORMATS = {"NCHW", "NHWC", "NCDHW", "NDHWC", "ND"}

# Replace existing quota slots after direct-storage assignment.  Each public
# format gets one empty and one nonempty shape whose axis 1 and last axis both
# equal C, so the remote cross-check must consume format metadata rather than
# infer the channel axis from shape alone.
AXIS_AMBIGUITY_REPLACEMENTS = (
    ("NCHW", "empty", 0, (0, 3, 5, 7), (1, 3, 0, 3)),
    ("NHWC", "empty", 1, (2, 5, 7, 0), (1, 3, 0, 3)),
    ("NCDHW", "empty", 3, (2, 0, 2, 5, 7), (1, 3, 0, 2, 3)),
    ("NDHWC", "empty", 2, (0, 3, 2, 5, 0), (1, 3, 0, 2, 3)),
    ("NCHW", "cf_generic", 0, (111, 4, 1, 8), (1, 3, 2, 3)),
    ("NHWC", "cl_generic", 1, (1, 56, 1, 64), (1, 3, 2, 3)),
    ("NCDHW", "cf_generic", 2, (112, 1, 1, 1, 31), (1, 3, 2, 2, 3)),
    ("NDHWC", "cl_generic", 3, (1, 257, 1, 1, 64), (1, 3, 2, 2, 3)),
)

# Axis-ambiguity replacements intentionally consume two direct 5-D empty
# slots, so add separate direct-storage cases whose *channel* dimension is
# zero.  These target the two public 5-D formats, not private blocked layouts.
DIRECT_5D_CHANNEL_ZERO_REPLACEMENTS = (
    ("NDHWC", 0, (2, 3, 0, 5, 7), (2, 3, 2, 5, 0)),
    ("NCDHW", 1, (0, 3, 2, 0, 7), (2, 0, 2, 5, 7)),
)


def _tuple_repr(values):
    return repr(tuple(values))


def _shapes_repr(shapes):
    return repr(tuple(None if shape is None else tuple(shape) for shape in shapes))


def _storage_format(kind):
    return "ND" if kind in ("ND4", "ND5") else kind


def _default_origin_format(kind):
    return {"NCHW": "NCHW", "NHWC": "NHWC", "ND4": "ND", "ND5": "ND"}[kind]


def _is_channel_last(item):
    return item["origin_format"] in ("NHWC", "NDHWC")


def _channel_count(item):
    shape = item["shape"]
    return shape[-1] if _is_channel_last(item) else shape[1]


def _make_cf_shape(kind, n_value, channel, spatial):
    spatial_dims = (1, spatial) if isinstance(spatial, int) else tuple(spatial)
    if len(spatial_dims) != 2:
        raise RuntimeError(
            f"CF spatial shape must have two dimensions, got {spatial_dims}"
        )
    if kind == "ND5":
        return (n_value, channel, 1, *spatial_dims)
    return (n_value, channel, *spatial_dims)


def _entry(kind, shape, mask, expected_key, family, origin_format=None):
    resolved_origin_format = origin_format or _default_origin_format(kind)
    return {
        "kind": kind,
        "shape": tuple(shape),
        "mask": mask,
        "expected_key": expected_key,
        "family": family,
        "origin_format": resolved_origin_format,
        "storage_format": _storage_format(kind),
    }


def _empty_entries():
    empty_shapes = {
        "NCHW": [
            (0, 3, 5, 7),
            (2, 0, 5, 7),
            (2, 3, 0, 7),
            (2, 3, 5, 0),
            (0, 0, 5, 7),
            (0, 3, 0, 7),
            (0, 3, 5, 0),
            (2, 0, 0, 7),
            (2, 3, 0, 0),
            (0, 3, 0, 0),
        ],
        "NHWC": [
            (0, 5, 7, 3),
            (2, 0, 7, 3),
            (2, 5, 0, 3),
            (2, 5, 7, 0),
            (0, 0, 7, 3),
            (0, 5, 0, 3),
            (0, 5, 7, 0),
            (2, 0, 0, 3),
            (2, 5, 0, 0),
            (0, 5, 0, 0),
        ],
        "ND4": [
            (0, 3, 11, 5),
            (2, 0, 11, 5),
            (2, 3, 0, 5),
            (2, 3, 11, 0),
            (0, 0, 11, 5),
            (0, 3, 0, 5),
            (0, 3, 11, 0),
            (2, 0, 0, 5),
            (2, 3, 0, 0),
            (0, 3, 0, 0),
        ],
        "ND5": [
            (0, 3, 2, 5, 7),
            (2, 0, 2, 5, 7),
            (2, 3, 0, 5, 7),
            (2, 3, 2, 0, 7),
            (2, 3, 2, 5, 0),
            (0, 0, 2, 5, 7),
            (0, 3, 0, 5, 7),
            (0, 3, 2, 0, 7),
            (0, 3, 2, 5, 0),
            (2, 3, 0, 0, 7),
        ],
    }
    entries = []
    global_index = 0
    for kind in ("NCHW", "NHWC", "ND4", "ND5"):
        for local_index, shape in enumerate(empty_shapes[kind]):
            mask = global_index % 4
            origin_format = None
            if kind == "ND4":
                origin_format = ("ND", "NCHW", "NHWC")[local_index % 3]
            elif kind == "ND5":
                origin_format = ("ND", "NCDHW", "NDHWC")[local_index % 3]
            entries.append(_entry(kind, shape, mask, 1000, "empty", origin_format))
            global_index += 1
    return entries


def _cf_generic_entries():
    # q<=32 is still generic at N<=2*AIV=112; q=33 stays generic at N=113.
    specs = [
        (111, 4, 8),
        (112, 4, 8),
        (113, 3, 11),
        (112, 1, 31),
        (113, 1, 33),
        (1, 3, 7),
        (2, 3, 8),
        (3, 3, 9),
        (4, 5, 15),
        (7, 5, 16),
        (8, 5, 17),
        (16, 7, 31),
        (31, 7, 32),
        (32, 7, 33),
        (55, 9, 63),
        (56, 9, 64),
        (57, 9, 65),
        (1, 31, 127),
        (2, 31, 128),
        (3, 31, 129),
        (1, 64, (56, 56)),
        (8, 128, (28, 28)),
        (32, 256, (14, 14)),
        (1, 1, 14823),
        (1, 1, 14824),
        (1, 1, 14825),
        (1, 1, 29647),
        (1, 1, 29648),
        (1, 1, 29649),
        (1, 1, 29665),
    ]
    entries = []
    for mask in range(4):
        for kind in ("NCHW", "ND4", "ND5"):
            for spec_index, (n_value, channel, spatial) in enumerate(specs):
                shape = _make_cf_shape(kind, n_value, channel, spatial)
                origin_format = None
                if kind == "ND4":
                    origin_format = "NCHW" if (mask + spec_index) % 2 else "ND"
                elif kind == "ND5":
                    origin_format = "NCDHW" if (mask + spec_index) % 2 else "ND"
                entries.append(
                    _entry(kind, shape, mask, 2000 + mask, "cf_generic", origin_format)
                )
    return entries


def _interleaved_kinds(counts):
    remaining = dict(counts)
    order = list(counts)
    result = []
    while any(remaining.values()):
        for kind in order:
            if remaining[kind] > 0:
                result.append(kind)
                remaining[kind] -= 1
    return result


def _cf_packed_entries():
    q_pairs = [
        (1, 2),
        (1, 3),
        (1, 7),
        (2, 4),
        (3, 5),
        (2, 8),
        (1, 17),
        (1, 31),
        (4, 8),
    ]
    n_values = [
        113,
        114,
        127,
        128,
        129,
        255,
        256,
        257,
        459,
        460,
        461,
        921,
        922,
        923,
        25245,
        25704,
        26163,
        50655,
        51576,
        52497,
    ]
    kind_counts = [
        {"NCHW": 14, "ND4": 13, "ND5": 13},
        {"NCHW": 14, "ND4": 13, "ND5": 13},
        {"NCHW": 13, "ND4": 14, "ND5": 13},
        {"NCHW": 13, "ND4": 13, "ND5": 14},
    ]
    entries = []
    global_index = 0
    for mask in range(4):
        kinds = _interleaved_kinds(kind_counts[mask])
        for kind in kinds:
            channel, inner = q_pairs[global_index % len(q_pairs)]
            n_value = n_values[(global_index // len(q_pairs)) % len(n_values)]
            shape = _make_cf_shape(kind, n_value, channel, inner)
            origin_format = None
            if kind == "ND4":
                origin_format = "NCHW" if global_index % 2 else "ND"
            elif kind == "ND5":
                origin_format = "NCDHW" if global_index % 2 else "ND"
            entries.append(
                _entry(kind, shape, mask, 2100 + mask, "cf_packed", origin_format)
            )
            global_index += 1
    return entries


def _cl_generic_base_shapes():
    curated = [
        (1, 255, 257, 8),  # B=65535, C=8: just below packed B boundary.
        (1, 256, 256, 9),  # B=65536, C=9: just above packed C boundary.
        (1, 1, 65537, 9),
        (1, 56, 56, 64),
        (8, 28, 28, 128),
        (32, 14, 14, 256),
        (4, 7, 7, 512),
        (1, 257, 1, 31),
        (1, 257, 1, 32),
        (1, 257, 1, 33),
        (1, 257, 1, 63),
        (1, 257, 1, 64),
        (1, 257, 1, 65),
        (1, 257, 1, 127),
        (1, 257, 1, 128),
        (1, 257, 1, 129),
        (1, 257, 1, 511),
        (1, 257, 1, 512),
        (1, 257, 1, 513),
        (1, 55, 1, 64),
        (1, 56, 1, 64),
        (1, 57, 1, 64),
        (1, 1430, 1, 512),
        (1, 1458, 1, 512),
        (1, 1485, 1, 512),
    ]
    b_values = [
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
        55,
        56,
        57,
        63,
        64,
        65,
        127,
        128,
        129,
        229,
        230,
        231,
        255,
        256,
        257,
        511,
        512,
        513,
        1023,
        1430,
        1458,
        1485,
        2047,
        4095,
        8191,
        16383,
        32767,
        65535,
        65536,
        65537,
    ]
    c_values = [
        1,
        2,
        3,
        4,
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
        1024,
        2048,
    ]

    result = []
    seen = set()

    def add(shape):
        shape = tuple(shape)
        batch = shape[0] * shape[1] * shape[2]
        channel = shape[3]
        is_generic = channel > CL_PACKED_MAX_C or batch < CL_PACKED_MIN_B
        if (
            shape[1] != channel
            and is_generic
            and prod(shape) <= MAX_X_ELEMENTS
            and shape not in seen
        ):
            result.append(shape)
            seen.add(shape)

    for shape in curated:
        add(shape)

    # Diagonal traversal avoids concentrating the fill on only small C values.
    for offset in range(len(b_values)):
        for c_index, channel in enumerate(c_values):
            batch = b_values[(c_index + 7 * offset) % len(b_values)]
            add((1, batch, 1, channel))
            if len(result) == 70:
                return result
    raise RuntimeError(
        f"Unable to build 70 unique CL generic shapes, got {len(result)}"
    )


def _cl_generic_entries():
    shapes = _cl_generic_base_shapes()
    entries = []
    for mask in range(4):
        for shape_index, shape in enumerate(shapes):
            kind = "NHWC"
            origin_format = "NHWC"
            if shape_index < 10:
                kind = "ND4"
            elif shape_index < 20:
                kind = "ND5"
                origin_format = "NDHWC"
                shape = (shape[0], shape[1], 1, shape[2], shape[3])
            entries.append(
                _entry(kind, shape, mask, 3000 + mask, "cl_generic", origin_format)
            )
    return entries


def _cl_packed_entries():
    b_values = [
        65536,
        65537,
        65538,
        65599,
        65600,
        65601,
        101694,
        101695,
        101696,
        103543,
        103544,
        103545,
        105392,
        105393,
        105394,
        203390,
        207088,
        210786,
        262143,
        262144,
    ]
    all_shapes = [
        (1, batch, 1, channel) for batch in b_values for channel in range(1, 9)
    ]
    entries = []
    for mask in range(4):
        for shape_index, shape in enumerate(all_shapes[mask * 40 : (mask + 1) * 40]):
            kind = "NHWC"
            origin_format = "NHWC"
            if shape_index < 5:
                kind = "ND4"
            elif shape_index < 10:
                kind = "ND5"
                origin_format = "NDHWC"
                shape = (shape[0], shape[1], 1, shape[2], shape[3])
            entries.append(
                _entry(kind, shape, mask, 3100 + mask, "cl_packed", origin_format)
            )
    return entries


def _inject_axis_ambiguity(entries):
    for (
        storage_format,
        family,
        mask,
        old_shape,
        new_shape,
    ) in AXIS_AMBIGUITY_REPLACEMENTS:
        matches = [
            item
            for item in entries
            if item["storage_format"] == storage_format
            and item["family"] == family
            and item["mask"] == mask
            and item["shape"] == old_shape
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Expected one axis-ambiguity replacement slot for "
                f"{storage_format}/{family}/mask{mask}/{old_shape}, got {len(matches)}"
            )
        matches[0]["shape"] = new_shape
        matches[0]["axis_ambiguity"] = "empty" if prod(new_shape) == 0 else "nonempty"


def _inject_direct_5d_channel_zero(entries):
    for (
        storage_format,
        mask,
        old_shape,
        new_shape,
    ) in DIRECT_5D_CHANNEL_ZERO_REPLACEMENTS:
        matches = [
            item
            for item in entries
            if item["storage_format"] == storage_format
            and item["family"] == "empty"
            and item["mask"] == mask
            and item["shape"] == old_shape
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Expected one direct 5-D channel-zero replacement slot for "
                f"{storage_format}/mask{mask}/{old_shape}, got {len(matches)}"
            )
        matches[0]["shape"] = new_shape
        matches[0]["direct_channel_zero"] = True


def _build_entries():
    entries = (
        _empty_entries()
        + _cf_generic_entries()
        + _cf_packed_entries()
        + _cl_generic_entries()
        + _cl_packed_entries()
    )
    # Keep both public 5-D forms under test: direct NCDHW/NDHWC storage and
    # ND storage carrying the same public origin metadata.  The deterministic
    # split preserves all existing shape/key/dtype/optional quotas.
    public_5d_index = {"NCDHW": 0, "NDHWC": 0}
    for item in entries:
        if item["kind"] == "ND5" and item["origin_format"] in ("NCDHW", "NDHWC"):
            origin_format = item["origin_format"]
            if public_5d_index[origin_format] % 2 == 0:
                item["storage_format"] = item["origin_format"]
            public_5d_index[origin_format] += 1
    _inject_axis_ambiguity(entries)
    _inject_direct_5d_channel_zero(entries)
    return entries


def _mode_for_case(index, item):
    """Allocate exactly 500 pre-folded and 500 historical-mode cases."""
    # mode=0 offset-only is deliberately unsupported.  For the other masks,
    # keep two of every three cases on the pre-folded path while rotating the
    # excluded remainder so mask-0 still covers scalar/[1]/[C] momentum shapes
    # on the historical path.
    excluded_remainder = {0: 2, 1: 1, 3: 2}
    mask = item["mask"]
    if mask in excluded_remainder and index % 3 != excluded_remainder[mask]:
        return 0
    return 1 if index % 2 else 2


def _scale_zero_for_case(index, item, mode):
    """Keep scale==0 coverage complete after splitting the two mode families."""
    if item["mask"] != 3 or item["family"] == "empty":
        return False
    # These two deterministic slices each cover all four corresponding tiling
    # families and all 11 dtype rows.  _validate checks the actual (mode-aware)
    # keys so a future case-order change cannot silently weaken the matrix.
    return index % 12 == (9 if mode == 0 else 8)


def _pre_folded_beta_zero_for_case(index, item, mode):
    """Select exact beta==0 cases across every pre-folded key and dtype row."""
    return mode == 0 and item["family"] != "empty" and index % 17 == 0


def _make_case(index, item):
    kind = item["kind"]
    shape = item["shape"]
    mask = item["mask"]
    mode = _mode_for_case(index, item)
    channel = _channel_count(item)
    x_dtype, statistics_dtype, momentum_dtype, affine_dtype = DTYPE_COMBINATIONS[
        index % len(DTYPE_COMBINATIONS)
    ]
    dtype_id = index % len(DTYPE_COMBINATIONS) + 1

    momentum_mode = index % 3
    if momentum_mode == 0:
        momentum_shape = ()
        momentum_label = "scalar"
    elif momentum_mode == 1:
        momentum_shape = (1,)
        momentum_label = "one"
    else:
        momentum_shape = (channel,)
        momentum_label = "channel"

    momentum_control_tag = None
    momentum_control_value = None
    if mask == 0 and mode != 0:
        momentum_control_tag, momentum_control_value = MOMENTUM_CONTROL_VALUES[
            index % len(MOMENTUM_CONTROL_VALUES)
        ]

    scale_shape = (channel,) if mask & 1 else None
    offset_shape = (channel,) if mask & 2 else None
    input_shapes = [
        shape,
        (channel,),
        (channel,),
        momentum_shape,
        scale_shape,
        offset_shape,
    ]
    input_dtypes = [
        x_dtype,
        statistics_dtype,
        statistics_dtype,
        momentum_dtype,
        affine_dtype if scale_shape is not None else None,
        affine_dtype if offset_shape is not None else None,
    ]
    feature_format = item["storage_format"]
    feature_origin_format = item["origin_format"]
    input_formats = [
        feature_format,
        "ND",
        "ND",
        "ND",
        "ND" if scale_shape is not None else None,
        "ND" if offset_shape is not None else None,
    ]
    if momentum_control_value is None:
        momentum_range = (-0.9, 0.9)
    elif momentum_shape == (channel,) and channel > 1:
        tail_value = 0.5 if momentum_control_value == 2.0 else 2.0
        # TestSpec.customize_inputs pins index 0 and the tail.  Keeping both as
        # must-contain values also makes the CSV's intent self-describing.
        momentum_range = (-0.9, 0.9, momentum_control_value, tail_value)
    else:
        momentum_range = (momentum_control_value, momentum_control_value)

    scale_zero = _scale_zero_for_case(index, item, mode)
    pre_folded_beta_zero = _pre_folded_beta_zero_for_case(index, item, mode)
    input_ranges = [
        (-3.0, 3.0),
        (-1.0, 1.0),
        (0.0, 0.0)
        if pre_folded_beta_zero
        else ((-2.0, 2.0) if mode == 0 else (0.125, 2.0)),
        momentum_range,
        (0.0, 0.0)
        if scale_zero
        else ((-1.5, 1.5) if scale_shape is not None else None),
        (-0.5, 0.5) if offset_shape is not None else None,
    ]
    attributes = {
        "epsilon": EPSILON_VALUES[index % len(EPSILON_VALUES)],
        "use_global_stats": index % 2 == 0,
        "mode": mode,
    }
    expected_key = item["expected_key"]
    if mode == 0 and item["family"] != "empty":
        expected_key += 2000
    semantic_tags = []
    if momentum_control_tag is not None:
        semantic_tags.append(momentum_control_tag)
    if scale_zero:
        semantic_tags.append("scale0")
    if pre_folded_beta_zero:
        semantic_tags.append("beta0")
    tag_suffix = "_" + "_".join(semantic_tags) if semantic_tags else ""
    name = (
        f"case{index + 1:04d}_key{expected_key}_mode{mode}_m{mask}{tag_suffix}_"
        f"{kind.lower()}_ori_{feature_origin_format.lower()}_d{dtype_id:02d}"
    )
    remark = (
        f"{item['family']}; expected_key={expected_key}; mode={mode}; mask={mask}; "
        f"storage={feature_format}; format_rank={kind}; origin={feature_origin_format}; "
        f"dtype_row={dtype_id}; momentum={momentum_label}"
    )
    if "axis_ambiguity" in item:
        remark += f"; axis_ambiguity={item['axis_ambiguity']}"
    if item.get("direct_channel_zero"):
        remark += "; direct_channel_zero=true"
    if momentum_control_tag is not None:
        if prod(momentum_shape) == 0:
            remark += "; momentum_empty_no_read=true"
        else:
            remark += f"; momentum_first={momentum_control_value}"
            if momentum_shape == (channel,) and channel > 1:
                remark += "; momentum_tail_differs_for_channel=true"
    if scale_zero:
        remark += "; scale_exact_zero=true"
    if pre_folded_beta_zero:
        remark += "; pre_folded_beta_exact_zero=true"
    output_shapes = [shape]
    output_dtypes = [x_dtype]
    output_formats = [feature_format]
    return {
        "testcase_name": name,
        "network_name": "UNKNOWN",
        "op_name": "bn_inference",
        "input_shapes": _shapes_repr(input_shapes),
        "input_dtypes": _tuple_repr(input_dtypes),
        "input_formats": _tuple_repr(input_formats),
        "output_shapes": _shapes_repr(output_shapes),
        "output_dtypes": _tuple_repr(output_dtypes),
        "output_formats": _tuple_repr(output_formats),
        "input_ori_shapes": _shapes_repr(input_shapes),
        "input_ori_formats": _tuple_repr([feature_origin_format, *input_formats[1:]]),
        "output_ori_shapes": _shapes_repr(output_shapes),
        "output_ori_formats": _tuple_repr([feature_origin_format]),
        "attributes": repr(attributes),
        "input_data_ranges": _tuple_repr(input_ranges),
        # Leave these empty so tests use golden.py's per-dtype cross_check/L1 policy.
        "precision_tolerances": "",
        "absolute_precision": "",
        "output_inplace_indexes": "()",
        "output_shape_unknown_indexes": "()",
        "is_enabled": "TRUE",
        "remark": remark,
        "soc_series": "('Ascend950',)",
        "priority": "0",
        "dump_file_prefix": "",
        "manual_input_binaries": "()",
        "manual_golden_binaries": "()",
    }


def _validate(entries, rows):
    if len(entries) != CASE_COUNT or len(rows) != CASE_COUNT:
        raise RuntimeError(f"Expected {CASE_COUNT} cases, got {len(rows)}")

    expected_key_counts = {
        1000: 40,
        2000: 90,
        2001: 90,
        2002: 90,
        2003: 90,
        2100: 40,
        2101: 40,
        2102: 40,
        2103: 40,
        3000: 70,
        3001: 70,
        3002: 70,
        3003: 70,
        3100: 40,
        3101: 40,
        3102: 40,
        3103: 40,
    }
    key_counts = Counter(item["expected_key"] for item in entries)
    if dict(sorted(key_counts.items())) != expected_key_counts:
        raise RuntimeError(
            f"Unexpected tiling-key quota: {dict(sorted(key_counts.items()))}"
        )

    mask_counts = Counter(item["mask"] for item in entries)
    if mask_counts != Counter({0: 250, 1: 250, 2: 250, 3: 250}):
        raise RuntimeError(f"Unexpected optional-mask quota: {mask_counts}")

    kind_counts = Counter(item["kind"] for item in entries)
    expected_kinds = Counter({"NCHW": 184, "NHWC": 330, "ND4": 243, "ND5": 243})
    if kind_counts != expected_kinds:
        raise RuntimeError(f"Unexpected format/rank quota: {kind_counts}")

    origin_counts = Counter(item["origin_format"] for item in entries)
    if set(origin_counts) != PUBLIC_ORIGIN_FORMATS or min(origin_counts.values()) < 40:
        raise RuntimeError(
            f"Insufficient public origin-format coverage: {origin_counts}"
        )

    storage_counts = Counter(item["storage_format"] for item in entries)
    if set(storage_counts) != PUBLIC_FORMATS or min(storage_counts.values()) < 30:
        raise RuntimeError(
            f"Insufficient public storage-format coverage: {storage_counts}"
        )

    dtype_counts = Counter(
        index % len(DTYPE_COMBINATIONS) + 1 for index in range(CASE_COUNT)
    )
    expected_dtype_counts = Counter({**{index: 91 for index in range(1, 11)}, 11: 90})
    if dtype_counts != expected_dtype_counts:
        raise RuntimeError(f"Unexpected dtype quota: {dtype_counts}")

    momentum_counts = Counter(index % 3 for index in range(CASE_COUNT))
    if momentum_counts != Counter({0: 334, 1: 333, 2: 333}):
        raise RuntimeError(f"Unexpected momentum quota: {momentum_counts}")

    mode_counts = Counter(
        _mode_for_case(index, item) for index, item in enumerate(entries)
    )
    if mode_counts != Counter({0: 500, 1: 247, 2: 253}):
        raise RuntimeError(f"Unexpected mode quota: {mode_counts}")
    pre_folded_mask_counts = Counter(
        item["mask"]
        for index, item in enumerate(entries)
        if _mode_for_case(index, item) == 0
    )
    if pre_folded_mask_counts != Counter({0: 167, 1: 166, 3: 167}):
        raise RuntimeError(
            f"Unexpected pre-folded optional-mask quota: {pre_folded_mask_counts}"
        )
    pre_folded_keys = {
        item["expected_key"] + 2000
        for index, item in enumerate(entries)
        if _mode_for_case(index, item) == 0 and item["family"] != "empty"
    }
    if pre_folded_keys != {
        4000,
        4001,
        4003,
        4100,
        4101,
        4103,
        5000,
        5001,
        5003,
        5100,
        5101,
        5103,
    }:
        raise RuntimeError(f"Missing pre-folded tiling-key coverage: {pre_folded_keys}")

    momentum_control_counts = Counter()
    vector_first_control_counts = Counter()
    full_scale_zero_keys = Counter()
    full_scale_zero_dtype_rows = Counter()
    pre_folded_scale_zero_keys = Counter()
    pre_folded_scale_zero_dtype_rows = Counter()
    pre_folded_beta_zero_keys = Counter()
    pre_folded_beta_zero_dtype_rows = Counter()
    pre_folded_beta_zero_masks = Counter()
    for index, item in enumerate(entries):
        mode = _mode_for_case(index, item)
        if item["mask"] == 0 and mode != 0:
            tag, _ = MOMENTUM_CONTROL_VALUES[index % len(MOMENTUM_CONTROL_VALUES)]
            momentum_control_counts[tag] += 1
            if index % 3 == 2 and _channel_count(item) > 1:
                vector_first_control_counts[tag] += 1
        if _scale_zero_for_case(index, item, mode):
            actual_key = item["expected_key"] + (2000 if mode == 0 else 0)
            if mode == 0:
                pre_folded_scale_zero_keys[actual_key] += 1
                pre_folded_scale_zero_dtype_rows[
                    index % len(DTYPE_COMBINATIONS) + 1
                ] += 1
            else:
                full_scale_zero_keys[actual_key] += 1
                full_scale_zero_dtype_rows[index % len(DTYPE_COMBINATIONS) + 1] += 1
        if _pre_folded_beta_zero_for_case(index, item, mode):
            pre_folded_beta_zero_keys[item["expected_key"] + 2000] += 1
            pre_folded_beta_zero_dtype_rows[index % len(DTYPE_COMBINATIONS) + 1] += 1
            pre_folded_beta_zero_masks[item["mask"]] += 1
    expected_momentum_tags = {tag for tag, _ in MOMENTUM_CONTROL_VALUES}
    if set(momentum_control_counts) != expected_momentum_tags:
        raise RuntimeError(
            f"Missing mask-0 momentum controls: {momentum_control_counts}"
        )
    if set(vector_first_control_counts) != expected_momentum_tags:
        raise RuntimeError(
            "Missing nontrivial [C] momentum[0] controls: "
            f"{vector_first_control_counts}"
        )
    if set(full_scale_zero_keys) != {2003, 2103, 3003, 3103}:
        raise RuntimeError(
            f"Missing full-BN mask-3 scale==0 tiling families: {full_scale_zero_keys}"
        )
    if set(full_scale_zero_dtype_rows) != set(range(1, len(DTYPE_COMBINATIONS) + 1)):
        raise RuntimeError(
            f"Missing full-BN mask-3 scale==0 dtype rows: {full_scale_zero_dtype_rows}"
        )
    if set(pre_folded_scale_zero_keys) != {4003, 4103, 5003, 5103}:
        raise RuntimeError(
            "Missing pre-folded mask-3 scale==0 tiling families: "
            f"{pre_folded_scale_zero_keys}"
        )
    if set(pre_folded_scale_zero_dtype_rows) != set(
        range(1, len(DTYPE_COMBINATIONS) + 1)
    ):
        raise RuntimeError(
            "Missing pre-folded mask-3 scale==0 dtype rows: "
            f"{pre_folded_scale_zero_dtype_rows}"
        )
    if set(pre_folded_beta_zero_keys) != {
        4000,
        4001,
        4003,
        4100,
        4101,
        4103,
        5000,
        5001,
        5003,
        5100,
        5101,
        5103,
    }:
        raise RuntimeError(
            f"Missing pre-folded beta==0 tiling keys: {pre_folded_beta_zero_keys}"
        )
    if set(pre_folded_beta_zero_dtype_rows) != set(
        range(1, len(DTYPE_COMBINATIONS) + 1)
    ):
        raise RuntimeError(
            f"Missing pre-folded beta==0 dtype rows: {pre_folded_beta_zero_dtype_rows}"
        )
    if set(pre_folded_beta_zero_masks) != {0, 1, 3}:
        raise RuntimeError(
            f"Missing pre-folded beta==0 optional masks: {pre_folded_beta_zero_masks}"
        )

    names = [row["testcase_name"] for row in rows]
    if len(set(names)) != CASE_COUNT:
        raise RuntimeError("Duplicate testcase names detected")
    signatures = [
        tuple(
            row[column]
            for column in COLUMNS
            if column not in ("testcase_name", "remark")
        )
        for row in rows
    ]
    if len(set(signatures)) != CASE_COUNT:
        raise RuntimeError("Duplicate semantic testcase signatures detected")

    ambiguity_counts = Counter()
    direct_channel_zero_counts = Counter()
    for item in entries:
        shape = item["shape"]
        kind = item["kind"]
        storage_format = item["storage_format"]
        origin_format = item["origin_format"]
        if storage_format not in PUBLIC_FORMATS:
            raise RuntimeError(
                f"Private or unsupported format generated: {storage_format}"
            )
        if origin_format not in PUBLIC_ORIGIN_FORMATS:
            raise RuntimeError(f"Unsupported origin format generated: {origin_format}")
        if kind in ("NCHW", "NHWC", "ND4") and len(shape) != 4:
            raise RuntimeError(f"Invalid rank for {kind}: {shape}")
        if kind == "ND5" and len(shape) != 5:
            raise RuntimeError(f"Invalid rank for ND5: {shape}")
        if storage_format != "ND" and origin_format != storage_format:
            raise RuntimeError(
                f"Direct storage/origin mismatch: {storage_format}/{origin_format}"
            )
        if storage_format in ("NCHW", "NHWC") and len(shape) != 4:
            raise RuntimeError(
                f"Invalid direct 4-D storage rank: {storage_format}/{shape}"
            )
        if storage_format in ("NCDHW", "NDHWC") and len(shape) != 5:
            raise RuntimeError(
                f"Invalid direct 5-D storage rank: {storage_format}/{shape}"
            )
        if origin_format in ("NCHW", "NHWC") and len(shape) != 4:
            raise RuntimeError(f"Invalid origin rank: {origin_format}/{shape}")
        if origin_format in ("NCDHW", "NDHWC") and len(shape) != 5:
            raise RuntimeError(f"Invalid origin rank: {origin_format}/{shape}")
        channel = _channel_count(item)
        if storage_format in ("NCHW", "NCDHW") and shape[1] == 0:
            direct_channel_zero_counts[storage_format] += 1
        if storage_format in ("NHWC", "NDHWC") and shape[-1] == 0:
            direct_channel_zero_counts[storage_format] += 1
        if shape[1] == channel == shape[-1]:
            ambiguity_kind = "empty" if prod(shape) == 0 else "nonempty"
            ambiguity_counts[(storage_format, ambiguity_kind)] += 1
        if prod(shape) > MAX_X_ELEMENTS:
            raise RuntimeError(f"Case exceeds element cap: {kind}/{shape}")

        if item["family"] == "cf_packed":
            q_value = prod(shape[2:]) * channel
            if shape[0] <= 2 * VECTOR_CORE_COUNT or q_value > CF_PACKED_MAX_Q:
                raise RuntimeError(
                    f"Invalid CF packed case: {kind}/{shape}, q={q_value}"
                )
        elif item["family"] == "cf_generic":
            q_value = prod(shape[2:]) * channel
            if shape[0] > 2 * VECTOR_CORE_COUNT and q_value <= CF_PACKED_MAX_Q:
                raise RuntimeError(
                    f"CF generic case would select packed: {kind}/{shape}, q={q_value}"
                )
        elif item["family"] == "cl_packed":
            batch = prod(shape[:-1])
            if channel > CL_PACKED_MAX_C or batch < CL_PACKED_MIN_B:
                raise RuntimeError(f"Invalid CL packed case: {shape}, B={batch}")
        elif item["family"] == "cl_generic":
            batch = prod(shape[:-1])
            if channel <= CL_PACKED_MAX_C and batch >= CL_PACKED_MIN_B:
                raise RuntimeError(
                    f"CL generic case would select packed: {shape}, B={batch}"
                )

    expected_ambiguity_counts = Counter(
        (storage_format, ambiguity_kind)
        for storage_format in ("NCHW", "NHWC", "NCDHW", "NDHWC")
        for ambiguity_kind in ("empty", "nonempty")
    )
    if ambiguity_counts != expected_ambiguity_counts:
        raise RuntimeError(
            f"Unexpected public format axis-ambiguity coverage: {ambiguity_counts}"
        )
    if set(direct_channel_zero_counts) != {"NCHW", "NHWC", "NCDHW", "NDHWC"}:
        raise RuntimeError(
            "Missing direct public-format channel-zero coverage: "
            f"{direct_channel_zero_counts}"
        )


def generate(output_path):
    entries = _build_entries()
    rows = [_make_case(index, item) for index, item in enumerate(entries)]
    _validate(entries, rows)
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    generate(
        Path(__file__).with_name("ttk_kernel_bn_inference_generalization_1000.csv")
    )
