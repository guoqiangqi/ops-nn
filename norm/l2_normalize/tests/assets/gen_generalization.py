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
#
# Generate the L2Normalize arch35 (Ascend950) functional-generalization TTK kernel case set.
#
# Prototype (arch35, aligned to the A2 910B/910C support face):
#   input   : x            -- format ND, rank 1-8
#   output  : y            -- same shape/dtype as x
#   dtype   : float16 / float32   (NO bf16)
#   attrs   : axis (ListInt, default [], unique axes incl. negative/non-adjacent),
#             eps  (Float, default 1e-4, floors the SUM OF SQUARES)
#
# Template-mode coverage (routing replicated from op_host/arch35/l2_normalize_tiling.cpp:
# drop length-1 dims -> merge adjacent same-kind dims -> segment description):
#   mode 0 Empty       : totalNum == 0 (non-contract implementation path; excluded here)
#   mode 1 FullLoad    : simple innermost D <= UB_FACTOR_FULL_LOAD (6144)
#   mode 2 SplitD      : simple innermost 6144 < D <= SPLIT_D_MAX_ELEMENTS (1048576)
#   mode 3 Strided     : non-simple layout, inner > 1, or D > SPLIT_D_MAX_ELEMENTS
#   mode 4 Elementwise : no reducible segment (axis empty, or every reduce axis has length 1)
#
# Golden is computed live by tests/assets/golden.py in fp64 (torch composition, same math contract).
# Precision follows ops-precision-standard: fp16 rtol/atol=1.953125e-3;
# fp32 rtol=9.765625e-4 and atol=1.52587890625e-5.
#
# Reproducible: each random case draws its shape/dtype/attrs from a per-case RNG seeded by
# md5(stable case key), so the set is stable and order-independent.
#
# Usage: python3 gen_generalization.py [out.csv]
#   default out = <this dir>/generalization.csv

import ast
import csv
import hashlib
import os
import random
import sys

OP_NAME = "l2_normalize"
UB_FACTOR_FULL_LOAD = (
    6144  # full-load threshold (fp32 elements), matches tiling + kernel
)
SPLIT_D_MAX_ELEMENTS = 1_048_576  # 4096 elements/chunk * 256 packed partial sums
MAX_NUMEL = 2_000_000  # per-tensor element cap to keep case data bounded
DEFAULT_EPS = 0.0001  # proto/contract default (1e-4)

MODE_EMPTY = 0
MODE_FULL_LOAD = 1
MODE_SPLIT_D = 2
MODE_STRIDED = 3
MODE_ELEMENTWISE = 4
MODE_NAMES = {
    MODE_EMPTY: "empty",
    MODE_FULL_LOAD: "full_load",
    MODE_SPLIT_D: "split_d",
    MODE_STRIDED: "strided",
    MODE_ELEMENTWISE: "elementwise",
}

# dtype -> (rtol/precision_tolerances value, absolute_precision string)
DTYPES = {
    "float32": (0.0009765625, "1.52587890625e-5"),
    "float16": (0.001953125, "1.953125e-3"),
}
TAG = {"float32": "f32", "float16": "f16"}

# eps variety. eps floors the SUM OF SQUARES, so a large eps combined with the small input range
# below deliberately drives the sqrt(eps) branch.
EPS_POOL = [1e-12, 1e-6, 1e-5, 1e-2, 1.0]

# Input ranges: the tiny range makes sum(x^2) fall under eps for most groups (eps-floor branch).
RANGE_NORMAL = [-1, 1]
RANGE_TINY = [-0.0005, 0.0005]

HDR = [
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


def rng_for(key):
    """Deterministic per-case RNG seeded from md5(key) (reproducible, order-independent)."""
    seed = int(hashlib.md5(str(key).encode()).hexdigest(), 16) & 0xFFFFFFFF
    rng = random.Random()
    rng.seed(seed)
    return rng


def numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def classify(shape, axis):
    """Replicates op_host BuildLayout + SelectTemplate.

    Returns (template_mode, outer, D, inner, runNum).
    """
    rank = len(shape)
    total = numel(shape)
    if total == 0:
        return MODE_EMPTY, 0, 0, 0, 0

    is_reduce = [False] * rank
    for a in axis:
        aa = a + rank if a < 0 else a
        is_reduce[aa] = True

    # drop length-1 dims, remembering each kept dim's GM stride
    dims = []
    suffix = 1
    for i in range(rank - 1, -1, -1):
        if shape[i] > 1:
            dims.append([shape[i], suffix, is_reduce[i]])
        suffix *= shape[i]
    dims.reverse()

    # merge adjacent same-kind dims; the merged stride is the innermost member's stride
    segs = []
    for length, stride, red in dims:
        if segs and segs[-1][2] == red:
            segs[-1][0] *= length
            segs[-1][1] = stride
        else:
            segs.append([length, stride, red])

    last_reduce = -1
    for i in range(len(segs) - 1, -1, -1):
        if segs[i][2]:
            last_reduce = i
            break
    if last_reduce < 0:
        return MODE_ELEMENTWISE, total, 1, 1, 1

    dlen = segs[last_reduce][0]
    inner = segs[last_reduce][1]
    outer = 1
    run_num = 1
    outer_segs = 0
    for i in range(last_reduce):
        if segs[i][2]:
            run_num *= segs[i][0]
        else:
            outer *= segs[i][0]
            outer_segs += 1

    simple = run_num == 1 and outer_segs <= 1
    if simple and inner == 1:
        if dlen <= UB_FACTOR_FULL_LOAD:
            mode = MODE_FULL_LOAD
        elif dlen <= SPLIT_D_MAX_ELEMENTS:
            mode = MODE_SPLIT_D
        else:
            mode = MODE_STRIDED
    else:
        mode = MODE_STRIDED
    return mode, outer, dlen, inner, run_num


def make_row(
    name,
    dtype,
    shape,
    axis,
    eps,
    rng_range,
    remark,
    axis_present=True,
    eps_present=True,
):
    rtol, atol = DTYPES[dtype]
    shp = tuple(int(s) for s in shape)
    attributes = {}
    if axis_present:
        attributes["axis"] = [int(a) for a in axis]
    if eps_present:
        attributes["eps"] = eps
    row = {
        "testcase_name": name,
        "network_name": "UNKNOWN",
        "op_name": OP_NAME,
        "input_shapes": repr((shp,)),
        "input_dtypes": repr((dtype,)),
        "input_formats": repr(("ND",)),
        "output_shapes": repr((shp,)),
        "output_dtypes": repr((dtype,)),
        "output_formats": repr(("ND",)),
        "input_ori_shapes": repr((shp,)),
        "input_ori_formats": repr(("ND",)),
        "output_ori_shapes": "",
        "output_ori_formats": "",
        "attributes": repr(attributes),
        "input_data_ranges": repr([list(rng_range)]),
        "precision_tolerances": repr(((rtol, rtol),)),
        "absolute_precision": atol,
        "output_inplace_indexes": "()",
        "output_shape_unknown_indexes": "()",
        "is_enabled": "1",
        "remark": remark,
        "soc_series": "",
        "priority": "",
        "dump_file_prefix": "",
        "manual_input_binaries": "()",
        "manual_golden_binaries": "()",
    }
    return [row[c] for c in HDR]


def axis_tag(axis, axis_present=True):
    if not axis_present:
        return "aDEFAULT"
    if not axis:
        return "aNONE"
    return "a" + "_".join(str(a).replace("-", "m") for a in axis)


def add_case(
    rows,
    seen,
    dtype,
    shape,
    axis,
    eps,
    prefix,
    rng_range=RANGE_NORMAL,
    *,
    axis_present=True,
    eps_present=True,
):
    mode, outer, dlen, inner, run_num = classify(shape, axis)
    shp_s = "x".join(str(s) for s in shape)
    eps_tag = "_eDEFAULT" if not eps_present else ""
    base = (
        f"{OP_NAME}_{prefix}_{TAG[dtype]}_m{mode}_{shp_s}_"
        f"{axis_tag(axis, axis_present)}{eps_tag}"
    )
    name = base
    n = 1
    while name in seen:  # guard against collisions
        n += 1
        name = f"{base}_{n}"
    seen.add(name)
    remark = (
        f"mode{mode}({MODE_NAMES[mode]}) {dtype} shape[{shp_s}] "
        f"axis={'<default []>' if not axis_present else list(axis)} "
        f"eps={'<default 1e-4>' if not eps_present else eps} "
        f"outer={outer} D={dlen} inner={inner} runNum={run_num}"
    )
    rows.append(
        make_row(
            name,
            dtype,
            shape,
            axis,
            eps,
            rng_range,
            remark,
            axis_present,
            eps_present,
        )
    )
    return mode


# ---------------------------------------------------------------------------
# Part A: systematic boundary cases (deterministic, both dtypes)
# ---------------------------------------------------------------------------
def build_systematic(rows, seen):
    dts = list(DTYPES)

    # A1  mode 1 full_load (single innermost reduce segment): aligned vs non-aligned D pairs,
    #     single/multi-core, tail blocks.  (outer, D, axis)
    full_specs = [
        ((1, 1), [1]),  # single element / single group / single core
        ((1, 8), [1]),  # single row, aligned
        ((1, 17), [1]),  # single row, non-aligned tail
        ((7, 64), [1]),  # sub-core, aligned
        ((32, 128), [1]),  # aligned
        ((48, 100), [-1]),  # non-aligned tail, negative axis
        ((65, 127), [1]),  # multi-core tail + non-aligned D
        ((100, 33), [-1]),  # small non-aligned tail
        ((256, 256), [1]),  # aligned mid
        ((512, 511), [1]),  # non-aligned, multi-core
        ((1000, 1024), [-1]),  # large multi-core, aligned
        ((13, 6144), [1]),  # D == threshold, still full_load
        ((16, 6143), [1]),  # just under threshold, non-aligned
        ((2048, 32), [1]),  # many rows, tiny D (deep multi-core)
        ((33, 4096), [-1]),  # aligned large D
        ((128, 257), [1]),  # non-aligned prime-ish D
        ((128,), [0]),  # 1D full reduce
        ((129,), [-1]),  # 1D non-aligned
        ((3, 4, 5), [2]),  # 3D last axis
        ((2, 3, 4, 5), [-1]),  # 4D last axis via negative
        ((7, 11, 13), [2]),  # 3D prime dims
        ((2, 2, 2, 2, 2, 2, 8), [6]),  # 7D (rank-7 support boundary)
        ((2, 2, 2, 2, 2, 2, 2, 8), [7]),  # 8D (prototype rank ceiling)
    ]
    for dt in dts:
        for shape, axis in full_specs:
            add_case(rows, seen, dt, shape, axis, DEFAULT_EPS, "bd")

    # A2  mode 2 split_d (single innermost reduce segment, 6144 < D <= 1048576).
    split_specs = [
        ((1, 6145), [1]),  # just over threshold, single group/core
        ((8, 8192), [1]),  # pow2
        ((8, 10000), [1]),  # non-pow2
        ((16, 8192), [-1]),  # pow2, multi-core, negative axis
        ((4, 12288), [1]),  # larger pow2-ish
        ((2, 16384), [1]),  # ceiling probe: very large D
        ((32, 7000), [1]),  # multi-core, moderate over threshold
        ((64, 6400), [-1]),  # multi-core, just over
        ((3, 9973), [1]),  # prime D
        ((1, 6145), [-1]),  # threshold+1, negative axis
        ((1, SPLIT_D_MAX_ELEMENTS), [1]),  # packed-partial capacity boundary
    ]
    for dt in dts:
        for shape, axis in split_specs:
            add_case(rows, seen, dt, shape, axis, DEFAULT_EPS, "bd")

    # A3  mode 3 strided, including inner > 1 and D above split-D capacity.
    strided_specs = [
        ((4, 8, 16, 16), [1]),  # 4D shape mnemonic only; public/CSV format remains ND
        ((2, 3, 4), [1]),  # tiny 3D
        ((8, 16, 32), [1]),  # 3D
        ((4, 4, 4, 4), [1]),  # 4D inner=16
        ((4, 4, 4, 4), [2]),  # 4D axis=2 inner=4
        ((2, 64, 7, 7), [1]),  # 4D non-aligned inner=49; public/CSV format remains ND
        ((1, 3, 224, 224), [1]),  # image-like, big inner=50176
        ((2, 32, 17), [1]),  # inner=17 non-aligned
        ((3, 5, 8, 9), [2]),  # axis=2 middle: outer15 D8 inner9
        ((2, 3, 4, 5), [-2]),  # negative middle axis
        ((16, 16, 16), [1]),  # cube
        ((4, 8, 3, 3), [1]),  # inner=9
        ((32, 512), [0]),  # first-axis reduce, inner=512
        ((2, 20000, 8), [1]),  # large D + inner>1 -> forces the dFactor split
        (
            (1, SPLIT_D_MAX_ELEMENTS + 1),
            [1],
        ),  # simple inner=1 but split-D capacity exceeded
    ]
    for dt in dts:
        for shape, axis in strided_specs:
            add_case(rows, seen, dt, shape, axis, DEFAULT_EPS, "bd")

    # A4  multi-axis: adjacent (merges into one segment) and non-adjacent (runNum > 1).
    multi_specs = [
        ((4, 8, 16), [1, 2]),  # adjacent -> merges, inner==1 -> full_load
        ((4, 8, 16), [0, 1]),  # adjacent prefix -> inner=16 -> strided
        ((4, 8, 16), [0, 2]),  # non-adjacent -> runNum=4
        ((2, 3, 4, 5), [0, 2]),  # non-adjacent, 4D
        ((2, 3, 4, 5), [1, 3]),  # non-adjacent, trailing reduce
        ((2, 3, 4, 5), [0, 3]),  # non-adjacent, both ends
        ((4, 6, 8, 10), [0, 2]),  # non-adjacent, bigger
        ((32, 64), [0, 1]),  # all axes -> single group, single core
        ((3, 4, 5), [0, 1, 2]),  # all axes, 3D
        ((8, 9, 10), [2, 0]),  # unsorted input order -> same as [0,2]
        ((8, 9, 10), [-2, 0]),  # unique negative + unsorted axes
        ((4, 1, 8), [0, 2]),  # length-1 dim dropped -> becomes contiguous
        ((4, 1, 8), [1]),  # only a length-1 reduce axis -> elementwise
        ((2, 3, 4, 5, 6), [1, 3]),  # 5D non-adjacent
        ((2, 2, 2, 2, 2, 2), [0, 2, 4]),  # 6D three reduce segments
        ((2, 3, 2, 3, 2, 3, 2), [0, 2, 4, 6]),  # 7D non-adjacent reduce segments
    ]
    for dt in dts:
        for shape, axis in multi_specs:
            add_case(rows, seen, dt, shape, axis, DEFAULT_EPS, "bd")

    # A5  mode 4 elementwise (empty axis == no reduction).
    elementwise_specs = [
        ((1,), []),
        ((37,), []),
        ((64, 128), []),
        ((8, 8, 8), []),
        ((1000,), []),
        ((3, 5, 7, 9), []),
        ((65535,), []),
    ]
    for dt in dts:
        # Exercise the actual OPTIONAL-attribute default paths, not only values equal to defaults.
        # Effective semantics stay identical to the three original elementwise boundary cases.
        add_case(
            rows,
            seen,
            dt,
            elementwise_specs[0][0],
            [],
            DEFAULT_EPS,
            "bd",
            axis_present=False,
            eps_present=False,
        )
        add_case(
            rows,
            seen,
            dt,
            elementwise_specs[1][0],
            [],
            DEFAULT_EPS,
            "bd",
            axis_present=False,
        )
        add_case(
            rows,
            seen,
            dt,
            elementwise_specs[2][0],
            [],
            DEFAULT_EPS,
            "bd",
            eps_present=False,
        )
        for shape, axis in elementwise_specs[3:]:
            add_case(rows, seen, dt, shape, axis, DEFAULT_EPS, "bd")

    # A6  public rank/axis boundary coverage: enumerate every axis position for rank 1-8 and
    #     add one singleton-dimension layout per rank.  Zero-sized tensors are deliberately
    #     excluded from this formal support set; the existing mode-0 path is exercised only by
    #     the separate non-contract regression evidence.
    rank_axis_specs = []
    for rank in range(1, 9):
        base = [2 + (i % 3) for i in range(rank)]
        for axis_pos in range(rank):
            rank_axis_specs.append((tuple(base), [axis_pos]))
        if rank >= 2:
            shape = list(base)
            shape[0] = 1
            shape[-1] = rank + 5
            rank_axis_specs.append((tuple(shape), [rank // 2]))
    rank_axis_specs.append(((1, 4), []))
    for dt in dts:
        for shape, axis in rank_axis_specs:
            add_case(rows, seen, dt, shape, axis, DEFAULT_EPS, "bd")

    # A7  eps variety + the eps-floor branch (sum(x^2) < eps -> denominator is sqrt(eps)).
    for dt in dts:
        for eps in EPS_POOL:
            add_case(rows, seen, dt, (64, 256), [1], eps, "bd")
        for shape, axis in [((8, 16), [1]), ((4, 8, 16), [1]), ((64, 128), [])]:
            add_case(rows, seen, dt, shape, axis, DEFAULT_EPS, "epsfloor", RANGE_TINY)
        # all-zero-ish input on every template
        add_case(rows, seen, dt, (2, 8192), [1], DEFAULT_EPS, "epsfloor", RANGE_TINY)
        add_case(
            rows, seen, dt, (4, 8, 16), [0, 2], DEFAULT_EPS, "epsfloor", RANGE_TINY
        )


# ---------------------------------------------------------------------------
# Part B: random main body (reproducible per-case), category-weighted.
# ---------------------------------------------------------------------------
ALIGNED_D = [
    8,
    16,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
]
ODD_D = [
    1,
    3,
    7,
    15,
    17,
    31,
    33,
    63,
    65,
    100,
    127,
    129,
    255,
    257,
    333,
    511,
    700,
    1000,
    1023,
    1500,
    2000,
    3000,
    3333,
    5000,
    5001,
    6143,
]
FULL_D = ALIGNED_D + ODD_D
SPLIT_D = [6145, 6400, 7000, 7168, 8000, 8192, 9973, 10000, 12000, 12288, 14000, 16384]
OUTER_FULL = [
    1,
    2,
    3,
    4,
    7,
    8,
    13,
    16,
    31,
    32,
    48,
    64,
    65,
    100,
    128,
    200,
    256,
    512,
    1000,
    2048,
    4096,
]
OUTER_SPLIT = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
OUTER_AXIS = [1, 2, 3, 4, 8, 16]
STRIDED_D = [2, 3, 4, 8, 16, 17, 32, 33, 64, 100, 128, 256]
INNER_AXIS = [2, 3, 4, 5, 7, 8, 9, 16, 32]
SMALL_AXIS = [2, 3, 4, 5, 6, 8]


def cap_numel(dims, protect_from):
    """Shrink outer axes (indices < protect_from) to 1 until product <= MAX_NUMEL."""
    dims = list(dims)
    i = 0
    while numel(dims) > MAX_NUMEL and i < protect_from:
        dims[i] = 1
        i += 1
    return dims


def draw_full(rng):
    kind = rng.choice(["2d", "2d", "2d", "3d", "1d"])
    d = rng.choice(FULL_D)
    if kind == "1d":
        return (d,), [rng.choice([0, -1])]
    if kind == "2d":
        outer = rng.choice(OUTER_FULL)
        dims = cap_numel([outer, d], 1)
        return tuple(dims), [rng.choice([1, -1])]
    a = rng.choice(OUTER_AXIS)
    b = rng.choice(OUTER_FULL)
    dims = cap_numel([a, b, d], 2)
    return tuple(dims), [rng.choice([2, -1])]


def draw_split(rng):
    d = rng.choice(SPLIT_D)
    if rng.random() < 0.8:
        outer = rng.choice(OUTER_SPLIT)
        dims = cap_numel([outer, d], 1)
        return tuple(dims), [rng.choice([1, -1])]
    a = rng.choice([1, 2, 3, 4])
    b = rng.choice([1, 2, 3, 4])
    dims = cap_numel([a, b, d], 2)
    return tuple(dims), [rng.choice([2, -1])]


def draw_strided(rng):
    rank = rng.choice([3, 4, 4, 4, 5])
    axpos = rng.randint(1, rank - 2)  # middle axis: guarantees >= 1 trailing axis
    dims = []
    for ax in range(rank):
        if ax < axpos:
            dims.append(rng.choice(OUTER_AXIS))
        elif ax == axpos:
            dims.append(rng.choice(STRIDED_D))
        else:
            dims.append(rng.choice(INNER_AXIS))
    dims = cap_numel(dims, axpos)
    ax = axpos if rng.random() < 0.7 else axpos - rank
    return tuple(dims), [ax]


def draw_multi_axis(rng):
    """Unique-axis cases: adjacent, non-adjacent, all, unsorted, and negative."""
    rank = rng.choice([3, 3, 4, 4, 5])
    dims = [rng.choice(SMALL_AXIS) for _ in range(rank)]
    mode = rng.choice(
        ["adjacent", "nonadjacent", "nonadjacent", "all", "unsorted", "negative"]
    )
    if mode == "adjacent":
        start = rng.randint(0, rank - 2)
        axis = [start, start + 1]
    elif mode == "nonadjacent":
        first = rng.randint(0, rank - 3)
        second = rng.randint(first + 2, rank - 1)
        axis = [first, second]
    elif mode == "all":
        axis = list(range(rank))
    elif mode == "unsorted":
        first = rng.randint(0, rank - 2)
        second = rng.randint(first + 1, rank - 1)
        axis = [second, first]
    else:
        a = rng.randint(0, rank - 1)
        axis = [a - rank]
    if (
        rng.random() < 0.25
    ):  # sprinkle length-1 dims so the drop/merge path gets exercised
        dims[rng.randint(0, rank - 1)] = 1
    dims = cap_numel(dims, rank - 1)
    return tuple(dims), axis


def draw_elementwise(rng):
    rank = rng.choice([1, 1, 2, 2, 3, 4])
    dims = [rng.choice([1, 3, 7, 8, 16, 33, 64, 128, 257]) for _ in range(rank)]
    dims = cap_numel(dims, rank - 1)
    return tuple(dims), []


def build_random(rows, seen, count):
    cats = (
        (["full"] * 39)
        + (["split"] * 14)
        + (["strided"] * 24)
        + (["multi"] * 17)
        + (["elementwise"] * 6)
    )
    for i in range(count):
        rng = rng_for(f"l2n_rand_{i}")
        dtype = rng.choice(list(DTYPES))
        cat = rng.choice(cats)
        if cat == "full":
            shape, axis = draw_full(rng)
        elif cat == "split":
            shape, axis = draw_split(rng)
        elif cat == "strided":
            shape, axis = draw_strided(rng)
        elif cat == "multi":
            shape, axis = draw_multi_axis(rng)
        elif cat == "elementwise":
            shape, axis = draw_elementwise(rng)
        eps = DEFAULT_EPS if rng.random() < 0.9 else rng.choice(EPS_POOL)
        rng_range = RANGE_TINY if rng.random() < 0.08 else RANGE_NORMAL
        add_case(rows, seen, dtype, shape, axis, eps, f"rand{i:04d}", rng_range)


def main():
    out = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "generalization.csv"
        )
    )

    rows = []
    seen = set()
    build_systematic(rows, seen)
    # 252 systematic + 748 deterministic random cases = the process-required 1000.
    build_random(rows, seen, 748)

    if len(rows) != 1000:
        raise RuntimeError(
            f"expected exactly 1000 generalization cases, got {len(rows)}"
        )

    # Formal delivery cases are restricted to the public contract plus the approved axis
    # supplement.  Existing zero-sized and duplicate-axis behavior is retained and tested in a
    # separate non-contract regression set, never promoted by this generator.
    for row in rows:
        case = dict(zip(HDR, row))
        shape = ast.literal_eval(case["input_shapes"])[0]
        attrs = ast.literal_eval(case["attributes"])
        axis = attrs.get("axis", [])
        normalized = [value + len(shape) if value < 0 else value for value in axis]
        if any(length == 0 for length in shape):
            raise RuntimeError(
                f"formal case contains zero-sized tensor: {case['testcase_name']}"
            )
        if len(normalized) != len(set(normalized)):
            raise RuntimeError(
                f"formal case contains duplicate axes: {case['testcase_name']}"
            )
        if attrs.get("eps", DEFAULT_EPS) <= 0:
            raise RuntimeError(
                f"formal case contains non-positive eps: {case['testcase_name']}"
            )

    output_dir = os.path.dirname(os.path.abspath(out))
    os.makedirs(output_dir, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        w.writerow(HDR)
        w.writerows(rows)

    # ---- coverage report ----
    from collections import Counter

    mode_c, dt_c, rank_c = Counter(), Counter(), Counter()
    for r in rows:
        d = dict(zip(HDR, r))
        shape = ast.literal_eval(d["output_shapes"])[0]
        axis = ast.literal_eval(d["attributes"]).get("axis", [])
        dtype = ast.literal_eval(d["input_dtypes"])[0]
        mode = classify(shape, axis)[0]
        mode_c[f"{mode}:{MODE_NAMES[mode]}"] += 1
        dt_c[dtype] += 1
        rank_c[len(shape)] += 1
    print(f"generated {len(rows)} cases -> {out}")
    print("  by template mode:", dict(sorted(mode_c.items())))
    print("  by dtype    :", dict(sorted(dt_c.items())))
    print("  by rank     :", dict(sorted(rank_c.items())))


if __name__ == "__main__":
    main()
