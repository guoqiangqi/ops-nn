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

"""Append reproducible cases for every dtype declared by MaxPoolV3Grad.

The existing SIMD branch targets are preserved. Each dtype receives the same
32 cases per layout: 24 fixed boundaries, 7 random shapes, and an empty tensor
with a plane exceeding int32 indices. The latter checks dispatch/early return,
not execution of nonempty uint64 index loops. Invalid-input rejection belongs
to host UT, not accuracy ST. Run with --seed 20261112 to reproduce this CSV.
"""

import argparse
import ast
import collections
import csv
import random
from pathlib import Path

DTYPES = (
    "float32",
    "float16",
    "bfloat16",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "int64",
)


def make_case(
    dtype,
    layout,
    name,
    *,
    n=2,
    h=9,
    w=11,
    c=7,
    kh=3,
    kw=3,
    sh=2,
    sw=2,
    mode="CALCULATED",
    pads=(0, 0, 0, 0),
    ceil=False,
    global_pooling=False,
    ties=False,
):
    if global_pooling:
        oh = ow = 1
    elif mode == "SAME":
        oh, ow = (h + sh - 1) // sh, (w + sw - 1) // sw
    else:
        top, bottom, left, right = pads if mode == "CALCULATED" else (0, 0, 0, 0)
        extra_h, extra_w = (sh - 1, sw - 1) if ceil and mode == "CALCULATED" else (0, 0)
        oh = (h + top + bottom - kh + extra_h) // sh + 1
        ow = (w + left + right - kw + extra_w) // sw + 1
        if ceil and mode == "CALCULATED":
            oh -= (oh - 1) * sh >= h + top
            ow -= (ow - 1) * sw >= w + left
        oh, ow = max(oh, 0), max(ow, 0)
    if h == 0 or w == 0:
        oh = ow = 0
    if layout == "NHWC":
        x, y = (n, h, w, c), (n, oh, ow, c)
        kernel, strides = [1, kh, kw, 1], [1, sh, sw, 1]
    else:
        x, y = (n, c, h, w), (n, c, oh, ow)
        kernel, strides = [1, 1, kh, kw], [1, 1, sh, sw]
    integer = dtype.startswith(("int", "uint"))
    lo = 0 if dtype.startswith("uint") else -7
    glo = 0 if dtype.startswith("uint") else -3
    ranges = ((1, 1) if ties else (lo, 7, 0, 1), (0, 0), (glo, 3, 0, 1))
    remark = "common=" + name
    if integer or layout == "NCHW" or not all(x) or not all(y):
        key = (
            (18 if layout == "NHWC" else 2)
            if name == "indices64_empty"
            else (274 if layout == "NHWC" else 258)
        )
        remark += f";expected_key={key}"
    if name == "extrema" and integer:
        remark += ";exact_dtype_extrema_in_input_and_grad"
    if name == "ordering" and integer:
        remark += ";adjacent_integer_ordering_without_float_conversion"
    return dict(
        testcase_name=f"general_dtype_{dtype}_{layout.lower()}_{name}",
        op_name="max_pool_v3_grad",
        input_shapes=repr((x, y, y)),
        input_dtypes=repr((dtype,) * 3),
        output_shapes=repr((x,)),
        output_dtypes=repr((dtype,)),
        input_formats=repr((layout,) * 3),
        output_formats=repr((layout,)),
        attributes=repr(
            dict(
                ksize=kernel,
                strides=strides,
                padding_mode=mode,
                pads=list(pads),
                data_format=layout,
                global_pooling=global_pooling,
                ceil_mode=ceil,
            )
        ),
        input_data_ranges=repr(ranges),
        remark=remark,
    )


def generate(seed):
    fixed = [
        ("identity", dict(kh=1, kw=1, sh=1, sw=1)),
        ("disjoint", dict(h=8, w=12, kh=2, kw=3, sh=2, sw=3)),
        ("same_odd", dict(mode="SAME")),
        ("same_even", dict(mode="SAME", kh=4, kw=2, sh=3, sw=2)),
        ("stride_gaps", dict(h=13, w=17, kh=1, kw=2, sh=5, sw=7, mode="SAME")),
        ("asymmetric", dict(pads=(2, 0, 1, 2))),
        ("ceil_partial", dict(h=4, w=4, ceil=True, ties=True)),
        ("ceil_drop", dict(h=4, w=4, pads=(0, 2, 0, 2), ceil=True, ties=True)),
        ("valid_ceil_ignored", dict(h=4, w=4, mode="VALID", ceil=True)),
        ("global_small", dict(h=5, w=7, global_pooling=True)),
        ("global_big", dict(h=9, w=15, global_pooling=True)),
        ("kernel127", dict(h=5, w=131, kh=1, kw=127, sh=2, sw=63, mode="SAME")),
        ("kernel128", dict(h=12, w=20, kh=8, kw=16, sh=3, sw=5, mode="SAME")),
        ("kernel129", dict(h=5, w=133, kh=1, kw=129, sh=2, sw=63, mode="SAME")),
        ("overlap255", dict(h=17, w=19, kh=15, kw=17, sh=1, sw=1, mode="SAME")),
        ("overlap256", dict(h=17, w=19, kh=16, kw=16, sh=1, sw=1, mode="SAME")),
        ("empty_n", dict(n=0)),
        ("empty_c", dict(c=0)),
        ("empty_h", dict(h=0)),
        ("empty_w", dict(w=0)),
        ("empty_grad", dict(h=2, w=2, sh=1, sw=1, mode="VALID")),
        ("ties", dict(pads=(2, 0, 1, 2), ceil=True, ties=True)),
        ("extrema", dict(h=3, w=5, kh=1, kw=1, sh=1, sw=1)),
        ("ordering", dict(h=4, w=4, kh=2, kw=2, sh=2, sw=2)),
    ]
    rows = []
    for dtype in DTYPES:
        for layout in ("NCHW", "NHWC"):
            for name, args in fixed:
                rows.append(make_case(dtype, layout, name, **args))
            # Identical shape choices across dtypes make missing coverage visible.
            rng = random.Random(f"{seed}:{layout}")
            for i in range(7):
                rows.append(
                    make_case(
                        dtype,
                        layout,
                        f"random_{seed}_{i:02d}",
                        n=rng.choice([1, 2, 5]),
                        h=rng.randint(17, 39),
                        w=rng.randint(19, 43),
                        c=rng.choice([1, 8, 16, 17, 33, 65, 129]),
                        kh=rng.randint(1, 7),
                        kw=rng.randint(1, 9),
                        sh=rng.randint(1, 7),
                        sw=rng.randint(1, 7),
                        mode=("CALCULATED", "SAME", "VALID")[i % 3],
                        ceil=bool(i % 2),
                    )
                )
            rows.append(
                make_case(
                    dtype,
                    layout,
                    "indices64_empty",
                    n=0,
                    h=65536,
                    w=65536,
                    c=1,
                    kh=1,
                    kw=1,
                    sh=1,
                    sw=1,
                    mode="VALID",
                )
            )
    assert len(rows) == 576
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).with_name(
            "ttk_kernel_max_pool_v3_grad_generalization.csv"
        ),
    )
    args = parser.parse_args()
    with args.csv.open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        existing = [
            r for r in reader if not r["testcase_name"].startswith("general_dtype_")
        ]
    additions = generate(args.seed)
    # Host buffer searches and both streaming template choices also need half
    # precision targets; float32 backward packing remains dtype-specific.
    suffixes = (
        "adjust_h_aligned",
        "adjust_h_unaligned",
        "c_binary_ub",
        "ub_w_shrink",
        "adjust_n_ub_253",
        "adjust_n_ub_221",
        "big_splith_no_check",
        "big_splitw_no_check",
    )
    by_name = {r["testcase_name"]: r for r in existing}
    for dtype in ("float16", "bfloat16"):
        for suffix in suffixes:
            row = dict(by_name["general_cov_float32_" + suffix])
            row["testcase_name"] = f"general_dtype_cov_{dtype}_{suffix}"
            row["input_dtypes"] = repr((dtype,) * 3)
            row["output_dtypes"] = repr((dtype,))
            shapes = ast.literal_eval(row["input_shapes"])
            shapes = tuple(shape[:-1] + (shape[-1] * 2,) for shape in shapes)
            row["input_shapes"] = repr(shapes)
            row["output_shapes"] = repr((shapes[0],))
            row["remark"] = row["remark"].replace("compensated,", "")
            if suffix.startswith("adjust_n_ub_"):
                shapes = tuple(shape[:-1] + (16,) for shape in shapes)
                row["input_shapes"] = repr(shapes)
                row["output_shapes"] = repr((shapes[0],))
            elif suffix in ("big_splith_no_check", "big_splitw_no_check"):
                # For half precision, double-buffered forward bytes equal
                # float32 output bytes. A whole output tile that fits also
                # fits its whole valid pooling window, so no-check streaming
                # splits are unreachable. Check the reachable whole-window
                # branch here; existing range-check cases cover H/W streaming.
                height = suffix == "big_splith_no_check"
                row = make_case(
                    dtype,
                    "NHWC",
                    "whole_window",
                    n=64,
                    h=64 if height else 1,
                    w=60 if height else 255,
                    c=8 if height else 224,
                    kh=64 if height else 1,
                    kw=60 if height else 255,
                    sh=63 if height else 1,
                    sw=60 if height else 63,
                    mode="VALID",
                )
                axis = "h" if height else "w"
                row["testcase_name"] = (
                    f"general_dtype_cov_{dtype}_big_whole_{axis}_no_check"
                )
                row["remark"] = "big_no_split,nhwc_no_check"
            additions.append(row)
    rows = existing + additions
    assert len({r["testcase_name"] for r in rows}) == len(rows)
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Total:", len(rows), "Added:", len(rows) - len(existing))
    print(
        dict(collections.Counter(ast.literal_eval(r["input_dtypes"])[0] for r in rows))
    )


if __name__ == "__main__":
    main()
