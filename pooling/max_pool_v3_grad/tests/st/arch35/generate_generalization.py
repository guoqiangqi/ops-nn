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

"""Generate deterministic boundary and randomized kernel cases for three_way.py."""

import argparse
import csv
import random
from pathlib import Path


def make_case(
    name,
    dtype,
    n,
    h,
    w,
    c,
    kh,
    kw,
    sh,
    sw,
    mode="CALCULATED",
    pads=(0, 0, 0, 0),
    ceil=False,
    layout="NHWC",
    ranges=None,
    global_pooling=False,
):
    if global_pooling:
        oh = ow = 1
    elif mode == "SAME":
        oh, ow = (h + sh - 1) // sh, (w + sw - 1) // sw
    else:
        top, bottom, left, right = pads if mode == "CALCULATED" else (0, 0, 0, 0)
        use_ceil = ceil and mode == "CALCULATED"
        extra_h, extra_w = (sh - 1, sw - 1) if use_ceil else (0, 0)
        oh = (h + top + bottom - kh + extra_h) // sh + 1
        ow = (w + left + right - kw + extra_w) // sw + 1
        if use_ceil and (oh - 1) * sh >= h + top:
            oh -= 1
        if use_ceil and (ow - 1) * sw >= w + left:
            ow -= 1
    if oh <= 0 or ow <= 0:
        return None
    if layout == "NHWC":
        x, y = (n, h, w, c), (n, oh, ow, c)
        ksize, strides = [1, kh, kw, 1], [1, sh, sw, 1]
    else:
        x, y = (n, c, h, w), (n, c, oh, ow)
        ksize, strides = [1, 1, kh, kw], [1, 1, sh, sw]
    attrs = dict(
        ksize=ksize,
        strides=strides,
        padding_mode=mode,
        pads=list(pads),
        data_format=layout,
        global_pooling=global_pooling,
        ceil_mode=ceil,
    )
    return dict(
        testcase_name=name,
        op_name="max_pool_v3_grad",
        input_shapes=repr((x, y, y)),
        input_dtypes=repr((dtype,) * 3),
        output_shapes=repr((x,)),
        output_dtypes=repr((dtype,)),
        input_formats=repr((layout,) * 3),
        output_formats=repr((layout,)),
        attributes=repr(attrs),
        input_data_ranges=ranges or "((-9, 9, -1, 0, 1), (0, 0), (-3, 3, -1, 0, 1))",
    )


def generate(seed):
    rows = []
    channels = [
        1,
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
        127,
        128,
        129,
        255,
        256,
        257,
    ]
    for dtype in ["float32", "float16", "bfloat16"]:
        for c in channels:
            for kind, ranges in [
                ("ties", "((1, 1), (0, 0), (-2, 2, 1, -1))"),
                ("neginf", "((-inf, -inf), (0, 0), (1, 1))"),
            ]:
                rows.append(
                    make_case(
                        f"general_{dtype}_c{c}_{kind}",
                        dtype,
                        2,
                        9,
                        11,
                        c,
                        3,
                        3,
                        2,
                        2,
                        pads=(2, 0, 1, 2),
                        ceil=True,
                        ranges=ranges,
                    )
                )
        for kh, kw in [
            (1, 127),
            (1, 128),
            (1, 129),
            (11, 11),
            (8, 16),
            (13, 13),
            (255, 1),
        ]:
            for c in [3, 65, 129]:
                rows.append(
                    make_case(
                        f"general_{dtype}_k{kh}x{kw}_c{c}",
                        dtype,
                        1,
                        max(kh + 2, 7),
                        max(kw + 2, 9),
                        c,
                        kh,
                        kw,
                        3,
                        3,
                        mode="SAME",
                    )
                )
        for c in [3, 65, 129]:
            for mode in ["CALCULATED", "VALID"]:
                rows.append(
                    make_case(
                        f"general_{dtype}_ceil_partial_c{c}_{mode}",
                        dtype,
                        1,
                        4,
                        4,
                        c,
                        3,
                        3,
                        2,
                        2,
                        mode=mode,
                        ceil=True,
                        ranges="((-1, -1), (0, 0), (1, 1))",
                    )
                )
        # Cross the overlap-batch fallback boundary (15*17=255, 16*16=256).
        for kh, kw in [(15, 17), (16, 16), (17, 17)]:
            rows.append(
                make_case(
                    f"general_{dtype}_overlap{kh}x{kw}",
                    dtype,
                    1,
                    19,
                    21,
                    7,
                    kh,
                    kw,
                    1,
                    1,
                    mode="SAME",
                )
            )
    rng = random.Random(seed)
    for i in range(144):
        dtype = ["float32", "float16", "bfloat16"][i % 3]
        h, w = rng.randint(3, 65), rng.randint(3, 71)
        kh, kw = rng.randint(1, min(h, 17)), rng.randint(1, min(w, 19))
        sh, sw = rng.randint(1, 7), rng.randint(1, 7)
        pads = (
            rng.randrange(kh),
            rng.randrange(kh),
            rng.randrange(kw),
            rng.randrange(kw),
        )
        special = (i // 3) % 12
        ranges = None
        if special == 0:
            ranges = "((-4, 4, nan), (0, 0), (-2, 2, nan))"
        elif special == 1:
            ranges = "((-4, 4, inf, -inf), (0, 0), (-2, 2, inf, -inf))"
        elif special == 2:
            ranges = "((-0.0, 0.0, -0.0, 0.0), (0, 0), (1, 1))"
        rows.append(
            make_case(
                f"general_random_{seed}_{i:03d}",
                dtype,
                rng.choice([1, 2, 5]),
                h,
                w,
                rng.choice(channels),
                kh,
                kw,
                sh,
                sw,
                mode=rng.choice(["CALCULATED", "SAME", "VALID"]),
                pads=pads,
                ceil=bool(i % 2),
                layout="NCHW" if i % 9 == 0 else "NHWC",
                ranges=ranges,
            )
        )
    for dtype in ["int8", "uint8", "int16", "uint16", "int32", "int64"]:
        rows.append(
            make_case(
                f"general_{dtype}_fallback",
                dtype,
                2,
                13,
                17,
                7,
                3,
                5,
                2,
                3,
                mode="SAME",
                ranges="((-7, 7, 0, 1), (0, 0), (0, 3, 1))"
                if not dtype.startswith("uint")
                else "((0, 7, 0, 1), (0, 0), (0, 3, 1))",
            )
        )
    return [row for row in rows if row is not None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name(
            "ttk_kernel_max_pool_v3_grad_generalization.csv"
        ),
    )
    args = parser.parse_args()
    cases = generate(args.seed)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    print(f"Generated {len(cases)} cases: {args.output}")
