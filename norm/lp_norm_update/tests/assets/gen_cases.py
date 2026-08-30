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
"""Generate the curated Ascend950 kernel ST cases for legacy LpNormUpdate."""

import itertools
import sys

HEADER = (
    "testcase_name,op_name,input_shapes,input_dtypes,input_formats,"
    "output_shapes,output_dtypes,output_formats,attributes,"
    "input_data_ranges,precision_tolerances,absolute_precision"
)
OP = "lp_norm_update"
P_POS_INF = 2147483647
P_NEG_INF = -2147483648

TOL = {
    "float32": "(0.0009765625, 0.0000152587890625)",
    "float16": "(0.001953125, 0.001953125)",
    "bfloat16": "(0.015625, 0.015625)",
}
TAG = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}
DTYPES = tuple(TAG)

P_BRANCHES = (
    ("p0", 0),
    ("p1", 1),
    ("p2", 2),
    ("p3", 3),
    ("p4", 4),
    ("pinf", P_POS_INF),
    ("pninf", P_NEG_INF),
    ("p_after_i32", 2147483648),
    ("p_i64max", 9223372036854775807),
)

SHAPES = (
    (1,),
    (65,),
    (7, 9),
    (32, 65),
    (2, 3, 4),
    (2, 2, 2, 2, 2, 2, 2, 2),
    (1024, 1024),
)


def fmt_shape(shape):
    return (
        "(" + ", ".join(str(d) for d in shape) + ("," if len(shape) == 1 else "") + ")"
    )


def data_range(p):
    if p >= 64 and p not in (P_POS_INF,):
        return "(0, 1, 0, 1)"
    return "(0, 100, 0, 1)"


def row(name, shape, dtype, p, epsilon, rng=None, omit=()):
    shape_text = fmt_shape(shape)
    attr_values = (("p", "%d" % p), ("epsilon", repr(epsilon)))
    attrs = (
        "{"
        + ", ".join("'%s': %s" % item for item in attr_values if item[0] not in omit)
        + "}"
    )
    return ",".join(
        [
            name,
            OP,
            '"(%s,)"' % shape_text,
            "\"('%s',)\"" % dtype,
            "\"('ND',)\"",
            '"(%s,)"' % shape_text,
            "\"('%s',)\"" % dtype,
            "\"('ND',)\"",
            '"%s"' % attrs,
            '"(%s,)"' % (rng or data_range(p)),
            '"(%s,)"' % TOL[dtype],
            "0",
        ]
    )


def gen_st():
    rows = []
    index = 0
    # 每个 p 分支 × 每个 dtype，轮转 rank、对齐、尾块与大 shape。
    for (tag, p), dtype in itertools.product(P_BRANCHES, DTYPES):
        for repeat in range(2):
            shape = SHAPES[index % len(SHAPES)]
            epsilon = (0.0, 1.0e-12, 1.0e-7, 1.0e-6)[index % 4]
            rows.append(
                row("%s_%s_%02d" % (tag, TAG[dtype], repeat), shape, dtype, p, epsilon)
            )
            index += 1

    # 空 Tensor 对全部 dtype 均为空进空出。除 1D、首/中/尾轴和多零轴外，
    # 逐一覆盖 rank-8 的每个轴，防止 shape 乘积或轴位置相关回归。
    empty_shapes = [
        (0,),
        (0, 4, 8),
        (4, 0, 8),
        (4, 8, 0),
        (0, 0),
        (0, 4, 0),
    ]
    for axis in range(8):
        empty_shapes.append(tuple(0 if dim == axis else 2 for dim in range(8)))
    for dtype in DTYPES:
        for case_index, shape in enumerate(empty_shapes):
            rows.append(
                row(
                    "empty_%02d_%s" % (case_index, TAG[dtype]),
                    shape,
                    dtype,
                    2,
                    1.0e-12,
                    rng="(0, 1)",
                )
            )

    # epsilon 的 dtype 差异：FP16 小非零值提升到 1e-7，FP32/BF16 保留原值。
    for dtype in DTYPES:
        rows.append(
            row("epsilon_tiny_%s" % TAG[dtype], (8,), dtype, 1, 1.0e-12, rng="(0, 0)")
        )
        rows.append(
            row("epsilon_zero_%s" % TAG[dtype], (8,), dtype, 1, 0.0, rng="(0, 0)")
        )

    # 输入通常来自 Reduce 且非负；仍覆盖负值防止根路径产生 NaN。
    for dtype in DTYPES:
        rows.append(
            row(
                "negative_base_%s" % TAG[dtype],
                (7, 9),
                dtype,
                3,
                0.0,
                rng="(-100, 100, -1, 0)",
            )
        )
    return rows


def gen_defaults():
    """可选属性缺省专项：全部省略与逐属性省略均覆盖。"""
    cases = (
        ("default_all_f32", (7, 9), "float32", 2, 1e-12, ("p", "epsilon")),
        ("default_p_f16", (65,), "float16", 2, 1e-7, ("p",)),
        ("default_epsilon_bf16", (2, 3, 4), "bfloat16", 4, 1e-12, ("epsilon",)),
    )
    return [
        row(name, shape, dtype, p, epsilon, omit=omit)
        for name, shape, dtype, p, epsilon, omit in cases
    ]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "st"
    generator = {"st": gen_st, "defaults": gen_defaults}[mode]
    print(HEADER)
    for case in generator():
        print(case)
