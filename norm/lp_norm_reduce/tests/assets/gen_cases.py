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
"""LpNormReduce TTK 用例生成器。

用法:
    python3 gen_cases.py st   > ttk_kernel_lp_norm_reduce_st.csv     # 仓内 ST 子集
    python3 gen_cases.py p0_exact > ttk_kernel_lp_norm_reduce_p0_exact_st.csv  # 配合 --compare binary
    python3 gen_cases.py defaults > ttk_kernel_lp_norm_reduce_defaults_st.csv  # 可选属性缺省
    python3 gen_cases.py quota > ttk_kernel_lp_norm_reduce_quota_st.csv  # 覆盖配额增量
    python3 gen_cases.py large > ttk_kernel_lp_norm_reduce_large_st.csv  # 大 shape 增量
    python3 gen_cases.py full > lp_norm_reduce_systematic.csv        # 1080条系统组合主体
    python3 gen_cases.py formal > lp_norm_reduce_generalization.csv  # 冻结泛化池1143条
    python3 gen_cases.py dfx  > lp_norm_reduce_dfx.csv               # 异常输入
"""

import sys
import itertools
import math
import random

DEFAULT_RANDOM_SEED = 20260815
random.seed(DEFAULT_RANDOM_SEED)

HEADER = (
    "testcase_name,op_name,input_shapes,input_dtypes,input_formats,"
    "output_shapes,output_dtypes,output_formats,attributes,"
    "input_data_ranges,precision_tolerances,absolute_precision"
)

OP = "lp_norm_reduce"

P_POS_INF = 2147483647
P_NEG_INF = -2147483648

# 已提交的基础 ST/泛化集沿用原始字段，保证生成器可复现既有 CSV；这些
# 用例的实际比较器由执行命令或 golden.py 选择。新增 quota/large 集显式
# 使用下方 mixed tolerance 元数据，并以 --compare close 执行。
LEGACY_TOL = {
    "float32": "(0.0009765625, 0.0000152587890625)",
    "float16": "(0.001953125, 0.001953125)",
    "bfloat16": "(0.015625, 0.015625)",
}
RTOL = {
    "float32": 0.0009765625,
    "float16": 0.001953125,
    "bfloat16": 0.015625,
}
ATOL = {
    "float32": 0.0000152587890625,
    "float16": 0.001953125,
    "bfloat16": 0.015625,
}
# TTK 的 precision_tolerances 二元组是 (rtol, ptol)，其中 ptol 是允许
# 不满足逐元素混合容差的比例；required_matched_ratio=0.99 对应 ptol=0.01。
PTOL = 0.01
TAG = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}

# TemplateNum 与 p 的映射, 名字直接进用例名, 便于按 tilingKey 分组统计
P_TEMPLATES = [
    ("tpl0_p0", 0),
    ("tpl1_p1", 1),
    ("tpl2_p2", 2),
    ("tpl3_p3", 3),
    ("tpl4_pninf", P_NEG_INF),
    ("tpl5_pinf", P_POS_INF),
    ("tpl6_p4", 4),
    ("tpl6_p5", 5),
    ("tpl6_p_after_i32", 2147483648),
    ("tpl6_p_i64max", 9223372036854775807),
]


def norm_axes(rank, axes):
    if not axes:
        return list(range(rank))
    out = []
    for a in axes:
        a = a + rank if a < 0 else a
        if a not in out:
            out.append(a)
    return out


def out_shape(shape, axes, keepdim):
    dims = norm_axes(len(shape), axes)
    if keepdim:
        return tuple(1 if i in dims else d for i, d in enumerate(shape))
    res = tuple(d for i, d in enumerate(shape) if i not in dims)
    # rank-0 标量在 CSV 里用 (1,) 表达(TTK 不接受空 shape 字面量)
    return res if res else (1,)


def fmt_shape(s):
    return "(" + ", ".join(str(d) for d in s) + ("," if len(s) == 1 else "") + ")"


def data_range(p, with_zero=True):
    """取值区间 + 必现值。

    第 3 个及以后的元素是"必现值"，TTK 保证它们出现在随机数据里。
    这里对除 -inf 哨兵外的所有 p 都钉上 0：
      - p=0 的"非零元素计数"只有见到真零才被真正验证（均匀随机浮点命中 0 的概率约为 0）；
      - p>=4 走 SIMT 整数快速幂，pow(0, p) 这个边界同样需要被喂到。
    p=-inf 不钉 0：一旦有 0，min(|x|) 恒为 0，用例会退化成平凡值。
    p 越大越容易溢出，因此同步收窄区间。
    """
    if p == P_NEG_INF:
        return "(-100, 100)"
    zero = ", 0" if with_zero else ""
    if p == P_POS_INF or p in (0, 1):
        return "(-100, 100%s)" % zero
    if p == 2:
        return "(-50, 50%s)" % zero
    if p == 3:
        return "(-10, 10%s)" % zero
    if p >= 64:
        # 大整数阶避免无意义的随机上溢，同时钉住 0/±1 验证整数分支。
        return "(-1, 1, 0, 1, -1)"
    return "(-2, 2%s)" % zero


def row(
    name,
    shape,
    dtype,
    axes,
    keepdim,
    p,
    epsilon=1e-12,
    rng=None,
    omit=(),
    range_class=None,
    mixed_tolerance=False,
):
    osh = out_shape(shape, axes, keepdim)
    attr_values = (
        ("p", "%d" % p),
        ("axes", "%s" % list(axes)),
        ("keepdim", "%s" % bool(keepdim)),
        ("epsilon", repr(epsilon)),
    )
    attrs = (
        "{"
        + ", ".join("'%s': %s" % item for item in attr_values if item[0] not in omit)
        + "}"
    )
    range_expr = "(%s,)" % (rng if rng is not None else data_range(p))
    if range_class is not None:
        # Python's expression parser ignores the trailing comment, while the
        # quota auditor can recover the semantic range class from the same cell.
        range_expr += " # %s" % range_class
    precision_tolerance = (
        "((%s, %s),)" % (RTOL[dtype], PTOL)
        if mixed_tolerance
        else "(%s,)" % LEGACY_TOL[dtype]
    )
    absolute_precision = repr(ATOL[dtype]) if mixed_tolerance else "0"
    return ",".join(
        [
            name,
            OP,
            '"(%s,)"' % fmt_shape(shape),
            "\"('%s',)\"" % dtype,
            "\"('ND',)\"",
            '"(%s,)"' % fmt_shape(osh),
            "\"('%s',)\"" % dtype,
            "\"('ND',)\"",
            '"%s"' % attrs,
            '"%s"' % range_expr,
            '"%s"' % precision_tolerance,
            absolute_precision,
        ]
    )


# (shape, axes) 组合: 覆盖 A/AR/ARA/ARAR/GROUP 各归约 pattern 与尾块对齐
SHAPE_AXES = [
    ((1000,), []),  # 1D 全轴
    ((1023,), []),  # 1D 非对齐尾块
    ((32, 64), [1]),  # AR 对齐
    ((32, 65), [1]),  # AR 非对齐尾块
    ((33, 127), [1]),  # AR 双非对齐
    ((1024, 32), [0]),  # RA
    ((2, 262144), [1]),  # AR GROUP: 输出少、归约维大
    ((1, 1048576), [1]),  # 单核 + 超大归约维
    ((8, 64, 8), [1]),  # ARA
    ((8, 64, 8), [0, 2]),  # RAR
    ((4, 32, 4, 32), [1, 3]),  # ARAR
    ((4, 32, 4, 32), []),  # 全轴
    ((2, 3, 4, 5, 6), [2]),  # 5D 中间轴
    ((2, 3, 4, 5, 6), [-1]),  # 负轴
    ((2, 3, 4, 5, 6), [1, 1, -4]),  # 重复轴(去重后等价于 [1])
    ((2, 2, 2, 2, 2, 2, 2, 2), []),  # 8D 全轴
    ((16, 1, 128), [1]),  # 归约轴长度为 1
    ((7, 9), [0]),  # 小 shape 奇数
]

DTYPES = ["float32", "float16", "bfloat16"]


def gen_st():
    rows = []
    idx = 0
    # ST 子集: 每个 p 分支 × 每个 dtype × 轮转 shape/axes/keepdim
    for (tname, p), dtype in itertools.product(P_TEMPLATES, DTYPES):
        for k in range(3):
            shape, axes = SHAPE_AXES[idx % len(SHAPE_AXES)]
            keepdim = idx % 2 == 1
            rows.append(
                row(
                    "%s_%s_%03d" % (tname, TAG[dtype], k),
                    shape,
                    dtype,
                    axes,
                    keepdim,
                    p,
                    rng=data_range(p, with_zero=True),
                )
            )
            idx += 1
    # 空 Tensor：覆盖 1D、首/中/尾轴、多个零轴，以及 rank-8 每个轴单独为 0。
    # 有限 p 的空归约域返回 0；零维留在非归约轴时输出本身为空。
    empty_cases = [
        ("rank1_all", (0,), [], False),
        ("axis0_reduced", (0, 4), [0], True),
        ("axis0_nonreduced", (0, 4), [1], False),
        ("axis1_reduced", (4, 0), [1], False),
        ("axis1_nonreduced", (4, 0), [0], False),
        ("axis_mid_reduced", (2, 0, 3), [1], False),
        ("axis_mid_nonreduced", (2, 0, 3), [0, 2], False),
        ("multi_all_reduced", (0, 0), [], False),
        ("multi_mixed", (0, 0, 4), [1], False),
    ]
    for axis in range(8):
        shape = tuple(0 if dim == axis else 2 for dim in range(8))
        empty_cases.append(("rank8_axis%d_reduced" % axis, shape, [axis], False))

    finite_empty_p = (0, 1, 2, 4)
    for dtype in DTYPES:
        for case_index, (case_name, shape, axes, keepdim) in enumerate(empty_cases):
            rows.append(
                row(
                    "empty_%s_%s" % (case_name, TAG[dtype]),
                    shape,
                    dtype,
                    axes,
                    keepdim,
                    finite_empty_p[case_index % len(finite_empty_p)],
                    rng="(-1, 1)",
                )
            )

    # ±inf 的归约域非空、仅非归约轴为 0 时应接受并直接产生空输出。
    for dtype in DTYPES:
        for name, p in (("pinf", P_POS_INF), ("pninf", P_NEG_INF)):
            rows.append(
                row(
                    "empty_nonreduced_%s_%s" % (name, TAG[dtype]),
                    (0, 4),
                    dtype,
                    [1],
                    False,
                    p,
                    rng="(-1, 1)",
                )
            )
    # epsilon 在 Reduce 中是 ABI 保留 no-op；用非默认且为负的值防止误参与计算。
    rows.append(
        row(
            "epsilon_noop_f32",
            (7, 9),
            "float32",
            [1],
            False,
            2,
            epsilon=-3.25,
            rng="(-1, 1)",
        )
    )
    return rows


def gen_p0_exact():
    """仓内 ST 的 12 个非空 p=0 点；执行时必须显式指定 --compare binary。"""
    rows = []
    idx = 0
    for dtype in DTYPES:
        for k in range(3):
            shape, axes = SHAPE_AXES[idx]
            rows.append(
                row(
                    "p0_exact_%s_%03d" % (TAG[dtype], k),
                    shape,
                    dtype,
                    axes,
                    idx % 2 == 1,
                    0,
                    rng=data_range(0, with_zero=True),
                )
            )
            idx += 1
    # 三种输入都会先升为FP32；65个元素对应260B，覆盖p=0非整块尾部路径。
    for dtype in DTYPES:
        rows.append(
            row(
                "p0_tail_260b_%s" % TAG[dtype],
                (65,),
                dtype,
                [],
                False,
                0,
                rng=data_range(0, with_zero=True),
            )
        )
    return rows


def gen_defaults():
    """可选属性缺省专项：既测全部省略，也逐属性与非默认同伴组合。"""
    cases = (
        (
            "default_all_f16",
            (2, 3, 4),
            "float16",
            [],
            False,
            2,
            1e-12,
            ("p", "axes", "keepdim", "epsilon"),
        ),
        ("default_p_f16", (33, 65), "float16", [1], False, 2, 1e-7, ("p",)),
        ("default_axes_bf16", (2, 3, 4), "bfloat16", [], False, 3, 1e-12, ("axes",)),
        (
            "default_keepdim_f32",
            (32, 65),
            "float32",
            [1],
            False,
            1,
            1e-12,
            ("keepdim",),
        ),
        (
            "default_epsilon_f16",
            (8, 64, 8),
            "float16",
            [1],
            True,
            4,
            1e-12,
            ("epsilon",),
        ),
    )
    return [
        row(name, shape, dtype, axes, keepdim, p, epsilon, omit=omit)
        for name, shape, dtype, axes, keepdim, p, epsilon, omit in cases
    ]


def gen_quota():
    """R7/两两交互增量集；旧泛化用例保持不变，仅追加这些定向格。"""
    cases = (
        (
            "quota_core_exact_r1_aligned",
            (64,),
            "float32",
            [],
            False,
            2,
            "(0, 100, 0)",
            "positive",
            ("p",),
        ),
        (
            "quota_core_exact_r1_tail",
            (65,),
            "float16",
            [],
            True,
            1,
            "(-100, 0, -1)",
            "negative",
            ("axes",),
        ),
        (
            "quota_core_exact_r1_sym",
            (96,),
            "bfloat16",
            [],
            False,
            2,
            "(-1, 1, 0)",
            "symmetric",
            ("keepdim",),
        ),
        (
            "quota_core_exact_r1_bound",
            (127,),
            "float32",
            [],
            False,
            0,
            "(-3.4e38, 3.4e38, -3.4e38, 3.4e38)",
            "near_bound",
            ("epsilon",),
        ),
        (
            "quota_core_exact_single_col",
            (64, 1),
            "float16",
            [0],
            False,
            0,
            "(-65504, 65504, -65504, 65504)",
            "near_bound",
            (),
        ),
        (
            "quota_core_exact_single_row",
            (1, 64),
            "bfloat16",
            [1],
            True,
            1,
            "(0, 10, 1)",
            "positive",
            (),
        ),
        (
            "quota_core_exact_r3_tiny",
            (4, 4, 4),
            "float32",
            [1],
            False,
            2,
            "(-2, 2, 0)",
            "symmetric",
            ("p",),
        ),
        (
            "quota_core_exact_r4_tiny",
            (2, 2, 4, 4),
            "float16",
            [],
            True,
            4,
            "(-2, 0, -1)",
            "negative",
            ("axes",),
        ),
        (
            "quota_core_exact_r5_tiny",
            (2, 2, 2, 2, 4),
            "bfloat16",
            [-1],
            False,
            P_POS_INF,
            "(0, 2, 1)",
            "positive",
            ("keepdim",),
        ),
        (
            "quota_core_exact_r8_tiny",
            (2, 2, 2, 2, 2, 2, 1, 1),
            "float32",
            [],
            True,
            P_NEG_INF,
            "(-1, 1)",
            "symmetric",
            ("epsilon",),
        ),
        (
            "quota_chunk_tail_r1",
            (71280,),
            "float16",
            [],
            False,
            1,
            "(-10, 10, 0)",
            "symmetric",
            (),
        ),
        (
            "quota_chunk_tail_r2_align",
            (2190, 32),
            "bfloat16",
            [1],
            True,
            2,
            "(0, 2, 1)",
            "positive",
            (),
        ),
        (
            "quota_chunk_tail_r3_align",
            (73, 30, 32),
            "float32",
            [1],
            False,
            2,
            "(-2, 0, -1)",
            "negative",
            ("p",),
        ),
        (
            "quota_chunk_tail_r4_align",
            (5, 6, 73, 32),
            "float16",
            [],
            True,
            4,
            "(-2, 2, 0)",
            "symmetric",
            ("axes",),
        ),
        (
            "quota_chunk_tail_r5_small",
            (8, 9, 10, 11, 9),
            "bfloat16",
            [1, 3],
            False,
            5,
            "(0, 1, 0)",
            "positive",
            ("keepdim",),
        ),
        (
            "quota_chunk_tail_r8_small",
            (2, 2, 2, 2, 3, 5, 73, 4),
            "float32",
            [0, 2, 4, 6],
            True,
            0,
            "(-3.4e38, 3.4e38, -3.4e38, 3.4e38)",
            "near_bound",
            ("epsilon",),
        ),
        (
            "quota_chunk_exact_r2_align",
            (1984, 32),
            "float32",
            [1],
            False,
            P_POS_INF,
            "(-100, 100)",
            "symmetric",
            (),
        ),
        (
            "quota_chunk_exact_r3_align",
            (31, 64, 32),
            "float16",
            [1],
            True,
            1,
            "(-100, 0, -1)",
            "negative",
            (),
        ),
        (
            "quota_chunk_exact_r5_small",
            (8, 8, 8, 4, 31),
            "bfloat16",
            [0, 2, 4],
            False,
            2,
            "(0, 10, 1)",
            "positive",
            ("p",),
        ),
        (
            "quota_chunk_exact_r8_small",
            (2, 2, 2, 2, 2, 4, 16, 31),
            "float32",
            [],
            True,
            3,
            "(-1, 1, 0)",
            "symmetric",
            ("axes",),
        ),
        (
            "quota_chunk_far_r4_tail",
            (32, 32, 32, 16),
            "float16",
            [1, 3],
            False,
            4,
            "(-2, 0, -1)",
            "negative",
            ("keepdim",),
        ),
        (
            "quota_chunk_far_r4_align",
            (32, 32, 16, 32),
            "bfloat16",
            [0, 2],
            True,
            5,
            "(0, 2, 1)",
            "positive",
            ("epsilon",),
        ),
        (
            "quota_chunk_far_r5_small",
            (8, 8, 8, 8, 128),
            "float32",
            [1, 3],
            False,
            0,
            "(-3.4e38, 3.4e38, -3.4e38, 3.4e38)",
            "near_bound",
            (),
        ),
        (
            "quota_chunk_far_r8_small",
            (4, 4, 4, 4, 4, 4, 4, 32),
            "float16",
            [0, 2, 4, 6],
            True,
            1,
            "(-10, 10, 0)",
            "symmetric",
            (),
        ),
        (
            "quota_chunk_far_single_col",
            (524288, 1),
            "bfloat16",
            [0],
            False,
            2,
            "(-2, 2, 0)",
            "symmetric",
            (),
        ),
        (
            "quota_chunk_far_single_row",
            (1, 524288),
            "float32",
            [1],
            True,
            2,
            # Keep this large-reduction case in the pure-negative class while
            # bounding the aggregate magnitude.  With (-2, 0), one FP32 ULP
            # at the ~7e5 output is already 0.0625, larger than the community
            # precision standard's fixed 0.01 max-absolute-error ceiling.
            "(-0.2, 0, -0.1)",
            "negative",
            ("p",),
        ),
        (
            "quota_chunk_far_extreme",
            (2, 524288),
            "float16",
            [],
            False,
            P_POS_INF,
            "(0, 65504, 65504)",
            "near_bound",
            ("axes",),
        ),
        (
            "quota_rank6_f32",
            (2, 3, 4, 5, 2, 3),
            "float32",
            [1, 3, 5],
            False,
            0,
            "(-3.4e38, 3.4e38, 0)",
            "near_bound",
            (),
        ),
        (
            "quota_rank6_f16",
            (3, 2, 5, 2, 4, 3),
            "float16",
            [-1],
            True,
            3,
            "(-2, 0, -1)",
            "negative",
            (),
        ),
        (
            "quota_rank6_bf16",
            (2, 5, 3, 4, 2, 3),
            "bfloat16",
            [],
            False,
            P_POS_INF,
            "(0, 2, 1)",
            "positive",
            (),
        ),
        (
            "quota_rank7_f32",
            (2, 3, 2, 5, 3, 2, 4),
            "float32",
            [0, 2, 4, 6],
            True,
            4,
            "(-2, 2, 0)",
            "symmetric",
            (),
        ),
        (
            "quota_rank7_f16",
            (3, 2, 4, 2, 5, 3, 2),
            "float16",
            [1, 5],
            False,
            1,
            "(-100, 0, -1)",
            "negative",
            (),
        ),
        (
            "quota_rank7_bf16",
            (2, 4, 3, 2, 5, 2, 3),
            "bfloat16",
            [-2, 2],
            True,
            P_NEG_INF,
            "(0.25, 2, 1)",
            "positive",
            (),
        ),
    )
    return [
        row(
            name,
            shape,
            dtype,
            axes,
            keepdim,
            p,
            rng=rng,
            omit=omit,
            range_class=range_class,
            mixed_tolerance=True,
        )
        for name, shape, dtype, axes, keepdim, p, rng, range_class, omit in cases
    ]


def gen_large():
    """第二轮大 shape：少量非空大张量 + 零元素的 32 位边界元数据。"""
    cases = (
        (
            "large_mag_huge_r1",
            (16777217,),
            "bfloat16",
            [],
            False,
            P_POS_INF,
            "(-3.38e38, 3.38e38, -3.38e38, 3.38e38)",
            "near_bound",
        ),
        (
            "large_numel_2d_tail_f16",
            (4096, 16385),
            "float16",
            [1],
            False,
            1,
            "(-1, 1, 0)",
            "symmetric",
        ),
        (
            "large_empty_axis_gt_i32",
            (0, 2147483649),
            "float32",
            [1],
            False,
            2,
            "(-1, 1)",
            "symmetric",
        ),
        (
            "large_empty_axis_gt_u32",
            (0, 4294967297),
            "float16",
            [1],
            False,
            4,
            "(-1, 1)",
            "symmetric",
        ),
    )
    return [
        row(
            name,
            shape,
            dtype,
            axes,
            keepdim,
            p,
            rng=rng,
            range_class=range_class,
            mixed_tolerance=True,
        )
        for name, shape, dtype, axes, keepdim, p, rng, range_class in cases
    ]


def gen_full(seed=DEFAULT_RANDOM_SEED, target=None):
    """生成系统组合主体；target 大于系统组合数时再补固定 seed 随机例。"""
    rnd = random.Random(seed)
    rows = []
    n = 0
    # 1) 系统覆盖: p 分支 × dtype × 全部 shape/axes × keepdim
    for (tname, p), dtype in itertools.product(P_TEMPLATES, DTYPES):
        for shape, axes in SHAPE_AXES:
            for keepdim in (False, True):
                rows.append(
                    row(
                        "sys_%s_%s_%04d" % (tname, TAG[dtype], n),
                        shape,
                        dtype,
                        axes,
                        keepdim,
                        p,
                    )
                )
                n += 1
    if target is None:
        target = len(rows)
    # 2) 随机主体: 随机 rank/维度/轴子集, seed 固定可复现
    while len(rows) < target:
        rank = rnd.randint(1, 6)
        shape = tuple(
            rnd.choice([1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256])
            for _ in range(rank)
        )
        if math.prod(shape) > 4 * 1024 * 1024:
            continue
        k = rnd.randint(0, rank)
        axes = sorted(rnd.sample(range(rank), k)) if k else []
        if axes and rnd.random() < 0.3:
            axes = [a - rank for a in axes]  # 负轴形式
        tname, p = rnd.choice(P_TEMPLATES)
        dtype = rnd.choice(DTYPES)
        keepdim = rnd.random() < 0.5
        rows.append(
            row(
                "rnd_%s_%s_%04d" % (tname, TAG[dtype], n),
                shape,
                dtype,
                axes,
                keepdim,
                p,
            )
        )
        n += 1
    return rows


def gen_formal():
    """重建正式冻结的1143条泛化池：系统主体 + 空Tensor/epsilon + 缺省属性。"""
    curated = [
        text
        for text in gen_st()
        if text.startswith("empty_") or text.startswith("epsilon_noop_")
    ]
    return gen_full() + curated + gen_defaults()


def gen_dfx():
    """异常/边界输入: 空 Tensor 全形态 + axes 越界。判据是清洁拒收或空进空出。"""
    rows = []
    n = 0
    empty_shapes = [
        ((0,), []),
        ((0, 4), [0]),
        ((0, 4), [1]),
        ((4, 0), [1]),
        ((4, 0), [0]),
        ((0, 0), []),
        ((2, 0, 3), [1]),
        ((2, 0, 3), [0, 2]),
        ((0, 0, 4), [1]),
    ]
    for (shape, axes), dtype in itertools.product(empty_shapes, DTYPES):
        for tname, p in [
            ("tpl0_p0", 0),
            ("tpl1_p1", 1),
            ("tpl2_p2", 2),
            ("tpl6_p4", 4),
        ]:
            rows.append(
                row(
                    "dfx_empty_%s_%s_%04d" % (tname, TAG[dtype], n),
                    shape,
                    dtype,
                    axes,
                    False,
                    p,
                )
            )
            n += 1
    # p = ±inf + 空归约域：契约要求 host 清洁拒收。
    for shape, axes in [((0,), []), ((0, 4), [0]), ((4, 0), [1]), ((0, 0), [])]:
        for tname, p in [("tpl5_pinf", P_POS_INF), ("tpl4_pninf", P_NEG_INF)]:
            rows.append(
                row(
                    "dfx_empty_%s_f32_%04d" % (tname, n),
                    shape,
                    "float32",
                    axes,
                    False,
                    p,
                )
            )
            n += 1
    # ±inf + 仅非归约轴为 0：归约域非空，必须接受为空输出。
    for shape, axes in [((0, 4), [1]), ((4, 0), [0]), ((2, 0, 3), [0, 2])]:
        for tname, p in [
            ("tpl5_pinf_nonreduced", P_POS_INF),
            ("tpl4_pninf_nonreduced", P_NEG_INF),
        ]:
            rows.append(
                row(
                    "dfx_empty_%s_f32_%04d" % (tname, n),
                    shape,
                    "float32",
                    axes,
                    False,
                    p,
                )
            )
            n += 1
    # 除 INT32_MIN sentinel 外的有限负 p 均须拒收。
    for p in (-1, -2, -2147483647, -9223372036854775808):
        rows.append(
            row("dfx_finite_negative_p_f32_%04d" % n, (8, 16), "float32", [1], False, p)
        )
        n += 1
    # axes 越界: 期望 tiling 清洁拒收
    for shape, axes in [((8, 16), [2]), ((8, 16), [-3]), ((4,), [1])]:
        rows.append(row("dfx_axes_oob_f32_%04d" % n, shape, "float32", axes, False, 2))
        n += 1
    return rows


def gen_special():
    """特殊值用例：精确 0、±inf、NaN、-0.0。

    走 TTK 的"必现值"机制：input_data_ranges 第 3 个及以后的元素会被保证出现在
    随机数据里，无需在 golden 侧改输入生成。
    - 精确 0：p=0 的非零计数语义唯一能被真正验到的场景，也覆盖 pow(0, p) 边界；
    - ±0.0：验 -0.0 不计入非零个数；
    - ±inf / NaN：验 IEEE 传播口径。
    """
    rows = []
    n = 0
    shapes = [
        ((1024,), []),
        ((32, 64), [1]),
        ((8, 16, 32), [1]),
        ((4, 8, 16, 32), [1, 3]),
    ]

    # 一、精确 0 与 -0.0：覆盖全部 p 分支
    for (shape, axes), dtype in itertools.product(shapes, DTYPES):
        for keepdim in (False, True):
            for tname, p in P_TEMPLATES:
                lo, hi = (
                    ("-2", "2")
                    if p not in (0, 1, P_POS_INF, P_NEG_INF) and p > 3
                    else ("-100", "100")
                )
                rng = "(%s, %s, 0, -0.0)" % (lo, hi)
                rows.append(
                    row(
                        "zeros_%s_%s_%04d" % (tname, TAG[dtype], n),
                        shape,
                        dtype,
                        axes,
                        keepdim,
                        p,
                        rng=rng,
                    )
                )
                n += 1

    # 二、±inf 与 NaN：1e400 在字面量求值下即为 inf
    for (shape, axes), dtype in itertools.product(shapes, DTYPES):
        for tname, p in [
            ("tpl0_p0", 0),
            ("tpl1_p1", 1),
            ("tpl2_p2", 2),
            ("tpl5_pinf", P_POS_INF),
            ("tpl4_pninf", P_NEG_INF),
        ]:
            rng = "(-100, 100, 1e400, -1e400, nan)"
            rows.append(
                row(
                    "infnan_%s_%s_%04d" % (tname, TAG[dtype], n),
                    shape,
                    dtype,
                    axes,
                    False,
                    p,
                    rng=rng,
                )
            )
            n += 1
    return rows


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "st"
    gen = {
        "st": gen_st,
        "p0_exact": gen_p0_exact,
        "defaults": gen_defaults,
        "quota": gen_quota,
        "large": gen_large,
        "full": gen_full,
        "formal": gen_formal,
        "dfx": gen_dfx,
        "special": gen_special,
    }[mode]
    print(HEADER)
    for r in gen():
        print(r)
