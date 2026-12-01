#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""foreach_add_list geir 通路 CSV 生成（L0/L1，TTK geir 14 列格式）。

表达约定对齐 ops-test-kit examples/case_store/geir/cases.csv 的 foreach 样例：
- TensorList 嵌套：input_shapes=((s0),(s1),...,alpha_shape)——x1/x2 为成员 shape 元组列表，alpha 为普通 tensor shape
- input_dtypes/input_formats：TensorList 参数为元组（(dtype,)×N 或单值元组展开），alpha 为普通字符串
- input_data_ranges：TensorList 为每成员 range 元组列表，alpha 为单 range；第三元必现值语义（退化段定值）
- dyn_input_shapes：TensorList 逐成员（-1 未知维度 / -2 未知 Rank / 具体值=编译期固定），alpha 单元组
"""

import csv
import os

OUT_DIR = "/mnt/workspace/cann/ops-nn/foreach/foreach_add_list/tests/st/testcases"
HEADERS = [
    "testcase_name",
    "op_name",
    "input_shapes",
    "input_dtypes",
    "input_formats",
    "output_shapes",
    "output_dtypes",
    "output_formats",
    "attributes",
    "input_data_ranges",
    "precision_tolerances",
    "absolute_precision",
    "dyn_input_shapes",
    "remark",
]

TOL = {
    "float16": "('0.001', '0.001')",
    "float32": "('0.001', '0.001')",
    "bfloat16": "('0.001', '0.001')",
}


def _fmt_nested(shapes):
    """TensorList 成员 shape 列表 -> ((s0),(s1),)"""
    return (
        "("
        + ",".join(
            ("(" + ",".join(str(d) for d in s) + ",)") if s else "()" for s in shapes
        )
        + ",)"
    )


def _fmt_shape(shape):
    """普通 tensor shape -> 标准元组字面量（(1,)/(1,1)/()）"""
    return str(tuple(shape))


def _fmt_tuple_list(dt_or_fmt, length):
    return "(" + ",".join([f"'{dt_or_fmt}'"] * length) + ",)"


def _fmt_ranges(ranges):
    """ranges: list of (lo,hi) -> ((lo,hi),(lo,hi),)"""
    return (
        "(" + ",".join("(" + str(lo) + "," + str(hi) + ",)" for lo, hi in ranges) + ",)"
    )


def _fmt_scalar_range(rng):
    return "(" + str(rng[0]) + "," + str(rng[1]) + ",)"


def _alpha_range(dtype, val=None):
    if val is not None:
        return f"({val},{val},)"
    if dtype.startswith("int") or dtype == "uint8":
        return "(-5,5,)"
    return "(-1,1,)"


def make_case(
    name,
    members,
    dtype,
    alpha_dtype,
    alpha_shape=(1,),
    alpha_val=None,
    dyn=None,
    ranges=None,
    alpha_range=None,
    tol=None,
    remark="",
):
    """members: x1 列表成员 shape 列表（x2 与 out 同 x1）。"""
    n = len(members)
    row = {h: "" for h in HEADERS}
    row["testcase_name"] = name
    row["op_name"] = "foreach_add_list"
    row["input_shapes"] = (
        f"{_fmt_nested(members)},{_fmt_nested(members)},{_fmt_shape(alpha_shape)}"
    )
    row["input_dtypes"] = (
        f"{_fmt_tuple_list(dtype, n) if False else _list_dt(dtype, n)},{_list_dt(dtype, n)},'{alpha_dtype}'"
    )
    row["input_formats"] = f"{_fmt_tuple_list('ND', n)},{_fmt_tuple_list('ND', n)},'ND'"
    row["output_shapes"] = _fmt_nested(members)
    row["output_dtypes"] = _list_dt(dtype, n)
    row["output_formats"] = _fmt_tuple_list("ND", n)
    if ranges is None:
        ranges = (
            [(0.01, 1.0)] * n
            if not (dtype.startswith("int") or dtype == "uint8")
            else [(0, 5)] * n
        )
    row["input_data_ranges"] = (
        f"{_fmt_ranges(ranges)},{_fmt_ranges(ranges)},{_alpha_range(alpha_dtype, alpha_val) if alpha_range is None else alpha_range}"
    )
    if tol:
        row["precision_tolerances"] = tol
    if dtype in ("int8", "int16", "int32", "uint8"):
        row["absolute_precision"] = "0"
    if dyn is not None:
        row["dyn_input_shapes"] = dyn
    row["remark"] = remark
    return row


def _list_dt(dtype, n):
    return "(" + ",".join([f"'{dtype}'"] * n) + ",)"


def dyn_all(members, alpha_dyn=(-1,)):
    """全 -1 未知维度（按成员 rank 展开或压缩为单值元组——TTK 接受每成员 (-1,) rank 未知维度形态）"""
    return _fmt_dyn(
        [
            (-1, -1) if len(m) == 2 else tuple([-1] * len(m)) if m else (-1,)
            for m in members
        ],
        [
            (-1, -1) if len(m) == 2 else tuple([-1] * len(m)) if m else (-1,)
            for m in members
        ],
        alpha_dyn,
    )


def _fmt_dyn(x1_dyn, x2_dyn, alpha_dyn):
    return f"{_fmt_nested(x1_dyn)},{_fmt_nested(x2_dyn)},{_fmt_shape(alpha_dyn)}"


rows_l0 = []
rows_l1 = []

# ============ L0：基础功能（dtype 全覆盖、列表长度 1/2/N、alpha 形态、空成员、rank 异构） ============
# 1. 基础链路 fp32（文档示例形态 (2,3)/(1,3)，alpha 定值 2.0）
rows_l0.append(
    make_case(
        "foreach_add_list_l0_f32_basic",
        [(2, 3), (1, 3)],
        "float32",
        "float32",
        alpha_val=2.0,
        ranges=[(0.01, 1), (0.01, 1)],
        remark="基础链路：fp32 双成员异构 shape（文档示例形态）+ alpha 标量张量经 input_data_ranges 定值 2.0",
    )
)
# 2. fp16（alpha=f16）
rows_l0.append(
    make_case(
        "foreach_add_list_l0_f16_alpha_f16",
        [(2, 3), (1, 3)],
        "float16",
        "float16",
        alpha_val=1.5,
        remark="dtype 覆盖：fp16 + alpha=float16（x1 同型）",
    )
)
# 3. fp16 x1 + float32 alpha（def.cpp 950 RegBase 特例）
rows_l0.append(
    make_case(
        "foreach_add_list_l0_f16_alpha_f32",
        [(4, 5), (3,)],
        "float16",
        "float32",
        alpha_val=0.5,
        remark="950 RegBase 特例：FLOAT16 x1 + FLOAT alpha（def.cpp 950 段配对）",
    )
)
# 4. bf16 + alpha f32
rows_l0.append(
    make_case(
        "foreach_add_list_l0_bf16",
        [(8, 16), (2, 4)],
        "bfloat16",
        "float32",
        alpha_val=1.0,
        remark="dtype 覆盖：bf16 + alpha=float32",
    )
)
# 5. int32
rows_l0.append(
    make_case(
        "foreach_add_list_l0_i32",
        [(3, 4), (2, 2)],
        "int32",
        "int32",
        alpha_val=2,
        ranges=[(-5, 5), (-5, 5)],
        remark="dtype 覆盖：int32（binary_equal 精确比对）",
    )
)
# 6. int16
rows_l0.append(
    make_case(
        "foreach_add_list_l0_i16",
        [(3, 4), (5,)],
        "int16",
        "int32",
        alpha_val=2,
        ranges=[(-100, 100), (-100, 100)],
        remark="dtype 覆盖：int16 + alpha=int32",
    )
)
# 7. int8
rows_l0.append(
    make_case(
        "foreach_add_list_l0_i8",
        [(8,), (3, 2)],
        "int8",
        "int32",
        alpha_val=2,
        ranges=[(-10, 10), (-10, 10)],
        remark="dtype 覆盖：int8 + alpha=int32（含负值域）",
    )
)
# 8. uint8
rows_l0.append(
    make_case(
        "foreach_add_list_l0_u8",
        [(8,), (3, 2)],
        "uint8",
        "int32",
        alpha_val=2,
        ranges=[(0, 255), (0, 255)],
        remark="dtype 覆盖：uint8 + alpha=int32（无符号值域）",
    )
)
# 9. 列表长度 1
rows_l0.append(
    make_case(
        "foreach_add_list_l0_len1",
        [(16,)],
        "float32",
        "float32",
        alpha_val=1.0,
        remark="TensorList 列表长度下界（单成员）",
    )
)
# 10. 列表长度 8
rows_l0.append(
    make_case(
        "foreach_add_list_l0_len8",
        [(2, 3), (4, 5), (1, 6), (3,), (7, 2), (5, 5), (9,), (2, 8)],
        "float32",
        "float32",
        alpha_val=1.0,
        remark="TensorList 列表长度 N=8（同 rank 异 shape 成员）",
    )
)
# 11. alpha 2 维单元素
rows_l0.append(
    make_case(
        "foreach_add_list_l0_alpha_2dim",
        [(2, 3), (1, 3)],
        "float32",
        "float32",
        alpha_shape=(1, 1),
        alpha_val=2.0,
        remark="alpha 形态：2 维单元素张量（元素个数=1）",
    )
)
# 12. 空 Tensor 成员（部分成员空）
rows_l0.append(
    make_case(
        "foreach_add_list_l0_empty_member",
        [(0, 3), (2, 3)],
        "float32",
        "float32",
        alpha_val=1.0,
        ranges=[(0.01, 1), (0.01, 1)],
        remark="空 Tensor：x1[0] 成员 shape 含 0 轴（x2/out 同步为空）",
    )
)
# 13. 0 维成员（rank 0，rank 异构）
rows_l0.append(
    make_case(
        "foreach_add_list_l0_rank0_member",
        [(), (2, 3)],
        "float32",
        "float32",
        alpha_val=1.0,
        ranges=[(0.5, 1.0), (0.01, 1)],
        remark="rank 异构：0 维标量 tensor 成员 + 2 维成员",
    )
)
# 14. rank 异构（2 维 + 3 维）
rows_l0.append(
    make_case(
        "foreach_add_list_l0_rank_mixed",
        [(2, 3), (1, 3, 4)],
        "float32",
        "float32",
        alpha_val=1.0,
        remark="rank 异构：列表内成员 rank 2/3 混合（geir 嵌套表达补充覆盖）",
    )
)

# ============ L1：泛化（动态 shape 全模式、GEIR 未知维度/Rank、值域边界、大列表） ============
M2 = [(2, 3), (1, 3)]
M4 = [(4, 5), (3, 2), (6,), (2, 7)]

# 15. 全 -1 未知维度
rows_l1.append(
    make_case(
        "foreach_add_list_l1_dyn_all_neg1",
        M2,
        "float32",
        "float32",
        dyn=dyn_all(M2),
        alpha_val=1.0,
        remark="GEIR 动态：全维度 -1 未知维度（双 TensorList 逐成员动态 + alpha 动态）",
    )
)
# 16. 尾维固定
rows_l1.append(
    make_case(
        "foreach_add_list_l1_dyn_tail_fixed",
        [(969, 7188), (7188,)],
        "float16",
        "float16",
        dyn=_fmt_dyn([(-1, 7188), (-1,)], [(-1, 7188), (-1,)], (1,)),
        remark="GEIR 动态：尾维编译期固定 7188、首维 -1（fp16）",
    )
)
# 17. [-2] 未知 Rank（全成员）
rows_l1.append(
    make_case(
        "foreach_add_list_l1_dyn_rank_unknown",
        [(16,), (24,), (8,)],
        "float32",
        "float32",
        dyn=_fmt_dyn([(-2,)] * 3, [(-2,)] * 3, (-1,)),
        remark="GEIR 动态：嵌套 dyn_input_shapes 逐成员 rank 未知 (-2)（DynamicRankSupportFlag）",
    )
)
# 18. 单输入已知维度 × -1（PARTIAL_DIM：x1 静态 × x2 动态）
rows_l1.append(
    make_case(
        "foreach_add_list_l1_dyn_partial_dim",
        M2,
        "float32",
        "float32",
        dyn=_fmt_dyn(list(M2), [(-1, -1), (-1,)], (1,)),
        remark="GEIR 混合：x1 正常 Shape × x2 -1 未知维度（alpha 静态）",
    )
)
# 19. 正常 Shape 输入 × [-2] 输入（MIXED_INPUT_RANK）
rows_l1.append(
    make_case(
        "foreach_add_list_l1_dyn_mixed_rank",
        M2,
        "float16",
        "float16",
        dyn=_fmt_dyn(list(M2), [(-2,), (-2,)], (1,)),
        remark="GEIR 混合：x1 正常 Shape × x2 [-2] 未知 Rank",
    )
)
# 20. -1 输入 × [-2] 输入（MIXED_DYNAMIC）
rows_l1.append(
    make_case(
        "foreach_add_list_l1_dyn_mixed_dynamic",
        M2,
        "float32",
        "float32",
        dyn=_fmt_dyn([(-1, -1), (-1,)], [(-2,), (-2,)], (1,)),
        remark="GEIR 混合：x1 -1 未知维度 × x2 [-2] 未知 Rank（alpha 正常 (1,)）",
    )
)
# 21. bf16 + 全 -1 动态
rows_l1.append(
    make_case(
        "foreach_add_list_l1_bf16_dyn",
        [(8, 128), (64,)],
        "bfloat16",
        "float32",
        dyn=dyn_all([(8, 128), (64,)]),
        alpha_val=1.0,
        remark="dtype × 动态交叉：bf16 + 全 -1 未知维度",
    )
)
# 22. int32 + [-2] 动态
rows_l1.append(
    make_case(
        "foreach_add_list_l1_i32_dyn",
        [(3, 4), (2,)],
        "int32",
        "int32",
        dyn=_fmt_dyn([(-2,), (-2,)], [(-2,), (-2,)], (1,)),
        ranges=[(-5, 5), (-5, 5)],
        remark="dtype × 动态交叉：int32 + [-2] 未知 Rank",
    )
)
# 23. inf/nan 值域
rows_l1.append(
    make_case(
        "foreach_add_list_l1_infnan",
        M2,
        "float32",
        "float32",
        ranges=[("nan", "nan"), ("inf", "inf")],
        alpha_range="(inf,inf,)",
        remark="数值边界：x1 成员 nan 值域、x2 成员 inf 值域、alpha=inf（input_data_ranges 退化段定值）",
    )
)
# 24. 正零/负零
rows_l1.append(
    make_case(
        "foreach_add_list_l1_signed_zero",
        M2,
        "float32",
        "float32",
        ranges=[(0.0, 0.0), (-0.0, -0.0)],
        alpha_val=0.0,
        remark="数值边界：正零 +0.0 / 负零 -0.0 混合值域 + alpha=0",
    )
)
# 25. 全零值域
rows_l1.append(
    make_case(
        "foreach_add_list_l1_all_zero",
        [(4, 4)],
        "float32",
        "float32",
        ranges=[(0.0, 0.0)],
        alpha_val=1.0,
        remark="数值边界：全零输入（x1=x2 全 0）+ alpha=1",
    )
)
# 26. int32 边界值
rows_l1.append(
    make_case(
        "foreach_add_list_l1_i32_boundary",
        [(2576, 8104), (1,)],
        "int32",
        "int32",
        ranges=[(2147483647, 2147483647), (-2147483648, -2147483648)],
        alpha_range="(1,1,)",
        remark="数值边界：int32 上限累加 + 下限（alpha=1）",
    )
)
# 27. int8 负值域
rows_l1.append(
    make_case(
        "foreach_add_list_l1_i8_negative",
        [(8,), (16,)],
        "int8",
        "int32",
        ranges=[(-10, -2), (-128, -128)],
        alpha_val=1,
        remark="数值边界：int8 负值域定点精确比对（含 -128 下限）",
    )
)
# 28. uint8 溢出边界
rows_l1.append(
    make_case(
        "foreach_add_list_l1_u8_boundary",
        [(8,), (4,)],
        "uint8",
        "int32",
        ranges=[(255, 255), (255, 255)],
        alpha_val=2,
        remark="数值边界：uint8 255 上限 × alpha=2（回绕语义，golden _reduce_alpha 按 mod 256）",
    )
)
# 29. 大列表 64 成员
rows_l1.append(
    make_case(
        "foreach_add_list_l1_len64",
        [(2, 3)] * 64,
        "float32",
        "float32",
        alpha_val=1.0,
        ranges=[(0.01, 1)] * 64,
        remark="TensorList 大列表：64 成员（同 shape 复用形态）",
    )
)
# 30. 列表长度上界 256（0 维成员）
rows_l1.append(
    make_case(
        "foreach_add_list_l1_len256",
        [()] * 256,
        "float32",
        "float32",
        alpha_val=1.0,
        ranges=[(0.5, 1.0)] * 256,
        remark="TensorList 列表长度上界：256 成员（0 维标量成员，aclnn V2 950 声明上限对齐）",
    )
)
# 31. rank 0-8 全覆盖混合列表
mixed_ranks = [
    (),
    (3,),
    (2, 3),
    (1, 2, 3),
    (1, 1, 2, 2),
    (1, 2, 1, 2, 1),
    (1,) * 6,
    (1,) * 7,
    (1,) * 8,
]
rows_l1.append(
    make_case(
        "foreach_add_list_l1_rank0to8",
        mixed_ranks,
        "float32",
        "float32",
        alpha_val=1.0,
        ranges=[(0.5, 1.0)] * 9,
        remark="rank 全覆盖：列表成员 rank 0/1/2/3/4/5/6/7/8 逐级递增（rank 异构）",
    )
)
# 32. fp16 + infnan
rows_l1.append(
    make_case(
        "foreach_add_list_l1_f16_infnan",
        [(4, 4), (2,)],
        "float16",
        "float16",
        ranges=[("nan", "nan"), (65504, 65504)],
        alpha_range="(-inf,-inf,)",
        remark="数值边界：fp16 nan + 最大值 65504 + alpha=-inf（fp16 值域边界）",
    )
)

for rows, level in ((rows_l0, "l0"), (rows_l1, "l1")):
    path = os.path.join(OUT_DIR, f"foreach_add_list_geir_{level}_functional.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADERS, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} 条")

print("L0:", len(rows_l0), "L1:", len(rows_l1))
