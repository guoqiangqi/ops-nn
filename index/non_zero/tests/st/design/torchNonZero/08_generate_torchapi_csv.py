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
"""NonZero torch 通路（torch.nonzero）ST 用例生成器 — TTK e2e CSV。

依据 03_参数定义/04_测试因子/05_约束定义 确定性枚举（非随机），保证：
- 表头列集与 examples/case_store/e2e/torch_cases.csv 完全一致（15 列）
- 行数统计与实际输出严格一致（coverage report 由本脚本同源生成）
- shape 全部取小/中规模（numel <= 65536），杜绝数据准备 OOM
- 异常/特殊用例使用最小触发输入
- input_data_ranges 的 inf/-inf/nan 使用浮点字面量（repr 为裸 inf/nan）

用法: python3 08_generate_torchapi_csv.py
"""

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "testcases"))

HEADER = [
    "testcase_name",
    "api_name",
    "tensor_view_shapes",
    "tensor_dtypes",
    "tensor_formats",
    "tensor_storage_shapes",
    "tensor_view_strides",
    "tensor_view_offsets",
    "attributes",
    "output_tensor_indexes",
    "golden_api",
    "input_data_ranges",
    "precision_tolerances",
    "absolute_precision",
    "remark",
]

# NPU(A2/A3) 支持的 10 种 dtype（aclnnNonzero.md，剔除 UINT16/UINT32/UINT64）
DTYPES = [
    "bool",
    "int8",
    "uint8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
]
FLOAT_DTYPES = ["float16", "bfloat16", "float32", "float64"]
INT_DTYPES = ["bool", "int8", "uint8", "int16", "int32", "int64"]

RANK_SHAPES = {
    0: (),
    1: (5,),
    2: (3, 4),
    3: (2, 3, 2),
    4: (2, 2, 2, 2),
    5: (2, 2, 2, 2, 2),
    6: (2,) * 6,
    7: (2,) * 7,
    8: (2,) * 8,
}

INF, NINF, NAN = float("inf"), float("-inf"), float("nan")

FLOAT_EXTREME = {
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
    "float32": 3.4028235e38,
    "float64": 1.7976931348623157e308,
}
INT_EXTREME = {
    "int8": 127,
    "uint8": 255,
    "int16": 32767,
    "int32": 2147483647,
    "int64": 9223372036854775807,
    "bool": 1,
}


def py(obj):
    """Python 字面量序列化（与 TTK CSV 字段解析一致）。"""
    return repr(obj) if obj != "" else ""


def mk_case(
    name,
    shapes,
    dtypes,
    attrs,
    out_idx="",
    ranges="",
    remark="",
    st_shapes="",
    strides="",
    offsets="",
):
    """shapes/dtypes 均为顶层槽元组：单张量 ((3,4),)，out 双槽 ((3,4),(12,2))。"""
    return {
        "testcase_name": name,
        "api_name": "torch.nonzero",
        "tensor_view_shapes": py(shapes),
        "tensor_dtypes": py(dtypes),
        "tensor_formats": py(""),
        "tensor_storage_shapes": py(st_shapes),
        "tensor_view_strides": py(strides),
        "tensor_view_offsets": py(offsets),
        "attributes": py(attrs),
        "output_tensor_indexes": py(out_idx),
        "golden_api": "",
        "input_data_ranges": py(ranges),
        "precision_tolerances": "",
        "absolute_precision": "",
        "remark": remark,
    }


def single(shape, dt):
    """单张量用例的槽元组。"""
    return (shape,), (dt,)


def build_l0():
    cases = []
    # 1) 10 dtype 基础功能（shape (3,4)，值域含零）
    for i, dt in enumerate(DTYPES, 1):
        sh, dd = single((3, 4), dt)
        cases.append(
            mk_case(
                f"torchapiNonZero_L0_{i:03d}",
                sh,
                dd,
                {"as_tuple": False},
                ranges=((-1, 1),),
                remark=f"基础功能：{dt} 含零值域 [-1,1]",
            )
        )
    # 2) rank 0-8（float32）
    for r in range(9):
        sh, dd = single(RANK_SHAPES[r], "float32")
        cases.append(
            mk_case(
                f"torchapiNonZero_L0_{10 + r + 1:03d}",
                sh,
                dd,
                {"as_tuple": False},
                ranges=((-1, 1),),
                remark=f"Rank 覆盖：{r} 维 shape {RANK_SHAPES[r]}",
            )
        )
    # 3) as_tuple=True（f32/int32）
    for i, dt in enumerate(["float32", "int32"]):
        sh, dd = single((3, 4), dt)
        cases.append(
            mk_case(
                f"torchapiNonZero_L0_{20 + i + 1:03d}",
                sh,
                dd,
                {"as_tuple": True},
                ranges=((-1, 1),),
                remark=f"as_tuple=True：D 个一维输出（{dt}）",
            )
        )
    # 4) out= 形式（精确匹配 numel×D；值域避零保证 N=numel）
    out_specs = [
        ("float32", (3, 4), (0.5, 2.5)),
        ("float16", (4, 5), (0.5, 2.5)),
        ("int8", (2, 3), (1, 2)),
    ]
    for i, (dt, shp, rng) in enumerate(out_specs):
        n = 1
        for d in shp:
            n *= d
        shapes = (shp, (n, len(shp)))
        dtypes = (dt, "int64")
        cases.append(
            mk_case(
                f"torchapiNonZero_L0_{22 + i + 1:03d}",
                shapes,
                dtypes,
                {"as_tuple": False},
                out_idx=(1,),
                ranges=(rng, rng),
                remark=f"out= 输出参数位（直调 aclnnNonzero V1，EXEC_NPU_CMD_SYNC 路径）：{dt} 全非零 N=numel={n}，out=({n},{len(shp)})",
            )
        )
    # 5) 空张量（0 元素）
    for i, shp in enumerate([(0,), (0, 3), (2, 0)]):
        sh, dd = single(shp, "float32")
        cases.append(
            mk_case(
                f"torchapiNonZero_L0_{25 + i + 1:03d}",
                sh,
                dd,
                {"as_tuple": False},
                ranges=((-1, 1),),
                remark=f"空张量（0 元素）shape {shp}：输出 (0,{len(shp)})",
            )
        )
    # 6) 全零输入
    sh, dd = single((3, 4), "float32")
    cases.append(
        mk_case(
            "torchapiNonZero_L0_029",
            sh,
            dd,
            {"as_tuple": False},
            ranges=((0, 0),),
            remark="全零输入：N=0 输出 (0,2)",
        )
    )
    sh, dd = single((2, 2), "int32")
    cases.append(
        mk_case(
            "torchapiNonZero_L0_030",
            sh,
            dd,
            {"as_tuple": False},
            ranges=((0, 0),),
            remark="全零输入（int32）：N=0 输出 (0,2)",
        )
    )
    # 7) 全非零
    sh, dd = single((3, 4), "float32")
    cases.append(
        mk_case(
            "torchapiNonZero_L0_031",
            sh,
            dd,
            {"as_tuple": False},
            ranges=((0.5, 2.5),),
            remark="全非零输入：N=numel=12",
        )
    )
    # 8) 非连续（stride / 转置 / offset）
    sh, dd = single((32,), "float32")
    cases.append(
        mk_case(
            "torchapiNonZero_L0_032",
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-1, 1),),
            st_shapes=((64,),),
            strides=((2,),),
            remark="非连续视图：stride=2 视图 (32,)/存储 (64,)",
        )
    )
    sh, dd = single((4, 3), "float32")
    cases.append(
        mk_case(
            "torchapiNonZero_L0_033",
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-1, 1),),
            st_shapes=((3, 4),),
            strides=((1, 3),),
            remark="非连续视图：转置布局 stride (1,3)",
        )
    )
    return cases


def build_l1():
    cases = []
    idx = 0

    def add(shapes, dtypes, attrs, **kw):
        nonlocal idx
        idx += 1
        cases.append(
            mk_case(f"torchapiNonZero_L1_{idx:03d}", shapes, dtypes, attrs, **kw)
        )

    # 1) dtype × rank 组合：10 dtype × {1,3,5,7} + 补充偶数 rank
    for dt in DTYPES:
        for r in (1, 3, 5, 7):
            sh, dd = single(RANK_SHAPES[r], dt)
            add(
                sh,
                dd,
                {"as_tuple": False},
                ranges=((-1, 1),),
                remark=f"dtype×rank 组合：{dt} rank {r}",
            )
    for dt, rs in [
        ("float64", (0, 2)),
        ("bfloat16", (0, 4)),
        ("int8", (2, 6)),
        ("uint8", (4, 8)),
        ("int16", (0, 6)),
    ]:
        for r in rs:
            sh, dd = single(RANK_SHAPES[r], dt)
            add(
                sh,
                dd,
                {"as_tuple": False},
                ranges=((-1, 1),),
                remark=f"dtype×rank 组合：{dt} rank {r}",
            )

    # 2) dtype × 特殊 shape（单元素 / 含 1 维 / 含零长度维度）
    special = [
        ((1,), "单元素 Shape（1）"),
        ((1, 5, 1), "含长度为 1 的维度"),
        ((2, 0, 3), "含零长度维度（0 元素输出）"),
    ]
    for dt in DTYPES:
        for shp, desc in special:
            sh, dd = single(shp, dt)
            add(
                sh,
                dd,
                {"as_tuple": False},
                ranges=((-1, 1),),
                remark=f"dtype×特殊shape：{dt} {desc}",
            )

    # 3) 数值边界：浮点 {inf,-inf,nan,+0,-0,极值}；整型 {全零, 极值}
    for dt in FLOAT_DTYPES:
        for val, tag in [
            (INF, "inf 判非零"),
            (NINF, "-inf 判非零"),
            (NAN, "nan 判非零（nan!=0）"),
            (0.0, "+0.0 判零"),
            (-0.0, "-0.0 判零"),
        ]:
            sh, dd = single((3, 4), dt)
            add(
                sh,
                dd,
                {"as_tuple": False},
                ranges=((val, val),),
                remark=f"数值边界：{dt} {tag}",
            )
        ext = FLOAT_EXTREME[dt]
        sh, dd = single((3, 4), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((ext, ext),),
            remark=f"数值边界：{dt} 类型最大值 {ext} 判非零",
        )
    for dt in INT_DTYPES:
        sh, dd = single((3, 4), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((0, 0),),
            remark=f"数值边界：{dt} 全零 N=0",
        )
        ext = INT_EXTREME[dt]
        sh, dd = single((3, 4), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((ext, ext),),
            remark=f"数值边界：{dt} 类型最大值 {ext} 判非零",
        )
    # 负零混合 / 特殊值与普通值组合
    for dt in ("float32", "float16"):
        sh, dd = single((2, 3), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-0.0, 0.0),),
            remark=f"正零/负零/混合零：{dt} 值域 [-0.0,0.0] 全判零",
        )
        sh, dd = single((2, 3), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-1, -0.5),),
            remark=f"负数范围：{dt} 值域 [-1,-0.5] 全非零",
        )

    # 4) as_tuple × dtype
    for dt in DTYPES:
        sh, dd = single((3, 4), dt)
        add(
            sh,
            dd,
            {"as_tuple": True},
            ranges=((-1, 1),),
            remark=f"as_tuple=True × dtype：{dt} D=2 个一维输出",
        )

    # 5) out= × dtype（精确匹配；含 A2/A3 按实际 N 的 6 dtype）
    for dt in DTYPES:
        shp = (3, 4)
        rng = (0.5, 2.5) if "float" in dt else (1, 2)
        add(
            (shp, (12, 2)),
            (dt, "int64"),
            {"as_tuple": False},
            out_idx=(1,),
            ranges=(rng, rng),
            remark=f"out= × dtype：{dt} 全非零 N=12 精确匹配 (12,2)",
        )

    # 6) 非连续 × dtype（stride 视图 + offset 视图）
    for dt in FLOAT_DTYPES:
        sh, dd = single((32,), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-1, 1),),
            st_shapes=((64,),),
            strides=((2,),),
            remark=f"非连续 × dtype：{dt} stride=2 视图",
        )
        sh, dd = single((10,), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-1, 1),),
            st_shapes=((20,),),
            strides=((1,),),
            offsets=(5,),
            remark=f"非连续 × dtype：{dt} storage offset=5 视图",
        )
    for dt in INT_DTYPES:
        sh, dd = single((4, 3), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-1, 1),),
            st_shapes=((3, 4),),
            strides=((1, 3),),
            remark=f"非连续 × dtype：{dt} 转置布局 stride (1,3)",
        )

    # 7) 中 shape（1K ~ 64K 元素，输出 int64 上限 512KB）
    for dt, shp in [
        ("float32", (64, 1024)),
        ("float32", (32, 32, 32)),
        ("float16", (16, 64, 64)),
        ("int32", (128, 512)),
        ("bfloat16", (64, 1024)),
        ("int64", (256, 256)),
    ]:
        sh, dd = single(shp, dt)
        numel = 1
        for d in shp:
            numel *= d
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-1, 1),),
            remark=f"中 shape：{dt} shape {shp} numel={numel}",
        )

    # 8) 混合值域（部分零）：低密度非零 + 全非零
    for dt in ("float32", "float16", "int32", "int8"):
        sh, dd = single((4, 5), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((-0.01, 0.01),),
            remark=f"低密度非零：{dt} 值域 [-0.01,0.01] 部分零 N<numel",
        )
    for dt in ("float32", "float16", "int32", "int8"):
        rng = (1.0, 2.0) if "float" in dt else (1, 2)
        sh, dd = single((4, 5), dt)
        add(
            sh,
            dd,
            {"as_tuple": False},
            ranges=((rng[0], rng[1]),),
            remark=f"全非零 × dtype：{dt} 值域避零",
        )
    return cases


def build_l2():
    """异常/预期失败用例（最小触发输入；预期错误写在报告，TTK 无机器断言列）。"""
    cases = []
    # 1) NPU 不支持 dtype（aclnnNonzero.md id8：A2/A3 不支持 UINT16/32/64）
    #    本地 CPU 校验可跑（CPU 支持），预期 161002（待上板确认）
    for i, dt in enumerate(["uint16", "uint32", "uint64"], 1):
        sh, dd = single((3, 4), dt)
        cases.append(
            mk_case(
                f"torchapiNonZero_L2_{i:03d}",
                sh,
                dd,
                {"as_tuple": False},
                ranges=((-1, 1),),
                remark=f"NPU 不支持 {dt}（aclnnNonzero.md id8）：预期 161002（待上板确认：直调 EXEC aclnn 无 fast-route 分流，推断较强）；torch CPU 亦无 nonzero_count_cpu {dt} 实现（golden 兜底失败），本条仅作 CSV 归档/校验，双端预期执行 FAIL",
            )
        )
    # 2) as_tuple 与 out 互斥（PyTorch 语义：RuntimeError）
    cases.append(
        mk_case(
            "torchapiNonZero_L2_004",
            ((3, 4), (12, 2)),
            ("float32", "int64"),
            {"as_tuple": True},
            out_idx=(1,),
            ranges=((0.5, 2.5), (0.5, 2.5)),
            remark="as_tuple=True 与 out= 互斥：预期 RuntimeError（nonzero 与 out/as_tuple 互斥），本地/上板均预期执行 FAIL",
        )
    )
    return cases


def write_csv(path, cases):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, lineterminator="\n")
        w.writeheader()
        for c in cases:
            w.writerow(c)
    return len(cases)


def coverage_report(l0, l1, l2):
    def key(r):
        return r["remark"].split("：")[0].split("（")[0].split("（")[0]

    l0_g, l1_g = {}, {}
    for r in l0:
        l0_g.setdefault(key(r), []).append(r["testcase_name"])
    for r in l1:
        l1_g.setdefault(key(r), []).append(r["testcase_name"])
    lines = [
        "# torchapi NonZero 覆盖报告（与 CSV 行数同源统计）",
        f"- L0 用例数: {len(l0)}",
        f"- L1 用例数: {len(l1)}",
        f"- L2 用例数: {len(l2)}",
        "",
        "## L0 场景分组",
    ]
    for k in sorted(l0_g):
        lines.append(f"- {k}: {len(l0_g[k])} 条")
    lines.append("")
    lines.append("## L1 场景分组")
    for k in sorted(l1_g):
        lines.append(f"- {k}: {len(l1_g[k])} 条")
    lines.append("")
    lines.append("## dtype 覆盖（输入槽计数）")
    dt_count = {}
    for r in l0 + l1:
        for dt in eval(r["tensor_dtypes"]):
            if isinstance(dt, str):
                dt_count[dt] = dt_count.get(dt, 0) + 1
    for k in sorted(dt_count):
        lines.append(f"- {k}: {dt_count[k]} 条")
    return "\n".join(lines) + "\n"


def main():
    l0 = build_l0()
    l1 = build_l1()
    l2 = build_l2()
    n0 = write_csv(os.path.join(OUT_DIR, "ttk_torchapi_non_zero_l0_st.csv"), l0)
    n1 = write_csv(os.path.join(OUT_DIR, "ttk_torchapi_non_zero_l1_st.csv"), l1)
    n2 = write_csv(os.path.join(OUT_DIR, "ttk_torchapi_non_zero_l2_st.csv"), l2)
    with open(os.path.join(HERE, "09_coverage_report.md"), "w", encoding="utf-8") as f:
        f.write(coverage_report(l0, l1, l2))
    print(f"L0={n0} L1={n1} L2={n2}")
    print(f"total={n0 + n1 + n2}")


if __name__ == "__main__":
    main()
