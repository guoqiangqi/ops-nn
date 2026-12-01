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
"""ForeachAddList torch 通路（torch._foreach_add / torch._foreach_add_）ST 用例生成器。

依据 03_参数定义/04_测试因子/05_约束定义 确定性枚举（非随机），保证：
- 表头列集与 examples/case_store/e2e/torch_cases.csv 完全一致（15 列）
- 行数统计与实际输出严格一致（coverage report 由本脚本同源生成）
- 成员 shape 全部小/中规模（numel <= 8192），杜绝数据准备 OOM
- PTA 分发口径（以当前源码 sha256 冻结版为准，交叉审查 v2 修订）：
  .List（out/inplace）全系 = aclnnForeachAddListV2 优先（out :96 / inplace :121 DO_COMPATIBILITY，
  V1 仅老包符号缺失回退层 :23-57）；分批阈值 out=16 / inplace=24（:64），尾批 :80-85
  alpha：V2 路径 :67 adaptToDouble→aclScalar；Scalar→0-dim tensor 转换仅 V1 回退路径（:38/:51）
  .Tensor 重载：yaml 无注册（op_plugin_functions.yaml:231-247 仅 .List/.Scalar/.ScalarList），NPU 路由待上板验证
  soc 未命中 is_support_nd_out（:90-92/:115-117）→ foreach_tensor_add_list_kernel_slow（原设备逐 tensor 慢路径，
  非 CPU 设备执行）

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

# NPU 支持的 7 种 dtype（aclnnForeachAddList.md：x1/x2/out）
DTYPES = ["float32", "float16", "bfloat16", "int32", "int16", "int8", "uint8"]
FLOAT_DTYPES = ["float32", "float16", "bfloat16"]
INT_DTYPES = ["int32", "int16", "int8", "uint8"]

INF, NINF, NAN = float("inf"), float("-inf"), float("nan")

FLOAT_EXTREME = {
    "float32": 3.4028235e38,
    "float16": 65504.0,
    "bfloat16": 3.3895313892515355e38,
}
INT_EXTREME = {"int32": 2147483647, "int16": 32767, "int8": 127, "uint8": 255}
INT_MIN = {"int32": -2147483648, "int16": -32768, "int8": -128, "uint8": 0}

# alpha 按 dtype 路由（cpp :37 Scalar→tensor：fp 用 float 字面量，int 用 int）
ALPHA_FLOAT = [0.0, 0.5, -1.0, 2.5, 10.0]
ALPHA_INT = [0, 1, 2, -1, 100]

# 分批边界（op-plugin :74-85 超过 max_tensor_count 分批调 V2）
LENGTHS_L0 = [1, 2, 4, 16, 32]
LENGTHS_L1 = [1, 4, 8, 16]


def py(obj):
    return repr(obj) if obj != "" else ""


def alpha_of(dt, val=None):
    """dtype 路由的 alpha 字面量。"""
    if dt in FLOAT_DTYPES:
        return ALPHA_FLOAT[0] if val is None else float(val)
    return ALPHA_INT[0] if val is None else int(val)


def mk_list_case(
    name,
    api,
    n,
    shape,
    dt,
    alpha,
    ranges="",
    remark="",
    st_shapes="",
    strides="",
    offsets="",
    attrs_extra=None,
    shapes2=None,
    dtypes2=None,
    alpha_key="alpha",
):
    """TensorList 同构双列表用例（.List 主链路 / inplace）。

    shapes: ( ((s,)*n,), ((s,)*n,) ) 嵌套双组；dtypes 双组或单 dtype 广播。
    顶层槽 = TensorList 成员 shape 元组（与 probe/示例 (((2,3),(4,5)),((2,3),(4,5))) 同构）。
    """
    shapes = shapes2 or (tuple((shape,) * n), tuple((shape,) * n))
    dtypes = dtypes2 or (dt,)
    attrs = {alpha_key: alpha} if alpha is not None else {}
    if attrs_extra:
        attrs.update(attrs_extra)
    return {
        "testcase_name": name,
        "api_name": api,
        "tensor_view_shapes": py(shapes),
        "tensor_dtypes": py(dtypes),
        "tensor_formats": py(""),
        "tensor_storage_shapes": py(st_shapes),
        "tensor_view_strides": py(strides),
        "tensor_view_offsets": py(offsets),
        "attributes": py(attrs),
        "output_tensor_indexes": py(""),
        "golden_api": "",
        "input_data_ranges": py(ranges),
        "precision_tolerances": "",
        "absolute_precision": "",
        "remark": remark,
    }


def build_l0():
    cases = []
    add = "torch._foreach_add"
    addi = "torch._foreach_add_"
    # 1) 7 dtype × .List+alpha（V2 主链路）
    for i, dt in enumerate(DTYPES, 1):
        a = alpha_of(dt, 1.5 if dt in FLOAT_DTYPES else 2)
        cases.append(
            mk_list_case(
                f"torchapiForeachAddList_L0_{i:03d}",
                add,
                2,
                (2, 3),
                dt,
                a,
                ranges=((-1, 1), (-1, 1))
                if dt not in ("uint8",)
                else ((0, 255), (0, 255)),
                remark=f".List 主链路（aclnnForeachAddListV2 优先，DO_COMPATIBILITY :96）：{dt} list×2 alpha={a}",
            )
        )
    # 2) alpha 变体（f32）
    for j, a in enumerate([0.0, 2.5, -1.0]):
        cases.append(
            mk_list_case(
                f"torchapiForeachAddList_L0_{7 + j + 1:03d}",
                add,
                2,
                (2, 3),
                "float32",
                a,
                ranges=((-1, 1), (-1, 1)),
                remark=f"alpha 变体（V2 路径 :67 adaptToDouble→aclScalar；Scalar→0-dim tensor 仅 V1 回退 :38）：alpha={a}",
            )
        )
    # 3) alpha int 型（int32）
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_011",
            add,
            2,
            (2, 3),
            "int32",
            2,
            ranges=((-100, 100), (-100, 100)),
            remark="alpha 变体：int32 整型 alpha=2（V2 :67 adaptToDouble 归一 alpha）",
        )
    )
    # 4) .List alpha 省略（默认 1）
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_012",
            add,
            2,
            (2, 3),
            "float32",
            None,
            ranges=((-1, 1), (-1, 1)),
            remark=".List alpha 省略（默认 alpha=1）：V2 主链路",
        )
    )
    # 5) 重载覆盖：.Scalar / .ScalarList / .Tensor
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_013",
            add,
            2,
            (2, 3),
            "float32",
            2.0,
            ranges=((-1, 1),),
            shapes2=(((2, 3), (2, 3)),),
            attrs_extra={"scalar": 2.0},
            alpha_key=None,
            remark=".Scalar 重载（aten _foreach_add.Scalar）：attributes scalar=2.0",
        )
    )
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_014",
            add,
            3,
            (2, 3),
            "float32",
            None,
            ranges=((-1, 1),),
            shapes2=(((2, 3), (2, 3), (3,)),),
            attrs_extra={"scalars": [1.0, 2.0, 0.5]},
            remark=".ScalarList 重载（aten _foreach_add.ScalarList）：scalars 与 self 等长",
        )
    )
    cases.append(
        {
            "testcase_name": "torchapiForeachAddList_L0_015",
            "api_name": add,
            "tensor_view_shapes": py((((2, 3), (4, 5)), ())),
            "tensor_dtypes": py(("float32",)),
            "tensor_formats": "",
            "tensor_storage_shapes": "",
            "tensor_view_strides": "",
            "tensor_view_offsets": "",
            "attributes": py({"alpha": 2.0}),
            "output_tensor_indexes": "",
            "golden_api": "",
            "input_data_ranges": py(((-1, 1), (-1, 1))),
            "precision_tolerances": "",
            "absolute_precision": "",
            "remark": ".Tensor 重载（aten _foreach_add.Tensor）：other 0 维标量张量；CPU 可跑（实测插件 golden 亦 PASS）；"
            "op_plugin_functions.yaml:231-247 无 .Tensor 注册，NPU 路由待上板验证",
        }
    )
    # 6) inplace（.List / .Scalar 重载；V2 优先，分批阈值 24）
    cases.append(
        {
            "testcase_name": "torchapiForeachAddList_L0_016",
            "api_name": addi,
            "tensor_view_shapes": py((((2, 3), (2, 3)), ((2, 3), (2, 3)))),
            "tensor_dtypes": py(("float32",)),
            "tensor_formats": "",
            "tensor_storage_shapes": "",
            "tensor_view_strides": "",
            "tensor_view_offsets": "",
            "attributes": py({"alpha": 2}),
            "output_tensor_indexes": "",
            "golden_api": "",
            "input_data_ranges": py(((-1, 1),)),
            "precision_tolerances": "",
            "absolute_precision": "",
            "remark": "inplace .List 重载（_foreach_add_.List，V2 优先 DO_COMPATIBILITY :121，分批阈值 24；V1 仅老包回退）：alpha=2；"
            "本地校验预期 FAIL（TTK e2e TensorList clone 缺陷 torch_backend.py:208）",
        }
    )
    cases.append(
        {
            "testcase_name": "torchapiForeachAddList_L0_017",
            "api_name": addi,
            "tensor_view_shapes": py((((2, 3), (2, 3)),)),
            "tensor_dtypes": py(("float32",)),
            "tensor_formats": "",
            "tensor_storage_shapes": "",
            "tensor_view_strides": "",
            "tensor_view_offsets": "",
            "attributes": py({"scalar": 5.0}),
            "output_tensor_indexes": "",
            "golden_api": "",
            "input_data_ranges": py(((-1, 1),)),
            "precision_tolerances": "",
            "absolute_precision": "",
            "remark": "inplace .Scalar 重载（_foreach_add_.Scalar，yaml 已注册 :231-247；ForeachAddKernelNpuOpApi.cpp 全文无 .Scalar 实现函数，"
            "NPU 路由待上板追踪）：scalar=5.0；本地校验预期 FAIL 于 OnEagerComparison 精度比对阶段——TTK mutable 轮换键为空"
            "（utils.py:240-244 未覆盖 kw-only self），inplace 逐轮累加未复位（实测 Actual≈x1+4×5 vs golden x1+5，"
            "原始日志见 design/torchForeachAddList/10_L0_017_eager_comparison_trace.log），属 TTK mutable 键遗漏，非 clone 缺陷",
        }
    )
    cases.append(
        {
            "testcase_name": "torchapiForeachAddList_L0_018",
            "api_name": addi,
            "tensor_view_shapes": py((((2, 3), (2, 3)), ((2, 3), (2, 3)))),
            "tensor_dtypes": py(("float32",)),
            "tensor_formats": "",
            "tensor_storage_shapes": "",
            "tensor_view_strides": "",
            "tensor_view_offsets": "",
            "attributes": py({"alpha": 5.0}),
            "output_tensor_indexes": "",
            "golden_api": "",
            "input_data_ranges": py(((-1, 1),)),
            "precision_tolerances": "",
            "absolute_precision": "",
            "remark": "inplace .List 重载（_foreach_add_.List，V2 优先 DO_COMPATIBILITY :121，分批阈值 24；V1 仅老包回退）：alpha=5.0；"
            "本地校验预期 FAIL（TTK e2e TensorList clone 缺陷 torch_backend.py:208）",
        }
    )
    # 7) list 长度 1/2/4/16/32（f32；16/32 逼近 max_tensor_count 分批边界）
    for k, n in enumerate(LENGTHS_L0):
        tag = (
            "（out 阈值 16 单批上界，:64）"
            if n == 16
            else ("（2×16 两整批无尾批，:77）" if n == 32 else "")
        )
        cases.append(
            mk_list_case(
                f"torchapiForeachAddList_L0_{18 + k + 1:03d}",
                add,
                n,
                (2, 3),
                "float32",
                1.5,
                ranges=((-1, 1), (-1, 1)),
                remark=f"TensorList 长度={n}{tag}",
            )
        )
    # 8) 异构 shape list
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_024",
            add,
            3,
            (2, 3),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((2, 3), (4, 5), (6,)), ((2, 3), (4, 5), (6,))),
            remark="异构 list：成员 shape 各不相同（x1[i] 与 x2[i] 同构）",
        )
    )
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_025",
            add,
            4,
            (2, 3),
            "float32",
            1.0,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((1,), (1, 1), (2, 2), (3, 3)), ((1,), (1, 1), (2, 2), (3, 3))),
            remark="异构 list：rank 混合（1/2 维成员）",
        )
    )
    # 9) 空张量成员
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_026",
            add,
            3,
            (2, 3),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((2, 3), (0,), (4, 5)), ((2, 3), (0,), (4, 5))),
            remark="空张量成员：list 中间含 (0,)（aclnn 支持空 Tensor）",
        )
    )
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_027",
            add,
            2,
            (2, 3),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((0, 3), (5,)), ((0, 3), (5,))),
            remark="空张量成员：首位 (0,3) 0 元素成员",
        )
    )
    # 10) 非连续（stride / offset；单成员 TensorList，槽级 offset 与 TTK 对齐）
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_028",
            add,
            1,
            (16,),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            st_shapes=((32,), (32,)),
            strides=((2,), (2,)),
            remark="非连续 TensorList：成员 stride=2 视图 (16,)/存储 (32,)",
        )
    )
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_029",
            add,
            1,
            (6,),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            st_shapes=((24,), (24,)),
            strides=((3,), (3,)),
            remark="非连续 TensorList：stride=3 稀疏视图（storage offset 场景受 TTK e2e TensorList offset 扁平化缺陷限制，归档标注）",
        )
    )
    # 11) 0 维成员
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_030",
            add,
            2,
            (2, 3),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((), (2, 3)), ((), (2, 3))),
            remark="0 维成员：list 含 scalar tensor 成员（rank 0）",
        )
    )
    # 12) rank 多样 list
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_031",
            add,
            3,
            (2, 3),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((2,), (2, 3), (2, 3, 4)), ((2,), (2, 3), (2, 3, 4))),
            remark="rank 多样 list：成员 rank 1/2/3",
        )
    )
    # 13) 单元素成员
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_032",
            add,
            2,
            (1,),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((1,), (1,)), ((1,), (1,))),
            remark="单元素 Shape（1）成员",
        )
    )
    # 14) 中 shape 成员
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L0_033",
            add,
            2,
            (64, 128),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((64, 128),), ((64, 128),)),
            remark="中 shape 成员：numel=8192（1K-64K 档）",
        )
    )
    return cases


def build_l1():
    cases = []
    idx = 0

    def add_case(case):
        nonlocal idx
        idx += 1
        case["testcase_name"] = f"torchapiForeachAddList_L1_{idx:03d}"
        cases.append(case)

    add = "torch._foreach_add"
    addi = "torch._foreach_add_"

    # 1) dtype × alpha 变体（Scalar→tensor 转换的数值维度）
    for dt in DTYPES:
        alphas = ALPHA_FLOAT if dt in FLOAT_DTYPES else ALPHA_INT
        for a in alphas:
            rng = ((-1, 1), (-1, 1)) if dt not in ("uint8",) else ((0, 255), (0, 255))
            add_case(
                mk_list_case(
                    "",
                    add,
                    2,
                    (2, 3),
                    dt,
                    a,
                    ranges=rng,
                    remark=f"dtype×alpha：{dt} alpha={a}（V2 :67 adaptToDouble；Scalar→tensor 仅 V1 :38）",
                )
            )

    # 2) dtype × list 长度（1/4/8/16）
    for dt in DTYPES:
        for n in LENGTHS_L1:
            rng = ((-1, 1), (-1, 1)) if dt not in ("uint8",) else ((0, 255), (0, 255))
            tag = "（out 阈值 16 单批上界 :64）" if n == 16 else ""
            add_case(
                mk_list_case(
                    "",
                    add,
                    n,
                    (2, 3),
                    dt,
                    alpha_of(dt),
                    ranges=rng,
                    remark=f"dtype×长度：{dt} list 长度={n}{tag}",
                )
            )

    # 3) 数值边界（inf/-inf/nan/±0/极值）
    for dt in FLOAT_DTYPES:
        for val, tag in [
            (INF, "inf"),
            (NINF, "-inf"),
            (NAN, "nan"),
            (0.0, "+0.0"),
            (-0.0, "-0.0"),
        ]:
            add_case(
                mk_list_case(
                    "",
                    add,
                    2,
                    (2, 3),
                    dt,
                    1.5,
                    ranges=((val, val), (val, val)),
                    remark=f"数值边界：{dt} x1/x2 全 {tag}",
                )
            )
        ext = FLOAT_EXTREME[dt]
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (2, 3),
                dt,
                1.0,
                ranges=((ext, ext), (-ext, -ext)),
                remark=f"数值边界：{dt} 极值 ±{ext}（溢出/下溢边界）",
            )
        )
    for dt in INT_DTYPES:
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (2, 3),
                dt,
                1,
                ranges=((0, 0), (0, 0)),
                remark=f"数值边界：{dt} 全零",
            )
        )
        ext = INT_EXTREME[dt]
        lo = INT_MIN[dt]
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (2, 3),
                dt,
                1,
                ranges=((lo, lo), (ext, ext)),
                remark=f"数值边界：{dt} 最小值+最大值（溢出 wrap）",
            )
        )
    # 异号 inf → nan；±0 组合
    for dt in ("float32", "float16"):
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (2, 3),
                dt,
                1.0,
                ranges=((INF, INF), (NINF, NINF)),
                remark=f"特殊值组合：{dt} +inf + -inf → nan",
            )
        )
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (2, 3),
                dt,
                -1.0,
                ranges=((-0.0, 0.0), (0.0, 0.0)),
                remark=f"特殊值组合：{dt} ±0 与 alpha=-1 的 -0 语义",
            )
        )

    # 4) 非连续 × dtype（stride / offset；单成员 TensorList）
    for dt in DTYPES:
        add_case(
            mk_list_case(
                "",
                add,
                1,
                (16,),
                dt,
                alpha_of(dt),
                ranges=((-1, 1), (-1, 1)),
                st_shapes=((32,), (32,)),
                strides=((2,), (2,)),
                remark=f"非连续 × dtype：{dt} stride=2 视图",
            )
        )
        add_case(
            mk_list_case(
                "",
                add,
                1,
                (6,),
                dt,
                alpha_of(dt),
                ranges=((-1, 1), (-1, 1)),
                st_shapes=((24,), (24,)),
                strides=((3,), (3,)),
                remark=f"非连续 × dtype：{dt} stride=3 稀疏视图（offset 场景 TTK 缺陷归档标注）",
            )
        )

    # 5) 重载 × dtype：.Scalar / .ScalarList / .Tensor
    for dt in DTYPES:
        sv = 2.0 if dt in FLOAT_DTYPES else 2
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (2, 3),
                dt,
                None,
                ranges=((-1, 1),) if dt != "uint8" else ((0, 255),),
                shapes2=(((2, 3), (2, 3)),),
                attrs_extra={"scalar": sv},
                alpha_key=None,
                remark=f".Scalar 重载 × dtype：{dt} scalar={sv}",
            )
        )
        slv = [1.0, 2.5] if dt in FLOAT_DTYPES else [1, 2]
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (2, 3),
                dt,
                None,
                ranges=((-1, 1),) if dt != "uint8" else ((0, 255),),
                shapes2=(((2, 3), (3,)),),
                attrs_extra={"scalars": slv},
                remark=f".ScalarList 重载 × dtype：{dt} scalars={slv}",
            )
        )
        a = alpha_of(dt, 2.5 if dt in FLOAT_DTYPES else 2)
        rng = ((-1, 1), (-1, 1))
        add_case(
            {
                "testcase_name": "",
                "api_name": add,
                "tensor_view_shapes": py((((2, 3), (3,)), ())),
                "tensor_dtypes": py((dt,)),
                "tensor_formats": "",
                "tensor_storage_shapes": "",
                "tensor_view_strides": "",
                "tensor_view_offsets": "",
                "attributes": py({"alpha": a}),
                "output_tensor_indexes": "",
                "golden_api": "",
                "input_data_ranges": py(rng),
                "precision_tolerances": "",
                "absolute_precision": "",
                "remark": f".Tensor 重载 × dtype：{dt} other 0 维 alpha={a}；yaml 无 .Tensor 注册（231-247），NPU 路由待上板验证",
            }
        )

    # 6) inplace × dtype（V1 :53）
    for dt in DTYPES:
        a = alpha_of(dt)
        add_case(
            mk_list_case(
                "",
                addi,
                2,
                (2, 3),
                dt,
                a,
                ranges=((-1, 1), (-1, 1)) if dt != "uint8" else ((0, 255), (0, 255)),
                remark=f"inplace × dtype（.List，V2 优先 :121 分批阈值 24；V1 仅老包回退）：{dt}；"
                "本地校验预期 FAIL（TTK clone 缺陷 torch_backend.py:208）",
            )
        )

    # 7) 异构 list × dtype
    for dt in DTYPES:
        a = alpha_of(dt)
        add_case(
            mk_list_case(
                "",
                add,
                3,
                (2, 3),
                dt,
                a,
                ranges=((-1, 1), (-1, 1)) if dt != "uint8" else ((0, 255), (0, 255)),
                shapes2=(((2, 3), (4, 5), (6,)), ((2, 3), (4, 5), (6,))),
                remark=f"异构 list × dtype：{dt} shape 各异",
            )
        )
        add_case(
            mk_list_case(
                "",
                add,
                3,
                (2, 3),
                dt,
                a,
                ranges=((-1, 1), (-1, 1)) if dt != "uint8" else ((0, 255), (0, 255)),
                shapes2=(((1,), (2, 2), (2, 3, 2)), ((1,), (2, 2), (2, 3, 2))),
                remark=f"异构 list × dtype：{dt} rank 混合 1/2/3",
            )
        )

    # 8) 空张量成员 × dtype
    for dt in DTYPES:
        a = alpha_of(dt)
        add_case(
            mk_list_case(
                "",
                add,
                3,
                (2, 3),
                dt,
                a,
                ranges=((-1, 1), (-1, 1)) if dt != "uint8" else ((0, 255), (0, 255)),
                shapes2=(((2, 3), (0,), (4, 5)), ((2, 3), (0,), (4, 5))),
                remark=f"空张量成员 × dtype：{dt} 中位 (0,)",
            )
        )
    # 空列表（返回空列表）
    add_case(
        {
            "testcase_name": "",
            "api_name": add,
            "tensor_view_shapes": py((((),), ((),))),
            "tensor_dtypes": py(("float32",)),
            "tensor_formats": "",
            "tensor_storage_shapes": "",
            "tensor_view_strides": "",
            "tensor_view_offsets": "",
            "attributes": py({"alpha": 1.0}),
            "output_tensor_indexes": "",
            "golden_api": "",
            "input_data_ranges": "",
            "precision_tolerances": "",
            "absolute_precision": "",
            "remark": "空列表：torch._foreach_add([], []) 返回 []（aclnn 支持空 Tensor）",
        }
    )

    # 9) 整型溢出 wrap × dtype
    add_case(
        mk_list_case(
            "",
            add,
            2,
            (4,),
            "uint8",
            2,
            ranges=((200, 255), (100, 200)),
            remark="整型溢出 wrap：uint8 x1∈[200,255] x2∈[100,200] alpha=2（回绕）",
        )
    )
    add_case(
        mk_list_case(
            "",
            add,
            2,
            (4,),
            "uint8",
            200,
            ranges=((0, 255), (0, 10)),
            remark="整型溢出 wrap：uint8 alpha=200 归一（golden _reduce_alpha）",
        )
    )
    add_case(
        mk_list_case(
            "",
            add,
            2,
            (4,),
            "int8",
            2,
            ranges=((-128, -100), (-100, -50)),
            remark="整型溢出 wrap：int8 负向溢出",
        )
    )
    add_case(
        mk_list_case(
            "",
            add,
            2,
            (4,),
            "int16",
            2,
            ranges=((-32768, -30000), (-30000, -20000)),
            remark="整型溢出 wrap：int16 负向溢出",
        )
    )
    add_case(
        mk_list_case(
            "",
            add,
            2,
            (4,),
            "int32",
            2,
            ranges=((-2147483648, -2147483000), (2147483000, 2147483647)),
            remark="整型溢出 wrap：int32 极值对向相加（溢出 wrap）",
        )
    )
    add_case(
        mk_list_case(
            "",
            add,
            2,
            (4,),
            "int8",
            -1,
            ranges=((-128, -128), (-128, -128)),
            remark="整型溢出 wrap：int8 min × alpha=-1 正向翻转",
        )
    )

    # 10) 中 shape 成员 × dtype
    for dt in DTYPES:
        a = alpha_of(dt)
        rng = ((-1, 1), (-1, 1)) if dt != "uint8" else ((0, 255), (0, 255))
        add_case(
            mk_list_case(
                "",
                add,
                2,
                (64, 128),
                dt,
                a,
                ranges=rng,
                shapes2=(((64, 128), (32, 256)), ((64, 128), (32, 256))),
                remark=f"中 shape 成员 × dtype：{dt} 8192 元素×2",
            )
        )

    # 11) 分批边界（v2 修订补充；out 阈值 16 / inplace 阈值 24，:64；尾批 :80-85）
    #     长度 15=16-1 单批内 / 17=16+1（1 整批+尾批 1）/ 33=32+1（2 整批+尾批 1）
    #     inplace 25=24+1（1 整批+尾批 1）；成员最小 shape (2,)
    add_case(
        mk_list_case(
            "",
            add,
            15,
            (2,),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            remark="分批边界（out 阈值 16-1）：list 长度 15 单批内（:74-70 单批路径）",
        )
    )
    add_case(
        mk_list_case(
            "",
            add,
            17,
            (2,),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            remark="分批边界（out 阈值 16+1）：list 长度 17 → 1 整批 + 尾批 1（:80-85 remaining_count 触发）",
        )
    )
    add_case(
        mk_list_case(
            "",
            add,
            33,
            (2,),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            remark="分批边界（2×16+1）：list 长度 33 → 2 整批 + 尾批 1（:77+:80-85）",
        )
    )
    add_case(
        mk_list_case(
            "",
            addi,
            25,
            (2,),
            "float32",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            remark="分批边界（inplace 阈值 24+1）：list 长度 25 → 1 整批 + 尾批 1（:80-85）；"
            "本地校验预期 FAIL（TTK clone 缺陷 torch_backend.py:208）",
        )
    )
    return cases


def build_l2():
    """异常/预期失败用例（最小触发输入；预期错误写在报告，TTK 无机器断言列）。"""
    add = "torch._foreach_add"
    cases = []
    # 1) NPU 不支持 dtype（aclnnForeachAddList.md 7 dtype 之外）
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L2_001",
            add,
            2,
            (2, 3),
            "float64",
            1.5,
            ranges=((-1, 1), (-1, 1)),
            remark="NPU 不支持 float64（aclnnForeachAddList.md 7 dtype 外）：上板预期待验证——fast-route 失败可能走 slow 路径（:99）不达 aclnn 层，错误码以实测为准；本地 CPU golden 兜底可跑",
        )
    )
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L2_002",
            add,
            2,
            (2, 3),
            "int64",
            1,
            ranges=((-1, 1), (-1, 1)),
            remark="NPU 不支持 int64（aclnnForeachAddList.md 7 dtype 外）：上板预期待验证（fast-route/slow 分流，错误码以实测为准）；本地 CPU golden 兜底可跑",
        )
    )
    # 2) x1/x2 shape 不一致（最小触发）
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L2_003",
            add,
            2,
            (2,),
            "float32",
            1.0,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((2,),), ((3,),)),
            remark="x1/x2 成员 shape 不一致（(2,) vs (3,)）：预期 RuntimeError（foreach 逐对同构约束）",
        )
    )
    # 3) x1/x2 dtype 不一致（最小触发）
    cases.append(
        {
            "testcase_name": "torchapiForeachAddList_L2_004",
            "api_name": add,
            "tensor_view_shapes": py((((2,),), ((2,),))),
            "tensor_dtypes": py((("float32",), ("float16",))),
            "tensor_formats": "",
            "tensor_storage_shapes": "",
            "tensor_view_strides": "",
            "tensor_view_offsets": "",
            "attributes": py({"alpha": 1.0}),
            "output_tensor_indexes": "",
            "golden_api": "",
            "input_data_ranges": py(((-1, 1), (-1, 1))),
            "precision_tolerances": "",
            "absolute_precision": "",
            "remark": "x1/x2 dtype 不一致（f32 vs f16）：torch CPU 走 type promotion（本地 PASS，结果 f32）；NPU 侧预期 161002（待上板确认：fast-route 失败走 slow 逐 tensor 路径未必达 aclnn 层）——PTA/NPU 语义差异归档点",
        }
    )
    # 4) list 长度不一致（最小触发）
    cases.append(
        mk_list_case(
            "torchapiForeachAddList_L2_005",
            add,
            2,
            (2,),
            "float32",
            1.0,
            ranges=((-1, 1), (-1, 1)),
            shapes2=(((2,), (2,)), ((2,),)),
            remark="x1/x2 list 长度不一致（2 vs 1）：预期 RuntimeError（foreach 逐对约束）",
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
        return r["remark"].split("：")[0].split("（")[0]

    l0_g, l1_g = {}, {}
    for r in l0:
        l0_g.setdefault(key(r), []).append(r["testcase_name"])
    for r in l1:
        l1_g.setdefault(key(r), []).append(r["testcase_name"])
    lines = [
        "# torchapi ForeachAddList 覆盖报告（与 CSV 行数同源统计）",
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
    lines.append("## dtype 覆盖（7 dtype 全覆盖）")
    dt_count = {}
    for r in l0 + l1:
        for dt_group in eval(r["tensor_dtypes"]):
            if isinstance(dt_group, str):
                dt_count[dt_group] = dt_count.get(dt_group, 0) + 1
            elif isinstance(dt_group, tuple):
                for dt in dt_group:
                    dt_count[dt] = dt_count.get(dt, 0) + 1
    for k in sorted(dt_count):
        lines.append(f"- {k}: {dt_count[k]} 条（dtype 声明）")
    return "\n".join(lines) + "\n"


def main():
    l0 = build_l0()
    l1 = build_l1()
    l2 = build_l2()
    n0 = write_csv(os.path.join(OUT_DIR, "ttk_torchapi_foreach_add_list_l0_st.csv"), l0)
    n1 = write_csv(os.path.join(OUT_DIR, "ttk_torchapi_foreach_add_list_l1_st.csv"), l1)
    n2 = write_csv(os.path.join(OUT_DIR, "ttk_torchapi_foreach_add_list_l2_st.csv"), l2)
    with open(os.path.join(HERE, "09_coverage_report.md"), "w", encoding="utf-8") as f:
        f.write(coverage_report(l0, l1, l2))
    print(f"L0={n0} L1={n1} L2={n2}")
    print(f"total={n0 + n1 + n2}")


if __name__ == "__main__":
    main()
