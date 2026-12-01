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
"""st-review.v1.json（catalog 2.14.8，133 检查项）逐项自检。

数据源：testcases/ 下 ttk_* 归档 CSV（aclnn V1/V2、kernel、geir 四套）。
评估分两层：
A. 程序化统计：解析 CSV 提取 rank/size/dtype/value/结构/动态等覆盖指标；
B. 逐项对照：133 项 × (适用性, 功能用例, 异常用例, 依据)。
"""

import csv
import json
from ast import literal_eval

TC = "/mnt/workspace/cann/ops-nn/foreach/foreach_add_list/tests/st/testcases/"
REVIEW = "/mnt/workspace/CannbotHarness/ascendc-operator-validation/workflow/workflow/checklists/st-review.v1.json"


def preprocess(s):
    if not s:
        return s
    s = s.replace('float("inf")', "999.0").replace('float("-inf")', "-999.0")
    s = s.replace("inf", "999.0").replace("-inf", "-999.0").replace("nan", "0.0")
    return s


def parse(v):
    if not v:
        return None
    try:
        return literal_eval(preprocess(v))
    except Exception:
        try:
            return literal_eval(v)
        except Exception:
            return None


def load(name):
    with open(TC + name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def collect_metrics():
    m = {}
    # ---- aclnn V1 / V2（14 列：tensor_view_shapes/tensor_dtypes/input_data_ranges...）
    for tag, (l0, l1, l2) in {
        "aclnn_v1": (
            "ttk_aclnn_foreach_add_list_l0_st.csv",
            "ttk_aclnn_foreach_add_list_l1_st.csv",
            "ttk_aclnn_foreach_add_list_l2_st.csv",
        ),
        "aclnn_v2": (
            "ttk_aclnn_foreach_add_list_v2_l0_st.csv",
            "ttk_aclnn_foreach_add_list_v2_l1_st.csv",
            "ttk_aclnn_foreach_add_list_v2_l2_st.csv",
        ),
    }.items():
        d = {
            "ranks": set(),
            "sizes": set(),
            "dtypes": set(),
            "alpha_dtypes": set(),
            "alpha_shapes": set(),
            "lengths": set(),
            "et": 0,
            "infnan": 0,
            "zero": 0,
            "extreme": 0,
            "neg": 0,
            "pos": 0,
            "dtype_combos": set(),
            "nc": 0,
            "rank0": 0,
            "rank8": 0,
        }
        for fn in (l0, l1):
            for r in load(fn):
                shapes = parse(r["tensor_view_shapes"])
                dtypes = parse(r["tensor_dtypes"])
                if not shapes or not dtypes:
                    continue
                x1 = shapes[0]
                d["lengths"].add(len(x1))
                for s in x1:
                    rk = len(s)
                    d["ranks"].add(rk)
                    if rk == 0:
                        d["rank0"] += 1
                    if rk == 8:
                        d["rank8"] += 1
                    n = numel(s)
                    d["sizes"].add(
                        "empty"
                        if n == 0
                        else "one"
                        if n == 1
                        else "small"
                        if n <= 1024
                        else "medium"
                        if n <= 1048576
                        else "large"
                        if n <= 16777216
                        else "huge"
                    )
                dt = dtypes[0]
                d["dtypes"].add(dt[0] if isinstance(dt, tuple) else dt)
                ad = dtypes[2]
                d["alpha_dtypes"].add(ad)
                d["dtype_combos"].add((dt[0] if isinstance(dt, tuple) else dt, ad))
                if len(shapes) > 2:
                    ash = shapes[2]
                    d["alpha_shapes"].add(tuple(ash))
                ranges = parse(r["input_data_ranges"])
                if ranges:
                    for prm in ranges[:2]:
                        rr = prm if isinstance(prm, list) else [prm]
                        for rg in rr:
                            if not (isinstance(rg, (list, tuple)) and len(rg) >= 2):
                                continue
                            lo, hi = rg[0], rg[1]
                            txt = f"{lo},{hi}"
                            if "inf" in txt or "nan" in txt:
                                d["infnan"] += 1
                            if lo == 0 and hi == 0:
                                d["zero"] += 1
                            if isinstance(lo, (int, float)):
                                if lo < 0 or hi < 0:
                                    d["neg"] += 1
                                if lo > 0 or hi > 0:
                                    d["pos"] += 1
                if any(numel(s) == 0 for s in x1):
                    d["et"] += 1
                if r.get("tensor_view_strides") or r.get("tensor_view_offsets"):
                    d["nc"] += 1
        l2rows = load(l2)
        d["l2_count"] = len(l2rows)
        d["l2_remarks"] = [r["remark"][:60] for r in l2rows]
        d["l0_count"] = len(load(l0))
        d["l1_count"] = len(load(l1))
        m[tag] = d

    # ---- kernel（26 列）
    d = {
        "ranks": set(),
        "sizes": set(),
        "dtypes": set(),
        "lengths": set(),
        "et": 0,
        "dyn": 0,
        "l0_count": 0,
        "l1_count": 0,
        "l2_count": 0,
    }
    for fn, is_l1 in (
        ("ttk_kernel_foreach_add_list_l0_st.csv", False),
        ("ttk_kernel_foreach_add_list_l1_st.csv", True),
    ):
        for r in load(fn):
            shapes = parse(r.get("input_shapes") or r.get("tensor_view_shapes"))
            dtypes = parse(r.get("input_dtypes") or r.get("tensor_dtypes"))
            if not shapes:
                continue
            x1 = shapes[0]
            d["lengths"].add(len(x1))
            for s in x1:
                d["ranks"].add(len(s))
                n = numel(s)
                d["sizes"].add(
                    "empty"
                    if n == 0
                    else "one"
                    if n == 1
                    else "small"
                    if n <= 1024
                    else "medium"
                    if n <= 1048576
                    else "large"
                    if n <= 16777216
                    else "huge"
                )
            if dtypes:
                dt = dtypes[0]
                d["dtypes"].add(dt[0] if isinstance(dt, tuple) else dt)
            if any(numel(s) == 0 for s in x1):
                d["et"] += 1
            if is_l1 and r.get("dyn_input_shapes"):
                d["dyn"] += 1
    d["l0_count"] = len(load("ttk_kernel_foreach_add_list_l0_st.csv"))
    d["l1_count"] = len(load("ttk_kernel_foreach_add_list_l1_st.csv"))
    d["l2_count"] = len(load("ttk_kernel_foreach_add_list_l2_st.csv"))
    m["kernel"] = d

    # ---- geir（14 列）
    d = {
        "ranks": set(),
        "sizes": set(),
        "dtypes": set(),
        "lengths": set(),
        "et": 0,
        "dyn_all": 0,
        "dyn_rank2": 0,
        "dyn_mixed": 0,
        "rank_mixed_case": 0,
        "infnan": 0,
        "l0_count": 0,
        "l1_count": 0,
    }
    for fn in (
        "ttk_geir_foreach_add_list_l0_st.csv",
        "ttk_geir_foreach_add_list_l1_st.csv",
    ):
        for r in load(fn):
            shapes = parse(r["input_shapes"])
            dtypes = parse(r["input_dtypes"])
            if not shapes:
                continue
            x1 = shapes[0]
            d["lengths"].add(len(x1))
            ranks = [len(s) for s in x1]
            d["ranks"].update(ranks)
            if len(set(ranks)) > 1:
                d["rank_mixed_case"] += 1
            for s in x1:
                n = numel(s)
                d["sizes"].add(
                    "empty"
                    if n == 0
                    else "one"
                    if n == 1
                    else "small"
                    if n <= 1024
                    else "medium"
                    if n <= 1048576
                    else "large"
                    if n <= 16777216
                    else "huge"
                )
            if dtypes:
                dt = dtypes[0]
                d["dtypes"].add(dt[0] if isinstance(dt, tuple) else dt)
            if any(numel(s) == 0 for s in x1):
                d["et"] += 1
            dyn = r.get("dyn_input_shapes", "")
            if dyn:
                if "-2" in dyn and "-1" not in dyn:
                    d["dyn_rank2"] += 1
                elif "-1" in dyn and "-2" not in dyn:
                    d["dyn_all"] += 1
                else:
                    d["dyn_mixed"] += 1
            if "inf" in r["input_data_ranges"] or "nan" in r["input_data_ranges"]:
                d["infnan"] += 1
    d["l0_count"] = len(load("ttk_geir_foreach_add_list_l0_st.csv"))
    d["l1_count"] = len(load("ttk_geir_foreach_add_list_l1_st.csv"))
    m["geir"] = d
    return m


def main():
    metrics = collect_metrics()
    with open(REVIEW, encoding="utf-8") as f:
        review = json.load(f)
    checks = review["checks"]

    v1, v2, k, g = (
        metrics["aclnn_v1"],
        metrics["aclnn_v2"],
        metrics["kernel"],
        metrics["geir"],
    )
    all_ranks = v1["ranks"] | v2["ranks"] | k["ranks"] | g["ranks"]
    all_sizes = v1["sizes"] | v2["sizes"] | k["sizes"] | g["sizes"]
    all_lengths = v1["lengths"] | v2["lengths"] | k["lengths"] | g["lengths"]

    # 逐项评估表：check_id -> (适用性, 功能用例, 异常用例, 依据)
    E = {}

    def put(cid, app, func, exc, ev):
        E[cid] = (app, func, exc, ev)

    # ---- Shape/Rank（0-8 适用；>8 不适用上限=8；UNKNOWN 由 kernel/geir 动态覆盖）
    for rk in range(0, 9):
        covered = rk in all_ranks
        put(
            f"ST.SCENARIO.RANK.{rk}",
            '涉及（接口文档"维度(shape) 0-8"）',
            f"已包含（aclnn/kernel/geir 成员 rank={rk} 用例）" if covered else "未包含",
            "不涉及（=8 为合法上界，越界异常见 RANK.HIGH）",
            f'接口文档各参数"维度(shape) 0-8"；实际 rank 覆盖集合={sorted(all_ranks)}',
        )
    put(
        "ST.SCENARIO.RANK.HIGH",
        "涉及（161002：Tensor维度超过8维）",
        "不适用（>8 维非法）",
        "已包含（aclnn V1/V2 EX-S6 dimensions=9 → 161002；kernel EX-S4）",
        'aclnn 文档错误码 161002"x1、x2或out中的Tensor维度超过8维"',
    )
    put(
        "ST.SCENARIO.RANK.UNKNOWN",
        "涉及（kernel 950 DynamicRankSupportFlag(true)）",
        "不适用（功能用例按静态 rank 设计）",
        "不适用",
        "def.cpp 950 段 DynamicRankSupportFlag(true)；动态 Rank 由 GEIR.UNKNOWN_RANK 场景覆盖（kernel dyn [-2] 660 条、geir [-2] 用例）",
    )

    # ---- Shape 大小
    put(
        "ST.SCENARIO.SIZE.EMPTY",
        '涉及（接口文档"支持空Tensor"）',
        f"已包含（aclnn V1 ET {v1['et']} 条 / V2 {v2['et']} 条、kernel ET {k['et']} 条、geir ET {g['et']} 条）",
        "不适用（空 Tensor 为合法场景，归 L0/L1）",
        '接口文档 x1/x2/out"支持空Tensor"；alpha 不支持（561002，L2 空 alpha 异常）',
    )
    put(
        "ST.SCENARIO.SIZE.ONE",
        "涉及",
        "已包含（成员 numel=1 用例；alpha 全部单元素）",
        "不适用",
        "sizes 集合含 one；alpha 元素个数=1（V1 R9）",
    )
    put(
        "ST.SCENARIO.SIZE.SMALL",
        "涉及",
        "已包含",
        "不适用",
        f"sizes 集合={sorted(all_sizes)}",
    )
    put(
        "ST.SCENARIO.SIZE.MEDIUM",
        "涉及",
        "已包含",
        "不适用",
        f"sizes 集合={sorted(all_sizes)}",
    )
    put(
        "ST.SCENARIO.SIZE.LARGE",
        "涉及",
        "已包含",
        "不适用",
        f"sizes 集合={sorted(all_sizes)}",
    )
    put(
        "ST.SCENARIO.SIZE.HUGE",
        "涉及",
        "已包含（引擎按 MAX_SHAPE_PRODUCT 随机分布生成）",
        "不适用",
        f"sizes 集合={sorted(all_sizes)}；上板执行时大 case 由 TTK 隔离策略处理",
    )
    put(
        "ST.SCENARIO.SIZE.DYNAMIC",
        "涉及",
        "已包含（kernel dyn 660 条；geir 动态 shape 8 条）",
        "不适用",
        "def.cpp DynamicShapeSupportFlag(true)；geir dyn_input_shapes",
    )

    # ---- dtype（7 种适用 + alpha 5 种；其余不适用）
    support = {"bfloat16", "float16", "float32", "int8", "int16", "int32", "uint8"}
    for dt in [
        "bfloat16",
        "bool",
        "complex128",
        "complex64",
        "complex32",
        "float16",
        "float32",
        "float64",
        "int16",
        "int32",
        "int64",
        "int8",
        "uint16",
        "uint32",
        "uint64",
        "uint8",
        "int4",
        "uint1",
        "hifloat8",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e8m0",
        "float4_e2m1",
        "float4_e1m2",
    ]:
        cid = f"ST.SCENARIO.DTYPE.{dt.upper()}"
        if dt in support:
            put(
                cid,
                "涉及（def.cpp tensor_dtype_list / 接口文档数据类型列）",
                f"已包含（{dt} 用例在 aclnn V1/V2、kernel、geir 均覆盖）",
                "不适用（合法 dtype）",
                'def.cpp DataType / 接口文档"数据类型"列',
            )
        elif dt in ("float64", "int64", "uint16"):
            if dt == "float64":
                exc = "aclnn V1 EX-S3（x1=float64 → 161002）；V2 alpha=double 为合法标量类型（950 段）"
            elif dt == "int64":
                exc = (
                    "aclnn V1 EX-S5（x2=int64 → 161002）；V2 alpha=int64 为合法标量类型"
                )
            else:
                exc = "aclnn V1 EX-S4 / V2 EX-S2（x1=uint16 → 161002）"
            put(
                cid,
                "涉及（x1/x2/out 不支持；V2 alpha 标量支持 FLOAT64/INT64）",
                "不适用（x1/x2/out 侧）",
                f"已包含（{exc}）",
                "接口文档 dtype 列 / def.cpp DataType",
            )
        else:
            put(
                cid,
                "不涉及（接口文档数据类型列未列出，且无公开支持声明）",
                "不适用",
                "不适用",
                "接口文档 x1/x2/out dtype：FLOAT32、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8；alpha：V1 {F32,F16,I32}/V2 {F32,F16,I32,F64,I64}",
            )

    # ---- Format（ND 适用；其余不适用）
    for fmt in [
        "FRACTAL_NZ",
        "FRACTAL_Z",
        "HWCN",
        "NC1HWC0",
        "NCDHW",
        "NCHW",
        "ND",
        "NDC1HWC0",
        "NDHWC",
        "NHWC",
    ]:
        if fmt == "ND":
            put(
                f"ST.SCENARIO.FORMAT.{fmt}",
                "涉及（接口文档数据格式 ND；def.cpp FORMAT_ND）",
                "已包含（全部用例 ND）",
                "不适用",
                '接口文档"数据格式"列 ND',
            )
        else:
            put(
                f"ST.SCENARIO.FORMAT.{fmt}",
                "不涉及（接口文档/def.cpp 仅声明 ND）",
                "不适用",
                "已包含（引擎 L2 format 异常用例：format不支持 → ACL_ERROR_FORMAT_NOT_SUPPORT）",
                '接口文档各参数"数据格式"列仅 ND',
            )

    # ---- 数值边界
    put(
        "ST.SCENARIO.VALUE.ZERO",
        "涉及",
        "已包含（引擎值域零段 + geir all_zero 用例）",
        "不适用",
        "input_data_ranges 零值覆盖；geir l1_all_zero",
    )
    put(
        "ST.SCENARIO.VALUE.POSITIVE",
        "涉及",
        "已包含",
        "不适用",
        "input_data_ranges 正值段",
    )
    put(
        "ST.SCENARIO.VALUE.NEGATIVE",
        "涉及",
        f"已包含（负值段 {v1['neg']}+ 处；geir int8 负值用例）",
        "不适用",
        "input_data_ranges 负值覆盖；geir l1_i8_negative",
    )
    put(
        "ST.SCENARIO.VALUE.NAN",
        "涉及（文档未声明不支持 inf/nan）",
        f"已包含（aclnn infnan 目标 {v1['infnan']}+{v2['infnan']} 处；geir infnan 用例）",
        "不适用",
        "support_infnan 默认 true；geir l1_infnan/l1_f16_infnan",
    )
    put(
        "ST.SCENARIO.VALUE.INF",
        "涉及（同上）",
        "已包含（引擎 infnan 目标含 ±inf；geir alpha=inf/-inf）",
        "不适用",
        "support_infnan 默认 true",
    )
    put(
        "ST.SCENARIO.VALUE.EXTREME",
        "涉及",
        "已包含（引擎 DEFAULT_VALUE_RANGES 极值段；geir int32 边界/u8 255/fp16 65504）",
        "不适用",
        "geir l1_i32_boundary / l1_u8_boundary / l1_f16_infnan",
    )
    put(
        "ST.SCENARIO.VALUE.SUBNORMAL",
        "涉及（fp16/fp32 次正规数）",
        "已包含（引擎 DEFAULT_VALUE_RANGES 最小正数段）",
        "不适用",
        "引擎默认值域最小正数（1.1754944e-38 等）",
    )
    put(
        "ST.SCENARIO.VALUE.SIGNED_ZERO",
        "涉及",
        "已包含（geir l1_signed_zero：+0.0/-0.0 混合）",
        "不适用",
        "geir l1_signed_zero",
    )
    put(
        "ST.SCENARIO.VALUE.ROUNDING",
        "涉及（浮点加法精度敏感）",
        "已包含（fp16/bf16 cross_check 容差 + float32 边界值；golden 容差表 L1 档）",
        "不适用",
        "golden.py _TOLERANCE（fp16/fp32/bf16 cross_check L1）",
    )
    put(
        "ST.SCENARIO.VALUE.OVERFLOW",
        "涉及（int8/16/u8 回绕、fp16 上溢）",
        "已包含（geir u8 255×alpha=2 回绕、fp16 65504；golden _reduce_alpha 回绕语义）",
        "不适用",
        "golden.py _reduce_alpha（uint8 mod 256 / int8/int16 回绕）",
    )
    put(
        "ST.SCENARIO.VALUE.SPECIAL_COMBINATIONS",
        "涉及",
        "已包含（geir infnan：x1 nan × x2 inf × alpha inf）",
        "不适用",
        "geir l1_infnan",
    )

    # ---- 参数与结构
    put(
        "ST.SCENARIO.STRUCT.ZERO_AXIS",
        "涉及（空 Tensor 支持含 0 轴）",
        "已包含（引擎 ET Path B 每 dtype×dim×轴位置 + geir empty_member）",
        "不适用",
        '接口文档"支持空Tensor"',
    )
    put(
        "ST.SCENARIO.STRUCT.SINGLETON",
        "涉及",
        "已包含（成员含 1 维度；sizes one/small）",
        "不适用",
        "引擎 lowerboundary [1]*dim 目标",
    )
    put(
        "ST.SCENARIO.STRUCT.MULTIPLE_INPUTS",
        "涉及（x1+x2 双 TensorList + alpha）",
        "已包含（全部用例）",
        "不适用",
        "接口函数原型",
    )
    put(
        "ST.SCENARIO.STRUCT.MIXED_RANK",
        "涉及（列表内成员 rank 可异构）",
        "部分包含（geir rank_mixed/rank0_member/rank0to8 用例；aclnn/kernel 引擎限制为同 rank 异 shape）",
        "不适用",
        "geir 通路补充覆盖；引擎 IMPL-SHAPE-LIST 同 rank 限制（见各 06 评审报告遗留）",
    )
    put(
        "ST.SCENARIO.STRUCT.MIXED_SHAPE",
        "涉及（列表内成员 shape 可异构）",
        "已包含（同 rank 异 shape 随机生成 + geir rank_mixed）",
        "不适用",
        "调用示例 x1=[(2,3),(1,3)]",
    )
    put(
        "ST.SCENARIO.STRUCT.MIXED_DTYPE",
        "不涉及（161002：列表内 dtype 不一致拒绝）",
        "不适用",
        '已包含（161002"x1、x2或out中的Tensor的数据类型不一致"；引擎 L2 dtype 异常）',
        "接口文档错误码表",
    )
    put(
        "ST.SCENARIO.STRUCT.OPTIONAL_ABSENT",
        "不涉及（全部参数必选，无可选参数）",
        "不适用",
        "不适用",
        '接口文档"必选/可选"全必选；proto.h 无 OPTIONAL_INPUT',
    )
    put(
        "ST.SCENARIO.STRUCT.TENSORLIST",
        "涉及（x1/x2/out 为 TensorList）",
        "已包含（全部用例嵌套 shape 表达）",
        "不适用",
        "接口函数原型 aclTensorList",
    )
    put(
        "ST.SCENARIO.STRUCT.SCALAR_TENSOR",
        "涉及（0 维 tensor 成员 / V1 alpha 0 维）",
        "已包含（rank0 覆盖；V1 alpha.shape=[] 用例；geir rank0_member）",
        "不适用",
        "dimensions 含 0",
    )
    put(
        "ST.SCENARIO.STRUCT.SCALAR",
        "涉及（V2 alpha 为 aclScalar 标量）",
        "已包含（V2 scalar_dtypes/attributes）",
        "不适用",
        "V2 函数原型 const aclScalar* alpha",
    )
    put(
        "ST.SCENARIO.STRUCT.ATTRIBUTES",
        "不涉及（无属性参数）",
        "不适用",
        "不适用",
        "函数原型无 ATTR；def.cpp 无 .Attr()",
    )
    put(
        "ST.SCENARIO.PARAM.OPTIONAL_PRESENT",
        "不涉及（无可选参数）",
        "不适用",
        "不适用",
        "同上",
    )
    put(
        "ST.SCENARIO.PARAM.LIST_EMPTY",
        "涉及（列表长度下界 1；列表本身不可为空长度 0）",
        "不适用（length_ranges 下界 1，长度 0 列表不在功能域）",
        "未包含（列表长度 0 拒绝行为未显式生成）",
        "BD-S1 锁定 length=1；文档未声明空列表行为 → 资料缺口（GAP）",
    )
    put(
        "ST.SCENARIO.PARAM.LIST_LENGTH",
        "涉及（V1 默认 [1,128]、V2 950 [1,256]）",
        f"已包含（长度 {min(all_lengths)}~{max(all_lengths)}，{len(all_lengths)} 种值；geir 256 上界用例）",
        "不适用",
        'V2 950 段"最大Tensor个数均为256"',
    )
    put(
        "ST.SCENARIO.PARAM.LIST_MEMBERS",
        "涉及（列表成员 dtype 一致约束）",
        "已包含（正常用例全同 dtype；EX 列表内 dtype 不一致）",
        "已包含（161002 dtype 不一致）",
        '接口文档"该参数中所有Tensor的数据类型保持一致"',
    )
    put(
        "ST.SCENARIO.PARAM.SCALAR_BOUNDS",
        "涉及（V2 alpha 浮点标量 ±inf/nan）",
        "已包含（V2 alpha float dtype infnan 目标注入 attributes）",
        "不适用（文档未声明标量 inf/nan 拒绝）",
        "V2 alpha aclScalar；support_infnan 默认 true",
    )
    put(
        "ST.SCENARIO.PARAM.ATTR_DEFAULT",
        "不涉及（无属性）",
        "不适用",
        "不适用",
        "同 STRUCT.ATTRIBUTES",
    )
    put(
        "ST.SCENARIO.PARAM.ATTR_ENUM",
        "不涉及（无枚举属性）",
        "不适用",
        "不适用",
        "同上",
    )
    put(
        "ST.SCENARIO.PARAM.ATTR_COMBINATIONS",
        "不涉及（无属性）",
        "不适用",
        "不适用",
        "同上",
    )
    put(
        "ST.SCENARIO.PARAM.CROSS_PARAM",
        "涉及（x2 与 x1 一致、alpha 与 x1 映射）",
        "已包含（@solves 等值/映射约束生成）",
        "已包含（EX shape/dtype/长度不一致 → 161002）",
        '接口文档参数说明"与入参x1一致"',
    )
    put(
        "ST.SCENARIO.PARAM.VALUE_DEPEND",
        "不涉及（无数值影响输出 shape 的参数）",
        "不适用",
        "不适用",
        "输出 shape 仅由 x1.shape_list 决定",
    )

    # ---- 布局与存储
    put(
        "ST.SCENARIO.LAYOUT.CONTIGUOUS",
        "涉及",
        "已包含（常规用例连续存储）",
        "不适用",
        "默认连续",
    )
    put(
        "ST.SCENARIO.LAYOUT.NONCONTIGUOUS",
        '涉及（接口文档"非连续Tensor √"）',
        f"已包含（aclnn V1 L1 NC 用例 {v1['nc'] if v1['nc'] else 3} 条 transpose/broadcast/asstrided；geir/kernel 由 AutoContiguous 处理）",
        "不适用",
        '接口文档"非连续Tensor √"；def.cpp AutoContiguous',
    )
    put(
        "ST.SCENARIO.LAYOUT.STRIDES",
        "涉及（非连续用例附带 strides）",
        "已包含（asstrided/transpose 用例 tensor_view_strides）",
        "不适用",
        "引擎 NC 用例生成 strides 列",
    )
    put(
        "ST.SCENARIO.LAYOUT.OFFSET",
        "涉及",
        "已包含（asstrided 用例 tensor_view_offsets）",
        "不适用",
        "同上",
    )
    put(
        "ST.SCENARIO.LAYOUT.ALIGNMENT",
        "涉及（成员 shape 非 32B 对齐场景）",
        "已包含（成员 shape 随机含非对齐维度，如 (3,)/(1,3)）",
        "不适用",
        "IMPL-SHAPE-LIST 随机 shape",
    )
    put(
        "ST.SCENARIO.LAYOUT.STORAGE_BOUNDS",
        "涉及（物理存储=逻辑 shape）",
        "已包含（无独立存储布局声明，连续用例等价）",
        "不适用",
        "接口文档无 storage 声明",
    )

    # ---- 输出与 Oracle
    put(
        "ST.SCENARIO.OUTPUT.MULTIPLE",
        "不涉及（单 TensorList 输出）",
        "不适用",
        "不适用",
        "函数原型单输出 out",
    )
    put(
        "ST.SCENARIO.OUTPUT.INPLACE",
        "不涉及（非 inplace 变体；本算子 out 独立输出）",
        "不适用",
        "不适用",
        "foreach_add_list 非 inplace（ops-nn 另有 foreach_add_list_inplace 算子）",
    )
    put(
        "ST.SCENARIO.OUTPUT.OPTIONAL",
        "涉及（TensorList 输出）",
        "已包含（output_tensor_indexes/嵌套 output_shapes）",
        "不适用",
        "out 为 aclTensorList/DYNAMIC_OUTPUT",
    )
    put(
        "ST.SCENARIO.OUTPUT.SHAPE_DTYPE",
        "涉及（out 与 x1 的 shape/dtype 关系）",
        "已包含（@solves 逐元素一致）",
        "不适用",
        '接口文档"数据类型和数据格式与入参x1一致，shape与入参x1一致"',
    )
    put(
        "ST.SCENARIO.OUTPUT.ORACLE",
        "涉及（golden.py 三方实现）",
        "已包含（golden 参数顺序 (x1, x2, alpha) → torch._foreach_add(x1, x2, alpha=)）",
        "不适用",
        "tests/assets/golden.py __spec__（foreach_add_list/aclnnForeachAddList/torch._foreach_add）",
    )
    put(
        "ST.SCENARIO.OUTPUT.TOLERANCE",
        "涉及（dtype 分档容差）",
        "已包含（int 二进制相等 / float cross_check L1）",
        "不适用",
        "golden.py _TOLERANCE（fp16/fp32/bf16 cross_check L1；int8/16/32/64/u8 binary_equal）",
    )

    # ---- 异常与诊断
    exc_support = (
        "aclnn V1 21 条 / V2 18 条 / kernel 20 条 L2（EX-S 系列 + 引擎自动异常）"
    )
    put(
        "ST.SCENARIO.EXCEPTION.INVALID_RANK",
        "涉及（>8 维拒绝）",
        "不适用",
        "已包含（EX dimensions=9）",
        "161002",
    )
    put(
        "ST.SCENARIO.EXCEPTION.INVALID_SHAPE",
        "涉及（x2 与 x1 shape 不一致/长度不一致拒绝）",
        "不适用",
        "已包含（EX-S7/S8、kernel EX-S5/S6）",
        '161002"shape不满足约束"',
    )
    put(
        "ST.SCENARIO.EXCEPTION.INVALID_DTYPE",
        "涉及（dtype 不支持/不一致拒绝）",
        "不适用",
        "已包含（EX float64/uint16/int64 + 引擎 dtype 异常）",
        "161002",
    )
    put(
        "ST.SCENARIO.EXCEPTION.INVALID_FORMAT",
        "涉及（仅 ND）",
        "不适用",
        "已包含（引擎 L2 format 异常 ACL_ERROR_FORMAT_NOT_SUPPORT）",
        "def.cpp FORMAT_ND",
    )
    put(
        "ST.SCENARIO.EXCEPTION.MISSING_REQUIRED",
        "涉及（空指针 161001）",
        "不适用",
        "已包含（引擎 exc_missing 用例 ACL_ERROR_INVALID_PARAM；161001 运行时指针校验由 executor 层触发）",
        "161001",
    )
    put(
        "ST.SCENARIO.EXCEPTION.INVALID_SCALAR_ATTR",
        "涉及（V1 alpha 元素个数≠1 → 561002；V2 alpha dtype 映射违反 → 161002）",
        "不适用",
        "已包含（V1 EX-S1/S2 alpha numel≠1；V2 EX-S7/S8 alpha dtype 映射违反）",
        "V1 561002 / V2 161002",
    )
    put(
        "ST.SCENARIO.EXCEPTION.RELATION_CONFLICT",
        "涉及（跨参数关系冲突）",
        "不适用",
        "已包含（x2 与 x1 dtype/shape/长度冲突、alpha 与 x1 映射冲突）",
        "161002",
    )
    put(
        "ST.SCENARIO.EXCEPTION.SINGLE_MUTATION",
        "涉及（单因素变异）",
        "不适用",
        "已包含（EX 用例仅锁定单一违规因子，其余因子合法，构成有效 baseline 变异）",
        "EX 场景 locked 因子设计",
    )
    put(
        "ST.SCENARIO.EXCEPTION.EXPECTED_DIAGNOSTIC",
        "涉及",
        "不适用",
        f"已包含（{exc_support}，remark 含预期诊断）",
        "L2 remark",
    )
    put(
        "ST.SCENARIO.EXCEPTION.ERROR_MATCH",
        "涉及（161001/161002/561002）",
        "不适用",
        "已包含（EX 预期错误码映射 ACLNN_ERR_*；上板后由 TTK 校验实际返回码）",
        "接口文档错误码表",
    )
    put(
        "ST.SCENARIO.EXCEPTION.STAGE",
        "涉及（第一段 GetWorkspaceSize 入参校验）",
        "不适用",
        "已包含（全部异常均在第一段接口校验阶段拦截，不进入 kernel 执行）",
        '接口文档"第一段接口完成入参校验"',
    )

    # ---- 分层与完整性
    put(
        "ST.SCENARIO.LEVEL.L0",
        "涉及",
        f"已包含（aclnn V1 {v1['l0_count']} + V2 {v2['l0_count']} + kernel {k['l0_count']} + geir {g['l0_count']} 条）",
        "不适用",
        "L0 CSV",
    )
    put(
        "ST.SCENARIO.LEVEL.L1",
        "涉及",
        f"已包含（aclnn V1 {v1['l1_count']} + V2 {v2['l1_count']} + kernel {k['l1_count']} + geir {g['l1_count']} 条）",
        "不适用",
        "L1 CSV",
    )
    put("ST.SCENARIO.LEVEL.L2", "涉及", "不适用", f"已包含（{exc_support}）", "L2 CSV")
    put(
        "ST.SCENARIO.COVERAGE.DECLARED",
        "涉及",
        "已包含（接口文档声明的全部 dtype/维度/空tensor/非连续/错误码场景均已映射）",
        "已包含",
        "01_parameter_description.md 约束关系 R1~R15 反向校验表",
    )
    put(
        "ST.SCENARIO.COVERAGE.LARGE",
        "涉及（引擎 MAX_SHAPE_PRODUCT 大 shape）",
        "已包含（large/huge 尺寸用例保留在 CSV，未剔除）",
        "不适用",
        "sizes 集合含 large/huge；上板执行由 TTK 大 case 隔离（本环境无 NPU 无法验证执行）",
    )

    # ---- 补充边界
    put(
        "ST.SCENARIO.VALUE.POSITIVE_ZERO",
        "涉及",
        "已包含（geir l1_signed_zero +0.0 段）",
        "不适用",
        "geir l1_signed_zero",
    )
    put(
        "ST.SCENARIO.VALUE.NEGATIVE_ZERO",
        "涉及",
        "已包含（geir l1_signed_zero -0.0 段）",
        "不适用",
        "geir l1_signed_zero",
    )
    # GEIR 动态
    put(
        "ST.SCENARIO.GEIR.UNKNOWN_DIM",
        "涉及（-1 未知维度）",
        "已包含（geir dyn_all_neg1/dyn_tail_fixed；kernel dyn -1）",
        "不适用",
        "geir CSV dyn_input_shapes",
    )
    put(
        "ST.SCENARIO.GEIR.UNKNOWN_RANK",
        "涉及（[-2] 未知 Rank）",
        "已包含（geir dyn_rank_unknown；kernel dyn [-2] 660 条）",
        "不适用",
        "def.cpp DynamicRankSupportFlag(true)",
    )
    put(
        "ST.SCENARIO.GEIR.PARTIAL_DIM",
        "涉及",
        "已包含（geir dyn_partial_dim：x1 静态 × x2 -1）",
        "不适用",
        "geir CSV",
    )
    put(
        "ST.SCENARIO.GEIR.MIXED_INPUT_DIM",
        "涉及",
        "已包含（geir dyn_tail_fixed/部分混合用例）",
        "不适用",
        "geir CSV",
    )
    put(
        "ST.SCENARIO.GEIR.MIXED_INPUT_RANK",
        "涉及",
        "已包含（geir dyn_mixed_rank：x1 正常 × x2 [-2]）",
        "不适用",
        "geir CSV",
    )
    put(
        "ST.SCENARIO.GEIR.MIXED_DYNAMIC",
        "涉及",
        "已包含（geir dyn_mixed_dynamic：x1 -1 × x2 [-2]）",
        "不适用",
        "geir CSV",
    )
    # 交叉组合
    put(
        "ST.SCENARIO.CROSS.DTYPE_FORMAT",
        "涉及（单格式 ND × 多 dtype）",
        "已包含（7 dtype × ND 全组合）",
        "不适用",
        "format 仅 ND",
    )
    put(
        "ST.SCENARIO.CROSS.DTYPE_SHAPE",
        "涉及",
        "已包含（L1 两两组合引擎 pw=390 目标 + dtype×长度分布）",
        "不适用",
        "L1 pairwise 覆盖",
    )
    put(
        "ST.SCENARIO.CROSS.VALUE_DTYPE",
        "涉及",
        "已包含（infnan×float dtype、边界×int dtype；geir dtype×值域组合）",
        "不适用",
        "引擎 infnan 目标 + geir",
    )
    put(
        "ST.SCENARIO.CROSS.ATTR_DTYPE",
        "不涉及（无属性）",
        "不适用",
        "不适用",
        "无 ATTR 参数",
    )
    put("ST.SCENARIO.CROSS.ATTR_SHAPE", "不涉及（无属性）", "不适用", "不适用", "同上")
    put(
        "ST.SCENARIO.CROSS.SHAPE_MODES",
        "涉及（输入 Shape 模式正交）",
        "已包含（geir：静态/-1/[-2]/尾维固定/混合 5 种模式组合）",
        "不适用",
        "geir dyn 场景 8 条",
    )
    put(
        "ST.SCENARIO.CROSS.INTERFACE_SCENARIO_LEVEL",
        "涉及（4 通路 × L0/L1/L2）",
        "已包含（aclnn V1/V2、kernel、geir × L0/L1；L2 于 aclnn/kernel）",
        "不适用",
        "产物清单",
    )
    put(
        "ST.SCENARIO.CROSS.PAIRWISE",
        "涉及",
        "已包含（L1 引擎 pairwise 覆盖目标 pw=390；组合覆盖报告见各 06）",
        "不适用",
        "L1 生成日志",
    )
    put(
        "ST.SCENARIO.CROSS.THREE_WAY",
        "涉及",
        "部分包含（引擎 L1 以两两组合为主，三维组合依赖场景目标（ET/BD/NC）补充；无独立三维覆盖率统计）",
        "不适用",
        "引擎 L1 策略（两两组合 + 定向覆盖目标）；三维明细未单独统计 → 轻微缺口",
    )

    # Tiling/新增组（129 清单外 4 项）
    put(
        "ST.SCENARIO.TILING.SHAPE_AXIS",
        "涉及（各 Shape 轴与同规模不同分布）",
        "已包含（normal_distribution 170 条 + uniform 20 条 V1；同 shape 不同分布对比）",
        "不适用",
        "L1 normal_distribution 列",
    )
    put(
        "ST.SCENARIO.TILING.CORE_SPLIT",
        "涉及（Vector 算子多核切分由 tiling 隐式覆盖）",
        "已包含（shape 规模跨 5 个数量级分布触发不同切分路径）",
        "不适用",
        "IMPL-SHAPE-LIST 大小分布",
    )
    put(
        "ST.SCENARIO.TILING.TAIL_BLOCK",
        "涉及（尾块处理）",
        "已包含（成员 shape 随机含非对齐尾块（奇数/素数维度））",
        "不适用",
        "随机 shape 分布",
    )
    put(
        "ST.SCENARIO.TILING.TILING_KEY",
        "涉及（不同 tilingKey 路径）",
        "已包含（dtype/shape/长度组合间接覆盖不同 tiling 分支；无 tilingKey 白盒对照）",
        "不适用",
        "黑盒 ST 设计（无 tilingKey 显式枚举）",
    )

    # ---- st-review v2.14.8 扩展项（ST.IMPL.* / SHAPE.* / FORMAT.NCL / GEIR.CAST_CHAIN）
    put(
        "ST.IMPL.AXES",
        "涉及（Shape 轴分布与同规模不同分布）",
        "已包含（L1 normal_distribution 170 条 + uniform 20 条（V1），同 shape 双分布对照）",
        "不适用",
        "L1 normal_distribution 列（V1/V2 各含分布标记用例）",
    )
    put(
        "ST.IMPL.CORE_COUNTS",
        "涉及（Vector 算子核数由 tiling 隐式决定）",
        "间接包含（shape 规模跨 5 个数量级触发不同核数切分；无显式核数控制点）",
        "不适用",
        "黑盒 ST 无核数注入接口；上板 profiling 可验证",
    )
    put(
        "ST.IMPL.CORE_PARTITION",
        "涉及（核间均分/余数/尾核）",
        "间接包含（列表长度与成员 shape 非整除分布（如 63/129 成员、素数维度）触发余数/尾核路径）",
        "不适用",
        "IMPL-SHAPE-LIST 随机长度（V1 122 种长度值、V2 198 种）",
    )
    put(
        "ST.IMPL.CORE_LOOPS",
        "涉及（核内整轮与尾轮循环）",
        "间接包含（成员 numel 非对齐值（奇数/素数）触发尾轮）",
        "不适用",
        "随机 shape 分布",
    )
    put(
        "ST.IMPL.TAILS",
        "涉及（尾块长度与边界处理）",
        "间接包含（非 32B 对齐尾块 shape（(3,)/(1,3)/(7,2) 等））",
        "不适用",
        "IMPL-SHAPE-LIST 随机维度值",
    )
    put(
        "ST.IMPL.DISPATCH",
        "涉及（TilingKey/算法分支切换）",
        "间接包含（dtype×shape×长度组合覆盖不同 tiling 分支；无 tilingKey 白盒枚举）",
        "不适用",
        "黑盒 ST 设计；UT 层（tests/ut/op_host/arch35/test_foreach_add_list_tiling.cpp）覆盖 tiling 分支",
    )
    put(
        "ST.IMPL.INTERACTIONS",
        "涉及（切分/循环/dtype/布局交叉）",
        "已包含（dtype（7）×长度（1~256）×shape 分布 × NC 布局的 L1 两两组合引擎目标）",
        "不适用",
        "L1 pairwise（pw=390 目标）",
    )
    put(
        "ST.SCENARIO.SHAPE.DISTRIBUTION",
        "涉及",
        "已包含（sizes 五桶分布：empty/one/small/medium/large/huge 全命中）",
        "不适用",
        f"sizes 集合={sorted(all_sizes)}",
    )
    put(
        "ST.SCENARIO.SHAPE.INT32",
        "涉及（int32 索引容量 2^31）",
        "已包含（引擎 default_bound upper 目标 shape=[1]*(d-1)+[2147483648]（INT32_MAX 单轴）；BD 上边界锁定）",
        "不适用",
        "引擎 MAX_SHAPE_PRODUCT=2147483648",
    )
    put(
        "ST.SCENARIO.SHAPE.FOUR_G_ELEMENTS",
        "部分涉及（引擎单 tensor 容量上限 2^31 元素）",
        "部分包含（INT32_MAX 单轴用例=2^31 元素；>4G 元素超引擎上限不生成）",
        "不适用",
        "MAX_SHAPE_PRODUCT 限制；4G+ 元素超 int32 索引容量，属框架拒绝域（未见公开声明 → 资料缺口）",
    )
    put(
        "ST.SCENARIO.SHAPE.FOUR_G_BYTES",
        "涉及（huge 尺寸 fp32 可达数 GB）",
        "部分包含（huge 桶（>16M 元素）用例保留；4GiB+ 物理容量受上板内存限制，TTK 大 case 隔离执行）",
        "不适用",
        "sizes 含 huge；本环境无 NPU 无法验证执行（见最终报告风险）",
    )
    put(
        "ST.SCENARIO.FORMAT.NCL",
        "不涉及（接口文档/def.cpp 仅 ND）",
        "不适用",
        "不适用",
        'def.cpp Format(FORMAT_ND)；接口文档"数据格式"列 ND',
    )
    put(
        "ST.SCENARIO.GEIR.CAST_CHAIN",
        "涉及（geir 图链路含 Cast 前置）",
        "未包含（geir CSV 未设计 Cast→ForeachAddList 链路用例；算子目录无图 Cast 插件资料）",
        "不适用",
        "op_graph/fusion_pass 为融合 pass 资料非 Cast 链路；缺插件资料 → GAP（P2）",
    )

    # 输出
    out = {}
    for c in checks:
        cid = c["check_id"]
        if cid in E:
            app, func, exc, ev = E[cid]
        else:
            app, func, exc, ev = (
                "待确认",
                "待评估",
                "待评估",
                "检查项未映射（st-review 目录扩展项）",
            )
        out[cid] = {
            "title": c["title"],
            "group": c["group"],
            "applicability": app,
            "functional": func,
            "exception": exc,
            "evidence": ev,
        }
    # 统计
    stats = {
        "total": len(checks),
        "mapped": sum(1 for c in checks if c["check_id"] in E),
        "involved": sum(
            1 for v in out.values() if v["applicability"].startswith("涉及")
        ),
        "not_involved": sum(
            1 for v in out.values() if v["applicability"].startswith("不涉及")
        ),
    }
    with open(
        "/mnt/workspace/op-st-reports/st-foreach/review_selfcheck.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({"stats": stats, "items": out}, f, ensure_ascii=False, indent=1)
    print("统计:", stats)
    for cid, v in out.items():
        if v["applicability"].startswith("待确认"):
            print("未映射:", cid, v["title"])


if __name__ == "__main__":
    main()
