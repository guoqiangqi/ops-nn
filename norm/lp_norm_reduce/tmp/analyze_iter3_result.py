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

"""
迭代三 B 轨道：TTK 全量批次结果分析。

输入: tests/reports/ttk_kernel_iter3_result.csv（真机执行结果）
      tests/ttk/ttk_kernel_lp_norm_reduce.csv（全量用例集，含 remark/配置）
输出: 分维度统计（dtype×分支矩阵 / 边界族 / 规模路径）+ 失败分诊
      （L2 预期契约拒绝 vs 真失败，真失败按 precision-troubleshooting 联合判据）
"""

import ast
import csv
import re
from collections import Counter, defaultdict

OP = "/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce"
RESULT = f"{OP}/tests/reports/ttk_kernel_iter3_result.csv"
CASES = f"{OP}/tests/ttk/ttk_kernel_lp_norm_reduce.csv"

BRANCH = {
    2147483647: "P_INF",
    -2147483648: "P_NINF",
    0: "P0",
    1: "P1",
    2: "P2",
    3: "P3",
}
DTYPE = {
    "('float16',)": "fp16",
    "('float32',)": "fp32",
    "('bfloat16',)": "bf16",
    "('int32',)": "int32",
    "('float64',)": "fp64",
}

# spec 边界/极端锚定族（TEST.md §7）
FAMILY_PAT = [
    ("b1", re.compile(r"_len1_b1\b|_b1_")),
    ("b2", re.compile(r"_0d_b2\b|_b2_")),
    ("b3", re.compile(r"_b3\b|_b3_")),
    ("b6", re.compile(r"_b6\b|_b6_")),
    ("b8", re.compile(r"_b8\b|_b8_")),
    ("b8c", re.compile(r"_b8c_")),
    ("b9", re.compile(r"_b9\b|_b9_")),
    ("b10", re.compile(r"_kd_b10\b|_b10_")),
    ("b11", re.compile(r"_full_b11\b|_b11_")),
    ("b12", re.compile(r"_b12\b|_b12_")),
    ("b13", re.compile(r"_b13\b|_b13_")),
    ("b14", re.compile(r"_b14\b|_b14_")),
    ("b15", re.compile(r"_b15\b|_b15_")),
    ("b16", re.compile(r"_b16\b|_b16_")),
    ("b17", re.compile(r"_b17\b|_b17_")),
    ("e1", re.compile(r"_e1\b|_e1_")),
    ("e2", re.compile(r"_e2\b|_e2_")),
    ("e3", re.compile(r"_e3\b|_e3_")),
    ("e4", re.compile(r"_e4\b|_e4_")),
    ("e5", re.compile(r"_e5\b|_e5_")),
]


def classify(row):
    """从用例行派生 (dtype, branch, families, scale_path)。"""
    attrs = (
        ast.literal_eval(row["attributes"])
        if row["attributes"] not in ("", "{}")
        else {}
    )
    p = attrs.get("p", 2)
    branch = BRANCH.get(p, "P_OTHER")
    name = row["testcase_name"]
    fams = [f for f, pat in FAMILY_PAT if pat.search(name)]
    sh = row["input_shapes"]
    scale = "常规"
    if "16777216" in sh:
        scale = "group两阶段16M"
    elif "1048576" in sh:
        scale = "group分载1M"
    elif "65536" in sh:
        scale = "大R分载64K"
    elif "128,512" in sh:
        scale = "大A多核128x512"
    elif "100,100" in sh:
        scale = "多核100x100"
    if re.search(r"_ep[017]_", name):
        fams.append("epsilon变体")
    if "vinf" in name:
        fams.append("vinf±inf必现")
    return DTYPE.get(row["input_dtypes"], row["input_dtypes"]), branch, fams, scale


def main():
    res = {r["testcase_name"]: r for r in csv.DictReader(open(RESULT))}
    cases = list(csv.DictReader(open(CASES)))
    enabled = [r for r in cases if r["is_enabled"] != "False"]
    disabled = [r for r in cases if r["is_enabled"] == "False"]

    print(
        f"结果集: {len(res)} 条 | 用例集: {len(cases)}（启用 {len(enabled)} / 禁用 {len(disabled)}）"
    )
    missing = [r["testcase_name"] for r in enabled if r["testcase_name"] not in res]
    if missing:
        print(f"[警告] 启用未出结果 {len(missing)}: {missing[:5]}")

    # ---- 1) 总通过率（区分 L2 预期契约拒绝） ----
    l2_expected = {r["testcase_name"] for r in enabled if "预期契约拒绝" in r["remark"]}
    real_pool = [r for r in enabled if r["testcase_name"] not in l2_expected]
    st = Counter(
        res[r["testcase_name"]]["precision_status"]
        for r in enabled
        if r["testcase_name"] in res
    )
    print(f"\n[1] 总体: {dict(st)}；启用 {len(enabled)}，出结果 {len(res)}")
    print(f"    - L2 预期契约拒绝行（FAIL=预期证据）: {len(l2_expected)} 条")
    for n in sorted(l2_expected):
        r = res.get(n, {})
        print(
            f"        {n}: precision={r.get('precision_status')} bin_compile={r.get('bin_compile_s')} bin_gold={r.get('bin_precision')}"
        )
    rp = Counter(
        res[r["testcase_name"]]["precision_status"]
        for r in real_pool
        if r["testcase_name"] in res
    )
    print(
        f"    - 正常功能行（L0+L1 全量）: {dict(rp)}，通过率 {rp.get('PASS', 0)}/{sum(rp.values())}"
        f" = {100 * rp.get('PASS', 0) / max(1, sum(rp.values())):.2f}%"
    )

    # ---- 2) dtype × 分支矩阵（正常功能行） ----
    print("\n[2] dtype × 分支矩阵（L0+L1 全量口径）:")
    mat = defaultdict(Counter)
    for r in real_pool:
        if r["testcase_name"] not in res:
            continue
        dt, br, _, _ = classify(r)
        mat[br][dt] += 1
        mat[br]["_fail"] += res[r["testcase_name"]]["precision_status"] != "PASS"
    dts = ["fp16", "fp32", "bf16"]
    print(
        f"    {'分支':<8}" + "".join(f"{d:>8}" for d in dts) + f"{'合计':>8}{'FAIL':>7}"
    )
    for br in ["P_INF", "P_NINF", "P0", "P1", "P2", "P3", "P_OTHER"]:
        row = mat.get(br, Counter())
        tot = sum(row[d] for d in dts)
        print(
            f"    {br:<8}"
            + "".join(f"{row[d]:>8}" for d in dts)
            + f"{tot:>8}{row['_fail']:>7}"
        )
    tot_all = sum(mat[br][d] for br in mat for d in dts)
    print(
        f"    {'合计':<8}"
        + "".join(f"{sum(mat[br][d] for br in mat):>8}" for d in dts)
        + f"{tot_all:>8}"
    )

    # ---- 3) 边界/极端锚定族 ----
    print("\n[3] spec 边界/极端锚定族（TEST.md §7，b8c 全 6 组 + epsilon + vinf）:")
    fam_stat = defaultdict(lambda: [0, 0])
    for r in enabled:
        if r["testcase_name"] not in res:
            continue
        _, _, fams, _ = classify(r)
        ok = res[r["testcase_name"]]["precision_status"] == "PASS"
        for f in fams:
            fam_stat[f][0] += 1
            fam_stat[f][1] += 0 if ok else 1
    for f in [
        "b1",
        "b2",
        "b3",
        "b6",
        "b8",
        "b8c",
        "b9",
        "b10",
        "b11",
        "b12",
        "b13",
        "b14",
        "b15",
        "b16",
        "b17",
        "e1",
        "e2",
        "e3",
        "e4",
        "e5",
        "epsilon变体",
        "vinf±inf必现",
    ]:
        if f in fam_stat:
            n, bad = fam_stat[f]
            print(f"    {f:<10} {n:>4} 例，FAIL {bad}")

    # ---- 4) 规模/路径分布 ----
    print("\n[4] 规模/路径分布:")
    sc_stat = defaultdict(lambda: [0, 0])
    for r in enabled:
        if r["testcase_name"] not in res:
            continue
        _, _, _, sc = classify(r)
        ok = res[r["testcase_name"]]["precision_status"] == "PASS"
        sc_stat[sc][0] += 1
        sc_stat[sc][1] += 0 if ok else 1
    for sc, (n, bad) in sorted(sc_stat.items(), key=lambda x: -x[1][0]):
        print(f"    {sc:<18} {n:>4} 例，FAIL {bad}")

    # ---- 5) binary 命中 / 内存越界 ----
    bm = Counter(
        res[r["testcase_name"]]["bin_compile_s"]
        for r in enabled
        if r["testcase_name"] in res
    )
    mo = Counter(
        res[r["testcase_name"]]["memory_oob_status"]
        for r in enabled
        if r["testcase_name"] in res
    )
    print(f"\n[5] bin_compile_s: {dict(bm)}（BINARY_MATCH=真实命中部署 .o）")
    print(f"    memory_oob_status: {dict(mo)}")

    # ---- 6) 失败明细与分诊 ----
    fails = [
        r
        for r in enabled
        if r["testcase_name"] in res
        and res[r["testcase_name"]]["precision_status"] != "PASS"
    ]
    print(f"\n[6] 失败明细（{len(fails)} 条）与分诊:")
    real_fails = []
    for r in fails:
        n = r["testcase_name"]
        rr = res[n]
        if n in l2_expected:
            print(
                f"    [预期契约拒绝] {n}: bin_compile={rr['bin_compile_s']} → 契约域外被拒，符合 TEST.md §6.3 预期"
            )
        else:
            real_fails.append((r, rr))
            print(
                f"    [真失败候选] {n}: precision={rr['precision_status']} bin_gold={rr['bin_precision']} "
                f"mere/mare={rr.get('precision_metrics', '')[:80]}"
            )
    if not real_fails:
        print("    → 无真失败（全部 FAIL 均为 L2 预期契约拒绝行）")
    print(
        f"\n结论: 真失败 {len(real_fails)} 条 / 预期契约拒绝 {len(fails) - len(real_fails)} 条"
    )


if __name__ == "__main__":
    main()
