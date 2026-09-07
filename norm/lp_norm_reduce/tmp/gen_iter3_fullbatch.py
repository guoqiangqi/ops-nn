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
迭代三 B 轨道：TTK CSV 扩全量生成器。

输入: tests/st/testcases/{l0,l1,l2}_test_cases.csv（设计池 46+606+9）
      tests/ttk/ttk_kernel_lp_norm_reduce.csv（现有 202 行，字节级保留）
输出: tests/ttk/ttk_kernel_lp_norm_reduce.csv 就地扩展为 661 行全量批次
      （L0 46 + L1 606 + L2 9 全部落 TTK 执行集；L2 #1-#4 报错档维持
       is_enabled=False 留档，#5-#9 启用为预期契约拒绝证据行）

映射依据: TEST.md §12.3 迭代三批次（L1 全量 + L2 + GEIR 样例）；
          PLAN.md iterations[3].wave1.b。
容差列: 与 spec.yaml numerical_tolerance.per_dtype 一致（设计池逐行带入）。
"""

import ast
import csv
from collections import Counter

BASE = "/workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tests"
TTK_CSV = f"{BASE}/ttk/ttk_kernel_lp_norm_reduce.csv"
POOLS = {
    "L0": f"{BASE}/st/testcases/lp_norm_reduce_l0_test_cases.csv",
    "L1": f"{BASE}/st/testcases/lp_norm_reduce_l1_test_cases.csv",
    "L2": f"{BASE}/st/testcases/lp_norm_reduce_l2_test_cases.csv",
}

# ---------- 工具 ----------


def q(v):
    """TTK CSV 字段引号规则（与既有行一致：元组/字典/remark 强制双引号，纯标量不加）。"""
    if v is None or v == "":
        return ""
    if '"' in v:
        v = v.replace('"', '""')
    return f'"{v}"'


def parse_attrs(s):
    s = (s or "").strip()
    if not s or s == "{}":
        return {}
    return ast.literal_eval(s)


BRANCH = {
    2147483647: "P_INF",
    -2147483648: "P_NINF",
    0: "P0",
    1: "P1",
    2: "P2",
    3: "P3",
}
VR_TAG = {
    "((-100,100,),)": "",
    "((2.5,2.5,),)": " 定值2.5",
    "((1.5,1.5,),)": " 定值1.5",
    "((-2.5,-2.5,),)": " 定值-2.5",
    "((2.0,2.0,),)": " 定值2.0",
    "((0,0,),)": " 全零",
    "((-100,100,nan,),)": " NaN必现",
    "((-100,100,inf,-inf,),)": " ±inf必现",
    "((60000.0,60000.0,),)": " fp16上溢60000",
}
DTYPE_TAG = {
    "('float16',)": "fp16",
    "('float32',)": "fp32",
    "('bfloat16',)": "bf16",
    "('int32',)": "int32",
    "('float64',)": "fp64",
}


def semantic(row):
    """从行配置派生语义摘要（设计 remark 为空时兜底）。"""
    a = parse_attrs(row["attributes"])
    p = a.get("p", 2)
    br = BRANCH.get(p, f"P_OTHER(p={p})")
    if "p" not in a and p == 2:
        br = "P2(默认)"
    dt = DTYPE_TAG.get(row["input_dtypes"], row["input_dtypes"])
    sh = row["input_shapes"].strip('"')  # ((2,3,),) → 去外层包裹显示
    sh = sh[2:-3] if sh.endswith(",),)") else sh  # (2,3,)
    axes = a.get("axes")
    ax_tag = "全轴" if axes in (None, [], ()) else f"ax{list(axes)}"
    kd = " keepdim" if a.get("keepdim") is True else ""
    vr = VR_TAG.get(row["input_data_ranges"], "")
    return f"{br}×{dt} ({sh}){ax_tag}{kd}{vr}".strip()


def build_remark(lvl, idx, row):
    design_rem = (row.get("remark") or "").strip()
    if lvl == "L2":
        # 预期契约拒绝行（TEST.md §12.2: 执行报错=通过）；TTK 无 error 断言，
        # FAIL 即预期证据，非真失败 —— remark 显式声明，供报告分诊引用。
        return (
            f"iter3全量L2: {design_rem}; 预期契约拒绝, TTK FAIL/报错即预期证据"
            f"(执行报错=通过, TEST.md §12.2); 源=L2#{idx}"
        )
    if design_rem:
        return f"iter3全量: {design_rem}; 源={lvl}#{idx}"
    return f"iter3全量: {semantic(row)}; 源={lvl}#{idx}"


# ---------- 主流程 ----------


def main():
    # 1) 现有 TTK 行：raw 行字节级保留（含表头）
    with open(TTK_CSV, encoding="utf-8") as f:
        raw_lines = f.read().splitlines()
    raw_lines[0]  # 表头保留于 raw 行
    with open(TTK_CSV, encoding="utf-8") as f:
        exist_rows = list(csv.DictReader(f))
    exist_names = {r["testcase_name"] for r in exist_rows}
    print(
        f"现有 TTK 行: {len(exist_rows)}（含禁用 {sum(1 for r in exist_rows if r['is_enabled'] == 'False')}）"
    )

    # 2) 设计池 → 缺口行（保持池内顺序）
    new_rows, recon = [], []
    for lvl in ("L0", "L1", "L2"):
        with open(POOLS[lvl], encoding="utf-8") as f:
            pool = list(csv.DictReader(f))
        miss = [
            (i + 1, r)
            for i, r in enumerate(pool)
            if r["testcase_name"] not in exist_names
        ]
        # 去重保护：设计池自身重名检查
        names = [r["testcase_name"] for r in pool]
        dup = [n for n, c in Counter(names).items() if c > 1]
        assert not dup, f"{lvl} 设计池存在重名: {dup}"
        for idx, r in miss:
            is_enabled = ""  # 默认 True；仅 L2#1-#4 报错档 False（已在现有行中）
            line = ",".join(
                [
                    r["testcase_name"],
                    r["op_name"],
                    q(r["input_shapes"]),
                    q(r["input_dtypes"]),
                    q(r["input_formats"]),
                    q(r["output_shapes"]),
                    q(r["output_dtypes"]),
                    q(r["output_formats"]),
                    q(r["attributes"]),
                    q(r["input_data_ranges"]),
                    q(r["precision_tolerances"]),
                    r["absolute_precision"],
                    is_enabled,
                    q(build_remark(lvl, idx, r)),
                ]
            )
            new_rows.append(line)
        recon.append((lvl, len(pool), len(pool) - len(miss), len(miss)))
        print(
            f"{lvl}: 池 {len(pool)} | 已在 TTK {len(pool) - len(miss)} | 新增 {len(miss)}"
        )

    # 3) 容差一致性校验（spec numerical_tolerance.per_dtype）
    #    豁免：L2 预期报错行（设计池原始口径不填容差——预期被契约拒绝，
    #    执行到不了精度比对，TEST.md §6.3 设计即如此）
    TOL = {
        "('float16',)": "((0.001,0.001),)",
        "('bfloat16',)": "((0.005,0.005),)",
        "('float32',)": "((0.0001,0.0001),)",
    }
    bad = 0
    for line in new_rows:
        fields = next(csv.reader([line]))
        dt, tol, rem = fields[3], fields[10], fields[13]
        is_expected_err = "预期契约拒绝" in rem
        if is_expected_err:
            continue  # 预期报错行容差列按设计池原样（空），不做 dtype 对账
        if dt in TOL and tol != TOL[dt]:
            bad += 1
            print(f"  [容差不符] {fields[0]}: {dt} tol={tol}")
        if dt in ("('int32',)", "('float64',)") and tol != "":
            bad += 1
            print(f"  [容差应空] {fields[0]}")
    print(f"容差校验: {'OK' if bad == 0 else f'{bad} 行不符'}")
    assert bad == 0

    # 4) 落盘（就地扩展：原行不动 + 追加）
    with open(TTK_CSV, "a", encoding="utf-8", newline="\n") as f:
        for line in new_rows:
            f.write(line + "\n")

    total = len(exist_rows) + len(new_rows)
    print(
        f"\n扩展完成: {len(exist_rows)} + {len(new_rows)} = {total} 行（预期 661 = L0 46 + L1 606 + L2 9）"
    )
    assert total == 46 + 606 + 9, "总数对账失败"


if __name__ == "__main__":
    main()
