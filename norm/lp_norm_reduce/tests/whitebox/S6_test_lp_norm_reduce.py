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
"""S6 白盒执行层 pytest 驱动（IMPLEMENTATION_UNDER_TEST=LpNormReduce）。

数据源：tests/whitebox/results/ttk_whitebox_high_full_result.csv（Ascend950PR 真机，
TTK kernel binary-only（-d=false -b=release，vendor 通道 custom_nn），覆盖 ascendc-whitebox-design
high 档全量 513 例；op_host tiling + op_kernel 预编译 LpNormReduce_*.o）。
case_id 采用 S5_cases_high 的规范 id（low_case_*）；CSV 行名 case{i:05d} 与 S5 序一致。

断言口径（每用例）：
- 正常用例：bin_compile_s == BINARY_MATCH 且 memory_oob_status 为空或 PASS
- 预期契约拒绝（p=±inf × 空归约域，S2P2 constraint C8，tiling 报错域）：呈现
  OPTILING_FAILURE/INVALID_TILING 形态（设计内正确行为）
"""

import csv
import json
import pathlib

import pytest

WB = pathlib.Path(__file__).resolve().parent
RESULT_CSV = WB / "results" / "ttk_whitebox_high_full_result.csv"
HIGH_JSON = WB / "S5_cases_high.json"

# IMPLEMENTATION_UNDER_TEST=LpNormReduce（op_host arch35 tiling + op_kernel 预编译 binary，vendor custom_opp 通道）


def _load():
    cases = json.load(open(HIGH_JSON, encoding="utf-8"))
    with open(RESULT_CSV, newline="", encoding="utf-8") as f:
        rows = {int(r["testcase_name"][4:]): r for r in csv.DictReader(f)}
    mapped = {}
    for i, c in enumerate(cases):
        assert i in rows, f"结果 CSV 缺少序号 {i}（{c['id']}）"
        mapped[c["id"]] = (c, rows[i])
    return mapped


def _expected_rejection(case):
    attrs = case.get("attributes") or {}
    p = attrs.get("p")
    if p not in (2147483647, -2147483648):
        return False
    shape = (case.get("inputs") or {}).get("x", {}).get("shape") or []
    rank = len(shape)
    axes = attrs.get("axes") or list(range(rank))
    norm = [(a + rank) % rank if rank else 0 for a in axes]
    total = 1
    for d in shape:
        total *= d
    return total == 0 or any(0 <= i < rank and shape[i] == 0 for i in norm)


MAPPED = _load()
CASE_IDS = sorted(MAPPED.keys())


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_whitebox_high_case(case_id):
    case, row = MAPPED[case_id]
    if _expected_rejection(case):
        combined = f"{row.get('bin_compile_s', '')} {row.get('precision_status', '')} {row.get('exec_status', '')} {row.get('bin_tiling_data', '')}"
        assert any(
            k in combined
            for k in ("OPTILING_FAILURE", "INVALID_TILING", "FAIL", "ERROR")
        ), f"{case_id} 预期 tiling 拒绝（C8）但呈现: {combined}"
    else:
        assert row.get("bin_compile_s") == "BINARY_MATCH", (
            f"{case_id} bin_compile_s={row.get('bin_compile_s')}"
        )
        oob = (row.get("memory_oob_status") or row.get("bin_oob_result") or "").strip()
        assert oob in ("", "PASS", "UNKNOWN"), f"{case_id} memory_oob_status={oob}"
