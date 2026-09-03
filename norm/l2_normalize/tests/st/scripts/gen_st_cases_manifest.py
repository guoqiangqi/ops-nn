#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
生成 ST 用例统一清单 st_cases_manifest.tsv（迭代二：L0/L1/L2/probe 四级全量）。

输入（真值源，ascendc-st-design 交付 CSV）：
    tests/st/testcases/l2_normalize_{l0,l1,l2}_test_cases.csv + tests/st/probe_cases/l2_normalize_probe_test_cases.csv

输出（TAB 分隔，供 C++ 测试 test_geir_l2_normalize.cpp 逐行解析；无引号转义）：
    列: name  kind  dtype  rank  dims  axis  eps  lo  hi  enabled  expect_error  typical_dims  remark

规则：
  * kind ∈ {l0, l1, l2, probe}
  * dims/axis/typical_dims 为逗号分隔整数；axis 可为空串（空 axis 不归约）
  * eps/lo/hi 以 %.17g 输出（IEEE 双精度可往返）；属性整体省略 → axis 空 / eps 1e-4
  * dyn_*（is_enabled=0）行：dims 含 -1 动态维，typical_dims 从 remark 的
    `typical=(...)` 提取（Mock/golden 链路按 typical shape 计算golden；GEIR 动态
    模式执行由 TTK GEIR 承担，另行 pending）
  * expect_error 从 L2 remark 的 `expect_error:<code>` 提取（负向断言真值）
  * probe 9 行原样登记（enabled=0，无 golden 断言，spec pending_device_probe 治理）
"""

import argparse
import csv
import os
import re
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TC_DIR = os.path.join(_SCRIPT_DIR, "..", "testcases")
# probe 探测用例不进黑盒分级口径（workflow validator 只认 L0/L1/L2 CSV），单独目录存放
_PROBE_DIR = os.path.join(_SCRIPT_DIR, "..", "probe_cases")

_LEVELS = ("l0", "l1", "l2", "probe")
_DEFAULT_OUT = os.path.join(_SCRIPT_DIR, "..", "build-mock", "st_cases_manifest.tsv")

_TYPICAL_RE = re.compile(r"typical=\(([^)]*)\)")
_EXPECT_ERR_RE = re.compile(r"expect_error:([a-z_]+)")

# probe 行的值域/eps 含裸 nan/inf/-inf/NaN/Infinity（探测 stimulus），ast.literal_eval
# 不接受名字节点 —— 用受限命名空间的 eval 解析（CSV 为本仓 ascendc-st-design 交付件）
_EVAL_GLOBALS = {"__builtins__": {}}
_EVAL_NAMES = {
    "nan": float("nan"),
    "NaN": float("nan"),
    "inf": float("inf"),
    "Infinity": float("inf"),
    "-Infinity": -float("inf"),
}


def _safe_eval(expr):
    return eval(expr, _EVAL_GLOBALS, dict(_EVAL_NAMES))  # noqa: S307 (受控输入)


def _parse_row(row, kind):
    name = row["testcase_name"]
    shapes = _safe_eval(row["tensor_view_shapes"])
    shape = tuple(int(d) for d in shapes[0])
    dtype = _safe_eval(row["tensor_dtypes"])[0]
    ranges = _safe_eval(row["input_data_ranges"])
    lo, hi = float(ranges[0][0]), float(ranges[0][1])
    attr_raw = row.get("attributes", "").strip()
    if attr_raw:
        attrs = _safe_eval(attr_raw)
        axis = tuple(int(a) for a in attrs.get("axis", []))
        eps = float(attrs.get("eps", 1e-4))
    else:  # 属性整体省略 → REG_OP 默认 axis={}/eps=1e-4
        axis, eps = (), 1e-4
    enabled = str(row.get("is_enabled", "0")).strip()
    remark = row.get("remark", "").replace("\t", " ").strip()

    # 动态 shape：typical=(...) 提取（GEIR 动态维的典型 shape）
    typical = ()
    m = _TYPICAL_RE.search(remark)
    if m:
        typical = tuple(int(t.strip()) for t in m.group(1).split(",") if t.strip())

    # L2 负向期望错误码
    expect_error = ""
    m = _EXPECT_ERR_RE.search(remark)
    if m:
        expect_error = m.group(1)

    return {
        "name": name,
        "kind": kind,
        "dtype": dtype,
        "rank": len(shape),
        "dims": shape,
        "axis": axis,
        "eps": eps,
        "lo": lo,
        "hi": hi,
        "enabled": enabled,
        "expect_error": expect_error,
        "typical": typical,
        "remark": remark,
    }


def load_all(testcase_dir):
    rows = []
    for kind in _LEVELS:
        base = _PROBE_DIR if kind == "probe" else testcase_dir
        path = os.path.join(base, "l2_normalize_%s_test_cases.csv" % kind)
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("api_name") != "l2_normalize":
                    continue
                rows.append(_parse_row(row, kind))
    return rows


def main():
    ap = argparse.ArgumentParser(description="生成 ST 用例统一清单（L0/L1/L2/probe）")
    ap.add_argument("--testcases", default=_TC_DIR, help="用例 CSV 目录（真值源）")
    ap.add_argument("--out", default=_DEFAULT_OUT, help="输出 TSV 路径")
    args = ap.parse_args()

    rows = load_all(args.testcases)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write(
            "# name\tkind\tdtype\trank\tdims\taxis\teps\tlo\thi\tenabled\texpect_error\ttypical_dims\tremark\n"
        )
        for r in rows:
            f.write(
                "\t".join(
                    [
                        r["name"],
                        r["kind"],
                        r["dtype"],
                        str(r["rank"]),
                        ",".join(str(d) for d in r["dims"]),
                        ",".join(str(a) for a in r["axis"]),
                        "%.17g" % r["eps"],
                        "%.17g" % r["lo"],
                        "%.17g" % r["hi"],
                        r["enabled"],
                        r["expect_error"],
                        ",".join(str(d) for d in r["typical"]),
                        r["remark"],
                    ]
                )
                + "\n"
            )

    # ---- 汇总统计 ----
    from collections import Counter

    by_kind = Counter(r["kind"] for r in rows)
    dyn = [r["name"] for r in rows if r["kind"] == "l1" and r["enabled"] == "0"]
    print("=" * 78)
    print("ST 用例统一清单生成: %s" % os.path.abspath(args.out))
    print("  分级: %s" % ", ".join("%s=%d" % (k, by_kind.get(k, 0)) for k in _LEVELS))
    print(
        "  L1 禁用行（dyn_* GEIR 动态模式）: %d 条 -> %s" % (len(dyn), ", ".join(dyn))
    )
    print("  L2 负向: %d 条（expect_error 断言）" % by_kind.get("l2", 0))
    print(
        "  probe 登记: %d 条（is_enabled=0，无 golden 断言）" % by_kind.get("probe", 0)
    )
    # 治理红线自检：probe 行必须全部禁用且无 expect_error/golden 语义
    bad_probe = [
        r["name"]
        for r in rows
        if r["kind"] == "probe" and (r["enabled"] != "0" or r["expect_error"])
    ]
    if bad_probe:
        print(
            "  [ERROR] probe 治理红线违规（enabled/expect_error 非空）: %s" % bad_probe
        )
        return 1
    print("  probe 治理自检: 全部 is_enabled=0 且无错误断言 [PASS]")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
