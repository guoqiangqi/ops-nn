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
生成 L2Normalize CPU golden 对拍 fixture（迭代一默认 = L0 全部 float16 用例，20 条）。

数据流（TEST.md §6.2 / §9）：
    真值源 CSV（tests/st/testcases/l2_normalize_l0_test_cases.csv）
      → 筛选（dtype ∈ --dtypes，默认 float16；is_enabled == 1）
      → 逐用例：
          seed   = sha256(testcase_name) 前 8 字节（固定，与用例顺序无关，可复现）
          input  = PCG64(seed).uniform(lo, hi, shape) → round-to-nearest-even → float16
          golden = compute_golden_fp64(input, axis, eps)     # 独立参考实现（tests/assets/golden.py）
      → 输出：
          <out>/<name>.input.f16.bin    float16（小端）测试输入
          <out>/<name>.golden.f64.bin   float64（小端）FP64 golden 真值
          <out>/manifest.tsv            元数据（供 C++ 侧核对，防两侧用例表漂移）

manifest.tsv 列（TAB 分隔，首行注释以 # 开头）：
    name  dtype  rank  dims  axis  eps  lo  hi  numel  seed
    * dims / axis 为逗号分隔整数；axis 为空字符串 = 空 axis（不归约）
    * eps / lo / hi 以 %.17g 输出（IEEE 双精度可往返解析）
    * attributes 省略的用例写解析后的默认值（axis 空、eps 1e-4）

C++ 测试（test_geir_l2_normalize.cpp --fixtures <dir>）加载 manifest 后与其内置用例表
逐项核对（name/dtype/rank/dims/axis/eps/值域/元素数），再对拍 golden 数值（阈值 1e-12 相对）。
"""

import argparse
import ast
import csv
import hashlib
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSETS_DIR = os.path.join(_SCRIPT_DIR, "..", "..", "assets")
sys.path.insert(0, _ASSETS_DIR)

from golden import compute_golden_fp64  # noqa: E402  (独立参考实现，路径注入在前)

_DEFAULT_CSV = os.path.join(
    _SCRIPT_DIR, "..", "testcases", "l2_normalize_l0_test_cases.csv"
)


def _seed_from_name(name):
    """用例名派生固定种子（sha256 前 8 字节，big-endian），与 CSV 行序无关。"""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")


def _parse_row(row):
    """解析一行 L0 CSV → 用例字典；不满足筛选条件返回 None。"""
    if row.get("api_name") != "l2_normalize":
        return None
    if str(row.get("is_enabled", "0")).strip() != "1":
        return None
    shapes = ast.literal_eval(row["tensor_view_shapes"])
    shape = tuple(int(d) for d in shapes[0])
    dtypes = ast.literal_eval(row["tensor_dtypes"])
    dtype = dtypes[0]
    ranges = ast.literal_eval(row["input_data_ranges"])
    lo, hi = float(ranges[0][0]), float(ranges[0][1])
    attr_raw = row.get("attributes", "").strip()
    if attr_raw:
        attrs = ast.literal_eval(attr_raw)
        axis = tuple(int(a) for a in attrs.get("axis", []))
        eps = float(attrs.get("eps", 1e-4))
    else:  # 属性整体省略 → REG_OP 默认 axis={}/eps=1e-4
        axis, eps = (), 1e-4
    return {
        "name": row["testcase_name"],
        "dtype": dtype,
        "shape": shape,
        "axis": axis,
        "eps": eps,
        "lo": lo,
        "hi": hi,
        "remark": row.get("remark", ""),
    }


def generate(csv_path, out_dir, dtypes):
    os.makedirs(out_dir, exist_ok=True)
    selected = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            case = _parse_row(row)
            if case is not None and case["dtype"] in dtypes:
                selected.append(case)

    if not selected:
        raise SystemExit(
            "ERROR: CSV 中没有满足筛选条件的用例（dtype=%s, is_enabled=1）"
            % ",".join(dtypes)
        )

    manifest_path = os.path.join(out_dir, "manifest.tsv")
    total_bytes = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        mf.write("# name\tdtype\trank\tdims\taxis\teps\tlo\thi\tnumel\tseed\n")
        for case in selected:
            seed = _seed_from_name(case["name"])
            rng = np.random.default_rng(seed)
            numel = int(np.prod(case["shape"])) if case["shape"] else 1
            raw = rng.uniform(case["lo"], case["hi"], size=case["shape"])
            inp = raw.astype(np.float16)  # round-to-nearest-even → 输入即 fp16 可表示值
            gold = compute_golden_fp64(
                inp.astype(np.float64), axis=case["axis"], eps=case["eps"]
            )
            assert gold.shape == inp.shape, "golden shape 不一致: %s" % case["name"]
            if not np.all(np.isfinite(gold)):
                raise SystemExit(
                    "ERROR: golden 含非有限值（越出锁定 Golden 域）: %s" % case["name"]
                )

            inp_bin = os.path.join(out_dir, "%s.input.f16.bin" % case["name"])
            gold_bin = os.path.join(out_dir, "%s.golden.f64.bin" % case["name"])
            inp.astype("<f2").tofile(inp_bin)
            gold.astype("<f8").tofile(gold_bin)
            total_bytes += numel * 2 + numel * 8

            dims_str = ",".join(str(d) for d in case["shape"])
            axis_str = ",".join(str(a) for a in case["axis"])
            mf.write(
                "\t".join(
                    [
                        case["name"],
                        case["dtype"],
                        str(len(case["shape"])),
                        dims_str,
                        axis_str,
                        "%.17g" % case["eps"],
                        "%.17g" % case["lo"],
                        "%.17g" % case["hi"],
                        str(numel),
                        str(seed),
                    ]
                )
                + "\n"
            )
            print(
                "  [GEN] %-40s shape=%-24s axis=%-8s eps=%-10.6g numel=%-8d max|golden|=%.6g"
                % (
                    case["name"],
                    str(case["shape"]),
                    str(list(case["axis"])),
                    case["eps"],
                    numel,
                    float(np.max(np.abs(gold))),
                )
            )
    return selected, manifest_path, total_bytes


def main():
    parser = argparse.ArgumentParser(
        description="生成 L2Normalize CPU golden 对拍 fixture"
    )
    parser.add_argument("--csv", default=_DEFAULT_CSV, help="L0 用例 CSV（真值源）")
    parser.add_argument(
        "--out",
        default=os.path.join(_SCRIPT_DIR, "..", "build-mock", "fixtures"),
        help="fixture 输出目录",
    )
    parser.add_argument(
        "--dtypes",
        default="float16",
        help="筛选 dtype，逗号分隔（默认 float16 = 迭代一子集；迭代二可 float16,float32）",
    )
    args = parser.parse_args()

    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]
    print("=" * 78)
    print(
        "L2Normalize golden fixture 生成（独立参考实现: tests/assets/golden.py, numpy FP64）"
    )
    print("CSV 真值源: %s" % os.path.relpath(args.csv, _SCRIPT_DIR))
    print("筛选: dtype ∈ {%s} 且 is_enabled == 1" % ",".join(dtypes))
    print("输出目录: %s" % os.path.abspath(args.out))
    print("=" * 78)
    selected, manifest_path, total_bytes = generate(args.csv, args.out, dtypes)
    print("-" * 78)
    print(
        "共生成 %d 条用例 fixture；manifest: %s；数据总量 %.1f MB"
        % (
            len(selected),
            os.path.relpath(manifest_path, args.out),
            total_bytes / 1048576.0,
        )
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
