#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
给 典型shape.csv 适配泛化 range。

行为：
  * 读取同目录 典型shape.csv 的 T,N,D,备注
  * 按泛化 range 池轮流分配 range_name / out range / gate range
  * 输出列：T,N,D,size_MB,类别,range_name,out_low,out_high,gate_low,gate_high,备注
  * 直接覆盖写回 典型shape.csv（可另存）

之后 test_precision_typical_shapes.py 会自动读取这些 range 列，
无需再固定使用 out(-2,2) / gate(-8,8)。

默认测试通路使用 test_precision_typical_shapes.py 的 rotate 模式，
即每个 shape 跑 4 条通路、不同 shape 交叉覆盖全部合法通路；
需要全通路时使用 `--path-mode full`。

用法:
    python gen_typical_shape_ranges.py
    python gen_typical_shape_ranges.py --input 典型shape.csv --output 典型shape_with_ranges.csv
"""

import argparse
import csv
from pathlib import Path

from gen_cla_gate_quant_generalized_shapes import RANGE_POOLS


FIELDNAMES = [
    "T", "N", "D", "size_MB", "类别", "range_name",
    "out_low", "out_high", "gate_low", "gate_high", "备注",
]


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(script_dir / "典型shape.csv"),
                        help="输入 shape CSV，默认同目录 典型shape.csv")
    parser.add_argument("--output", default="",
                        help="输出 CSV；默认覆盖 --input")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path

    shapes = []
    with open(input_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {(k or "").strip(): (v.strip() if isinstance(v, str) else v)
                   for k, v in row.items()}
            if not row.get("T") or not row.get("N") or not row.get("D"):
                continue
            t, n, d = int(row["T"]), int(row["N"]), int(row["D"])
            shapes.append({
                "T": t,
                "N": n,
                "D": d,
                "note": row.get("备注", "") or "",
            })

    rows = []
    for idx, shape in enumerate(shapes):
        range_name, out_range, gate_range = RANGE_POOLS[idx % len(RANGE_POOLS)]
        t, n, d = shape["T"], shape["N"], shape["D"]
        size = t * n * d * 16
        rows.append({
            "T": t,
            "N": n,
            "D": d,
            "size_MB": f"{size / 1e6:.3f}",
            "类别": "典型",
            "range_name": range_name,
            "out_low": f"{out_range[0]:g}",
            "out_high": f"{out_range[1]:g}",
            "gate_low": f"{gate_range[0]:g}",
            "gate_high": f"{gate_range[1]:g}",
            "备注": shape["note"],
        })

    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    range_counts = {}
    for row in rows:
        range_counts[row["range_name"]] = range_counts.get(row["range_name"], 0) + 1

    print(f"input shapes : {len(shapes)}")
    print(f"output       : {output_path}")
    print("range counts :")
    for range_name, count in range_counts.items():
        print(f"  {range_name:12s}: {count}")


if __name__ == "__main__":
    main()
