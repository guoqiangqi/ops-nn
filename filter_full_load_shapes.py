#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 BatchMatMulV3 的 plog 日志中筛选命中 AL1/BL1 L1 全载模板的 shape。

用法:
    python3 filter_full_load_shapes.py test.log            # 打印全部命中记录 + 去重统计
    python3 filter_full_load_shapes.py test.log --csv out.csv   # 额外导出 CSV
"""

import argparse
import csv
import re
import sys
from collections import Counter

# 匹配两类日志行:
#   Enter BatchMatmul AL1 full load module, x1 shape=[...], x2 shape=[...], transA=0, transB=1.
#   BatchMatmulV3 enter BL1 full load tiling, x1 shape=[...], x2 shape=[...], transA=0, transB=1.
PATTERN = re.compile(
    r"(AL1|BL1) full load (?:module|tiling), "
    r"x1 shape=(\[[^\]]*\]), x2 shape=(\[[^\]]*\]), "
    r"transA=(\d+), transB=(\d+)"
)


def parse_log(log_path):
    hits = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            m = PATTERN.search(line)
            if m:
                hits.append({
                    "line": lineno,
                    "template": f"{m.group(1)}_FULL_LOAD",
                    "x1_shape": m.group(2),
                    "x2_shape": m.group(3),
                    "transA": m.group(4),
                    "transB": m.group(5),
                })
    return hits


def main():
    ap = argparse.ArgumentParser(description="筛选 BatchMatMulV3 AL1/BL1 全载模板命中的 shape")
    ap.add_argument("log", help="日志文件路径, 如 test.log")
    ap.add_argument("--csv", help="可选: 将去重后的结果导出为 CSV 文件")
    args = ap.parse_args()

    hits = parse_log(args.log)
    if not hits:
        print("未在日志中找到 AL1/BL1 全载模板的命中记录。")
        return 1

    print(f"共命中 {len(hits)} 次:\n")
    for h in hits:
        print(f"  line {h['line']:>8}  [{h['template']}]  "
              f"x1={h['x1_shape']}  x2={h['x2_shape']}  transA={h['transA']} transB={h['transB']}")

    # 按 (模板, x1, x2, transA, transB) 去重统计
    counter = Counter((h["template"], h["x1_shape"], h["x2_shape"], h["transA"], h["transB"]) for h in hits)
    print(f"\n去重后共 {len(counter)} 种 shape 组合:\n")
    for (tpl, x1, x2, ta, tb), cnt in counter.most_common():
        print(f"  [{tpl}]  x1={x1}  x2={x2}  transA={ta} transB={tb}  (命中 {cnt} 次)")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["template", "x1_shape", "x2_shape", "transA", "transB", "count"])
            for (tpl, x1, x2, ta, tb), cnt in counter.most_common():
                writer.writerow([tpl, x1, x2, ta, tb, cnt])
        print(f"\n已导出 CSV: {args.csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
