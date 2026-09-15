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
生成 cla_gate_quant 的泛化 shape 列表（人类可读 CSV）。

shape 采样采用以下约束：
  * TND 布局，无 B 维
  * size = T * N * D * 16 bytes
  * 小/大 shape 稀疏，中间 size 密集
  * 默认采样 500 个泛化 shape

另外显式补充以下规格边界 shape，确保泛化规格无遗漏：
  * N全量：T=129, D=128/256, N=1..128
  * T边界：31/32/33、63/64/65、127/128/129、255/256/257 等
  * T上界：262143/262144/262145、488281、524287/524288/524289、999999/1000000
  * D256高T：50000 ~ 244140
  * 边界：最小 T/N、T=64/65、N=128 等

另外每个 shape 轮流分配一组泛化 range，覆盖：
  * standard / small / tiny / large / wide
  * positive / negative / asymmetric
  * special_block_mix：同一 tensor 内 row/col 32 block 同时有单异常和多异常
  * special_gate：gate 局部注入 inf、-inf、nan、0、-0，其余保持有限随机

输出的 CSV 只有少量直观列，便于人工查看：
    T,N,D,size_MB,类别,range_name,out_low,out_high,gate_low,gate_high,备注

之后可以用 test_precision_generalized_shapes.py（默认读取同目录 泛化shape.csv）
或 test_precision_typical_shapes.py --shape-file 泛化shape.csv 来执行精度测试。
"""

import argparse
import csv
import math
import random
from pathlib import Path


# 显式边界 shape。每组同时给 D=128 和 D=256，覆盖：
#   - D=128 的 K=256 尾块
#   - T < 64 / T = 64 / T > 64 的 row split 边界
#   - N=1 / N 最大
EDGE_PAIRS = (
    ("T/N 最小", ((1, 1, 128), (1, 1, 256))),
    ("T 尾块", ((65, 3, 128), (65, 3, 256))),
    ("T=64 刚好一个 row split", ((64, 2, 128), (64, 2, 256))),
    ("多 row split，N 最大", ((129, 128, 128), (129, 128, 256))),
)

# 输入 range 泛化池。每个 shape 轮流分配一个 range；默认 rotate 通路模式下，
# 全部 shape 合并后仍覆盖小值、极小值、大值、宽动态、全正、全负、
# 非对称以及 special_block_mix / special_gate。
# 格式: (range_name, out_range, gate_range)
RANGE_POOLS = (
    ("standard", (-2.0, 2.0), (-8.0, 8.0)),
    ("small", (-1.0, 1.0), (-1.0, 1.0)),
    ("tiny", (-0.125, 0.125), (-0.5, 0.5)),
    ("large", (-16.0, 16.0), (-64.0, 64.0)),
    ("wide", (-100.0, 100.0), (-100.0, 100.0)),
    ("positive", (0.0, 1.0), (0.0, 8.0)),
    ("negative", (-1.0, 0.0), (-8.0, 0.0)),
    ("asymmetric", (-0.5, 2.0), (-1.0, 4.0)),
    # 特殊值 range：测试脚本按 range_name 识别并在 32 block 内注入异常值。
    # special_block_mix : 同一 tensor 内 row/col 32 block 同时有单异常和多异常
    # special_gate      : gate 前 32 元素注入 inf/-inf/nan/0/-0
    ("special_block_mix", (-2.0, 2.0), (-8.0, 8.0)),
    ("special_gate", (-2.0, 2.0), (-8.0, 8.0)),
)


# ---------------------------------------------------------------------------
# Generate shape candidates using the constraints documented above.
# ---------------------------------------------------------------------------
def gen_t_candidates(t_max):
    vals = set()
    for t in range(1, min(17, t_max + 1)):
        vals.add(t)
    for t in (24, 32, 48, 64, 96, 128, 192, 256):
        if t <= t_max:
            vals.add(t)
    p = 256
    while p <= t_max:
        for off in (-1, 0, 1):
            v = p + off
            if 1 <= v <= t_max:
                vals.add(v)
        p <<= 1
    for k in range(3, 8):
        base = 10 ** k
        if base > t_max:
            break
        for m in (1, 2, 3, 5, 7):
            v = m * base
            if 1 <= v <= t_max:
                vals.add(v)
    return sorted(vals)


def gen_n_candidates(n_max):
    vals = set()
    for n in range(1, min(9, n_max + 1)):
        vals.add(n)
    for n in (12, 16, 24, 32, 48, 64, 96, 128):
        if n <= n_max:
            vals.add(n)
    return sorted(vals)


def build_candidates(t_max, n_max, d_list, size_min, size_max):
    candidates = []
    for t in gen_t_candidates(t_max):
        for n in gen_n_candidates(n_max):
            for d in d_list:
                size = t * n * d * 16
                if size_min <= size <= size_max:
                    candidates.append((t, n, d, size))
    return candidates


def sample_by_bins(candidates, target_count, size_min, size_max,
                   bins=20, peak_ratio=0.45):
    if not candidates:
        return []

    log_min = math.log10(size_min)
    log_max = math.log10(size_max)
    edges = [10 ** (log_min + (log_max - log_min) * i / bins)
             for i in range(bins + 1)]

    pools = [[] for _ in range(bins)]
    for cand in candidates:
        size = cand[3]
        idx = bins - 1
        for i in range(bins):
            if size < edges[i + 1]:
                idx = i
                break
        pools[idx].append(cand)

    peak = peak_ratio * (bins - 1)
    weights = []
    for i in range(bins):
        if i <= peak:
            weights.append((i + 1) / (peak + 1) if peak > 0 else 1.0)
        else:
            weights.append((bins - i) / (bins - peak) if peak < bins - 1 else 1.0)

    total_w = sum(weights)
    counts = [int(round(target_count * w / total_w)) for w in weights]
    while sum(counts) > target_count:
        idx = counts.index(max(counts))
        if counts[idx] > 0:
            counts[idx] -= 1
        else:
            break
    while sum(counts) < target_count:
        idx = counts.index(max(counts))
        counts[idx] += 1

    result = []
    for i, pool in enumerate(pools):
        if not pool or counts[i] <= 0:
            continue
        result.extend(random.sample(pool, min(counts[i], len(pool))))

    seen, unique = set(), []
    for t, n, d, size in result:
        key = (t, n, d)
        if key not in seen:
            seen.add(key)
            unique.append((t, n, d, size))
    return unique


def build_forced_shapes():
    """Deterministic boundary shapes required by the generalization spec."""
    forced = []
    # N full 1..128.  T=129 also gives T%32=1 and ceil(T/64)>1.
    for d in (128, 256):
        for n in range(1, 129):
            forced.append((129, n, d, "N全量", f"N全量 sweep N={n}，T=129，D={d}"))
        # Quant block 32 and tiling split 64/256 boundaries.
        for t in (31, 32, 33, 63, 64, 65, 127, 128, 129,
                  255, 256, 257, 511, 512, 513, 1023, 1024, 1025):
            forced.append((t, 1, d, "T边界", f"T=32/64/256 边界，T={t}，D={d}"))
        # T upper bound: 1~1M, including 2^k +/- 1 and the exact 1M edge.
        for t in (262143, 262144, 262145, 488281, 524287, 524288, 524289,
                  999999, 1000000):
            forced.append((t, 1, d, "T上界", f"T 上界，T={t}，D={d}"))
    # D=256 high-T shapes that still stay inside the default 1GB budget.
    for t in (50000, 65536, 100000, 131071, 131072, 200000, 244140):
        forced.append((t, 1, 256, "D256高T", f"D=256 高 T，T={t}"))
    return forced


def _row(t, n, d, category, note, range_name, out_range, gate_range):
    size = t * n * d * 16
    k = n * d
    k_desc = "K=256整块" if k % 256 == 0 else f"K 尾块={k % 256}"
    return {
        "T": t,
        "N": n,
        "D": d,
        "size_MB": f"{size / 1e6:.3f}",
        "类别": category,
        "range_name": range_name,
        "out_low": f"{out_range[0]:g}",
        "out_high": f"{out_range[1]:g}",
        "gate_low": f"{gate_range[0]:g}",
        "gate_high": f"{gate_range[1]:g}",
        "备注": (f"{note}；range={range_name}；D={d}，{k_desc}；"
                 f"size={size / 1e6:.3f}MB"),
    }


def build_rows(shapes):
    rows = []
    seen = set()
    range_idx = 0

    def add(t, n, d, category, note):
        nonlocal range_idx
        key = (t, n, d)
        if key in seen:
            return
        seen.add(key)
        range_name, out_range, gate_range = RANGE_POOLS[range_idx % len(RANGE_POOLS)]
        range_idx += 1
        rows.append(_row(t, n, d, category, note, range_name, out_range, gate_range))

    # 1. Edge shapes first, so readers see the smallest tiling boundaries.
    for label, pair in EDGE_PAIRS:
        for t, n, d in pair:
            add(t, n, d, "边界", label)

    # 2. Deterministic shapes补齐泛化规格：N全量、T边界、T上界、D256高T.
    for t, n, d, category, note in build_forced_shapes():
        add(t, n, d, category, note)

    # 3. Sampled generalized shapes, deduplicated against the forced set.
    for t, n, d, size in shapes:
        add(t, n, d, "泛化", f"泛化shape；T*N*D*16={size / 1e6:.3f}MB")

    return rows


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--target", type=int, default=500,
                        help="泛化 shape 采样数量（默认 500）")
    parser.add_argument("--t-max", type=int, default=1_000_000)
    parser.add_argument("--n-max", type=int, default=128)
    parser.add_argument("--dims", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--size-min", type=float, default=1e6,
                        help="泛化 shape 最小字节数，默认 1MB")
    parser.add_argument("--size-max", type=float, default=1e9,
                        help="泛化 shape 最大字节数，默认 1GB")
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--peak-ratio", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(script_dir / "泛化shape.csv"),
                        help="输出 CSV，默认同目录 泛化shape.csv")
    args = parser.parse_args()

    random.seed(args.seed)

    candidates = build_candidates(args.t_max, args.n_max, args.dims,
                                  args.size_min, args.size_max)
    shapes = sample_by_bins(candidates, args.target, args.size_min, args.size_max,
                            bins=args.bins, peak_ratio=args.peak_ratio)
    shapes.sort(key=lambda x: x[3])

    rows = build_rows(shapes)
    with open(args.output, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "T", "N", "D", "size_MB", "类别", "range_name",
            "out_low", "out_high", "gate_low", "gate_high", "备注",
        ])
        writer.writeheader()
        writer.writerows(rows)

    total_shapes = len(rows)
    category_counts = {}
    range_counts = {}
    for row in rows:
        category = row["类别"]
        category_counts[category] = category_counts.get(category, 0) + 1
        range_name = row["range_name"]
        range_counts[range_name] = range_counts.get(range_name, 0) + 1

    print(f"candidate shapes : {len(candidates)}")
    print(f"total shapes     : {total_shapes}")
    print("category counts  :")
    for category, count in category_counts.items():
        print(f"  {category:8s}: {count}")
    print("range counts     :")
    for range_name, count in range_counts.items():
        print(f"  {range_name:10s}: {count}")
    print(f"output           : {args.output}")
    if total_shapes:
        print(f"shape matrix hint: {total_shapes} shapes x 40 paths = "
              f"{total_shapes * 40} precision cases when run without filters")


if __name__ == "__main__":
    main()
