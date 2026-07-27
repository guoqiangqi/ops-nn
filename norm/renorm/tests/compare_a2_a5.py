#!/usr/bin/env python3
"""
A2 vs A5 性能对比脚本
找出 A5 (Ascend950) 比 A2 (Ascend910B) 劣化的 shape
"""
import json
import sys
import os

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    a2_file = os.path.join(script_dir, "perf_a2_results.json")
    a5_file = os.path.join(script_dir, "perf_a5_results.json")

    with open(a2_file) as f:
        a2_results = json.load(f)
    with open(a5_file) as f:
        a5_results = json.load(f)

    a2_map = {r["label"]: r for r in a2_results}
    a5_map = {r["label"]: r for r in a5_results}

    print("=" * 120)
    print("A2 (Ascend910B3) vs A5 (Ascend950) 性能对比")
    print("=" * 120)
    print(f"{'Label':<30} {'Shape':<30} {'p':>8} {'A2(us)':>10} {'A5(us)':>10} {'A5/A2':>8} {'劣化?':>6}")
    print("-" * 120)

    degraded = []
    improved = []
    same_or_better = []

    for label in a2_map:
        a2 = a2_map[label]
        a5 = a5_map.get(label)
        if a5 is None:
            print(f"{label:<30} {a2['shape']:<30} {str(a2['p']):>8} {a2['avg_us']:>10.2f} {'N/A':>10} {'N/A':>8} {'N/A':>6}")
            continue

        ratio = a5["avg_us"] / a2["avg_us"] if a2["avg_us"] > 0 else float('inf')
        degraded_flag = "YES" if ratio > 1.0 else ""
        if ratio > 1.0:
            degraded_flag = "YES"
        elif ratio < 0.9:
            degraded_flag = "better"

        print(f"{label:<30} {a2['shape']:<30} {str(a2['p']):>8} {a2['avg_us']:>10.2f} {a5['avg_us']:>10.2f} {ratio:>7.2f}x {degraded_flag:>6}")

        if ratio > 1.0:
            degraded.append((label, a2, a5, ratio))
        elif ratio < 0.9:
            improved.append((label, a2, a5, ratio))
        else:
            same_or_better.append((label, a2, a5, ratio))

    print("=" * 120)
    print(f"\n汇总: 共 {len(a2_map)} 个用例")
    print(f"  A5 劣化 (A5 > A2): {len(degraded)} 个")
    print(f"  A5 改善 (A5 < 0.9*A2): {len(improved)} 个")
    print(f"  基本持平: {len(same_or_better)} 个")

    if degraded:
        print(f"\n{'='*120}")
        print("A5 比 A2 劣化的 shape (按劣化程度排序):")
        print(f"{'='*120}")
        print(f"{'Label':<30} {'Shape':<30} {'p':>8} {'A2(us)':>10} {'A5(us)':>10} {'A5/A2':>8} {'劣化%':>8}")
        print("-" * 120)
        for label, a2, a5, ratio in sorted(degraded, key=lambda x: -x[3]):
            pct = (ratio - 1) * 100
            print(f"{label:<30} {a2['shape']:<30} {str(a2['p']):>8} {a2['avg_us']:>10.2f} {a5['avg_us']:>10.2f} {ratio:>7.2f}x {pct:>7.1f}%")

    if improved:
        print(f"\n{'='*120}")
        print("A5 比 A2 改善的 shape (按改善程度排序, 前10):")
        print(f"{'='*120}")
        print(f"{'Label':<30} {'Shape':<30} {'p':>8} {'A2(us)':>10} {'A5(us)':>10} {'A5/A2':>8} {'改善%':>8}")
        print("-" * 120)
        for label, a2, a5, ratio in sorted(improved, key=lambda x: x[3])[:10]:
            pct = (1 - ratio) * 100
            print(f"{label:<30} {a2['shape']:<30} {str(a2['p']):>8} {a2['avg_us']:>10.2f} {a5['avg_us']:>10.2f} {ratio:>7.2f}x {pct:>7.1f}%")

if __name__ == "__main__":
    main()
