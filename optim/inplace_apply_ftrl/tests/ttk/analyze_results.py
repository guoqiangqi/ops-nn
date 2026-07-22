#!/usr/bin/env python3
"""分析 TTK 测试结果"""

import csv
import sys
from collections import defaultdict

def analyze_results(csv_file):
    """分析测试结果 CSV"""

    total = 0
    passed = 0
    failed = 0

    # 按 dtype 和 mlbl 分组统计
    dtype_stats = defaultdict(lambda: {'total': 0, 'pass': 0, 'fail': 0})
    mlbl_stats = defaultdict(lambda: {'total': 0, 'pass': 0, 'fail': 0})

    # 失败用例详情
    failures = []

    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1

            # 提取关键信息
            name = row['testcase_name']
            status = row.get('precision_status', 'UNKNOWN')
            dtype = eval(row['input_dtypes'])[0] if row.get('input_dtypes') else 'unknown'

            # 提取 mlbl 属性
            attrs = eval(row.get('attributes', '{}'))
            mlbl = attrs.get('multiply_linear_by_lr', None)
            mlbl_key = f"mlbl={mlbl}"

            # 统计
            if status == 'PASS':
                passed += 1
                dtype_stats[dtype]['pass'] += 1
                mlbl_stats[mlbl_key]['pass'] += 1
            elif status == 'FAIL':
                failed += 1
                dtype_stats[dtype]['fail'] += 1
                mlbl_stats[mlbl_key]['fail'] += 1

                # 记录失败详情
                dyn_gold = row.get('dyn_precision', 'N/A')
                failures.append({
                    'name': name,
                    'dtype': dtype,
                    'mlbl': mlbl,
                    'shapes': row.get('input_shapes', 'N/A'),
                    'precision': dyn_gold
                })

            dtype_stats[dtype]['total'] += 1
            mlbl_stats[mlbl_key]['total'] += 1

    # 打印总体统计
    print("=" * 80)
    print(f"TTK 最终批跑测试结果分析")
    print("=" * 80)
    print(f"\n总体通过率: {passed}/{total} = {passed/total*100:.2f}%")
    print(f"  PASS: {passed}")
    print(f"  FAIL: {failed}")

    # 按 dtype 分档统计
    print(f"\n按 dtype 分档通过率:")
    for dtype in sorted(dtype_stats.keys()):
        stats = dtype_stats[dtype]
        rate = stats['pass'] / stats['total'] * 100 if stats['total'] > 0 else 0
        print(f"  {dtype:10s}: {stats['pass']:3d}/{stats['total']:3d} = {rate:6.2f}%")

    # 按 mlbl 分档统计
    print(f"\n按 multiply_linear_by_lr 分档通过率:")
    for mlbl_key in sorted(mlbl_stats.keys()):
        stats = mlbl_stats[mlbl_key]
        rate = stats['pass'] / stats['total'] * 100 if stats['total'] > 0 else 0
        print(f"  {mlbl_key:12s}: {stats['pass']:3d}/{stats['total']:3d} = {rate:6.2f}%")

    # 打印失败用例摘要（前 20 个）
    if failures:
        print(f"\n失败用例摘要（共 {len(failures)} 个，显示前 20 个）:")
        print("-" * 80)
        for i, fail in enumerate(failures[:20], 1):
            print(f"[{i:3d}] {fail['name']}")
            print(f"      dtype={fail['dtype']}, mlbl={fail['mlbl']}")
            print(f"      precision={fail['precision']}")
            if i % 5 == 0:
                print()

    return {
        'total': total,
        'passed': passed,
        'failed': failed,
        'pass_rate': passed/total*100 if total > 0 else 0,
        'dtype_stats': dict(dtype_stats),
        'mlbl_stats': dict(mlbl_stats),
        'failures': failures
    }

if __name__ == '__main__':
    csv_file = sys.argv[1] if len(sys.argv) > 1 else 'result_final.csv'
    analyze_results(csv_file)
