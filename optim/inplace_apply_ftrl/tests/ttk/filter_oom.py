#!/usr/bin/env python3
"""过滤超大 shape 用例（numel > 5e7）以避免 OOM"""

import csv
import ast

def calculate_numel(shape_str):
    """计算 shape 的元素总数"""
    try:
        shapes = ast.literal_eval(shape_str)
        max_numel = 0
        for shape in shapes:
            numel = 1
            for dim in shape:
                numel *= dim
            max_numel = max(max_numel, numel)
        return max_numel
    except:
        return 0

def filter_csv(input_file, output_file, threshold=5e7):
    """过滤掉 numel > threshold 的用例"""
    skipped = []
    kept = 0

    with open(input_file, 'r') as fin, open(output_file, 'w', newline='') as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()

        for idx, row in enumerate(reader, start=1):
            numel = calculate_numel(row['input_shapes'])
            if numel > threshold:
                skipped.append({
                    'idx': idx,
                    'name': row['testcase_name'],
                    'numel': numel,
                    'shapes': row['input_shapes']
                })
            else:
                writer.writerow(row)
                kept += 1

    print(f"原始用例数: {kept + len(skipped)}")
    print(f"保留用例数: {kept}")
    print(f"跳过用例数: {len(skipped)}")

    if skipped:
        print("\n跳过的用例（OOM 风险）：")
        for item in skipped[:10]:  # 只打印前10个
            print(f"  [{item['idx']}] {item['name']}: numel={item['numel']:.2e}")
        if len(skipped) > 10:
            print(f"  ... 还有 {len(skipped)-10} 个用例被跳过")

    return kept, len(skipped)

if __name__ == '__main__':
    input_csv = 'inplace_apply_ftrl.csv'
    output_csv = 'inplace_apply_ftrl_filtered.csv'

    kept, skipped = filter_csv(input_csv, output_csv)

    print(f"\n已生成过滤后的 CSV: {output_csv}")
