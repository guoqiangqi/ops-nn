#!/usr/bin/env python3
"""提取失败用例"""

import csv

result_csv = '/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/ttk/result_final.csv'
filtered_csv = '/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/ttk/inplace_apply_ftrl_filtered.csv'
fail_csv = '/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/ttk/_fail_cases_final.csv'

# 读取失败用例名称
fail_names = set()
with open(result_csv, 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get('precision_status') == 'FAIL':
            fail_names.add(row['testcase_name'])

print(f"失败用例数: {len(fail_names)}")

# 从原始 CSV 提取失败用例
with open(filtered_csv, 'r') as fin, open(fail_csv, 'w', newline='') as fout:
    reader = csv.DictReader(fin)
    writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
    writer.writeheader()

    for row in reader:
        if row['testcase_name'] in fail_names:
            writer.writerow(row)

print(f"已生成失败用例 CSV: {fail_csv}")
print(f"\n前 10 个失败用例:")
for i, name in enumerate(sorted(fail_names)[:10], 1):
    print(f"  {i}. {name}")
