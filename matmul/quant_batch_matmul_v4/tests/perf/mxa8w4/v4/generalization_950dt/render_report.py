#!/usr/bin/env python3
"""Render tables directly from the verified summary; interpretation is added separately."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--analysis',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
s=json.loads((a.analysis/'summary.json').read_text());assert s['complete']
lines=['# MXA8W4 950DT：2,400 例泛化性能验证','',
 '设备为 Ascend950DT_9582；比较用户提供的 PR 10319 CMCT 回退包与 git `1f85125f5`（update v4）标准 custom 包。',
 '本次只扩展验证覆盖与分析，未修改算子实现。负数表示 v4 更快。','',
 'decode：M=1～256；prefill：M=256～1024，M=256 两类均覆盖。',
 '按 phase × ND/NZ × bias/no-bias 分 8 组，每组 300 例，FP16/BF16 各 150 例。','',
 'ND/NZ 指权重 B 布局（转置路径），A 为 ND；输入为 MX FP8 × FP4，FP16/BF16 为输出及 bias 的 dtype。','',
 '## 八组结果','',
 '| 组 | CMCT 平均 µs | v4 平均 µs | 平均耗时变化 | 耗时比几何平均变化 | 正差值例数 | >5 µs 例数 | >10% 例数 | 最大回退 µs | 最差变化 |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for group,r in s['groups'].items():
    lines.append(f"| {group} | {r['cmct_mean_us']:.3f} | {r['v4_mean_us']:.3f} | {r['mean_latency_change_pct']:+.3f}% | {r['geometric_mean_change_pct']:+.3f}% | {r['regressed_count']} | {r['regression_over_5us_count']} | {r['regression_over_10pct_count']} | {r['worst_delta_us']:+.3f} | {r['worst_change_pct']:+.2f}% |")
lines+=['', '“平均耗时变化”为组内总耗时比；“正差值”包括测量噪声范围内的微小差异。',
 '本集合的 >5 µs 是回退筛选指标，不是单例总耗时上限，也不替代原始 576 例验收。',
 'prefill 的 >10% 列用于定位超出此前期望范围的用例。','',
 '## dtype 子集','',
 '| 组 | dtype | 例数 | 平均耗时变化 | 最差回退 µs | 最差变化 |',
 '|---|---|---:|---:|---:|---:|']
for group in s['groups']:
    for dtype in ['fp16','bf16']:
        r=s['cuts'][f'{group}/{dtype}']
        lines.append(f"| {group} | {dtype} | {r['count']} | {r['mean_latency_change_pct']:+.3f}% | {r['worst_delta_us']:+.3f} | {r['worst_change_pct']:+.2f}% |")
lines+=['','## 按 dtype 与 layout 汇总的另一种八组口径','',
 '以下仍是同一批 2,400 例：每组 300 例，有无 bias 各 150 例。','',
 '| 组 | CMCT 平均 µs | v4 平均 µs | 平均耗时变化 | 最大回退 µs | 最差变化 |',
 '|---|---:|---:|---:|---:|---:|']
for group,r in s['dtype_layout_groups'].items():
    lines.append(f"| {group} | {r['cmct_mean_us']:.3f} | {r['v4_mean_us']:.3f} | {r['mean_latency_change_pct']:+.3f}% | {r['worst_delta_us']:+.3f} | {r['worst_change_pct']:+.2f}% |")
lines+=['','## 每组最大绝对回退','',
 '| 组 / 用例 | M,K,N | dtype | CMCT µs | v4 µs | 差值 µs | 变化 | 两侧 CMCT 漂移 |',
 '|---|---|---|---:|---:|---:|---:|---:|']
import csv
with (a.analysis/'comparison.csv').open() as f:rows=list(csv.DictReader(f))
bytag={r['tag']:r for r in rows}
for group,value in s['groups'].items():
    r=bytag[value['worst_delta_tag']]
    lines.append(f"| {r['tag']} | {r['m']},{r['k']},{r['n']} | {r['dtype']} | {float(r['cmct_us']):.3f} | {float(r['v4_us']):.3f} | {float(r['delta_us']):+.3f} | {float(r['change_pct']):+.2f}% | {float(r['cmct_drift_pct']):+.2f}% |")
lines+=['','## 覆盖与精度','',
 '- 2,400 例全部执行 CMCT-before → v4 → CMCT-after，24 个成功的独立版本进程。',
 '- decode 每组覆盖全部 256 个 M 值，含 160 个奇数 M 用例；prefill 每组覆盖 156 个 M 值，含 175 个奇数 M 用例。',
 '- K/N 范围 8～36,864，均 8 对齐；每组 49 例 K/N 同时 ≥10,000，并覆盖单独大 K、单独大 N、最小尺寸及各级边界。',
 '- 每组覆盖模 128 的全部 256 个 K/N 联合余数组合；每种 dtype 的 K 和 N 分别覆盖模 64/128/256/512/1024 的全部 8 对齐余数。较大模数仅声称边际覆盖。',
 f"- 每次执行检查全 M、全 K 和至多 32 个 N 列的 CPU 参考；全部数值检查通过。{s['output_comparisons']:,} 次完整输出比较中，非逐位一致次数为 {s['nonexact_output_comparisons']}。",
 f"- 每例每版本 30 次预热、5×60 个有效 Task；共核验 {s['raw_tasks']:,} 个原始 Task，其中 {s['measured_tasks']:,} 个计时 Task。",'',
 '## 测量波动','',
 '| 组 | 两侧 CMCT 最大漂移 µs | 最大相对漂移 | 绝对相对漂移中位数 | 漂移 >5% 例数 | v4 每个重复均值均高于全部 CMCT 重复均值的例数 |',
 '|---|---:|---:|---:|---:|---:|']
for group,r in s['groups'].items():
    lines.append(f"| {group} | {r['max_cmct_drift_us']:.3f} | {r['max_cmct_drift_pct']:.2f}% | {r['median_abs_cmct_drift_pct']:.2f}% | {r['cmct_drift_over_5pct_count']} | {r['separated_repeat_ranges_count']} |")
lines+=['','CMCT 参考值为前后两次设备 Task 均值的平均。每组前后测量间隔覆盖整组运行，',
 '所以漂移和重复均值范围用于辅助判断；范围分离不是统计显著性检验，也不是多日、多设备复测。',
 '相同固定驻留批次、相同输入种子、相同调用顺序用于版本配对；计时不包含 host tiling、Python、输入转换及 CPU 校验。','',
 '## 数据与复现','',
 '- [逐例 CSV](results/analysis/comparison.csv)、[Excel](results/analysis/mxa8w4_950DT_generalization_2400.xlsx)、[完整分层统计](results/analysis/cuts_summary.csv)。',
 '- [机器汇总](results/analysis/summary.json)、[覆盖证明](results/cases/coverage.json)、[环境与包版本](results/environment/manifest.json)。',
 '- 原始 JSON、压缩 profiler kernel CSV 和归一化 Task CSV 位于 `results/results/`；日志及运行状态一并保存。',
 '- [生成、运行和核验说明](README.md)。独立的历史 583 例结果见 [原 950DT 报告](../REPORT_950DT.md)。','']
a.output.write_text('\n'.join(lines));print(a.output)
