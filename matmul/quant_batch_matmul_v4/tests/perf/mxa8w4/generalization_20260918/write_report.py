#!/usr/bin/env python3
"""Render group results, explicitly preserving failed and incomplete acceptance."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cpu-summary',type=Path)
    args=parser.parse_args()
    summary=json.loads((args.summary_dir/'summary.json').read_text())
    rows=json.loads((args.summary_dir/'comparison_cases.json').read_text())
    coverage=json.loads((ROOT/'coverage.json').read_text())
    versions=json.loads((ROOT/'versions.json').read_text())
    complete=summary['completed'] and summary['cases']==2400
    lines=['# 950PR MXA8W4：8组、2400例泛化验证', '',
        f"状态：{'设备测试完成' if complete else '进行中，以下只是已完成批次'}；已完成{summary['cases']}/2400例，运行或精度失败{len(summary['failures'])}例。",
        '', '本次固定测试对象，不修改生产tiling或kernel。当前版为M1缓存预算修正版，分别与CMCT、update v4对照；本报告不把v4已有的收益或回退归因于本次M1改动。', '',
        '| 版本 | ops-nn提交 | 配套ops-tensor提交 |', '|---|---|---|']
    for version,data in versions.items():
        lines.append(f"| {version} | `{data['nn']}` | `{data['tensor'] or '历史记录未提供；使用完整已验证CMCT包'}` |")
    if complete:
        all_valid=all(r['valid_current_vs_cmct'] and r['valid_current_vs_v4'] for r in rows)
        bad_mean=[g for g,v in summary['groups'].items()
                  if v['current_vs_cmct'].get('sum_latency_change_pct',float('inf'))>0]
        bad_tail=sum(v['current_vs_cmct'].get('over_5us',0) for v in summary['groups'].values())
        lines += ['', '## 验证结论', '',
            f"- 运行与容差精度：{'全部通过' if all_valid else '存在失败，见失败清单'}。",
            f"- 对CMCT平均时延发生回退的组：{', '.join(bad_mean) or '无'}。",
            f"- 对CMCT回退达到或超过5μs：{bad_tail}例。",
            '- ' + ('满足本批每组平均不回退、最差绝对回退小于5μs的指标。' if all_valid and not bad_mean and not bad_tail
                      else '未满足本批每组平均不回退、最差绝对回退小于5μs的全部指标。'),
            '- 本轮完成泛化验证，不修改生产版本来覆盖已测数据。具体搜索路径限制和反例分析见[ANALYSIS_NOTES.md](ANALYSIS_NOTES.md)。']
    lines += ['', '## 覆盖与测量协议', '',
        '- decode：M=1～256，覆盖每个整数；prefill：M=256～1024，256个不同M及指定奇数/分块边界。M=256有意同时出现在两类中。',
        '- 每类 × ND/NZ × 无bias/有bias，共8组，每组300例；各组fp16/bf16输出各150例。weight转置，bias与输出同dtype。',
        '- 每组覆盖K/N mod128全部256个余数组合；每种dtype分别覆盖mod16/32/64/128/256/512全部8对齐余数。随机grid加22个双dtype锚点，生成预算和完整清单见README、coverage.json、cases2400.json。',
        '- 每批50例，串行CMCT→v4→current→v4→CMCT；每例预热30次、测量100次。参考取两端均值；全部批次使用相同协议，原始数据保留。',
        '- 使用QuantBatchMatmulV4设备Task时延，排除Python、host tiling和输入格式构造；输入常驻、同权重预热后重复调用，不是逐调用冷缓存测试。',
        '- 首次CMCT检查全部M行、完整K归约和至多16个CPU采样N列（小N检查全部列）；后续四段比较完整CMCT输出，记录容差精度及完整FP32输出字节SHA256判定的bit-exact。精度失败不计入性能收益，但始终保留失败计数。',
        f"- 统计覆盖{summary['report_count']}份完成报告、{summary['raw_tasks']:,}条原始Task、{summary['measured_tasks']:,}条测量Task。", '',
        '| 分组 | M范围 | K范围 | N范围 |', '|---|---|---|---|']
    for group,data in coverage['groups'].items():
        ranges=data['ranges'];lines.append(f"| {group} | {ranges['m']} | {ranges['k']} | {ranges['n']} |")
    lines += ['', '## 各组性能', '',
        '负数表示时延下降。均值变化使用所有有效例时延之和的比值；几何平均及逐例比值算术平均也保存在summary.json。最差列按绝对μs排序，`≥5μs`列统计回退达到或超过5μs的数量。分组失败不能由其它组收益抵消。', '',
        '| 分组 | 有效/完成 | current/CMCT均值 | 最差Δμs | ≥5μs | current/v4均值 | 最差Δμs | ≥5μs |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group,comparisons in summary['groups'].items():
        a,b=comparisons['current_vs_cmct'],comparisons['current_vs_v4']
        def cells(value):
            return f"{value['sum_latency_change_pct']:+.3f}% | {value['worst_delta_us']:+.3f} | {value['over_5us']}" if value['valid'] else '无有效对照 | — | —'
        lines.append(f"| {group} | {a['valid']}/{a['total']} | {cells(a)} | {cells(b)} |")
    lines += ['', '### v4原有表现', '', '| 分组 | v4/CMCT均值 | 几何平均变化 | 最差Δμs | ≥5μs |', '|---|---:|---:|---:|---:|']
    for group,comparisons in summary['groups'].items():
        value=comparisons['v4_vs_cmct']
        if value['valid']:lines.append(f"| {group} | {value['sum_latency_change_pct']:+.3f}% | {value['geomean_change_pct']:+.3f}% | {value['worst_delta_us']:+.3f} | {value['over_5us']} |")
    lines += ['', '### 等权逐例比例统计', '',
        '下面各case按比例等权，与前面的时延总和比值不同，避免大任务掩盖小任务。', '',
        '| 分组 | current/CMCT比例算术平均变化 | current/CMCT几何平均变化 | current/v4几何平均变化 |',
        '|---|---:|---:|---:|']
    for group,comparisons in summary['groups'].items():
        a,b=comparisons['current_vs_cmct'],comparisons['current_vs_v4']
        if a['valid'] and b['valid']:
            lines.append(f"| {group} | {a['arithmetic_ratio_change_pct']:+.3f}% | {a['geomean_change_pct']:+.3f}% | {b['geomean_change_pct']:+.3f}% |")
    lines += ['', '### 每组对CMCT的最差绝对差值', '',
        '| 分组 | tag | M,K,N | dtype | CMCT μs | current μs | Δμs |', '|---|---|---|---|---:|---:|---:|']
    for group,comparisons in summary['groups'].items():
        value=comparisons['current_vs_cmct']
        if value['valid']:
            r=value['top_absolute'][0]
            lines.append(f"| {group} | {r['tag']} | {r['m']},{r['k']},{r['n']} | {r['dtype']} | {r['reference_us']:.3f} | {r['measured_us']:.3f} | {r['delta_us']:+.3f} |")
    focus_shapes=[(1,7168,36864),(16,7168,36864),(64,7168,36864),
                  (256,11008,8192),(16,14784,8192),(16,5568,6656),(128,13824,5120)]
    lines += ['', '## 原3个网络和4个专项用例', '',
        '下表保留原关注条件NZ、转置weight、无bias，两种输出dtype。M=256取decode锚点；prefill中的对应条目仍保留在分组统计及逐例CSV。', '',
        '| M,K,N | dtype | CMCT μs | v4 μs | current μs | current/CMCT Δμs | current/v4 Δμs |',
        '|---|---|---:|---:|---:|---:|---:|']
    for shape in focus_shapes:
        for r in sorted(rows,key=lambda value:value['dtype']):
            if r['group']!='decode_nz_nobias' or tuple(r[k] for k in ('m','k','n'))!=shape:
                continue
            if r['valid_current_vs_cmct'] and r['valid_current_vs_v4']:
                lines.append(f"| {','.join(map(str,shape))} | {r['dtype']} | {r['cmct_us']:.3f} | {r['v4_us']:.3f} | {r['candidate_us']:.3f} | {r['current_vs_cmct_delta_us']:+.3f} | {r['current_vs_v4_delta_us']:+.3f} |")
            else:
                lines.append(f"| {','.join(map(str,shape))} | {r['dtype']} | 失败/缺失 | — | — | — | — |")
    lines += ['', '## 当前版与v4的tiling差异', '']
    if args.cpu_summary:
        cpu=json.loads(args.cpu_summary.read_text())
        for profile,value in cpu.items():
            lines.append(f"- {profile}：{value['count']}例；invalid={value['invalid']}；发生tiling变化的tag：{value['changed']}。")
        changed=set(cpu['PR32']['changed']);selected=[r for r in rows if r['tag'] in changed]
        lines += ['', '| tag | M,K,N | dtype | CMCT μs | v4 μs | current μs |', '|---|---|---|---:|---:|---:|']
        for r in selected:
            values=[f"{r.get(name):.3f}" if r.get(name) is not None else '失败/缺失' for name in ('cmct_us','v4_us','candidate_us')]
            lines.append(f"| {r['tag']} | {r['m']},{r['k']},{r['n']} | {r['dtype']} | {' | '.join(values)} |")
    lines += ['', '当前版kernel与v4相同。相同tiling不意味着每次设备测量时延逐字相同；参考两端漂移、地址分配和缓存历史仍可能改变观测结果。CPU上的DT32求解合法性也不等同于DT性能验收。', '',
        '## 精度、失败和复现', '',
        f"完整失败清单有{len(summary['failures'])}例，见summary.json的failures字段。每个失败例均保留版本、shape、dtype及原始进程记录。", '',
        '逐例数据见[comparison_cases.csv](results_950PR/comparison_cases.csv)；按dtype、M区间和K/N余数的进一步统计见[summary.json](results_950PR/summary.json)。原始进程JSON及Task CSV可以通过verify_results.py独立核对。[README](README.md)提供生成和设备复现命令；versions.json记录匹配包及host SHA。', '',
        '正式数据来自冻结的final_full测试。最初的32例预检只用于检查接口、格式和精度；早期prefill N预算较窄的预备批次已停止，不进入本报告的任何性能平均值。', '',
        '本次只验证950PR设备性能；950DT需在其实际环境运行同一用例与协议，不能按HBM带宽比例缩放PR时延。', '']
    if 'accuracy' in summary:
        lines += ['### 精度与参考漂移明细', '', '| 版本 | 完成 | 容差通过 | 与CMCT完整输出bit-exact |', '|---|---:|---:|---:|']
        for version,value in summary['accuracy'].items():
            lines.append(f"| {version} | {value['complete']} | {value['passed']} | {value['exact_vs_cmct']} |")
        lines += ['', 'CMCT首段为CPU采样列验证，表中的CMCT bit-exact表示其末段对首段完整输出一致。', '']
        for version,value in summary['reference_drift'].items():
            lines.append(f"- {version}前后两段漂移绝对值≥5μs：{value['over_5us']}例；最大{value['max_abs_us']:.3f}μs。这些例仍保留在主统计中；漂移清单见summary.json。")
        lines += ['']
    if complete and (ROOT/'recheck/README.md').is_file():
        lines += ['## 异常版本差值复测', '',
            '已按原50例常驻批次、相同输入顺序和五段协议独立复测两轮。逐轮数据及解释见[复测报告](recheck/README.md)。复测不并入2400例均值，不替换上表中的原始回退记录。', '']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text('\n'.join(lines))
    print(args.output)


if __name__=='__main__':main()
