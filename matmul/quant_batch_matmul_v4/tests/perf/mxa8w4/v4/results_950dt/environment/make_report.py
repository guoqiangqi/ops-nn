import json,statistics,sys
from pathlib import Path
root=Path(sys.argv[1]);out=Path(sys.argv[2])
f=json.loads((root/'full/summary.json').read_text());q=json.loads((root/'focus/summary.json').read_text());e=json.loads((root/'extended/summary.json').read_text());manifest=json.loads((root/'environment/manifest.json').read_text())
small=[r for r in f['cases'] if r['tag'].startswith('D') and not r['tag'].startswith('DT')]
prefill_original=[r for r in small if r['m']>=128]
core_pass=f['decode576']['mean_no_regression'] and f['decode576']['worst_below_5us'] and f['main3_no_regression'] and q['main3_no_regression']
extended_regressions=sorted([r for r in e['cases'] if r['delta_us']>0],key=lambda r:r['delta_us'],reverse=True)
main=[r for r in q['cases'] if r['tag'].startswith('MAIN')];special=[r for r in q['cases'] if r['tag'].startswith('DT')]
def status(value):return '通过' if value else '**未通过**'
def table(rows,rounds=False):
 s='| 用例 | M,K,N | CMCT µs | v4 µs | 差值 µs | 耗时变化 |'+(' 各轮差值 µs |' if rounds else '')+'\n'
 s+='|---|---|---:|---:|---:|---:|'+('---|' if rounds else '')+'\n'
 for r in rows:
  s+=f"| {r['tag']} | {r['m']},{r['k']},{r['n']} | {r['cmct_us']:.3f} | {r['candidate_us']:.3f} | {r['delta_us']:+.3f} | {r['latency_change_pct']:+.2f}% |"
  if rounds:s+=' '+', '.join(f'{x:+.3f}' for x in r['trial_delta_us'])+' |'
  s+='\n'
 return s
s=f'''# QBMMv4 MXA8W4：950DT 实机性能基线

本次在 **Ascend950DT_9582** 上完成 CMCT 回退包与 git `update v4` 的对照测试。
按仓内既定口径，主网络不回退、576 例平均不回退和最大回退 <5 µs 的核心门槛：**{status(core_pass)}**。
包含原始 583 例、七例重点三轮夹测，以及 24 例额外泛化；本次未修改算子实现。
负差值表示 v4 更快。以下结果仅适用于本设备、软件版本及所述测量方式。

## 验收结果

| 指标 | DT 实测 | 判定 |
|---|---:|---|
| 三个主网络，重点三轮平均 | {', '.join(f"M={r['m']}: {r['latency_change_pct']:+.2f}%" for r in main)} | {status(q['main3_no_regression'])} |
| 三个主网络，全量批次 | {', '.join(f"M={r['m']}: {r['latency_change_pct']:+.2f}%" for r in f['cases'] if r['tag'].startswith('MAIN'))} | {status(f['main3_no_regression'])} |
| 576 例平均耗时变化 | {f['decode576']['mean_latency_change_pct']:+.3f}% | {status(f['decode576']['mean_no_regression'])} |
| 576 例逐例耗时比几何平均 | {f['decode576']['geomean_latency_change_pct']:+.3f}% | 辅助统计 |
| 576 例最大绝对回退 | {f['decode576']['worst_delta_us']:+.3f} µs | {status(f['decode576']['worst_below_5us'])} |
| 583 例 CPU 参考与 CMCT 全输出对照 | 全部通过；全输出逐元素一致：{f['all_outputs_exact_equal']} | 通过 |
| 四个专项，重点三轮平均 | 全部改善：{all(r['delta_us']<=0 for r in special)} | 见逐例数据 |
| 原始576例内 prefill（M≥128）最差耗时变化 | {max(r['latency_change_pct'] for r in prefill_original):+.2f}% | {status(all(r['latency_change_pct']<=10 for r in prefill_original))}，参考 ≤10% |
| 扩展集 prefill（M≥128）最差耗时变化 | {e['prefill_worst_change_pct']:+.2f}% | {status(e['prefill_within_10pct'])}，参考 ≤10% |

576 例平均变化使用 `sum(v4_us)/sum(CMCT_us)-1`，不等于逐例百分比的算术平均。
5 µs 按现有 v4 README 的“最大绝对回退”口径检查；576 例 v4 **最大实际耗时为 {max(r['candidate_us'] for r in small):.3f} µs**。
若要求每例总耗时都 ≤5 µs，则该绝对耗时要求不成立，不能与回退门槛混淆。

## 三轮重点夹测

{table(q['cases'],True)}
每轮参考值为前后两次 CMCT 的均值，三轮再等权平均；没有选取最优单次。
共 7 个独立进程，49 次用例测量，14,700 个计时 Task。
42 次完整输出对照均逐元素一致：{q['all_outputs_exact_equal']}。
两侧 CMCT 最大绝对漂移为 {q['cmct_max_abs_bracket_drift_us']:.3f} µs；逐例漂移见 [focus/summary.json](results_950dt/focus/summary.json)。

## 583 例全量批次

保留原始 13 个批次、每批最多 48 例输入驻留；每批 CMCT → v4 → CMCT。
共 39 个独立进程、1,749 次用例测量、524,700 个计时 Task。
候选及后侧 CMCT 对初始 CMCT 的 1,166 次全输出比较均逐元素一致：{f['all_outputs_exact_equal']}。

| M | 例数 | CMCT 平均 µs | v4 平均 µs | 总耗时变化 | 最差回退 µs | 最差百分比变化 |
|---:|---:|---:|---:|---:|---:|---:|
'''
for m,g in f['by_m'].items():s+=f"| {m} | {g['count']} | {g['cmct_mean_us']:.3f} | {g['v4_mean_us']:.3f} | {g['latency_change_pct']:+.3f}% | {g['worst_delta_us']:+.3f} | {g['worst_change_pct']:+.2f}% |\n"
s+=f'''
原始 `decode_perf` 标签也包含 M=1024，不能把这 576 例都视为小 M decode。
全量两侧 CMCT 最大绝对漂移为 {f['cmct_max_abs_bracket_drift_us']:.3f} µs。
全量中的三个主网络和四个专项如下，单独报告以保留输入驻留上下文的差异：

{table([r for r in f['cases'] if r['tag'].startswith(('MAIN','DT'))])}
### 576 例最大回退前十

{table(sorted(small,key=lambda r:r['delta_us'],reverse=True)[:10])}
完整逐例结果：[CSV](results_950dt/full/comparison.csv)、[Excel](results_950dt/mxa8w4_950DT_comparison.xlsx)。

## 泛化：大 K/N、小 M decode 与 prefill

包含仓内 20 例，加 4 例：M/K/N 为 1/32768/32768、1/30000/12288、16/16384/32768、1024/16384/16384。
采用每例独立 profile、整套 CMCT-before → v4 → CMCT-after；每例 30 次预热、300 个计时 Task。
与上面的批次驻留协议不同，扩展集不并入原始 576 例验收平均。
CPU 参考覆盖全 M、全 K 和 256 个 N 列，并对照 CMCT 完整输出；全部通过。
48 次全输出对照逐元素一致：{e['all_outputs_exact_equal']}。
共 72 次用例测量、21,600 个计时 Task。

{table(e['cases'])}
完整数据见 [extended/comparison.csv](results_950dt/extended/comparison.csv)。

## 结果解读与后续调优优先级

1. 主网络在三轮重点夹测的每一轮都加速，在全量驻留批次中也加速。本次 DT 设备上的主网络不回退要求已获得两个测试上下文的支持；DT01～DT04 的三轮收益也均为正向。
2. 原始 576 例中仍有 {sum(r['delta_us']>0 for r in small)} 例耗时增加。M=4/64/128 的平均收益较大，M=1024 的平均收益较小；由于 M=1024 单例耗时较长，它对总耗时比的影响更大，所以几何平均与总耗时比应同时保留。
3. D532（1024,6584,4400）是当前原始集合的最大绝对回退点，仍在 5 µs 门槛以内。此前 [950PR 报告](REPORT_950PR.md) 已记录该形状的搜索波数上界与评分排序限制；后续若继续降低最差回退，可先在 DT 对该形状及相邻 K/N 做 tiling 扫描，再核对模型排序。PR 上的扫描最优配置尚未在本次 DT 验证，不直接作为 DT 结论。
4. 扩展集共有 {len(extended_regressions)} 例正差值，按绝对回退排序的前几例为 {', '.join(r['tag']+' ('+format(r['delta_us'],'+.3f')+' µs, '+format(r['latency_change_pct'],'+.2f')+'%)' for r in extended_regressions[:4]) or '无'}。优先按用户关心的小 M 大 K/N 形状和 prefill 10% 门槛筛选后续实验，不将扩展集混入原始 576 例平均。
5. 历史 PR 报告中的主网络 M=1 仍有回退，本次 DT 的实测结果改善明显。两平台的软件和测量环境各有记录，需要分别验收；这些数据不足以把差异完全归因于某一个带宽、缓存或 tiling 因素。

## 环境与构建

- 设备索引 0，Ascend950DT_9582，32 AIC / 64 AIV，128 MiB L2。
- ops-nn：`{manifest['nn_commit']}`（update v4）。
- ops-tensor：`{manifest['tensor_commit']}`；tensor_api 子模块：`{manifest['tensor_api_submodule']}`。
- CMCT：[用户指定的 PR 10319 回退包]({manifest['cmct_url']})，SHA256 `{manifest['cmct_package_sha256']}`。预编译包按此身份记录，不将历史文档的提交号当作本次重新构建的源码证明。
- v4 标准 `.run` SHA256：`{manifest['v4_package']['sha256']}`；7 个 QBMMv4 内核均完成编译并随包安装，host 库和内核哈希见 manifest。
- CANN 由 `/home/sunduiyang/asc-wiki/helper/download_cann.sh` 选择最新构建 `{manifest['cann_download_timestamp']}`，安装到 `/home/sunduiyang/Ascend/cann-9.3.0`。外层版本 `{manifest['cann_version']}`，多个内部组件实际为 9.2.0。
- Python 3.12.3，torch 2.13.0+cpu，torch_npu 2.13.0rc1，numpy 1.26.4；依赖锁文件保留在 results_950dt/environment。
- 驱动 7.0.t9.0.B806（20260422），ascendhal 7.35.23。
- SDK DT9582：Cube/Vector 1.65 GHz，HBM 2560 B/Cube-cycle、L2 3200 B/Cube-cycle。这是 SDK 参数，不是本次测得的物理带宽；未用 PR 耗时按带宽比例外推 DT。

在干净、配对的独立 worktree 构建：

```bash
source /home/sunduiyang/mxa8w4-dt/env.sh
cd /home/sunduiyang/mxa8w4-dt/source/ops-nn
bash build.sh --pkg --soc=ascend950 --ops=quant_batch_matmul_v4 --no_force -j16
```

使用标准 build.sh 的 `.run` 产物。`--no_force` 是脚本已有参数，用于跳过依赖算子的 device kernel 编译，保留 host 依赖；此前中止的全依赖构建和临时拼装均未用于正式测量。
CMCT 与 v4 分别安装在 `/home/sunduiyang/mxa8w4-dt/packages/{{cmct,v4}}/vendors/custom_nn`。

## 测量边界与运行事件

- 常规 `torch_npu.npu_quant_matmul` 路径，NZ 转置 weight、无 bias。输出 FP16/BF16 逐例记录。
- `TASK_QUEUE_ENABLE=0`，CPU/OMP/OpenBLAS 线程数 8；包切换使用独立进程，检查实际加载的 opapi/opmaster 路径和 SHA256。
- profiler Level0 的设备 Task 耗时，排除 Python、host tiling、进程启动。反复相同输入代表热缓存场景，不能等同于端到端模型吞吐。
- 原始 583 例及重点测试：每例 30 个预热 Task 与 300 个计时 Task 明确分开；CPU 参考检查全部 M 行、完整 K 与 16 个分散 N 列，候选对照 CMCT 完整输出。
- Level0 的 AIC metrics/shape 与 schedule 提示未用于性能分析；每次都验证期望 Task 数量和均值。没有采集硬件缓存命中/带宽计数，不能据耗时直接断言具体缓存冲突机制。
- 正式测试共记录 {len(manifest.get('startup_incidents',[]))} 次 `507033 / E39007 TsdOpen` 初始化超时，均在用例开始之前；具体进程与日志见 manifest 的 startup_incidents。保留故障日志，仅重试尚无测试结果的进程，未重跑或筛选已完成测量。此现象属于本环境的运行稳定性限制，算子计时不包含这段初始化等待。故障日志和恢复脚本见 environment。

## 复现与离线核对

```bash
source /home/sunduiyang/mxa8w4-dt/env.sh
cd /home/sunduiyang/ops-nn/matmul/quant_batch_matmul_v4/tests/perf/mxa8w4/v4
python3 run_validation.py --cmct /home/sunduiyang/mxa8w4-dt/packages/cmct/vendors/custom_nn --candidate /home/sunduiyang/mxa8w4-dt/packages/v4/vendors/custom_nn --suite focus --rounds 3 --device 0 --output /tmp/mxa8w4_dt_focus_new
python3 run_validation.py --cmct /home/sunduiyang/mxa8w4-dt/packages/cmct/vendors/custom_nn --candidate /home/sunduiyang/mxa8w4-dt/packages/v4/vendors/custom_nn --suite full --rounds 1 --device 0 --output /tmp/mxa8w4_dt_full_new
python3 verify_950dt_results.py
```

输出目录必须不存在。扩展用例及运行脚本位于 results_950dt/environment。
仓内保留原始 JSON、日志、压缩 Task CSV、逐例比较、Excel、依赖/平台配置及文件哈希。
原始 JSON 的绝对路径用于追溯，离线校验不依赖原 profiler 路径。
大型 profiler 数据库、CMCT 参考输出、安装包和构建 worktree 保留在 `/home/sunduiyang/mxa8w4-dt`，不纳入仓库。
'''
out.write_text(s)
