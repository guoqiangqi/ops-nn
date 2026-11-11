# TP8 ReplaySSM 通信片段测试

安装匹配 Python／ARM 架构的算子 wheel，并准备好 CANN 与 DSL 0.8 环境。以下独立 MC2 入口支持仅包含 MC2 的包，普通 Python 自动启动本机八个 worker；共享机器通过外层调度器预约设备。

## 独立算子

```bash
python test/mega_recurrent_kda_replayssm_mc2/probe_mc2_only.py
```

固定 TP8、每 rank B8、总 B64、S8，32 AIC/64 AIV、28 路。控制和统计走 CPU Gloo，只有一个 HCCL 业务组，默认通信 buffer 配置 16 MiB。脚本选择已安装算子包配套的 tuner，并打印实际路径；如果仍显示 `WHOLE_MS_log_marker`，应更新包，清理环境变量无法改变包内的旧库。

先检查 eager 重复性、poisoned-output 图回放、Conv/replay 状态对齐及 checkpoint 只读，再采集完整 Mega 计算加 RS 的 msprof Task 跨度。该一致性检查不构成独立数学 golden 验收。

默认一次图执行包含十次逻辑调用，每次使用独立可变 Conv/replay 状态，共享只读 checkpoint 和权重；全部状态在图外恢复。相比单调用图增加约106 MiB/rank可变状态，不增加通信组或CCU计划。采样按五块、每块十次预热和十次计时，各rank求十次均值后取八卡最大，再取五块中位数，保留首调用。Commit和AG不在计时范围；不显式驱逐L2。

日志打印主指标 `primary_complete_compute_RS_Task_us` 和单独标注的旧口径诊断。完整任务跨度、Event和活跃CCU时间含义不同，不能相互替代，也不承诺复现某个历史绝对耗时。

## 已有数据重新解析

```bash
python test/mega_recurrent_kda_replayssm_mc2/reparse_mc2_tasks.py path/to/task_run_ID
```

只读已有八rank profile，不导入Torch或访问NPU。按明细表结构及原始JSON的Task身份、数量、开始时间、持续时间核对所有候选CSV；匹配同一批Task的重复导出只统计一次，不按文件新旧或有利数值挑选。缺失任务、时间不符或归属歧义仍拒绝生成验收值。新分析写入独立子目录，保留400次调用、首调用及各候选表的核对记录。

## 独立数学与八卡通信精度

```bash
python test/mega_recurrent_kda_replayssm_mc2/probe_mc2_accuracy.py
# 不访问NPU的解析解/负对照自检：
python test/mega_recurrent_kda_replayssm_mc2/probe_mc2_accuracy.py --cpu-self-test
```

同一固定shape，每rank使用不同的投影权重与状态。独立FP32 CPU数学参考保留公开BF16/FP16边界，检查本rank完整投影输出、Conv、replay_u/k/decay；八份CPU参考输出经原生HCCL ReduceScatter形成最终分片的对照，不使用MC2的eager输出生成golden。额外检查checkpoint、未使用Conv槽位、输入及索引不变。

默认包含两组输入：完整接受数，以及0～S混合接受数；同地址更新hidden/counts，分别检查eager与三次poison图回放。阈值为 `abs(error) <= 0.005 + 0.005 * abs(reference)`，不允许非有限值。CPU解析解自检不代替真实八卡执行；该入口也不声称覆盖所有shape或完整模型。

## 含Commit与AG的片段

此入口需要包含纯ReplaySSM和Commit的完整K3 wheel：

```bash
python test/mega_recurrent_kda_replayssm_mc2/probe_tp8_replayssm_direct.py
# 不捕获图时：
python test/mega_recurrent_kda_replayssm_mc2/probe_tp8_replayssm_direct.py --mode eager
```

默认启动本机八个 torchrun worker，运行 `npugraph_ex` 完整图。测试文件没有账号、服务器、历史源码 SHA 或调度器检查；共享机器的预约由外层启动环境负责。

范围为 TP8、每 rank B8、S8；AG 后总 batch 为 64，输入为 `[64,8,7168]`。脚本保留 Commit 与 AG 的重叠，对照原版 ReplaySSM 加完整 RS 与内部完成 RS 的 MC2。两条路径复用同一个业务 CCU-MS 通信组；默认 WORLD 仅作控制／统计，配置为 AICPU_TS，避免额外创建 MS 通信域。MC2 输出不得再次 RS。

运行前检查 eager 输出、Conv/replay/checkpoint 状态、CPU Commit 和输出重写，图捕获后再检查四轮状态演进。独立 KDA CPU golden 验收另行执行。

测量次数统一使用 5 个测量块，每块独立预热 10 次，再计时 10 次。先计算每个 rank 的单次平均耗时，每块取八卡中的最大值，最后取 5 块的中位数。脚本默认参数即此配置；结果中的 `measurement_protocol_matches` 表示次数配置是否符合要求。预热和块间同步不计入计时，状态在各块间连续演进。

本脚本的 NPU Event 耗时包含完整的 Commit、AG、KDA、RS 和图提交间隔，wall time 单独保留。这两项用于片段诊断，不能代替算子性能验收。算子主性能应通过 msprof 统计每次 Mega 计算与完整 RS 的设备 Task 跨度，并按上述 5 块口径汇总；不计入 Commit、AG，也不把计算与通信的独立中位数相加。

如需只检查已安装包的资源完整性，可使用标准库审计入口：

```bash
python test/mega_recurrent_kda_replayssm_mc2/probe_k3_tp8_mc2.py --check-package
```

该审计比较包内 receipt 与资源，不锁定历史源码版本，也不访问 NPU。
