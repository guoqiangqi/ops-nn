# NLLLoss 性能调优报告（ascend910b）

**状态**: ✅ 软目标达成（custom/baseline geomean 0.519 ≤ 0.60）

> 算子：`NLLLoss`（`experimental/loss/nll_loss`，ascend910b 原生 AscendC/MemBase）。
> 基线：CANN 内置 `aclnnNLLLoss` 组合实现（deployed `libopapi.so`）。
> 计时口径：env-switch host wall-clock（同一 bench 源码两侧、warmup=15/timed=50，含 aclnn 两段式 launch/GetWorkspaceSize/sync 地板），真机 ascend910b（910B3）device 0 实测。
> 精度不变量：每次迭代后重跑 ATK ST（32/32，double_benchmark），保持 100% 通过方保留该迭代。
> 软目标：custom/baseline ≤ 0.60（越小越快）。方法/证据：`tests/reports/perf/`（run_perf.sh、perf_results*.json、iter{1,2}_profile.txt）。

## 1. 基线快照（调优前 = Step 4 comparative）
custom/baseline geomean **1.37**（mean custom 129.6us / baseline 77.5us）。大 N 明显劣势：fp32/mean(N=65536) 2.00、bf16/none(N=65536) 3.01、fp16/mean 2.05、fp16/none 1.81、fp32/sum 1.59；小 N 领先（bf16/mean 0.58、fp16/sum 0.74）。
根因（profile）：逐样本 scalar `GetValue` gather（3 次 GM 标量读/样本）占满 scalar pipe（大 N scalar_ratio 0.92–0.95），MTE2/vector 闲置；且 workspace 固定 ~33.5MB。

## 2. 迭代记录（bounded loop，≤3 迭代，用 2 迭代收敛）

| 迭代 | profile 瓶颈 | 采用优化（单杠杆） | 精度(ATK ST) | custom/baseline geomean |
|---|---|---|---|---|
| 基线 | scalar-latency-bound（scalar_ratio ~0.95） | — | 32/32 | 1.37 |
| 迭代1 | 同上（逐样本 GetValue gather） | **向量化批量 gather**：批量 DataCopyPad target/x 行入 UB + Gather intrinsic 取 x[i,t]/weight[t] + ReduceSum；大 C 保留 scalar fallback（tiling useVectorPath）；忽略掩码用算术 keep=min(\|target−ignore\|,1) | 32/32 ✅ | **0.613** |
| 迭代2 | host launch floor 主导（kernel 仅 ~15–20us） | **right-size workspace**：去模板固定 16MB `WS_SYS_SIZE`，usrSize 按需（多核 512B slot / 单核 0）；reduce slot 改经 `GetUserWorkspace`（顺带修复迭代1 slot 落 SyncAll 系统区隐患）。workspace 33.5MB→16.8MB(−50%) | 32/32 ✅ | **0.519** |
| 停止 | — | 软目标达成 + 收益递减（1.37→0.613→0.519）+ 剩余 >0.60 仅小 N（受 aclnn 两段式 launch 地板主导，非 kernel、非大 N 目标） | — | — |

迭代1 device kernel time 降 6–14×（fp32/mean 261.6→19.3us、bf16/none 247→19.0us），scalar_ratio 0.95→~0.22、MTE2 0.005→~0.46（转为 MTE2-bound 的高效区）。迭代2 custom host wall-clock 全 9 例 −14.5%（baseline 持平，归因隔离）。

## 3. 最终逐用例对比（调优前 → 调优后，custom/baseline，越小越快）

| 用例 | shape | dtype | reduction | 调优前 c/b | 调优后 c/b | 达标(≤0.60) |
|---|---|---|---|---|---|---|
| fp32_mean_xlarge | N=65536,C=32 | fp32 | mean | 2.00 | **0.320** | ✅ |
| fp16_mean_xlarge | N=65536,C=32 | fp16 | mean | 2.05 | **0.362** | ✅ |
| bf16_sum_large | N=20000,C=16 | bf16 | sum | 1.00 | **0.415** | ✅ |
| bf16_none_xlarge | N=65536,C=32 | bf16 | none | 3.01 | **0.423** | ✅ |
| fp16_none_large | N=20000,C=16 | fp16 | none | 1.81 | **0.554** | ✅ |
| fp32_sum_large | N=20000,C=16 | fp32 | sum | 1.59 | **0.575** | ✅ |
| bf16_mean_small | N=256,C=8 | bf16 | mean | 0.58 | **0.577** | ✅ |
| fp16_sum_small | N=256,C=8 | fp16 | sum | 0.74 | 0.713 | ✗（小 N，host 地板主导） |
| fp32_none_small | N=256,C=8 | fp32 | none | 1.13 | 1.023 | ✗（小 N，host 地板主导） |

**总体**：geomean custom/baseline **1.37 → 0.519**（mean custom 129.6us → 38.0us，baseline 持平 ~78us）。**7/9 用例 ≤0.60；全部大 N（N≥20000）用例达标（0.32–0.575）**。

## 4. 结论与限制
- 软目标 **达成**：geomean 0.519 ≤ 0.60，Step 4 诊断的大 N 劣势（1.8–3×）已消除并反转为 0.32–0.58× 领先。
- 未达标的 2 例均为小 N（N=256）：kernel 已降至 ~15–20us，端到端 host wall-clock 被 aclnn 两段式 `GetWorkspaceSize`/launch/`SyncStream` 固定地板（~25–35us）主导，属 kernel 之外的调用开销，非本轮大 N 优化目标；继续优化边际收益低。
- 口径为端到端 host 时延；纯 device kernel-time 迭代后降 6–14×（见 iter1_profile.txt）。基准存在 run-to-run 噪声（geomean ±0.04），已用多次 run + 同机 baseline 对照隔离，结论稳健。
- 精度全程不变量：每迭代 ATK ST 32/32 double_benchmark PASS（主 Agent 独立复跑复核）。
