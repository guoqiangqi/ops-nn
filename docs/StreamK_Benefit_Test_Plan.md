# StreamK 收益场景边界分析与测试计划

本文档用于系统性探索 QBMM MX StreamK 相对 ASWT 的收益边界。核心目标不是只证明某几个 shape 有收益，而是回答三类问题：

1. 什么 shape 明显适合 StreamK。
2. 哪些边界附近 StreamK 与 ASWT 打平或反而变差。
3. 当前 tiling 准入条件、base block 和 L1 选择是否覆盖了真实收益区间。

默认按 Ascend950 当前测试环境 `C = usedCoreNum = AIC core 数 = 32` 设计。如果实际 tiling 日志里的 `usedCoreNum` 不是 32，所有 `T/C`、`R=T%C` 和 `S~=C/T` 的结论应按实际 `C` 重算。本轮实验固定 `batchC=1`，不探索 batch 轴放大后的收益边界。

## 1. 实验变量与观测指标

### 1.1 基本符号

```text
C  = AIC core 数，通常等于 tiling data 中 usedCoreNum
BM = baseM
BN = baseN
BK = baseK
T  = ceil(M / BM) * ceil(N / BN)            # batchC=1 时的 MN tile 总数
R  = T % C                                  # ASWT 最后一波 tail tile 数
S  = ceil(K / singleCoreK)                  # 单个 MN tile 沿 K 拆出的份数
```

StreamK 的收益主要来自：

```text
调度收益       : 提高 T < C 或 R 很小时的 core-slot 利用率
尾波收益       : 只对最后一波 tail tile 做 split-K，缩短长尾
MTE2 搬运收益  : 保持更大的 baseM/baseN，减少 ASWT 为填核切小 MN 后的重复搬运
```

StreamK 的代价主要来自：

```text
workspace partial 写入
workspace partial 读取
AIV epilogue reduction
MX scale 额外搬运与 L0Scale 装载
更复杂的 AIC/AIV 同步
```

### 1.2 每个 case 必须记录的字段

每条 case 至少记录：

| 类别 | 字段 |
| --- | --- |
| shape | `M, N, K, dtype, scale dtype, transpose, group_size` |
| tiling | `baseM, baseN, baseK, singleCoreK, kL1, usedCoreNum, stepKa, stepKb, scaleKL1, nBufferNum` |
| 派生量 | `T, R, S, T/C, R/C, K/S` |
| 性能 | `ASWT cst_perf_us`, `StreamK cst_perf_us`, `speedup = ASWT / StreamK` |
| 正确性 | `precision_status`, `cst_precision`, `memory_oob_status` |
| profiler | `task_time median`, `op_statistic Avg/Min/Max`, 可选 `l2_cache`, `pipe utilization` |

建议每个 case 至少跑 5 次 TTK 或把 `--run` 提高到 10，用 median 作为性能值。单次结果只适合快速筛选，不适合作为边界结论。

### 1.3 基线构造

为了比较公平，建议准备两个可切换插件目录：

```text
ops-nn_aswt     : StreamK tiling 禁用或优先级低于 ASWT
ops-nn_streamk  : StreamK tiling 开启，必要时使用 debug gate 强制进入 StreamK
```

优先跑两阶段实验：

1. **强制 StreamK 扫描**：暂时放开收益准入，只保留正确性和格式限制，用来观察真实 speedup 边界。
2. **准入条件验证**：恢复/调整准入 gate，检查 gate 是否覆盖 `speedup > 1.03` 或 `speedup > 1.05` 的区域，同时拒绝负收益区域。

## 2. 场景 A：小 MN 大 K

### 2.1 收益逻辑

当 `T <= C/2` 时，ASWT 从第一波开始就无法填满 core：

```text
U_aswt_small = T / C
Time_aswt_small ~= Cost(K)
```

StreamK 把每个 MN tile 沿 K 拆成 `S` 份：

```text
T_streamk_small = T * S
Time_streamk_small ~= ceil(T * S / C) / S * Cost(K) + Reduce(S)
```

理想收益条件：

```text
ceil(T * S / C) / S + Reduce(S) / Cost(K) < 1
```

边界预期：

| 条件 | 预期 |
| --- | --- |
| `T/C <= 1/4` 且 `K >= 8192` | 高概率收益明显 |
| `1/4 < T/C <= 1/2` 且 `K >= 8192` | 可能收益，取决于 reduction 和 scale 开销 |
| `1/2 < T/C < 1` | 小 MN 全 split-K 收益下降，可能应转 tail/DPSK 或 ASWT |
| `K <= 2048` | workspace/reduction/scale 开销占比高，容易无收益 |
| `K = 4096` | 重要边界点，需实测是否已足够摊薄开销 |

### 2.2 小 MN 大 K 用例矩阵

按 `BM=BN=256` 估算 `T`，实际分析时用 tiling 日志中的 `baseM/baseN` 重算。

| 组 | M | N | T 估算 | K 扫描 | 目的 |
| --- | ---: | ---: | ---: | --- | --- |
| A1 | 1 | 256 | 1 | 4096,8192,16384,32768 | decode 极小 M，验证 reduction 开销边界 |
| A2 | 16 | 512 | 2 | 4096,8192,16384,32768 | 小 token 场景 |
| A3 | 128 | 512 | 2 | 2048,4096,8192,16384 | 已有 case 附近，找 K 下界 |
| A4 | 256 | 256 | 1 | 1024,2048,4096,8192,16384 | 单 MN tile，最纯 SK 场景 |
| A5 | 256 | 512 | 2 | 1024,2048,4096,8192,16384 | `T/C=1/16` |
| A6 | 512 | 512 | 4 | 1024,2048,4096,8192,16384 | `T/C=1/8` |
| A7 | 512 | 1024 | 8 | 2048,4096,8192,16384 | `T/C=1/4` |
| A8 | 1024 | 1024 | 16 | 2048,4096,8192,16384 | `T/C=1/2` 小 MN 上界 |
| A9 | 1024 | 1536 | 24 | 4096,8192,16384 | 超过小 MN 上界，观察是否退化 |
| A10 | 1024 | 2048 | 32 | 4096,8192,16384 | 满一波 control，StreamK 不应有明显收益 |

### 2.3 transpose 组合补充矩阵

第一类小 MN 调度收益的边界必须覆盖四种 `transA/transB` 组合，因为 ASWT 的尾轴对齐规则会改变最小合法 `baseM/baseN`，进而改变 `T_aswt_max`。

对每个重点 shape，补跑：

| trans 组 | transA | transB | 预期影响 |
| --- | --- | --- | --- |
| TT0 | false | false | 常规 ND/ND 基线，`baseMAlign=16`，`baseNAlign=elements_in_32B(B)` |
| TT1 | false | true | N 方向可按 16 对齐，ASWT 可能切出更大的 `T_aswt_max` |
| TT2 | true | false | M 方向受 `elements_in_32B(A)` 对齐影响，ASWT 可切分能力可能下降 |
| TT3 | true | true | M/N 对齐组合都变化，是判断 gate 稳定性的必要 case |

建议至少对以下 shape 做四种 transpose 全覆盖：

| 组 | M | N | K 扫描 | 目的 |
| --- | ---: | ---: | --- | --- |
| AT1 | 128 | 512 | 4096,8192,16384 | 已有性能 case 附近，观察转置后 `T_aswt_max` 是否变化 |
| AT2 | 256 | 256 | 4096,8192,16384 | 单 MN tile，检查 StreamK 纯 SK 路径稳定性 |
| AT3 | 512 | 512 | 4096,8192,16384 | `T/C=1/8` 附近，观察对齐变化是否影响准入 |
| AT4 | 1024 | 1024 | 4096,8192,16384 | `T/C=1/2` 边界，最适合验证 gate 是否因 transpose 变化而翻转 |
| AT5 | 768 | 768 | 4096,8192,16384 | 非 256 整倍数，检查 tail-axis 对齐与 base 候选合法性 |

记录时需要把每种 transpose 下的以下字段放在同一张表中对比：

```text
transA/transB
baseMAlign/baseNAlign/baseKAlign
T_aswt_max
ASWT selected baseM/baseN/baseK
StreamK selected baseM/baseN/baseK
T_sk/S_actual
speedup
```

如果同一 shape 在不同 transpose 下 `T_aswt_max` 从 `<Ceff` 变成 `>=Ceff`，说明第一类调度收益 gate 必须以 transpose 后的合法候选重新计算，不能复用默认 ND/ND 的结论。

### 2.4 小 MN 场景的边界判定

对每个 `T`，找最小盈利 `K_min(T)`：

```text
K_min(T) = min K where speedup(StreamK vs ASWT) >= 1.03 and precision PASS
```

最终输出建议形成下表：

| T/C | K=1024 | K=2048 | K=4096 | K=8192 | K=16384 | K=32768 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1/32 |  |  |  |  |  |  |  |
| 1/16 |  |  |  |  |  |  |  |
| 1/8 |  |  |  |  |  |  |  |
| 1/4 |  |  |  |  |  |  |  |
| 1/2 |  |  |  |  |  |  |  |
| 3/4 |  |  |  |  |  |  |  |
| 1 |  |  |  |  |  |  |  |

## 3. 场景 B：tail/DPSK 低利用率

### 3.1 收益逻辑

ASWT 的完整波已经能填满 core，但最后一波只剩 `R` 个 MN tile：

```text
R = T % C
0 < R <= C/2
```

StreamK 只把 tail tile 沿 K 拆分：

```text
Time_tail_aswt ~= Cost(K)
Time_tail_streamk ~= ceil(R * S / C) / S * Cost(K) + Reduce(S)
```

理想收益条件：

```text
ceil(R * S / C) / S + Reduce(S) / Cost(K) < 1
```

边界预期：

| 条件 | 预期 |
| --- | --- |
| `R/C <= 1/8` | tail 空转严重，理论收益最大，但 `S` 大，reduction 开销也大 |
| `1/8 < R/C <= 1/2` | 稳定收益区，尤其 `K >= 8192` |
| `R/C > 1/2` | ASWT tail 利用率已经不低，StreamK 通常不应准入 |
| `R = 0` | 无 tail，StreamK 不应准入 |
| 完整波数 `q=floor(T/C)` 很大 | 全局收益被稀释，只适合局部 tail 优化 |

### 3.2 tail 用例矩阵

这里选择 `M/N` 都是 256 的整数倍，使 `T = ceil(M/256)*ceil(N/256)` 可控。

| 组 | M | N | T | R | R/C | K 扫描 | 目的 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B0 | 1024 | 2048 | 32 | 0 | 0 | 4096,8192,16384 | 无 tail control |
| B1 | 768 | 2816 | 33 | 1 | 1/32 | 4096,8192,16384,32768 | 极小 tail，验证 reduction 是否过大 |
| B2 | 512 | 4352 | 34 | 2 | 1/16 | 4096,8192,16384,32768 | 小 tail |
| B3 | 1024 | 2304 | 36 | 4 | 1/8 | 2048,4096,8192,16384 | 典型 tail 收益 |
| B4 | 1280 | 2048 | 40 | 8 | 1/4 | 2048,4096,8192,16384 | 中等 tail |
| B5 | 1536 | 2048 | 48 | 16 | 1/2 | 2048,4096,8192,16384 | tail 准入上界 |
| B6 | 1792 | 1792 | 49 | 17 | 17/32 | 4096,8192,16384 | 超过上界，应拒绝或无收益 |
| B7 | 2048 | 2048 | 64 | 0 | 0 | 4096,8192,16384 | 多完整波 control |

为了观察完整波数对全局收益的稀释，可以固定 `R=4/8/16`，增加 `T`：

| 组 | T 目标 | 示例 M,N | R | 目的 |
| --- | ---: | --- | ---: | --- |
| B8 | 36 | 1024,2304 | 4 | `q=1`，tail 占比大 |
| B9 | 68 | 1024,4352 | 4 | `q=2`，收益被稀释 |
| B10 | 132 | 1536,5632 | 4 | `q=4`，验证全局收益是否仍可见 |

### 3.3 tail transpose 补充矩阵

tail/DPSK 的 `R=T%C` 同样会受 ASWT 合法 base 候选影响。虽然 tail 路径通常要求 `M/N` 256 对齐，但 transpose 变化会影响 ASWT 是否需要改小 `baseM/baseN` 来满足尾轴、L0/L1 或 MMAD 约束。

建议对以下 tail 边界 case 补跑四种 transpose：

| 组 | M | N | T 估算 | R | K 扫描 | 目的 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| BT1 | 768 | 2816 | 33 | 1 | 8192,16384 | 极小 tail，验证 transpose 是否改变 ASWT max/fullfill 能力 |
| BT2 | 1024 | 2304 | 36 | 4 | 4096,8192,16384 | 典型 tail |
| BT3 | 1536 | 2048 | 48 | 16 | 4096,8192,16384 | `R=C/2` 上界 |
| BT4 | 1792 | 1792 | 49 | 17 | 8192,16384 | 超过上界，验证不同 transpose 下是否仍应拒绝 |

对 tail 结果需要同时记录：

```text
T_aswt_selected
T_aswt_max
R_selected
R_max_candidate
tailMnCnt
streamKCnt
singleCoreK
```

如果 `selected ASWT base` 与 `T_aswt_max base` 差异较大，需要分别分析：当前 ASWT 实际选择导致的 tail，和理论最大切分下是否仍存在 tail。

### 3.4 tail 场景的边界判定

建议输出：

```text
speedup_tail(R, K, q)
```

重点找三个边界：

1. `R_max(K)`：在给定 K 下，`R` 增大到多少后 StreamK 不再收益。
2. `K_min(R)`：在给定 R 下，K 至少多大才能覆盖 reduction/workspace 开销。
3. `q_max(R,K)`：完整波数量变大后，全局 speedup 何时低于 1.03。

## 4. 场景 C：ASWT 小 base 块导致 MTE2 重复搬运

### 4.1 收益逻辑

ASWT 为了制造足够 `MN tile`，可能把 `baseM/baseN` 切小。这样虽然 core 数够了，但 A/B 数据和 MX scale 会被更多 tile 重复从 GM 搬到 L1。

粗略估算：

```text
mCnt = ceil(M / BM)
nCnt = ceil(N / BN)

A_data_bytes     ~= nCnt * M * K * dtypeA_size
B_data_bytes     ~= mCnt * N * K * dtypeB_size
A_scale_bytes    ~= nCnt * M * ceil(K / 64) * 2 * scale_size
B_scale_bytes    ~= mCnt * N * ceil(K / 64) * 2 * scale_size

MTE2_total ~= A_data_bytes + B_data_bytes + A_scale_bytes + B_scale_bytes
```

当 ASWT 使用更小的 `BM_aswt/BN_aswt`，而 StreamK 可以保留更大的 `BM_sk/BN_sk` 时：

```text
nCnt_sk < nCnt_aswt  => A data/scale 重复搬运减少
mCnt_sk < mCnt_aswt  => B data/scale 重复搬运减少
```

该场景的收益不一定表现为 `T<C` 或 `R` 很小，而可能来自更少 MTE2 重复搬运、更少 tile 调度和更好的 blocking。

### 4.2 MTE2 用例矩阵

这些 case 的核心是比较 ASWT 和 StreamK 实际 tiling 出来的 `baseM/baseN`。如果两者 base 一样，则该 case 不能证明 MTE2 收益，需要换 shape 或调整 tiling 候选。

| 组 | M | N | K 扫描 | 预期观察 |
| --- | ---: | ---: | --- | --- |
| C1 | 512 | 512 | 4096,8192,16384 | ASWT 可能切小 MN 以填核；StreamK 可用较大 MN |
| C2 | 512 | 1024 | 4096,8192,16384 | A 被 N tile 重复搬运，观察 BN 变大收益 |
| C3 | 1024 | 512 | 4096,8192,16384 | B 被 M tile 重复搬运，观察 BM 变大收益 |
| C4 | 768 | 768 | 4096,8192,16384 | 非 2 次幂 tile 组合，观察 base 选择边界 |
| C5 | 1024 | 1024 | 4096,8192,16384 | `T/C=1/2` 附近，兼有小 MN 与搬运收益 |
| C6 | 256 | 4096 | 4096,8192,16384 | M 很小、N 长，A 重复搬运敏感 |
| C7 | 4096 | 256 | 4096,8192,16384 | N 很小、M 长，B 重复搬运敏感 |
| C8 | 512 | 2048 | 4096,8192,16384 | 中等长轴 |
| C9 | 2048 | 512 | 4096,8192,16384 | 对称长轴 |

### 4.3 MTE2 transpose 补充矩阵

第三类 MTE2 重复搬运收益尤其需要覆盖 transpose，因为转置会改变哪个维度是尾轴、哪个维度的 base 对齐更紧，从而影响 ASWT 为填核时能切到多小。

建议对以下 MTE2 case 做四种 transpose 全覆盖：

| 组 | M | N | K 扫描 | 重点观察 |
| --- | ---: | ---: | --- | --- |
| CT1 | 512 | 1024 | 4096,8192,16384 | N 长，A 重复搬运敏感；观察 `nCnt_aswt/nCnt_sk` |
| CT2 | 1024 | 512 | 4096,8192,16384 | M 长，B 重复搬运敏感；观察 `mCnt_aswt/mCnt_sk` |
| CT3 | 256 | 4096 | 4096,8192,16384 | 极长 N，转置后 BN 对齐变化可能显著 |
| CT4 | 4096 | 256 | 4096,8192,16384 | 极长 M，转置后 BM 对齐变化可能显著 |
| CT5 | 768 | 768 | 4096,8192,16384 | 非整倍数，观察 tail-axis 对 MTE2 gate 的影响 |

每个 transpose 组合都要计算：

```text
MTE2_est_aswt
MTE2_est_streamk
mCnt_aswt / mCnt_sk
nCnt_aswt / nCnt_sk
mte2_reduction_ratio
speedup
```

如果某个 shape 只有部分 transpose 组合有 MTE2 收益，说明第三类 gate 也必须以 transpose 后的合法 base 候选和重复搬运估算为准，不能只按 shape 的 M/N 比例判断。

### 4.4 MTE2 场景的额外 profiler 指标

除了 `task_time`，建议额外解析：

```text
mindstudio_profiler_output/l2_cache_*.csv
mindstudio_profiler_output/op_statistic_*.csv
```

如果 profiler 能提供 pipe utilization 或 memory 指标，优先记录：

```text
MTE2 active / stall
L2 hit rate
L2 read bytes
AIC pipe utilization
```

如果 profiler 指标不稳定，至少用 tiling 估算量做辅助：

```text
MTE2_est_aswt
MTE2_est_streamk
MTE2_reduction_ratio = MTE2_est_streamk / MTE2_est_aswt
```

期望看到：

```text
MTE2_reduction_ratio < 1
且 StreamK speedup > 1
```

如果 `MTE2_reduction_ratio < 1` 但性能无收益，说明 workspace/reduction 或 L1/L0 循环开销抵消了搬运收益。

## 5. 负收益与准入拒绝用例

这些 case 用来验证 StreamK gate 不应误入：

| 组 | M | N | K | 原因 |
| --- | ---: | ---: | ---: | --- |
| N1 | 2048 | 2048 | 4096 | `T=64,R=0`，ASWT 已充分并行 |
| N2 | 1792 | 1792 | 8192 | `T=49,R=17>C/2`，tail 利用率不算低 |
| N3 | 1024 | 2048 | 1024 | 满一波且 K 小 |
| N4 | 512 | 512 | 1024 | 小 MN 但 K 小，reduction 开销可能过大 |
| N5 | 384 | 768 | 8192 | 非 256 对齐，验证 tail gate 和边界处理 |

负收益 case 的结论同样重要，因为最终准入 gate 应该拒绝它们。

## 6. 推荐执行顺序

### 7.1 快速筛选

先跑小集合，确认趋势：

```text
A3, A4, A6, A8, A10
B0, B1, B3, B5, B6
C1, C2, C3, C6, C7
N1, N2, N4
```

每个 case 先跑：

```text
K = 4096, 8192, 16384
```

如果 `K=4096` 已有收益，再补 `K=2048` 找下界；如果 `K=16384` 仍无收益，优先检查 tiling 是否真的进入 StreamK 和 base 是否有差异。

### 7.2 完整扫描

完整扫描顺序：

1. 小 MN 大 K：先确定 `K_min(T)`。
2. tail/DPSK：再确定 `R_max(K)` 和 `q_max(R,K)`。
3. MTE2：最后看 ASWT 与 StreamK 的 `baseM/baseN` 差异是否能解释收益。
4. 负收益：用于校准 gate。

### 7.3 输出图表

建议最终产物包括：

```text
小 MN heatmap:
  x = K
  y = T/C
  cell = speedup

tail heatmap:
  x = K
  y = R/C
  facet = q
  cell = speedup

MTE2 scatter:
  x = MTE2_reduction_ratio
  y = speedup
  color = K
```

## 7. 当前准入条件验证建议

当前文档中的准入口径可以作为初始假设：

```text
小 MN SK:
  ceil_align(K, 256) >= max(8192, C * 256) / dtypeSize
  mCnt * nCnt <= C / 2

tail/DPSK:
  M % 256 == 0
  N % 256 == 0
  K >= max(8192, C * 128) / dtypeSize
  mCnt * nCnt >= C
  tailMnCnt != 0
  tailMnCnt <= C / 2
```

对 Ascend950 + FP8，若 `dtypeSize=1` 且 `C=32`：

```text
小 MN K threshold   = max(8192, 8192) = 8192
tail K threshold    = max(8192, 4096) = 8192
```

测试要重点验证两个问题：

1. `K=4096` 是否已经存在收益。如果存在，`8192` 阈值偏保守。
2. `T/C` 或 `R/C` 边界是否真的停在 `1/2`。如果 `R=17/32` 也收益，tail gate 偏保守；如果 `R=16/32` 不收益，gate 偏激进。

## 8. Tiling 可编码方案：第一类调度收益

第一类收益不能只判断当前 tiling 下的 `T<C`。更合理的 tiling 判定是：

```text
ASWT 在所有合法 baseM/baseN/baseK 候选中，是否仍无法把 MN tile 数造到 Ceff。
```

也就是先计算：

```text
T_aswt_max = max over legal ASWT base candidates:
    ceil(M / baseM) * ceil(N / baseN)
```

如果 `T_aswt_max < Ceff`，才说明这是 ASWT 在 MN 维度上到达极限后仍填不满核的硬调度收益场景。

### 8.1 需要编码的输入变量

```text
Ceff        = StreamK 可用 AIC core 数。当前可取 aicNum；若 AIC/AIV 绑定变化，可取 min(aicNum, aivNum / 2)
M, N, K     = shape
dtypeA/B    = A/B dtype
scale dtype = MX scale dtype
transA/B    = transpose 组合
l0a/l0b/l0c/l1 size
group_size / MX mode
```

`transA/transB` 必须参与 ASWT 最大 `T` 的计算，因为尾轴对齐不同会改变 `baseM/baseN` 的最小合法粒度：

```text
baseMAlign = transA ? elements_in_32B(dtypeA) : 16
baseNAlign = transB ? 16 : elements_in_32B(dtypeB)
baseKAlign = MX ? 64 : elements_in_32B(dtypeA)
```

FP8 场景中可以先按如下直觉检查：

| transA | transB | baseMAlign | baseNAlign |
| --- | --- | ---: | ---: |
| false | false | 16 | 32 |
| false | true | 16 | 16 |
| true | false | 32 | 32 |
| true | true | 32 | 16 |

最终以代码中的 dtype width 和 tail-axis 规则为准。

### 8.2 ASWT 最大并行度枚举

建议在 host tiling 中新增一个只做估算的 helper：

```cpp
struct AswtParallelLimit {
    uint32_t maxT;
    uint32_t bestBaseM;
    uint32_t bestBaseN;
    uint32_t bestBaseK;
    uint32_t mAlign;
    uint32_t nAlign;
    uint32_t kAlign;
    bool canFillCore;
};
```

伪逻辑：

```text
for baseM in legal_m_candidates(mAlign):
  for baseN in legal_n_candidates(nAlign):
    for baseK in legal_k_candidates(kAlign):
      if not pass_tail_axis_align(baseM, baseN, baseK):
          continue
      if not pass_l0_constraints(baseM, baseN, baseK):
          continue
      if not pass_l1_constraints(baseM, baseN, baseK):
          continue
      if not pass_mmad_shape_constraints(baseM, baseN, baseK):
          continue

      T = ceil(M / baseM) * ceil(N / baseN)
      update maxT and bestBase
```

候选不需要无限枚举，可以先使用和 ASWT/base calculator 一致的合法 base 集合，例如：

```text
M candidates: align range from minBaseM to min(M, 256)
N candidates: align range from minBaseN to min(N, 256)
K candidates: align range from baseKAlign to min(K, l0 legal max)
```

实际编码时优先复用已有 ASWT base calculator 的候选生成与合法性检查，避免 StreamK 自己维护一份不一致的规则。

### 8.3 第一类准入 gate

第一层硬条件：

```text
if T_aswt_max >= Ceff:
    reject small-MN schedule-gain path
```

第二层检查 StreamK 是否能把 K 拆出足够任务：

```text
T_sk = ceil(M / BM_sk) * ceil(N / BN_sk)
S_target = ceil(Ceff / T_sk)
singleCoreK = ceil_align(ceil(K / S_target), 64)
S_actual = ceil(K / singleCoreK)

if T_sk * S_actual < Ceff * fill_ratio_min:
    reject
```

建议 `fill_ratio_min` 先作为实验参数：

```text
fill_ratio_min = 0.75 或 0.875
```

第三层检查 K 是否足以覆盖 split-K 开销：

```text
if singleCoreK < singleCoreK_min:
    reject

if K < K_min_by_T_ratio[T_sk / Ceff]:
    reject
```

`singleCoreK_min` 和 `K_min_by_T_ratio` 应通过实验回填。例如第一轮可先设置：

```text
singleCoreK_min = 1024 或 2048
K_min_by_T_ratio:
  T/C <= 1/16 -> 4096
  T/C <= 1/8  -> 4096 or 8192
  T/C <= 1/4  -> 8192
  T/C <= 1/2  -> 8192 or 16384
```

### 8.4 第一类 cost score

第一类的收益来自调度时间缩短，代价来自 workspace 和 reduction。

```text
aswt_compute_ratio    = 1
streamk_compute_ratio = ceil(T_sk * S_actual / Ceff) / S_actual
schedule_gain_ratio   = aswt_compute_ratio - streamk_compute_ratio
```

估算开销：

```text
partialBytes = T_sk * S_actual * BM_sk * BN_sk * sizeof(float)
reduceBytes  = partialBytes
reduceElems  = T_sk * BM_sk * BN_sk * max(S_actual - 1, 0)
syncCount    = T_sk * S_actual

overhead =
    partialBytes * workspace_write_cost_per_byte
  + reduceBytes  * workspace_read_cost_per_byte
  + reduceElems  * reduce_cost_per_element
  + syncCount    * sync_cost_per_split
```

估算计算收益：

```text
computeWork = M * N * K
gain = schedule_gain_ratio * computeWork * compute_cost_per_mac
```

最终 gate：

```text
accept if gain > overhead * margin
```

初始 `margin` 可取：

```text
margin = 1.05 或 1.10
```

这些 cost 常量不要求一开始精确，应作为 SOC/dtype 相关的可调参数，通过实验拟合。

### 8.5 第一类与第三类的分流

第一类只处理：

```text
T_aswt_max < Ceff
```

如果：

```text
T_aswt_max >= Ceff
```

但 ASWT 为了填核只能选择很小的 `baseM/baseN`，而 StreamK 可以使用更大的 `baseM/baseN` 并把并行度放到 K 维，则应进入第三类 MTE2 重复搬运收益判断，不应混进第一类 gate。

## 9. Tiling 可编码方案：第三类 MTE2 重复搬运收益

第三类场景的核心不是 ASWT 填不满核，而是：

```text
ASWT 能通过切小 baseM/baseN 填满核，但这种填核方式造成 A/B data 和 A/B scale 的 GM->L1 重复搬运过多。
StreamK 用 K 维补并行度，允许选择更大的 baseM/baseN，从而减少重复搬运。
```

因此第三类不能只看 `T<C` 或 `R<C/2`，而要比较两类候选：

```text
ASWT-fill-core candidate:
  目标是 T_aswt >= Ceff，通常 baseM/baseN 更小

StreamK-large-block candidate:
  目标是 baseM/baseN 更大，T_sk 可能小于 Ceff，通过 S_actual 补齐并行度
```

### 9.1 需要编码的候选结构

```cpp
struct MatmulBlockCandidate {
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t mCnt;
    uint32_t nCnt;
    uint32_t mnCnt;
    uint32_t streamKCnt;
    uint32_t singleCoreK;
    uint32_t kL1;
    uint64_t mte2BytesEstimate;
    uint64_t workspaceBytesEstimate;
    double computeScore;
    double mte2Score;
    double overheadScore;
    double totalScore;
};
```

ASWT 候选可以复用 ASWT base calculator 或等价枚举；StreamK 候选则优先从较大的 base 开始，例如：

```text
baseM in {256, 192, 128, 64, ...} aligned by mAlign
baseN in {256, 192, 128, 64, ...} aligned by nAlign
baseK aligned by 64 and limited by L0/L1
```

### 9.2 MTE2 搬运估算

第三类 gate 最重要的是能在 tiling 中计算一个粗粒度搬运量。

对一个候选 `BM/BN/BK`：

```text
mCnt = ceil(M / BM)
nCnt = ceil(N / BN)
```

数据搬运估算：

```text
A_data_bytes ~= nCnt * M * K * dtypeA_size
B_data_bytes ~= mCnt * N * K * dtypeB_size
```

MX scale 搬运估算：

```text
A_scale_bytes ~= nCnt * M * ceil(K / 64) * 2 * scale_size
B_scale_bytes ~= mCnt * N * ceil(K / 64) * 2 * scale_size
```

总搬运：

```text
MTE2_est = A_data_bytes + B_data_bytes + A_scale_bytes + B_scale_bytes
```

这里用 `nCnt` 放大 A，是因为同一片 A 会随不同 N tile 重复搬运；用 `mCnt` 放大 B，是因为同一片 B 会随不同 M tile 重复搬运。scale 也按相同重复因子估算。

对于 StreamK，虽然 K 被切成 `S_actual` 份，但每份只搬 `K/S`，总数据量一阶近似仍是完整 K 的搬运量：

```text
S * Bytes(BM, BN, K/S) ~= Bytes(BM, BN, K)
```

所以第三类收益主要来自 `mCnt/nCnt` 下降，而不是 K 切分本身减少数据总量。

### 9.3 第三类准入 gate

第一层要求 ASWT 确实能填核，否则应归第一类：

```text
if T_aswt_max < Ceff:
    reject MTE2 path and use small-MN schedule path
```

第二层选择一个 ASWT 填核候选：

```text
aswtFill = best legal ASWT candidate where T >= Ceff
```

`aswtFill` 的选择建议不要只取 `T` 最大，因为最小 base 虽然 tile 多，但可能已经不是 ASWT 实际会选的高性能点。更稳妥是按 ASWT 自己的 score 或当前 ASWT calculator 结果取候选；如果拿不到 ASWT 实际候选，再用以下规则：

```text
在 T >= Ceff 的候选中，选择 totalScore 最小或 MTE2_est 不过大的候选
```

第三层选择 StreamK 大块候选：

```text
skLarge = best legal StreamK candidate where:
  T_sk < Ceff
  T_sk * S_actual >= Ceff * fill_ratio_min
  singleCoreK >= singleCoreK_min
```

第四层比较搬运收益：

```text
mte2_reduction_ratio = MTE2_est(skLarge) / MTE2_est(aswtFill)

if mte2_reduction_ratio > mte2_ratio_max:
    reject
```

初始建议：

```text
mte2_ratio_max = 0.85
```

也就是 StreamK 至少要估算减少 15% 以上 MTE2 搬运，才值得进入第三类。

第五层比较搬运收益与额外开销：

```text
mte2_gain =
    (MTE2_est(aswtFill) - MTE2_est(skLarge)) * mte2_cost_per_byte

streamk_overhead =
    workspace_write_bytes * workspace_write_cost_per_byte
  + workspace_read_bytes  * workspace_read_cost_per_byte
  + reduce_elems          * reduce_cost_per_element
  + sync_count            * sync_cost_per_split
```

最终 gate：

```text
accept if mte2_gain > streamk_overhead * margin
```

### 9.4 第三类需要额外考虑的变量

第三类比第一类更依赖访存，所以建议在 tiling 中保留这些可调或可计算变量：

```text
dtypeA_size / dtypeB_size
scale_size
transA / transB
baseMAlign / baseNAlign
mCnt / nCnt
ASWT candidate baseM/baseN/baseK
StreamK candidate baseM/baseN/baseK
MTE2_est_aswt
MTE2_est_streamk
mte2_reduction_ratio
workspaceBytesEstimate
reduceElems
singleCoreK
kL1
nBufferNum
```

还要注意两个形态差异：

```text
N 长、M 小:
  A 的重复搬运更敏感，因为 nCnt 大

M 长、N 小:
  B 的重复搬运更敏感，因为 mCnt 大
```

因此第三类 gate 可以允许非对称倾向：

```text
if nCnt_aswt / nCnt_sk is large:
    A-side MTE2 gain likely

if mCnt_aswt / mCnt_sk is large:
    B-side MTE2 gain likely
```

### 9.5 第三类与 tail/DPSK 的关系

如果 shape 同时满足 tail/DPSK 和 MTE2 大块收益，应优先分开打分：

```text
score_tail = tail schedule gain - tail overhead
score_mte2 = mte2 gain - streamk overhead
```

最终选择：

```text
if max(score_tail, score_mte2, score_small_mn) <= 0:
    reject StreamK
else:
    choose path with max score
```

这样可以避免一个 shape 明明是 MTE2 收益，却被 tail gate 的 `R/C` 边界误拒；也可以避免 tail 理论收益小但 MTE2 大块收益明显的 shape 被漏掉。

### 9.6 第三类实验回填参数

第三类需要通过实验回填以下参数：

```text
mte2_ratio_max
mte2_cost_per_byte
workspace_write_cost_per_byte
workspace_read_cost_per_byte
reduce_cost_per_element
sync_cost_per_split
singleCoreK_min
fill_ratio_min
margin
```

实验结果建议形成：

```text
x = MTE2_est_streamk / MTE2_est_aswt
y = speedup
color = K
shape = long-M / long-N / square
```

如果 `mte2_reduction_ratio < 0.85` 但 `speedup <= 1`，说明 workspace/reduction/sync 代价估得太低，或者当前 StreamK large-block 候选的 L1/L0 pipeline 不够好。

### 9.7 场景 1 + 场景 3 的统一准入流程

本节只考虑第一类小 MN 调度收益和第三类 MTE2 重复搬运收益，不考虑第二类 tail/DPSK。核心思路是先判断 ASWT 依靠合法的最小 `baseM/baseN` 切分是否仍然不能满核；如果不能满核，则 StreamK 只要能通过 K 维切分补足 core，并且收益覆盖额外开销，就可以准入。如果 ASWT 已经能满核，则不再把调度收益作为主要理由，而是比较 ASWT 满核约束下的最小 MTE2 搬运 base 与 StreamK 引入 split-K 后可选择的大 base，判断搬运节省是否覆盖 workspace/reduction/sync 开销。

```mermaid
flowchart TD
    A["输入 shape / dtype / transA / transB / coreNum"] --> B["计算尾轴对齐规则<br/>baseMAlign / baseNAlign / baseKAlign"]
    B --> C["枚举 ASWT 合法 base 候选<br/>满足 L0 / L1 / MX scale / 对齐约束"]
    B --> D["枚举 StreamK 合法 base + splitK 候选<br/>满足 singleCoreK / kL1 / workspace / 对齐约束"]
    C --> E{"hard gate 是否通过<br/>格式、MX、稳定编译区域、workspace"}
    D --> E
    E -- "否" --> R0["拒绝 StreamK<br/>回退 ASWT"]
    E -- "是" --> F["选择 ASWT 最大 MN 并行度候选<br/>baseM/baseN 尽量小"]
    F --> G["计算 T_aswt_max = ceil(M/BMmin) * ceil(N/BNmin)"]
    G --> H{"T_aswt_max < coreNum ?"}
    H -- "是：场景 1" --> I["选择 StreamK 填核候选<br/>要求 mnTileCnt * splitK >= coreNum"]
    I --> J{"K 足够大且 splitK 合理<br/>调度收益 > StreamK 额外开销 ?"}
    J -- "是" --> A1["准入 StreamK<br/>reason = small_mn_core_fill"]
    J -- "否" --> R1["拒绝 StreamK<br/>调度收益不足"]
    H -- "否：场景 3" --> K["选择 ASWT 满核约束下<br/>MTE2 搬运最小 base"]
    K --> L["选择 StreamK 满核约束下<br/>MTE2 搬运最小 base + splitK"]
    L --> M["估算 savedMte2Time<br/>= (MTE2_aswt - MTE2_sk) / bandwidth"]
    M --> N["估算 StreamK extraTime<br/>workspace + reduction + sync"]
    N --> O{"savedMte2Time > extraTime * margin + minGain ?"}
    O -- "是" --> A3["准入 StreamK<br/>reason = mte2_reuse_saving"]
    O -- "否" --> R3["拒绝 StreamK<br/>搬运收益不足"]
```

落地时可以把准入函数写成三层，避免一个条件承担太多职责：

```text
hard gate:
  reject unsupported format / non-MX / illegal align / unstable compile region

scenario 1:
  if ASWT legal min base still gives T_aswt_max < coreNum:
      accept only when StreamK can fill core and schedule_gain > extra_cost

scenario 3:
  if ASWT can already fill core:
      compare min-MTE2 ASWT base and min-MTE2 StreamK base
      accept only when saved_mte2_time > streamk_extra_time * margin + min_gain
```

需要特别注意两个边界：

1. 第一类场景不能只看 `T_aswt_max < coreNum` 就放开。`K` 太小、`splitK` 太碎、workspace/reduction 占比太高时仍会回退。
2. 第三类场景必须在 ASWT “能满核”的候选集合里找最小搬运 base。如果直接在所有 ASWT base 里找最小搬运，可能会选到一个很大的 base，虽然搬运少，但 ASWT 调度并不公平，比较会失真。

## 10. 结果判定规则

建议使用三档结论：

```text
强收益 : speedup >= 1.10，且多次运行稳定
弱收益 : 1.03 <= speedup < 1.10
打平   : 0.97 <= speedup < 1.03
负收益 : speedup < 0.97
```

最终 gate 建议优先覆盖强收益和稳定弱收益，拒绝打平与负收益区域。若某类 case 精度 PASS 但性能波动大，应先增加 run 次数和 profiler 检查，不要直接写入准入策略。

## 11. 单 case 记录模板

```text
case_id:
shape:
  B:
  M:
  N:
  K:
  dtype:
tiling_aswt:
  baseM/baseN/baseK:
  kL1:
  usedCoreNum:
tiling_streamk:
  baseM/baseN/baseK:
  singleCoreK:
  kL1:
  usedCoreNum:
derived:
  T:
  R:
  S:
  T/C:
  R/C:
perf:
  aswt_us:
  streamk_us:
  speedup:
precision:
  status:
notes:
```

## 12. 2026-06-10 实测结果：StreamK docker vs ASWT docker

本轮将本文档中的单 batch 用例生成到服务器用例表，并在两个 docker 中串行执行：

```text
run_dir: /home/guiruoyu/streamk_benefit_runs/20260610_033203
case_csv: /home/guiruoyu/streamk_benefit_runs/20260610_033203/benefit_cases.csv
streamk_result: /home/guiruoyu/streamk_benefit_runs/20260610_033203/streamk_result.csv
aswt_result: /home/guiruoyu/streamk_benefit_runs/20260610_033203/aswt_result.csv
merged_result: /home/guiruoyu/streamk_benefit_runs/20260610_033203/merged_streamk_vs_aswt.csv
analysis_summary: /home/guiruoyu/streamk_benefit_runs/20260610_033203/analysis_summary.md
```

执行顺序为先 `guiruoyu`，再 `guiruoyu2`。`guiruoyu` 中部署 StreamK 代码，`guiruoyu2` 中未部署 StreamK、走 ASWT。两侧执行前均 `source /usr/local/Ascend/cann/set_env.sh`，每侧结束后立刻将结果 CSV、console log 和 msprof 目录备份到 `run_dir`，没有并发运行，也没有覆盖同名结果。

### 12.1 总体结果

| 指标 | 数值 |
|---|---:|
| 总用例数 | 204 |
| ASWT PASS | 204 |
| StreamK PASS | 28 |
| 两边均 PASS 且可比较 | 28 |
| StreamK >=10% 胜出 | 15 |
| StreamK 3%-10% 胜出 | 1 |
| 基本持平(+/-3%) | 1 |
| StreamK 回退 | 11 |
| 可比较样本 median speedup(ASWT/StreamK) | 1.181x |
| 可比较样本 avg speedup(ASWT/StreamK) | 1.957x |

本轮性能收益只统计“两边均 PASS、精度 PASS、`cst_perf_us` 为数字”的 case。StreamK 失败用例不进入 speedup 统计，而是作为准入边界和 kernel 稳定性问题记录。

### 12.2 StreamK 失败分类

| 分类 | 数量 | 含义 |
|---|---:|---|
| runtime_no_output | 167 | 运行期无输出或 AIC_ERROR 类失败 |
| compile_failure | 7 | 常量 shape 编译失败 |
| precision_fail | 2 | 有输出且有 perf，但精度失败 |
| pass | 28 | 可比较的通过样本 |

ASWT 对照侧 204 个 case 全部 PASS，说明本轮用例表本身、MXFP8 scale 和 pertoken_scale 的 shape 生成规则是可用的。StreamK 侧失败集中，说明当前 StreamK tiling/kernel 的可用边界远小于理论收益边界，后续准入条件必须先以稳定性为硬门槛。

### 12.3 按转置组合聚合

| trans | total | StreamK pass | ASWT pass | comparable | median speedup | win>=10% | flat | regress |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ta0tb0 | 93 | 19 | 93 | 19 | 1.198x | 10 | 1 | 7 |
| ta0tb1 | 37 | 3 | 37 | 3 | 0.648x | 0 | 0 | 3 |
| ta1tb0 | 37 | 3 | 37 | 3 | 2.835x | 3 | 0 | 0 |
| ta1tb1 | 37 | 3 | 37 | 3 | 1.164x | 2 | 0 | 1 |

解释：

- `ta0tb0` 是当前最主要的可比较区域，median speedup 为 1.198x，但内部同时存在明显回退样本，不能仅按非转置直接全量放开。
- `ta0tb1` 的可比较样本全部回退，并且大部分 case 运行失败，当前不适合作为默认启用区域。
- `ta1tb0` 和 `ta1tb1` 的可比较样本收益较好，但样本数只有 3 个，且失败比例很高，只能作为后续定点扩展方向，不能作为泛化准入依据。

### 12.4 按收益场景聚合

| purpose | total | StreamK pass | ASWT pass | comparable | median speedup | win>=10% | flat | regress |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| small_mn_decode | 4 | 4 | 4 | 4 | 4.676x | 4 | 0 | 0 |
| small_token | 4 | 4 | 4 | 4 | 2.871x | 4 | 0 | 0 |
| transpose_small_mn | 60 | 12 | 60 | 12 | 1.181x | 7 | 0 | 4 |
| single_mn_tile | 5 | 4 | 5 | 4 | 0.904x | 1 | 0 | 2 |
| tc_1_16 | 5 | 3 | 5 | 3 | 0.739x | 0 | 1 | 2 |
| tc_1_8 | 5 | 2 | 5 | 2 | 0.654x | 0 | 0 | 2 |
| existing_perf_nearby | 4 | 2 | 4 | 2 | 1.020x | 1 | 0 | 1 |
| mte2_base | 27 | 0 | 27 | 0 | - | 0 | 0 | 0 |
| transpose_mte2 | 60 | 0 | 60 | 0 | - | 0 | 0 | 0 |
| tail 系列 | 73 | 0 | 73 | 0 | - | 0 | 0 | 0 |

当前最明确的收益区域是第一类调度收益中的小 MN 大 K：`small_mn_decode` 与 `small_token` 都稳定胜出。第三类 MTE2 重复搬运收益和 tail/DPSK 场景没有得到可比较样本，不代表没有理论收益，而是当前 StreamK kernel/tiling 尚不能稳定承接这些 shape。

### 12.5 Top 收益样本

| case | M | N | K | trans | StreamK us | ASWT us | speedup |
|---|---:|---:|---:|---|---:|---:|---:|
| qbmm_mxfp8_benefit_004_A1_m1_n256_k32768_ta0tb0 | 1 | 256 | 32768 | ta0tb0 | 10.757 | 73.707 | 6.852x |
| qbmm_mxfp8_benefit_003_A1_m1_n256_k16384_ta0tb0 | 1 | 256 | 16384 | ta0tb0 | 8.209 | 38.628 | 4.706x |
| qbmm_mxfp8_benefit_002_A1_m1_n256_k8192_ta0tb0 | 1 | 256 | 8192 | ta0tb0 | 7.003 | 32.541 | 4.647x |
| qbmm_mxfp8_benefit_008_A2_m16_n512_k32768_ta0tb0 | 16 | 512 | 32768 | ta0tb0 | 17.730 | 61.290 | 3.457x |
| qbmm_mxfp8_benefit_001_A1_m1_n256_k4096_ta0tb0 | 1 | 256 | 4096 | ta0tb0 | 5.654 | 18.644 | 3.297x |
| qbmm_mxfp8_benefit_055_AT2_m256_n256_k8192_ta1tb0 | 256 | 256 | 8192 | ta1tb0 | 13.498 | 44.130 | 3.269x |
| qbmm_mxfp8_benefit_007_A2_m16_n512_k16384_ta0tb0 | 16 | 512 | 16384 | ta0tb0 | 10.744 | 34.010 | 3.165x |
| qbmm_mxfp8_benefit_052_AT2_m256_n256_k4096_ta1tb0 | 256 | 256 | 4096 | ta1tb0 | 11.230 | 31.838 | 2.835x |

这些样本的共同点是 ASWT 的 core-slot 利用率或小 MN 大 K 场景较弱，StreamK 把 K 方向拆给更多 core 后能显著降低耗时。尤其是 M=1、M=16 的 decode/token 类 case，收益非常清晰。

### 12.6 Top 回退样本

| case | M | N | K | trans | StreamK us | ASWT us | speedup |
|---|---:|---:|---:|---|---:|---:|---:|
| qbmm_mxfp8_benefit_051_AT2_m256_n256_k4096_ta0tb1 | 256 | 256 | 4096 | ta0tb1 | 11.574 | 5.930 | 0.512x |
| qbmm_mxfp8_benefit_018_A5_m256_n512_k1024_ta0tb0 | 256 | 512 | 1024 | ta0tb0 | 9.393 | 4.966 | 0.529x |
| qbmm_mxfp8_benefit_023_A6_N4_m512_n512_k1024_ta0tb0 | 512 | 512 | 1024 | ta0tb0 | 9.451 | 5.386 | 0.570x |
| qbmm_mxfp8_benefit_013_A4_m256_n256_k1024_ta0tb0 | 256 | 256 | 1024 | ta0tb0 | 8.896 | 5.595 | 0.629x |
| qbmm_mxfp8_benefit_054_AT2_m256_n256_k8192_ta0tb1 | 256 | 256 | 8192 | ta0tb1 | 14.043 | 9.098 | 0.648x |
| qbmm_mxfp8_benefit_042_AT1_m128_n512_k4096_ta0tb1 | 128 | 512 | 4096 | ta0tb1 | 8.782 | 6.303 | 0.718x |

回退样本说明 StreamK 的准入不能只看 `T<C` 或 `R/C`。当 K 较小、ASWT 本身已经能高效覆盖 core，或者 `transB=true` 引入更差的数据访问和搬运成本时，StreamK 的 workspace、同步、K-split 汇聚代价会压过调度收益。

### 12.7 对 tiling 准入的直接影响

短期准入建议：

```text
if not streamk_kernel_stable_region:
    reject

if purpose == small_mn_decode or purpose == small_token:
    allow when K >= 4096 and transA == false and transB == false

if transB == true:
    reject by default

if purpose in {mte2_base, transpose_mte2, tail_*}:
    reject until kernel pass region is expanded
```

更可编码的表达方式是：

```text
stable = observed_pass_region(shape, transA, transB, baseM, baseN, baseK, splitK)
benefit = score_small_mn > margin or score_tail > margin or score_mte2 > margin

enable_streamk = stable and benefit
```

其中 `observed_pass_region` 不应长期写死 case id，而应逐步转化成 tiling 条件，例如：

- `transB=false` 作为当前第一优先级。
- `K>=4096`，但不能只按 K 判断；本轮 `K=4096/8192/16384` 仍有大量 runtime failure。
- 小 MN 场景优先：`M` 很小或 `T_mn < coreNum` 时先开放。
- 对 `M>=512`、`N>=1024`、MTE2 大块收益场景暂不开放，直到 kernel 能稳定 PASS。
- 对 `baseM/baseN/baseK` 与 workspace 的组合增加硬约束，避免理论收益存在但 kernel 实际 AIC。

本轮最重要的结论是：收益边界和可运行边界需要分层编码。第一层先判断 StreamK kernel 是否能稳定承接该 shape，第二层再判断是否有调度或搬运收益。否则会出现 ASWT 204/204 PASS，而 StreamK 大量 AIC 的情况。

## 13. 2026-06-11 重构后边界 rerun：StreamK vs 2026-06-10 ASWT 基线

本轮接续 2026-06-10 的 204 条 benefit case。6 月 10 日下午在 `guiruoyu` docker 中部署重构后的 StreamK 代码后，6 月 11 日 09:32 重新以 const mode 跑 StreamK，并用 6 月 10 日 ASWT 基线日志重建对照结果。

```text
docker: guiruoyu
server_archive: /home/guiruoyu/ops-test-kit/results/archive/streamk_boundary_vs_aswt_20260611_093204
server_archive_tar: /home/guiruoyu/ops-test-kit/results/archive/streamk_boundary_vs_aswt_20260611_093204.tar.gz
local_archive: results/streamk_boundary_vs_aswt_20260611_093204

streamk_rerun: streamk_boundary_rerun_20260611093204_const.csv
aswt_baseline: aswt_baseline_from_ttk_info_20260610.csv
comparison: streamk_vs_aswt_compare.csv
summary: README.md
```

执行口径：

- StreamK rerun 来自 `guiruoyu`，const mode，`--run=3`，`-c=true`，`-d=false`，`-b=false`。
- ASWT baseline 从 `/home/guiruoyu/ops-test-kit/ttk-info.log` 中的 2026-06-10 11:59:44 到 12:18:43 时间窗重建，对应 PIDs `3979/3980/3981/3982`。
- `speedup_aswt_over_streamk = aswt_cst_perf_us / streamk_cst_perf_us`，大于 1 表示 StreamK 更快。

### 13.1 总体结果

| 指标 | 2026-06-10 首轮 | 2026-06-11 重构后 rerun |
|---|---:|---:|
| 总用例数 | 204 | 204 |
| ASWT PASS | 204 | 204 |
| StreamK PASS / 可比较 | 28 | 197 |
| StreamK 失败 | 176 | 7 |
| runtime_no_output / AIC 类失败 | 167 | 0 |
| compile_failure | 7 | 7 |
| precision_fail | 2 | 0 |
| 可比较样本 median speedup | 1.181x | 1.018x |
| 可比较样本 avg speedup | 1.957x | 1.256x |

重构后最明显的变化是可运行边界大幅扩展：StreamK 从 28/204 个可比较样本提升到 197/204，上一轮的大量 runtime_no_output/AIC 类失败已经消失。剩余 7 个失败全部是 `CST_COMPILE_FAILURE`，集中在大 shape/full-core control 类 case。

本轮 197 个可比较样本的收益分布：

| 指标 | 数值 |
|---|---:|
| geomean speedup | 1.1228x |
| median speedup | 1.0179x |
| arithmetic mean speedup | 1.2564x |
| StreamK win (`>1.03x`) | 94 |
| 基本持平 (`0.97x` - `1.03x`) | 29 |
| StreamK loss (`<0.97x`) | 74 |
| max speedup | 7.006x |
| min speedup | 0.495x |

这说明当前主要矛盾已经从“kernel 是否能跑”转成“准入 gate 如何拒绝负收益”。197 个可比较样本里仍有 74 个回退，不能因为稳定性改善就全量打开。

### 13.2 按转置组合聚合

| transA | transB | comparable | geomean | median | win | flat | loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 86 | 1.1397x | 1.0037x | 38 | 16 | 32 |
| 0 | 1 | 37 | 0.8324x | 0.8291x | 2 | 4 | 31 |
| 1 | 0 | 37 | 1.4813x | 1.2546x | 33 | 2 | 2 |
| 1 | 1 | 37 | 1.1089x | 1.0732x | 21 | 7 | 9 |

转置结论需要拆开看：

- `transA=false, transB=true` 仍然是最危险区域，37 个可比较样本中 31 个回退，默认应拒绝。
- `transA=true, transB=false` 是本轮收益最好的转置组合，geomean 1.4813x，说明重构后这类 shape 可以进入候选放开区域。
- `transA=true, transB=true` 有收益但混有 9 个回退，应继续按 group、K、base 和 workspace 组合收紧，而不是只按 `transB=true` 一刀切。
- `transA=false, transB=false` 样本最多，但 median 只有 1.0037x，内部强收益和负收益并存，需要收益模型继续分层。

### 13.3 按场景标签聚合

下面是按 case 标签的聚合，标签可能重叠，因此只用于观察趋势，不作为互斥分桶统计。

| 场景 | 代表 group | 趋势 |
|---|---|---|
| 小 MN / decode-token | A1, A2, A3 | 稳定强收益，A1 geomean 4.8062x，A2 geomean 2.7690x，仍是第一优先准入区域。 |
| 小 MN 上界附近 | A5, A6, A7, A8, A9 | 明显分化，K 小或 `T/C` 接近满核后容易回退；A8/A9 整体负收益。 |
| transpose small MN | AT1, AT2, AT3 | 收益明显，特别是 `transA=true, transB=false`；AT4/AT5 边界混杂，需要继续按 shape 细分。 |
| tail/DPSK | B1, B2, B3, B8, B9 | 小 tail 或中等 tail 仍有收益信号，B1/B2/B8/B9 geomean 均大于 1.05x。 |
| tail 上界/过界 | B5, B6, BT3, BT4 | 大多回退，`R` 接近或超过 `C/2` 时应继续拒绝或提高收益阈值。 |
| MTE2 大块收益 | C1, C2, C3, CT1, CT2 | 有真实收益信号，重构后已从不可比较变成可分析；但不是全局稳定收益。 |
| MTE2 负收益区 | C5, C6, C8, CT3, CT4 | workspace/reduction/sync 或访问模式开销经常压过搬运收益，应在 gate 中加入成本估计。 |

### 13.4 Top 收益与回退样本

Top 收益样本：

| case | M | N | K | trans | StreamK us | ASWT us | speedup |
|---|---:|---:|---:|---|---:|---:|---:|
| qbmm_mxfp8_benefit_004_A1_m1_n256_k32768_ta0tb0 | 1 | 256 | 32768 | ta0tb0 | 10.520 | 73.707 | 7.006x |
| qbmm_mxfp8_benefit_002_A1_m1_n256_k8192_ta0tb0 | 1 | 256 | 8192 | ta0tb0 | 6.634 | 32.541 | 4.905x |
| qbmm_mxfp8_benefit_003_A1_m1_n256_k16384_ta0tb0 | 1 | 256 | 16384 | ta0tb0 | 8.050 | 38.628 | 4.799x |
| qbmm_mxfp8_benefit_058_AT2_m256_n256_k16384_ta1tb0 | 256 | 256 | 16384 | ta1tb0 | 16.710 | 74.072 | 4.433x |
| qbmm_mxfp8_benefit_049_AT1_m128_n512_k16384_ta1tb0 | 128 | 512 | 16384 | ta1tb0 | 14.311 | 53.933 | 3.769x |

Top 回退样本：

| case | M | N | K | trans | StreamK us | ASWT us | speedup |
|---|---:|---:|---:|---|---:|---:|---:|
| qbmm_mxfp8_benefit_051_AT2_m256_n256_k4096_ta0tb1 | 256 | 256 | 4096 | ta0tb1 | 11.976 | 5.930 | 0.495x |
| qbmm_mxfp8_benefit_018_A5_m256_n512_k1024_ta0tb0 | 256 | 512 | 1024 | ta0tb0 | 9.167 | 4.966 | 0.542x |
| qbmm_mxfp8_benefit_023_A6_N4_m512_n512_k1024_ta0tb0 | 512 | 512 | 1024 | ta0tb0 | 9.228 | 5.386 | 0.584x |
| qbmm_mxfp8_benefit_013_A4_m256_n256_k1024_ta0tb0 | 256 | 256 | 1024 | ta0tb0 | 9.266 | 5.595 | 0.604x |
| qbmm_mxfp8_benefit_054_AT2_m256_n256_k8192_ta0tb1 | 256 | 256 | 8192 | ta0tb1 | 14.151 | 9.098 | 0.643x |

回退样本再次说明，`K>=4096`、`T<C` 或 `tailMnCnt<=C/2` 都不能单独作为放开条件。`transB=true`、K 较小、MN 已接近满核、以及 MTE2 场景中搬运收益不足的 shape，仍然需要被 gate 拦住。

### 13.5 剩余失败样本

| case | M | N | K | trans | ASWT us | note |
|---|---:|---:|---:|---|---:|---|
| qbmm_mxfp8_benefit_039_A10_B0_m1024_n2048_k4096_ta0tb0 | 1024 | 2048 | 4096 | ta0tb0 | 24.371 | CST_COMPILE_FAILURE |
| qbmm_mxfp8_benefit_040_A10_B0_m1024_n2048_k8192_ta0tb0 | 1024 | 2048 | 8192 | ta0tb0 | 44.769 | CST_COMPILE_FAILURE |
| qbmm_mxfp8_benefit_041_A10_B0_m1024_n2048_k16384_ta0tb0 | 1024 | 2048 | 16384 | ta0tb0 | 85.516 | CST_COMPILE_FAILURE |
| qbmm_mxfp8_benefit_113_B7_N1_m2048_n2048_k4096_ta0tb0 | 2048 | 2048 | 4096 | ta0tb0 | 44.500 | CST_COMPILE_FAILURE |
| qbmm_mxfp8_benefit_114_B7_m2048_n2048_k8192_ta0tb0 | 2048 | 2048 | 8192 | ta0tb0 | 85.006 | CST_COMPILE_FAILURE |
| qbmm_mxfp8_benefit_115_B7_m2048_n2048_k16384_ta0tb0 | 2048 | 2048 | 16384 | ta0tb0 | 165.359 | CST_COMPILE_FAILURE |
| qbmm_mxfp8_benefit_203_N3_m1024_n2048_k1024_ta0tb0 | 1024 | 2048 | 1024 | ta0tb0 | 9.044 | CST_COMPILE_FAILURE |

这些失败集中在 `1024x2048`、`2048x2048` 以及一个 `K=1024` control case。它们不进入 speedup 统计，但应继续作为稳定性硬门槛的回归用例。

补充定位结果：这 7 个失败不是 runtime 或精度问题，而是在 const shape 编译阶段调用 tiling 时失败。`ttk-debug.log` 中对应错误为：

```text
RuntimeError: Invalid StreamK tailMnCnt should be greater than 0.
[FUNC:ComputeBaseBlockStreamK][FILE:base_block_calculator.cpp][LINE:219]
QBMM StreamK CalcBaseBlock failed.
[FUNC:DoOpTiling][FILE:qbmm_streamk_tiling.cpp][LINE:240]
```

也就是说，当前 `ComputeBaseBlockStreamK` 对 StreamK tail/base block 计算要求 `tailMnCnt > 0`。这些失败 shape 主要是 full-wave/no-tail control，如 `1024x2048`、`2048x2048`，会触发 `tailMnCnt == 0`。后续修正有两种方向：

1. 在 StreamK 准入阶段把 full-wave/no-tail control 明确拒绝，回退 ASWT。
2. 如果未来需要支持这类 shape，则 `ComputeBaseBlockStreamK` 需要单独处理 `tailMnCnt == 0` 的非 tail 路径，而不能把它作为非法状态。

### 13.6 对准入 gate 的更新建议

本轮后建议把第 12 节的短期策略更新为更细的分层：

```text
stable:
  reject current CST_COMPILE_FAILURE region first
  keep compile-failure shapes as hard negative regression cases

benefit high-confidence:
  allow small MN decode/token first:
    A1/A2-like, K >= 4096, T_mn << C
  allow transA=true/transB=false small-MN candidates when score is positive:
    require K large enough and measured/estimated split-K fill ratio high

benefit conditional:
  tail/DPSK:
    prefer small tail groups B1/B2/B8/B9
    reject or raise threshold near B5/B6/BT3/BT4
  MTE2:
    only allow when estimated MTE2 reduction is large enough to cover workspace/reduction/sync
    C1/C2/C3/CT1/CT2 are useful positive seeds
    C5/C6/C8/CT3/CT4 are negative calibration seeds

default reject:
  transA=false/transB=true
  K <= 2048 unless there is a specific measured positive seed
  full-core control shapes A10/B7/N3 until compile failure is fixed
```

因此后续编码上不建议只写一个 `streamk_kernel_stable_region` 白名单，而应拆成两层：

```text
enable_streamk =
    stable_compile_and_runtime(shape, trans, base, workspace)
    and benefit_score(shape, trans, base, splitK, tail, mte2) > margin
```

其中 `stable_compile_and_runtime` 解决能不能跑，`benefit_score` 解决值不值得跑。2026-06-11 的重构已经基本解决 runtime 可运行性，但收益 gate 仍需用本轮 94/29/74 的 win/flat/loss 分布继续校准。
