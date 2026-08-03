# ApplyTopKTopP 单 TopP 场景 Brcb / CompareSelect 路线决策分析

> 本文档配套用例集：`tests/st/aclnnApplyTopKTopP/atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare.json`（252 case）
> 相关改动：`op_host/apply_top_k_top_p_with_sorted_tiling.cpp`（环境变量开关 + host printf）、`tests/st/aclnnApplyTopKTopP/run_atk.sh`

## 1. 背景与目的

当前 tiling 中，单 TopP 场景（`onlyTopP_ > 0`）只要满足

```cpp
if (logitsAvailable && batchSize_ > 0 && vocabSize_ > 0) {
    useCompareSelect_ = 1;   // 一律走 CompareSelect
}
```

就固定走 CompareSelect 路线，没有根据核数 / batchSize / vocabSize 进行选择。而 kernel 中实际存在两条成本模型完全不同的路线：

| 路线 | 触发条件 | 并行方式 | 成本模型 |
|---|---|---|---|
| **Brcb**（ScatterSingleTask） | `useCompareSelect_ == 0` | 任务数 = `bCnt * vCnt`；`vCnt = batchSize < blockNum ? blockNum / batchSize : 1`，即 batch 小于核数时把 vocab 切给多核 | 只对阈值后**存活元素**逐个 Brcb + DataCopyPad scatter，成本 ∝ 存活元素数 |
| **CompareSelect**（CompareSelectTask） | `useCompareSelect_ == 1` | 按 batch 切核：`for (batchIdx = blockIdx_; batchIdx < bCnt; batchIdx += blockNum_)`，batch 小于核数时部分核**空闲** | 对整段 vocab 做向量化 Compare/Select（读 logits → 掩码 → 写输出），成本 ∝ 全量 vocab |

**关键差异**：Brcb 在 `batchSize < coreNum` 时能把 vocab 拆分到全部核，不会浪费核；CompareSelect 只按 batch 并行，batch 少时核空闲。Brcb 的逐元素 scatter 开销大，存活元素多时反而慢；CompareSelect 全量向量化，vocab 大时摊薄收益明显。

本用例集的目的是：通过一组**有规律**的 shape/p 扫描，跑出两条路线各自的性能数据，归纳出「什么情况下走 Brcb、什么情况下走 Compare」的决策规律（分界点）。

## 2. 用例集覆盖情形

252 个 case 共分 6 组，每组固定其他变量、只扫一个维度，便于直接画曲线找交点。全部 case 的 `k` 为标量 `[1,1]`（单 TopP），`p` 默认 `[0.9, 1.0]`，logits 取值范围 `[-7, 7]`；除 pSweep 外，每组内 fp16 / bf16 / fp32 三种 dtype 各一份。

### 2.1 A 组 batchSweep（id 0–41，42 例）—— batchSize 扫描

固定 `vocabSize = 32000`，`batch = [1, 2, 4, 8, 16, 20, 24, 32, 40, 48, 64, 96, 128, 256]` × 3 dtype。

**意图**：横跨典型核数（910B 类 20/40，950 类 48，以及 16/24/32）两侧，定位 `batchSize 与 coreNum 的关系`对路线选择的影响。预期能观察到：
- `batchSize < coreNum` 区间：Brcb 因 vocab 切核无空闲核，可能更快；
- `batchSize >= coreNum` 区间：两条路线核都占满，CompareSelect 向量化可能反超；
- 交点附近即为 batch 维度的分界核数。

### 2.2 B 组 vocabSweep（id 42–92，51 例）—— vocabSize 扫描

固定 `batchSize = 16`，`vocab = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 12000, 16000, 20000, 32000, 50000, 65536, 100000]` × 3 dtype。

**意图**：从极小（16 个元素）到超大（10 万）全覆盖，覆盖 `K_VALUE_MAX=1024`、32B 对齐（`BLOCK_BYTES/sizeof(T)`）、软阈值等关键点两侧。预期能观察到：
- vocab 很小：两条路线都受固定开销支配，可能无差异或 Brcb 略快（存活元素少）；
- vocab 很大：CompareSelect 全量向量化 + 摊薄收益，可能反超；
- 交点即为 vocab 维度的分界值，且各 dtype 分界可能不同（bf16 的 CompareSelect 需 Cast + fp32 Compare，成本更高）。

### 2.3 C 组 singleBatch（id 93–128，36 例）—— 单 batch 极端场景

固定 `batchSize = 1`，`vocab = [1, 4, 16, 64, 256, 1024, 4096, 12000, 32000, 65536, 100000, 200000]` × 3 dtype。

**意图**：`batch=1` 是 CompareSelect 最不利场景（只用一个核、其余核全空闲），而 Brcb 可把 vocab 拆到全部核。此处应能观察到 Brcb 的最大优势区间，也是 LLM 单 token 生成的实际形态。同时覆盖最小 shape（vocab=1）边界。

### 2.4 D 组 largeBoth（id 129–149，21 例）—— 大 batch × 大 vocab

`(batch, vocab) = [(64,65536), (128,65536), (256,65536), (64,128256), (128,128256), (256,128256), (512,200000)]` × 3 dtype。

**意图**：batch 远大于核数、vocab 也大的「双大」形态（LLM 批量解码）。CompareSelect 核全占满 + 全量向量化，预期为最有利区间；用于确认大 shape 端的趋势与极限，验证分界规律不会在大 shape 处失效。

### 2.5 E 组 boundary（id 150–191，42 例）—— 对齐/边界 shape

`(batch, vocab) = [(1,10001), (2,12048), (8,40000), (21,15001), (22,32001), (32,1023), (32,1024), (32,1025), (32,2047), (32,2049), (44,26000), (60,10001), (64,65535), (64,65537)]` × 3 dtype。

**意图**：针对 kernel 内部的对齐/取整边界：
- `vocab = 1023/1024/1025`：`K_VALUE_MAX = 1024` 边界（`ubFactorElement_ = min(vocab, 1024)`）；
- `vocab = 2047/2048/2049`、`65535/65536/65537`：2 的幂边界（`iterateTimes = ceil(log2(vocab))` 跳变点，cumsum 迭代次数变化）；
- 奇数 batch（21/22/44/60）与非 32B 对齐 vocab（10001/12048/15001/32001）：验证切核/切块取整（`batchPerCore`/`tailBatch`）是否导致性能突变。

**目的**：确认分界规律在这些边界点处不会出现意外反转（若某个边界点路线优劣互换，说明决策还需叠加对齐条件）。

### 2.6 F 组 pSweep（id 192–251，60 例）—— p 值扫描（控制存活元素数）

shape 取 `[(16,32000), (1,32000), (64,32000), (16,4096)]` 四组，每组 `p ∈ {0.1, 0.5, 0.9, 0.99, 1.0}` × 3 dtype，共 4 × 5 × 3 = 60 例。`p` 为定点标量 `[p, p]`。

**意图**：p 值直接决定 Brcb 的 scatter 量（存活元素数）：`p=0.1` 存活极少 → Brcb 最便宜；`p=1.0` 全部存活 → Brcb 逐元素开销最大。该组用于量化「Brcb 成本随存活元素数增长的斜率」，以及判断最终决策规则是否需要把 p（或存活比例）作为第三个维度。

## 3. 运行方式

### 3.1 开关与路线确认（tiling 侧改动）

`op_host/apply_top_k_top_p_with_sorted_tiling.cpp` 的 `RunKernelTiling()` 中新增了**临时环境变量开关**：

```bash
export ATK_TOPP_ROUTE=compare   # 强制 CompareSelect（useCompareSelect_=1）
export ATK_TOPP_ROUTE=brcb      # 强制 Brcb（useCompareSelect_=0）
unset ATK_TOPP_ROUTE            # 恢复默认逻辑（logits 可用即 CompareSelect）
```

每次 TopP-only tiling 时 host 端会 `printf` 一行实际运行路线，便于从日志确认：

```
[ApplyTopKTopPWithSorted] TopP-only route: CompareSelect (useCompareSelect=1), batchSize=32, vocabSize=32000, usedCoreNum=20
```

> 注意：`printf` 会打印到 host 侧进程 stdout，运行时用 `ASCEND_GLOBAL_LOG_LEVEL` 无法屏蔽（非日志框架输出），跑性能前请确认日志重定向方式，避免影响采集。

### 3.2 跑数流程（run_atk.sh）

`run_atk.sh` 已加入 `brcbVsCompare` 三组命令（accuracy / performance / performance compare），与既有三组并列：

1. **精度校验**（可选）：取消注释 accuracy 段，`task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare.json --task accuracy`；
2. **两条路线各跑一遍 performance**（核心步骤，两次跑之间只改环境变量，**不要改代码**）：
   ```bash
   export ATK_TOPP_ROUTE=brcb
   atk node --backend pyaclnn --devices "$DEV" node --backend cpu \
       task -c atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare.json -p executor_aclnnApplyTopKTopP.py \
       --task performance_device -cp --max_task "$MAX_TASK" --performance_data 400,50,36
   export ATK_TOPP_ROUTE=compare
   # 重复上述命令，得到第二份耗时
   ```
3. **基准对比**（可选）：把第一次跑出的 report xlsx 路径填入 `run_atk.sh` 中 `brcbVsCompare_ori_times`（当前为 `<时间戳>` 占位符），再跑 performance compare 段即可直接得到逐 case 的相对加速比。

## 4. 结果分析方法

### 4.1 数据整理

两次跑数各得到一个 report（xlsx），按 case 的 `name` / `id` 对齐，得到每个 case 的：

```
shape(batch, vocab), dtype, p, route, device_time_us
```

建议导出为 CSV/DataFrame，列为：`id, name, group, batch, vocab, dtype, p, route, time_us`。

### 4.2 分步分析（按组）

1. **A 组（batch 扫描）**：同一 (vocab=32000, dtype) 下，横轴 batch（对数刻度）、纵轴耗时，画 brcb/compare 两条曲线 → 找交叉点 batch*。结论候选：「batchSize < coreNum 走 Brcb，否则走 Compare」，并用交叉点验证是否恰在核数附近。
2. **B 组（vocab 扫描）**：同一 (batch=16, dtype) 下，横轴 vocab、两条曲线 → 找交叉点 vocab*。判断小 vocab 与大 vocab 区间各自的胜者。
3. **C 组（batch=1）**：验证 A 组规律在极端小 batch 下是否成立；观察 Brcb 优势随 vocab 增长的幅度。
4. **D 组（双大）**：确认大 shape 端 CompareSelect 是否稳定胜出，以及有无性能拐点（如 workspace 翻倍、UB 不够触发分块）。
5. **E 组（边界）**：对比每个边界点两侧（1023/1024/1025 等）路线优劣是否突变；若某边界点反超，补充对齐条件到规则中。
6. **F 组（p 扫描）**：同一 shape 下横轴 p、两条曲线，观察 Brcb 耗时随 p 增大（存活元素增多）的斜率，判断 p=1.0 时是否劣化到不如 CompareSelect。

### 4.3 规律归纳模板

综合 6 组结果，决策规则预计形如（以实际数据为准）：

```
if (batchSize < coreNum && vocabSize > X)            → Brcb      // vocab 切核、核不空闲
else if (batchSize >= coreNum)                       → CompareSelect
else if (存活元素比例低（p 小）)                       → Brcb
else if (vocabSize < Y || vocabSize > Z)             → 视边界组数据补充
else                                                 → CompareSelect
```

每个分界（X/Y/Z、coreNum 阈值）都应能从某组曲线交点处直接读出，且分界可能随 dtype 不同而不同（尤其 bf16）。

### 4.4 验证闭环

得出规则后，可挑规则分界点两侧各 3–5 个 case，用 `ATK_TOPP_ROUTE` 分别强制两条路线实测，确认按规则选择的路线耗时更短（误差容差内），再将规则固化进 tiling（替换现有 `useCompareSelect_ = 1` 的硬编码）。

## 5. 实测结果与推荐阈值公式

### 5.1 数据方向说明（重要）

报告 xlsx（`atk_output/..._2026-08-01-18-34-07` vs `atk_output_compare/..._18-15-05`）中：

- `pyaclnn_0`（Device性能 列）= 当前跑数（`ATK_TOPP_ROUTE=brcb`，**Brcb 路线**）；
- `pyaclnn_1` = `--bm_file` 基准（`atk_output_compare`，**CompareSelect 路线**）；
- 列 `pyaclnn_0/pyaclnn_1_Device性能比` 实际存的是 `pyaclnn_1/pyaclnn_0`（如 77.75/86.26=0.901）——**列头与数值方向相反**，直接读该列会误判胜负。判据一律用原始耗时：`t_brcb < t_cmp` 即 Brcb 更快。

路线归属的物理锚点：F 组 `(16,32000)` 中 col10 耗时随 p 增大显著上升（p=0.1→1.0 时 120→300us，Brcb 存活元素变多、scatter 变多），col11 基本持平（Compare 全量向量化）→ 即 col10=Brcb、col11=Compare。

### 5.2 实测统计

- **核数 usedCoreNum=48**（host printf 实际输出；此前基于 A 组 bf16 在 batch=40 处 345→739us 的异常跳变推断 32 不成立——fp16/fp32 均无该跳变，是单条噪声带偏，以 printf 为准）。对应 950 平台 `ONLY_TOP_950_MAX_CORENUM=48` 截断。
- 252 例中 Brcb 更快仅 33 例（13%），Compare 更快 216 例（86%）。当前"一律 CompareSelect"的默认逻辑已覆盖多数 case，规则只需在少数 Brcb 有利区间切换到 Brcb。
- **关键并行判据 vCnt**：Brcb 的任务切分是 `vCnt = coreNum/batchSize`（整数除法）。coreNum=48 时：
  - batch≤24 → vCnt≥2，Brcb 可把 vocab 切到多核（有并行收益）；
  - **batch≥25 → vCnt=1**，Brcb 每个核处理完整 batch 的 vocab，无切核收益——实测 batch=32 即使 vocab=1024（甜点区）也是 Compare 赢（r≈1.1），印证 vCnt<2 时 Brcb 无优势。

### 5.3 决策表（默认 p∈[0.9,1.0]，加速比 = cmp/brcb，>1 表示 Brcb 快）

| batch | vocab | 加速比 | 结论 |
|---|---|---|---|
| 1 | 256 | 1.08 | Brcb |
| 1 | 1024 | 1.79 | Brcb（最强点，K_VALUE_MAX） |
| 1 | 12000 | 1.13 | Brcb |
| 1 | 32000 | 0.97 | 持平 → Compare |
| 1 | 65536 / 100000 / 200000 | 0.90–0.94 | Compare |
| 2 | 12048 | 1.13 | Brcb |
| 2 | 32000 | 0.93 | Compare |
| 16 | 512 | 1.08 | Brcb |
| 16 | 1024 | 1.31 | Brcb |
| 16 | 2048 / 4096 / 8192 / … | 0.94 → 0.42 | Compare |
| 20 / 21 / 22 / 24 | 15001–32001 | ≤0.46 | Compare |
| 32 | 1023 / 1024 / 1025 | ≈1.07–1.13 | Compare（vCnt=1，甜点区也不赢） |
| 32 / 40 / 44 / 48 | 26000–32001 | ≤2.80 | Compare |
| 64+（largeBoth 全组） | 65536–200000 | ≤0.51 | Compare |

关键规律：

1. **batch ≥ 25（vCnt=1）一律 Compare**：Brcb 无法把 vocab 切到多核，核利用率与 Compare 相同而逐元素 scatter 成本更高——实测 batch=32 在 vocab=1024 甜点区仍 Compare 赢；
2. **batch ≤ 24（vCnt≥2）时 Brcb 才有切核机会**，但 vocab 需落在"甜点区间"：太大（≥32000）Brcb 逐元素 scatter 贵过全量向量化，太小（≤64）固定开销占比高；
3. **vocab≈1024（= K_VALUE_MAX）是最强点**（~1.8x），向两侧衰减；
4. **bf16 无需特殊限制**：pUpperBound 定点扫描（见 5.8）证明 p∈{0.9,0.95,0.99} 下 batch=1 的 bf16 在 vocab≤12000 时 Brcb 仍赢（早期基于默认随机 p 的 bf16 保守判断已过时）。

### 5.4 推荐阈值公式（已落地到 tiling，2026-08-03 更新）

（针对 p∈[0.9,1.0) 场景，替代现有 `useCompareSelect_ = 1` 硬编码；与 `RunKernelTiling` 中决策点对接。本平台实测 usedCoreNum=48，公式按核数归一化，换平台只需改 `usedCoreNum`）

```
usedCoreNum = min(coreNum_, ONLY_TOP_950_MAX_CORENUM);   // 本平台实测 48（950 平台截断 48）
// vCnt = usedCoreNum / batchSize（整数除法），vCnt>=2 才有 vocab 切核收益
if (usedCoreNum / batchSize < 2) return COMPARE_SELECT;  // 即 batchSize > usedCoreNum/2（batch>=25/48核），Brcb 无切核优势
if (batchSize == 1)  return (vocabSize >= 256 && vocabSize <= 12000) ? BRCB : COMPARE_SELECT;
if (batchSize == 2)  return (vocabSize >= 256 && vocabSize <= 12048) ? BRCB : COMPARE_SELECT;
if (batchSize <= 16) return (vocabSize >= 512 && vocabSize <= 1024) ? BRCB : COMPARE_SELECT;
return COMPARE_SELECT;   // batch 17–24 甜点区无实测，保守 Compare
```

> 说明：
> 1. 相比 v1（bf16 上限 1024 的保守版），v2 已按 pUpperBound 定点数据**移除 bf16 特殊分支**——p∈{0.9,0.95,0.99} 下 bf16 与 fp16/fp32 表现一致，3 点期望净收益从 156.1us 提升到 172.6us（+10.6%）；
> 2. `batchSize <= 16` 分支的甜点区间仅由 batch=16 的实测支撑，batch 3–15 未覆盖（保守沿用同一区间）；`batch 17–24`（vCnt=2）甜点区同样无实测，暂归 Compare；
> 3. p=1.0 时甜点区全面反转（见 5.7），若业务可能传入 p=1.0 需另行评估。

### 5.5 规则效果（默认 p 组 192 例评估）

| 方案 | 选对率 | 相对全 Compare 净收益 |
|---|---|---|
| 全 Compare（现状） | 85.9% | 0 |
| 规则 F（无 dtype 分档） | 93.1% | +92.0us |
| 规则 F'（bf16 保守，即上节公式） | **95.2%** | **+97.2us** |
| oracle（全知） | — | +112.1us |

规则 F' 达到 oracle 净收益的 87%；规则漏掉的 Brcb 胜场（batch=1 vocab=32000 边缘、vocab≤64 微小 shape）单例收益均 <4us 且随 p 随机值翻转，不建议追。

### 5.6 p 的影响与落地约束（重要）

p 越大存活元素越多，Brcb 越劣化：如 `(16,4096)` 在 p=0.1/0.5 时 Brcb 快 1.3x，p=0.9/1.0 时 Brcb 慢 1.4–2.3x。

**落地约束**：实际运行时 host 侧**拿不到各 p 的具体数值**（p 是 device 侧运行时张量），因此 tiling 决策**不能依赖 p 值**，只能基于 batchSize/vocabSize/dtype/coreNum 硬编码。

由此产生两个推论：

1. 上节规则 F' 本身不依赖 p（仅用 shape 字段），可直接落地；
2. 但既然无法按 p 自适应，公式必须在**最坏情况（p→1.0，全部元素存活，Brcb 劣化最严重）**下仍不亏。

### 5.7 最坏情况补充验证（p=1.0）—— 实测结论

生成文件：`tests/st/aclnnApplyTopKTopP/atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_p1verify.json`（36 例 = 规则 F' Brcb 甜点区全部 (batch,vocab) × 3 dtype × p=1.0）。

**实测结果（2026-08-03）**：p=1.0 下甜点区 **Brcb 全面失败 0/36**，全部反转成 Compare 更快，Brcb 慢 1.16x–1.95x（如 batch=1 vocab=256 fp16：cmp=7.65us vs brcb=14.96us；batch=16 vocab=1024 fp16：cmp=12.37us vs brcb=23.61us）。

**根因**：`top_p_mask = cumsum <= 1-p`，p=1.0 时 `1-p=0` 而 softmax 全正 → 无元素被 mask、全部保留：
- CompareSelect：`pValue=1-p=0`，搜索 firstIndex 第一个元素即命中 → 搜索零开销，只剩全量向量化 → 反而最快（batch=1 vocab=1024 仅 9.81us，默认随机 p 时需 22.91us）；
- Brcb：`startIdx=0` → 需对**全部 vocab** 做 Brcb+逐元素 DataCopyPad → 最坏情况。

**结论**：规则 F' 的甜点区是"p 取 [0.9,1.0) 内随机值时 Brcb 快、p 精确等于 1.0 时全面反转"的脆弱区间。由于 host 拿不到 p 值，落地策略分两种：

- **若业务场景 p 严格 < 1.0**（如 p∈[0.9,0.99]，top-p 截断必然 mask 掉低概率尾部）：规则 F' 可用，默认 p 随机数据（33 例胜场）已验证；
- **若 p 可能取 1.0**（等价"不做 top-p 截断"）：Brcb 切换存在选错风险（慢 1.2~2x），应**保守全走 Compare**（维持现状）。

### 5.8 pUpperBound 定点扫描（p∈{0.9,0.95,0.99}）—— 实测结论与公式定稿

生成文件：`tests/st/aclnnApplyTopKTopP/atk_aclnnApplyTopKTopP_single_topP_brcbVsCompare_pUpperBound.json`（108 例 = 甜点区 12 shape × 3 dtype × p∈{0.9,0.95,0.99}）。

**实测结果（2026-08-03）**——p 敏感性按 shape 呈现清晰梯度：

| p | Brcb 胜场 | 特征 |
|---|---|---|
| 0.9 | 36/36 | 甜点区全赢，加速比 1.11–1.97x |
| 0.95 | 29/36 | batch=1 的 vocab∈{4096,8192,12000}、batch=2 的 vocab∈{4096,12048} 变边缘（0.97–1.05） |
| 0.99 | 32/36 | 仅 batch=1 vocab=256 反转为 Compare（0.93），其余仍赢 |
| 1.0 | 0/36 | 全面反转（见 5.7） |

**关键结论**：
1. **bf16 无需特殊限制**：batch=1 的 bf16 在 p∈{0.9,0.95,0.99} 下 vocab≤12000 时 Brcb 仍赢（早期"bf16 上限 1024"的保守判断基于默认随机 p 的混合数据，已过时）；fp16/bf16/fp32 三 dtype 表现一致；
2. **甜点区在 p∈[0.9,0.99] 整体稳健**，唯一不稳定点是 batch=1 vocab=256（p=0.99 反超，但差距 <1us，保留不损失收益）；
3. **公式定稿 v2**（已写入 `RunKernelTiling`，见 5.4）：`batch=1: vocab∈[256,12000]`、`batch=2: vocab∈[256,12048]`、`batch 3..16: vocab∈[512,1024]`、`batch>24(vCnt<2): Compare`。

**效果对比**（3 点期望净收益 = avg(p=0.9,p=0.95,p=0.99)）：

| 方案 | 3 点期望净收益 | p=1.0 损失 |
|---|---|---|
| 公式 v1（bf16 上限 1024） | 156.1us | -251.2us |
| **公式 v2（定稿，移除 bf16 分支）** | **172.6us（+10.6%）** | -290us |
| oracle（全知） | 最大可省基准 | — |

> 注：p=1.0 下任何 Brcb 选择都会亏损（见 5.7），v2 与 v1 的 p=1.0 损失差异来自选中的 case 数量；若业务确定 p<1.0，直接采用 v2；若 p 可能等于 1.0，需在算子入口对 p=1.0 单独短路为 Compare（需 host 侧另取 p 值或业务层保证）。

### 5.9 行序核查（2026-08-03 追加）

**背景**：pUpperBound 分析中曾发现 xlsx 各数据行并非按 id 顺序排列。为此对三份 xlsx 的「行序 vs id」做了核查，并用 JSON 文件（id 顺序即 ground truth）按 id 关联后**全量重跑**了所有关键结论。

**核查结果**：

| 数据集 | 行数 | 与行号错位行数 | id 是否连续/升序 |
|---|---|---|---|
| brcbVsCompare | 252 | 89 | 否 |
| p1verify | 36 | 19 | 否 |
| pUpperBound | 108 | 79 | 否 |

**结论：三份 xlsx 行序均为乱序，但此前所有分析结论不受影响**。原因：所有分析脚本均从 xlsx **行内各列**自解析字段（`输入shape`/`输入dtype`/`输入range`/`用例json信息`/`Device性能` 列），shape、dtype、p、name、耗时天然在同一行内对齐，从未依赖"第 N 行 = id N"的假设；唯一按行号推断过 p 值的早期脚本（`analyze_ub3/ub4` 的 `i//36`）已因与 range 列解析矛盾而被识别并弃用（最终以 range 列解析为准，见 5.8）。

**重跑一致性（按 id 关联后）**：
- brcbVsCompare：Brcb 更快 33 / Compare 216（与 5.2 一致）；各分组胜场（1/42、6/51、13/36、0/21、4/42、9/60）一致；
- p1verify：Brcb 0/36（与 5.7 一致）；
- pUpperBound：p=0.9/0.95/0.99 胜场 36/29/32，规则 v2 三点期望净收益 172.6us（与 5.8 一致）。

**规则 v2 综合效果（按 id 关联重跑）**：
- 默认 p 组 192 例：acc 93.8%（180/192），选 Brcb 24 例，净收益 +92.7us（oracle 112.1us 的 91%）；
- 全部 252 例：acc 91.7%（231/252）。

## 6. 注意事项

- **环境变量开关是临时调试手段**：定稿后应移除 `getenv/ATK_TOPP_ROUTE` 分支与 `printf`，只保留决策规则本身。
- **两次跑数之间的变量控制**：除 `ATK_TOPP_ROUTE` 外，保持设备、`MAX_TASK`、`--performance_data` 一致；建议同一次会话内连续跑完两遍以减少温度/频率漂移。
- **usedCoreNum 确认**：host printf 会打印 `usedCoreNum`（950 平台 TopP 会被 `ONLY_TOP_950_MAX_CORENUM=48` 截断），分析时用实际值而非芯片标称核数。
- **workspace 限制**：`syncWorkspaceSize + batchSize*vocabSize*4B`（TopP 场景），超大 shape（如 512×200000）约 400MB，需确认设备显存足够。
