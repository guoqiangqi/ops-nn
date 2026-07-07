# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（IterBatch 多批量路径）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上 **IterBatch（Iterate Batch，多批量迭代）** 路径的专题介绍。
>
> IterBatch 是 arch35 上 **FixPipe 硬件反量化**路径之一，专为 **多 batch（batchC > 1）** 的伪量化批量矩阵乘设计。其核心思想是利用 Matmul 库的 `IterateBatch` 接口，**将多个 batch 实例聚合为一次 MMAD 调用**，由硬件在一次迭代中连续完成多个 batch 的乘累加与 FixPipe 反量化输出，从而摊薄单 batch 的调度开销、提升 Cube 核吞吐。当 batch 维度存在广播（`batchA != batchB`）时，通过四维 batch 分解 + 内外层循环分离，将广播轴与非广播轴拆分处理，保证广播语义正确。
>
> 相关源码位置：
> - Kernel 侧：`op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h`（IterBatch 内核主体）、`op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h`（batch 索引计算、广播逻辑、GM 偏移）
> - Host 侧：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp/.h`（IterBatch tiling 求解，继承自 ASW tiling）
> - Tiling 数据：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`（`WeightQuantBatchMatmulV2ASWTilingDataParams`，与 ASW 共用）
> - Tiling Key 约束：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h:588-607`
> - 编译期分派：`op_kernel/arch35/weight_quant_batch_matmul_v2.cpp:452-476`

---

## 1. 路径定位

### 1.1 在五条 Tiling 路径中的位置

arch35 上算子按 `ALGORITHM` × `SUB_ALGORITHM` 两个 tiling key 字段分派到多条路径。IterBatch 的标识为：

| 字段 | 值 | 含义 |
|---|---|---|
| `SOC_VERSION_TYPE` | `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` (3) | 支持 INT8/INT4 立方体乘累加的 SOC |
| `ALGORITHM` | `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` (2) | FixPipe 硬件反量化算法 |
| `SUB_ALGORITHM` | `WQBMMV2_SUB_ALGO_ITERATE_BATCH` (6) 或 `WQBMMV2_SUB_ALGO_ITERATE_BATCH_NO_BATCH_OUT` (8) | 多批量迭代子算法 |
| `KERNEL_TYPE` | `ASCENDC_TPL_AIC_ONLY` | **仅 AIC 参与，AIV 不参与** |

### 1.2 IterBatch 与 ASW 的关系

IterBatch 与 ASW（自适应滑窗）是同属 FixPipe 硬件反量化算法族的两条兄弟路径。Host 侧 `WeightQuantBatchMatmulV2IterbatchTiling` **继承自** `WeightQuantBatchMatmulV2TilingASW`（`iterbatch_tiling.h:23`），复用了 ASW 的 `InstantiateTilingData`、`SetBatchParams`、`CalL1TilingDepth`、`CalStepKs`、`CheckAntiQuantScale`、`DoLibApiTiling`、`GetWorkspaceSize`、`PostTiling` 等方法，仅覆写 `DoOpTiling`、`IsCapable`、`GetTilingKey`，并新增 `CalL1Tiling`、`CalcIterBatch`、`GetBroadCastInfo`、`CheckBatch`、`GetGcd`。

| 路径 | `SUB_ALGORITHM` | 注册优先级 | 适用场景 | batch 处理 | 核心接口 |
|---|---|---|---|---|---|
| **ASW** | `WQBMMV2_SUB_ALGO_ASW` (4) | `ASW_PRIORITY = 10` | `batchC == 1`（单 batch） | 不迭代 batch，M×N 滑窗 | `mm_.Iterate()` 逐基本块 |
| **IterBatch** | `WQBMMV2_SUB_ALGO_ITERATE_BATCH` (6) / `NO_BATCH_OUT` (8) | `ITERBATCH_PRIORITY = 9` | `batchC > 1`（多 batch） | 多 batch 聚合迭代 | `mm_.IterateBatch()` 多 batch |

> **派发关系**：ASW 优先级（10）高于 IterBatch（9）。框架按优先级从高到低依次调用各模板的 `IsCapable()`。IterBatch 的 `IsCapable()`（`iterbatch_tiling.cpp:167-213`）在 `batchX == 1 && batchWeight == 1`（即纯单 batch）时返回 `false`，将单 batch 场景让渡给 ASW；多 batch 场景下由 IterBatch 接管。

### 1.3 两个子算法：ITERATE_BATCH 与 NO_BATCH_OUT

IterBatch 内部按 `enableBatchOut` 条件进一步分为两个子算法，区别在于 Matmul 库的 **BatchOut 模式**：

| 子算法 | `SUB_ALGORITHM` | MatmulConfig | `BatchOutMode` | 触发条件 |
|---|---|---|---|---|
| **ITERATE_BATCH** | 6 | `MM_CFG_MULTI_BATCH` | `MULTI_BATCH` | `enableBatchOut == true` |
| **NO_BATCH_OUT** | 8 | `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` | `SINGLE_BATCH` | `enableBatchOut == false` |

`enableBatchOut` 的判定（`iterbatch_tiling.cpp:224-226`）需同时满足三个条件：
1. `baseM >= singleCoreM` —— M 方向可被单个 base 块覆盖（即 `singleCoreM == baseM`，M 无需多块切分）
2. `baseN >= singleCoreN` —— N 方向可被单个 base 块覆盖（即 `singleCoreN == baseN`，N 无需多块切分）
3. `CeilDiv(N, 16) % 2 == 0` —— N 按 CUBE_BLOCK(16) 向上取整后为偶数（N 对齐 32 个 cube 块）

> **BatchOut 的含义**：`MULTI_BATCH` 模式下，Matmul 库在 L0C 中同时容纳多个 batch 的输出结果（受 `nBatchOutNum` 约束），由 FixPipe 批量写回 GM；`SINGLE_BATCH` 模式下每个 batch 的结果独立写回。当 M/N 较大（需多块切分）或 N 不满足对齐时，L0C 不足以容纳多 batch 输出，退化为 `SINGLE_BATCH`。

MatmulConfig 的构造（`weight_quant_batch_matmul_v2.cpp:66-71`）：

```cpp
constexpr MatmulConfigMode configMode = MatmulConfigMode::CONFIG_NORM;
constexpr MatmulBatchParams batchParams{false, BatchMode::BATCH_LESS_THAN_L1, false, BatchOutMode::MULTI_BATCH};
constexpr MatmulConfig MM_CFG_MULTI_BATCH = GetMMConfig<configMode>(batchParams);
constexpr MatmulBatchParams batchParamsNoBatchOut{false, BatchMode::BATCH_LESS_THAN_L1, false,
                                                  BatchOutMode::SINGLE_BATCH};
constexpr MatmulConfig MM_CFG_MULTI_BATCH_NO_BATCH_OUT = GetMMConfig<configMode>(batchParamsNoBatchOut);
```

其中 `BatchMode::BATCH_LESS_THAN_L1` 表示 batch 维度数据总量不超过 L1 容量（单核可容纳所有 batch 的 A/B 数据），这是 IterBatch 的前提。

### 1.4 能力约束

IterBatch 路径与 ASW 共享同一组 Tiling Key 约束（`arch35_tiling_key.h:588-607`）：

| 约束字段 | 允许值 | 说明 |
|---|---|---|
| `IS_WEIGHT_NZ` | 0（恒） | weight 必须为 **ND** 格式，不支持 NZ |
| `HAS_ANTIQUANT_OFFSET` | 0（恒） | **不支持反量化 offset**（FixPipe 硬件限制） |
| `ANTIQUANT_TYPE` | `PER_TENSOR`(1) / `PER_CHANNEL`(2) | 仅支持 PerTensor/PerChannel，不支持 PerGroup/MX |
| `QUANT_TYPE` | `PER_TENSOR`(1) / `NONE`(0) | 输出量化仅 PerTensor |
| `TRANS_A` / `TRANS_B` | 0 / 1 均可 | 支持所有四种转置组合 |
| `HAS_BIAS` | 0 / 1 | 支持有/无 bias |
| `IS_BIAS_FP32` | 0（恒） | bias 类型与 x 一致（非 FP32） |
| weight dtype | INT8 / INT4 | 由 `__CUBE_S8S4_S4S4__` 编译宏控制 |

> **为何不支持 offset / PerGroup / NZ？** 这些都是 FixPipe 硬件反量化的固有限制：FixPipe 在 L0C→GM 输出阶段只能配置一个标量（PerTensor）或沿 N 的向量（PerChannel）scale，无法沿 K 维切换（故无 PerGroup），无法做加法（故无 offset）；ND 格式是 L0B 加载的硬性要求。详见 [arch35 反量化详细介绍](arch35_antiquant.md)。

### 1.5 IsCapable 能力检查

IterBatch 的 `IsCapable()`（`iterbatch_tiling.cpp:167-213`）执行五道检查，任一不满足则返回 `false`（让渡给其他路径）：

| 检查 | 条件 | 失败时行为 | 代码依据 |
|---|---|---|---|
| 1. 转置+单batchB | `!transA && batchWeight == 1` | 返回 `false`（batchA 可与 M 共轴，无需 IterBatch） | `:169-171` |
| 2. 双单batch | `batchX == 1 && batchWeight == 1` | 返回 `false`（纯单 batch，让渡 ASW） | `:173-178` |
| 3. 双向广播 | `isBroadcastA && isBroadcastB` | 返回 `false`（仅支持单矩阵广播） | `:186-189` |
| 4. 多轴广播 | `broadcastNum != 0 && broadcastNum != 1` | 返回 `false`（仅支持单 batch 轴广播） | `:191-196` |
| 5. iterBatch 不足 | `iterBatch <= 1` | 返回 `false`（L1 装不下 2 个 batch，无聚合收益） | `:198-199` |

> **检查 1 的含义**：当 `transA == false`（A 非转置，行主存 `[M, K]`）且 `batchWeight == 1`（B 无 batch）时，A 的 batch 维度可与 M 维度「共轴」——即把 `(batch, M, K)` 视为 `(batch*M, K)` 的普通矩阵乘，无需专门的 batch 迭代。此场景由其他路径处理更高效。

> **检查 5 的含义**：`CalcIterBatch()` 根据 L1 剩余空间计算单次 `IterateBatch` 可聚合的 batch 数。若 L1 连 2 个 batch 的 A+B 数据都装不下（`iterBatch <= 1`），则多 batch 聚合无意义，让渡其他路径。

通过全部检查后，`iterBatch` 被进一步约束（`:201-210`）：
1. `perCoreBatch = CeilDiv(batchY, aicNum)` —— 每核理论需处理的 batch 数
2. `iterBatch = clamp(iterBatch, 1, perCoreBatch)` —— 不超过每核 batch 数
3. 若为广播场景（`broadcastNum == 1`）：`iterBatch = GetGcd(innerBatchNum, iterBatch)` —— 必须能整除广播内轴，保证不出现一个聚合 batch 跨越多个广播 batch

---

## 2. FixPipe 硬件反量化数据流

IterBatch 路径的端到端数据流与 ASW 完全一致（AIC 内部四管道，AIV 不参与）：

```
1. MTE2:  GM(weight INT8/INT4) ──▶ L1B
          GM(x FP16/BF16)       ──▶ L1A
2. MTE1:  L1B ──▶ L0B(INT8/INT4)
          L1A ──▶ L0A(FP16/BF16)
3. 配置:  SetQuantScalar(scaleScalar)        // PerTensor
          SetQuantVector(scaleGlobal_[off])  // PerChannel
4. MMAD:  L0A(FP16) × L0B(INT8/INT4) ──▶ L0C(INT32)   // 多 batch 连续累加
5. FIXP:  L0C(INT32) × scale ──▶ GM(y FP16/BF16)       // 硬件反量化在此阶段
```

**关键点**：weight **保持低比特**进入 L0B，MMAD 做 `INT8×FP16→INT32` 的混合精度乘累加，反量化（乘 scale）由 FixPipe 硬件在 L0C→GM 输出阶段完成。因此 AIV 完全不参与——`Init()` 与 `Process()` 开头均有 `if ASCEND_IS_AIV { return; }`（`iterbatch.h:78-80`、`:113-115`）。

### 2.1 与 ASW 数据流的差异

虽然单步数据流相同，但 IterBatch 在 **MMAD 调用粒度** 上有本质区别：

| 维度 | ASW | IterBatch |
|---|---|---|
| MMAD 调用 | `mm_.Iterate()` —— 每次处理 **1 个** M×N 基本块 | `mm_.IterateBatch()` —— 每次处理 **多个** batch 的 M×N 块 |
| batch 循环 | 无（batchC==1） | 外层循环遍历 batch 组合，内层 IterateBatch 聚合 |
| L0C 利用 | 单基本块结果 | 多 batch 结果并驻 L0C（`nBatchOutNum`） |
| 任务划分 | M×N 网格滑窗 | batch 维度核间切分 + 单 batch 内 M×N |

### 2.2 scale 的两种配置方式

`CalcMmWithBatch()`（`iterbatch.h:135-154`）根据反量化粒度配置 scale：

- **PerTensor**：`mm_.SetQuantScalar(block_.offset_.scaleScalar)` —— scale 是标量。`Init()` 中 `block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale)`（`iterbatch.h:96`），将 FP16/BF16 scale 的位模式按 64 位整数读取（type-punning），直接写入 FixPipe 硬件寄存器。
- **PerChannel**：`mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale])` —— scale 是沿 N 轴的向量。

可选 bias：`mm_.SetBias(biasGlobal_[block_.offset_.offsetBias])`（`:146`）。

> **scale 配置在每次 IterateBatch 调用前**：`CalcMmWithBatch()` 的内层循环每轮都重新 `SetQuantScalar`/`SetQuantVector`，因为不同 batch 组合可能对应不同的 N 偏移（PerChannel 场景）。`offsetScale` 当前恒为 0（`iterbatch_block.h:252`），因 PerChannel scale 在 batch 间不变化（scale 沿 N，与 batch 无关）。

---

## 3. 核心概念：IterateBatch 多批量聚合

IterBatch 路径的灵魂是 **多 batch 聚合**——将多个 batch 实例打包为一次 `mm_.IterateBatch()` 调用。理解它需要建立三个概念：`iterBatch`（聚合粒度）、`loopTimes`（外层循环）、`nBatchOutNum`（L0C 约束）。

### 3.1 iterBatch：单次聚合的 batch 数

`iterBatch` 是 Host 侧 tiling 求解的核心参数，表示**一次 `IterateBatch` 调用聚合的 batch 数量**。由 `CalcIterBatch()`（`iterbatch_tiling.cpp:96-122`）根据 L1 剩余空间计算：

$$
\text{iterBatch} = \left\lfloor \frac{\text{leftL1Size}}{\text{sizeof}(\text{alignM} \times \text{alignK}, \text{aDtype}) + \text{sizeof}(\text{alignK} \times \text{alignN}, \text{bDtype})} \right\rfloor
$$

其中：
- `leftL1Size = l1Size - singleCoreBiasSize - singleCoreScaleSize` —— 扣除 bias 和 scale 后的 L1 剩余空间
- `alignM/N/K` —— M/N/K 按数据类型对齐后的值（`transA`/`transB` 影响对齐粒度）
- 分母是一个 batch 的 A 数据量 + B 数据量

> **直觉理解**：L1 要同时容纳 `iterBatch` 个 batch 的 A 和 B 数据（`BATCH_LESS_THAN_L1` 模式），故 `iterBatch` = L1 剩余空间 ÷ 单 batch A+B 体积。`iterBatch` 越大，单次 IterateBatch 聚合的 batch 越多，调度开销摊薄越充分。

`iterBatch` 最终写入 tiling data 的 `matmulTiling.BatchNum` 字段（`adaptive_sliding_window_tiling.cpp:335`），Matmul 库据此控制 IterateBatch 的内部 batch 迭代数。同时写入 `ALayoutInfoB`/`BLayoutInfoB`/`CLayoutInfoB`（`:336-350`），描述 A/B/C 的 batch 布局。

### 3.2 loopTimes：外层循环轮数

`iterBatch` 决定了单次聚合的 batch 数，而总 batch 数（`calcBatchNum`）可能远大于 `iterBatch`。Kernel 侧用 `loopTimes` 表示外层循环轮数（`iterbatch_block.h:108`）：

$$
\text{loopTimes} = \text{CeilDiv}(\text{calcBatchNum},\ \text{mainLoopPerCoreBatchNum} \times \text{useCoreNum})
$$

其中：
- `calcBatchNum` —— 需计算的总 batch 数（含广播拆分，见 §4）
- `mainLoopPerCoreBatchNum = BatchNum = iterBatch` —— 每核每轮处理的 batch 数
- `useCoreNum` —— 使用的核数

每轮所有核共处理 `mainLoopPerCoreBatchNum × useCoreNum` 个 batch，`loopTimes` 轮处理完毕。

**尾轮处理**（`iterbatch_block.h:109-115`）：
```cpp
lastLoopAllBatchNum     = calcBatchNum % (mainLoopPerCoreBatchNum * useCoreNum);  // 尾轮总 batch 数
lastLoopAllBatchNum     = (lastLoopAllBatchNum == 0) ? mainLoopPerCoreBatchNum * useCoreNum : lastLoopAllBatchNum;
lastLoopPreCoreBatchNum = lastLoopAllBatchNum / useCoreNum;   // 尾轮每核 batch 数（前 lastLoopBlockNum 个核各 +1）
lastLoopBlockNum        = lastLoopAllBatchNum % useCoreNum;   // 尾轮多处理 1 个 batch 的核数
```

- 尾轮若整除（`lastLoopAllBatchNum == 0`），则尾轮与满轮相同，全核满载。
- 否则，前 `lastLoopBlockNum` 个核各处理 `lastLoopPreCoreBatchNum + 1` 个 batch，其余核处理 `lastLoopPreCoreBatchNum` 个。

### 3.3 nBatchOutNum：L0C 容量约束

`nBatchOutNum`（`iterbatch_block.h:104-106`）表示 **L0C 可同时容纳的 batch 输出数**：

$$
\text{nBatchOutNum} = \min\left(\frac{\text{L0C\_SIZE\_256K}}{\text{baseM} \times \text{baseN} \times \text{dbL0C} \times \text{sizeof(int32)}} ,\ \text{BatchNum}\right)
$$

- `L0C_SIZE_256K = 256 × 1024` 字节 —— L0C 总容量
- `baseM × baseN × sizeof(int32)` —— 单 batch 的 L0C 占用（MMAD 累加结果为 INT32）
- `dbL0C` —— L0C 双缓冲倍数（1 或 2）
- `BatchNum = iterBatch` —— tiling 下发的聚合 batch 数

> **作用**：`nBatchOutNum` 限制 FixPipe 批量写回的 batch 数。当 `iterBatch > nBatchOutNum` 时，Matmul 库内部会将一次 IterateBatch 拆分为多次 L0C 写回。`MULTI_BATCH` 模式（子算法 6）利用 `nBatchOutNum` 批量写回提升效率；`SINGLE_BATCH` 模式（子算法 8）则每次只写 1 个 batch。

### 3.4 三层循环结构总览

综合上述概念，IterBatch 的 Kernel 侧 `Process()`（`iterbatch.h:111-132`）形成三层循环结构：

```
Process()
├─ if (innerBatchNum == 0):           // 无广播
│   └─ CalcMmWithBatch()              // 单次调用，iterBatch 聚合
│       └─ for (loopIndex in loopTimes):
│           ├─ SetQuantScalar/Vector
│           ├─ GetMultiBatchInfo(loopIndex)   // 计算 batchIndex/batchANum/batchBNum
│           ├─ CalcGMOffset()                 // 计算 A/B/C 的 GM 偏移
│           ├─ SetTensorA/B, SetBias, SetBatchNum
│           └─ mm_.IterateBatch()             // 多 batch 一次 MMAD
│
└─ if (innerBatchNum > 0):            // 有广播
    └─ for (b1Index in iterBatch1):          // 外层循环：非广播 batch 维度
        └─ for (b2Index in iterBatch2):
            └─ for (b3Index in iterBatch3):
                ├─ GetBroadcastBatchOffset()  // 计算外层 batch 偏移
                └─ CalcMmWithBatch()          // 内层：广播维度 batch 聚合
                    └─ for (loopIndex in loopTimes): ...
```

- **无广播**（`innerBatchNum == 0`）：batchA 与 batchB 无需广播，所有 batch 直接聚合，`batchCOffset = 0`。
- **有广播**（`innerBatchNum > 0`）：外层三重循环遍历非广播 batch 维度（`iterBatch1/2/3`），内层 `CalcMmWithBatch` 处理广播维度的 batch 聚合。

---

## 4. Batch 广播处理

当 `batchA != batchB` 时，其中一个矩阵的 batch 维度需要广播（broadcast）。这是 IterBatch 区别于普通 batch matmul 的关键复杂度。广播处理通过 **四维 batch 分解** 与 **内外层循环分离** 实现。

### 4.1 四维 batch 分解

输出 C 的 batch 维度被分解为四维 `(batch1, batch2, batch3, batch4)`，对应 A/B 亦然：

```
batchC = batchC1 × batchC2 × batchC3 × batchC4
batchA = batchA1 × batchA2 × batchA3 × batchA4
batchB = batchB1 × batchB2 × batchB3 × batchB4
```

> **维度映射**（`SetBatchParams()`，`adaptive_sliding_window_tiling.cpp:289-307`）：
> - `batchC1 ← batchY0`，`batchC2 ← batchY1`，`batchC3 ← batchY2`，`batchC4 ← batchY3`
> - `batchA1 ← batchX0`，`batchA2 ← batchX1`，`batchA3 ← batchX2`，`batchA4 ← batchX3`
> - `batchB1 ← batchWeight0`，`batchB2 ← batchWeight1`，`batchB3 ← batchWeight2`，`batchB4 ← batchWeight3`
>
> `batchY0` 为最外层（最慢变），`batchY3` 为最内层（最快变）。

### 4.2 广播轴检测与内外层分离

`UpdateBatchInfo()`（`iterbatch_block.h:123-164`）从最内层（batch4）向外层（batch1）逐轴检测 A/B 差异，**找到最内层的广播轴**，将其作为内层（`calcBatchNum`），其外层各轴作为外层循环（`iterBatch1/2/3`）：

| 广播轴 | `iterBatch3` | `iterBatch2` | `iterBatch1` | `innerBatchNum` | `calcBatchNum` | `broadcastFlag` |
|---|---|---|---|---|---|---|
| 无需广播 | — | — | — | 0 | `batchC` | `NO_NEED_BROADCAST` (0) |
| batch4 | `batchC3` | `batchC2` | `batchC1` | 1 | `batchC4` | `A`/`B_NEED_BROADCAST` |
| batch3 | 1 | `batchC2` | `batchC1` | `batchC4` | `batchC4 × batchC3` | `A`/`B_NEED_BROADCAST` |
| batch2 | 1 | 1 | `batchC1` | `batchC4 × batchC3` | `batchC4×C3×C2` | `A`/`B_NEED_BROADCAST` |
| batch1 | 1 | 1 | 1 | `batchC4×C3×C2` | `batchC` | `A`/`B_NEED_BROADCAST` |

**规则解读**：
- `innerBatchNum`：广播矩阵（batch=1 的那个）在内层（广播轴及更内层）的有效 batch 数。若 A 广播（`batchA_x == 1`），则 `innerBatchNum` 是 A 在内层的 batch 数；B 同理。
- `calcBatchNum`：需实际计算的 batch 总数 = 内层所有 batch 的乘积（广播轴 × 更内层轴）。
- `iterBatch1/2/3`：外层循环范围 = 广播轴之外的各 C batch 维度。
- `broadcastFlag`：`batchA_x == 1` → `A_NEED_BROADCAST` (1)；`batchB_x == 1` → `B_NEED_BROADCAST` (2)。

> **为何从最内层找广播轴？** 从最内层（batch4）向外检测，找到第一个 A/B 不同的轴作为广播轴。这样内层（`calcBatchNum`）包含广播轴及全部更内层轴，外层（`iterBatch1/2/3`）只含更外层轴。内外分离使得外层循环只需计算 `batchCOffset`（非广播矩阵的 batch 步进），内层 `CalcMmWithBatch` 专注处理广播维度的 batch 聚合。

> **IsCapable 的广播约束**：`GetBroadCastInfo()`（`iterbatch_tiling.cpp:124-150`）从最内层（batchX3/Weight3）向外层检测，统计 `broadcastNum`（需广播的轴数）和 `innerBatchNum`（内层 batch 乘积）。`IsCapable()` 要求 `broadcastNum <= 1`（仅单轴广播）且不能同时广播 A 和 B。这是 IterBatch 的能力边界——多轴广播场景由其他路径处理。

### 4.3 内层 batch 索引：GetBatchInfo

`GetBatchInfo(batchNum)`（`iterbatch_block.h:166-191`）根据当前 `batchIndex` 和广播标志，计算 `batchANum`/`batchBNum`（本次 IterateBatch 的 A/B batch 数）和 `batchAIndex`/`batchBIndex`（A/B 的起始 batch 索引）：

| 场景 | `batchANum` | `batchBNum` | `batchAIndex` | `batchBIndex` |
|---|---|---|---|---|
| 无广播 | `min(batchNum, batchA)` | `min(batchNum, batchB)` | `min(batchIndex, batchA-1)` | `min(batchIndex, batchB-1)` |
| A 广播（`batchIndex >= innerBatchNum-1`） | `min(innerBatchNum, batchNum)` | `batchNum` | `batchIndex % innerBatchNum` | `batchIndex` |
| B 广播（`batchIndex >= innerBatchNum-1`） | `batchNum` | `min(innerBatchNum, batchNum)` | `batchIndex` | `batchIndex % innerBatchNum` |
| 有广播但 `batchIndex < innerBatchNum-1` | `batchNum` | `batchNum` | `batchIndex` | `batchIndex` |

**关键逻辑**：
- **无广播**：A/B 的 batch 数均不超过各自总 batch，索引做 clamp 防越界。
- **A 广播**：A 的 batch 数被限制在 `innerBatchNum` 内，`batchAIndex` 对 `innerBatchNum` 取模——即 A 的数据在内层循环中**循环复用**（广播语义）。B 正常递增。
- **B 广播**：对称处理，B 的索引取模，A 正常递增。
- **边界条件** `batchIndex >= innerBatchNum - 1`：详见下方专题说明。

> **广播的本质**：广播矩阵的 batch 数据在内层 `calcBatchNum` 个 batch 计算中被复用。通过 `batchIndex % innerBatchNum` 实现循环索引，使广播矩阵的数据在 GM 中只读取 `innerBatchNum` 份，却被 `calcBatchNum` 次计算引用。

#### 4.3.1 边界条件 `batchIndex >= innerBatchNum - 1` 详解

`GetBatchInfo` 中广播分支的触发条件是 `batchIndex >= innerBatchNum - 1`（而非 `>= innerBatchNum`），这一 `-1` 的设计源于 **聚合粒度 `batchNum` 与广播矩阵内轴容量的交互**：

1. **`batchNum` 的含义**：`GetBatchInfo(batchNum)` 的入参 `batchNum` 是**本次 `IterateBatch` 调用聚合的 batch 数**（满轮为 `iterBatch`，尾轮可能更小）。Matmul 库会从 `batchAIndex`/`batchBIndex` 起始，连续访问 `batchANum`/`batchBNum` 个 batch 的数据。

2. **广播矩阵的容量**：广播矩阵（如 A 广播时）在内层仅有 `innerBatchNum` 个有效 batch（索引 `0` ~ `innerBatchNum-1`）。若一次聚合的 `batchNum` 个 batch 中有任何一个超出此范围，就必须对广播矩阵的索引取模。

3. **`-1` 的原因**：当 `batchIndex == innerBatchNum - 1`（广播矩阵的最后一个有效索引）时，若 `batchNum > 1`，则本次聚合会访问索引 `innerBatchNum-1, innerBatchNum, ...`，其中 `innerBatchNum` 及之后已越界，必须取模。因此条件使用 `>= innerBatchNum - 1` 而非 `>= innerBatchNum`，**提前一步**触发取模逻辑，保证 `batchNum > 1` 时不越界。

4. **`batchNum == 1` 时的安全性**：当 `batchIndex == innerBatchNum - 1` 且 `batchNum == 1` 时，取模操作 `(innerBatchNum-1) % innerBatchNum = innerBatchNum-1`，结果与不取模相同，故条件偏保守但不影响正确性。

> **简记**：`innerBatchNum - 1` 是广播矩阵内轴的**最后一个有效索引**。从该索引起，聚合 `batchNum` 个 batch 必然触及边界，故需取模。`batchIndex < innerBatchNum - 1` 时，聚合范围仍在广播矩阵容量内，A/B 索引可正常递增。

> **`batchANum = Min(innerBatchNum, batchNum)` 的含义**：A 广播时，单次聚合的 A batch 数不超过 `innerBatchNum`（A 在内层仅有这么多 batch）。若 `batchNum > innerBatchNum`，Matmul 库内部会对 A 的 batch 索引做循环回绕，等效于 `batchAIndex` 取模后连续访问。

### 4.4 外层 batch 偏移：GetBroadcastBatchOffset

`GetBroadcastBatchOffset(b1Index, b2Index, b3Index)`（`iterbatch_block.h:213-229`）计算外层循环的 `batchCOffset`——非广播矩阵在外层 batch 维度的步进偏移：

| 广播轴 | `batchCOffset` 公式 | 含义 |
|---|---|---|
| batch1 | `0` | 外层无维度，偏移恒 0 |
| batch2 | `b1Index` | 沿 batch1 步进 |
| batch3 | `b2Index + b1Index × iterBatch2` | batch2 快变、batch1 慢变 |
| batch4 | `b3Index + b2Index × iterBatch3 + b1Index × iterBatch2` | batch3 快变、batch2 中、batch1 慢变 |

> **`batchCOffset` 的语义**：它是外层 batch 组合在非广播矩阵 batch 空间中的线性索引。外层循环的三重嵌套以 `b3Index`（最内层）快变、`b1Index`（最外层）慢变，与 batch 维度的存储顺序一致。

### 4.5 GM 偏移：CalcGMOffset

`CalcGMOffset()`（`iterbatch_block.h:231-254`）综合 `batchIndex`、`batchCOffset`、`broadcastFlag` 计算各张量的 GM 偏移：

**A_NEED_BROADCAST**（A 广播，B 非广播）：
```
offsetA = batchAIndex × singleASize + batchCOffset × innerBatchNum × singleASize
offsetB = batchBIndex × singleBSize + batchCOffset × calcBatchNum  × singleBSize
offsetC = batchIndex × singleCSize  + batchCOffset × calcBatchNum  × singleCSize
```

**B_NEED_BROADCAST**（B 广播，A 非广播）：
```
offsetA = batchAIndex × singleASize + batchCOffset × calcBatchNum  × singleASize
offsetB = batchBIndex × singleBSize + batchCOffset × innerBatchNum × singleBSize
offsetC = batchIndex × singleCSize  + batchCOffset × calcBatchNum  × singleCSize
```

**NO_NEED_BROADCAST**（无广播）：
```
offsetA = batchAIndex × singleASize
offsetB = batchBIndex × singleBSize
offsetC = batchIndex × singleCSize
```

**关键不对称**：
- **广播矩阵**（batch=1 的那个）的外层步进是 `innerBatchNum × singleSize`——因为广播矩阵在外层只有 `innerBatchNum` 个 batch（内层广播轴的 batch 数），每个外层组合步进 `innerBatchNum` 份数据。
- **非广播矩阵**的外层步进是 `calcBatchNum × singleSize`——非广播矩阵有完整的 `calcBatchNum` 个 batch，每个外层组合步进 `calcBatchNum` 份数据。
- **C（输出）** 的外层步进始终是 `calcBatchNum × singleCSize`——C 有完整的 `calcBatchNum` 个 batch 输出。

> **`singleASize`/`singleBSize`/`singleCSize`**（`iterbatch_block.h:95-100`）：
> - `singleASize = M × Ka` —— 单 batch A 矩阵元素数
> - `singleBSize = N × Kb` —— 单 batch B 矩阵元素数
> - `singleCSize = M × N` —— 单 batch C 矩阵元素数

`offsetScale` 和 `offsetBias` 当前恒为 0（`:252-253`），因 PerChannel scale 沿 N 轴（与 batch 无关），bias 亦然。

---

## 5. 多 batch 索引映射：GetMultiBatchInfo

`GetMultiBatchInfo(loopIndex)`（`iterbatch_block.h:193-211`）将外层循环的 `loopIndex` 映射为当前核的 `batchIndex` 和本轮 batch 数，分三种情况：

### 5.1 满轮（非尾轮）

```cpp
if (loopIndex + 1 < loopTimes) {
    batchIndex = loopIndex × mainLoopPerCoreBatchNum × useCoreNum + blockIdx × mainLoopPerCoreBatchNum;
    GetBatchInfo(mainLoopPerCoreBatchNum);   // 每核 iterBatch 个 batch
}
```

每核处理 `mainLoopPerCoreBatchNum`（= `iterBatch`）个 batch，核间按 `blockIdx` 错开。

### 5.2 尾轮——多 batch 核

```cpp
else if (blockIdx < lastLoopBlockNum) {
    batchIndex = loopIndex × mainLoopPerCoreBatchNum × useCoreNum
               + blockIdx × (lastLoopPreCoreBatchNum + 1);
    GetBatchInfo(lastLoopPreCoreBatchNum + 1);   // 前 lastLoopBlockNum 个核多处理 1 个
}
```

尾轮中前 `lastLoopBlockNum` 个核各处理 `lastLoopPreCoreBatchNum + 1` 个 batch。

### 5.3 尾轮——少 batch 核

```cpp
else {
    batchIndex = loopIndex × mainLoopPerCoreBatchNum × useCoreNum
               + lastLoopBlockNum × (lastLoopPreCoreBatchNum + 1)
               + (blockIdx - lastLoopBlockNum) × lastLoopPreCoreBatchNum;
    GetBatchInfo(lastLoopPreCoreBatchNum);   // 其余核处理 lastLoopPreCoreBatchNum 个
}
```

剩余核各处理 `lastLoopPreCoreBatchNum` 个 batch。

### 5.4 索引映射实例

以 `calcBatchNum=100, iterBatch=8, useCoreNum=10` 为例：

- `mainLoopPerCoreBatchNum = 8`
- `loopTimes = CeilDiv(100, 8×10) = CeilDiv(100, 80) = 2`
- `lastLoopAllBatchNum = 100 % 80 = 20`
- `lastLoopPreCoreBatchNum = 20 / 10 = 2`
- `lastLoopBlockNum = 20 % 10 = 0`（整除，无多 batch 核）

**第 0 轮**（满轮，`loopIndex=0`）：每核 8 个 batch，10 核共 80 个。

| blockIdx | batchIndex | batchNum |
|---|---|---|
| 0 | 0×8×10 + 0×8 = 0 | 8 |
| 1 | 0×80 + 1×8 = 8 | 8 |
| 9 | 0×80 + 9×8 = 72 | 8 |

**第 1 轮**（尾轮，`loopIndex=1`，`lastLoopBlockNum=0`）：每核 2 个 batch，10 核共 20 个。

| blockIdx | batchIndex | batchNum |
|---|---|---|
| 0 | 1×80 + 0×(2+1) + (0-0)×2 = 80 | 2 |
| 1 | 80 + 0 + 1×2 = 82 | 2 |
| 9 | 80 + 0 + 9×2 = 98 | 2 |

---

## 6. Host 侧 Tiling 求解

`WeightQuantBatchMatmulV2IterbatchTiling`（`iterbatch_tiling.h:23`）继承自 `WeightQuantBatchMatmulV2TilingASW`，注册优先级 `ITERBATCH_PRIORITY = 9`（`iterbatch_tiling.cpp:31`、`:245`）。

### 6.1 Tiling 流程

`DoOpTiling()`（`iterbatch_tiling.cpp:36-45`）仅三步（比 ASW 少 `AnalyseSlidingWinInfo` 和 `SetTilingData`，因 IterBatch 不用滑窗）：

```
1. InstantiateTilingData()  ── 分配 WeightQuantBatchMatmulV2ASWTilingDataParams（继承自 ASW）
2. CalL1Tiling()             ── L1/L0 tiling 求解 + 核数计算（IterBatch 覆写）
3. SetBatchParams()          ── 写入 batch 参数（继承自 ASW）
```

随后框架调用 `DoLibApiTiling()`（继承自 ASW，填充 `TCubeTiling`）、`GetWorkspaceSize()`、`PostTiling()`。

### 6.2 CalL1Tiling（IterBatch 覆写）

`CalL1Tiling()`（`iterbatch_tiling.cpp:47-94`）是 IterBatch 的核心 tiling 逻辑，与 ASW 的 `CalL1Tiling` 有重要区别：

**1. 核数计算——按 batch 切分**（`:49-59`）：

```cpp
calcBatch = ...  // 根据 batchX/Weight 差异层级计算
basicTiling_.usedCoreNum = min(aicNum, calcBatch);
```

`calcBatch` 的计算逻辑（`:49-58`）与 Kernel 侧 `UpdateBatchInfo` 类似——从最内层 batch3 向外层检测，找到广播轴后取其内层 batch 乘积。核数不超过 `calcBatch`（避免空核）。

> **与 ASW 的核心区别**：ASW 按 M×N 基本块网格切分核数（`totalBlockCnt`），IterBatch 按 batch 切分核数（`calcBatch`）。这是因为 IterBatch 的并行维度是 batch，而非 M×N 空间。

**2. singleCore = 全量 M/N/K**（`:60-62`）：

```cpp
singleCoreM = mSize;   // 单核覆盖全 M
singleCoreN = nSize;   // 单核覆盖全 N
singleCoreK = kSize;   // 单核覆盖全 K
```

> IterBatch 中**每核处理完整的 M×N 矩阵**，核间只在 batch 维度切分。这与 ASW（每核处理一个 baseM×baseN 基本块）截然不同。

**3. baseM/baseN/baseK 对齐**（`:64-82`）：与 ASW 的 `CalcBasicBlock` 相同的双重对齐原则——L1 层 32B 对齐 + L0 层 16 对齐。`baseM = min(M, 128)`，`baseN = min(N, 128)`。

**4. stepM = stepN = 1**（`:84-85`）：单核单步，因每核处理完整 M×N。

**5. dbL0c 决策**（`:88-92`）：

```cpp
dbL0c = ((baseM × baseN × 4 × 2 <= l0cSize) && CheckAntiQuantScale(baseN, 2)) ? 2 : 1;
```

L0C 双缓冲开启条件：`baseM×baseN×INT32×2 ≤ L0C容量` 且 PerChannel scale 向量在双缓冲下不超限（`baseN ≤ 256`）。

**6. L1 深度求解**（`:93`）：调用继承自 ASW 的 `CalL1TilingDepth(leftL1Size_)`，计算 `depthA1`/`depthB1`/`stepKa`/`stepKb`。

> **`leftL1Size_` 的来源**：`CalcIterBatch()`（`:96-122`）计算 `leftL1Size_ = l1Size - singleCoreBiasSize - singleCoreScaleSize`，扣除 bias 和 scale 的 L1 占用。注意 `CalcIterBatch()` 在 `IsCapable()` 中被调用（`:197`），先于 `CalL1Tiling()`，故 `leftL1Size_` 在 `CalL1Tiling` 调用前已就绪。

### 6.3 CalcIterBatch

`CalcIterBatch()`（`iterbatch_tiling.cpp:96-122`）计算 L1 可容纳的最大 batch 数：

```cpp
leftL1Size_ = l1Size - singleCoreBiasSize - singleCoreScaleSize;
// 对齐 M/N/K
alignMValue = CeilAlign(mSize, baseMAlignNum);
alignNValue = CeilAlign(nSize, baseNAlignNum);
alignKValue = CeilAlign(kSize, baseKAlignNum);
// 单 batch A+B 体积
singleBatchSize = GetSizeWithDataType(alignM × alignK, aDtype)    // A 体积
                + GetSizeWithDataType(alignK × alignN, bDtype);    // B 体积
iterBatch = FloorDiv(leftL1Size_, singleBatchSize);
```

> **对齐粒度**（`:107-113`）：
> - `baseMAlignNum`：`transA ? 32B对齐(dType) : CUBE_BLOCK(16)`
> - `baseNAlignNum`：`transB ? CUBE_BLOCK(16) : 32B对齐(dType)`
> - `baseKAlignNum`：`(transA && !transB) ? CUBE_BLOCK(16) : 32B对齐(aDtype)`
>
> 转置状态影响对齐粒度，因转置矩阵的存储布局不同。

### 6.4 GetBroadCastInfo

`GetBroadCastInfo()`（`iterbatch_tiling.cpp:124-150`）从最内层（batchX3/Weight3）向外层检测广播，使用**独立 `if`**（非 `else if`）逐轴统计，统计：

| 输出参数 | 含义 |
|---|---|
| `broadcastNum` | 需广播的轴数（0 或 1，受 IsCapable 约束） |
| `innerBatchNum` | 内层（广播轴及更内层）的 C batch 乘积 |
| `isBroadcastA` | A 是否需要广播（batchX < batchWeight） |
| `isBroadcastB` | B 是否需要广播（batchX > batchWeight） |

> **Host 与 Kernel 广播检测的关系**：二者均从**最内层**（batchX3/batchA4）向**最外层**（batchX0/batchA1）逐轴检测，但结构不同：
>
> | 维度 | Host `GetBroadCastInfo` | Kernel `UpdateBatchInfo` |
> |---|---|---|
> | 检测方向 | 内层 → 外层（batchX3→batchX0） | 内层 → 外层（batchA4→batchA1） |
> | 条件结构 | **独立 `if`**（统计所有广播轴） | **`else if` 链**（找到最内层广播轴即停） |
> | `innerBatchNum` 计算 | 仅乘以紧邻内轴的 `batchY` | 乘以所有更内层轴的 `batchC` 乘积 |
> | 用途 | `IsCapable` 中约束 `iterBatch`（GCD） | `GetBatchInfo`/`CalcGMOffset` 索引计算 |
>
> **`innerBatchNum` 的差异**：当广播轴为 batch4 或 batch3 时，Host 与 Kernel 的 `innerBatchNum` 一致（分别为 1、`batchC4`）。当广播轴为 batch2 或 batch1 时，Host 的 `innerBatchNum` 仅包含紧邻内轴的 batch 维度（如 batch2 广播时 Host = `batchC3`，Kernel = `batchC4 × batchC3`），**Host 值 ≤ Kernel 值**。这使得 Host 的 GCD 约束更保守（`iterBatch` 可能偏小），但不影响正确性——较小的 `iterBatch` 总是安全的。

### 6.5 GetGcd 与广播约束

`GetGcd(numA, numB)`（`iterbatch_tiling.cpp:152-165`）是递归最大公约数。在 `IsCapable()` 中（`:207`）：

```cpp
if (broadcastNum == 1) {
    iterBatch = GetGcd(innerBatchNum, iterBatch);
}
```

**目的**：广播场景下，`iterBatch` 必须能整除 `innerBatchNum`（广播矩阵的内层 batch 数）。否则一次 IterateBatch 聚合的 batch 会跨越多个广播矩阵的 batch 边界，导致广播矩阵的索引取模错乱。取 GCD 保证 `iterBatch` 是 `innerBatchNum` 的因子。

### 6.6 GetTilingKey

`GetTilingKey()`（`iterbatch_tiling.cpp:215-244`）用 16 字段模板拼装 tiling key，IterBatch 特有字段：

- `algorithm = WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` (2)
- `subAlgorithm`：由 `enableBatchOut` 决定
  - `enableBatchOut == true` → `ITERATE_BATCH` (6)
  - `enableBatchOut == false` → `ITERATE_BATCH_NO_BATCH_OUT` (8)
- `templateCustom = MTE2_INNER_SIZE_512_BUF_NUM_2` (0)
- `isWeightNz = false`（恒）

`enableBatchOut` 判定（`:224-226`）：
```cpp
bool enableBatchOut = baseM >= singleCoreM &&        // M 无需多块切分
                      baseN >= singleCoreN &&        // N 无需多块切分
                      CeilDiv(nSize, 16) % 2 == 0;   // N 对齐 32 cube 块
```

### 6.7 TilingData 结构

IterBatch 与 ASW 共用 `WeightQuantBatchMatmulV2ASWTilingDataParams`（`arch35_tiling_data.h:87-95`）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `hasBias` | uint32 | 预留（当前不支持 bias 场景） |
| `mTailTile` | uint32 | 尾窗口 M 方向重切粒度（IterBatch 未使用，继承自 ASW） |
| `nTailTile` | uint32 | 尾窗口 N 方向重切粒度（IterBatch 未使用，继承自 ASW） |
| `reserved1` | uint32 | 对齐保留 |
| `matmulTiling` | `TCubeTiling` | Matmul 库 tiling 参数（M/N/Ka/Kb/baseM/baseN/baseK/depthA1/B1/stepK*/dbL0*/BatchNum/ALayoutInfo*/BLayoutInfo*/CLayoutInfo* 等） |
| `params` | `WeightQuantBatchMatmulV2BatchParams` | batch 维度参数（batchA/B/C 1-4、biasWithBatch） |

IterBatch 特有的 tiling 字段（在 `DoLibApiTiling` 中填充，`adaptive_sliding_window_tiling.cpp:309-353`）：

**通用字段**（与 ASW 共享，`:311-332`）：
- `M/N/Ka/Kb = mSize/nSize/kSize/kSize` —— 全量 M/N/K
- `usedCoreNum = basicTiling_.usedCoreNum` —— 按 batch 切分的核数
- `singleCoreM/N/K = M/N/K` —— 单核覆盖全量 M/N/K（与 ASW 的 baseM/baseN 不同）
- `baseM/baseN/baseK` —— 基本块尺寸（≤ 128，双重对齐）
- `depthA1/depthB1/stepKa/stepKb` —— L1 深度与 K 步进（继承自 ASW 的 `CalL1TilingDepth`/`CalStepKs`）
- `stepM = stepN = 1` —— 单核单步
- `iterateOrder = 0` —— 默认迭代序
- `dbL0A = 2, dbL0B = 2` —— **L0A/L0B 双缓冲恒开启**（`:330-331`）
- `dbL0C = basicTiling_.dbL0c` —— L0C 双缓冲（1 或 2，由 `CalL1Tiling` 决策）
- `isBias = hasBias` —— bias 开关

**IterBatch 专有字段**（`:333-351`，仅当 `iterBatch > 0` 时填充）：
- `matmulTiling.BatchNum = iterBatch` —— 单次 IterateBatch 的 batch 数
- `ALayoutInfoB/BLayoutInfoB/CLayoutInfoB = iterBatch` —— A/B/C 的 batch 维度大小
- `ALayoutInfoS = singleCoreM`，`BLayoutInfoS = singleCoreN`，`CLayoutInfoS1 = singleCoreM`，`CLayoutInfoS2 = singleCoreN`
- `ALayoutInfoD/BLayoutInfoD = singleCoreK` —— K 维度大小
- `ALayoutInfoN/BLayoutInfoN/CLayoutInfoN = 1`，`ALayoutInfoG/BLayoutInfoG/CLayoutInfoG = 1` —— 单 group

> 这些 LayoutInfo 字段描述了 A/B/C 的四维布局 `(B, S, N, G, D)`，Matmul 库据此在 IterateBatch 中正确索引多 batch 数据。

> **dbL0A/dbL0B 恒为 2**：与 ASW 一致，L0A/L0B 双缓冲在 `DoLibApiTiling` 中硬编码为 2（开启），不随形状动态调整。L0C 的双缓冲 `dbL0C` 则由 `CalL1Tiling` 根据 `baseM×baseN×INT32×2 ≤ L0C容量` 动态决策。

### 6.8 Workspace 与 PostTiling

继承自 ASW：
- `GetWorkspaceSize()`：固定 `WORKSPACE_SIZE = 16MB`。
- `PostTiling()`：校验 8 字节对齐，`memcpy_s` 拷入 raw tiling data，`SetBlockDim(usedCoreNum)` 设置核数。

---

## 7. Kernel 侧执行流程

### 7.1 IterBatch 内核类

`WeightQuantBatchMatmulV2IterBatchKernel`（`iterbatch.h:43-71`）模板参数：

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans,
          QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType,
          const MatmulConfig& mmCfg>
```

其中 `mmCfg` 为 `MM_CFG_MULTI_BATCH` 或 `MM_CFG_MULTI_BATCH_NO_BATCH_OUT`（由编译期分派决定，§8）。

成员：
- `mm_`：`MatmulImpl<aType, bType, cType, biasMatmulType, mmCfg>`（`:70`）—— Matmul 库实例
- `block_`：`WeightQuantBmmIterBatchBlock`（batch 索引块，`:64`）
- `aGlobal_/bGlobal_/cGlobal_/biasGlobal_/scaleGlobal_`：GM 张量

### 7.2 Init 初始化

`Init()`（`iterbatch.h:74-86`）：
1. AIV 早退（`if ASCEND_IS_AIV { return; }`）
2. 类型转换 tiling 指针为 `WeightQuantBatchMatmulV2ASWTilingDataParams*`
3. 获取 `blockIdx_`
4. `UpdateGlobalAddr()` 设置 GM 缓冲
5. `mm_.SetSubBlockIdx(0)` + `mm_.Init(&tiling_->matmulTiling, tPipe)`

`UpdateGlobalAddr()`（`:88-108`）：
1. `block_.Init(tiling_, blockIdx_)` —— 初始化 batch 索引块（计算 singleASize/BSize/CSize、nBatchOutNum、loopTimes 等）
2. PerTensor 场景：`scaleScalar = *((__gm__ uint64_t*)antiquantScale)` —— type-punning 读取 scale
3. PerChannel 场景：`scaleGlobal_.SetGlobalBuffer(antiquantScale)`
4. 设置 `aGlobal_/bGlobal_/cGlobal_/biasGlobal_` 的 GM 缓冲

### 7.3 Process 主流程

`Process()`（`iterbatch.h:111-132`）：

```cpp
if ASCEND_IS_AIV { return; }                          // AIV 早退
if (blockIdx_ >= usedCoreNum) { return; }             // 越界核早退

if (innerBatchNum == 0) {                             // 无广播
    offset_.batchCOffset = 0;
    CalcMmWithBatch();                                // 单次调用
} else {                                              // 有广播
    for (b1Index in iterBatch1)                       // 外层三重循环
        for (b2Index in iterBatch2)
            for (b3Index in iterBatch3)
                block_.GetBroadcastBatchOffset(b1, b2, b3);  // 计算 batchCOffset
                CalcMmWithBatch();                    // 内层 batch 聚合
}
```

> **越界核早退**（`:116-118`）：当 `blockIdx_ >= usedCoreNum` 时该核无任务，直接返回。`usedCoreNum = min(aicNum, calcBatchNum)`，当 batch 数少于核数时部分核空闲。

### 7.4 CalcMmWithBatch 核心计算

`CalcMmWithBatch()`（`iterbatch.h:135-154`）是 IterBatch 的计算核心：

```cpp
for (loopIndex = 0; loopIndex < loopTimes; loopIndex++) {
    // 1. 配置 scale
    if (antiQuantType == PER_TENSOR) {
        mm_.SetQuantScalar(block_.offset_.scaleScalar);
    } else {
        mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale]);
    }
    // 2. 计算多 batch 信息
    block_.GetMultiBatchInfo(loopIndex);    // batchIndex, batchANum, batchBNum
    // 3. 计算 GM 偏移
    block_.CalcGMOffset();                  // offsetA, offsetB, offsetC
    // 4. 配置 bias
    if (isBias) { mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]); }
    // 5. 设置 A/B 张量
    mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], aTrans);
    mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], bTrans);
    // 6. 设置 batch 数并执行
    mm_.SetBatchNum(batchANum, batchBNum);
    mm_.IterateBatch(cGlobal_[block_.offset_.offsetC], false, 0, false,
                     singleASize, singleBSize);
}
```

**`mm_.IterateBatch()` 参数**（`:151-152`）：
- `cGlobal_[offsetC]` —— 输出 C 的 GM 起始地址
- `false` —— 不同步等待（异步发起）
- `0` —— 起始 batch 索引
- `false` —— 不使用 tiling 中的偏移
- `singleASize` —— A 的单 batch 步进（元素数）
- `singleBSize` —— B 的单 batch 步进（元素数）

Matmul 库内部根据 `BatchNum`（= `iterBatch`）、`batchANum`、`batchBNum`、`singleASize`、`singleBSize` 自动在 GM 中按 batch 步进，连续完成多个 batch 的 MMAD + FixPipe 反量化输出。

> **无核间同步**：与 ASW 类似，`CalcMmWithBatch` 内不含 `SyncAll`——每个核独立遍历自己的 batch 范围，输出区域不重叠（由 `batchIndex` 保证）。

---

## 8. 编译期特化

Kernel 主入口 `weight_quant_batch_matmul_v2.cpp:452-476` 用 `if constexpr` 链为 IterBatch 路径的 **4 种字段组合** 各自实例化一个模板特化。组合维度：

| 特化 | `SUB_ALGORITHM` | `ANTIQUANT_TYPE` | MatmulConfig |
|---|---|---|---|
| 1 | `ITERATE_BATCH` (6) | `PER_TENSOR` (1) | `MM_CFG_MULTI_BATCH` |
| 2 | `ITERATE_BATCH` (6) | `PER_CHANNEL` (2) | `MM_CFG_MULTI_BATCH` |
| 3 | `NO_BATCH_OUT` (8) | `PER_TENSOR` (1) | `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` |
| 4 | `NO_BATCH_OUT` (8) | `PER_CHANNEL` (2) | `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` |

每个特化调用宏 `INVOKE_WEIGHT_QUANT_BMM_ITERBATCH_IMPL`（`:128-136`），从 tiling 数据反序列化 `WeightQuantBatchMatmulV2ASWTilingDataParams` 并实例化 `WeightQuantBatchMatmulV2IterBatchKernel`。

> **特化数量少的原因**：IterBatch 的 `HAS_ANTIQUANT_OFFSET` 恒为 0（FixPipe 限制），`IS_WEIGHT_NZ` 恒为 0，`QUANT_TYPE` 恒为 `PER_TENSOR`，`HAS_BIAS`/`TRANS_A`/`TRANS_B` 在 tiling key 层面支持但编译期通过模板参数 `__VA_ARGS__` 透传（`static_cast<bool>(TRANS_A)` 等），由 `if constexpr` 链的宽松条件（仅匹配 `SOC_VERSION_TYPE` + `SUB_ALGORITHM` + `ANTIQUANT_TYPE`）统一覆盖所有 `TRANS_A`/`TRANS_B`/`HAS_BIAS` 组合。

> 详见 [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)。

---

## 9. 端到端执行示例

### 9.1 无广播场景

**形状**：`batch=16, M=64, N=64, K=128`，`batchA=batchB=16`（即 `batchX0=16, batchX1=batchX2=batchX3=1`），INT8 weight，PerChannel scale，`aicNum=10`，`l1Size=512KB`。

> **形状选择依据**：IterBatch 要求 L1 能容纳 ≥ 2 个 batch 的 A+B 数据（`iterBatch > 1`）。单 batch A+B 体积 = `align(M×K, aDtype) + align(K×N, bDtype)`。M/N/K 过大时单 batch 体积膨胀，`iterBatch` 退化为 1，路径不可用。本例选取小 M/N/K 使 `iterBatch` 充裕。

**Step 1: IsCapable**
- `transA=false` 但 `batchWeight=16≠1` → 通过检查 1（`!transA && batchWeight==1` 不成立）
- `batchX=16, batchWeight=16`，非双单 batch → 通过检查 2
- `batchX3 == batchWeight3`，`batchX2 == batchWeight2`，`batchX1 == batchWeight1` → `broadcastNum=0`，无广播 → 通过检查 3/4
- `CalcIterBatch()`：
  - `singleCoreBiasSize = 0`（无 bias），`singleCoreScaleSize = baseN × sizeof(FP16) = 64×2 = 128B`（PerChannel）
  - `leftL1Size_ = 512KB - 128B ≈ 512KB`
  - `alignM=64, alignN=64, alignK=128`（均已对齐）
  - 单 batch A+B = `64×128×2 + 64×128×1 = 16KB + 8KB = 24KB`
  - `iterBatch = 512K / 24K ≈ 21`
  - `perCoreBatch = CeilDiv(16, 10) = 2`
  - `iterBatch = clamp(21, 1, 2) = 2` → 通过检查 5

**Step 2: Tiling**
- `calcBatch = batchC = 16`
- `usedCoreNum = min(10, 16) = 10`
- `singleCoreM=64, singleCoreN=64, singleCoreK=128`
- `baseM=64, baseN=64, baseK=128`（均 ≤ 128，对齐后不变）
- `dbL0c = (64×64×4×2 = 32KB ≤ 256KB) && CheckAntiQuantScale(64, 2) → 2`（L0C 双缓冲开启）
- `iterBatch=2` → `BatchNum=2`
- `enableBatchOut`：`baseM(64)>=singleCoreM(64)` ✓，`baseN(64)>=singleCoreN(64)` ✓，`CeilDiv(64,16)=4`，`4%2==0` ✓ → `ITERATE_BATCH` (6)

**Step 3: Kernel Init**
- `singleASize=64×128=8192`，`singleBSize=64×128=8192`，`singleCSize=64×64=4096`
- `mainLoopPerCoreBatchNum=2`，`useCoreNum=10`
- `loopTimes=CeilDiv(16, 2×10)=1`（一轮搞定）
- `lastLoopAllBatchNum=16%20=16`（非 0 → 16），`lastLoopPreCoreBatchNum=16/10=1`，`lastLoopBlockNum=16%10=6`
- `innerBatchNum=0`（无广播）

**Step 4: Process（单轮）**
- `innerBatchNum==0` → `batchCOffset=0`，直接 `CalcMmWithBatch()`
- `loopIndex=0`（唯一一轮，非满轮，进入尾轮分支）
- 核 0~5（`blockIdx < lastLoopBlockNum=6`）：`batchIndex = 0×20 + blockIdx×2`，`batchNum=2`
  - 核 0：`batchIndex=0`，处理 batch 0~1
  - 核 5：`batchIndex=10`，处理 batch 10~11
- 核 6~9（`blockIdx >= 6`）：`batchIndex = 0×20 + 6×2 + (blockIdx-6)×1`
  - 核 6：`batchIndex=12`，处理 batch 12
  - 核 9：`batchIndex=15`，处理 batch 15

每个核执行 `mm_.IterateBatch()`，一次处理 2 个（核 0~5）或 1 个（核 6~9）batch 的 64×64×128 矩阵乘 + FixPipe 反量化。

### 9.2 有广播场景

**形状**：`batchA=(2,1,4,8), batchB=(2,3,4,8)`，即 `batchA1=2, batchA2=1, batchA3=4, batchA4=8`，`batchB1=2, batchB2=3, batchB3=4, batchB4=8`。

**batch 分解**：
- `batchC1=2, batchC2=3, batchC3=4, batchC4=8`（C 取 A/B 各维最大值）
- `batchA = 2×1×4×8 = 64`，`batchB = 2×3×4×8 = 192`，`batchC = 2×3×4×8 = 192`

**广播轴检测**（`UpdateBatchInfo`，从内层 batch4 向外）：
- `batchA4(8) == batchB4(8)` → 不广播
- `batchA3(4) == batchB3(4)` → 不广播
- `batchA2(1) != batchB2(3)` → **batch2 需广播**，`batchA2=1` → `A_NEED_BROADCAST`

**内外层分离**（batch2 广播）：
- `iterBatch3 = 1`，`iterBatch2 = 1`，`iterBatch1 = batchC1 = 2`
- `innerBatchNum = batchC4 × batchC3 = 8 × 4 = 32`（A 的内层 batch 数）
- `calcBatchNum = batchC4 × batchC3 × batchC2 = 8 × 4 × 3 = 96`
- `broadcastFlag = A_NEED_BROADCAST`

**外层循环**：`iterBatch1=2, iterBatch2=1, iterBatch3=1` → 仅 `b1Index` 在 `[0, 2)` 循环，`b2Index=b3Index=0`。

- `b1Index=0`：`batchCOffset = b1Index = 0`（batch2 广播，公式 `offset = b1Index`）
- `b1Index=1`：`batchCOffset = 1`

**内层 CalcMmWithBatch**（`calcBatchNum=96`，假设 `iterBatch=4, useCoreNum=10`）：
- `loopTimes = CeilDiv(96, 4×10) = 3`
- 第 0 轮（满轮）：每核 4 个 batch，10 核共 40 个
  - 核 0：`batchIndex=0`，`batchNum=4`
  - `GetBatchInfo(4)`：A 广播，`batchIndex=0 < innerBatchNum-1=31` → `batchANum=4, batchBNum=4, batchAIndex=0, batchBIndex=0`
  - `CalcGMOffset`：`offsetA = 0×singleASize + 0×32×singleASize = 0`，`offsetB = 0×singleBSize + 0×96×singleBSize = 0`，`offsetC = 0×singleCSize + 0×96×singleCSize = 0`
- 第 1 轮：核 0 `batchIndex=40`
  - `GetBatchInfo(4)`：`batchIndex=40 >= 31` → A 广播生效，`batchANum=min(32,4)=4, batchBNum=4, batchAIndex=40%32=8, batchBIndex=40`
  - `CalcGMOffset`：`offsetA = 8×singleASize + 0×32×singleASize = 8×singleASize`（A 复用第 8 个 batch），`offsetB = 40×singleBSize`，`offsetC = 40×singleCSize`

> **广播效果**：A 的 `batchAIndex` 在 `[0, 32)` 内循环（`% innerBatchNum`），而 B 的 `batchBIndex` 在 `[0, 96)` 内单调递增。A 的 32 个 batch 数据被 96 次计算复用（每个 A batch 对应 3 个 B batch，因 `batchC2/batchA2 = 3/1 = 3`）。

---

## 10. 关键源码索引

### 10.1 Kernel 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` | IterBatch 内核类 `WeightQuantBatchMatmulV2IterBatchKernel` | `:43-71` |
| 同上 | `Init` / `UpdateGlobalAddr`（AIV 早退、tiling 转型、GM 绑定） | `:74-108` |
| 同上 | `Process`（无广播单调用 / 有广播三重循环） | `:111-132` |
| 同上 | `CalcMmWithBatch`（scale 配置 + IterateBatch 调用） | `:135-154` |
| 同上 | `scaleScalar` uint64 type-punning | `:96` |
| 同上 | MatmulConfig `mmCfg` 模板参数 | `:31` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h` | `WeightQuantBmmIterBatchBlock` batch 索引块 | `:68-88` |
| 同上 | `L0C_SIZE_256K` / `NO_NEED_BROADCAST` / `A/B_NEED_BROADCAST` 常量 | `:28-31` |
| 同上 | `IterBatchTilingParam` 结构体（17 字段） | `:33-56` |
| 同上 | `IterBatchOffsetParam` 结构体（7 字段） | `:58-66` |
| 同上 | `Init`（singleSize/nBatchOutNum/loopTimes/lastLoop 计算） | `:90-121` |
| 同上 | `UpdateBatchInfo`（四维 batch 广播轴检测） | `:123-164` |
| 同上 | `GetBatchInfo`（batchANum/BNum/Index 广播索引计算） | `:166-191` |
| 同上 | `GetMultiBatchInfo`（loopIndex → batchIndex 映射，满轮/尾轮） | `:193-211` |
| 同上 | `GetBroadcastBatchOffset`（外层 batchCOffset 计算） | `:213-229` |
| 同上 | `CalcGMOffset`（A/B/C GM 偏移，广播不对称步进） | `:231-254` |

### 10.2 Host 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.h` | `WeightQuantBatchMatmulV2IterbatchTiling` 继承 ASW | `:23` |
| 同上 | `DoOpTiling`/`IsCapable`/`GetTilingKey`/`GetBroadCastInfo`/`CalL1Tiling`/`CalcIterBatch`/`GetGcd` | `:31-39` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | `DoOpTiling` 三步流程 | `:36-45` |
| 同上 | `CalL1Tiling`（核数按 batch 切分、baseM/N/K 对齐、dbL0c） | `:47-94` |
| 同上 | `CalcIterBatch`（L1 容量 → iterBatch） | `:96-122` |
| 同上 | `GetBroadCastInfo`（外层→内层广播检测） | `:124-150` |
| 同上 | `GetGcd`（递归最大公约数） | `:152-165` |
| 同上 | `IsCapable`（五道检查 + iterBatch 约束） | `:167-213` |
| 同上 | `GetTilingKey`（ITERATE_BATCH / NO_BATCH_OUT 分支） | `:215-244` |
| 同上 | `REGISTER_TILING_TEMPLATE`（注册，优先级 9） | `:245` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` | `SetBatchParams`（batch 4D 参数写入，继承） | `:289-307` |
| 同上 | `DoLibApiTiling`（TCubeTiling + BatchNum + LayoutInfo 填充） | `:309-353` |
| 同上 | `CalL1TilingDepth` / `CalStepKs` / `CheckAntiQuantScale`（继承） | `:234-280` |

### 10.3 Tiling 数据与约束

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `WeightQuantBatchMatmulV2ASWTilingDataParams`（与 ASW 共用） | `:86-95` |
| 同上 | `WeightQuantBatchMatmulV2BatchParams`（batch A/B/C 1-4） | `:66-84` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | FixPipe 路径 Tiling Key 约束（ASW + IterBatch + NO_BATCH_OUT） | `:588-607` |
| 同上 | `WQBMMV2_SUB_ALGO_ITERATE_BATCH` (6) / `NO_BATCH_OUT` (8) | `:98` / `:100` |

### 10.4 编译期分派

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | `MM_CFG_MULTI_BATCH` / `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` 配置 | `:66-71` |
| 同上 | `INVOKE_WEIGHT_QUANT_BMM_ITERBATCH_IMPL` 宏 | `:128-136` |
| 同上 | 4 种 IterBatch 特化 `if constexpr` 链 | `:452-476` |

---

## 11. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `L0C_SIZE_256K` | 256KB | `iterbatch_block.h:28` | L0C 容量（约束 nBatchOutNum） |
| `NO_NEED_BROADCAST` | 0 | `iterbatch_block.h:29` | 无广播标志 |
| `A_NEED_BROADCAST` | 1 | `iterbatch_block.h:30` | A 矩阵广播标志 |
| `B_NEED_BROADCAST` | 2 | `iterbatch_block.h:31` | B 矩阵广播标志 |
| `CUBE_BLOCK` | 16 | iterbatch tiling cpp `:25` | L0 立方体对齐块 |
| `L1_ALIGN_SIZE` | 32 | iterbatch tiling cpp `:26` | L1 对齐字节数 |
| `CUBE_REDUCE_BLOCK` | 32 | iterbatch tiling cpp `:27` | K 方向 reduce 对齐 |
| `BASIC_BLOCK_SIZE_128` | 128 | iterbatch tiling cpp `:28` | baseM/N 上限 |
| `DB_SIZE` | 2 | iterbatch tiling cpp `:29` | 双缓冲倍数 |
| `DATA_SIZE_L0C` | 4 | iterbatch tiling cpp `:30` | L0C 元素大小（INT32） |
| `ITERBATCH_PRIORITY` | 9 | iterbatch tiling cpp `:31` | IterBatch tiling 模板注册优先级（低于 ASW 的 10） |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH` | 6 | `arch35_tiling_key.h:98` | 多批量迭代子算法（BatchOut 开启） |
| `WQBMMV2_SUB_ALGO_ITERATE_BATCH_NO_BATCH_OUT` | 8 | `arch35_tiling_key.h:100` | 多批量迭代子算法（BatchOut 关闭） |
| `MM_CFG_MULTI_BATCH` | — | `weight_quant_batch_matmul_v2.cpp:68` | BatchOut=MULTI_BATCH 的 MatmulConfig |
| `MM_CFG_MULTI_BATCH_NO_BATCH_OUT` | — | `weight_quant_batch_matmul_v2.cpp:71` | BatchOut=SINGLE_BATCH 的 MatmulConfig |

---

## 12. IterBatch 与 ASW 对照总结

| 维度 | ASW | IterBatch |
|---|---|---|
| `SUB_ALGORITHM` | `ASW` (4) | `ITERATE_BATCH` (6) / `NO_BATCH_OUT` (8) |
| 适用场景 | `batchC == 1` | `batchC > 1` |
| 注册优先级 | 10 | 9 |
| Host tiling 继承 | 基类 | 继承 ASW |
| 反量化算法 | FixPipe 硬件 | FixPipe 硬件 |
| AIV 参与 | 否 | 否 |
| 任务划分维度 | M×N 基本块网格 | batch 维度 |
| 核数计算 | `min(aicNum, totalBlockCnt)` | `min(aicNum, calcBatchNum)` |
| singleCore M/N | `baseM`/`baseN`（基本块） | `M`/`N`（全量） |
| MMAD 调用 | `mm_.Iterate()`（单基本块） | `mm_.IterateBatch()`（多 batch 聚合） |
| 核心优化 | 滑窗 + zig-zag 提升 L2 命中 | 多 batch 聚合摊薄调度开销 |
| 尾块处理 | 尾窗口重切分（mTailTile×nTailTile） | 尾轮 batch 不均（lastLoopBlockNum） |
| batch 广播 | `ComputeBmmOptiLoop` 外循环 | 四维分解 + 内外层分离 |
| MatmulConfig | `MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG` | `MM_CFG_MULTI_BATCH` / `NO_BATCH_OUT` |
| TilingData | `WeightQuantBatchMatmulV2ASWTilingDataParams` | 同左（共用） |
| `mTailTile`/`nTailTile` | 使用（尾窗口重切） | 未使用（继承字段） |
| `BatchNum` | 0（未用） | `iterBatch`（聚合 batch 数） |

---

## 13. 性能特征与设计权衡

### 13.1 IterBatch 的核心收益

IterBatch 的设计目标是**摊薄多 batch 场景下的单 batch 调度开销**。具体收益来自三个层面：

| 收益来源 | 机制 | 量化效果 |
|---|---|---|
| **MMAD 调用次数减少** | `IterateBatch` 一次聚合 `iterBatch` 个 batch | MMAD 发起次数 ÷ `iterBatch` |
| **FixPipe 写回批量化** | `MULTI_BATCH` 模式下 L0C 容纳多 batch 结果，批量写回 GM | 减少 FixPipe→GM 写回次数 |
| **MTE2/L1 预取复用** | `BATCH_LESS_THAN_L1` 模式下所有 batch 的 A/B 驻留 L1 | K 方向迭代时 A/B 数据可复用 |

> **调度开销的来源**：每次 `mm_.Iterate()` 调用涉及 `SetTensorA`/`SetTensorB`/`SetQuantScalar`/`SetBias` 等寄存器配置 + MMAD 发起 + FixPipe 等待。在 batch 数多、单 batch 计算量小的场景（如 `M×N×K` 较小），调度开销占比显著。IterBatch 通过聚合将配置开销摊薄到 `iterBatch` 个 batch 上。

### 13.2 `iterBatch` 的权衡

`iterBatch` 是 IterBatch 的核心调参旋钮，其取值受三重约束：

```
iterBatch 的取值范围:
  下界: 2                   ← IsCapable 要求 iterBatch > 1
  上界: perCoreBatch         ← 不超过每核理论 batch 数 (CeilDiv(batchY, aicNum))
  广播约束: GCD(innerBatchNum, iterBatch)  ← 广播场景须整除内轴
```

**`iterBatch` 过大**（接近 `perCoreBatch`）：
- ✅ 单次聚合的 batch 多，调度开销摊薄充分
- ❌ L1 占用大（`iterBatch × singleBatchSize`），挤压 `depthA1`/`depthB1`（K 方向迭代深度），可能导致 K 方向步进增多
- ❌ L0C 可能不足以容纳多 batch 输出（`nBatchOutNum < iterBatch`），退化为多次 L0C 写回

**`iterBatch` 过小**（接近 2）：
- ✅ L1 占用小，`depthA1`/`depthB1` 充裕，K 方向迭代少
- ❌ 调度开销摊薄不足，退化为接近逐 batch 迭代

> **当前策略**：`CalcIterBatch` 先按 L1 剩余空间计算最大可容纳 batch 数，再用 `perCoreBatch` 封顶。这是一种**偏向大 `iterBatch`** 的策略——优先摊薄调度开销，K 方向深度由 `CalL1TilingDepth` 在剩余空间内自适应求解。

### 13.3 `MULTI_BATCH` vs `SINGLE_BATCH`（BatchOut 决策）

`enableBatchOut` 决定使用 `ITERATE_BATCH`（6）还是 `NO_BATCH_OUT`（8）子算法：

| 模式 | `BatchOutMode` | L0C 利用 | 适用条件 | 优势 |
|---|---|---|---|---|
| `MULTI_BATCH` | `MULTI_BATCH` | L0C 同时容纳 `nBatchOutNum` 个 batch 结果 | M/N ≤ 128 且 N 对齐 32 cube 块 | FixPipe 批量写回，减少 GM 写次数 |
| `SINGLE_BATCH` | `SINGLE_BATCH` | L0C 每次只容纳 1 个 batch 结果 | M/N > 128 或 N 未对齐 | 适应大 M/N 场景，不受 L0C 容量限制 |

> **决策依据**：`enableBatchOut` 要求 `baseM >= singleCoreM`（即 M ≤ 128）且 `baseN >= singleCoreN`（即 N ≤ 128）。此时 `baseM × baseN × sizeof(int32) ≤ 128×128×4 = 64KB`，L0C（256KB）可容纳 `nBatchOutNum ≥ 2` 个 batch 结果。当 M/N 超过 128 时，单 batch L0C 占用已超 64KB，多 batch 并驻不划算，退化为 `SINGLE_BATCH`。

> **N 对齐 32 cube 块的原因**：`CeilDiv(N, 16) % 2 == 0` 即 N 向上取整到 32 的倍数。这是 `MULTI_BATCH` 模式下 FixPipe 写回的对齐要求——L0C 中的结果按 16×16 cube 块组织，多 batch 写回时需 2 个 cube 块对齐。

### 13.4 与其他路径的适用边界

IterBatch 并非多 batch 场景的唯一选择。当 IterBatch 的 `IsCapable()` 返回 `false` 时，框架会继续尝试更低优先级的路径：

| 不满足条件 | 退化为 | 原因 |
|---|---|---|
| `iterBatch <= 1`（L1 装不下 2 个 batch） | 其他 FixPipe / 矢量核路径 | 聚合无收益 |
| `broadcastNum > 1`（多轴广播） | 矢量核反量化路径 | 内外层分离无法处理多轴 |
| `isBroadcastA && isBroadcastB`（双向广播） | 矢量核反量化路径 | 两侧均需取模，语义复杂 |
| `!transA && batchWeight == 1` | ASW 或其他路径 | batchA 可与 M 共轴，无需 IterBatch |

> **batchA 与 M 共轴**：当 `transA == false`（A 非转置，行主存 `[M, K]`）且 `batchWeight == 1`（B 无 batch）时，A 的 batch 维度可视为 M 的扩展——`(batch, M, K)` 等效于 `(batch*M, K)`。此时普通矩阵乘路径（如 ASW 的 `ComputeBmmOptiLoop`）即可处理，无需 IterBatch 的多 batch 聚合。

### 13.5 无核间同步的设计

IterBatch 的 `CalcMmWithBatch` 中**不含 `SyncAll` / `CrossCoreSetFlag`**（与 ASW 一致）。每个核独立遍历自己的 batch 范围，输出区域不重叠（由 `batchIndex` 的核间分配保证）：

- 核间 batch 不重叠：`GetMultiBatchInfo` 通过 `loopIndex × mainLoopPerCoreBatchNum × useCoreNum + blockIdx × ...` 保证各核处理的 batch 区间互斥
- 无需 reduce：FixPipe 直接写回各自 batch 的 GM 区域，不存在累加合并
- AIV 不参与：纯 AIC 路径，无跨核同步需求

> 这使得 IterBatch 的核间扩展性良好——核数增加仅减少每核 batch 数，不引入同步开销。

---

## 14. 相关文档

- [arch35 总览介绍](arch35_overview.md)——算子公式、反量化原理、硬件层级、五条 Tiling 路径总览。
- [arch35 自适应滑窗（ASW）详细介绍](arch35_adaptive_sliding_window.md)——IterBatch 的兄弟路径（单 batch FixPipe），滑窗 + zig-zag 缓存优化。
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)——两条反量化算法、FixPipe 配置、`SetQuantScalar`/`SetQuantVector`。
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)——FixPipe 管道、L0C→GM 输出、硬件反量化原理。
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)——L0 驱动、dbL0A/B/C、stepK、L0C 容量约束。
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)——L1 缓冲布局、depthA1/B1、`BATCH_LESS_THAN_L1` 模式。
- [arch35 Tiling 详细介绍](arch35_tiling.md)——五条 Tiling 路径、TilingData/TilingKey、Host 求解。
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)——Tiling Key 字段布局、编译期特化表、`if constexpr` 链。
- [arch35 立方体核（Cube Core / AIC）详细介绍](arch35_cube_core.md)——AIC 硬件、MMAD、FixPipe 管道。
