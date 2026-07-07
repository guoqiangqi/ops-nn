# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（多 Batch 广播机制）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上 **多 Batch 广播（Multi-Batch Broadcast）** 机制的专题介绍。
>
> 当左矩阵 $x$ 与右矩阵 $weight$ 的 batch 维度不一致（`batchA != batchB`）时，需对 batch=1 的矩阵做**广播**——使其在 GM 中只存一份，却被多份计算引用。arch35 的 IterBatch 路径通过 **四维 batch 分解 + 内外层循环分离 + 索引取模** 三项技术，在 `mm_.IterateBatch()` 多 batch 聚合的框架下正确实现广播语义，同时不破坏「一次 MMAD 连续处理多个 batch」的聚合收益。
>
> 本文档聚焦广播机制本身，对 IterBatch 路径的整体结构（tiling、数据流、编译期分派等）仅做必要引用，完整内容见 [arch35 IterBatch 详细介绍](arch35_iterbatch.md)。
>
> 相关源码位置：
> - Kernel 侧广播核心：`op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h`（`UpdateBatchInfo` / `GetBatchInfo` / `GetBroadcastBatchOffset` / `CalcGMOffset`）
> - Kernel 侧调用方：`op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h`（`Process` / `CalcMmWithBatch`）
> - Host 侧广播检测：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp`（`GetBroadCastInfo` / `IsCapable` / `GetGcd`）
> - batch 维度解析：`op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.cpp`（`GetBatchInfo` / `InferOutBatchSize`）
> - batch 参数下发：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp`（`SetBatchParams`）
> - Tiling 数据结构：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`（`WeightQuantBatchMatmulV2BatchParams`）

---

## 1. 为什么需要多 Batch 广播

### 1.1 广播的语义来源

`WeightQuantBatchMatmulV2` 的输入 $x$（shape `[..., M, K]`）与 $weight$（shape `[..., K, N]`）允许 batch 维度不同，遵循 **NumPy 风格的广播规则**：输出 $y$ 的每个 batch 维度取 A/B 对应维度的最大值，batch=1 的矩阵在该维度上被「复制」。

$$
\text{batchC}_i = \max(\text{batchA}_i,\ \text{batchB}_i)
$$

这在语义上等价于把 batch=1 的矩阵沿该维度**重复**到与另一矩阵相同的大小后再做逐 batch 的矩阵乘。`InferOutBatchSize()`（`weight_quant_batch_matmul_v2_tiling.cpp:105-120`）正是按 `std::max(shortDim, longDim)` 逐维相乘得到 `batchY`。

### 1.2 广播带来的挑战

| 挑战 | 说明 |
|---|---|
| **物理存储只有一份** | 广播矩阵在 GM 中只存 `innerBatchNum` 份（非广播矩阵的完整 `calcBatchNum` 份），计算时却要被引用 `calcBatchNum` 次。索引必须**回绕**，不能线性递增。 |
| **与多 batch 聚合冲突** | `mm_.IterateBatch()` 期望从 `batchAIndex` 起连续步进 `batchANum` 个 batch。若聚合范围跨越广播矩阵的存储边界，会读到下一份数据而非回绕复用。 |
| **多 batch 轴组合复杂** | batch 最多 4 维，广播可发生在任意一维。需在不破坏「单轴广播」约束的前提下，正确处理 4D 组合下的索引映射。 |
| **核间切分需对齐** | 多核按 batch 切分时，每个核的 batch 起止边界不能割裂广播矩阵的「复用周期」，否则聚合会越界。 |

### 1.3 设计目标

arch35 IterBatch 路径的广播机制要同时满足：

1. **正确性**：广播矩阵的数据被正确复用，GM 偏移不越界、不错位。
2. **聚合性**：仍能利用 `IterateBatch` 把多个 batch 打包为一次 MMAD，不退化为逐 batch 调度。
3. **核间并行**：多核可在 batch 维度并行切分，且切分边界与广播复用周期对齐。

---

## 2. 四维 batch 分解

### 2.1 维度编号与存储顺序

batch 维度被统一分解为四维 `(batch1, batch2, batch3, batch4)`，其中 **batch1 最外层（最慢变），batch4 最内层（最快变）**。该编号与张量实际维度的对应关系由 `GetBatchInfo()`（`weight_quant_batch_matmul_v2_tiling.cpp:137-165`）建立：

```
张量实际维度（以 A 为例，numDimA 为维数）:
  ..., batchX0, batchX1, batchX2, batchX3, [M/K 维]

分解映射（从张量末尾向前取）:
  batchX3 ← GetDim(numDimA - 3)   // 最内层 batch（紧邻 K/M）
  batchX2 ← GetDim(numDimA - 4)
  batchX1 ← GetDim(numDimA - 5)
  batchX0 ← GetDim(numDimA - 6)   // 最外层 batch
```

对应的索引常量（`weight_quant_batch_matmul_v2_tiling.cpp:43-47`）：

| 常量 | 值 | 含义 |
|---|---|---|
| `IDX_K_LOW` | 2 | 倒数第 2 维（K/M 之一） |
| `IDX_K_HIGH` | 3 | 倒数第 3 维 |
| `IDX_N_LOW` | 4 | 倒数第 4 维 |
| `IDX_N_HIGH` | 5 | 倒数第 5 维 |
| `IDX_B_LOW` | 6 | 倒数第 6 维 |

> **维度不足时补 1**：当张量维数不足以提供某个 batch 维度时，该维度补 1（`numDimA > IDX_x ? ... : 1UL`）。因此任意 batch 维度缺失都表现为 `batch = 1`，与广播语义天然兼容。

### 2.2 Host → Kernel 的命名映射

Host 侧 `matmulInfo` 使用 `batchX0~3` / `batchWeight0~3` / `batchY0~3` 命名，通过 `SetBatchParams()`（`adaptive_sliding_window_tiling.cpp:289-307`）写入 tiling data 的 `WeightQuantBatchMatmulV2BatchParams`，重命名为 `batchA1~4` / `batchB1~4` / `batchC1~4`：

| Host (`matmulInfo`) | TilingData (`params`) | 含义 |
|---|---|---|
| `batchX0` | `batchA1` | A 最外层 batch |
| `batchX1` | `batchA2` | A 次外层 batch |
| `batchX2` | `batchA3` | A 次内层 batch |
| `batchX3` | `batchA4` | A 最内层 batch |
| `batchWeight0` | `batchB1` | B 最外层 batch |
| `batchWeight1` | `batchB2` | B 次外层 batch |
| `batchWeight2` | `batchB3` | B 次内层 batch |
| `batchWeight3` | `batchB4` | B 最内层 batch |
| `batchY0` | `batchC1` | C 最外层 batch |
| `batchY1` | `batchC2` | C 次外层 batch |
| `batchY2` | `batchC3` | C 次内层 batch |
| `batchY3` | `batchC4` | C 最内层 batch |

> **总 batch**：`batchA = batchA1 × batchA2 × batchA3 × batchA4`，B/C 同理。广播时 `batchA != batchB`，但 `batchC = max(batchA, batchB)`（逐维取最大）。

### 2.3 TilingData 结构

`WeightQuantBatchMatmulV2BatchParams`（`arch35_tiling_data.h:66-84`）以 `#pragma pack(push, 8)` 紧凑存储 15 个 `uint64_t` 字段：

```cpp
struct WeightQuantBatchMatmulV2BatchParams {
    uint64_t batchA, batchB, batchC;       // 总 batch（A/B/C）
    uint64_t batchA1, batchA2, batchA3, batchA4;  // A 四维分解
    uint64_t batchB1, batchB2, batchB3, batchB4;  // B 四维分解
    uint64_t batchC1, batchC2, batchC3, batchC4;  // C 四维分解
    uint64_t biasWithBatch;                // bias 是否含 batch 维
};
```

Kernel 侧通过 `tilingData_->params.batchA1` 等字段读取这些值（`iterbatch_block.h` 全程使用 `tilingData_->params.batchXx`）。

---

## 3. 广播轴检测

### 3.1 三种广播标志

`iterbatch_block.h:29-31` 定义三个常量标识广播状态：

| 标志 | 值 | 含义 |
|---|---|---|
| `NO_NEED_BROADCAST` | 0 | 无需广播（`batchA == batchB`，或某一方整体为 1） |
| `A_NEED_BROADCAST` | 1 | A 矩阵需广播（A 在某 batch 轴为 1） |
| `B_NEED_BROADCAST` | 2 | B 矩阵需广播（B 在某 batch 轴为 1） |

### 3.2 Kernel 侧：`UpdateBatchInfo`（最内层优先，else-if 链）

`UpdateBatchInfo()`（`iterbatch_block.h:123-164`）从**最内层（batch4）向外层（batch1）**逐轴检测 A/B 差异，使用 `else if` 链——**找到最内层的广播轴即停止**，将其作为内层（`calcBatchNum`），其外层各轴作为外层循环（`iterBatch1/2/3`）。

```cpp
if (batchA == 1 || batchB == 1 || batchA == batchB) {
    // 无需广播
    innerBatchNum = 0;  calcBatchNum = batchC;  broadcastFlag = NO_NEED_BROADCAST;
} else if (batchA4 != batchB4) {
    // batch4 广播
    iterBatch3 = batchC3;  iterBatch2 = batchC2;  iterBatch1 = batchC1;
    innerBatchNum = 1;     calcBatchNum = batchC4;
    broadcastFlag = (batchA4 == 1) ? A_NEED_BROADCAST : B_NEED_BROADCAST;
} else if (batchA3 != batchB3) {
    // batch3 广播
    iterBatch3 = 1;        iterBatch2 = batchC2;  iterBatch1 = batchC1;
    innerBatchNum = batchC4;  calcBatchNum = batchC4 * batchC3;
    broadcastFlag = (batchA3 == 1) ? A_NEED_BROADCAST : B_NEED_BROADCAST;
} else if (batchA2 != batchB2) {
    // batch2 广播
    iterBatch3 = 1;  iterBatch2 = 1;  iterBatch1 = batchC1;
    innerBatchNum = batchC4 * batchC3;  calcBatchNum = batchC4 * batchC3 * batchC2;
    broadcastFlag = (batchA2 == 1) ? A_NEED_BROADCAST : B_NEED_BROADCAST;
} else {
    // batch1 广播
    iterBatch3 = 1;  iterBatch2 = 1;  iterBatch1 = 1;
    innerBatchNum = batchC4 * batchC3 * batchC2;  calcBatchNum = batchC;
    broadcastFlag = (batchA1 == 1) ? A_NEED_BROADCAST : B_NEED_BROADCAST;
}
```

### 3.3 广播轴与内外层参数对照表

| 广播轴 | `iterBatch3` | `iterBatch2` | `iterBatch1` | `innerBatchNum` | `calcBatchNum` |
|---|---|---|---|---|---|
| 无 | — | — | — | 0 | `batchC` |
| batch4 | `batchC3` | `batchC2` | `batchC1` | 1 | `batchC4` |
| batch3 | 1 | `batchC2` | `batchC1` | `batchC4` | `batchC4 × batchC3` |
| batch2 | 1 | 1 | `batchC1` | `batchC4 × batchC3` | `batchC4 × batchC3 × batchC2` |
| batch1 | 1 | 1 | 1 | `batchC4 × batchC3 × batchC2` | `batchC` |

### 3.4 关键概念解读

- **`innerBatchNum`（广播矩阵内层 batch 数）**：广播矩阵在「广播轴及更内层」的有效 batch 数。广播轴上广播矩阵为 1，但其更内层各轴仍取 `batchC` 值（因更内层 A/B 相等，否则会被更早的 `else if` 截获）。例如 batch2 广播时，`innerBatchNum = batchC4 × batchC3`（batch4、batch3 两内层轴）。

- **`calcBatchNum`（内层计算总量）**：内层需实际计算的 batch 总数 = 广播轴的 `batchC` 值 × 更内层各 `batchC` 乘积。这是**非广播矩阵**在内层的 batch 总数，也是**输出 C** 在内层的 batch 总数。

- **`iterBatch1/2/3`（外层循环范围）**：广播轴之外的各 C batch 维度。外层循环遍历这些维度，每步对应非广播矩阵的一个「外层 batch 块」。

- **复用比**：非广播矩阵内层有 `calcBatchNum` 个 batch，广播矩阵只有 `innerBatchNum` 个，故每个广播矩阵 batch 被复用 `calcBatchNum / innerBatchNum` 次。

> **为何从最内层找广播轴？** 从内向外检测，找到的第一个差异轴作为广播轴。这样**内层**（`calcBatchNum`）包含广播轴及全部更内层轴——这些更内层轴 A/B 相等，可安全地用 `IterateBatch` 连续聚合；**外层**（`iterBatch1/2/3`）只含更外层轴，通过 `batchCOffset` 步进非广播矩阵的存储。内外分离使得「连续聚合」与「广播回绕」互不干扰。

### 3.4.1 `iterBatchX` 值作为广播轴标记

`UpdateBatchInfo` 设置的 `iterBatch1/2/3` 值有一重要性质：**广播轴及更内层轴的 `iterBatchX = 1`，广播轴之外的轴 `iterBatchX = batchCX`**。这是因为外层循环只遍历广播轴之外的维度，广播轴本身及其更内层轴全部归入内层 `calcBatchNum` 处理。

| 广播轴 | `iterBatch1` | `iterBatch2` | `iterBatch3` | 与 `batchCX` 的关系 |
|---|---|---|---|---|
| batch4 | `= batchC1` | `= batchC2` | `= batchC3` | 全部相等 → 落入 `else` 分支 |
| batch3 | `= batchC1` | `= batchC2` | `= 1`（≠ `batchC3`） | 首个不等在 `iterBatch3` |
| batch2 | `= batchC1` | `= 1`（≠ `batchC2`） | `= 1` | 首个不等在 `iterBatch2` |
| batch1 | `= 1`（≠ `batchC1`） | `= 1` | `= 1` | 首个不等在 `iterBatch1` |

> **关键不变量**：由于 `IsCapable` 已保证单轴广播（§8.1），广播轴本身 `batchCX ≥ 2`（否则 A/B 均为 1，不构成差异），而 `iterBatchX = 1`，故 `iterBatchX != batchCX` 恒成立。更外层轴的 `iterBatchX = batchCX`（相等），更内层轴的 `iterBatchX = 1` 且 `batchCX` 也可能为 1（但若 `batchCX = 1` 则 `iterBatchX = 1 = batchCX`，不触发不等）。这一性质使 `GetBroadcastBatchOffset` 能通过 `iterBatchX != batchCX` **从最外层向内重新定位广播轴**（§6.2），无需额外传参。

### 3.5 Host 侧：`GetBroadCastInfo`（统计型，独立 if）

Host 侧 `GetBroadCastInfo()`（`iterbatch_tiling.cpp:124-150`）同样从最内层（batchX3/Weight3）向外层检测，但用**独立 `if`**（非 `else if`）逐轴统计，用于能力检查：

```cpp
void GetBroadCastInfo(broadcastNum, innerBatchNum, isBroadcastA, isBroadcastB) {
    if (batchX3 != batchWeight3) { broadcastNum += 1; isBroadcastA/B = ...; }
    if (batchX2 != batchWeight2) { broadcastNum += 1; innerBatchNum *= batchY3; ...; }
    if (batchX1 != batchWeight1) { broadcastNum += 1; innerBatchNum *= batchY2; ...; }
    if (batchX0 != batchWeight0) { broadcastNum += 1; innerBatchNum *= batchY1; ...; }
}
```

| 输出参数 | 含义 |
|---|---|
| `broadcastNum` | 需广播的轴数（IterBatch 仅允许 0 或 1） |
| `innerBatchNum` | 内层 C batch 乘积（仅累加紧邻内轴，故 **Host 值 ≤ Kernel 值**） |
| `isBroadcastA` | A 是否需广播（`batchX < batchWeight`） |
| `isBroadcastB` | B 是否需广播（`batchX > batchWeight`） |

> **Host 与 Kernel `innerBatchNum` 的差异**：Host 用独立 `if` 逐轴累乘紧邻内轴的 `batchY`，Kernel 用 `else if` 一次性取广播轴以内全部 `batchC` 乘积。当广播轴为 batch4/batch3 时两者一致；当广播轴为 batch2/batch1 时 Host 值更小。这使得 Host 的 GCD 约束更保守（`iterBatch` 可能偏小），但不影响正确性——较小的 `iterBatch` 总是安全的。详见 [§7.2](#72-getgcd-与广播对齐约束)。

---

## 4. 内外层循环分离

### 4.1 三层外循环 + 内层聚合

`Process()`（`iterbatch.h:111-132`）根据 `innerBatchNum` 是否为 0 选择两条路径：

```cpp
if (innerBatchNum == 0) {                    // 无广播
    batchCOffset = 0;
    CalcMmWithBatch();                       // 直接聚合
} else {                                     // 有广播
    for (b1Index in iterBatch1) {            // 外层三重循环
        for (b2Index in iterBatch2) {
            for (b3Index in iterBatch3) {
                GetBroadcastBatchOffset(b1, b2, b3);  // 计算 batchCOffset
                CalcMmWithBatch();           // 内层聚合广播维度 batch
            }
        }
    }
}
```

- **外层**（`iterBatch1 × iterBatch2 × iterBatch3` 次迭代）：遍历非广播 batch 维度，每次计算一个 `batchCOffset`，定位非广播矩阵的「外层 batch 块」起点。
- **内层**（`CalcMmWithBatch`）：在固定 `batchCOffset` 下，对 `calcBatchNum` 个内层 batch 做多核切分 + `IterateBatch` 聚合，广播矩阵在内层通过索引取模复用。

### 4.2 循环结构图示

```
Process()
└─ for b1 in [0, iterBatch1):            ← 外层 batch1（最慢变）
   └─ for b2 in [0, iterBatch2):         ← 外层 batch2
      └─ for b3 in [0, iterBatch3):      ← 外层 batch3（最快变）
         ├─ GetBroadcastBatchOffset(b1,b2,b3)  → batchCOffset
         └─ CalcMmWithBatch()                    ← 内层
            └─ for loopIndex in [0, loopTimes):  ← 核间 batch 切分轮次
               ├─ GetMultiBatchInfo(loopIndex)   → batchIndex, batchANum, batchBNum
               ├─ CalcGMOffset()                 → offsetA, offsetB, offsetC
               ├─ SetTensorA/B, SetBatchNum
               └─ mm_.IterateBatch()             ← 多 batch 一次 MMAD
```

> **无广播时的退化**：`innerBatchNum == 0` 时外层三重循环跳过，`batchCOffset = 0`，直接进入内层 `CalcMmWithBatch`。此时 `calcBatchNum = batchC`，所有 batch 在内层一次性聚合切分。

---

## 5. 内层 batch 索引：`GetBatchInfo`

### 5.1 函数职责

`GetBatchInfo(batchNum)`（`iterbatch_block.h:166-191`）根据当前 `batchIndex` 和广播标志，计算本次 `IterateBatch` 调用的四个量：

| 输出 | 含义 |
|---|---|
| `batchANum` | 本次聚合的 A batch 数（传给 `mm_.SetBatchNum`） |
| `batchBNum` | 本次聚合的 B batch 数 |
| `batchAIndex` | A 的起始 batch 索引（传给 `mm_.SetTensorA` 的偏移计算） |
| `batchBIndex` | B 的起始 batch 索引 |

入参 `batchNum` = 本轮每核聚合的 batch 数（满轮为 `iterBatch`，尾轮可能更小）。

### 5.2 四种分支

| 场景 | `batchANum` | `batchBNum` | `batchAIndex` | `batchBIndex` |
|---|---|---|---|---|
| 无广播 | `min(batchNum, batchA)` | `min(batchNum, batchB)` | `min(batchIndex, batchA-1)` | `min(batchIndex, batchB-1)` |
| A 广播（`batchIndex >= innerBatchNum-1`） | `min(innerBatchNum, batchNum)` | `batchNum` | `batchIndex % innerBatchNum` | `batchIndex` |
| B 广播（`batchIndex >= innerBatchNum-1`） | `batchNum` | `min(innerBatchNum, batchNum)` | `batchIndex` | `batchIndex % innerBatchNum` |
| 有广播但 `batchIndex < innerBatchNum-1` | `batchNum` | `batchNum` | `batchIndex` | `batchIndex` |

### 5.3 广播的核心：索引取模

**A 广播时**：
- `batchAIndex = batchIndex % innerBatchNum` —— A 的索引对 `innerBatchNum` 取模，使 A 的 `innerBatchNum` 份数据在 `calcBatchNum` 次计算中**循环复用**。
- `batchBIndex = batchIndex` —— B 正常单调递增（B 有完整 `calcBatchNum` 个 batch）。
- `batchANum = min(innerBatchNum, batchNum)` —— 单次聚合的 A batch 数不超过 A 的内层容量。

**B 广播时**：对称处理，B 取模、A 递增。

> **广播的本质**：广播矩阵的 `innerBatchNum` 份数据在 GM 中只存一份（连续布局），却被 `calcBatchNum` 次计算引用。通过 `% innerBatchNum` 把线性递增的 `batchIndex` 回绕到广播矩阵的存储范围内，实现「一份数据，多次引用」。

### 5.4 边界条件 `batchIndex >= innerBatchNum - 1` 详解

广播分支的触发条件用了 `innerBatchNum - 1`（而非 `innerBatchNum`），这一 `-1` 源于**聚合粒度 `batchNum` 与广播矩阵内轴容量的交互**：

1. **`batchNum` 的含义**：本次 `IterateBatch` 聚合的 batch 数（满轮 `iterBatch`，可能 > 1）。Matmul 库会从 `batchAIndex` 起连续访问 `batchANum` 个 batch。

2. **越界风险**：当 `batchIndex == innerBatchNum - 1`（广播矩阵最后一个有效索引）且 `batchNum > 1` 时，聚合会访问索引 `innerBatchNum-1, innerBatchNum, ...`，其中 `innerBatchNum` 及之后已越界，必须取模回绕。

3. **`-1` 的作用**：从 `innerBatchNum - 1` 起就提前进入取模分支，保证 `batchNum > 1` 时不越界。当 `batchNum == 1` 时取模结果与不取模相同（`(innerBatchNum-1) % innerBatchNum = innerBatchNum-1`），故条件偏保守但不影响正确性。

4. **`batchIndex < innerBatchNum - 1` 时**：聚合范围 `[batchIndex, batchIndex + batchNum)` 仍在 `[0, innerBatchNum)` 内，无需取模，A/B 索引可正常递增（走第四分支）。

> **`innerBatchNum == 1` 的特例**（batch4 广播）：`innerBatchNum - 1 == 0`，条件 `batchIndex >= 0` 恒真，故**始终走取模分支**。`batchAIndex = batchIndex % 1 = 0`，广播矩阵恒读第 0 份数据——符合 batch4 广播时广播矩阵在该轴只有 1 份的语义。

> **`batchANum = Min(innerBatchNum, batchNum)` 的含义**：A 广播时单次聚合的 A batch 数不超过 `innerBatchNum`。若 `batchNum > innerBatchNum`，Matmul 库内部对 A 的 batch 索引做循环回绕，等效于 `batchAIndex` 取模后连续访问。

### 5.5 `IterateBatch` 的步长与聚合语义

`CalcMmWithBatch`（`iterbatch.h:135-154`）通过三个 Matmul 库接口完成一次多 batch 聚合：

```cpp
mm_.SetTensorA(aGlobal_[offsetA], aTrans);       // 设置 A 起点
mm_.SetTensorB(bGlobal_[offsetB], bTrans);       // 设置 B 起点
mm_.SetBatchNum(batchANum, batchBNum);           // 设置聚合 batch 数
mm_.IterateBatch(cGlobal_[offsetC], false, 0, false, singleASize, singleBSize);
```

- **`SetTensorA/B`**：设置 A/B 矩阵在 GM 中的起始地址（含 batch 偏移）。
- **`SetBatchNum(batchANum, batchBNum)`**：告知 Matmul 库本次 `IterateBatch` 聚合 A 的 `batchANum` 个 batch、B 的 `batchBNum` 个 batch。广播场景下 `batchANum != batchBNum`（§5.2），Matmul 库内部按各自数量独立步进。
- **`IterateBatch` 的 `singleASize`/`singleBSize` 参数**：指定 A/B **相邻 batch 间的 GM 元素步长**。Matmul 库从 `offsetA` 起，以 `singleASize` 为步长连续访问 `batchANum` 个 A batch；B 同理。输出 C 的步长为 `singleCSize = M × N`（由 Matmul 库从 tiling 中读取）。

> **广播下的不对称步进**：A 广播时 `batchANum = min(innerBatchNum, batchNum)`，Matmul 库从 `batchAIndex`（已取模）起以 `singleASize` 步进 `batchANum` 步。由于 `batchAIndex + batchANum ≤ innerBatchNum`（GCD 约束保证，§8.2），步进范围不越过广播矩阵的 `innerBatchNum` 份连续存储。B 的 `batchBNum = batchNum`，从 `batchBIndex` 起步进 `batchNum` 步，访问非广播矩阵的连续 batch。两者步数可能不同，Matmul 库内部按各自步数独立迭代，结果按输出 C 的 batch 顺序对齐写回。

### 5.6 整体 batch=1 的退化处理

当 `batchA == 1` 或 `batchB == 1`（某矩阵整体只有 1 个 batch，即所有 batch 轴均为 1），`UpdateBatchInfo` 走第一个分支（`iterbatch_block.h:125-130`），设 `broadcastFlag = NO_NEED_BROADCAST`、`innerBatchNum = 0`。此时不进入外层三重循环，所有 `batchC` 个 batch 在内层一次性处理，`GetBatchInfo` 通过 `Min(batchIndex, batchA-1)` / `Min(batchIndex, batchB-1)` 将整体 batch=1 的矩阵索引**钳位到 0**，等效于该矩阵的单一 batch 被所有输出 batch 引用。

> **两种广播处理的区别**：整体 batch=1（`batchA==1` 或 `batchB==1`）走 `NO_NEED_BROADCAST` + 索引钳位；单轴 batch=1（`batchA != batchB` 但均 > 1）走 `A/B_NEED_BROADCAST` + 内外层分离 + 索引取模。前者不享受聚合优化受限（但 `calcBatchNum = batchC`，聚合范围最大），后者内外分离但受 GCD 约束。

---

## 6. 外层 batch 偏移：`GetBroadcastBatchOffset`

### 6.1 函数职责

`GetBroadcastBatchOffset(b1Index, b2Index, b3Index)`（`iterbatch_block.h:213-229`）计算外层循环的 `batchCOffset`——非广播矩阵在外层 batch 维度的**线性步进索引**。

### 6.2 四种广播轴的偏移公式

`GetBroadcastBatchOffset` 通过比较 `iterBatchX` 与 `batchCX` **从最外层（batch1）向内**重新定位广播轴（检测机制见 [§3.4.1](#341-iterbatchx-值作为广播轴标记)），而非依赖 `broadcastFlag`。这是因为 `batchCOffset` 只需知道哪些轴在外层循环——外层轴 `iterBatchX = batchCX`（相等），第一个不等的轴即为广播轴：

```cpp
if (iterBatch1 != batchC1) {        // batch1 广播：iterBatch1=1, batchC1≥2
    batchCOffset = 0;
} else if (iterBatch2 != batchC2) { // batch2 广播：iterBatch2=1, batchC2≥2
    batchCOffset = b1Index;
} else if (iterBatch3 != batchC3) { // batch3 广播：iterBatch3=1, batchC3≥2
    batchCOffset = b2Index + b1Index * iterBatch2;
} else {                             // batch4 广播：全部 iterBatchX = batchCX
    batchCOffset = b3Index + b2Index * iterBatch3 + b1Index * iterBatch2;
}
```

| 广播轴 | `batchCOffset` 公式 | 含义 |
|---|---|---|
| batch1 | `0` | 外层无维度（`iterBatch1=1`），偏移恒 0 |
| batch2 | `b1Index` | 沿 batch1 步进 |
| batch3 | `b2Index + b1Index × iterBatch2` | batch2 快变、batch1 慢变 |
| batch4 | `b3Index + b2Index × iterBatch3 + b1Index × iterBatch2` | batch3 快变、batch2 中、batch1 慢变 |

> **检测方向的对偶性**：`UpdateBatchInfo` 从**最内层**（batch4）向外找首个差异轴作为广播轴；`GetBroadcastBatchOffset` 从**最外层**（batch1）向内找首个 `iterBatchX != batchCX` 作为广播轴。两者方向相反但定位到同一轴——前者确定哪些轴归内层（`calcBatchNum`），后者确定哪些轴归外层（`batchCOffset`）。

### 6.3 公式推导

`batchCOffset` 是外层 batch 组合 `(b1, b2, b3)` 在**外层 batch 空间**中的行主序线性索引：

$$
\text{batchCOffset} = b_3 + b_2 \times \text{iterBatch3} + b_1 \times \text{iterBatch2} \times \text{iterBatch3}
$$

其中 `iterBatch3` 是 b3 维度的大小，`iterBatch2` 是 b2 维度的大小。公式中 `b3` 最快变、`b1` 最慢变，与外层三重循环的嵌套顺序（`b1` 最外、`b3` 最内）及 batch 维度的行主序存储一致。

> **batch1 广播时 `batchCOffset = 0`**：因 `iterBatch1 = iterBatch2 = iterBatch3 = 1`，外层无维度需遍历，`batchCOffset` 恒 0，所有 batch 在内层处理。

> **batch4 广播公式的注意事项**：§6.2 中 batch4 分支的代码公式为 `b3 + b2 × iterBatch3 + b1 × iterBatch2`，而标准行主序线性索引应为 `b3 + b2 × iterBatch3 + b1 × iterBatch2 × iterBatch3`（即 b1 项需再乘 `iterBatch3`）。当 `b1 > 0` 且 `iterBatch3 > 1` 时两者不一致。但 batch4 广播时 `innerBatchNum = 1`（§3.3），GCD 约束将 `iterBatch` 强制为 1（§8.2），虽 `IsCapable` 仍返回 true（因 `iterBatch > 1` 检查在 GCD 调整之前，§8.2.3），但聚合退化为逐 batch 调度，实际性能收益有限。该场景在生产中较少出现，batch3 广播是最常见的广播形态。

---

## 7. GM 偏移：`CalcGMOffset`

### 7.1 函数职责

`CalcGMOffset()`（`iterbatch_block.h:231-254`）综合 `batchIndex`、`batchCOffset`、`broadcastFlag` 计算各张量的 GM 偏移。这是广播机制最终落地为地址计算的地方。

### 7.2 三种场景的偏移公式

**A_NEED_BROADCAST**（A 广播，B 非广播）：
```
offsetA = batchAIndex × singleASize + batchCOffset × innerBatchNum × singleASize
offsetB = batchBIndex × singleBSize + batchCOffset × calcBatchNum  × singleBSize
offsetC = batchIndex  × singleCSize + batchCOffset × calcBatchNum  × singleCSize
```

**B_NEED_BROADCAST**（B 广播，A 非广播）：
```
offsetA = batchAIndex × singleASize + batchCOffset × calcBatchNum  × singleASize
offsetB = batchBIndex × singleBSize + batchCOffset × innerBatchNum × singleBSize
offsetC = batchIndex  × singleCSize + batchCOffset × calcBatchNum  × singleCSize
```

**NO_NEED_BROADCAST**（无广播）：
```
offsetA = batchAIndex × singleASize
offsetB = batchBIndex × singleBSize
offsetC = batchIndex  × singleCSize
```

`offsetScale` 和 `offsetBias` 当前恒为 0（`:252-253`），因 PerChannel scale 沿 N 轴（与 batch 无关），bias 亦然。

### 7.3 关键不对称：广播矩阵 vs 非广播矩阵的外层步进

| 矩阵 | 外层步进系数 | 原因 |
|---|---|---|
| **广播矩阵**（A 或 B） | `innerBatchNum × singleSize` | 广播矩阵在外层每个组合只有 `innerBatchNum` 份数据（内层广播轴的 batch 数），故每步进一个外层组合，地址前进 `innerBatchNum` 份 |
| **非广播矩阵** | `calcBatchNum × singleSize` | 非广播矩阵有完整 `calcBatchNum` 个 batch，每个外层组合步进 `calcBatchNum` 份数据 |
| **C（输出）** | `calcBatchNum × singleCSize`（恒） | C 始终有完整 `calcBatchNum` 个输出 batch |

> **`singleASize`/`singleBSize`/`singleCSize`**（`iterbatch_block.h:95-100`）：
> - `singleASize = M × Ka` —— 单 batch A 元素数
> - `singleBSize = N × Kb` —— 单 batch B 元素数
> - `singleCSize = M × N` —— 单 batch C 元素数

### 7.4 偏移公式的语义

GM 中各张量的布局为 `[全 batch, M/N, K]`，batch 维度行主序铺开。对于广播矩阵：

$$
\text{offset}_{\text{broadcast}} = \underbrace{\text{batchAIndex} \times \text{singleSize}}_{\text{内层回绕位置}} + \underbrace{\text{batchCOffset} \times \text{innerBatchNum} \times \text{singleSize}}_{\text{外层块起点}}
$$

- **第一项**（内层）：`batchAIndex` 已对 `innerBatchNum` 取模，定位广播矩阵在内层 `innerBatchNum` 份数据中的哪一份。
- **第二项**（外层）：`batchCOffset × innerBatchNum` 定位外层第几个「块」——每个外层块包含广播矩阵的 `innerBatchNum` 份数据。

对于非广播矩阵：

$$
\text{offset}_{\text{non-broadcast}} = \underbrace{\text{batchBIndex} \times \text{singleSize}}_{\text{内层线性位置}} + \underbrace{\text{batchCOffset} \times \text{calcBatchNum} \times \text{singleSize}}_{\text{外层块起点}}
$$

- **第一项**（内层）：`batchBIndex` 单调递增（不取模），定位非广播矩阵在内层 `calcBatchNum` 份数据中的哪一份。
- **第二项**（外层）：`batchCOffset × calcBatchNum` 定位外层第几个「块」——每个外层块包含非广播矩阵的 `calcBatchNum` 份数据。

---

## 8. Host 侧广播约束

### 8.1 `IsCapable` 的广播检查

`IsCapable()`（`iterbatch_tiling.cpp:167-213`）执行五道检查，任一不满足则让渡其他路径：

| 检查 | 条件 | 失败原因 | 行号 |
|---|---|---|---|
| 1. batchB=1 且 transA=false | `!transA && batchWeight == 1` | batchB=1 时可将 batchA 沿 M 轴合并（co-axial），由 ASW 路径处理更优 | `:169-171` |
| 2. 双方均 batch=1 | `batchX == 1 && batchWeight == 1` | 无 batch 维度可迭代，IterBatch 无意义，让渡 ASW | `:173-178` |
| 3. 双向广播 | `isBroadcastA && isBroadcastB` | 仅支持**单矩阵**广播，两侧均需取模时语义过复杂 | `:186-189` |
| 4. 多轴广播 | `broadcastNum != 0 && broadcastNum != 1` | 仅支持**单轴**广播，多轴时内外层分离无法正确处理 | `:191-196` |
| 5. iterBatch 无收益 | `iterBatch <= 1` | L1 不足以容纳 2 个以上 batch 的 A+B 数据，聚合无收益 | `:198-199` |

```cpp
OP_TILING_CHECK(!matmulInfoPtr_->transA && matmulInfoPtr_->batchWeight == 1UL, ..., return false);  // 检查 1
OP_TILING_CHECK(matmulInfoPtr_->batchX == 1UL && matmulInfoPtr_->batchWeight == 1UL, ..., return false);  // 检查 2
OP_TILING_CHECK(isBroadcastA && isBroadcastB, ..., return false);  // 检查 3
OP_TILING_CHECK(broadcastNum != 0UL && broadcastNum != 1UL, ..., return false);  // 检查 4
OP_TILING_CHECK(iterBatch <= 1UL, ..., return false);  // 检查 5
```

> **检查 1 的含义**：当 `transA = false`（A 非转置）且 `batchB = 1`（B 无 batch 维度）时，A 的 batch 维度可与 M 维度合并（`fusedDimValue = M × batchA`），将问题转化为单 batch 大 M 矩阵乘，由 ASW 路径的 M×N 滑窗处理更高效。`CheckFusionBatchA()`（`weight_quant_batch_matmul_v2_tiling.cpp:254-277`）在 `GetBatchInfo` 中执行此合并（`DoBatchFusion`），将所有 batch 维度置 1、M 扩大为 `M × batchA`。IterBatch 通过 `IsCapable` 检查 1 主动让渡此场景。
>
> **能力边界**：IterBatch 的广播机制只处理「A 或 B 中**恰好一个**、在**恰好一个** batch 轴上广播」的场景。多轴广播或双向广播由矢量核反量化路径处理。

### 8.2 `GetGcd` 与广播对齐约束

`GetGcd(numA, numB)`（`iterbatch_tiling.cpp:152-165`）是递归最大公约数。在 `IsCapable()` 中（`:203-208`）：

```cpp
if (broadcastNum == 1) {
    iterBatch = GetGcd(innerBatchNum, iterBatch);
}
```

**目的**：广播场景下，`iterBatch` 必须能整除 `innerBatchNum`。

#### 8.2.1 为何必须整除

`IterateBatch` 从 `batchAIndex` 起连续聚合 `iterBatch` 个 batch。广播矩阵在 GM 中只连续存了 `innerBatchNum` 份数据。若 `iterBatch` 不整除 `innerBatchNum`，则某次聚合的起点 `batchAIndex = batchIndex % innerBatchNum` 会使 `[batchAIndex, batchAIndex + iterBatch)` 跨越 `innerBatchNum` 边界，读到下一外层块的数据，破坏广播语义。

#### 8.2.2 整除后为何安全

由 `GetMultiBatchInfo`（`iterbatch_block.h:193-211`）可知，每核每轮的 `batchIndex` 为：

$$
\text{batchIndex} = (\text{loopIndex} \times \text{useCoreNum} + \text{blockIdx}) \times \text{iterBatch}
$$

故 `batchIndex` 是 `iterBatch` 的倍数。广播矩阵索引：

$$
\text{batchAIndex} = \text{batchIndex} \bmod \text{innerBatchNum}
$$

当 `iterBatch | innerBatchNum`（GCD 保证）时，`batchAIndex` 也是 `iterBatch` 的倍数，且 `0 ≤ batchAIndex < innerBatchNum`，故：

$$
\text{batchAIndex} + \text{iterBatch} \leq \text{innerBatchNum}
$$

（因 `batchAIndex` 是 `iterBatch` 倍数且 `< innerBatchNum`，加一个 `iterBatch` 不超过 `innerBatchNum`）。因此聚合范围 `[batchAIndex, batchAIndex + iterBatch)` **始终在广播矩阵的 `innerBatchNum` 份连续存储内**，不越界。

> **GCD 的本质**：把 `iterBatch` 收缩为 `innerBatchNum` 的因子，保证每次聚合恰好对齐到广播矩阵的复用周期边界，既不跨块、也不浪费。

#### 8.2.3 `iterBatch > 1` 检查与 GCD 调整的顺序问题

`IsCapable` 中 `iterBatch > 1` 检查（检查 5）发生在 GCD 调整**之前**（`iterbatch_tiling.cpp:198` vs `:207`）：

```
CalcIterBatch() → 检查 iterBatch > 1 → clamp(perCoreBatch) → GCD 调整 → 写入 basicTiling_.iterBatch → return true
```

这意味着 GCD 可将一个合法的 `iterBatch > 1` 收缩为 `iterBatch = 1`，而 `IsCapable` 仍返回 `true`。典型场景是 **batch4 广播**：`innerBatchNum = 1`，`GetGcd(1, iterBatch) = 1`，但检查 5 已在 GCD 之前通过。

此时 Kernel 以 `iterBatch = 1`（即 `mainLoopPerCoreBatchNum = 1`）运行，每次 `IterateBatch` 只聚合 1 个 batch，**退化为逐 batch 调度**——失去了 IterBatch 聚合多个 batch 的核心收益。虽功能正确（`batchAIndex = batchIndex % 1 = 0`，广播矩阵恒读第 0 份），但性能上等价于无聚合的逐 batch 循环。

> **设计权衡**：此顺序避免了在 GCD 后再次检查的复杂逻辑，但允许 batch4 广播以 `iterBatch=1` 进入 IterBatch。由于 batch4 广播在生产中较少出现（广播通常发生在更外层 batch 轴），且 `iterBatch=1` 时功能仍正确，这一权衡在工程上可接受。

### 8.3 广播场景下 `iterBatch` 的三重约束

```
iterBatch 取值约束:
   下界: 2                       ← IsCapable 检查 5 要求 iterBatch > 1（在 GCD 调整之前）
   上界: perCoreBatch             ← 不超过每核 batch 数 CeilDiv(batchY, aicNum)
   广播对齐: GCD(innerBatchNum, iterBatch)  ← 须整除广播矩阵内轴（在检查 5 之后执行）
```

> **注意**：下界约束（`iterBatch > 1`）在 GCD 调整之前检查（§8.2.3），故 GCD 可将 `iterBatch` 缩为 1 而不触发让渡。这使得 batch4 广播（`innerBatchNum=1`）能以 `iterBatch=1` 进入 IterBatch，虽无聚合收益但功能正确。

广播场景下第三重约束（GCD）可能使 `iterBatch` 小于非广播场景的值，牺牲部分聚合度换取正确性。

### 8.4 Host `CalL1Tiling` 与 Kernel `calcBatchNum` 的等价性

Host 侧 `CalL1Tiling()`（`iterbatch_tiling.cpp:47-94`）使用与 Kernel `UpdateBatchInfo` 相同的 **else-if 链**从最内层向外检测广播轴，计算 `calcBatch` 用于核数分配：

```cpp
if (batchX3 != batchWeight3) {              // Kernel batch4 广播
    calcBatch = batchY3;                    // = batchC4
} else if (batchX2 != batchWeight2) {       // Kernel batch3 广播
    calcBatch = batchY2 * batchY3;          // = batchC3 * batchC4
} else if (batchX1 != batchWeight1) {       // Kernel batch2 广播
    calcBatch = batchY1 * batchY2 * batchY3;// = batchC2 * batchC3 * batchC4
} else {                                     // Kernel batch1 广播或无广播
    calcBatch = batchY;                      // = batchC
}
basicTiling_.usedCoreNum = std::min(aicNum, calcBatch);
```

由于 Host 命名与 Kernel 命名的映射关系（Host `batchY3` = Kernel `batchC4`，Host `batchY2` = Kernel `batchC3`，…），Host 的 `calcBatch` 与 Kernel 的 `calcBatchNum` **在所有广播轴下完全相等**：

| 广播轴 | Host `calcBatch` | Kernel `calcBatchNum` | 等价 |
|---|---|---|---|
| batch4 | `batchY3` | `batchC4` | ✓（`batchY3 = batchC4`） |
| batch3 | `batchY2 × batchY3` | `batchC4 × batchC3` | ✓ |
| batch2 | `batchY1 × batchY2 × batchY3` | `batchC4 × batchC3 × batchC2` | ✓ |
| batch1/无 | `batchY` | `batchC` | ✓ |

> **等价性的意义**：`usedCoreNum = min(aicNum, calcBatchNum)` 保证核数不超过内层 batch 总数，避免空转核。Kernel 侧 `loopTimes = CeilDiv(calcBatchNum, iterBatch × useCoreNum)` 使用的 `useCoreNum` 与 `calcBatchNum` 来自同一语义基准，确保循环轮次计算一致。

---

## 9. 端到端示例

### 9.1 示例 1：batch3 广播（A 广播）

**形状**：`batchA=(2,4,1,8), batchB=(2,4,3,8)`，即
- `batchA1=2, batchA2=4, batchA3=1, batchA4=8`，`batchA = 64`
- `batchB1=2, batchB2=4, batchB3=3, batchB4=8`，`batchB = 192`
- `batchC1=2, batchC2=4, batchC3=3, batchC4=8`，`batchC = 192`

**Step 1: 广播轴检测**（`UpdateBatchInfo`，从 batch4 向外）
- `batchA4(8) == batchB4(8)` → 不广播
- `batchA3(1) != batchB3(3)` → **batch3 广播**，`batchA3=1` → `A_NEED_BROADCAST`

**Step 2: 内外层分离**
- `iterBatch3 = 1`，`iterBatch2 = batchC2 = 4`，`iterBatch1 = batchC1 = 2`
- `innerBatchNum = batchC4 = 8`（A 在 batch4 有 8 份）
- `calcBatchNum = batchC4 × batchC3 = 8 × 3 = 24`（B 在内层有 24 份）
- 复用比 = `24 / 8 = 3`（每个 A batch 被 3 个 B batch 引用）

**Step 3: 外层循环**（`iterBatch1=2, iterBatch2=4, iterBatch3=1`，共 8 次迭代）

| b1 | b2 | b3 | `batchCOffset = b2 + b1×iterBatch2` |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 |
| 0 | 2 | 0 | 2 |
| 0 | 3 | 0 | 3 |
| 1 | 0 | 0 | 4 |
| 1 | 1 | 0 | 5 |
| 1 | 2 | 0 | 6 |
| 1 | 3 | 0 | 7 |

**Step 4: 内层 `CalcMmWithBatch`**（`calcBatchNum=24`，假设 `iterBatch=4, useCoreNum=6`）

> **`useCoreNum` 的来源**：Host `CalL1Tiling` 计算 `usedCoreNum = min(aicNum, calcBatch)`，其中 `calcBatch` 与 Kernel `calcBatchNum` 等价（§8.4）。本例 `calcBatchNum=24`，若 `aicNum ≥ 24` 则 `useCoreNum=24`；若 `aicNum < 24`（如 8 核）则 `useCoreNum=8`。为简化示例，此处假设 `useCoreNum=6`。
- `loopTimes = CeilDiv(24, 4×6) = 1`
- 第 0 轮核 0：`batchIndex=0`，`batchNum=4`
  - `GetBatchInfo(4)`：`batchIndex=0 < innerBatchNum-1=7` → 第四分支，`batchANum=4, batchBNum=4, batchAIndex=0, batchBIndex=0`
  - `CalcGMOffset`（A 广播）：
    - `offsetA = 0×singleASize + 0×8×singleASize = 0`
    - `offsetB = 0×singleBSize + 0×24×singleBSize = 0`
    - `offsetC = 0×singleCSize + 0×24×singleCSize = 0`
- 第 0 轮核 1：`batchIndex=4`
  - `batchIndex=4 < 7` → 第四分支，`batchANum=4, batchBNum=4, batchAIndex=4, batchBIndex=4`
  - `offsetA = 4×singleASize`（A 第 4 份），`offsetB = 4×singleBSize`，`offsetC = 4×singleCSize`
- 第 0 轮核 2：`batchIndex=8`
  - `batchIndex=8 >= 7` → **A 广播分支**，`batchANum=min(8,4)=4, batchBNum=4, batchAIndex=8%8=0, batchBIndex=8`
  - `offsetA = 0×singleASize + 0×8×singleASize = 0`（**A 回绕到第 0 份，复用！**）
  - `offsetB = 8×singleBSize`（B 正常前进到第 8 份）
  - `offsetC = 8×singleCSize`

> **广播效果**：核 2 的 A 读取与核 0 完全相同（`offsetA=0`），但 B 和 C 的偏移不同。A 的 8 份数据在 24 次内层计算中被复用 3 次（batch3 维度 3 个值各引用一次）。

**Step 5: 外层步进验证**（`b1=0, b2=1`，`batchCOffset=1`）
- 内层核 0：`batchIndex=0`，`batchAIndex=0`，`batchBIndex=0`
- `offsetA = 0×singleASize + 1×8×singleASize = 8×singleASize`（A 跳到外层第 1 块，即第 8~15 份）
- `offsetB = 0×singleBSize + 1×24×singleBSize = 24×singleBSize`（B 跳到外层第 1 块，即第 24~47 份）

> 外层步进体现不对称：A 步进 `innerBatchNum=8` 份，B 步进 `calcBatchNum=24` 份。

### 9.2 示例 2：batch4 广播（B 广播，`innerBatchNum=1` 特例）

**形状**：`batchA=(1,1,1,4), batchB=(1,1,1,1)`，即 `batchA4=4, batchB4=1`，其余 batch 轴均为 1。

**广播轴检测**：`batchA4(4) != batchB4(1)` → batch4 广播，`batchB4=1` → `B_NEED_BROADCAST`

**内外层分离**：
- `iterBatch3 = batchC3 = 1`，`iterBatch2 = batchC2 = 1`，`iterBatch1 = batchC1 = 1`
- `innerBatchNum = 1`（B 在内层只有 1 份）
- `calcBatchNum = batchC4 = 4`（A 有 4 份）

**GCD 约束**：`iterBatch = GetGcd(1, iterBatch) = 1`。由于 `iterBatch > 1` 检查（检查 5）在 GCD 调整之前执行（§8.2.3），`IsCapable` 仍返回 `true`，故此场景**会进入 IterBatch 路径**，但以 `iterBatch = 1` 退化为逐 batch 调度。

> **启示**：当广播轴在最内层（batch4）且 `innerBatchNum=1` 时，GCD 强制 `iterBatch=1`，虽功能正确（广播矩阵恒读第 0 份，`batchAIndex = batchIndex % 1 = 0`），但失去多 batch 聚合收益。这表明 IterBatch 的广播优化适用于广播矩阵内层仍有足够 batch 可聚合的场景（batch1/batch2/batch3 广播）。

### 9.3 示例 3：无广播（对照）

**形状**：`batchA=batchB=(2,3,4,8)`，`batchC=192`。

**广播轴检测**：所有轴 A/B 相等 → `NO_NEED_BROADCAST`，`innerBatchNum=0`，`calcBatchNum=192`。

**执行**：`Process` 直接 `batchCOffset=0` + `CalcMmWithBatch`，所有 192 个 batch 在内层按 `iterBatch` 聚合切分，`GetBatchInfo` 走无广播分支（A/B 索引均 clamp 到各自 batch 上限），`CalcGMOffset` 走无广播分支（无外层步进项）。

---

## 10. 多核 batch 切分：`GetMultiBatchInfo`

### 10.1 核间 batch 分配

`GetMultiBatchInfo(loopIndex)`（`iterbatch_block.h:193-211`）将 `loopIndex` 映射为当前核的 `batchIndex` 和本轮 batch 数。每个核处理的 batch 区间互斥，保证输出区域不重叠：

**满轮**（`loopIndex + 1 < loopTimes`）：
```
batchIndex = loopIndex × mainLoopPerCoreBatchNum × useCoreNum + blockIdx × mainLoopPerCoreBatchNum
batchNum   = mainLoopPerCoreBatchNum    // = iterBatch
```

**尾轮**：
- 前 `lastLoopBlockNum` 个核：`batchNum = lastLoopPreCoreBatchNum + 1`
- 其余核：`batchNum = lastLoopPreCoreBatchNum`

其中（`iterbatch_block.h:108-115`）：
```
loopTimes            = CeilDiv(calcBatchNum, mainLoopPerCoreBatchNum × useCoreNum)
lastLoopAllBatchNum  = calcBatchNum % (mainLoopPerCoreBatchNum × useCoreNum)  // 为 0 则取满轮量
lastLoopPreCoreBatchNum = lastLoopAllBatchNum / useCoreNum
lastLoopBlockNum     = lastLoopAllBatchNum % useCoreNum
```

### 10.2 广播下的核间安全性

广播场景下，`batchIndex` 是 `iterBatch` 的倍数（见 [§8.2.2](#822-整除后为何安全)），结合 GCD 约束，保证每个核的聚合范围都在广播矩阵的存储边界内。核间无需同步——每个核独立遍历自己的 batch 范围，输出区域由 `batchIndex` 互斥性保证不重叠。

> **无核间同步**：`CalcMmWithBatch` 内不含 `SyncAll` / `CrossCoreSetFlag`。FixPipe 直接写回各自 batch 的 GM 区域，不存在累加合并。这使得广播机制在多核下扩展性良好。

---

## 11. 关键源码索引

### 11.1 Kernel 侧（广播核心）

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch_block.h` | `NO_NEED_BROADCAST`/`A/B_NEED_BROADCAST` 常量 | `:29-31` |
| 同上 | `IterBatchTilingParam`（`broadcastFlag`/`innerBatchNum`/`calcBatchNum`/`iterBatch1-3`） | `:33-56` |
| 同上 | `IterBatchOffsetParam`（`batchCOffset`/`offsetA/B/C`） | `:58-66` |
| 同上 | `UpdateBatchInfo`（四维广播轴检测，else-if 链） | `:123-164` |
| 同上 | `GetBatchInfo`（广播索引取模 + 边界条件） | `:166-191` |
| 同上 | `GetBroadcastBatchOffset`（外层 `batchCOffset` 计算） | `:213-229` |
| 同上 | `CalcGMOffset`（A/B/C GM 偏移，不对称步进） | `:231-254` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_iterbatch.h` | `Process`（无广播单调用 / 有广播三重循环） | `:111-132` |
| 同上 | `CalcMmWithBatch`（`SetBatchNum` + `IterateBatch`） | `:135-154` |

### 11.2 Host 侧（广播检测与约束）

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | `GetBroadCastInfo`（独立 if 逐轴统计） | `:124-150` |
| 同上 | `GetGcd`（递归最大公约数） | `:152-165` |
| 同上 | `IsCapable`（五道检查 + GCD 约束，检查顺序见 §8.2.3） | `:167-213` |
| 同上 | `CalL1Tiling`（核数按 `calcBatch` 切分，与 Kernel `calcBatchNum` 等价，§8.4） | `:47-94` |
| 同上 | `CalcIterBatch`（L1 容量推导 iterBatch 上限） | `:96-122` |
| 同上 | `GetTilingKey`（`enableBatchOut` 判定与子算法选择） | `:215-244` |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.cpp` | `GetBatchInfo`（batch 4D 维度解析） | `:137-165` |
| 同上 | `InferOutBatchSize`（`batchC = max(batchA, batchB)`） | `:105-120` |
| 同上 | `CheckFusionBatchA` / `DoBatchFusion`（batchA 合轴到 M，§8.1 检查 1） | `:254-277` / `:122-135` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` | `SetBatchParams`（batchA/B/C 1-4 写入 tiling，IterBatch 继承自 ASW） | `:289-307` |

### 11.3 数据结构

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `WeightQuantBatchMatmulV2BatchParams`（15 字段） | `:66-84` |
| 同上 | `WeightQuantBatchMatmulV2ASWTilingDataParams`（含 `params`） | `:87-95` |

---

## 12. 设计要点总结

| 设计点 | 方案 | 收益 |
|---|---|---|
| **四维 batch 分解** | 将 batch 拆为 `(b1,b2,b3,b4)`，编号 1 最外、4 最内 | 与张量行主序存储对齐，便于线性偏移计算 |
| **最内层优先检测** | `UpdateBatchInfo` 从 batch4 向外找首个差异轴 | 内层含广播轴及全部更内层轴（A/B 相等），可安全连续聚合 |
| **`iterBatchX` 双重作用** | 外层循环范围 + 广播轴标记（`iterBatchX != batchCX` 定位广播轴） | `GetBroadcastBatchOffset` 无需额外传参即可重定位广播轴 |
| **内外层分离** | 外层三重循环遍历非广播轴，内层 `CalcMmWithBatch` 聚合广播轴 | 连续聚合与广播回绕互不干扰，保留 `IterateBatch` 收益 |
| **索引取模** | `batchAIndex = batchIndex % innerBatchNum` | 广播矩阵的 `innerBatchNum` 份数据被 `calcBatchNum` 次计算循环复用 |
| **不对称聚合数** | `batchANum = min(innerBatchNum, batchNum)`，`batchBNum = batchNum` | Matmul 库按各自步数独立迭代，广播矩阵不越界 |
| **不对称外层步进** | 广播矩阵步进 `innerBatchNum`，非广播矩阵步进 `calcBatchNum` | 反映两者在外层块中的不同数据量 |
| **Host/Kernel calcBatch 等价** | `CalL1Tiling` 的 `calcBatch` = Kernel `calcBatchNum` | 核数分配与循环轮次计算基于同一语义基准 |
| **GCD 对齐约束** | `iterBatch = GetGcd(innerBatchNum, iterBatch)` | 保证聚合范围不跨越广播矩阵存储边界 |
| **检查顺序容忍** | `iterBatch > 1` 检查在 GCD 之前 | batch4 广播以 `iterBatch=1` 进入，功能正确虽无聚合收益 |
| **整体 batch=1 退化** | `batchA==1` 或 `batchB==1` 走 `NO_NEED_BROADCAST` + 索引钳位 | 避免不必要的内外层分离，直接用最大 `calcBatchNum` 聚合 |
| **单轴/单矩阵广播** | `IsCapable` 拒绝多轴、双向广播 | 限制复杂度，超出者让渡矢量核路径 |

---

## 13. 相关文档

- [arch35 IterBatch 详细介绍](arch35_iterbatch.md)——IterBatch 路径整体（tiling、数据流、编译期分派、`nBatchOutNum` 等），本文档是其广播机制的展开。
- [arch35 总览介绍](arch35_overview.md)——算子公式、反量化原理、硬件层级、五条 Tiling 路径总览。
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)——FixPipe 硬件反量化、`SetQuantScalar`/`SetQuantVector`。
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)——`BATCH_LESS_THAN_L1` 模式、L1 缓冲布局。
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)——IterBatch 的 tiling key 字段与编译期特化。
