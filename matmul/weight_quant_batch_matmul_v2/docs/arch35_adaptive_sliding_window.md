# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（自适应滑窗 ASW）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台）上 **自适应滑窗（Adaptive Sliding Window，简称 ASW）** 路径的专题介绍。
>
> ASW 是 arch35 上 **FixPipe 硬件反量化**路径之一，专为 **非 batch（batchC == 1）** 的伪量化矩阵乘设计。其核心思想是将 M×N 输出平面切分为基本块网格，再以 **宽度为 4 的滑窗** 在 M 方向滑动、配合 **N 方向 zig-zag 蛇形遍历** 提升权重在 L2 Cache 的命中率，并通过 **尾窗口自适应重切分** 保证最后一轮所有核都满载。
>
> 相关源码位置：
> - Kernel 侧：`op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h`（ASW 内核主体）、`op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h`（滑窗块索引计算）
> - Host 侧：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp/.h`（ASW tiling 求解）
> - Tiling 数据：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`（`WeightQuantBatchMatmulV2ASWTilingDataParams`）
> - Tiling Key 约束：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h:588-607`

---

## 1. 路径定位

### 1.1 在五条 Tiling 路径中的位置

arch35 上算子按 `ALGORITHM` × `SUB_ALGORITHM` 两个 tiling key 字段分派到多条路径。ASW 的标识为：

| 字段 | 值 | 含义 |
|---|---|---|
| `SOC_VERSION_TYPE` | `WQBMMV2_SOC_SUPPORT_MMAD_S8S4` (3) | 支持 INT8/INT4 立方体乘累加的 SOC |
| `ALGORITHM` | `WQBMMV2_ALGO_FIXPIPE_ANTIQUANT` (2) | FixPipe 硬件反量化算法 |
| `SUB_ALGORITHM` | `WQBMMV2_SUB_ALGO_ASW` (4) | 自适应滑窗子算法 |
| `KERNEL_TYPE` | `ASCENDC_TPL_AIC_ONLY` | **仅 AIC 参与，AIV 不参与** |

### 1.2 ASW 与 IterBatch 的关系

ASW 与 IterBatch 是同属 FixPipe 硬件反量化算法族的两条兄弟路径，二者共享 tiling 基类（`WeightQuantBatchMatmulV2IterbatchTiling` 继承自 `WeightQuantBatchMatmulV2TilingASW`，见 `iterbatch_tiling.h:23`），区别仅在于 batch 维度处理：

| 路径 | `SUB_ALGORITHM` | 注册优先级 | 适用场景 | batch 处理 |
|---|---|---|---|---|
| **ASW** | `WQBMMV2_SUB_ALGO_ASW` (4) | `ASW_PRIORITY = 10` | `batchC == 1`（单 batch） | 不迭代 batch，直接滑窗 |
| **IterBatch** | `WQBMMV2_SUB_ALGO_ITERATE_BATCH` (6) / `NO_BATCH_OUT` (8) | `ITERBATCH_PRIORITY = 9` | `batchC > 1`（多 batch） | 外层循环遍历 batch，内层复用 ASW 滑窗 |

> **派发关系**：ASW 优先级（10）高于 IterBatch（9）。框架按优先级从高到低依次调用各模板的 `IsCapable()`。IterBatch 的 `IsCapable()`（`iterbatch_tiling.cpp:167-213`）在 `batchX == 1 && batchWeight == 1`（即纯单 batch）时返回 `false`，将单 batch 场景让渡给 ASW；多 batch 场景下 ASW 不拦截（其 `IsCapable` 默认通过但 IterBatch 优先匹配多 batch 特化逻辑），由 IterBatch 接管。二者通过优先级与能力检查实现互补。

Kernel 侧的分发依据 `tiling_->params.batchC`（`adaptive_sliding_window.h:138`）：
- `batchC == 1` → `ComputeBasicOptiLoop()`（纯滑窗）
- `batchC > 1` → `ComputeBmmOptiLoop()`（batch 外循环 + 滑窗内循环）

### 1.3 能力约束

ASW 路径的 Tiling Key 约束（`arch35_tiling_key.h:588-607`）决定了它的能力边界：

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

---

## 2. FixPipe 硬件反量化数据流

ASW 路径的端到端数据流（AIC 内部四管道）：

```
1. MTE2:  GM(weight INT8/INT4) ──▶ L1B
          GM(x FP16/BF16)       ──▶ L1A
2. MTE1:  L1B ──▶ L0B(INT8/INT4)
          L1A ──▶ L0A(FP16/BF16)
3. 配置:  SetQuantScalar(scaleScalar)        // PerTensor
          SetQuantVector(scaleGlobal_[nOff]) // PerChannel
4. MMAD:  L0A(FP16) × L0B(INT8/INT4) ──▶ L0C(INT32)
5. FIXP:  L0C(INT32) × scale ──▶ GM(y FP16/BF16)   // 硬件反量化在此阶段
```

**关键点**：weight **保持低比特**进入 L0B，MMAD 做 `INT8×FP16→INT32` 的混合精度乘累加，反量化（乘 scale）由 FixPipe 硬件在 L0C→GM 输出阶段完成。因此 AIV 完全不参与——`Init()` 与 `Process()` 开头均有 `if ASCEND_IS_AIV { return; }`（`adaptive_sliding_window.h:100-102`、`:135-137`）。

### 2.1 scale 的两种配置方式

`SetMMParaAndCompute()`（`adaptive_sliding_window.h:207-223`）根据反量化粒度配置 scale：

- **PerTensor**：`mm_.SetQuantScalar(block_.offset_.scaleScalar)` —— scale 是标量。Host 侧 tiling 时 `antiquantScale` 被按 64 位整数读取（type-punning，`adaptive_sliding_window.h:118`：`block_.offset_.scaleScalar = *((__gm__ uint64_t*)antiquantScale)`），将 FP16/BF16 scale 的位模式直接写入 FixPipe 硬件寄存器。
- **PerChannel**：`mm_.SetQuantVector(scaleGlobal_[block_.offset_.offsetScale])` —— scale 是沿 N 轴的向量，`offsetScale = nOffset`（`asw_block.h:181`）。

可选 bias：`mm_.SetBias(biasGlobal_[block_.offset_.offsetBias])`（`:217`）。

---

## 3. 核心概念：自适应滑窗

ASW 的「滑窗」是对 M×N 输出平面基本块网格的一种**核间任务划分与遍历顺序**策略。理解它需要先建立基本块网格的概念，再看滑窗如何在该网格上滑动。

### 3.1 基本块网格

Host 侧 tiling 将输出平面 $(M, N)$ 切分为基本块网格（`adaptive_sliding_window_tiling.cpp:71-84`）：

```
                N 方向
            ◀──────────────▶
            baseN   baseN  ... baseN(nTail)
         ┌───────┬───────┬───┬───────┐
   baseM │  (0,0) │  (0,1) │ . │ (0,nCnt-1) │  ◀── mIndex=0
         ├───────┼───────┼───┼───────┤
   baseM │  (1,0) │  (1,1) │ . │ (1,nCnt-1) │  ◀── mIndex=1
         ├───────┼───────┼───┼───────┤
M 方向   │  ...  │  ...  │ . │  ...  │
  ▲      ├───────┼───────┼───┼───────┤
  │ mTail│(mCnt-1,0)│ ... │ . │(mCnt-1,nCnt-1)│ ◀ mIndex=mCnt-1
  │      └───────┴───────┴───┴───────┘
```

- `mCnt = CeilDiv(M, baseM)` —— M 方向基本块数
- `nCnt = CeilDiv(N, baseN)` —— N 方向基本块数
- `totalCnt = mCnt × nCnt` —— 基本块总数
- `mBaseTail = M − (mCnt−1) × baseM` —— M 方向尾块有效行数
- `nBaseTail = N − (nCnt−1) × baseN` —— N 方向尾块有效列数

每个基本块大小为 `baseM × baseN`（尾块除外），由一个核在一次 MMAD 中完成。

### 3.2 滑窗：M 方向的 4 行窗口

`WINDOW_LEN = 4`（`asw_block.h:77`）是滑窗的核心常量。滑窗将 M 方向的 `mCnt` 行按 **每 `mCoreNum` 行一个窗口** 分组：

```
mIndex:  0   1   2   3  │  4   5   6   7  │  8   9  10  11  12  13
       └── 窗口 0 ──┘  └── 窗口 1 ──┘  └───── 尾窗口 ─────┘
        (mCoreNum=4)     (mCoreNum=4)      (mTailCoreNum=6)
```

> 上图 `mCnt=14, mCoreNum=4`：`mainRow=2`（2 个满窗口），`mTailCoreNum=6`。注意尾窗口（6 行）**比满窗口（4 行）更宽**，这是 ASW 的关键设计——见下方说明。

初始化（`asw_block.h:97-99`）：
```cpp
params_.mCoreNum    = Min(WINDOW_LEN, params_.mCnt);              // 窗口内 M 行数，自适应收缩
params_.mainRow     = params_.mCnt / params_.mCoreNum - 1;        // 满窗口数（不含尾窗口）
params_.mTailCoreNum = params_.mCnt - params_.mCoreNum * params_.mainRow; // 尾窗口 M 行数
```

- **满窗口**（`rowIdx < mainRow`）：每个窗口恰好 `mCoreNum` 行，所有满窗口行数相同。
- **尾窗口**（`rowIdx == mainRow`）：行数 `mTailCoreNum`。

> **尾窗口总是「不小于」满窗口**。由公式推导（设 `q = mCnt / mCoreNum`，`r = mCnt % mCoreNum`）：
> - `mainRow = q - 1`
> - `mTailCoreNum = mCnt - mCoreNum × (q-1) = mCoreNum + r`
>
> 即 `mTailCoreNum ∈ [mCoreNum, 2×mCoreNum)`（当 `mainRow ≥ 1` 时）。当 `mCnt` 被 `mCoreNum` 整除时 `r=0`，尾窗口与满窗口等宽；否则尾窗口**更宽**，吸收全部余数。这是刻意设计：尾窗口足够宽才能在 §4.3 的尾块重切分中提供足够的切分余量，避免子块过小。当 `mCnt < 2×mCoreNum`（即 `mainRow=0`）时没有满窗口，全部行归入唯一的尾窗口。

> **为何 `WINDOW_LEN=4`？** 窗口宽度决定了同一 N 列被多少个 M 行复用（§3.3.1 的列优先遍历使 `mCoreNum` 行共享同一 weight 列）。`WINDOW_LEN=4` 是 arch35 平台上 **L2 Cache 容量** 与 **核数利用率** 之间的经验折中：窗口过小（如 1）则 weight 无复用；窗口过大（如 8/16）则单个窗口的基本块数 `mCoreNum × nCnt` 过多，可能超出 L2 热数据驻留量，反而降低命中率。4 行窗口在典型 LLM 推理形状（M~1K、N~2K、baseM=baseN=128）下使每窗口 weight 数据量（`4 × baseN × sizeof(INT8) = 4 × 128 × 1 = 512B` 的 B 列片段）轻松驻留 L2，同时保证 `mCoreNum=4` 个核能在同一轮内并行处理同一 N 列。

> **窗口的本质是索引/遍历序概念，而非同步屏障。** Kernel 主循环（`ComputeBasicOptiLoop`，`:151-163`）是一个无 `SyncAll` 的纯数据并行 for 循环：每轮（round）每个核独立处理一个基本块，核间无显式同步。窗口的作用是**决定线性索引到网格坐标的映射方式**，从而控制基本块的遍历顺序——使得相邻核（相邻 `blockIdx`）在**同一轮内拿到空间上相邻的基本块**（同一 N 列、相近 M 行），从而在同一轮内共享 L2 Cache 中驻留的 weight 数据。一个窗口含 `mCoreNum × nCnt` 个基本块，可能跨越多个 round（当 `mCoreNum × nCnt > usedCoreNum` 时），也可能多个窗口并置于一轮（当 `mCoreNum × nCnt < usedCoreNum` 时）。真正的调度单位是 **round**，不是窗口。

### 3.3 线性索引到 (mIndex, nIndex) 的映射

每个核每轮处理一个基本块。核的全局线性索引（`asw_block.h:104-105`）：

$$
\text{index} = \text{newBlockIdx} + \text{roundIdx} \times \text{usedCoreNum}
$$

其中 `newBlockIdx` 的取值与是否为最后一轮有关（`asw_block.h:104`）：

```cpp
uint64_t newBlockIdx = (roundIdx == params_.round - 1)
                       ? (blockIdx_ / params_.totalTailTile)   // 最后一轮：尾块重切分，totalTailTile 个核共用一个基本块索引
                       : blockIdx_;                             // 非末轮：直接使用物理核编号
```

> **最后一轮的索引压缩**：当尾窗口重切分开启（`totalTailTile > 1`）时，最后一轮每个基本块由 `totalTailTile = mTailTile × nTailTile` 个核分担。因此 `blockIdx` 需先除以 `totalTailTile` 压缩为「逻辑基本块编号」`newBlockIdx`，再叠加轮次偏移得到全局 `index`。这使得末轮的索引映射自动指向被重切分的尾基本块。详见 §4.3。

该线性索引需映射为网格坐标 $(m\text{Index}, n\text{Index})$。映射分满窗口与尾窗口两种情况（`asw_block.h:106-115`）：

**满窗口**（`rowIdx < mainRow`）：
```
rowIdx  = index / nCnt / mCoreNum          // 第几个窗口（M 方向）
mIndex  = rowIdx * mCoreNum + index % mCoreNum   // 窗口内第几行
nIndex  = (index / mCoreNum) % nCnt        // 第几列
```

**尾窗口**（`rowIdx >= mainRow`）：
```
tailIndex = index - mainRow * mCoreNum * nCnt   // 尾窗口内线性索引
mIndex    = mainRow * mCoreNum + tailIndex % mTailCoreNum   // 尾窗口内第几行
nIndex    = (tailIndex / mTailCoreNum) % nCnt   // 第几列
```

> 注意尾窗口使用 `mTailCoreNum` 而非 `mCoreNum` 做模运算，这正是「自适应」的体现——窗口宽度随实际剩余行数收缩。

#### 3.3.1 窗口内遍历顺序：M 快变、N 慢变（列优先）

从映射公式可看出一个关键性质：`index % mCoreNum` 是**快变项**（决定 `mIndex`），`index / mCoreNum` 是**慢变项**（决定 `nIndex`）。这意味着**窗口内按列优先遍历**——固定 N 列，先扫完 `mCoreNum` 行，再前进到下一 N 列：

```
窗口内遍历顺序（mCoreNum=4, nCnt=6）:

     n=0  n=1  n=2  n=3  n=4  n=5
    ┌────┬────┬────┬────┬────┬────┐
m=0 │  0 │  4 │  8 │ 12 │ 16 │ 20 │   ◀── index 序号
m=1 │  1 │  5 │  9 │ 13 │ 17 │ 21 │
m=2 │  2 │  6 │ 10 │ 14 │ 18 │ 22 │
m=3 │  3 │  7 │ 11 │ 15 │ 19 │ 23 │
    └────┴────┴────┴────┴────┴────┘
     ▲ M 快变（内层）         N 慢变（外层）▶
```

即 index 递增顺序为：`(m=0,n=0) → (m=1,n=0) → (m=2,n=0) → (m=3,n=0) → (m=0,n=1) → ...`

**缓存意义**：weight（B 矩阵）按 N 索引，x（A 矩阵）按 M 索引。固定 N 列扫 4 行 M，意味着同一块 B 数据被 4 个不同的 A 行复用——**weight 加载一次、使用 4 次**。由于 weight 是低比特（INT8/INT4）紧凑数据，这种复用在 L1/L2 层面显著减少搬运量。这是 ASW 滑窗设计的**第一级数据局部性**。

> 朴素的行优先遍历（固定 M 扫 N）则相反：每个 N 列只被 1 个 A 行使用，B 数据无复用，L2 命中率低。ASW 选择列优先正是为了避免此问题。

#### 3.3.2 索引映射实例

以 `mCnt=6, nCnt=4, mCoreNum=4` 为例（`mainRow = 6/4 - 1 = 0`，即只有尾窗口，`mTailCoreNum = 6 - 4*0 = 6`）：

| index | rowIdx | 分支 | mIndex | nIndex | zig-zag(rowIdx=0,不反转) |
|---|---|---|---|---|---|
| 0 | 0 | 尾窗口 | 0+0%6=0 | (0/6)%4=0 | (0,0) |
| 1 | 0 | 尾窗口 | 0+1%6=1 | (1/6)%4=0 | (1,0) |
| 5 | 0 | 尾窗口 | 0+5%6=5 | (5/6)%4=0 | (5,0) |
| 6 | 0 | 尾窗口 | 0+6%6=0 | (6/6)%4=1 | (0,1) |
| 23 | 0 | 尾窗口 | 0+23%6=5 | (23/6)%4=3 | (5,3) |

> 此例 `mainRow=0` 说明所有行都在尾窗口中（因为 `mCnt=6 < 2×WINDOW_LEN=8`，满窗口数为 0）。这正是自适应窗口的体现：当 M 方向基本块不足以填满两个满窗口时，全部归入一个尾窗口处理。

以 `mCnt=10, nCnt=3, mCoreNum=4` 为例（`mainRow = 10/4 - 1 = 1`，`mTailCoreNum = 10 - 4*1 = 6`）：

| index | rowIdx | 分支 | mIndex | nIndex | zig-zag nIndex |
|---|---|---|---|---|---|
| 0 | 0 | 满窗口 | 0\*4+0=0 | (0/4)%3=0 | rowIdx=0, 不反转 → 0 |
| 11 | 0 | 满窗口 | 0\*4+3=3 | (11/4)%3=2 | rowIdx=0 → 2 |
| 12 | 1 | 尾窗口 | 1\*4+0=4 | (0/6)%3=0 | rowIdx=1, **反转** → 3-1-0=2 |
| 17 | 1 | 尾窗口 | 4+5%6=9 | (5/6)%3=0 | rowIdx=1 → 2 |
| 18 | 1 | 尾窗口 | 4+6%6=4 | (6/6)%3=1 | rowIdx=1 → 3-1-1=1 |

> 注意 index=12 处窗口从满窗口(rowIdx=0)切换到尾窗口(rowIdx=1)，zig-zag 开始生效（奇数 rowIdx 反转 N）。满窗口含 `mCoreNum × nCnt = 4×3 = 12` 个基本块（index 0~11），尾窗口含 `mTailCoreNum × nCnt = 6×3 = 18` 个（index 12~29）。

### 3.4 N 方向 zig-zag 蛇形遍历

`asw_block.h:117-119` 的关键两行：
```cpp
if (rowIdx & 1) {
    params_.nIndex = params_.nCnt - 1 - params_.nIndex;
}
```

**奇数窗口行（`rowIdx` 为奇数）反转 N 方向**，形成蛇形（zig-zag）遍历。注意 `rowIdx` 是**窗口行号**（每 `mCoreNum × nCnt` 个基本块为一个窗口行），而非 M 行号——即同一个窗口内的所有基本块 N 方向一致，反转只发生在**窗口之间**：

```
窗口行0 (偶数, N正向):  n=0 → n=1 → n=2 → ... → n=nCnt-1
                                                          │ (N 边界相邻)
窗口行1 (奇数, N反向):  n=nCnt-1 → ... → n=2 → n=1 → n=0
                                                          │
窗口行2 (偶数, N正向):  n=0 → n=1 → ... → n=nCnt-1
```

每个窗口行内的遍历仍是 §3.3.1 的列优先（M 快变、N 慢变），zig-zag 只改变 N 的**整体推进方向**。

**目的——第二级数据局部性**：当核完成窗口行 $r$ 的最后一列（N 方向边界 `nCnt-1` 或 `0`）后，下一个窗口行 $r+1$ 从**同一 N 边界**开始反向遍历。这样 weight 的 N 端数据仍在 L2 Cache 中「热」着，相邻窗口间无需重新从 GM 加载，**显著提升 L2 命中率**。

> **两级局部性总结**：ASW 的缓存优化由两个层级构成：
> 1. **窗口内（列优先遍历）**：固定 N 列扫 `mCoreNum` 行 M，weight 数据在 L1/L2 被 `mCoreNum` 次复用（§3.3.1）。
> 2. **窗口间（zig-zag 蛇形）**：相邻窗口行从同一 N 边界出发，weight 的 N 端数据在 L2 中保持热度，避免跨窗口的冷加载（§3.4）。
>
> 这是 ASW 区别于朴素行优先遍历的核心优化。朴素遍历既无窗口内复用、也无窗口间 N 边界衔接，L2 命中率显著低于 ASW。

---

## 4. 自适应机制详解

ASW 中的「自适应」体现在三个层面，均由 Host tiling 在运行时根据实际形状动态决定：

### 4.1 自适应窗口宽度

```cpp
params_.mCoreNum = Min(WINDOW_LEN, params_.mCnt);   // asw_block.h:97
```

- 当 `mCnt >= 4`：窗口宽度固定为 `WINDOW_LEN=4`。
- 当 `mCnt < 4`（M 较小，基本块少于 4 行）：窗口宽度收缩为 `mCnt`，避免分配不存在的行。

### 4.2 自适应尾窗口行数

```cpp
params_.mainRow      = params_.mCnt / params_.mCoreNum - 1;        // asw_block.h:98
params_.mTailCoreNum = params_.mCnt - params_.mCoreNum * params_.mainRow; // asw_block.h:99
```

尾窗口行数 `mTailCoreNum = mCoreNum + (mCnt % mCoreNum)`，因此 `mTailCoreNum ∈ [mCoreNum, 2×mCoreNum)`（当 `mainRow ≥ 1`）。例如 `mCnt=14, mCoreNum=4`：`mainRow=14/4-1=2`（两个满窗口各 4 行），`mTailCoreNum=14-4×2=6`（尾窗口 6 行，比满窗口更宽）。当 `mCnt % mCoreNum == 0` 时（如 `mCnt=8, mCoreNum=4`），`mTailCoreNum=mCoreNum=4`，尾窗口与满窗口等宽。

尾窗口在索引映射（§3.3）和尾块重切分（§4.3）中均使用 `mTailCoreNum` 而非 `mCoreNum` 做模运算，确保正确性。

### 4.3 自适应尾窗口重切分（Tail Re-split）

这是 ASW 最精巧的自适应机制。当基本块总数不能被核数整除时，最后一轮（`roundIdx == round-1`）的 `tailWinBlockCnt` 个基本块不足以填满所有核。为避免核空闲，Host tiling 将每个尾基本块**再细分为 `mTailTile × nTailTile` 个子块**，让更多核参与。

#### 4.3.1 Host 侧求解 mTailTile / nTailTile

`CalcTailBasicBlock()`（`adaptive_sliding_window_tiling.cpp:148-175`）：

```cpp
auto& preSplitValid  = adaptiveWin_.mTail >= adaptiveWin_.nTail ? mTile : nTile; // 主切方向
auto& secSplitValid  = adaptiveWin_.mTail >= adaptiveWin_.nTail ? nTile : mTile; // 次切方向
while (CalUsedCoreNum(preSplit + 1, secSplit) <= compileInfoPtr_->aicNum) {
    preSplit += 1;
    if (IsValidWeighNzTailSplit(preSplit, true))  preSplitValid = preSplit;
    if (CalUsedCoreNum(preSplit, secSplit + 1) <= compileInfoPtr_->aicNum) {
        secSplit += 1;
        if (IsValidWeighNzTailSplit(secSplit, false)) secSplitValid = secSplit;
    }
}
```

策略要点：
1. **主切方向选择较大尾块**：`mTail >= nTail` 时优先切 M（`mTile`），否则优先切 N（`nTile`）。较大方向的余量更充足，子块不会过小。
2. **贪心扩张**：交替尝试增加 `preSplit` 和 `secSplit`，直到核数用尽（`<= aicNum`）。
3. **NZ 对齐校验**：`IsValidWeighNzTailSplit()`（`:177-186`）对 NZ weight 的 N 方向切分做 32B 对齐校验（虽然 ASW 路径 `IS_WEIGHT_NZ=0` 恒成立，该校验仍保留以服务继承的 IterBatch）。

#### 4.3.2 Kernel 侧尾窗口子块计算

`UpdateBlockParams()`（`asw_block.h:122-152`）在最后一轮执行子块切分：

```cpp
if (roundIdx == params_.round - 1) {
    // 1. block 索引重映射：尾窗口每个基本块由 totalTailTile 个核分担
    uint64_t newBlockIdx = (roundIdx == params_.round - 1)
                           ? (blockIdx_ / params_.totalTailTile) : blockIdx_;   // asw_block.h:104
    // 2. 子块切分粒度
    uint64_t singleCoreMSplit = (singleCoreM + mTailTile - 1) / mTailTile;      // :130
    uint64_t singleCoreNSplit = (singleCoreN + nTailTile - 1) / nTailTile;      // :131
    // 3. 子块在基本块内的坐标
    uint64_t mSplitIdx = (blockIdx_ % totalTailTile) % mTailTile;               // :132
    uint64_t nSplitIdx = (blockIdx_ % totalTailTile) / mTailTile;               // :133
    // 4. 子块地址偏移
    params_.mSplitAddrOffset = mSplitIdx * singleCoreMSplit;                    // :134
    params_.nSplitAddrOffset = nSplitIdx * singleCoreNSplit;                    // :135
    // 5. 越界核置零（singleCoreM/N=0 后 ComputeBasicOptiLoop 会 continue 跳过）  // :136-140
    // 6. 裁剪子块实际尺寸（处理子块尾块）                                       // :141-150
}
```

`totalTailTile = mTailTile × nTailTile`（`asw_block.h:95`）。最后一轮每个物理核的 `blockIdx` 先除以 `totalTailTile` 得到所属基本块，再用模运算得到基本块内子块坐标。若子块偏移超出基本块边界，`singleCoreM/N` 置 0，`ComputeBasicOptiLoop()` 中 `if (singleCoreM == 0 || singleCoreN == 0) { continue; }`（`:155-157`）跳过该核。

### 4.4 边界场景与退化情况

ASW 的自适应设计需正确处理多种边界形状。下表列出关键退化场景及其行为：

| 场景 | 条件 | 行为 | 代码依据 |
|---|---|---|---|
| **M 极小** | `mCnt < WINDOW_LEN`（即 `mCnt ∈ {1,2,3}`） | `mCoreNum = mCnt`，窗口收缩为全部行；`mainRow = mCnt/mCnt - 1 = 0`，无满窗口，全部归入尾窗口 | `asw_block.h:97-99` |
| **M 恰好整除** | `mCnt % mCoreNum == 0` | `mTailCoreNum = mCoreNum`，尾窗口与满窗口等宽；`mainRow = mCnt/mCoreNum - 1` | `asw_block.h:98-99` |
| **单轮无尾块** | `totalBlockCnt % aicNum == 0` | `tailWinBlockCnt = 0`，`CalcTailBasicBlock()` 直接返回（`:150-152`），`mTailTile = nTailTile = 1`，无重切分 | `tiling cpp:150-152` |
| **单轮有尾块** | `totalBlockCnt < aicNum`（`totalWinCnt == 1` 且 `tailWinBlockCnt > 0`） | `CalUsedCoreNum()` 返回 `tailWinBlockCnt × mTailTile × nTailTile`（而非 `aicNum`），只启用所需核数 | `tiling cpp:188-195` |
| **多轮** | `totalWinCnt > 1` | `CalUsedCoreNum()` 返回 `aicNum`（全核），每轮满载；末轮按 `tailWinBlockCnt` 重切分 | `tiling cpp:190-191` |
| **N 为 1** | `nCnt = 1` | 窗口退化为单列，zig-zag 无实际效果（`nCnt - 1 - nIndex = 0`），但逻辑正确 | `asw_block.h:118` |
| **尾块无重切分** | `mTailTile == 1 && nTailTile == 1` | `UpdateBlockParams()` 在 `:126-128` 提前返回，跳过子块切分逻辑 | `asw_block.h:126-128` |
| **子块越界** | 末轮 `mSplitAddrOffset >= singleCoreM` 或 `nSplitAddrOffset >= singleCoreN` | `singleCoreM/N` 置 0，主循环 `continue` 跳过 | `asw_block.h:136-140` |

> **`mCnt < 2 × WINDOW_LEN` 的特殊情况**：当 `mCnt ∈ {4,5,6,7}` 时，`mainRow = mCnt/4 - 1 = 0`（满窗口数为 0），所有基本块都在尾窗口中。此时 zig-zag 不生效（`rowIdx` 恒为 0，偶数不反转），但列优先遍历仍提供窗口内的 weight 复用。这是合理的退化——当 M 方向基本块不足以构成两个窗口行时，蛇形遍历无意义。

---

## 5. Host 侧 Tiling 求解

`WeightQuantBatchMatmulV2TilingASW`（`adaptive_sliding_window_tiling.h:58`）继承自 `WeightQuantBatchMatmulV2Tiling`，注册优先级 `ASW_PRIORITY = 10`（`adaptive_sliding_window_tiling.cpp:37`、`:402`）。

### 5.1 Tiling 流程

`DoOpTiling()`（`:39-50`）四步：

```
1. InstantiateTilingData()  ── 分配 WeightQuantBatchMatmulV2ASWTilingDataParams
2. AnalyseSlidingWinInfo()  ── 滑窗信息分析（基本块 + 尾窗口）
3. CalL1Tiling()            ── L1/L0 tiling 求解
4. SetTilingData() + SetBatchParams() ── 写入 tiling data
```

随后框架调用 `DoLibApiTiling()`（填充 `TCubeTiling`）、`GetWorkspaceSize()`、`PostTiling()`。

### 5.2 基本块计算（CalcBasicBlock）

`CalcBasicBlock()`（`:86-117`）计算 `baseM/baseN/baseK`，遵循双重对齐原则：

| 原则 | 约束 | 来源 |
|---|---|---|
| 原则1（L1 层） | x1/x2 在 L1 上为 NZ 排布，内轴 32B 对齐，外轴 16 对齐 | L1 数据搬运 |
| 原则2（L0 层） | baseM/baseN 关于 16 对齐，baseK 关于 32B 对齐 | L0A/L0B 加载 |

由于伪量化 `sizeof(x1Dtype) ≤ 2`、`sizeof(x2Dtype) ≤ 1`，满足原则1时间接满足原则2，故对齐计算合理（`:91-97` 注释）。

- `baseM = min(M, 128)`，按 `transA` 选择对齐粒度（`CUBE_BLOCK=16` 或 dtype 相关 32B 对齐）
- `baseN = min(N, 128)`，按 `transB` 选择对齐粒度
- `baseK = CeilAlign(minK, maxAlignSize)`，`minK` 取 dtype 感知形状与 K 的最小值，`maxAlignSize` 取 A/B dtype 的最大 32B 对齐

> `GetShapeWithDataType()`（`:119-127`）对 4-bit 类型（INT4/FP4）做 `shapeSize × 2` 折算，因 4-bit 元素需按 8-bit 边界对齐。

### 5.3 滑窗信息分析（AnalyseSlidingWinInfo）

`:71-84` 计算滑窗的全部描述量：

```cpp
mBlockCnt      = CeilDiv(M, baseM);
nBlockCnt      = CeilDiv(N, baseN);
totalBlockCnt  = mBlockCnt * nBlockCnt;
mTail          = M - (mBlockCnt - 1) * baseM;        // M 尾块有效行
nTail          = N - (nBlockCnt - 1) * baseN;        // N 尾块有效列
totalWinCnt    = CeilDiv(totalBlockCnt, aicNum);     // 最大轮数（= kernel 侧 round）
tailWinBlockCnt = totalBlockCnt % aicNum;            // 尾窗口基本块数
```

`AdaptiveSlidingWindow` 结构体（`adaptive_sliding_window_tiling.h:23-37`）汇总这些字段，其中 `useTailWinLogic=true` 默认开启尾窗口重切分。

### 5.4 核数计算（CalUsedCoreNum）

`:188-200` 有两个重载：

```cpp
// 无参版：决定整体 usedCoreNum
uint32_t CalUsedCoreNum() const {
    if (totalWinCnt > 1 || tailWinBlockCnt == 0) return aicNum;       // 多轮或无尾块 → 全核
    return tailWinBlockCnt * mTailTile * nTailTile;                    // 单轮有尾块 → 尾窗口重切分核数
}
// 带参版：尾窗口重切分搜索时预估核数
uint32_t CalUsedCoreNum(uint32_t mTile, uint32_t nTile) const {
    return mTile * nTile * tailWinBlockCnt;
}
```

- **多轮**（`totalWinCnt > 1`）：每轮用满 `aicNum` 个核。
- **单轮无尾块**（`tailWinBlockCnt == 0`，即 totalBlockCnt 恰为 aicNum 整数倍）：用满 `aicNum`。
- **单轮有尾块**：尾块重切分后用 `tailWinBlockCnt × mTailTile × nTailTile` 个核。

### 5.5 L1 Tiling（CalL1Tiling / CalL1TilingDepth / CalStepKs）

`CalL1Tiling()`（`:202-232`）：
- `singleCoreM/N = min(M/N, baseM/baseN)`、`singleCoreK = K`（单核覆盖完整 K）
- `stepM = stepN = 1`（单核单步，因 ASW 每核只处理一个基本块）
- `dbL0c`：若 `baseM × baseN × 4 × 2 ≤ l0cSize` 且 `CheckAntiQuantScale(baseN, 2)` 通过则双缓冲（2），否则单缓冲（1）
- 预留 bias/scale 的 L1 空间后，剩余空间交给 `CalL1TilingDepth()`

`CalL1TilingDepth()`（`:234-250`）：
$$
\text{depthA1} = \frac{\text{leftL1Size}}{2 \times \text{sizeof}(baseM \times baseK, aDtype)}, \quad
\text{depthB1} = \frac{\text{leftL1Size}}{2 \times \text{sizeof}(baseN \times baseK, bDtype)}
$$
注释（`:236-242`）证明 `depthA1/B1 ≥ 2` 恒成立（只要 `L1Size ≥ 129.5K`，硬件显然满足）。

`CalStepKs()`（`:252-273`）：
- `stepKa = depthA1 / 2`、`stepKb = depthB1 / 2`（DB_SIZE=2）
- 若 `stepK × baseK > K`，则 `stepK = CeilDiv(K, baseK)`（K 不足时收缩）
- **协调 stepKa/stepKb**：令较大者整除较小者（`:264-269`），保证 L0A/L0B 的 K 步进一致，避免 MMAD 等待
- 反推 `depthA1 = stepKa × 2`、`depthB1 = stepKb × 2`

`CheckAntiQuantScale()`（`:275-280`）：`baseN ≤ 512`（dbL0c=1）或 `baseN ≤ 256`（dbL0c=2），约束 PerChannel scale 向量在 L0C 双缓冲下的容量。

### 5.6 TilingData 结构

`WeightQuantBatchMatmulV2ASWTilingDataParams`（`arch35_tiling_data.h:87-95`）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `hasBias` | uint32 | 预留（当前不支持 bias 场景） |
| `mTailTile` | uint32 | 尾窗口 M 方向重切粒度 |
| `nTailTile` | uint32 | 尾窗口 N 方向重切粒度 |
| `reserved1` | uint32 | 对齐保留 |
| `matmulTiling` | `TCubeTiling` | Matmul 库 tiling 参数（M/N/Ka/Kb/baseM/baseN/baseK/depthA1/B1/stepK*/dbL0*/iterateOrder 等） |
| `params` | `WeightQuantBatchMatmulV2BatchParams` | batch 维度参数（batchA/B/C 1-4、biasWithBatch） |

`SetTilingData()`（`:282-287`）写入 `hasBias/mTailTile/nTailTile`；`SetBatchParams()`（`:289-307`）写入 batch 参数；`DoLibApiTiling()`（`:309-353`）填充 `TCubeTiling`，其中 `dbL0A=dbL0B=2`（L0A/L0B 双缓冲恒开），`dbL0C` 由 `CheckAntiQuantScale` 决定。

### 5.7 Workspace 与 PostTiling

- `GetWorkspaceSize()`（`:355-361`）：固定 `WORKSPACE_SIZE = 16MB`（asc 最低要求）。
- `PostTiling()`（`:363-378`）：校验 tiling data 8 字节对齐，`memcpy_s` 拷入 raw tiling data，`SetBlockDim(usedCoreNum)` 设置核数。

### 5.8 Tiling Key 构造

`GetTilingKey()`（`:380-401`）用 16 字段模板拼装 tiling key，ASW 固定字段：
- `algorithmSubCategory_ = ASW` → `subAlgorithm = 4`
- `mte2Config_ = MTE2_INNER_SIZE_512_BUF_NUM_2` → `templateCustom = 0`

---

## 6. Kernel 侧执行流程

### 6.1 ASW 内核类

`WeightQuantBatchMatmulV2ASWKernel`（`adaptive_sliding_window.h:62-93`）模板参数：

```cpp
template <typename xType, typename wType, typename biasType, typename yType,
          bool aTrans, bool bTrans,
          QuantType antiQuantType, bool hasAntiQuantOffset, QuantType quantType>
```

成员：
- `mm_`：`MatmulImpl<aType, bType, cType, biasMatmulType, MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG>`（`:92`）
- `block_`：`WeightQuantBmmAswBlock`（滑窗块，`:86`）
- `aGlobal_/bGlobal_/cGlobal_/biasGlobal_/scaleGlobal_`：GM 张量

`MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG = GetMDLConfig(false, false, 0, false, false, false, true)`（`:59`）：**无预加载**（第 3 参数 preloadCount=0）、**开启 unit flag**（最后一参数 true）。无预加载是因为 ASW 每核每轮处理一个独立基本块，无需跨块预取。

### 6.2 主循环（ComputeBasicOptiLoop）

`Process()`（`:133-146`）按 `batchC` 分流，单 batch 时调用 `ComputeBasicOptiLoop()`（`:148-164`）：

```cpp
for (uint64_t roundIndex = 0; roundIndex < block_.params_.round; ++roundIndex) {
    block_.UpdateBasicIndex(roundIndex);     // 1. 线性索引 → (mIndex, nIndex) + zig-zag
    block_.UpdateBlockParams(roundIndex);    // 2. 计算 singleCoreM/N（尾轮含子块切分）
    if (singleCoreM == 0 || singleCoreN == 0) continue;   // 3. 跳过越界核
    mm_.SetSingleShape(singleCoreM, singleCoreN, Ka);     // 4. 设置单核形状
    block_.CalcGMOffset<aTrans, bTrans, ND>();            // 5. 计算 GM 偏移
    SetMMParaAndCompute();                                // 6. 配置 scale/bias 并计算
}
```

每轮的六步对应 §3-§4 的滑窗逻辑。`round = CeilDiv(totalCnt, usedCoreNum)`（`asw_block.h:96`），即每核需执行的轮数。

> **无核间同步**：主循环内不含任何 `SyncAll`/`SyncAllBlock` 调用——每个核独立遍历自己的 `round` 轮，核间无需等待。这是安全的，因为每个基本块只被唯一一个核处理（由线性索引保证），输出区域不重叠。ASW 的「滑窗」纯粹是索引计算，不引入同步开销。`unit flag`（`MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG` 最后一参数 true）用于 MMAD 内部的流水线推进，而非核间同步。

### 6.3 Batch 循环（ComputeBmmOptiLoop）

`batchC > 1` 时调用 `ComputeBmmOptiLoop()`（`:167-205`）。它按 batch 维度 `b1/b2/b3/b4` 四层嵌套遍历，每层计算 C/A/B 的 batch 偏移并考虑广播比（`multiA1C1 = batchA1 / batchC1` 等），最内层调用 `ComputeBasicOptiLoop()` 复用滑窗逻辑。

广播语义：当 `batchA > batchC` 时（`multiA1C1 > 1`），A 在该 batch 维度广播，多个 C batch 共用同一 A batch 数据。偏移计算（`:185-198`）：
```
batchA1Offset = b1Index * batchA2A3A4 * multiA1C1   // A 偏移按广播比放大
batchC1Offset = b1Index * batchC2C3C4               // C 偏移不放大
```

每个 batch 组合开始前 `block_.ResetAddressOffsets()`（`:199`、`asw_block.h:154-158`）清零子块偏移，确保滑窗从基本块边界重新开始。

---

## 7. GM 偏移计算

`CalcGMOffset()`（`asw_block.h:160-188`）根据 `(mIndex, nIndex)` 和子块偏移计算各张量的 GM 偏移：

```
mOffset = mIndex * baseM + mSplitAddrOffset     // :163
nOffset = nIndex * baseN + nSplitAddrOffset     // :164
```

| 张量 | 偏移公式 | 转置处理 |
|---|---|---|
| A (offsetA) | `aTrans ? mOffset : mOffset × Ka`（`:165-169`） | 转置时 A 按 [Ka, M] 行主存，偏移即 mOffset；非转置按 [M, Ka]，偏移乘 Ka |
| B (offsetB) | `bTrans ? nOffset × Kb : nOffset`（`:172-176`） | 转置时 B 按 [Kb, N]，偏移乘 Kb；非转置按 [N, Kb]，偏移即 nOffset |
| C (offsetC) | `mOffset × N + nOffset`（`:179`） | 输出始终 [M, N] 行主存 |
| scale (offsetScale) | `nOffset`（`:181`） | PerChannel scale 沿 N |
| bias (offsetBias) | `nOffset`（+ batchCOffset×N if biasWithBatch）（`:183-186`） | bias 沿 N，可选带 batch |

所有偏移再叠加 batch 偏移：`offsetA += batchAOffset × M × Ka`（`:170`）、`offsetB += batchBOffset × N × Kb`（`:177`）、`offsetC += batchCOffset × M × N`（`:180`）。

---

## 8. 编译期特化

Kernel 主入口 `weight_quant_batch_matmul_v2.cpp:292-451` 用 `if constexpr` 链为 ASW 路径的 **18 种字段组合** 各自实例化一个模板特化。组合维度：

- `TRANS_A` × `TRANS_B`：4 种（NN/NT/TN/TT），其中 NN/NT/TN 各支持 PerTensor+PerChannel、有无 bias
- `ANTIQUANT_TYPE`：PerTensor / PerChannel
- `HAS_BIAS`：0 / 1

每个特化调用宏 `INVOKE_WEIGHT_QUANT_BMM_OP_ASW_IMPL`（`:118-126`），从 tiling 数据反序列化 `WeightQuantBatchMatmulV2ASWTilingDataParams` 并实例化 `WeightQuantBatchMatmulV2ASWKernel`。

> 详见 [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)。

---

## 9. 端到端执行示例

### 9.1 形状与基本块

以 `M=1024, N=2048, K=4096, baseM=baseN=128, aicNum=20` 为例：

**基本块网格**：`mCnt=8, nCnt=16, totalCnt=128`

**滑窗划分**（`WINDOW_LEN=4`）：
```
mCoreNum    = min(4, 8) = 4
mainRow     = 8 / 4 - 1 = 1        // 1 个满窗口（mIndex 0-3）
mTailCoreNum = 8 - 4*1 = 4          // 尾窗口也是 4 行（mIndex 4-7）
```

### 9.2 轮数与核数

`round = CeilDiv(128, 20) = 7`，每核 7 轮，前 6 轮满载（20 核 × 6 = 120 块），第 7 轮 8 块。

由于 `totalWinCnt = 7 > 1`，`CalUsedCoreNum()` 返回 `aicNum = 20`（全核），`SetBlockDim(20)`。

**尾窗口重切分**：`tailWinBlockCnt = 128 % 20 = 8`。`CalcTailBasicBlock()` 搜索 `mTile×nTile` 使 `8 × mTile × nTile ≤ 20`：
- `mTail = 1024 - 7×128 = 128`，`nTail = 2048 - 15×128 = 128`，`mTail >= nTail` → 主切 M 方向
- `preSplit=2, secSplit=1`：`CalUsedCoreNum(2,1) = 2×1×8 = 16 ≤ 20` ✓ → `mTile=2`
- `preSplit=2, secSplit=2`：`CalUsedCoreNum(2,2) = 2×2×8 = 32 > 20` ✗
- `preSplit=3, secSplit=1`：`CalUsedCoreNum(3,1) = 3×1×8 = 24 > 20` ✗ → 退出

故 `mTailTile=2, nTailTile=1`，`totalTailTile=2`，尾轮用 16 核处理 8 个基本块（每块切 2 个 M 子块，每子块 64 行）。

### 9.3 索引映射追踪

**第 0 轮**（`roundIdx=0`，非末轮，`newBlockIdx = blockIdx`）：

| blockIdx | index | rowIdx | 分支 | mIndex | nIndex | zig-zag | 实际 (mIndex, nIndex) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 满窗口 | 0\*4+0=0 | (0/4)%16=0 | 偶,不反转 | (0, 0) |
| 1 | 1 | 0 | 满窗口 | 0\*4+1=1 | (1/4)%16=0 | 偶 | (1, 0) |
| 3 | 3 | 0 | 满窗口 | 0\*4+3=3 | (3/4)%16=0 | 偶 | (3, 0) |
| 4 | 4 | 0 | 满窗口 | 0\*4+0=0 | (4/4)%16=1 | 偶 | (0, 1) |
| 19 | 19 | 0 | 满窗口 | 0\*4+3=3 | (19/4)%16=4 | 偶 | (3, 4) |

> 第 0 轮的 20 个核覆盖 index 0~19，全部在满窗口（rowIdx=0），N 方向不反转。核 0~3 处理 n=0 列的 4 行，核 4~7 处理 n=1 列，以此类推——同一列的 4 行由 4 个相邻核并行处理，共享 weight B[n] 数据。

**第 6 轮（末轮）**（`roundIdx=6`，`newBlockIdx = blockIdx / 2`）：

| blockIdx | newBlockIdx | index | rowIdx | mIndex | nIndex(反转前) | zig-zag | 子块 mSplitIdx | 实际位置 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 120 | 1 | 4+0=4 | (56/4)%16=14 | 奇→1 | 0 | (m=4, n=1) 子块0 |
| 1 | 0 | 120 | 1 | 4 | 14→1 | — | 1 | (m=4, n=1) 子块1 |
| 2 | 1 | 121 | 1 | 5 | 14→1 | — | 0 | (m=5, n=1) 子块0 |
| 14 | 7 | 127 | 1 | 7 | 15→0 | — | 0 | (m=7, n=0) 子块0 |
| 15 | 7 | 127 | 1 | 7 | 15→0 | — | 1 | (m=7, n=0) 子块1 |
| 16 | 8 | 128 | 2→1 | 4 | (64/4)%16=0→15 | 奇 | 0 | (m=4, n=15) 子块0 ⚠重复 |
| 17 | 8 | 128 | 2→1 | 4 | 0→15 | — | 1 | (m=4, n=15) 子块1 ⚠重复 |
| 18 | 9 | 129 | 2→1 | 5 | 0→15 | — | 0 | (m=5, n=15) 子块0 ⚠重复 |
| 19 | 9 | 129 | 2→1 | 5 | 0→15 | — | 1 | (m=5, n=15) 子块1 ⚠重复 |

> 末轮 index=120~127 对应 8 个尾基本块，经 `mTailTile=2` 重切后由 16 个核（blockIdx 0~15）分担。blockIdx 16~19 的 `newBlockIdx=8~9` 产生 index=128~129，超出 `totalCnt=128`。由于索引映射使用模运算（`%nCnt`、`%mTailCoreNum`），这些超限索引会**回绕**到网格内的有效坐标——但对应的基本块已在第 3 轮（index 64~65）计算过。因此这 4 个核执行的是**幂等重复计算**（相同输入写出相同结果），不会破坏正确性，仅浪费末轮 20% 的算力。这是 ASW 选择「全核启动 + 模运算回绕」而非「末轮动态收缩核数」的设计折中——简化调度逻辑，代价是末轮少量冗余。

### 9.4 zig-zag 效果

窗口行 0（mIndex 0-3）N 正向遍历 0→15，窗口行 1（mIndex 4-7）N 反向遍历 15→0。当窗口行 0 的最后一个核处理完 (m=3, n=15) 后，窗口行 1 的第一个核从 (m=4, n=15) 开始——weight B 的 n=15 列数据仍在 L2 中「热」着，无需从 GM 重新加载。

---

## 10. 关键源码索引

### 10.1 Kernel 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window.h` | ASW 内核类 `WeightQuantBatchMatmulV2ASWKernel` | `:62-93` |
| 同上 | `Init` / `Process`（AIV 早退） | `:96-108` / `:133-146` |
| 同上 | `ComputeBasicOptiLoop`（单 batch 滑窗主循环） | `:148-164` |
| 同上 | `ComputeBmmOptiLoop`（多 batch 外循环） | `:167-205` |
| 同上 | `SetMMParaAndCompute`（scale/bias 配置 + MMAD） | `:207-223` |
| 同上 | `scaleScalar` uint64 type-punning | `:118` |
| 同上 | MatmulConfig `MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG` | `:59` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_asw_block.h` | `WeightQuantBmmAswBlock` 滑窗块 | `:60-79` |
| 同上 | `WINDOW_LEN=4` 常量 | `:77` |
| 同上 | `Init`（mCnt/nCnt/round/mCoreNum/mainRow/mTailCoreNum） | `:81-100` |
| 同上 | `UpdateBasicIndex`（线性索引→网格坐标 + zig-zag） | `:102-120` |
| 同上 | `UpdateBlockParams`（尾窗口子块切分） | `:122-152` |
| 同上 | `CalcGMOffset`（GM 偏移计算） | `:160-188` |

### 10.2 Host 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.h` | `AdaptiveSlidingWindow` 结构体 | `:23-37` |
| 同上 | `WeightQuantBatchMatmulV2TilingASW` 类 | `:58-101` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_tiling.cpp` | `DoOpTiling` 四步流程 | `:39-50` |
| 同上 | `AnalyseSlidingWinInfo`（滑窗信息分析） | `:71-84` |
| 同上 | `CalcBasicBlock`（baseM/N/K 对齐计算） | `:86-117` |
| 同上 | `CalcTailBasicBlock`（尾窗口重切分搜索） | `:148-175` |
| 同上 | `IsValidWeighNzTailSplit`（NZ 尾切分校验） | `:177-186` |
| 同上 | `CalUsedCoreNum`（核数决策） | `:188-200` |
| 同上 | `CalL1Tiling` / `CalL1TilingDepth` / `CalStepKs` | `:202-273` |
| 同上 | `CheckAntiQuantScale`（scale 容量约束） | `:275-280` |
| 同上 | `DoLibApiTiling`（填充 TCubeTiling） | `:309-353` |
| 同上 | `GetTilingKey`（16 字段拼装） | `:380-401` |
| 同上 | `REGISTER_TILING_TEMPLATE`（注册，优先级 10） | `:402` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.h` | `WeightQuantBatchMatmulV2IterbatchTiling` 继承 ASW | `:23` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_iterbatch_tiling.cpp` | `IsCapable`（多 batch 能力检查） | `:167-213` |
| 同上 | `GetTilingKey`（ITERATE_BATCH / NO_BATCH_OUT 分支） | `:215-244` |
| 同上 | `REGISTER_TILING_TEMPLATE`（注册，优先级 9） | `:245` |

### 10.3 Tiling 数据与约束

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `WeightQuantBatchMatmulV2ASWTilingDataParams` | `:86-95` |
| 同上 | `WeightQuantBatchMatmulV2BatchParams` | `:66-84` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | ASW 路径 Tiling Key 约束（AIC_ONLY） | `:588-607` |

---

## 11. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `WINDOW_LEN` | 4 | `asw_block.h:77` | 滑窗宽度（M 方向行数） |
| `CUBE_BLOCK` | 16 | tiling cpp `:27` | L0 立方体对齐块 |
| `L1_ALIGN_SIZE` | 32 | tiling cpp `:28` | L1 对齐字节数 |
| `CUBE_REDUCE_BLOCK` | 32 | tiling cpp `:29` | K 方向 reduce 对齐 |
| `BASIC_BLOCK_SIZE_128` | 128 | tiling cpp `:30` | baseM/N 上限 |
| `BASIC_BLOCK_SIZE_256/512` | 256/512 | tiling cpp `:31-32` | dbL0c scale 约束上限 |
| `DB_SIZE` | 2 | tiling cpp `:34` | 双缓冲倍数 |
| `DATA_SIZE_L0C` | 4 | tiling cpp `:35` | L0C 元素大小（INT32） |
| `WORKSPACE_SIZE` | 16MB | tiling cpp `:36` | workspace 最低要求 |
| `ASW_PRIORITY` | 10 | tiling cpp `:37` | ASW tiling 模板注册优先级 |
| `ITERBATCH_PRIORITY` | 9 | iterbatch tiling cpp `:31` | IterBatch tiling 模板注册优先级（低于 ASW） |
| `MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG` | — | `adaptive_sliding_window.h:59` | 无预加载 + unit flag 的 MatmulConfig |

---

## 12. 相关文档

- [arch35 总览介绍](arch35_overview.md)——算子公式、反量化原理、硬件层级、五条 Tiling 路径总览。
- [arch35 反量化（AntiQuant）详细介绍](arch35_antiquant.md)——两条反量化算法、FixPipe 配置、各 dtype cast 路径。
- [arch35 FixPipe 详细介绍](arch35_fixpipe.md)——FixPipe 管道、L0C→GM 输出、`SetQuantScalar/SetQuantVector`。
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)——L0 驱动、dbL0A/B/C、stepK。
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)——L1 缓冲布局、depthA1/B1、双缓冲。
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)——L2 cache、`weightL2Cacheable`、zig-zag 对命中率的影响。
- [arch35 Tiling 详细介绍](arch35_tiling.md)——五条 Tiling 路径、TilingData/TilingKey、Host 求解。
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)——Tiling Key 字段布局、编译期特化表。
- [arch35 双缓冲（Double Buffer）详细介绍](arch35_double_buffer.md)——四层双缓冲、ping-pong 同步。
