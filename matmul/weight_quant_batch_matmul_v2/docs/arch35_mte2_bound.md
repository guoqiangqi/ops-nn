# arch35 MTE2-bound 详细介绍

> 本文档详细介绍 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台，子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上的 **MTE2-bound（MTE2 访存受限）** 现象：包括 MTE2 管道与内存层级、带宽（BW）建模、Cube-bound 与 MTE2-bound 的核心二分、基本块求解器中的双解集与决策流程、MTE2-bound 解的 L1 切分与多级比较器排序、Host/Kernel 两侧的 MTE2 效率优化手段，以及端到端的 bound 判定与选解数据流。
>
> MTE2-bound 是基本块求解器（`WeightQuantBatchMatmulV2BasicBlockTiling`）的**核心二分判据**——它决定了「立方体算力是否为瓶颈」与「访存带宽是否为瓶颈」，并据此选择不同的切分策略与排序比较器。理解 MTE2-bound 是理解 RegBase/BasicBlock 路径 Tiling 决策的关键。
>
> 相关源码位置：
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.{h,cpp}`：基本块求解器，`GetMinMte2BW`/`GetMte2BW`/`GetMte2BWRatio` 带宽模型、`SingleShapeTiling` 双解集分类（五类尾块）、`GetHalfSingleShape` 折半逻辑、`GetFinalResult`/`DoL1TilingForCubeBoundResult`/`GetDefaultBasicBlockTiling` 决策流程、`DoL1Tiling` L1 切分（stepKa 256B / stepKb cube·128B·mte2·256B 区分、stepKb 上限截断 6、`DownwardFactor` 因子取整）、`CompareCubeBoundResult`/`CompareMTE2BoundResult*` 比较器链、`GetCachelineAlignFlag`/`GetInvalidFlag*`/`GetInvalidFlagA16W4`/`GetInvalidFlagA16W8`/`GetUbLoadSize` cache line 对齐与 UB 容量剪枝、`UpdateMte2DataSize` MTE2 搬运量估算
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h`：V100 平台编译期 `constexpr` 预计算基本块表，`CalcMte2Bw`/`CalcMinMte2Bw` 带宽模型，`bwRatio > 1.0` 候选筛选
> - `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp`：`PlatformParam` 填充（`FREQUENCY_v100`/`HBM_BW_V100`/`L2_BW_V100`/`CACHE_LINE_V100`/`MIN_CACHE_LINE_V100`）、`MTE2_MIN_LOAD_SIZE_V100`、`SetMatmulTiling` 把求解结果下发给 kernel、`SetAdditionalParam` 设置 `vecCoreParallel`
> - `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp`：`VEC_ANTIQUANT_CONFIGS` 7 种 UB MTE2 缓冲配置（`ubMte2BufferNum`/`ubMte2InnerSize`）
> - `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h`：`WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_*` 7 种 `TEMPLATE_CUSTOM` 取值
> - `op_kernel/arch35/cmct_convertor.h`：`UB_MTE2_INNER_SIZE`/`UB_MTE2_BUF_NUM` 编译期推导
> - `op_kernel/arch35/n_first/basic_block_config.h`：`VecAntiQuantConfig`（`ubMte2BufferNum`/`ubMte2InnerSize`）、`GetBufferConfig` 5 种 UB 布局（NZ/S8S4NZ/ND/MxFp4ND/MxFp4NZ）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h`：AIV 三管道流水（MTE2→V→MTE3），`CopyGmToUb`/`CopyWeightGmToUb` 三路径 `DataCopyPad2D` 搬运，`WaitVToMTE2`/`SetVToMTE2` UB 输入缓冲覆盖同步（按位与轮转）
> - `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h`：AIV 主循环（`ubMte2InnerSize` 粒度 K 循环、双 V 核 K 方向切分）

---

## 1. 概述

### 1.1 什么是 MTE2

**MTE2（Memory Transfer Engine 2）** 是 arch35 计算核内部的**访存搬运管道**，负责把数据从片外/低层级存储搬入片上工作缓冲。它是算子流水线的「数据供给端」，与「计算端」并行执行：

| 核 | MTE2 搬运路径 | 目的缓冲 | 算子中的用途 |
|---|---|---|---|
| **AIC（立方体核）** | GM(HBM) → L2 → **L1(TSCM)** | AL1（A 矩阵）、BL1（weight 反量化后）、BiasL1 | A 矩阵 ND2NZ 转换入 L1、weight/scale/offset/bias 入 L1 |
| **AIV（矢量核）** | GM(HBM) → L2 → **UB** | UB 的 weight 低比特区、scale/offset 区 | 把低比特 weight、scale、offset 搬入 UB 供 V 管道反量化 |

> 矢量核反量化路径中，AIV 的 MTE2 把低比特 weight 搬入 UB，V 管道做 `Cast+Add+Mul` 反量化，MTE3 把高精度 weight 从 UB 搬回 L1，再由 AIC 的 MTE1 送入 L0B 做 MMAD。MTE2 是这条流水线的起点，也是带宽瓶颈的高发环节。

### 1.2 什么是「bound」

NPU 算子的性能取决于「计算吞吐」与「访存带宽」二者的较小值。当一方成为瓶颈时，称算子被该方「bound（束缚/受限）」：

| 瓶颈类型 | 含义 | 表现 | 本算子建模 |
|---|---|---|---|
| **Cube-bound**（计算受限） | 立方体 MMAD 算力是瓶颈，MTE2 能及时供数 | 立方体持续饱和，访存有余量 | `mte2BWRatio ≥ 1.0`：MTE2 带宽 ≥ 立方体饱和所需带宽 |
| **MTE2-bound**（访存受限） | MTE2 带宽是瓶颈，立方体需等数据 | 立方体有空闲气泡，算力未打满 | `mte2BWRatio < 1.0`：MTE2 带宽 < 立方体饱和所需带宽 |

```
Cube-bound（理想）:                MTE2-bound（非理想）:
  MTE2: [████████████████]           MTE2: [████████████████████████]  ← 拉长，成为瓶颈
  MMAD: [██████████████████████]     MMAD: [██████]        [██████]    ← 空闲气泡，等数据
        ↑ 计算饱和                         ↑ 计算被访存拖累
```

> **核心目标**：Tiling 求解的首要任务是尽量让算子落在 **Cube-bound** 区间（让立方体打满）；当 shape/分核/对齐条件不允许时，退而求其次，在 **MTE2-bound** 区间内选出 MTE2 效率最高（重复搬运最少、带宽利用率最高）的解。

### 1.3 MTE2-bound 在本算子中的两层含义

「MTE2-bound」在本算子的基本块求解器中有两层相关但不同的含义，需注意区分：

| 层次 | 含义 | 体现 |
|---|---|---|
| **基本块层次** | 整个 (M,N,K) 问题在给定分核下，没有任何基本块能让立方体饱和（无 cube-bound 解） | `cubeBoundResults_` 为空，回退到 `GetDefaultBasicBlockTiling` 枚举非满核，产出 `mte2BoundResults_`；日志打印 `"Only find mte2-bound solution"` |
| **L1 切分层次** | 即便基本块层次已 cube-bound，不同 `(stepKa, stepKb, bufferNum)` 的 L1 切分有不同的 MTE2 重复搬运量；求解器从中选 MTE2 效率最高者 | 所有 L1 切分候选都进 `mte2BoundResults_`，按 `CompareMTE2BoundResult` 排序取首；命名「mte2Bound」意为「以 MTE2 效率为排序准则的解集」 |

> 即：`mte2BoundResults_` 这个容器名反映的是**排序准则**（按 MTE2 效率排序），而非容器内每个解都一定是访存受限的。即便在 cube-bound 路径中，最终下发到 kernel 的具体 L1 切分也是从 `mte2BoundResults_` 中按 MTE2 效率挑出的最优解。

---

## 2. 内存层级与带宽参数

### 2.1 arch35 内存层级

```
GM (Global Memory, HBM)
  │  MTE2 (HBM 带宽 1.6 TB/s)
  ▼
L2 Cache (全核共享, MB 级)
  │  MTE2 (L2 带宽 5.4 TB/s)
  ▼
L1 / TSCM (核内私有, 512KB/核)  ──MTE1──▶ L0A/L0B ──MMAD──▶ L0C
  ▲                                                        │
  │  MTE3 (UB→L1, 矢量核反量化后回写)                       ▼
UB / Unified Buffer (AIV 私有, ~248KB) ◀── FIXP ── L0C     GM (C)
  │  MTE2 (GM→UB, 矢量核搬入)
  ▼
V 管道 (矢量计算: Cast/Add/Mul 反量化)
```

- **AIC 的 MTE2**：`GM → L2 → L1`，搬运 A、weight（反量化后）、bias。
- **AIV 的 MTE2**：`GM → L2 → UB`，搬运低比特 weight、scale、offset 供 V 管道反量化。
- **L2 Cache** 是全核共享的二级缓存，复用数据以 L2 带宽（5.4 TB/s，HBM 的 3.375 倍）传输，是 MTE2 带宽建模的关键（见 §3）。

### 2.2 带宽与频率建模常量

定义于 `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp:33-44` 与 `weight_quant_batch_matmul_v2_basic_block_table.h:59-61`：

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `FREQUENCY_v100` | 1.6（运行期）/ 0.0016（编译期） | `reg_base_tiling.cpp:42` / `basic_block_table.h:59` | 立方体运行频率；运行期 `GetMinMte2BW` 内含 `*0.001` 缩放，编译期已预乘，二者量纲不同但数值一致 |
| `HBM_BW_V100` | 1.6 TB/s | `reg_base_tiling.cpp:43` / `basic_block_table.h:60` | HBM 带宽建模值 |
| `L2_BW_V100` | 5.4 TB/s | `reg_base_tiling.cpp:44` / `basic_block_table.h:61` | L2 带宽建模值（HBM 的 3.375 倍） |
| `CACHE_LINE_V100` | 256 B | `reg_base_tiling.cpp:39` | L2 cache line（主对齐粒度） |
| `MIN_CACHE_LINE_V100` | 128 B | `reg_base_tiling.cpp:38` | 最小 cache line（cube-bound 剪枝用对齐粒度） |
| `BLOCK_NUM` / `BLK_NUM_V100` | 32 | `basic_block_table.h:30` / `reg_base_tiling.cpp:33` | 建模假设的立方体核数 |
| `MTE2_MIN_LOAD_SIZE_V100` | 32 KB | `reg_base_tiling.cpp:37` | RegBase 路径 MTE2 最小载入量（实测 16KB 带宽较差） |
| `MIN_A1_MTE2_LOAD_SIZE` | 32 KB | `basic_block_tiling.h:37` | A 矩阵 MTE2 最小载入量阈值（A16W4 PriorA 比较器用） |

> **量纲说明**：`HBM_BW_V100`/`L2_BW_V100` 仅作为带宽比例参与 `GetMte2BW` 的分母计算，最终 `mte2BWRatio` 无量纲。`FREQUENCY_v100` 在两处相差 1000 倍是刻意的：运行期 `GetMinMte2BW` 用 1.6 并乘 `0.001` 缩放，编译期 `CalcMinMte2Bw` 用 0.0016 直接相乘，结果一致。

---

## 3. 带宽（BW）模型

MTE2-bound 判定的核心是**带宽比例（BWRatio）**模型。基本块求解器用三个函数量化「立方体饱和所需的最小 MTE2 带宽」「估计的实际 MTE2 带宽」及其比值。

### 3.1 立方体饱和所需最小 MTE2 带宽：`GetMinMte2BW`

定义于 `basic_block_tiling.cpp:211-222`（运行期）与 `basic_block_table.h:96-104`（编译期 `CalcMinMte2Bw`）：

```cpp
double GetMinMte2BW(int64_t baseM, int64_t baseN, int64_t mDim, int64_t nDim) const
{
    return BLOCK_CUBE * BLOCK_CUBE * BLOCK_CUBE * platformParam_.frequency * 0.001 *
           static_cast<double>(mDim * nDim) *
           (aByteSize_ / static_cast<double>(baseN) + bByteSize_ / static_cast<double>(baseM));
}
```

**公式**：

$$
BW_{min} = 16^3 \cdot freq \cdot 0.001 \cdot (mDim \cdot nDim) \cdot \left( \frac{aByte}{baseN} + \frac{bByte}{baseM} \right)
$$

**语义**：
- `16³ = BLOCK_CUBE³`：一次 MMAD 指令做 `16×16×16 = 4096` 次乘累加，即立方体每个周期消耗 4096 个 MAC。
- `freq · 0.001`：频率换算到 TB/s 量级（`0.001` 把 GHz·4096 缩放到与带宽同量纲）。
- `mDim · nDim`：分核数，核越多立方体总吞吐越高，所需供数带宽越大。
- `(aByte/baseN + bByte/baseM)`：每次 MMAD 需要的 A/B 字节数。baseM/baseN 越大，单个 MMAD 的供数被更多次复用，单位算力所需带宽越低——**这是「大基本块更易 cube-bound」的数学根源**。

> 直觉：`baseM`、`baseN` 越大，立方体每搬一次数据能算更多周期，对 MTE2 带宽的需求越小，越容易达到 cube-bound。

### 3.2 估计的实际 MTE2 带宽：`GetMte2BW`

定义于 `basic_block_tiling.cpp:224-251`（运行期）与 `basic_block_table.h:83-94`（编译期 `CalcMte2Bw`）：

```cpp
double GetMte2BW(int64_t baseM, int64_t baseN, int64_t mDim, int64_t nDim) const
{
    double denominator =
        (static_cast<double>(mDim * baseM) * aByteSize_ +
         static_cast<double>(nDim * baseN) * bByteSize_) / platformParam_.hbmBW +
        (static_cast<double>(mDim * nDim - mDim) * static_cast<double>(baseM) * aByteSize_ +
         static_cast<double>(baseN) * static_cast<double>(mDim * nDim - nDim) * bByteSize_) / platformParam_.l2BW;
    double res = (static_cast<double>(mDim * nDim) *
                  (static_cast<double>(baseM) * aByteSize_ + bByteSize_ * static_cast<double>(baseN))) /
                 denominator * (static_cast<double>(mDim * nDim) / static_cast<double>(platformParam_.blockNum));
    return res;
}
```

**模型语义**——分母 `denom` 由两部分组成，反映 L2 Cache 的复用收益：

- **HBM 项**：`(mDim·baseM·aByte + nDim·baseN·bByte) / hbmBW`
  - 每个核首次从 HBM 加载自己那一份 A（`mDim·baseM` 行）和 B（`nDim·baseN` 列）的开销。
- **L2 项**：`((mDim·nDim - mDim)·baseM·aByte + baseN·(mDim·nDim - nDim)·bByte) / l2BW`
  - 被其他核复用的部分：A 在 N 方向被 `nDim` 个核复用（减自身一次 `mDim`），B 在 M 方向被 `mDim` 个核复用（减自身一次 `nDim`）。这部分以 L2 带宽（3.375 倍快）传输。

分子是总数据量乘以核数比例 `(mDim·nDim)/blockNum`，归一化得到有效 MTE2 带宽。

> **关键洞察**：L2 Cache 使复用数据以 5.4 TB/s 而非 1.6 TB/s 传输。这正是把 HBM 项与 L2 项分开建模的原因——分核越多（`mDim·nDim` 大），L2 复用越多，`GetMte2BW` 越大，越容易达到 cube-bound。这也是求解器**优先枚举满核（32 核）切分**的根本动机。

### 3.3 带宽比例：`GetMte2BWRatio`

定义于 `basic_block_tiling.cpp:253-260`：

```cpp
double GetMte2BWRatio(int64_t baseM, int64_t baseN, int64_t mDim, int64_t nDim) const
{
    if (GetMinMte2BW(baseM, baseN, mDim, nDim) > 0) {
        return GetMte2BW(baseM, baseN, mDim, nDim) / GetMinMte2BW(baseM, baseN, mDim, nDim);
    }
    return 0;
}
```

$$
BWRatio = \frac{BW_{actual}}{BW_{min}}
$$

| BWRatio | 含义 | 求解器处理 |
|---|---|---|
| **> 1.0** | MTE2 带宽 ≥ 立方体饱和所需 → **cube-bound 可达** | 编译期预计算表只保留此类块（`basic_block_table.h:124,150`）；运行期作为 cube-bound 候选 |
| **< 1.0** | MTE2 带宽 < 立方体饱和所需 → **MTE2-bound** | 不进编译期表；运行期可能作为 L1 切分候选进 `mte2BoundResults_` |
| **≈ 1.0** | 临界，MTE2 与 cube 近似平衡 | BWRatio 越接近 1（从上方），越接近理想 cube-bound |

### 3.4 编译期预计算表的 cube-bound 筛选

`basic_block_table.h` 在编译期用 `constexpr` 生成 V100 平台的基本块候选表。`CreateTable`（`:134-158`）只保留 `bwRatio > 1.0` 的块：

```cpp
double bwRatio = mte2Bw / minMte2Bw;
if (bwRatio > 1.0) {   // 只收 cube-bound 可达的块
    int64_t baseK = FloorAlign(BASE_MK_LIMIT / std::max<int64_t>(baseM, baseN), BLOCK_CUBE);
    out[idx++] = BasicBlock{baseM, baseN, baseK, mte2Bw, minMte2Bw, bwRatio, 0.0};
}
```

两张表：
- **A16W8**（`baseM` 起 96）：weight 为 8-bit，占用较大。
- **A16W4**（`baseM` 起 48）：weight 为 4-bit，占用减半，同等带宽下能搬更多元素，cube-bound 区间更大。

表按 6 行组织，每行对应 `mDim ∈ {1,2,4,8,16,32}`（`nDim = 32/mDim`）。运行期 `GetBasicBlockTable()`（`basic_block_tiling.cpp:648-667`）按实际 `singleM/singleN` 重新计算 `baseK` 与 BWRatio，并经 `GetInvalidFlagForBasicBlock` 剪枝。

> **设计意图**：把昂贵的 BW 计算挪到编译期，运行期只查表 + 重算 `baseK`/`mte2BWRatio`/`mte2TailBWRatio`。表的 `bwRatio > 1.0` 门槛从源头保证了候选基本块理论上都能达到 cube-bound。

---

## 4. Cube-bound vs MTE2-bound：核心二分

### 4.1 两个解集

基本块求解器维护两个解集（`basic_block_tiling.h:483-484`）：

| 解集 | 类型 | 容器 | 含义 | 排序准则 |
|---|---|---|---|---|
| **Cube-bound 解** | 基本块级 | `cubeBoundResults_` | (baseM, baseN) 能整除 singleM/singleN（无尾或尾块 BWRatio 高），立方体可饱和 | `CompareCubeBoundResult`：核多 > 无尾 > 高 BWRatio |
| **MTE2-bound 解** | L1 切分级 | `mte2BoundResults_` | (baseM, baseN, baseK, stepKa, stepKb, bufferNum) 的具体 L1 切分，按 MTE2 效率排序 | `CompareMTE2BoundResult`：dtype 分派的多级链 |

### 4.2 双解集分类：`SingleShapeTiling`

`SingleShapeTiling`（`basic_block_tiling.cpp:710-772`）遍历预计算表中的基本块，按 (baseM, baseN) 对 singleM/singleN 的整除关系分**五类**（5 个 `if/elif` 分支），全部加入 `cubeBoundResults_`：

| 类别 | 条件 | 尾块情况 | `mte2TailBWRatio` 取值 |
|---|---|---|---|
| 1（特解） | baseM 整除 singleM **且** baseN 整除 singleN | 无尾块 | `MTE2_TAIL_BW_RATIO_MAX + 1`（=10001，标记无尾，最高优先） |
| 2（M 尾消除） | baseM 整除 singleM，singleN ≥ baseN | N 轴有尾块 `(baseM, singleN%baseN)` | `GetMte2BWRatio(baseM, singleN%baseN, mDim, nDim)` |
| 3（N 尾消除） | baseN 整除 singleN，singleM ≥ baseM | M 轴有尾块 `(singleM%baseM, baseN)` | `GetMte2BWRatio(singleM%baseM, baseN, mDim, nDim)` |
| 4（M 折半 L 形尾） | halfSingleM 折半后整除 baseM，singleN ≥ baseN | M/N 双尾（L 形），M 尾由折半消除 | `GetMte2BWRatio(baseM, singleN%baseN, mDim, nDim)` |
| 5（N 折半 L 形尾） | halfSingleN 折半后整除 baseN，singleM ≥ baseM | M/N 双尾（L 形），N 尾由折半消除 | `GetMte2BWRatio(singleM%baseM, baseN, mDim, nDim)` |

> **关键**：`SingleShapeTiling` 只产出 cube-bound 解（基本块级）。它用 `mte2TailBWRatio` 衡量尾块的 MTE2 健康度——尾块 BWRatio 越高，尾块越接近 cube-bound，整体效率越好。

**`halfSingleM`/`halfSingleN` 折半逻辑**（`GetHalfSingleShape`，`:669-703`）：当 singleM/singleN 大于基本块集上界 `maxBaseM`/`maxBaseN` 时，以 `BLOCK_CUBE`(16) 为粒度反复折半 `((halfSingleM / 16 + 1) / 2) * 16`，直到落入基本块集 `[minBaseM, maxBaseM]` 范围内。折半的目的是让尾块尺寸接近主块：由于 `halfSingleM` 是 `singleM` 多次折半得到，M 轴尾块 `tailM` 与 `baseM` 较为接近，从而尾块 `(tailM, baseK)` 的 BWRatio 与主块 `(baseM, baseN)` 也较为接近——**主块达到 cube-bound 时，M 轴尾块也可达到或接近 cube-bound**。若 `singleM < minBaseM || singleN < minBaseN`（单核 shape 小于基本块集下界），则直接返回（此分核无解）。

### 4.3 决策流程：`GetFinalResult`

`GetFinalResult`（`basic_block_tiling.cpp:871-890`）按两解集的有无分三种情况：

```cpp
bool GetFinalResult() {
    if (cubeBoundResults_.empty() && mte2BoundResults_.empty()) {
        // 情况 A：无解
        OP_LOGI(opName_, "No solution Found. ...");
        ret = false;
    } else if (!cubeBoundResults_.empty() && mte2BoundResults_.empty()) {
        // 情况 B：仅有 cube-bound 解
        OP_LOGI(opName_, "Only find cube-bound solution");
        stable_sort(cubeBoundResults_.begin(), cubeBoundResults_.end(), CompareCubeBoundResult);
        ret = DoL1TilingForCubeBoundResult();   // 对胜者做 L1 切分
    } else if (cubeBoundResults_.empty() && !mte2BoundResults_.empty()) {
        // 情况 C：仅有 mte2-bound 解
        OP_LOGI(opName_, "Only find mte2-bound solution");
        stable_sort(mte2BoundResults_.begin(), mte2BoundResults_.end(), CompareMTE2BoundResult);
        basicBlockParam_ = mte2BoundResults_.front();   // 取 MTE2 效率最高者
    }
    ...
}
```

| 情况 | cube-bound | mte2-bound | 处理 |
|---|---|---|---|
| A | 空 | 空 | 无解 → 回退 `GetDefaultBasicBlockTiling` |
| B | 有 | 空（初始） | 排序 cube-bound，对胜者做 `DoL1Tiling(true)` 产出 L1 切分入 `mte2BoundResults_`，再按 `CompareMTE2BoundResult` 取首 |
| C | 空 | 有 | 整个问题 MTE2-bound，按 `CompareMTE2BoundResult` 取 MTE2 效率最高者 |

### 4.4 Cube-bound 解的 L1 切分：`DoL1TilingForCubeBoundResult`

`DoL1TilingForCubeBoundResult`（`basic_block_tiling.cpp:856-869`）遍历排序后的 cube-bound 解，对每个胜者做 L1 切分：

```cpp
bool DoL1TilingForCubeBoundResult() {
    for (const BasicBlockParam& cubeBoundRes : cubeBoundResults_) {
        basicBlockParam_ = cubeBoundRes;
        DoL1Tiling(true);   // isCubeBoundSolution=true
        if (!mte2BoundResults_.empty()) {
            stable_sort(mte2BoundResults_.begin(), mte2BoundResults_.end(), CompareMTE2BoundResult);
            basicBlockParam_ = mte2BoundResults_.front();   // 取 MTE2 效率最高的 L1 切分
            return true;
        }
    }
    return false;
}
```

> 即便基本块已 cube-bound，`(stepKa, stepKb, bufferNum)` 的不同组合仍有不同的 MTE2 重复搬运量。`DoL1Tiling(true)` 枚举所有合法 L1 切分入 `mte2BoundResults_`，再按 MTE2 效率排序取首——**cube-bound 选块，MTE2 效选定**。

### 4.5 整体流程图

```
GetBasicBlockTiling()                              ← 主入口（满核枚举）
  │  Reset()  清空两解集
  ├─ for mDim ∈ {1,2,4,8,16,32}, nDim = 32/mDim:
  │     SingleShapeTiling(basicBlockRow[i])  ──▶ cubeBoundResults_  (基本块级，按尾块分类)
  │
  └─ GetFinalResult():
       ├─ 情况 B（有 cube-bound）:
       │     sort cubeBoundResults_ by CompareCubeBoundResult
       │     DoL1TilingForCubeBoundResult():
       │       for 胜者: DoL1Tiling(true) ──▶ mte2BoundResults_  (L1 切分级)
       │                  sort by CompareMTE2BoundResult → 取首
       │     ✅ 成功
       ├─ 情况 C（仅 mte2-bound）: （主路径不会进入，mte2BoundResults_ 初始为空）
       └─ 情况 A（无解）:
            GetDefaultBasicBlockTiling()          ← 回退（非满核枚举）
              Reset()
              for mDim↓, nDim↓ (允许 <32 核, 0.8× 剪枝):
                  GetBasicBlockTable():
                    for baseM, baseN:
                      DoL1Tiling(false) ──▶ mte2BoundResults_  (所有合法 L1 切分)
              GetFinalResult() → 情况 C: sort by CompareMTE2BoundResult → 取首
            ✅/❌
```

> **主路径**（`GetBasicBlockTiling`）只产出 cube-bound 解（情况 B）；**回退路径**（`GetDefaultBasicBlockTiling`）放宽到非满核，只产出 mte2-bound 解（情况 C）。这体现了「先尽力 cube-bound，不行才退 MTE2-bound」的设计哲学。

---

## 5. 回退路径：`GetDefaultBasicBlockTiling`

当满核枚举无解时（情况 A），求解器回退到 `GetDefaultBasicBlockTiling`（`basic_block_tiling.cpp:895-923`），在非满核条件下寻找解：

```cpp
bool GetDefaultBasicBlockTiling() {
    Reset();
    int64_t mDimMax = std::min(CeilDiv(mSize, BLOCK_CUBE), blockNum);
    for (int64_t mDim = mDimMax; mDim >= 1; mDim--) {
        int64_t nDimMax = std::min(CeilDiv(nSize, BLOCK_CUBE), blockNum / mDim);
        for (int64_t nDim = nDimMax; nDim >= 1; nDim--) {
            if ((!cubeBoundResults_.empty() || !mte2BoundResults_.empty()) &&
                mDim * nDim < 0.8 * blockNum) {   // 0.8：已有解时剪枝掉用核过少的切分
                continue;
            }
            ... 设置 singleM/singleN ...
            GetBasicBlockTable();   // 调 DoL1Tiling(false) 产出 mte2BoundResults_
        }
    }
    return GetFinalResult();   // 走情况 C
}
```

**关键设计**：

1. **从最大 mDim 向下枚举**：优先用更多核，最大化 L2 复用（`GetMte2BW` 的 L2 项随分核数增大而贡献更大）。
2. **`0.8× 剪枝`**：一旦已找到任何解，剪掉用核数 `< 0.8·blockNum` 的切分——核太少会导致 L2 复用不足、MTE2 带宽下降，得不偿失。
3. **`GetBasicBlockTable` 内调 `DoL1Tiling(false)`**（`:664`）：对每个 (baseM, baseN) 枚举所有合法 L1 切分，全部入 `mte2BoundResults_`。此路径**不调 `SingleShapeTiling`**，故 `cubeBoundResults_` 始终为空，最终走情况 C。
4. **日志**：`"Only find mte2-bound solution"`（`:884`）即此路径的标志，表明整个问题在可用分核下无法 cube-bound，退而求 MTE2 效率最高者。

> 函数头注释（`:892-894`）明确：「该函数用于在绑满核条件下无解时，寻找非满核 CUBE BOUND 解，或耗时最小的 MTE2 bound 解。」

---

## 6. MTE2-bound 解的 L1 切分与排序

### 6.1 L1 切分枚举：`DoL1Tiling`

`DoL1Tiling`（`basic_block_tiling.cpp:557-604`）对固定的 (baseM, baseN, baseK, mDim, nDim) 二重循环枚举 `(stepKa, stepKb)`：

```cpp
void DoL1Tiling(bool isCubeBoundSolution) {
    int64_t stepKMax = CeilDiv(singleK, baseK);
    // stepKa 以 cache line(256B) 为粒度枚举（A 非转置且可对齐时）
    // stepKb 以 cube-bound?minCacheLine(128B):cacheLine(256B) 为粒度枚举（B 转置 ND 且可对齐时）
    for (int64_t stepKaTmp = stepKaMin; stepKaTmp <= stepKaMax; stepKaTmp += stepKaMin) {
        for (int64_t stepKbTmp = stepKbMin; stepKbTmp <= stepKbMax; stepKbTmp += stepKbMin) {
            GetL1Param(isCubeBoundSolution, stepKMax, stepKaTmp, stepKbTmp);  // 算缓冲数
            if (GetInvalidFlag(isCubeBoundSolution, stepKMax)) { continue; }  // 合法性剪枝
            UpdateMte2DataSize();                                            // 算 MTE2 搬运量
            mte2BoundResults_.push_back(basicBlockParam_);                   // 入解集
        }
    }
}
```

**stepKa 与 stepKb 步长对齐粒度的关键差异**（`basic_block_tiling.cpp:565-581`）：

```cpp
// stepKaMin：A 非转置且具备 cache line 对齐条件时，以 cacheLine(256B) 为粒度
int64_t stepKaMin = !transA && GetCachelineAlignFlag(aDtypeBits, cacheLine) ?
                    std::min(CeilDiv(cacheLine, baseK * aByteSize_), stepKaMax) : 1;

// stepKbMin：B 转置 ND 且具备 cache line 对齐条件时，以 cube/mte2 区分粒度
int64_t stepKbMinPruneLimit = std::min(
    CeilDiv(isCubeBoundSolution ? minCacheLine : cacheLine, baseK * bByteSize_),  // ← cube/mte2 分水岭
    stepKMax);
// per-group transB 场景进一步用 DownwardFactor 取 stepKMax 的因子，保证 kBL1 为 groupSize 的因子
stepKbMinPruneLimit = (groupSize > 0 && transB) ? DownwardFactor(stepKbMinPruneLimit, stepKMax)
                                                : stepKbMinPruneLimit;
const int64_t stepKbMin = (transB && !weightNzFlag && GetCachelineAlignFlag(bDtypeBits, cacheLine)) ?
                          stepKbMinPruneLimit : 1;
```

| 步长 | 对齐粒度 | cube/mte2 区分 | 条件 |
|---|---|---|---|
| **stepKa** | `cacheLine`（256B） | **无区分**——始终 256B | A 非转置且 `GetCachelineAlignFlag(aDtypeBits, 256B)` |
| **stepKb**（cube-bound） | `minCacheLine`（128B，宽松） | 是 | B 转置 ND 且 `GetCachelineAlignFlag(bDtypeBits, 256B)` |
| **stepKb**（mte2-bound） | `cacheLine`（256B，严格） | 是 | 同上 |

> **这是 cube-bound 与 mte2-bound 在 L1 切分阶段的直接体现**：mte2-bound 解的 stepKb 要求更严的 256B 对齐，因为每一点带宽浪费都会直接拖累性能；cube-bound 解放宽 stepKb 到 128B，因为 MTE2 不是瓶颈，多枚举些候选反而可能找到 L0 切分更优的解。注意 stepKa 不做此区分——A 矩阵始终用 256B，因为 A 通常比 B 大（A16），其 MTE2 带宽更充裕。

**stepKb 上限的 per-group transB 小 K 截断**（`:584-586`）：

```cpp
// per-group transB 且 K 较小（stepKMax<=6）时，stepKb 上限取 6（issue queue 限制）
int64_t stepKbMaxPruneLimit = (groupSize > 0 && transB && stepKMax <= 6L) ?
                              std::min(stepKMax, 6L) : CeilDiv(stepKMax, BUFF_NUM_2);
```

> per-group transB 场景下 K 较小时，cache line 利用率低、OSTD 使用量高，导致 MTE2 效率极差。此处将 stepKb 上限截断到 6（受 issue queue 深度限制），提供 kBL1 全载或近全载解，避免小 K 下频繁的 MTE2 小 load 劣化带宽。

**`DownwardFactor`**（`:19-31`）：per-group transB 场景下，`stepKbMinPruneLimit` 进一步通过 `DownwardFactor` 向下取 `stepKMax` 的最大因子，保证 kBL1 能整除 K（无 K 尾块）或为 groupSize 的因子，避免 group 跨 vector 切分。

### 6.2 MTE2 搬运量估算：`UpdateMte2DataSize`

`UpdateMte2DataSize`（`basic_block_tiling.cpp:275-310`）在给定 L1 切分下估算单核 MTE2 总搬运量，并据此选 `iterateOrder`：

| A/B 全载情况 | mte2DataSize 公式 | iterateOrder |
|---|---|---|
| A、B 均 K 全载 | `min(orderM, orderN)`，取较小者设 order | orderM < orderN → 0；否则 → 1 |
| 仅 A 全载 | `singleM·K·aByte + singleMLoop·singleN·K·bByte` | orderM 隐含 |
| 仅 B 全载 | `singleN·K·bByte + singleNLoop·singleM·K·aByte` | orderN 隐含 |
| 均非全载 | `singleMLoop·singleN·K·bByte + singleNLoop·singleM·K·aByte` | 默认 |

最终 `mte2DataSize *= mDim * nDim` 得全核总量。**全载的矩阵只搬一次（HBM 项），非全载的矩阵每次 K 步重复搬（L2 项）**——这与 §3.2 的 HBM/L2 带宽模型呼应：全载相当于 HBM 项（只读一次），复用部分相当于 L2 项（命中 L2）。

> `iterateOrder` 决定 M/N 循环外层轴：外层轴的矩阵在 L1 中用单缓冲（被复用），内层轴做 ping-pong。选 MTE2 量较小的顺序，让被复用的张量只搬一次。

### 6.3 MTE2-bound 解的排序：`CompareMTE2BoundResult`

`CompareMTE2BoundResult`（`basic_block_tiling.h:442-449`）按 dtype 分派到两条比较器链：

```cpp
static bool CompareMTE2BoundResult(const BasicBlockParam& param1, const BasicBlockParam& param2) {
    if (param1.bDtypeBits == BITS_4) {
        return CompareMTE2BoundResultA16W4(param1, param2);   // A16W4 链
    } else {
        return CompareMTE2BoundResultA16W8(param1, param2);   // A16W8 链
    }
}
```

#### 6.3.1 A16W8 比较器（较简单）

`CompareMTE2BoundResultA16W8`（`basic_block_tiling.h:401-435`）优先级：

1. **分核数**：`mDim·nDim` 大的优先（更多核 → 更多 L2 复用 → 更高 MTE2 带宽）。
2. **mte2BWRatio**：越接近 1（从上方）越优先（越接近 cube-bound，L0 切分越好，MTE2 重复载入越小）。
3. **K 尾块大小**：按 `bSize vs aSize` 决定优先比 B 还是 A 的 K 尾块——尾块越大越好。`bl1TailSize = singleK % max(stepKb·baseK, 16)`（为 0 时取 `stepKb·baseK` 即无尾块的满值），`al1TailSize` 同理。`bSize > aSize` 时先比 `bl1TailSize` 再比 `al1TailSize`，反之亦然——**谁大就优先保谁的 K 尾块尽量大**，避免过小的 partial load 浪费带宽。

#### 6.3.2 A16W4 比较器（多级链）

`CompareMTE2BoundResultA16W4`（`basic_block_tiling.h:384-399`）先做核数门槛判定，再按矩阵大小分派 PriorB / PriorA：

1. **`MIN_CORE_DIM`（28）门槛**：一方 ≥ 28 核、另一方 < 28 核时，核多者胜。避免用核过少导致 L2 复用不足。
2. **按 `bSize vs aSize` 分派**：B 大走 PriorB（优先保证 B 的 MTE2 效率），A 大走 PriorA。

**A16W4 PriorB（ND）**（`CompareMTE2BoundResultA16W4PriorBND`，`:219-275`）优先级：

| 级 | 准则 | 优化目标 |
|---|---|---|
| 1 | B 内轴 cache line（256B）对齐 | 避免 B 的 MTE2 cache line 跨界浪费 |
| 2 | per-group NK 且 scale 内轴 < cache line 时优先 K 全载 | 避免小 K 下 scale/offset 的 MTE2 性能劣化 |
| 3 | 更大 `bL1LoadSize` | B 的 MTE2 突发效率（amortize per-transfer 开销） |
| 4 | A 内轴 cache line 对齐 | A 的 MTE2 带宽 |
| 5 | 更高 `mte2BWRatio` | 接近 cube-bound，L0 切分好 |
| 6 | 更大 `al1LoadSize` | A 的 MTE2 效率 |

**A16W4 PriorB（NZ）**（`CompareMTE2BoundResultA16W4PriorBNZ`，`:277-312`）优先级：

| 级 | 准则 | 优化目标 |
|---|---|---|
| 1 | 更大 `bubLoadSize`（含 `CeilAlign(nBl1Tail/2, 16)`，反映 NZ 下 nBL1→nBub 的非因子切分） | B 的 MTE2 突发效率——此处用 `bubLoadSize` 而非 `bL1LoadSize`，因为 NZ 下 nBL1 切分 nBub 可能出现非因子切分，以 nBub 计算结果为准 |
| 2 | 更高 `mte2BWRatio` | 接近 cube-bound，L0 切分好，MTE2 重复载入小 |
| 3 | 更大 `al1TailSize`（K 尾块），退而比 `al1LoadSize` | A 的 MTE2 效率——尾块越大越好（避免过小 partial load） |

> PriorB NZ 与 PriorB ND 的关键区别：NZ 场景不比较 cache line 对齐（NZ 格式本身已按 16 对齐），而是直接以 `bubLoadSize` 为第一优先级；ND 场景则先比较 B 的 cache line 对齐再比较 `bL1LoadSize`。

#### 6.3.3 A16W4 PriorA（`CompareMTE2BoundResultA16W4PriorA`，`:323-382`）优先级：

| 级 | 准则 | 优化目标 |
|---|---|---|
| 1 | A 内轴 cache line 对齐 | A 的 MTE2 带宽 |
| 2 | per-group NK 且 scale 内轴 < cache line 时优先 K 全载 | scale/offset MTE2 性能 |
| 3 | `al1LoadSize` 达 `MIN_A1_MTE2_LOAD_SIZE*8`（32KB）阈值 | A 的 MTE2 最小载入量（实测 16KB 带宽差） |
| 4 | （ND）B 内轴 cache line 对齐 | B 的 MTE2 带宽 |
| 5 | 更高 `mte2BWRatio` | 接近 cube-bound |
| 6 | 更大 `bL1LoadSize` | B 的 MTE2 效率微调 |

> **设计哲学**：MTE2-bound 时，排序准则全围绕「最大化 MTE2 带宽利用率」——cache line 对齐、更大的单次载入量（突发效率）、K 全载（避免 scale/offset 重复小 load）、更高 BWRatio（接近 cube-bound）。A/B 谁大就优先保谁的 MTE2 效率。

---

## 7. Cube-bound 解的排序：`CompareCubeBoundResult`

作为对照，cube-bound 解的排序准则（`CompareCubeBoundResult`，`basic_block_tiling.h:151-173`）更关注立方体利用率：

```cpp
static bool CompareCubeBoundResult(const BasicBlockParam& param1, const BasicBlockParam& param2) {
    if (param1.mDim * param1.nDim != param2.mDim * param2.nDim) {
        return param1.mDim * param1.nDim > param2.mDim * param2.nDim;   // 1) 核多优先
    }
    // 2) 无尾 > 有尾（mte2TailBWRatio > MAX 标记无尾）
    if (param1.mte2TailBWRatio > MAX && param2.mte2TailBWRatio < MAX) return true;
    if (param1.mte2TailBWRatio < MAX && param2.mte2TailBWRatio > MAX) return false;
    // 3) 无尾解中比主块 mte2BWRatio
    if (param1.mte2TailBWRatio > MAX && param2.mte2TailBWRatio > MAX) {
        return param1.mte2BWRatio > param2.mte2BWRatio;
    }
    // 4) 有尾解中比尾块 mte2TailBWRatio
    return param1.mte2TailBWRatio > param2.mte2TailBWRatio;
}
```

| 级 | 准则 | 含义 |
|---|---|---|
| 1 | 分核数 `mDim·nDim` | 核多 → 立方体总算力高、L2 复用多 |
| 2 | 无尾 > 有尾 | 无尾块 = 立方体全程满载；有尾块 = 尾块区立方体利用率下降 |
| 3 | 无尾解比主块 `mte2BWRatio` | 主块越接近 1，立方体越饱和 |
| 4 | 有尾解比尾块 `mte2TailBWRatio` | 尾块 BWRatio 高 = 尾块也接近 cube-bound |

> cube-bound 排序关注「立方体是否全程饱和」（尾块是关键），而 MTE2-bound 排序关注「MTE2 带宽是否高效利用」（对齐与载入量是关键）。两者视角互补。

---

## 8. MTE2 效率优化手段

本节归纳 Host 侧 Tiling 为缓解 MTE2-bound、提升 MTE2 带宽利用率所采用的多重手段。

### 8.1 Cache line 对齐剪枝

**Cache line** 是 L2 Cache 的最小寻址单元（arch35 主 256B，最小 128B）。非对齐搬运会导致首尾 cache line 含无效数据但仍整 line 传输，有效带宽下降。

**三道关卡**（详见 [arch35 L2 Cache 详细介绍](arch35_l2_cache.md) §7）：

1. **`GetBaseK`**（`basic_block_tiling.cpp:606-646`）：从源头让 `baseK` 满足 cache line 对齐。非 per-group 场景优先对齐到 `BASE_K_LIST[0]=256`（cache line），退而取其因子（128/64/32/16）；`UB_ALIGN_SIZE=32` 保证最小值也至少 UB 对齐。
2. **L1 步长枚举**（`DoL1Tiling`）：`stepKaMin`/`stepKbMin` 以 cache line 为粒度，保证枚举出的每个候选都至少对齐。
3. **`GetInvalidFlag*` 剪枝**（`:397-460`）：当具备 cache line 对齐条件（`GetCachelineAlignFlag`）时，剪掉「非对齐且非全载」的候选——非全载且非对齐时每个 K 步都浪费带宽，全载时只搬一次可忽略。

```cpp
// GetCachelineAlignFlag: 具备对齐条件的判定
bool cachelineAlignFlag = (singleK * dtypeBits > cacheline * BITS_8) &&
                          (groupSize == 0 ||
                           (groupSize * dtypeBits % (cacheline * BITS_8) == 0 ||
                            cacheline * BITS_8 % (groupSize * dtypeBits) == 0));
```

### 8.2 小 K 全载策略（per-group）

per-group 场景下，scale/offset 沿 K 分组。当 K 较小时，scale/offset 的内轴（K/groupSize 个元素）可能小于一个 cache line，导致其 MTE2 带宽极差。求解器采取两处全载策略：

**A. cube-bound 解强制 K 全载**（`GetL1Param`，`basic_block_tiling.cpp:536-540`）：

```cpp
// 在 NK-per-group 且 K 较小场景（K<1024），将 cube bound 解改为 kBL1 全载解，
// 以保证 scale/offset 内轴全载，避免其 MTE2 性能劣化
if (isCubeBoundSolution && !weightNzFlag && groupSize > 0 && transB && kSize < 1024L) {
    stepKbTmp = stepKMax;   // B 的 K 全载
    b1BufferNum = std::min(CeilDiv(singleN, baseN), BUFF_NUM_4);
}
```

**B. cube-bound 剪枝小 kBL1**（`GetInvalidFlag`，`:505-510`）：

```cpp
// NK-per-group 且 groupSize 非 64 对齐场景，cube-bound 选解阶段去除 kBL1 过小（<512）的解以保证 MTE2 效率
invalidFlag = invalidFlag || (isCubeBoundSolution && !weightNzFlag && transB &&
                groupSize > GROUP_SIZE_64 && groupSize % GROUP_SIZE_64 > 0 &&
                baseK * stepKb < std::min(512L, kSize));
```

**C. 比较器中的 K 全载偏好**（`PreferFullloadKInPergroupNKLessCacheline`，`basic_block_tiling.h:189-217`）：当 scale 内轴 < cache line 时，优先选 K 全载的解。

### 8.3 更大的单次载入量

MTE2 的突发效率随单次载入量增大而提升（实测 16KB 带宽较差，取 32KB 为阈值）。比较器中多处体现：

- **`MIN_A1_MTE2_LOAD_SIZE`（32KB）阈值**（PriorA 比较器，`:351-356`）：A 载入量达 32KB 的解优先。
- **`bL1LoadSize`/`bubLoadSize`/`al1LoadSize` 比较**（PriorB/PriorA 各级）：优先选单次载入量更大的解。
- **`MTE2_MIN_LOAD_SIZE_V100`（32KB）**（`reg_base_tiling.cpp:37`）：RegBase 路径 MTE2 最小载入量基线。

### 8.4 `iterateOrder` 自动选择

`UpdateMte2DataSize`（`:287-295`）在 A、B 均 K 全载时比较 orderM/orderN 的 MTE2 总量，取较小者：

```cpp
int64_t mte2DataSizeOrderM = singleM * singleK * aByteSize_ + singleMLoop * singleN * singleK * bByteSize_;
int64_t mte2DataSizeOrderN = singleN * singleK * bByteSize_ + singleNLoop * singleM * singleK * aByteSize_;
basicBlockParam_.mte2DataSize = std::min(mte2DataSizeOrderN, mte2DataSizeOrderM);
basicBlockParam_.l1Param.iterateOrder = mte2DataSizeOrderM < mte2DataSizeOrderN ? 0 : 1;
```

外层轴的矩阵在 L1 中被复用（单缓冲），内层轴做 ping-pong。选 MTE2 量小的顺序，让被复用的张量只搬一次。

### 8.5 满核优先与 0.8× 剪枝

- **满核枚举优先**（`GetBasicBlockTiling`）：`mDim ∈ {1,2,4,8,16,32}, nDim = 32/mDim`，最大化 L2 复用（`GetMte2BW` 的 L2 项随分核数增大）。
- **0.8× 剪枝**（`GetDefaultBasicBlockTiling`，`:904-907`）：回退路径中，已有解时剪掉用核 `< 0.8·blockNum` 的切分，避免 L2 复用不足。

### 8.6 A16W4 NZ 4-buffer BL1 约束与尾块可分性

A16W4 NZ 场景固定采用 4-buffer 方案，对 BL1 空间和尾块有额外约束（`GetInvalidFlagA16W4`，`:372-434`）：

1. **BL1 最大空间约束**（`:383-386`）：`CeilAlign(stepN·baseN, 32) · stepKb·baseK · aByteSize_ ≤ A16W4_MAX_BL1_SIZE_NZ`(96KB)。NZ 4-buffer 要求单块 BL1 空间最多分出两份 UB 任务（优先在 N1 轴切分），根据 UB 单次最大处理量 12KB 反算出单份 BL1 最大 96KB。

2. **BL1 尾块可分性**（`:394-396`）：NZ 4-buffer 要求 BL1 尾块（`nBl1Tail`）和 BL1 尾块的尾块（`nBl1TailBlockTail`）都能分给两个 vector 核处理——即尾块必须 > `nBubSize`（`CeilAlign(baseN·stepN/2, 16)`），否则尾块太小无法并行反量化，MTE2 效率下降。

> 这些约束保证了 NZ 4-buffer 下每个 UB 任务的数据量足够大（≥12KB），避免过小的 MTE2 搬运量导致带宽浪费。

### 8.7 UB 容量与 32B 对齐剪枝

`GetInvalidFlagA16W4`/`GetInvalidFlagA16W8` 还包含两类与 MTE2 直接相关的剪枝：

- **UB 容量剪枝**（`GetUbLoadSize`，`:312-353`）：per-group ND 场景下，按 4-buffer 方案估算 UB 总占用（weight + weightOut + scale + offset），超过 `ubSize` 则剪枝。这从源头保证 MTE2 搬入的数据能容纳在 UB 中，且 buffer 数足够深。

- **A16W8 B 非转置 32B 对齐剪枝**（`GetInvalidFlagA16W8`，`:460-481`）：过滤 `singleN % 32 != 0` 或 `stepN·baseN % 32 != 0` 的解，确保 `nBl1` 为 32B 对齐——UB MTE2 搬运的最小粒度为 32B，非对齐会导致每个 UB 块的 MTE2 带宽浪费。

### 8.8 优化手段对照表

| 手段 | 位置 | 适用 | 优化原理 |
|---|---|---|---|
| baseK cache line 对齐 | `GetBaseK` | 全场景 | 源头保证 K 粒度 cache line 友好 |
| stepKa cache line(256B) 枚举 | `DoL1Tiling` | A 非转置可对齐 | 候选至少 256B 对齐 |
| stepKb cube/mte2 区分枚举 | `DoL1Tiling` | B 转置 ND 可对齐 | cube 放宽 128B，mte2 严 256B |
| stepKb 上限截断 6 | `DoL1Tiling` | per-group transB 小 K | 避免 issue queue 溢出，提供全载解 |
| DownwardFactor 因子取整 | `DoL1Tiling` | per-group transB | 保证 kBL1 为 groupSize 因子 |
| 非对齐非全载剪枝 | `GetInvalidFlag*` | 可对齐场景 | 避免每 K 步 cache line 浪费 |
| 小 K 强制 K 全载 | `GetL1Param` | cube-bound per-group NK, K<1024 | 避免 scale/offset 小 load 劣化 |
| 小 kBL1 剪枝 | `GetInvalidFlag` | cube-bound per-group NK 非对齐 | 保证 kBL1≥512 提升 MTE2 效率 |
| K 全载偏好 | `PreferFullloadKInPergroupNKLessCacheline` | mte2-bound per-group NK | scale 内轴 < cache line 时全载 |
| 32KB 载入量阈值 | PriorA 比较器 | mte2-bound A16W4 | 突发效率 |
| A16W4 NZ BL1 96KB 上限 | `GetInvalidFlagA16W4` | A16W4 NZ | 保证 UB 任务量足够大 |
| A16W4 NZ 尾块可分性 | `GetInvalidFlagA16W4` | A16W4 NZ | 尾块 > nBubSize 保证双 V 并行 |
| UB 容量剪枝 | `GetUbLoadSize` | per-group ND | 保证 buffer 数足够深 |
| 32B 对齐剪枝 | `GetInvalidFlagA16W8` | A16W8 B 非转置 | UB MTE2 最小粒度对齐 |
| iterateOrder 自动选 | `UpdateMte2DataSize` | A/B 均 K 全载 | 被复用张量只搬一次 |
| 满核优先 | `GetBasicBlockTiling` | 主路径 | 最大化 L2 复用 |
| 0.8× 剪枝 | `GetDefaultBasicBlockTiling` | 回退路径 | 避免核少 L2 不足 |
| vecCoreParallel | `SetAdditionalParam` | BL1 单缓冲 K 可二分 | 双 AIV 核并行 MTE2 |

---

## 9. Kernel 侧 MTE2 流水优化

Host 侧选定 L1 切分后，Kernel 侧通过 **UB MTE2 多缓冲**掩盖 MTE2 延迟。这部分由 `TEMPLATE_CUSTOM` tiling key 字段控制。

### 9.1 UB MTE2 缓冲配置

`weight_quant_batch_matmul_v2.cpp:74-82` 定义 7 种 `VecAntiQuantConfig`，由 `TEMPLATE_CUSTOM` 字段（`arch35_tiling_key.h:103-109`）选择：

```cpp
static constexpr VecAntiQuantConfig VEC_ANTIQUANT_CONFIGS[] = {
    {2, 512},  // idx 0: 2 buffer,  512 innerSize
    {4, 512},  // idx 1: 4 buffer,  512 innerSize
    {2, 1024}, // idx 2: 2 buffer, 1024 innerSize
    {4, 256},  // idx 3: 4 buffer,  256 innerSize
    {2, 512},  // idx 4: int8 {2,512}, int4 {4,512}
    {2, 256},  // idx 5: 2 buffer,  256 innerSize
    {4, 1024}, // idx 6: 4 buffer, 1024 innerSize
};
```

| `TEMPLATE_CUSTOM` | `ubMte2BufferNum` | `ubMte2InnerSize` | 含义 |
|---|---|---|---|
| `MTE2_INNER_SIZE_512_BUF_NUM_2` (0) | 2 | 512 | 双缓冲，中等 tile |
| `MTE2_INNER_SIZE_512_BUF_NUM_4` (1) | 4 | 512 | 四缓冲，中等 tile |
| `MTE2_INNER_SIZE_1024_BUF_NUM_2` (2) | 2 | 1024 | 双缓冲，大 tile |
| `MTE2_INNER_SIZE_256_BUF_NUM_4` (3) | 4 | 256 | 四缓冲，小 tile |
| `MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT` (4) | 2/4 | 512 | 默认（int8/int4 分化） |
| `MTE2_INNER_SIZE_256_BUF_NUM_2` (5) | 2 | 256 | 双缓冲，小 tile |
| `MTE2_INNER_SIZE_1024_BUF_NUM_4` (6) | 4 | 1024 | 四缓冲，大 tile |

- **`ubMte2BufferNum`**：UB 中 MTE2 输入缓冲份数（2=ping-pong，4=四缓冲）。缓冲越多，MTE2 与 V 的流水深度越大，掩盖延迟越好，但 UB 占用越大。
- **`ubMte2InnerSize`**：单次 MTE2 搬运的内轴元素数。越大则单次搬运量越大（突发效率好），但 UB 占用越大。

> **CMCT 路径**（`cmct_convertor.h:479-488`）有对应的编译期推导 `UB_MTE2_INNER_SIZE`/`UB_MTE2_BUF_NUM`，按 `TemplateCustom` 分组取值。

### 9.2 AIV 三管道流水

AIV 的 MTE2 / V / MTE3 三管道通过 UB 多缓冲与 HardEvent 同步实现流水掩盖：

```
时间 ──▶
MTE2: [搬入buf0 ████][搬入buf1 ████][搬入buf0 ████][搬入buf1 ████]   ← ubMte2BufferNum 份轮转
V:                    [算buf0 ████][算buf1 ████][算buf0 ████]         ← 反量化 Cast+Add+Mul
MTE3:                             [搬出buf0 ██][搬出buf1 ██][搬出buf0 ██] ← 写回 L1
```

同步原语（`weight_quant_batch_matmul_v2_vec_compute.h`、`reg_base_common.h`）：
- `SetFlag<MTE2_V>` / `WaitFlag<MTE2_V>`：MTE2 搬入完成 → 通知 V 可算；V 等待数据就绪。在 `CopyGmToUb`（`:378-380`）中，MTE2 搬完 weight + scale/offset 后 `SetFlag<MTE2_V>` 并立即 `WaitFlag<MTE2_V>`（自同步确保 DataCopy 完成后再递增 `ubMte2LoopIdx_`）。
- `SetFlag<V_MTE2>` / `WaitFlag<V_MTE2>`：V 算完某 buffer → 通知 MTE2 可覆盖；MTE2 下轮搬运前 `WaitVToMTE2` 等待该 buffer 释放。
- `WaitFlag<V_MTE3>` / `SetFlag<V_MTE3>`：MTE3 与 V 之间的写回同步。

> 当 `ubMte2BufferNum=4` 时，MTE2 可领先 V 最多 3 块，深度流水掩盖 GM 访存延迟。`ubMte2InnerSize` 越大，单次 MTE2 突发越长，带宽利用率越高，但 UB 占用制约上限。详见 [arch35 双缓冲详细介绍](arch35_double_buffer.md)。

### 9.3 MTE2 搬运实现：`CopyGmToUb` / `DataCopyPad2D`

`CopyGmToUb`（`weight_quant_batch_matmul_v2_vec_compute.h:359-382`）是 AIV MTE2 的核心搬运函数，按 `ubMte2InnerSize` 粒度从 GM 搬运 weight + scale/offset 到 UB：

```cpp
void CopyGmToUb(ubMte2NSize, ubMte2KSize, ubMte2NOffset, ubMte2KOffset, offsetParam) {
    // MX 场景先搬 scale 再搬 weight；其余场景先搬 weight 再搬 scale/offset
    CopyWeightGmToUb(...);           // DataCopyPad2D 搬 weight 低比特
    CopyAntiQuantParamsGmToUb(...);  // DataCopyPad2D 搬 scale/offset
    SetFlag<MTE2_V>(eventId);  WaitFlag<MTE2_V>(eventId);  // 自同步
    ubMte2LoopIdx_++;
}
```

`CopyWeightGmToUb`（`:396-423`）按 weight 格式分三条路径，均用 `DataCopyPad2D` 实现 2D 搬运，stride 即 `ubMte2InnerSize`：

| 格式 | GM 源地址布局 | DataCopyPad2D 参数 | UB 写入 stride |
|---|---|---|---|
| ND, transB | `[nOffset·kSize + kOffset]`，按 (n, k) 排列 | rows=`ubMte2NSize`, cols=`ubMte2KSize`, srcStride=`kSize` | `ubMte2InnerSize` |
| ND, !transB | `[kOffset·nSize + nOffset]`，按 (k, n) 排列 | rows=`ubMte2KSize`, cols=`ubMte2NSize`, srcStride=`nSize` | `ubMte2InnerSize` |
| NZ | `[nOffset·kAlign + kOffset·C0]`，分形排列 | rows=`CeilDiv(n, 16)`, cols=`CeilAlign(k, 16)·16`, srcStride=`kAlign·16` | `ubMte2InnerSize·16` |

> **`ubMte2InnerSize` 的作用**：它既是 MTE2 单次搬运的内轴元素数，也是 UB 中 weight 低比特区的写入 stride。`DataCopyPad2D` 把 GM 中不连续的 2D 数据搬入 UB 连续区域时，按 `ubMte2InnerSize` 跳写——有效数据紧凑存放，垃圾数据跳过。`ubMte2InnerSize` 越大，单次 `DataCopyPad2D` 的突发越长，MTE2 带宽利用率越高。

### 9.4 UB 输入缓冲覆盖同步

`weight_quant_batch_matmul_v2_vec_compute.h` 中 `WaitVToMTE2`/`SetVToMTE2`（`:327-354`）实现 UB 输入 buffer 的多缓冲覆盖同步——V 算完某 buffer 后通知 MTE2 可覆盖，避免 MTE2 抢写未消费的数据。

```cpp
void WaitVToMTE2() {
    if (likely(ubMte2LoopIdx_ > ubMte2BufferNum - 1)) {  // 前 N 轮无需等待（buffer 未被占）
        if constexpr (ubMte2BufferNum == 2 || ubMte2BufferNum == 4) {
            WaitFlag<V_MTE2>(eventId[ubMte2LoopIdx_ & (ubMte2BufferNum - 1)]);  // 按位与优化
        } else {
            WaitFlag<V_MTE2>(eventId[ubMte2LoopIdx_ % ubMte2BufferNum]);        // 取模回退
        }
    }
}
```

> **按位与优化**：`ubMte2BufferNum` 为 2 或 4（2 的幂）时，用 `bufIdx & (bufferNum - 1)` 替代 `bufIdx % bufferNum`，避免取模指令的开销。`SetVToMTE2` 用 `(ubMte2LoopIdx_ - 1) & (bufferNum - 1)` 索引上一轮 V 算完的 buffer。前 `ubMte2BufferNum` 轮（`ubMte2LoopIdx_ <= bufferNum - 1`）无需 `WaitVToMTE2`——buffer 尚未被占用，MTE2 可直接写入。

### 9.5 `vecCoreParallel`：矢量核并行度标志

`SetAdditionalParam`（`reg_base_tiling.cpp:323-337`）在特定条件下设置 `vecCoreParallel = 1`，允许两个 AIV 核并行处理同一 L1 块的不同部分：

```cpp
if (B1BufferNum == 1 &&                                          // BL1 单缓冲（无 ping-pong）
    CeilDiv(min(singleK, stepKb·baseK), kBubSize) == 2 &&        // K 方向恰好 2 个 UB 块
    nBubSize == min(singleN, stepN·baseN)) {                     // N 方向无切分
    vecCoreParallel = 1;   // 双 AIV 核各处理一半 K，并行 MTE2
}
```

> 当 BL1 单缓冲且 K 方向恰好可分为 2 个 UB 块时，两个 AIV 核可各搬一半 K 的数据（`GetSubBlockIdx()` 区分 v0/v1），实现 MTE2 并行——等效翻倍 MTE2 带宽。这是缓解 MTE2-bound 的 kernel 侧手段之一。

---

## 10. 端到端 bound 判定数据流

以一次 RegBase Tiling 为例，展示从输入到下发 kernel 的完整 bound 判定流程：

```
输入: mSize, nSize, kSize, groupSize, dtype, transA/B, weightNzFlag
  │
  ▼
SetPlatformParam(FREQUENCY=1.6, HBM_BW=1.6, L2_BW=5.4, cacheLine=256, minCacheLine=128, blockNum=32)
SetShape / SetAttr / SetDtypeBits / SetQuantType
  │
  ▼
GetBasicBlockTiling()   ← 主入口
  │
  ├─ for mDim ∈ {1,2,4,8,16,32}, nDim = 32/mDim (满核):
  │    SingleShapeTiling(table[i]):
  │      for (baseM, baseN) in 预计算表 (bwRatio>1.0 的块):
  │        重算 baseK, mte2BWRatio
  │        if baseM|singleM && baseN|singleN:          → cubeBoundResults_ (无尾, tailBWRatio=MAX)
  │        elif baseM|singleM:                          → cubeBoundResults_ (N尾, tailBWRatio=GetMte2BWRatio(...))
  │        elif baseN|singleN:                          → cubeBoundResults_ (M尾, ...)
  │        elif halfSingleM|baseM:                      → cubeBoundResults_ (M折半L形尾, ...)
  │        elif halfSingleN|baseN:                      → cubeBoundResults_ (N折半L形尾, ...)
  │
  └─ GetFinalResult():
       有 cube-bound?
       ├─ 是: sort by CompareCubeBoundResult (核多>无尾>高BWRatio)
       │      DoL1TilingForCubeBoundResult():
       │        for 胜者: DoL1Tiling(true):
       │          stepKa 以 cacheLine(256B) 为粒度; stepKb 以 minCacheLine(128B) 为粒度
       │          GetL1Param(true): 算 bufferNum; 小K全载; 3-buffer→2
       │          GetInvalidFlag(true): L1容量/group对齐/因数/kBL1≥512 剪枝
       │          UpdateMte2DataSize(): 算 MTE2 量 + iterateOrder
       │          → mte2BoundResults_
       │        sort by CompareMTE2BoundResult (dtype分派) → 取首
       │      ✅ 下发: cube-bound 块 + MTE2最优L1切分
       │
       └─ 否(无解): GetDefaultBasicBlockTiling()   ← 回退
            for mDim↓, nDim↓ (0.8× 剪枝):
              GetBasicBlockTable():
                for (baseM, baseN):
                  DoL1Tiling(false):
                    stepKa 以 cacheLine(256B) 为粒度; stepKb 以 cacheLine(256B) 为粒度
                    GetL1Param(false) / GetInvalidFlag(false) / UpdateMte2DataSize()
                    → mte2BoundResults_
            GetFinalResult() → 情况 C: "Only find mte2-bound solution"
              sort by CompareMTE2BoundResult → 取首
            ✅/❌ 下发: MTE2效率最高的非满核解
  │
  ▼
SetMatmulTiling(): 把 baseM/N/K, stepKa/Kb, depthA1/B1, iterateOrder, AL1Pingpong/BL1Pingpong 写入 TilingData
  │
  ▼
Kernel: 按 TilingData + TEMPLATE_CUSTOM(ubMte2BufferNum/InnerSize) 执行 AIV 三管道流水
```

---

## 11. 数值示例：BWRatio 与 bound 判定

以下示例取 A16W8（`aByteSize_=2` 即 FP16，`bByteSize_=1` 即 INT8），`blockNum=32`，`FREQUENCY_v100=1.6`，`HBM_BW_V100=1.6`，`L2_BW_V100=5.4`。

### 11.1 cube-bound 示例

`baseM=256, baseN=256, mDim=1, nDim=32`（1×32 分核，32 核）：

- **`BW_min`**（立方体饱和所需）：
  `16³ · 1.6 · 0.001 · 32 · (2/256 + 1/256) = 4096 · 0.0016 · 32 · 0.01172 ≈ 2.46`
- **`BW_actual`**（含 L2 复用）：
  - HBM 项：`(1·256·2 + 32·256·1) / 1.6 = 8704 / 1.6 = 5440`
  - L2 项：`((32-1)·256·2 + 256·(32-32)·1) / 5.4 = 15872 / 5.4 ≈ 2939`
  - `denom = 5440 + 2939 = 8379`
  - 分子：`32 · (256·2 + 1·256) · (32/32) = 32 · 768 = 24576`
  - `BW_actual = 24576 / 8379 ≈ 2.93`
- **`BWRatio = 2.93 / 2.46 ≈ 1.19 > 1.0`** → **cube-bound 可达**，该块进入编译期预计算表。

> 大基本块（256×256）使单个 MMAD 的供数被大量复用（`BW_min` 低），32 核满核使 L2 复用充分（`BW_actual` 高），二者共同促成 cube-bound。

### 11.2 MTE2-bound 示例

`baseM=16, baseN=16, mDim=1, nDim=1`（单核，无 L2 复用）：

- **`BW_min`**：
  `16³ · 1.6 · 0.001 · 1 · (2/16 + 1/16) = 4096 · 0.0016 · 0.1875 ≈ 1.23`
- **`BW_actual`**（单核无复用，L2 项为 0）：
  - HBM 项：`(1·16·2 + 1·16·1) / 1.6 = 48 / 1.6 = 30`
  - L2 项：`0`（`mDim·nDim - mDim = 0`，无复用）
  - `denom = 30`
  - 分子：`1 · (16·2 + 1·16) · (1/32) = 48 · 0.03125 = 1.5`
  - `BW_actual = 1.5 / 30 = 0.05`
- **`BWRatio = 0.05 / 1.23 ≈ 0.04 < 1.0`** → **MTE2-bound**，该块不进编译期表，仅可能在回退路径作为 L1 候选。

> 直觉验证：单核 + 小基本块 = 立方体算力低（单核）但供数需求相对高（小 baseM/N 使 `BW_min` 高），且无 L2 复用（`BW_actual` 极低）→ 必然 MTE2-bound。这正是求解器**优先满核 + 较大基本块**的原因。

> 注：`BW_actual` 的 `(mDim·nDim)/blockNum` 归一化因子使单核场景（`1/32`）的有效带宽被大幅缩小，反映单核无法利用多核 L2 复用。满核时该因子为 1，`BW_actual` 取满。

---

## 12. 关键源码索引

### 12.1 Host 侧 Tiling

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.cpp` | 19-31 | `DownwardFactor`（per-group transB stepKbMin 因子取整） |
| 同上 | 211-260 | `GetMinMte2BW`/`GetMte2BW`/`GetMte2BWRatio` 带宽模型 |
| 同上 | 275-310 | `UpdateMte2DataSize` MTE2 搬运量估算 + `iterateOrder` 选择 |
| 同上 | 312-353 | `GetUbLoadSize`（per-group ND UB 占用估算） |
| 同上 | 355-370 | `GetInvalidFlagForBasicBlock`（A16W8 ND-perGroup KN baseN 剪枝） |
| 同上 | 372-434 | `GetInvalidFlagA16W4`（NZ BL1 96KB 上限、尾块可分性、ND cache line 剪枝） |
| 同上 | 436-483 | `GetInvalidFlagA16W8`（B 非转置 32B 对齐、UB 容量剪枝） |
| 同上 | 485-514 | `GetInvalidFlag`（含 cube-bound 小 kBL1 剪枝 `:505-510`） |
| 同上 | 516-550 | `GetL1Param`（含 cube-bound 小 K 全载 `:536-540`，3-buffer 禁用 `:542-543`） |
| 同上 | 557-604 | `DoL1Tiling`（stepKa 256B/stepKb cube·128B·mte2·256B 区分 `:565-581`，stepKb 上限截断 6 `:584-586`） |
| 同上 | 606-646 | `GetBaseK`（baseK cache line/groupSize 对齐） |
| 同上 | 648-667 | `GetBasicBlockTable`（回退路径用，调 `DoL1Tiling(false)`） |
| 同上 | 669-703 | `GetHalfSingleShape`（halfSingleM/N 折半逻辑） |
| 同上 | 710-772 | `SingleShapeTiling`（双解集分类，五类尾块） |
| 同上 | 856-869 | `DoL1TilingForCubeBoundResult` |
| 同上 | 871-890 | `GetFinalResult`（三情况决策） |
| 同上 | 895-923 | `GetDefaultBasicBlockTiling`（回退，0.8× 剪枝） |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_tiling.h` | 32-40 | `A16W4_MAX_BL1_SIZE_NZ`/`A16W4_MAX_BUB_ELEM_SIZE_ND`/`CACHELINE_SIZE`/`MIN_CORE_DIM`/`MIN_A1_MTE2_LOAD_SIZE`/`MTE2_TAIL_BW_RATIO_MAX` 常量 |
| 同上 | 151-173 | `CompareCubeBoundResult` |
| 同上 | 189-217 | `PreferFullloadKInPergroupNKLessCacheline` |
| 同上 | 219-382 | `CompareMTE2BoundResultA16W4PriorBND/BNZ/A` |
| 同上 | 384-449 | `CompareMTE2BoundResultA16W4/A16W8/CompareMTE2BoundResult`（dtype 分派） |
| 同上 | 483-484 | `mte2BoundResults_` / `cubeBoundResults_` 容器 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_basic_block_table.h` | 59-61 | `FREQUENCY_v100`/`HBM_BW_V100`/`L2_BW_V100`（编译期） |
| 同上 | 83-104 | `CalcMte2Bw`/`CalcMinMte2Bw`（编译期 BW 模型） |
| 同上 | 124, 150 | `bwRatio > 1.0` 候选筛选门槛 |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_reg_base_tiling.cpp` | 33-44 | V100 平台常量（`FREQUENCY`/`HBM_BW`/`L2_BW`/`CACHE_LINE`/`MIN_CACHE_LINE`） |
| 同上 | 37 | `MTE2_MIN_LOAD_SIZE_V100 = 32KB` |
| 同上 | 98-102 | `PlatformParam` 填充 |
| 同上 | 198-244 | `SetMatmulTiling`（求解结果下发：depthA1/B1, iterateOrder, pingpong） |
| 同上 | 323-337 | `SetAdditionalParam`（`vecCoreParallel` 双 AIV 核并行 MTE2） |

### 12.2 Kernel 侧

| 文件 | 行 | 关键内容 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2.cpp` | 74-82 | `VEC_ANTIQUANT_CONFIGS` 7 种 UB MTE2 缓冲配置 |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | 103-109 | `WQBMMV2_TEMPLATE_MTE2_INNER_SIZE_*` 7 种 `TEMPLATE_CUSTOM` |
| `op_kernel/arch35/cmct_convertor.h` | 479-488 | `UB_MTE2_INNER_SIZE`/`UB_MTE2_BUF_NUM` 编译期推导 |
| `op_kernel/arch35/n_first/basic_block_config.h` | 58-61 | `VecAntiQuantConfig`（`ubMte2BufferNum`/`ubMte2InnerSize`） |
| 同上 | 91-196 | `GetNzBufferInfo`/`GetS8S4NzBufferInfo`/`GetNdBufferInfo`/`GetMxFp4NdBufferInfo`/`GetMxFp4NzBufferInfo`/`GetBufferConfig` 5 种 UB 布局 |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_vec_compute.h` | 327-354 | `WaitVToMTE2`/`SetVToMTE2`（按位与 buffer 轮转） |
| 同上 | 359-382 | `CopyGmToUb`（MTE2 核心搬运 + `MTE2_V` 自同步） |
| 同上 | 396-423 | `CopyWeightGmToUb`（ND transB/!transB/NZ 三路径 `DataCopyPad2D`） |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | 144-168 | AIV ND-NK 主循环（`ubMte2InnerSize` 粒度 K 循环 + `WaitVToMTE2`/`SetVToMTE2`） |
| 同上 | 197-223 | AIV ND-KN 主循环（双 V 核各搬一半 K） |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_reg_base_common.h` | 1587-1745 | RegBase UB MTE2 多缓冲同步（`MTE2_V`/`V_MTE2` HardEvent） |

---

## 13. 常见问题

**Q1：为什么 `mte2BoundResults_` 在 cube-bound 路径里也有解？**

A：`mte2BoundResults_` 的命名反映的是**排序准则**（按 MTE2 效率排序），而非容器内每个解都访存受限。cube-bound 路径中，`DoL1TilingForCubeBoundResult` 对胜出的基本块做 `DoL1Tiling(true)`，枚举出的所有合法 `(stepKa, stepKb, bufferNum)` L1 切分都进此容器，再按 `CompareMTE2BoundResult` 选 MTE2 效率最高者。即「cube-bound 选块，MTE2 效选定」。

**Q2：cube-bound 与 mte2-bound 的 L1 枚举有何不同？**

A：主要两处差异（`DoL1Tiling` 的 `isCubeBoundSolution` 参数）：
1. **stepKb 对齐粒度**：cube-bound 用 `minCacheLine`（128B，宽松），mte2-bound 用 `cacheLine`（256B，严格）。MTE2 是瓶颈时需更严对齐避免带宽浪费。注意 stepKa 不做此区分——始终用 256B，因为 A 矩阵（A16）通常比 B 大，MTE2 带宽更充裕。
2. **剪枝与全载策略**：cube-bound per-group NK 非对齐场景剪掉 `kBL1 < 512` 的解（`:505-510`），且 K<1024 时强制 K 全载（`:536-540`）——这些只在 cube-bound 时启用，因为 cube-bound 时才需额外保 MTE2 效率以维持立方体饱和。

**Q3：`HBM_BW_V100=1.6` / `L2_BW_V100=5.4` 是实测峰值吗？**

A：是用于 Tiling 求解的**建模值**，不代表纯理论峰值。它们参与 `GetMte2BW` 的分母比例计算，最终只影响候选块的相对排序（`bwRatio`），不直接用于绝对性能预测。两者比值 3.375 量化了 L2 相对 HBM 的带宽优势。

**Q4：为什么优先满核枚举？**

A：`GetMte2BW` 的 L2 项随分核数 `mDim·nDim` 增大而贡献更大（更多核复用同一 weight 列/行）。满核（32）时 L2 复用最大化，`mte2BWRatio` 最易超过 1.0 达到 cube-bound。回退路径的 0.8× 剪枝也是为避免核太少导致 L2 复用不足、MTE2 带宽下降。

**Q5：MTE2-bound 一定比 cube-bound 慢吗？**

A：是的，MTE2-bound 意味着立方体有空闲气泡，算力未打满。但 MTE2-bound 解之间仍有优劣之分——`CompareMTE2BoundResult` 选出的最优解能最大化 MTE2 带宽利用率，把性能损失降到最低。当 shape/分核/对齐条件不允许 cube-bound 时，MTE2-bound 最优解是可达的最佳选择。

**Q6：为什么 stepKa 不区分 cube/mte2 对齐粒度，而 stepKb 区分？**

A：A 矩阵是 FP16/BF16（16-bit），B 矩阵是 INT4/INT8（4/8-bit）。A 的字节数是 B 的 2-4 倍，相同 tile 下 A 的 MTE2 带宽更充裕，不易成为瓶颈。因此 stepKa 始终用 `cacheLine`（256B）严格对齐，而 stepKb 在 cube-bound 时放宽到 `minCacheLine`（128B）以枚举更多候选——B 的 MTE2 才是瓶颈高发处，cube-bound 时 B 的 MTE2 有余量可放宽。

**Q7：`vecCoreParallel` 何时启用，如何缓解 MTE2-bound？**

A：当 `B1BufferNum==1`（BL1 单缓冲）且 K 方向恰好可分为 2 个 UB 块时（`CeilDiv(kBl1, kBubSize)==2`），`vecCoreParallel=1`（`reg_base_tiling.cpp:327-336`）。此时两个 AIV 核各搬一半 K 的数据（`GetSubBlockIdx()` 区分 v0/v1），实现 MTE2 并行——等效翻倍 MTE2 带宽。但 BL1 单缓冲意味着无 ping-pong 掩盖，需 K 恰好二分才能保证两核负载均衡。

---

## 14. 相关文档

- [arch35 平台总览](arch35_overview.md)：算子公式、反量化原理、硬件层级、Tiling 路径整体框架。
- [arch35 Tiling 详细介绍](arch35_tiling.md)：五条 Tiling 路径、基本块求解器（§4.5）、TilingData/TilingKey、Host 求解全流程。
- [arch35 L2 Cache 详细介绍](arch35_l2_cache.md)：L2 带宽建模（§6）、cache line 对齐剪枝（§7）、`weightL2Cacheable` 判定、A 预加载。
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)：L1 缓冲布局、`iterateOrder` 与 L1 复用（§10）、MTE2↔MTE1 同步。
- [arch35 双缓冲详细介绍](arch35_double_buffer.md)：四层双缓冲、UB 多缓冲、AIV 三管道流水时序。
- [arch35 矢量核详细介绍](arch35_vector_core.md)：AIV 硬件、UB 布局、MTE2/V/MTE3 管道。
- [arch35 基本块详细介绍](arch35_basic_block.md)：BasicBlock 路径的块调度与 AIV/AIC 协调。
- [arch35 反量化详细介绍](arch35_antiquant.md)：两条反量化算法、各 dtype cast 路径、PerGroup 微核。
