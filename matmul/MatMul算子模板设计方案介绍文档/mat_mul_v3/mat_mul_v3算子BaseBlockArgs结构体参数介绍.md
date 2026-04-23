# mat_mul_v3算子BaseBlockArgs结构体参数介绍

## 概述

`BaseBlockArgs` 结构体定义在 [mat_mul_base_block.h](https://gitcode.com/cann/ops-nn/blob/master/https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h) 中，用于存储 mat_mul_v3 算子核函数执行时的分块参数。该结构体在 `MatmulBaseKernel` 模板类中被使用，用于管理多核并行计算时的任务分配和数据偏移计算，是 mat_mul_v3 算子执行tiling和调用算子时的关键结构体参数。本文介绍**Atlas A2 训练系列产品/Atlas A2 推理系列产品**的BaseBlockArgs结构体参数。

## 分块层级体系

矩阵乘法算子采用 **四级分块** 策略，从宏观到微观依次为：

| 分块层级 | 名称       | 英文                   | 尺寸                      | 数量参数                | 含义                           |
| -------- | ---------- | ---------------------- | ------------------------- | ----------------------- | ------------------------------ |
| 第一级   | 全局矩阵   | Global Matrix          | M × N                     | 1                       | 整个输出矩阵 C                 |
| 第二级   | L2缓存块   | L2 Cache Tile          | mL2Split × nL2Split       | mTileCntL2 × nTileCntL2 | L2 缓存驻留单元，数据可常驻 L2 |
| 第三级   | 单核任务块 | Single-Core Task Block | singleCoreM × singleCoreN | mTotalCnt × nTotalCnt   | 多核任务分配的最小单元         |
| 第四级   | L0C基本块  | L0C Base Block         | baseM × baseN             | —                       | Cube Core 一次 Iterate 的单元  |

> **命名说明**：本文档使用"第一级\~第四级"作为分块层级编号，各级名称中的"L2缓存"/"L0C"等均指硬件缓存层级，与分块层级编号无关。例如"第二级 L2缓存块"表示这是分块体系的第二级，其名称中的"L2"指该块的数据驻留在 L2 缓存中。

**在 MatmulBaseKernel 中**：`singleCoreM = baseM`，`singleCoreN = baseN`，因此 **单核任务块与 L0C基本块尺寸相同**，一个单核任务块就是一次 Iterate。但在 AL1 Full Load 等场景中，`singleCoreM` 可以远大于 `baseM`，此时一个单核任务块包含多个 L0C基本块。

## 字段总表

### 第四级 L0C基本块参数

| 字段名       | 类型     | 含义                   | 数据来源             |
| ------------ | -------- | ---------------------- | -------------------- |
| `blockBaseM` | uint64_t | L0C基本块的 M 方向大小 | `matmulTiling.baseM` |
| `blockBaseN` | uint64_t | L0C基本块的 N 方向大小 | `matmulTiling.baseN` |

### 第三级 单核任务块参数

| 字段名        | 类型     | 含义                               | 数据来源                          |
| ------------- | -------- | ---------------------------------- | --------------------------------- |
| `singleCoreM` | uint64_t | 单核任务块的 M 方向大小            | 运行时更新（尾块时可能缩小）      |
| `singleCoreN` | uint64_t | 单核任务块的 N 方向大小            | 运行时更新（尾块时可能缩小）      |
| `mBaseTail`   | uint64_t | M 方向最后一个单核任务块的实际大小 | `M - (mTotalCnt-1) × singleCoreM` |
| `nBaseTail`   | uint64_t | N 方向最后一个单核任务块的实际大小 | `N - (nTotalCnt-1) × singleCoreN` |
| `mTotalCnt`   | uint64_t | M 方向单核任务块总数               | `ceil(M / singleCoreM)`           |
| `nTotalCnt`   | uint64_t | N 方向单核任务块总数               | `ceil(N / singleCoreN)`           |

### 第二级 L2缓存块参数

| 字段名            | 类型     | 含义                                       | 数据来源                            |
| ----------------- | -------- | ------------------------------------------ | ----------------------------------- |
| `mTileCntL2`      | uint64_t | M 方向 L2缓存块的数量                      | `tileL2cacheTiling.mTileCntL2`      |
| `nTileCntL2`      | uint64_t | N 方向 L2缓存块的数量                      | `tileL2cacheTiling.nTileCntL2`      |
| `mCnt`            | uint64_t | 每个 L2缓存块在 M 方向包含的单核任务块数   | `mTileBlock`或计算得出              |
| `nCnt`            | uint64_t | 每个 L2缓存块在 N 方向包含的单核任务块数   | `nTileBlock`或计算得出              |
| `totalTileCnt`    | uint64_t | 当前 L2缓存块内的单核任务块总数            | `mCnt × nCnt`                       |
| `mCntTail`        | uint64_t | M 方向最后一个 L2缓存块内的单核任务块数    | `mTotalCnt - (mTileCntL2-1) × mCnt` |
| `nCntTail`        | uint64_t | N 方向最后一个 L2缓存块内的单核任务块数    | `nTotalCnt - (nTileCntL2-1) × nCnt` |
| `mCntUse`         | uint64_t | 当前 L2缓存块实际使用的 M 方向单核任务块数 | 运行时更新                          |
| `nCntUse`         | uint64_t | 当前 L2缓存块实际使用的 N 方向单核任务块数 | 运行时更新                          |
| `mTileAddrOffset` | uint64_t | 当前 L2缓存块的 M 方向地址偏移             | `mTileIndex × mCnt × singleCoreM`   |
| `nTileAddrOffset` | uint64_t | 当前 L2缓存块的 N 方向地址偏移             | `nTileIndex × nCnt × singleCoreN`   |

### 全局矩阵 NZ 格式参数

| 字段名          | 类型     | 含义                                                         | 数据来源                         |
| --------------- | -------- | ------------------------------------------------------------ | -------------------------------- |
| `c0Size`        | uint64_t | NZ 分形格式的 C0 维度大小（数据类型相关），用于全局矩阵 NZ 内存布局和对齐计算 | `GetSizeC0()`                    |
| `alignedOriM`   | uint64_t | 全局矩阵 M 维度按 NZ 格式对齐后的大小                        | `ceil(M/alignUnit) × alignUnit`  |
| `alignedOriN`   | uint64_t | 全局矩阵 N 维度按 NZ 格式对齐后的大小                        | `ceil(N/alignUnit) × alignUnit`  |
| `alignedKaSize` | uint64_t | 全局矩阵 Ka 维度按 NZ 格式对齐后的大小                       | `ceil(Ka/alignUnit) × alignUnit` |
| `alignedKbSize` | uint64_t | 全局矩阵 Kb 维度按 NZ 格式对齐后的大小                       | `ceil(Kb/alignUnit) × alignUnit` |

### 多核负载均衡参数

| 字段名          | 类型     | 含义                                | 数据来源                           |
| --------------- | -------- | ----------------------------------- | ---------------------------------- |
| `index`         | uint64_t | 当前核处理的单核任务块索引          | 运行时计算                         |
| `round`         | uint64_t | 每个 L2缓存块内每核需处理的轮数     | `ceil(totalTileCnt / usedCoreNum)` |
| `realRound`     | uint64_t | 当前核实际处理的轮数                | 运行时计算                         |
| `preCoreNum`    | uint64_t | 前置核数（需多处理一轮的核数）      | `totalTileCnt % usedCoreNum`       |
| `rowOrder`      | uint32_t | 单核任务块遍历顺序（行优先/列优先） | `tileL2cacheTiling.calOrder`       |
| `blockIdxStart` | uint64_t | 块索引起始值                        | 运行时计算                         |
| `blockIdxEnd`   | uint64_t | 块索引结束值                        | 运行时计算                         |

### 矩阵属性参数

| 字段名         | 类型     | 含义               | 数据来源               |
| -------------- | -------- | ------------------ | ---------------------- |
| `isTransposeA` | bool     | A 矩阵是否转置     | `matmulRunInfo.transA` |
| `isTransposeB` | bool     | B 矩阵是否转置     | `matmulRunInfo.transB` |
| `isHf32`       | uint32_t | 是否使用 HF32 格式 | `matmulRunInfo.isHf32` |

---

## 字段详细说明

### 第四级 L0C基本块参数

#### `blockBaseM` 和 `blockBaseN`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.blockBaseM = static_cast<uint64_t>(matmulTilingData_->matmulTiling.baseM);
params_.blockBaseN = static_cast<uint64_t>(matmulTilingData_->matmulTiling.baseN);
```

**Tiling 侧确定逻辑** ([matmul\_v3\_base\_tiling.cpp](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp)):

`baseM`/`baseN` 由硬件 L0C 缓冲区大小和转置状态共同决定：

| 条件                | baseM           | baseN           |
| ------------------- | --------------- | --------------- |
| L0C = 256KB         | 256             | 256             |
| L0C = 128KB, 不转置 | 128             | 256             |
| L0C = 128KB, A转置  | 256             | 128             |
| L0C = 128KB, AB转置 | 256             | 128             |
| L0C = 128KB, B转置  | 根据M/N大小选择 | 根据M/N大小选择 |

**约束**：`baseM × baseN ≤ L0CSize / sizeof(float)`（典型值 32768 = 128×256）

---

### 第三级 单核任务块参数

#### `mTotalCnt` 和 `nTotalCnt`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.mTotalCnt = ceil(M / singleCoreM);  // M 方向单核任务块总数
params_.nTotalCnt = ceil(N / singleCoreN);  // N 方向单核任务块总数
```

**含义**：将全局矩阵按 `singleCoreM × singleCoreN` 切分后，M/N 方向各有多少个单核任务块。

---

#### `mBaseTail` 和 `nBaseTail`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.mBaseTail = M - (mTotalCnt - 1) * singleCoreM;  // M 方向最后一个单核任务块的实际大小
params_.nBaseTail = N - (nTotalCnt - 1) * singleCoreN;  // N 方向最后一个单核任务块的实际大小
```

**含义**：当 M 不能被 `singleCoreM` 整除时，M 方向最后一个单核任务块比标准块小。`mBaseTail` 记录其实际大小，用于 `UpdateBlockParams` 中正确设置尾块的 `singleCoreM`/`singleCoreN`。

---

#### `singleCoreM` 和 `singleCoreN`

**运行时更新逻辑** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
void UpdateBlockParams(mTileIndex, nTileIndex) {
    if (是M和N方向的尾L2缓存块 && 是最后一个单核任务块)
        singleCoreM = mBaseTail;  singleCoreN = nBaseTail;
    else if (是M方向的尾L2缓存块 && 是M方向最后一个单核任务块)
        singleCoreM = mBaseTail;  singleCoreN = tiling.singleCoreN;
    else if (是N方向的尾L2缓存块 && 是N方向最后一个单核任务块)
        singleCoreM = tiling.singleCoreM;  singleCoreN = nBaseTail;
    else
        singleCoreM = tiling.singleCoreM;  singleCoreN = tiling.singleCoreN;
}
```

**在 Base Kernel 中**：`tiling.singleCoreM = baseM`，`tiling.singleCoreN = baseN`，所以非尾块的单核任务块大小等于 L0C基本块大小。

---

### 第二级 L2缓存块参数

#### `mTileCntL2` 和 `nTileCntL2`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.mTileCntL2 = tilingL2.mTileCntL2;  // M 方向 L2缓存块的数量
params_.nTileCntL2 = tilingL2.nTileCntL2;  // N 方向 L2缓存块的数量
```

**Tiling 侧确定逻辑** ([matmul\_v3\_base\_tiling.cpp](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp)):

```
mTileCntL2 = ceil(M / (mTileBlock × baseM))
nTileCntL2 = ceil(N / (nTileBlock × baseN))
```

其中 `mTileBlock`/`nTileBlock` 由 `DoL2CacheTiling` 确定：

* **小数据量**（总数据量 ≤ l2Ratio × 100MB）：`mL2Split = M`，不切分
* **大数据量**：通过 `CalcTile` 搜索最优 `mL2Split`/`nL2Split`，使 L2缓存块数据量不超过 L2 容量
* **默认策略**：`mTileBlock = min(4, ceil(M/baseM))`，`nTileBlock = min(aicNum/4, ceil(N/baseN))`

---

#### `mCnt` 和 `nCnt`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
// 路径1：间接计算
params_.mCnt = ceil(mTotalCnt / mTileCntL2);
params_.nCnt = ceil(nTotalCnt / nTileCntL2);

// 路径2：直接使用 tiling 侧指定值（优先级更高）
if (tilingL2.mTileBlock > 0 && tilingL2.nTileBlock > 0) {
    params_.mCnt = tilingL2.mTileBlock;
    params_.nCnt = tilingL2.nTileBlock;
}
```

**含义**：每个 L2缓存块在 M/N 方向包含多少个单核任务块。

**两条路径的关系**：

* 路径 2 优先：当 tiling 侧显式设置了 `mTileBlock`/`nTileBlock` 时直接使用
* 路径 1 兜底：当 `mTileBlock = 0` 时，通过 `ceil(mTotalCnt / mTileCntL2)` 反推

**在 Base Kernel 中**：`mTileBlock = ceil(mL2Split / baseM)`，因为 `singleCoreM = baseM`，所以 `mTileBlock` 同时等于 L2缓存块内 M 方向的单核任务块数和 L0C基本块数。

---

#### `mCntTail` 和 `nCntTail`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.mCntTail = mTotalCnt - (mTileCntL2 - 1) * mCnt;
params_.nCntTail = nTotalCnt - (nTileCntL2 - 1) * nCnt;
```

**含义**：最后一个 L2缓存块内的单核任务块数可能少于标准值。`mCntTail`/`nCntTail` 记录最后一个 L2缓存块在 M/N 方向的实际单核任务块数。

---

#### `mTileAddrOffset` 和 `nTileAddrOffset`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.mTileAddrOffset = mTileIndex * mCnt * singleCoreM;
params_.nTileAddrOffset = nTileIndex * nCnt * singleCoreN;
```

**含义**：当前 L2缓存块在全局矩阵中的地址偏移（以矩阵元素为单位）。等于前面所有 L2缓存块覆盖的矩阵维度之和。

---

#### `mCntUse` 和 `nCntUse`

**运行时更新逻辑** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
void UpdateBlockCnt(mTileIndex, nTileIndex) {
    if (M和N方向都是尾L2缓存块)
        mCntUse = mCntTail;  nCntUse = nCntTail;
    else if (仅M方向是尾L2缓存块)
        mCntUse = mCntTail;  nCntUse = nCnt;
    else if (仅N方向是尾L2缓存块)
        mCntUse = mCnt;      nCntUse = nCntTail;
    else
        mCntUse = mCnt;      nCntUse = nCnt;
}
```

**含义**：当前 L2缓存块实际使用的 M/N 方向单核任务块数。非尾 L2缓存块使用 `mCnt`/`nCnt`，尾 L2缓存块使用 `mCntTail`/`nCntTail`。

---

### 全局矩阵 NZ 格式参数

#### `c0Size`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.c0Size = 0;
using A_T = typename A_TYPE::T;
GetSizeC0<A_T>(params_.c0Size);
```

**GetSizeC0 定义** ([mat\_mul\_v3\_common.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_common.h)):

```cpp
if (sizeof(T) == sizeof(float))   c0Size = 8;
else if (sizeof(T) == sizeof(int8_t)) c0Size = 32;
else                                c0Size = 16;  // fp16/bf16
```

**含义**：NZ 分形格式的 C0 维度大小，由输入数据类型决定。它不是某个分块层级的属性，而是全局矩阵 NZ 内存布局的基础参数，用于：

1. 计算全局矩阵各维度的 NZ 对齐大小（`alignedOriM` 等）
2. NZ 格式下的全局内存地址偏移计算（`CalcGMOffset`）
3. 设置 Matmul API 的原始形状（`SetOrgShape`）

---

#### `alignedOriM`, `alignedOriN`, `alignedKaSize`, `alignedKbSize`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

这些字段是**全局矩阵各维度按 NZ 分形格式对齐后的大小**，而非某个分块层级的属性。它们的计算输入是全局矩阵维度（M, N, Ka, Kb），而非 baseM/baseN 等分块参数。

对齐规则取决于矩阵是否转置（转置改变了 NZ 格式中内外轴的对齐要求）：

| 字段            | 非转置                     | 转置                       |
| --------------- | -------------------------- | -------------------------- |
| `alignedOriM`   | `ceil(M/16) × 16`          | `ceil(M/c0Size) × c0Size`  |
| `alignedKaSize` | `ceil(Ka/c0Size) × c0Size` | `ceil(Ka/16) × 16`         |
| `alignedOriN`   | `ceil(N/c0Size) × c0Size`  | `ceil(N/16) × 16`          |
| `alignedKbSize` | `ceil(Kb/16) × 16`         | `ceil(Kb/c0Size) × c0Size` |

其中 `ALIGNED_H = 16`，是硬件对齐的基本单位。

**使用场景**：

1. **`SetOrgShape`** — 告知 Matmul API 全局矩阵在 NZ 格式下的真实形状：

    ```cpp
    mm_.SetOrgShape(alignedOriM, alignedOriN, alignedKaSize, alignedKbSize, N);
    ```

2. **`CalcGMOffset`** — 计算 NZ 格式下各单核任务块在全局内存中的地址偏移：

    ```cpp
    // A 矩阵 NZ 偏移使用 alignedKaSize
    offset_.offsetA = mCntIndex * singleCoreM * params_.alignedKaSize + ...;
    // B 矩阵 NZ 偏移使用 alignedKbSize
    offset_.offsetB = nCntIndex * singleCoreN * params_.alignedKbSize + ...;
    // C 矩阵 NZ 偏移使用 c0Size
    offset_.offsetC = mCntIndex * singleCoreM * params_.c0Size + ...;
    ```

**为什么归类为全局矩阵参数**：这些参数描述的是全局矩阵在 NZ 格式下的内存布局，其计算输入为全局维度 M/N/Ka/Kb，与 baseM/baseN 无关。它们在所有分块层级中保持不变，用于将任意层级的块索引映射到正确的全局内存地址。

---

### 多核负载均衡参数

#### `round` 和 `preCoreNum`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.round = ceil(totalTileCnt / usedCoreNum);
params_.preCoreNum = totalTileCnt % usedCoreNum;
```

**含义**：

* `round`：当前 L2缓存块内，每个核需要处理的轮数
* `preCoreNum`：前 `preCoreNum` 个核需要多处理一轮（负载均衡）

**示例**：`totalTileCnt = 10`，`usedCoreNum = 4` → `round = 3`，`preCoreNum = 2` → 核0、核1处理3轮，核2、核3处理2轮

---

#### `rowOrder`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.rowOrder = tilingL2.calOrder;
```

**常量定义** ([mat\_mul\_v3\_common.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_v3_common.h)):

```
ROW_FIRST = 1  → 行优先遍历单核任务块
COL_FIRST = 2  → 列优先遍历单核任务块
```

---

### 矩阵属性参数

#### `isTransposeA`, `isTransposeB`, `isHf32`

**来源代码** ([mat\_mul\_base\_block.h](https://gitcode.com/cann/ops-nn/tree/master/matmul/mat_mul_v3/op_kernel/mat_mul_base_block.h)):

```cpp
params_.isTransposeA = matmulTilingData_->matmulRunInfo.transA;
params_.isTransposeB = matmulTilingData_->matmulRunInfo.transB;
params_.isHf32 = matmulTilingData_->matmulRunInfo.isHf32;
```

* `isTransposeA`：A 矩阵是否转置，影响 NZ 格式对齐和地址偏移计算
* `isTransposeB`：B 矩阵是否转置
* `isHf32`：是否使用 HF32 格式计算

---

## Kernel 中的遍历流程

在 `MatmulBaseKernel::Process` 中，四级分块的嵌套遍历如下：

```cpp
// 第二级：遍历 M 方向的 L2缓存块
for (mTileIndex = 0; mTileIndex < mTileCntL2; mTileIndex++) {
    // 第二级：遍历 N 方向的 L2缓存块
    for (nTileIndex = 0; nTileIndex < nTileCntL2; nTileIndex++) {
        UpdateBlockCnt(mTileIndex, nTileIndex);  // 更新当前 L2缓存块的单核任务块数
        InitBlockIndex(index);                    // 初始化核间负载均衡
        // 第三级：每个核遍历分配给自己的单核任务块
        for (j = 0; j < realRound; j++) {
            UpdateBlockParams(...);   // 确定当前单核任务块大小（尾块可能缩小）
            CalcGMOffset(...);        // 计算当前单核任务块在 GM 中的地址偏移
            // 第四级：执行一次 L0C基本块的矩阵乘（Base Kernel 中第三级=第四级，一次 Iterate 即可）
            mm_.SetSingleShape(singleCoreM, singleCoreN, singleCoreK);
            mm_.Iterate();            // 第四级: baseM × baseN 的 Cube Core 计算
            mm_.GetTensorC(...);      // 写回结果
            UpdateBlockIndex();       // 移到下一个单核任务块
        }
    }
}
```

---

## 数值示例

**场景**：`M=4096, N=8192, K=4096, fp16, baseM=128, baseN=256, aicNum=24`

```
第四级 L0C基本块:
  baseM = 128, baseN = 256
  每个 L0C基本块输出 128×256 的结果

第三级 单核任务块（Base Kernel 中 = L0C基本块）:
  singleCoreM = baseM = 128
  singleCoreN = baseN = 256
  mTotalCnt = ceil(4096/128) = 32     // M方向32个单核任务块
  nTotalCnt = ceil(8192/256) = 32     // N方向32个单核任务块
  mBaseTail = 4096 - 31×128 = 128     // M方向整除，尾块=标准块
  nBaseTail = 8192 - 31×256 = 256     // N方向整除，尾块=标准块

第二级 L2缓存块（默认策略）:
  mTileBlock = min(4, 32) = 4         // 每个L2缓存块 M方向4个单核任务块
  nTileBlock = min(6, 32) = 6         // 每个L2缓存块 N方向6个单核任务块
  mTileCntL2 = ceil(32/4) = 8         // M方向8个L2缓存块
  nTileCntL2 = ceil(32/6) = 6         // N方向6个L2缓存块
  mCnt = 4, nCnt = 6
  totalTileCnt = 4×6 = 24             // 每个L2缓存块内24个单核任务块
  round = ceil(24/24) = 1             // 每核1轮
  mCntTail = 32 - 7×4 = 4            // 尾L2缓存块的M方向单核任务块数
  nCntTail = 32 - 5×6 = 2            // 尾L2缓存块的N方向单核任务块数
```

---

## 术语对照表

| 分块层级 | 名称             | 代码变量                                                     | Tiling 侧变量                                            | 曾用名/别名                        |
| -------- | ---------------- | ------------------------------------------------------------ | -------------------------------------------------------- | ---------------------------------- |
| 第一级   | 全局矩阵         | M, N                                                         | mValue, nValue                                           | L0 全局矩阵                        |
| —        | 全局矩阵 NZ 格式 | alignedOriM, alignedOriN, alignedKaSize, alignedKbSize, c0Size | —                                                        | 曾被误归类为 L0C基本块参数         |
| 第二级   | L2缓存块         | mTileCntL2, nTileCntL2, mCnt, nCnt                           | mTile, nTile, mTileBlock, nTileBlock, mL2Split, nL2Split | L1 L2缓存块, L2 Tile, L2缓存基本块 |
| 第三级   | 单核任务块       | singleCoreM, singleCoreN, mTotalCnt, nTotalCnt               | singleCoreM, singleCoreN                                 | L2 单核任务块, 基本块, base块      |
| 第四级   | L0C基本块        | blockBaseM, blockBaseN                                       | baseM, baseN                                             | L3 L0C基本块, 基本块, base块       |