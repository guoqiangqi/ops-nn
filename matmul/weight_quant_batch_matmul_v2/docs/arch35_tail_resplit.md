# arch35 平台 WeightQuantBatchMatmulV2 算子详细介绍（尾块重切分 Tail Resplit）

> 本文档是 `WeightQuantBatchMatmulV2` 算子在 arch35（`NpuArch::DAV_3510`，即 Ascend 950PR / 950DT / V100 平台；子型号 `__DAV_310R6__` 即 Ascend 910-55 / 310R6）上 **尾块重切分（Tail Block Re-split，简称 Tail Resplit）** 机制的专题介绍。
>
> 尾块重切分是 N-first 策略的**核心调度巧思**：当 N 轴按 `l1NMaxSize_`（256 或 128）切分为规整主块后，必然产生一个大小不足的「尾块」。若朴素地让一个核单独处理这个小尾块，则尾波（最后一轮）只有 1 个核在工作、其余核空闲，造成严重的「尾波空转」。尾块重切分通过将尾区**再细分为两级尾块（一级 / 二级）并跨核均衡**，让所有核在尾波都有活干，从而把尾波利用率从「1 核」拉到「全核」。
>
> 相关源码位置：
> - **Host 侧**（核心）：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp`——`ResplitTail()`（`:556-612`）、`RecalculateBaseBlockSize()`（`:668-712`）、`ReSetTilingAfterExtendedBaseN()`（`:714-737`）
> - **Host 侧**（头文件）：`op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.h`——`WeightQuantBatchMatmulV2TilingAS` 类
> - **Kernel 侧**（自研消费方）：`op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h`——三级遍历 `Process()`（`:75-124`）
> - **Kernel 侧**（CMCT 库消费方）：`op_kernel/arch35/cmct_convertor.h`——`BlockSchedulerTailResplitExpanded` 调度器（`:14, :31`）
> - **Tiling 数据**：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h`——`WeightQuantBatchMatmulV2ASTilingDataParams`（`:45-62`）
> - **Tiling Key 约束**：`op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h:94-95`（`WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT=2` / `N_FIRST_BASIC_BLOCK=3`）

---

## 1. 问题背景：尾波空转

### 1.1 朴素切分的困境

N-first 路径以 N 轴（weight 所在轴）为切分主轴。Host 侧将 N 方向按 L1 单次容纳上限 `l1NMaxSize_`（950 默认 256；910-55 转置 128 / 非转置 256）切分为若干「主块」，再按 `cubeNumBlocksN`（N 方向分核数）分发给各核：

```
N 轴: [主块0][主块1]...[主块 m-1][尾块]
       ◄── 每块 l1NMaxSize_ ──►  ◄─ tailN ─►
                                 (通常 < l1NMaxSize_)
```

每个核以 `cubeNumBlocksN` 为步长轮流领取主块。当主块数 `m` 恰为 `cubeNumBlocksN` 的整数倍时，所有核同时完成；否则最后一轮（尾波）只剩一个不满的尾块，由 1 个核处理，其余 `cubeNumBlocksN - 1` 个核空转：

```
cubeNumBlocksN = 4 核，m = 5 个主块 + 1 个小尾块(tailN=30):

  轮次0:  核0→主块0   核1→主块1   核2→主块2   核3→主块3   (满载)
  轮次1:  核0→主块4   核1→尾块30  核2→空闲     核3→空闲    (3/4 核空转!)
```

当 `tailN` 远小于 `l1NMaxSize_`（如 `tailN=30` vs `256`）时，这个尾块的 MTE2 带宽利用率极低，且 3 个核完全闲置，整体吞吐被尾波严重拖累。

### 1.2 解决思路：把尾区「摊薄」到多核

尾块重切分的核心思想是：**不要让尾区只占 1 个块、由 1 个核处理；而是把尾区再切成多个小块，让多核分摊**。关键在于：

1. **扩大尾区**：从主块区「匀出」一波（`cubeNumBlocksN` 个主块）并入尾区，使尾区有足够的余量做细粒度均衡。
2. **两级尾块**：把扩大后的尾区按 `tailBlockCount` 均分，大多数块取 `floor`（一级尾块），少数块各多 1 个元素（二级尾块），吸收不能整除的余数。
3. **两波扫尾**：当尾区较大时用 `2 × cubeNumBlocksN` 块（两波核）扫尾，保证单块不超过 `l1NMaxSize_`。

这样尾波从「1 核干活」变为「全核干活」，且每块尺寸接近、MTE2 效率均衡。

---

## 2. 三级块结构

经重切分后，N 轴被划分为三段：

| 块类型 | tiling 字段（大小 / 数量） | 典型大小 | 用途 |
|---|---|---|---|
| **主块**（mainBlock） | `mainBlockL1Size` / `mainBlockCount` | `l1NMaxSize_`（256 或 128） | 规整主体，MTE2 效率最高，向下对齐到 `cubeNumBlocksN` 的倍数并让出一波 |
| **一级尾块**（firstTailBlock） | `firstTailBlockL1Size` / `firstTailBlockCount` | `tailSize / tailBlockCount` | 尾部主体，多数尾块取此尺寸 |
| **二级尾块**（secondTailBlock） | `secondTailBlockL1Size` / `secondTailBlockCount` | `firstTailBlockL1Size + 1` | 余数块，比一级尾块多 1 个元素，吸收 N 不能整除的部分 |

三段在 N 轴上连续排列：

```
N 轴: [主块×mainBlockCount][一级尾块×firstTailBlockCount][二级尾块×secondTailBlockCount]
       ◄── mainBlockL1Size ──►
                                ◄── firstTailBlockL1Size ──►  ◄─ secondTailBlockL1Size ─►
```

> **二级尾块比一级尾块恰好多 1 个元素**，这是用「`floor` + 余数」均分 `tailSize` 的标准技巧：`tailSize = firstTailBlockL1Size × firstTailBlockCount + secondTailBlockL1Size × secondTailBlockCount`，其中 `secondTailBlockL1Size = firstTailBlockL1Size + 1`、`secondTailBlockCount = tailSize % tailBlockCount`。这样所有尾块尺寸最多相差 1，跨核负载极度均衡。

### 2.1 TilingData 字段

三级结构由 `WeightQuantBatchMatmulV2ASTilingDataParams`（`arch35_tiling_data.h:45-62`）承载：

| 字段 | 类型 | 含义 |
|---|---|---|
| `mainBlockL1Size` | uint32 | 主块单块大小（N 方向） |
| `mainBlockCount` | uint64 | 主块数量 |
| `firstTailBlockL1Size` | uint32 | 一级尾块单块大小 |
| `firstTailBlockCount` | uint32 | 一级尾块数量 |
| `secondTailBlockL1Size` | uint32 | 二级尾块单块大小 |
| `secondTailBlockCount` | uint32 | 二级尾块数量 |
| `cubeNumBlocksN` | uint32 | N 方向分核数（决定扫尾步长） |

> 注意 `mainBlockCount` 是 uint64 而其余为 uint32，这是历史结构体布局所致；实际值均不会超出 uint32 范围。

---

## 3. Host 侧求解算法：`ResplitTail()`

`ResplitTail()`（`adaptive_split_tiling.cpp:556-612`）是尾块重切分的求解核心。下面逐段拆解。

### 3.1 输入与初始切分

```cpp
void WeightQuantBatchMatmulV2TilingAS::ResplitTail()
{
    uint64_t mainL1SizeDefault = l1NMaxSize_;        // :558  主块基准大小(256/128)
    uint64_t nSize = matmulInfoPtr_->nSize;          // :560  N 轴总长(ND场景)
    // A16W4/A16MxFp4 Nz weight不转置场景，(n1,k1,k0,n0)，n1按16的粒度切分
    if (IsWeight4Nz()) {                             // :562
        mainL1SizeDefault = l1NMaxSize_ / BLOCK_CUBE;          // 256/16 = 16 (n1 单位)
        nSize = ops::CeilDiv(matmulInfoPtr_->nSize, BLOCK_CUBE); // :564 折叠为 n1
    }
    uint64_t mainBlockCountDefault = nSize / mainL1SizeDefault;  // :566 满主块数(向下取整)
```

- `mainL1SizeDefault`：主块基准大小。ND 场景为 `l1NMaxSize_`；NZ 场景因 N 已按 `BLOCK_CUBE=16` 折叠为 `n1`，故基准也除以 16，在 `n1` 维度上切分。
- `mainBlockCountDefault = nSize / mainL1SizeDefault`：**向下取整**的满主块数（不含尾）。

### 3.2 主块数量决策：匀出一波给尾区

```cpp
    // 主块数量较多，则匀出一个主块给尾块                      :568
    if (mainBlockCountDefault >= tilingData_->cubeNumBlocksN ||
        nSize % (mainL1SizeDefault * tilingData_->cubeNumBlocksN) == 0) {   // :569
        tilingData_->mainBlockL1Size = mainL1SizeDefault;                   // :571
        if (nSize % (mainL1SizeDefault * tilingData_->cubeNumBlocksN) == 0) { // :572
            tilingData_->mainBlockCount = mainBlockCountDefault;            // :573 整除:无尾
        } else {
            uint64_t blockCountFloorAlign = mainBlockCountDefault /
                                            tilingData_->cubeNumBlocksN *
                                            tilingData_->cubeNumBlocksN;    // :575 向下对齐到一波
            tilingData_->mainBlockCount = blockCountFloorAlign -
                                          tilingData_->cubeNumBlocksN;      // :577 再让出一波
        }
    } else {
        tilingData_->mainBlockL1Size = 0;      // :580 主块不足一波:全部归入尾区
        tilingData_->mainBlockCount = 0;       // :581
    }
    uint64_t tailSize = nSize - tilingData_->mainBlockCount *
                        tilingData_->mainBlockL1Size;                       // :583 尾区总长
```

这是算法最关键的一步，分两个分支：

**分支 A——主块够一波（`mainBlockCountDefault >= cubeNumBlocksN`）或 N 恰被一波整除**：
- 主块大小 = `mainL1SizeDefault`。
- **整除情形**（`nSize % (mainL1SizeDefault × cubeNumBlocksN) == 0`）：N 恰为一波的整数倍，无尾区，`mainBlockCount = mainBlockCountDefault`，后续 `tailSize = 0` 直接返回。
- **非整除情形**：先向下对齐到 `cubeNumBlocksN` 的倍数（`blockCountFloorAlign`），再**减去一波**（`- cubeNumBlocksN`）。这一步即「匀出一波给尾区」——把一波主块的量并入尾区，使尾区从「零碎小尾」变为「足够大块」，为后续均分提供余量。

**分支 B——主块不足一波（`mainBlockCountDefault < cubeNumBlocksN`）**：
- 主块区置空（`mainBlockL1Size = 0, mainBlockCount = 0`），**全部 N 归入尾区**。因为主块太少时分主/尾无意义，不如全部作为尾区用一波核均分。

> **为何要「匀出一波」？** 设 `nSize = 6000, l1NMaxSize_ = 256, cubeNumBlocksN = 10`：不匀出时尾区仅 `6000 - 23×256 = 112`，均分到 20 块每块仅 5.6——块过小、MTE2 头开销占比极高；匀出一波后主块数降为 10、尾区扩大到 `6000 - 10×256 = 3440`，均分到 20 块每块 172——块尺寸合理、全核满载。匀出的本质是**用主块区的少量规整损失换取尾区的大幅均衡收益**。

### 3.3 NZ 场景的块大小回乘

```cpp
    if (IsWeight4Nz()) {                                                    // :585
        tilingData_->mainBlockL1Size = tilingData_->mainBlockL1Size *
                                       static_cast<uint64_t>(BLOCK_CUBE);   // :586 n1→n
    }
```

NZ 场景下主块大小此前在 `n1` 维度上计算（除以了 16），此处回乘 `BLOCK_CUBE=16` 还原为 N 方向的真实元素数，供 kernel 侧按 N 偏移。

### 3.4 无尾早退

```cpp
    if (tailSize == 0UL) {                                                  // :589
        tilingData_->firstTailBlockL1Size = 0;                              // :590
        tilingData_->firstTailBlockCount = 0;
        tilingData_->secondTailBlockL1Size = 0;
        tilingData_->secondTailBlockCount = 0;
        return;                                                             // N 恰整除, 无尾区
    }
```

### 3.5 尾区两级均分

```cpp
    /* 一个主块+一个尾块，需要多核做2轮才能保证单次不超过基本块的最大规格。
     * 一个尾块，多核做1轮将可以保证单次不超过基本块的最大规格。
     */                                                                     // :596-598
    uint64_t tailBlockCount = mainBlockCountDefault >= tilingData_->cubeNumBlocksN ?
                              2 * tilingData_->cubeNumBlocksN :
                              tilingData_->cubeNumBlocksN;                  // :599-600
    tilingData_->firstTailBlockCount  = tailBlockCount - tailSize % tailBlockCount; // :601
    tilingData_->firstTailBlockL1Size = tailSize / tailBlockCount;                 // :602
    tilingData_->secondTailBlockCount = tailSize % tailBlockCount;                 // :603
    tilingData_->secondTailBlockL1Size = 0;                                        // :604
    if (tailSize % tailBlockCount > 0UL) {                                         // :605
        tilingData_->secondTailBlockL1Size = tilingData_->firstTailBlockL1Size + 1; // :606 多1元素
    }
    if (IsWeight4Nz()) {                                                           // :608
        tilingData_->firstTailBlockL1Size  *= BLOCK_CUBE;                          // :609
        tilingData_->secondTailBlockL1Size *= BLOCK_CUBE;                          // :610
    }
```

**`tailBlockCount`（尾块总数）的选取**：
- **`mainBlockCountDefault >= cubeNumBlocksN`（主块够一波）**：`tailBlockCount = 2 × cubeNumBlocksN`（**两波**）。因为此时尾区经「匀出一波」后较大（可达约一波的量级），需两波核才能保证单块不超过 `l1NMaxSize_`。
- **`mainBlockCountDefault < cubeNumBlocksN`（主块不足一波）**：`tailBlockCount = cubeNumBlocksN`（**一波**）。此时全部 N 归入尾区但总长不超过一波，单块自然不会超限。

**两级均分公式**（标准 `floor` + 余数均分）：
- `firstTailBlockL1Size = floor(tailSize / tailBlockCount)` —— 大多数块的尺寸。
- `secondTailBlockL1Size = firstTailBlockL1Size + 1` —— 余数块各多 1 个元素（仅当 `tailSize % tailBlockCount > 0`）。
- `firstTailBlockCount = tailBlockCount - (tailSize % tailBlockCount)` —— 一级块数量。
- `secondTailBlockCount = tailSize % tailBlockCount` —— 二级块数量（即余数）。

可验证恒等式：
$$
\text{tailSize} = \text{firstTailBlockL1Size} \times \text{firstTailBlockCount} + \text{secondTailBlockL1Size} \times \text{secondTailBlockCount}
$$

且 `firstTailBlockCount + secondTailBlockCount = tailBlockCount`，所有尾块尺寸相差不超过 1。

> **为何用 `+1` 而非向上取整？** `CeilDiv` 会让所有余数块都取 `ceil`，与 `floor` 块相差不止 1（当除数较大时）。`floor + 余数块各 +1` 保证块间尺寸差恒为 1，跨核负载最均衡，MTE2 带宽波动最小。

最后 NZ 场景再次将两级尾块大小回乘 16（`:608-611`）。

---

## 4. 完整数值算例

下面用 4 组典型形状演示 `ResplitTail()` 的完整计算，均设 `l1NMaxSize_ = 256, cubeNumBlocksN = 10`（ND 场景）。

### 4.1 算例 A：N 恰整除（无尾）

`nSize = 2560`：
- `mainBlockCountDefault = 2560 / 256 = 10`
- `2560 % (256×10) = 0` → 整除分支：`mainBlockL1Size = 256, mainBlockCount = 10`
- `tailSize = 2560 - 10×256 = 0` → 早退，`firstTailBlock* = secondTailBlock* = 0`

结果：10 个主块各 256，无尾区。10 核 1 轮满载完成。

### 4.2 算例 B：N 略超一波（匀出一波吃掉全部主块）

`nSize = 3000`：
- `mainBlockCountDefault = 3000 / 256 = 11`（向下取整）
- `11 >= 10` 且 `3000 % 2560 = 440 ≠ 0` → 非整除分支
- `blockCountFloorAlign = (11/10)*10 = 10`；`mainBlockCount = 10 - 10 = 0`（**匀出一波后主块归零**）
- `mainBlockL1Size = 256`；`tailSize = 3000 - 0 = 3000`
- `mainBlockCountDefault(11) >= 10` → `tailBlockCount = 2×10 = 20`
- `firstTailBlockL1Size = 3000 / 20 = 150`；`3000 % 20 = 0` → `secondTailBlock* = 0`
- `firstTailBlockCount = 20 - 0 = 20`

结果：0 个主块 + 20 个一级尾块各 150。20 块由 10 核分 2 轮处理（每核 2 块）。虽然「主块」名义归零，但所有块尺寸 150 规整、全核满载 2 轮，远优于「11 主块 + 1 个 184 尾块」的朴素方案——后者第 2 轮仅 2 核工作（1 核处理主块 10、1 核处理尾块 184），8 核空转。

### 4.3 算例 C：N 较大（主块与尾块并存）

`nSize = 10000`：
- `mainBlockCountDefault = 10000 / 256 = 39`
- `39 >= 10` 且 `10000 % 2560 = 2320 ≠ 0` → 非整除分支
- `blockCountFloorAlign = (39/10)*10 = 30`；`mainBlockCount = 30 - 10 = 20`
- `mainBlockL1Size = 256`；`tailSize = 10000 - 20×256 = 10000 - 5120 = 4880`
- `tailBlockCount = 2×10 = 20`
- `firstTailBlockL1Size = 4880 / 20 = 244`；`4880 % 20 = 0` → `secondTailBlock* = 0`
- `firstTailBlockCount = 20`

结果：20 个主块（256）+ 20 个一级尾块（244）。N 轴布局：

```
N: [256×20 主块][244×20 尾块]
   0────────5120──────────10000
```

10 核处理：主块 2 轮（每核 2 块）+ 尾块 2 轮（每核 2 块），共 4 轮全核满载。

### 4.4 算例 D：N 不能整除尾块数（出现二级尾块）

`nSize = 10001`：
- `mainBlockCountDefault = 39`，非整除，`mainBlockCount = 20`，`tailSize = 10001 - 5120 = 4881`
- `tailBlockCount = 20`
- `firstTailBlockL1Size = 4881 / 20 = 244`；`4881 % 20 = 1` → 有二级尾块
- `firstTailBlockCount = 20 - 1 = 19`；`secondTailBlockL1Size = 244 + 1 = 245`；`secondTailBlockCount = 1`

验证：`19×244 + 1×245 = 4636 + 245 = 4881 = tailSize` ✓

结果：20 个主块（256）+ 19 个一级尾块（244）+ 1 个二级尾块（245）。N 轴布局：

```
N: [256×20][244×19][245×1]
   0──5120──────────────10001
```

尾波 2 轮：轮 0 由 10 核处理 10 个一级尾块（244）；轮 1 由 9 核处理 9 个一级尾块（244）+ 1 核处理 1 个二级尾块（245）。所有核满载，块尺寸差仅 1。

### 4.5 算例 E：主块不足一波（全部归入尾区，一波扫尾）

`nSize = 2000, cubeNumBlocksN = 10`：
- `mainBlockCountDefault = 2000 / 256 = 7`；`7 < 10` → 分支 B
- `mainBlockL1Size = 0, mainBlockCount = 0`；`tailSize = 2000`
- `mainBlockCountDefault(7) < 10` → `tailBlockCount = 10`（一波）
- `firstTailBlockL1Size = 2000 / 10 = 200`；`2000 % 10 = 0` → `secondTailBlock* = 0`
- `firstTailBlockCount = 10`

结果：0 主块 + 10 个一级尾块各 200。10 核 1 轮满载完成。

---

## 5. NZ 场景的 16 倍缩放

W4（INT4）/ FP4 NZ weight 非转置场景下，weight 在内存中为 `(n1, k1, k0, n0)` 排布，其中 `n0 = k0 = 16`（`BLOCK_CUBE`）。因此 N 轴实际按 `n1 = CeilDiv(N, 16)` 折叠，切分在 `n1` 维度上进行：

```cpp
mainL1SizeDefault = l1NMaxSize_ / BLOCK_CUBE;        // 256/16 = 16 (n1 单位)
nSize = ops::CeilDiv(matmulInfoPtr_->nSize, BLOCK_CUBE); // N → n1
```

切分逻辑（主块数、尾块数、两级均分）全部在 `n1` 维度上计算，得到以 `n1` 为单位的块大小。最后在 `:586` 和 `:608-611` 处**回乘 16** 还原为 N 方向真实元素数：

```cpp
mainBlockL1Size      *= BLOCK_CUBE;   // :586
firstTailBlockL1Size  *= BLOCK_CUBE;  // :609
secondTailBlockL1Size *= BLOCK_CUBE;  // :610
```

> **为何要在 n1 维度切分？** NZ 格式下 N 方向的最小寻址单元是 16（一个 `n0` 块）。在 n1 维度切分天然保证所有块大小是 16 的整数倍，避免跨 `n0` 块的非对齐访问，保障 MTE2 搬运效率。块数量（`mainBlockCount` 等）不变，仅块大小按 16 缩放。

---

## 6. 配套机制：baseN 放大（`RecalculateBaseBlockSize`）

`ResplitTail()` 之后，高性能路径还会调用 `RecalculateBaseBlockSize()`（`:668-712`），针对 **N 刚超过一波核** 的场景做进一步优化——这是尾块重切分的「姊妹机制」。

### 6.1 触发条件

```cpp
if (compileInfoPtr_->aicNum * l1NMaxSize_ < matmulInfoPtr_->nSize &&        // :674 N > 一波核容量
    compileInfoPtr_->aicNum * l1NMaxSize_ * NUM_TWO > matmulInfoPtr_->nSize && // 且 <= 两波
    (antiQuantType == PER_CHANNEL || antiQuantType == PER_GROUP)) {          // :676 PerChannel/PerGroup
```

即 `aicNum × l1NMaxSize_ < N ≤ 2 × aicNum × l1NMaxSize_`（N 在 1~2 波之间）且反量化为 PerChannel/PerGroup。A16MxFp4 场景跳过（`:671-673`）。

> **为何限定此区间？** 当 N 刚超过一波核时，尾区相对较小，尾块尺寸偏小、cube 效率低。此时可把 `baseN`（cube 单次计算的 N 粒度）放大到尾块尺寸，让 cube 一次「吃满」一个尾块，减少 MMAD 迭代次数。N 在 1~2 波之间是放大 baseN 仍能装下硬件容量的窗口。

### 6.2 单波重切分 + baseN 放大

```cpp
    uint64_t tailSize = nSize - mainBlockCount * mainBlockL1Size;            // :678 复用 ResplitTail 的主块
    // NZ 场景转 n1 单位
    uint64_t tailBlockCount = tilingData_->cubeNumBlocksN;                  // :686 单波(不再两波)
    uint64_t firstTailBlockL1Size  = tailSize / tailBlockCount;             // :690
    uint64_t firstTailBlockCount   = tailBlockCount - tailSize % tailBlockCount; // :691
    uint64_t secondTailBlockL1Size = firstTailBlockL1Size + 1;              // :695 (若有余数)
    uint64_t secondTailBlockCount  = tailSize % tailBlockCount;             // :696
    uint64_t maxBlockL1Size = std::max(firstTailBlockL1Size, secondTailBlockL1Size); // :698 最大尾块
    // UB 校验用的 MTE2 内轴 N: weight 块在 UB 上按 2 个子块交替搬运, 故取最大尾块的一半
    uint64_t extendedWeightMte2N = nzSceneFlag_ ?
                                   ops::CeilDiv(maxBlockL1Size, NUM_TWO) * static_cast<uint64_t>(BLOCK_CUBE) :
                                   ops::CeilDiv(maxBlockL1Size, NUM_TWO);          // :699-701
    uint64_t extendedBaseN = nzSceneFlag_ ? maxBlockL1Size * BLOCK_CUBE :
                       ops::CeilAlign(maxBlockL1Size, BLOCK_CUBE);          // :702 放大后的 baseN
```

注意此处用 `cubeNumBlocksN`（单波）而非 `2 × cubeNumBlocksN`，因为 N 在 1~2 波之间时尾区用单波即可覆盖，且放大 baseN 后单块变大、无需两波。

此处计算出两个不同的 N 粒度，分别服务于不同校验：

- **`extendedWeightMte2N`**：UB 校验的输入。取 `CeilDiv(maxBlockL1Size, 2)`（NZ 再 ×16），即最大尾块的**一半**。之所以除 2，是因为 weight 低比特数据在 UB 上由 2 个子块（对应 CMCT 路径的 `SUB_BLOCK_NUM=2`）交替搬运，单个 MTE2 内轴只需容纳半个块。
- **`extendedBaseN`**：cube 计算的新 `baseN`。取最大尾块尺寸（NZ ×16，ND 向 16 对齐），即 cube 单次沿 N 计算的完整粒度。

### 6.3 容量校验

放大 baseN 会增加 UB/L1/L0C 占用，三道校验全部通过才生效：

| 校验函数 | 位置 | 约束 |
|---|---|---|
| `CheckUbSizeAfterExtending` | `:759-777` | weight 低比特缓冲 + FP16 缓冲 + antiquant 参数 ≤ `UB_SIZE_V100`(248KB) |
| `CheckL1SizeAfterExtending` | `:739-752` | 扩大后的 BL1 占用 ≤ L1 剩余空间（A 与 B 共享 L1） |
| `CheckL0CSizeAfterExtending` | `:754-757` | `baseM × extendedBaseN × sizeof(float) ≤ l0cSize` |

**UB 校验公式详解**（`CheckUbSizeAfterExtending`，入参为 `extendedWeightMte2N` 而非 `extendedBaseN`）：

```
weightLowBitBufferSize = extendedWeightMte2N × 1024            // :762  低比特 weight 缓冲
  若 bDtype == INT4:  weightLowBitBufferSize /= 2              // :765-766  4bit 折半
  若 mte2Config ∈ {512_BUF_NUM_4, 1024_BUF_NUM_2}:  × 2        // :768-770  双缓冲配置翻倍
weightF16BufferSize = (INT4 && NZ) ? 128KB : 66KB              // :763-764  反量化后 FP16 缓冲
antiquantParamsBufferSize = 8KB                                 // :761  antiquant 参数
约束: 三者之和 ≤ 248KB                                          // :773
```

> 注意 `weightLowBitBufferSize` 以 `extendedWeightMte2N`（最大尾块的**一半**）为基准，而非 `extendedBaseN`（完整最大尾块）。这是因为 UB 上 weight 按 2 个子块交替搬运，单次 MTE2 内轴只需半个块。INT4 场景因 4bit 打包（1 Byte 存 2 元素）再除 2；采用 4 缓冲或 1024 内轴配置时再翻倍。

**L1 校验公式详解**（`CheckL1SizeAfterExtending`）：

```
al1Size = baseM × depthA1 × baseK × sizeof(aDtype)             // :741-742  A 矩阵 L1 占用
extendedBl1Size = extendedBaseN × depthB1 × baseK × sizeof(aDtype) // :743-744  放大后 B 矩阵 L1 占用
约束: aL1MaxSize - al1Size ≥ extendedBl1Size - l1Size/2         // :748
```

> 该约束确保 A、B 共享 L1 时，B 扩大后超出半边 L1 的部分能被 A 的剩余预算吸收。`aL1MaxSize` 在有 bias 或 INT8 输出时为 240KB，否则 256KB。

### 6.4 修正 tiling 参数

校验通过后 `ReSetTilingAfterExtendedBaseN()`（`:714-737`）一次性修正：

| 参数 | 修正 | 代码 |
|---|---|---|
| `baseN` / `singleCoreN` | ← `extendedBaseN`（放大） | `:720-721` |
| `baseK` | ← `baseK / 2`（**减半**） | `:722` |
| `stepKa` / `stepKb` | ← `× 2`（翻倍） | `:723-724` |
| `depthA1` / `depthB1` | ← `× 2`（翻倍） | `:725-726` |
| `shareL0CSize` | ← `baseM × baseN × sizeof(float)` | `:727-728` |
| `firstTailBlock*` / `secondTailBlock*` | ← 本函数重算的单波切分 | `:729-736` |

> **baseN 放大、baseK 减半的物理意义**：L0A/L0B 容量有限（64KB），`baseM × baseK` 与 `baseN × baseK` 受其约束。放大 `baseN` 后若 `baseK` 不变会撑爆 L0B，故 `baseK` 减半以保持 `baseN × baseK` 乘积不变。`stepK/depth` 翻倍则补偿 K 方向迭代次数翻倍，维持 L1 上的 K 缓冲深度。本质是「**N 与 K 的等积重组**」——在 L0 容量不变的前提下，让 cube 单次沿 N 多算、沿 K 少算，提升尾块的 cube 吞吐。

> **与 `ResplitTail` 的关系**：`RecalculateBaseBlockSize` **覆写**了 `ResplitTail` 计算的 `firstTailBlock*` / `secondTailBlock*`（但 `mainBlock*` 保留）。即在高性能 + N∈(1,2] 波场景下，尾区改用单波切分 + 放大 baseN；其余场景仍沿用 `ResplitTail` 的两波切分。

---

## 7. 调用上下文：何时进入尾块重切分

尾块重切分并非在所有路径上都启用。`DoOpTiling()`（`:135-172`）按平台与场景分派：

```
DoOpTiling():
  ├─ ComputeCubeTiling(highPerfFlag)            // 核间 M×N 切分
  ├─ if (910-55):
  │     ComputeBasicTiling()                    // 910-55: 见下
  │  else:
  │     if (highPerfFlag):
  │        ComputeTailResplitTiling()           // 950 高性能: ResplitTail + SetInnerSize + Recalculate
  │     else:
  │        ComputeBasicTiling()                 // 950 非性能: 见下
  └─ if (highPerfFlag): SetPreLoad()
```

### 7.1 高性能路径：`ComputeTailResplitTiling()`

`adaptive_split_tiling.cpp:542-554`，设置 `algorithmSubCategory_ = N_FIRST_TAIL_RESPLIT`，三步：

1. **`ResplitTail()`**（`:547`）——N 轴三级尾块重切分（本文 §3）。
2. **`SetInnerSize()`**（`:550`，`:614-661`）——根据 `weightL1K`、`kSize`、`blockL1MaxSize` 在 `{256,512,1024}×{2,4}` 中挑选 MTE2 内轴 K 配置（对应 `TEMPLATE_CUSTOM`）。
3. **`RecalculateBaseBlockSize()`**（`:553`，`:668-712`）——N∈(1,2] 波时放大 baseN（本文 §6）。

高性能准入 `CheckHighPerfScene()`（`:515-531`）需 `!transA && cDtype != INT8` 且属以下之一：
- `transB && PER_CHANNEL`（A16W8/W4 ND 转置 + PerChannel）
- `mxFp4 && transB && !NZ`（MX FP4 ND 转置）
- `IsWeight4Nz()`（W4/FP4 NZ 非转置）

> 910-55 上 `CheckHighPerfScene()` 恒返回 false（`:524`），故 910-55 永不进入此路径。

### 7.2 非性能 / 910-55 路径：`ComputeBasicTiling()`

`adaptive_split_tiling.cpp:797-828`，设置 `algorithmSubCategory_ = N_FIRST_BASIC_BLOCK`，两分支：

- **transB 且非 910-55**（`:800-805`）：**仍调用 `ResplitTail()`** 做三级尾块重切分，但 `mte2Config = MTE2_INNER_SIZE_512_BUF_NUM_DEFAULT`（固定内轴配置，不做 `SetInnerSize` 择优，也不做 `RecalculateBaseBlockSize`）。
- **非 transB 或 910-55**（`:807-828`）：**N 为内轴，不做重切分**——`mainBlockL1Size = singleCoreN`，`firstTailBlockL1Size = singleCoreN`，`secondTailBlock* = 0`。尾块按 `singleCoreN` 粒度简单计数，不细分两级。

> **transB 决定 N 是否为「可重切分的外轴」**。transB=True 时 N 是 cube 的外层循环（`iterateOrder=0`，M 外 N 内），可做多级细粒度切分；transB=False 时 N 是内层循环，细粒度切分会破坏 MTE2 搬运连续性，故不重切分。

### 7.3 路径准入：`IsCapable()`

`IsCapable()`（`:76-113`）在 `DoOpTiling` 之前拦截不合规格，关键约束：

| 约束 | 条件 | 失败处理 |
|---|---|---|
| scale dtype | `antiQuantScaleDtype == DT_UINT64` | 报错退出 |
| INT4+NZ+转置 | `INT4 && NZ && (transA \|\| transB)` | 报错退出 |
| NZ c0 | `NZ && c0Size != 16` | 回退 |
| PerGroup 迁移 | `PER_GROUP` 且非 `(INT4 + NZ + groupSize∈{32,64,128,256})` | 回退 |

---

## 8. Kernel 侧消费：三级遍历

三级块结构由 kernel 侧两个执行体消费，逻辑等价。

### 8.1 自研控制器（`N_FIRST_BASIC_BLOCK`）

`WeightQuantBatchMatmulV2BasicBlockController::Process()`（`basic_block_controller.h:75-124`）按 `cubeNumBlocksN` 步长轮流遍历三段。每个核的核内坐标：

```cpp
mDimIdx_ = curBlockIdx_ / tiling_->cubeNumBlocksN;   // :68  M 方向核号
nDimIdx_ = curBlockIdx_ % tiling_->cubeNumBlocksN;   // :69  N 方向核号
```

每个核先遍历 M 方向（按 `baseM` 步进），M 内层再遍历 N 方向的三段：

```cpp
for (mInnerOffset = 0; mInnerOffset < singleCoreRealM; mInnerOffset += baseM) {
    // 1. 主块：步长 cubeNumBlocksN 轮流领取                          :92-97
    for (mainBasicBlockIdx = nDimIdx; mainBasicBlockIdx < mainBlockCount;
         mainBasicBlockIdx += cubeNumBlocksN) {
        nL1Size = mainBlockL1Size;
        nOffset = mainBasicBlockIdx * mainBlockL1Size;
        ComputeBasicBlock(...);
    }
    // 2. 一级尾块                                                      :100-108
    uint64_t tailBasicBlockIdx = nDimIdx_;
    for (; tailBasicBlockIdx < firstTailBlockCount; tailBasicBlockIdx += cubeNumBlocksN) {
        nOffset = mainBlockNOffset + tailBasicBlockIdx * firstTailBlockL1Size;
        nL1Size = min(firstTailBlockL1Size, nSize - nOffset);   // 越界裁剪
        ComputeBasicBlock(...);
    }
    // 3. 二级尾块                                                      :112-121
    for (; tailBasicBlockIdx < totalTailBlockCount; tailBasicBlockIdx += cubeNumBlocksN) {
        nOffset = firstTailBlockNOffset +
                  (tailBasicBlockIdx - firstTailBlockCount) * secondTailBlockL1Size;
        nL1Size = min(secondTailBlockL1Size, nSize - nOffset);
        ComputeBasicBlock(...);
    }
}
```

**关键点**：
- 三段共用同一个 `tailBasicBlockIdx` 变量连续推进——一级尾块循环结束后 `tailBasicBlockIdx` 自然衔接二级尾块循环（`:109` 注释「第一段尾块的最后位置，也是第二段尾块的起点」）。
- 每段都以 `cubeNumBlocksN` 为步长，保证同一轮内 `cubeNumBlocksN` 个核各拿一个不同的块（核 0 拿第 0/10/20 块，核 1 拿第 1/11/21 块，…），全核并行无冲突。
- `nL1Size = min(blockL1Size, nSize - nOffset)` 做越界裁剪（`:103-106, :116-119`），防止最后一块超出 N 边界（NZ 回乘 16 后可能出现对齐填充）。

> **M 方向尾核处理**（`:80-85`）：`singleCoreRealM = (mDimIdx_ == cubeNumBlocksM - 1) ? mSize - mDimIdx_ * singleCoreM : singleCoreM`——M 方向最后一核用剩余量，非尾核用 `singleCoreM`。这是 M 轴的「尾核」处理（单核内不再重切分，仅裁剪实际行数），与 N 轴的「尾块重切分」是不同层级的概念。

### 8.2 CMCT 库托管（`N_FIRST_TAIL_RESPLIT`）

高性能路径由 CMCT 库的 `BlockSchedulerTailResplitExpanded`（`cmct_convertor.h:14, :31`）调度。该调度器实现**同样的三级遍历逻辑**——按 `cubeNumBlocksN` 步长轮流领取主块、一级尾块、二级尾块——只是执行体由 CMCT 库的 `KernelMatmulAPrefetchBAntiquant`（`cmct_convertor.h:13, :32`）托管，并强制 `SUB_BLOCK_NUM=2`（双 AIV 子核并行反量化）。

两条子路径的三级遍历**逻辑等价、tiling 字段共享**，差异仅在执行体归属与 AIV 并行度，详见 [N-first 策略顶层文档](arch35_n_first_strategy.md) §3.2。

---

## 9. 边界场景与退化情况

| 场景 | 条件 | 行为 | 代码依据 |
|---|---|---|---|
| **N 恰整除** | `nSize % (mainL1SizeDefault × cubeNumBlocksN) == 0` | `mainBlockCount = mainBlockCountDefault`，`tailSize = 0`，早退返回，无尾块 | `:572-573, :589-595` |
| **主块不足一波** | `mainBlockCountDefault < cubeNumBlocksN` 且非整除 | 主块区置空，全部 N 归入尾区，`tailBlockCount = cubeNumBlocksN`（单波扫尾） | `:579-581, :600` |
| **主块刚好一波** | `mainBlockCountDefault == cubeNumBlocksN` 且非整除 | `blockCountFloorAlign = cubeNumBlocksN`，`mainBlockCount = 0`（匀出后归零），全部作为两波尾块 | `:575-577` |
| **尾区整除尾块数** | `tailSize % tailBlockCount == 0` | `secondTailBlock* = 0`，仅有一级尾块（无二级） | `:603-604` |
| **尾区不整除** | `tailSize % tailBlockCount > 0` | 出现 `secondTailBlockCount` 个二级尾块，各比一级多 1 | `:605-606` |
| **非 transB（N 为内轴）** | `!transB` 或 910-55 | 不重切分，`firstTailBlockL1Size = singleCoreN`，`secondTailBlock* = 0` | `:807-818` |
| **N∈(1,2] 波 + 高性能** | `aicNum×l1NMaxSize_ < N ≤ 2×...` 且 PerCh/PerGrp | `RecalculateBaseBlockSize` 覆写尾切分为单波 + 放大 baseN | `:668-712` |
| **NZ 场景** | `IsWeight4Nz()` | 切分在 n1 维度进行，块大小最终回乘 16 | `:562-565, :586, :608-611` |
| **MxFp4** | `weightMxFp4Flag_` | `RecalculateBaseBlockSize` 跳过（不放大 baseN） | `:671-673` |

---

## 10. 端到端示例

以 `M=1024, N=10001, K=4096, l1NMaxSize_=256, cubeNumBlocksN=10, aicNum=20`（高性能 + transB + PerChannel，ND 场景）为例。

### 10.1 `ResplitTail()` 结果（算例 D）

- 主块：`mainBlockL1Size=256, mainBlockCount=20`（覆盖 N=[0, 5120)）
- 一级尾块：`firstTailBlockL1Size=244, firstTailBlockCount=19`（覆盖 N=[5120, 9756)）
- 二级尾块：`secondTailBlockL1Size=245, secondTailBlockCount=1`（覆盖 N=[9756, 10001)）

### 10.2 核间任务分派（N 方向）

10 核（`cubeNumBlocksN=10`）按 `nDimIdx = blockIdx % 10` 领取，步长 10：

| 轮次 | 核0 | 核1 | ... | 核9 | 段 |
|---|---|---|---|---|---|
| 主块轮0 | 主块0 (N=0) | 主块1 (N=256) | ... | 主块9 (N=2304) | 主块 |
| 主块轮1 | 主块10 (N=2560) | 主块11 (N=2816) | ... | 主块19 (N=4864) | 主块 |
| 尾块轮0 | 一级尾0 (N=5120) | 一级尾1 (N=5364) | ... | 一级尾9 (N=7316) | 一级尾 |
| 尾块轮1 | 一级尾10+二级尾0 | 一级尾11 | ... | 一级尾18 | 一级+二级 |

尾块轮1 详细：`tailBasicBlockIdx` 从 10 开始（一级尾块循环结束后的衔接值），核0 处理一级尾10（N=7560, 244）与二级尾0（N=9756, 245）——同核内 M 循环的两次 `ComputeBasicBlock`；核1~8 各处理 1 个一级尾块（244）；核9 的 `tailBasicBlockIdx=19` 已达 `totalTailBlockCount=20` 边界，处理一级尾19（N=9512, 244）。

> 全程 4 轮（2 主 + 2 尾）每轮 10 核满载，无空转。N 尾区从「1 核处理 4881」变为「10 核分两轮处理 20 块（19×244 + 1×245）」，尾波效率提升约 10 倍。

### 10.3 `RecalculateBaseBlockSize()` 判定

`aicNum × l1NMaxSize_ = 20 × 256 = 5120`，`nSize = 10001`。`5120 < 10001` 但 `2 × 5120 = 10240 > 10001` ✓ ——N 在 (1, 2] 波之间。若 `antiQuantType == PER_CHANNEL` 则触发 baseN 放大：

- 复用主块：`tailSize = 10001 - 20×256 = 4881`
- 单波重切：`tailBlockCount = 10`，`firstTailBlockL1Size = 488`，`firstTailBlockCount = 10 - 1 = 9`，`secondTailBlockL1Size = 489`，`secondTailBlockCount = 1`
- `maxBlockL1Size = max(488, 489) = 489`
- `extendedWeightMte2N = CeilDiv(489, 2) = 245`（UB 校验用，ND 场景）
- `extendedBaseN = CeilAlign(489, 16) = 496`（cube 新 baseN）
- UB 校验：`weightLowBitBufferSize = 245 × 1024 = 245KB`（INT8 weight；若 INT4 则 `245KB / 2 = 122.5KB`）→ 取决于 `mte2Config` 是否翻倍；加 `weightF16BufferSize`(66KB) + 8KB ≤ 248KB
- L1 校验：`extendedBl1Size = 496 × depthB1 × baseK × sizeof(dtype)`，需满足 `aL1MaxSize - al1Size ≥ extendedBl1Size - l1Size/2`
- L0C 校验：`baseM × 496 × 4 ≤ l0cSize`
- 校验全部通过后：`baseN = 496, baseK /= 2, stepK*/depth* × 2`，尾切分覆写为单波 9×488 + 1×489。

> 此例中 baseN 从 256 放大到 496，cube 单次沿 N 多算 94%，尾块 cube 效率显著提升。UB 校验用的是半块粒度 `extendedWeightMte2N=245`（而非完整的 489/496），体现了 UB 上 2 子块交替搬运的设计。

---

## 11. 关键源码索引

### 11.1 Host 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.cpp` | `ResplitTail()` 尾块重切分主体 | `:556-612` |
| 同上 | 主块「匀出一波」决策 | `:568-582` |
| 同上 | 两级尾块均分 | `:599-607` |
| 同上 | NZ 16 倍缩放 | `:562-565, :586, :608-611` |
| 同上 | `RecalculateBaseBlockSize()` baseN 放大 | `:668-712` |
| 同上 | `ReSetTilingAfterExtendedBaseN()` 参数修正 | `:714-737` |
| 同上 | `CheckUbSizeAfterExtending`（入参 `extendedWeightMte2N`） | `:759-777` |
| 同上 | `CheckL1SizeAfterExtending` / `CheckL0CSizeAfterExtending` | `:739-757` |
| 同上 | `extendedWeightMte2N` / `extendedBaseN` 计算 | `:699-703` |
| 同上 | `ComputeTailResplitTiling()` 高性能三步 | `:542-554` |
| 同上 | `ComputeBasicTiling()` 非性能两分支 | `:797-828` |
| 同上 | `CheckHighPerfScene()` 高性能准入 | `:515-531` |
| 同上 | `IsCapable()` 路径准入 | `:76-113` |
| 同上 | `DoOpTiling()` 分派总入口 | `:135-172` |
| 同上 | `OptimizeMatmulTiling()` baseK 放大 | `:431-478` |
| 同上 | `REGISTER_TILING_TEMPLATE`（注册，优先级 7） | `:876-877` |
| `op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_split_tiling.h` | `WeightQuantBatchMatmulV2TilingAS` 类 | `:24-91` |

### 11.2 Kernel 侧

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block_controller.h` | `Process()` 三级遍历 | `:75-124` |
| 同上 | 核坐标 `mDimIdx/nDimIdx` | `:68-69` |
| 同上 | 主块循环 | `:92-97` |
| 同上 | 一级尾块循环 | `:100-108` |
| 同上 | 二级尾块循环（衔接一级） | `:109-121` |
| 同上 | M 方向尾核裁剪 | `:80-91` |
| `op_kernel/arch35/n_first/weight_quant_batch_matmul_v2_basic_block.h` | `ComputeBasicBlock()` 单块计算 | `:47, :253-262` |
| `op_kernel/arch35/cmct_convertor.h` | CMCT 库托管（`BlockSchedulerTailResplitExpanded`） | `:14, :31` |

### 11.3 Tiling 数据与约束

| 文件 | 关键内容 | 行号 |
|---|---|---|
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h` | `WeightQuantBatchMatmulV2ASTilingDataParams`（三级块字段） | `:45-62` |
| `op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_key.h` | `WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT=2` / `N_FIRST_BASIC_BLOCK=3` | `:94-95` |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling_key.h` | `OptimizationAlgorithmSubCategory` 枚举 | `:46-55` |
| `op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.h` | `Mte2Configuration` 枚举 | `:59-67` |

---

## 12. 关键常量速查

| 常量 | 值 | 定义位置 | 含义 |
|---|---|---|---|
| `l1NMaxSize_` | 256（950）/ 128（910-55 transB） | `adaptive_split_tiling.cpp:141-145` | L1 单次 N 方向上限，即主块基准大小 |
| `BLOCK_CUBE` | 16 | 平台常量 | NZ 格式 n0/k0 块大小，NZ 缩放因子 |
| `M_MAX_SIZE` | 256 | `adaptive_split_tiling.cpp:39` | M 方向单核上限 |
| `UB_SIZE_V100` | 248KB | `adaptive_split_tiling.cpp:47` | UB 容量上限（baseN 放大校验用） |
| `A_L1_MAX_SIZE` | 256KB | `adaptive_split_tiling.cpp:48` | A 矩阵 L1 上限（无 bias/INT8 输出） |
| `A_L1_MAX_SIZE_WITH_BIAS_QUANT` | 240KB | `adaptive_split_tiling.cpp:49` | A 矩阵 L1 上限（有 bias 或 INT8 输出） |
| `L1_MAX_SIZE` | 512KB | `adaptive_split_tiling.cpp:50` | L1 总容量 |
| `BIT4_CORRECTION_FACTOR` | 2 | `adaptive_split_tiling.cpp:44` | INT4 打包因子（1 Byte 存 2 元素），UB 校验折半用 |
| `ADAPTIVE_SPLIT_PRIORITY` | 7 | `adaptive_split_tiling.cpp:52` | AS tiling 模板注册优先级 |
| `WQBMMV2_SUB_ALGO_N_FIRST_TAIL_RESPLIT` | 2 | `arch35_tiling_key.h:94` | Tiling Key 子算法字段：尾块重切分 |
| `WQBMMV2_SUB_ALGO_N_FIRST_BASIC_BLOCK` | 3 | `arch35_tiling_key.h:95` | Tiling Key 子算法字段：基础块 |

---

## 13. 设计要点小结

1. **三级块结构**：主块（规整）+ 一级尾块（floor）+ 二级尾块（floor+1），块间尺寸差最多 1，跨核负载极度均衡。
2. **「匀出一波」是核心巧思**：主块够一波时主动让出 `cubeNumBlocksN` 个主块并入尾区，把「零碎小尾」变为「可均分大尾」，用主块区的少量规整损失换取尾区的大幅均衡收益。
3. **两波 vs 一波扫尾**：尾区较大（主块够一波）用 `2×cubeNumBlocksN` 块两波扫尾；尾区较小（主块不足一波）用 `cubeNumBlocksN` 块一波扫尾。保证单块不超 `l1NMaxSize_`。
4. **transB 决定可重切分性**：transB=True 时 N 为外轴可重切分；transB=False 时 N 为内轴不重切分（避免破坏搬运连续性）。
5. **NZ 16 倍缩放**：NZ 场景在 n1 维度切分，保证块大小 16 对齐，最后回乘还原。
6. **baseN 放大是姊妹机制**：N∈(1,2] 波时单波重切 + 放大 baseN、减半 baseK，在 L0 容量不变下提升尾块 cube 吞吐。
7. **kernel 侧三段连续遍历**：主块→一级尾块→二级尾块用同一索引变量衔接，每段步长 `cubeNumBlocksN`，全核并行无冲突。

---

## 14. 相关文档

- [arch35 总览介绍](arch35_overview.md)——算子公式、反量化原理、硬件层级、五条 Tiling 路径总览。
- [arch35 N-first 策略顶层文档](arch35_n_first_strategy.md)——BasicBlock 与 TailResplit 两条子路径的对照、Host 决策总流程、核间切分与缓存策略。
- [arch35 Tiling 详细介绍](arch35_tiling.md)——五条 Tiling 路径、TilingData/TilingKey、Host 求解。
- [arch35 Tiling Key 派发详细介绍](arch35_tiling_key_dispatch.md)——Tiling Key 16 字段布局、编译期特化表。
- [arch35 L1（TSCM）详细介绍](arch35_l1.md)——L1 缓冲布局、depthA1/B1、双缓冲。
- [arch35 L0（L0A/L0B/L0C）详细介绍](arch35_l0.md)——L0 驱动、baseK 放大、stepK。
- [arch35 UB 详细介绍](arch35_ub.md)——UB 缓冲布局、MTE2 内轴配置。
- [arch35 自适应滑窗（ASW）详细介绍](arch35_adaptive_sliding_window.md)——FixPipe 路径的尾窗口重切分（与本文的 N-first 尾块重切分是不同机制）。
