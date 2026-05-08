# RMSNormGrad Arch35 Dgamma 模板逻辑总结

## 1. 算子入口与 Tiling Key 路由

Arch35 的 kernel 入口位于 `op_kernel/rms_norm_grad_apt.cpp`。根据 Tiling Key 的不同，dx 与 dgamma 会组合使用不同的模板：

| Tiling Key | dx 模板 | dgamma 模板 | 场景说明 |
|-----------|---------|-------------|---------|
| 7000 | `RegbaseDxFullLoad` | `RegbaseDgamma::Process` | dx 全载 + dgamma 全载（行数较小，UB 可一次性装下所有行） |
| 7001 | `RegbaseDxFullLoad` | `RegbaseDgamma::ProcessWithLargeRows` | dx 全载 + dgamma WithLargeRows（行数大，UB 需分块） |
| 7010 | `RegbaseDxSplitD` | `RegbaseDgamma::Process` | dx SplitD + dgamma 全载 |
| 7011 | `RegbaseDxSplitD` | `RegbaseDgamma::ProcessWithLargeRows` | dx SplitD + dgamma WithLargeRows |
| 9000 | `RegbaseDxFullLoad` | `RmsNormGradDgammaBigM` | dx 全载 + dgamma BigM（M 维度极大） |
| 9010 | `RegbaseDxSplitD` | `RmsNormGradDgammaBigM` | dx SplitD + dgamma BigM |
| 8000 | - | `EmptyDgamma` | dgamma 输出 NaN（空算子场景） |

Tiling 注册优先级：`BigM(100) > Regbase(200) > Empty(300)`，即优先判断 BigM 条件，再判断 Regbase 条件。

---

## 2. Dgamma 全载模板（`RegbaseDgamma::Process` / `CalcDgamma`）

### 2.1 触发条件

Tiling 逻辑在 `op_host/rms_norm_grad_regbase_tiling.cpp` 的 `CalcTilingDataDgamma` 中：

```cpp
int64_t inputUbSizeForOneColSet = GetSizeOfBlockAlign(rows_ * FLOATBYTESIZE) * vlFp32_;
int64_t outputUbSizeForOneColSet = GetSizeOfBlockAlign((rows_ + 1) * FLOATBYTESIZE) * vlFp32_;
if (static_cast<int64_t>(ubSize_) >= TWO * (inputUbSizeForOneColSet + outputUbSizeForOneColSet)) {
    isFullLoadDG_ = true;
    rowsPerUBDG_ = rows_;
}
```

当 UB 容量足够一次性容纳 **全部行** 的输入（dy + x + rstd）和输出（dgamma）时，走全载路径。此时 `rowsPerUBDG_ = rows_`，不需要跨 UB 分块。

### 2.2 核级并行策略

- **按列分核（N 轴分核）**：将 `cols` 按 `vlFp32_`（64）划分为 `col_sets`，每个核处理一个或多个 `col_set`（64 列）。
- 每个核内再按 `colsPerUB_`（即 `vlFp32_`）循环处理列。

### 2.3 单核计算流程（`CalcDgamma`）

```
1. CopyInputsToUB:  将 dy、x、rstd 从 GM 拷贝到 UB（一次性拷贝全部 rows）
2. VFCalcPreDgamma: 对每行，逐向量计算 dy * x * rstd，结果展开存到 dgammaOutAddr
                    展开方式：每行占 colsPerLoopAlign_ 个 float，共 rows 行
3. 尾行处理（若 rowsTailDG_ > 0）:
   - VFDuplicateRows: 将尾行区域（从 rows * vlFp32_ 开始）填充为 0
   - VFHandleTailRows:  将尾行的计算结果累加到主结果（处理非2的幂行数）
   - VFBinaryReduceSumWithoutTail: 对主行数（对齐到2的幂）做二分累加
4. 无尾行:
   - VFBinaryReduceSumWithoutTail: 直接对全部 rows 做二分累加
5. CopyDgammaToGm:  将累加结果（1 x cols）拷贝回 GM
```

### 2.4 二分累加核心（`VFBinaryReduceSumWithoutTail`）

假设行数 `rows` 已对齐到 2 的幂，计算逻辑如下：

- **Level2**：`rows / 16` 组，每组 16 个元素通过 `reduceSumCompressedBy8`（实际处理 16 个元素，两两相加 4 轮后压缩为 1 个）压缩为 1 个。
- **Level1**：若 Level2 结果仍大于 16，继续按 16 分组压缩。
- **Level0**：最终剩余 16/8/4/2 个元素时，分别调用对应的 `reduceSumCompressedBy{8,4,2,1}` 压缩为 1 个最终结果。

本质上是**基于寄存器的二叉树归约**，避免使用 `ReduceSum` API，完全通过 `DataCopy + Add` 在向量寄存器中完成。

### 2.5 尾行处理（`VFHandleTailRows`）

当 `rows` 不是 2 的幂时，存在 `rowsTailDG_` 个尾行：

- 先对主块（`rows - rowsTailDG_`，已为 2 的幂）做二分累加。
- 尾行的累加通过 `VFHandleTailRows` 处理：将尾行数据按 8 组一组，通过 `reduceSumCompressedBy8WithOutPad` / `reduceSumCompressedBy8WithPad` 累加到主结果中。`WithPad` 版本带边界检查，防止越界。

---

## 3. Dgamma WithLargeRows 模板（`RegbaseDgamma::ProcessWithLargeRows`）

### 3.1 触发条件

当 UB 无法一次性装下所有行时（`isFullLoadDG_ = false`），Tiling 会反算 UB 能容纳的最大行数：

```cpp
maxRowsNumDG_ = ubSize_ / BUFFER_NUM / ((vlFp32_ * 4 + TWO) * FLOATBYTESIZE);
rowsPerUBDG_ = std::pow(TWO, NearestLowerPowerOfTwo(maxRowsNumDG_));
```

`rowsPerUBDG_` 取小于等于最大容纳行数的**最大 2 的幂**。

### 3.2 核心思想

将 `rows` 切分为多个大小为 `rowsPerUBDG_` 的 UB 块，每个块独立计算局部 dgamma，然后通过**跨 UB 块的层级累加（二叉树缓存）**得到最终结果。

### 3.3 块划分与 Tiling 参数

| 参数 | 含义 |
|------|------|
| `totalBlockCountDG_` | 总行数对应的 UB 块总数 = ceil(rows / rowsPerUBDG_) |
| `mainBlockCountDG_` | 主块数（不含尾块）= totalBlockCountDG_ - 1（若存在尾块） |
| `tailBlockCountwithPadDG_` | 尾块数（rows 不对齐 rowsPerUBDG_），0 或 1 |
| `binaryAddKDG_` | 小于等于 mainBlockCountDG_ 的最大 2 的幂的指数 |
| `powerOfTwoBlockCountDG_` | 2^binaryAddKDG_ |
| `tailBlockCountWithoutPadDG_` | 非 2 的幂的剩余块数 = mainBlockCountDG_ - powerOfTwoBlockCountDG_ |

### 3.4 计算流程

#### 场景 A：总行数是 2 的幂（`isPowerofTwoRows = true`）

调用 `HandlingLargeRows2KAlign`：

```
对每个 UB 块 i（0 ~ mainBlockCountDG_-1）:
    1. CalcLargeRowsDgamma:
       - 拷贝该块的 dy、x、rstd 到 UB
       - VFCalcPreDgamma: 计算 dy * x * rstd
       - VFBinaryReduceSumWithoutTail: 对该块内 rowsPerUBDG_ 行做二分累加
       - UpdateCache: 将累加结果按二叉树层级写入 binaryAddCacheQueue_
    2. cacheID = GetCacheID(i)  # 由 i ^ (i+1) 的 popcount 决定层级

最后从 binaryAddCacheQueue_ 取出缓存结果，拷贝到 GM
```

`UpdateCache` 的实现：利用 `cacheID` 作为二叉树深度，将当前块的结果与缓存中同层的历史结果相加，再写回对应层级。这相当于在 UB 内模拟了一个**二叉树累加器**。

#### 场景 B：总行数不是 2 的幂（`isPowerofTwoRows = false`）

调用 `HandlingLargeRows2KUnAlign`：

```
Step 1: 处理 "row对齐尾块"（tailBlockCountWithoutPadDG 个）
    - 每个块对应一个正常块 + 一个尾块（共用同一个尾行数据）
    - CalcLargeRowsDgammaWithPad:
      * 正常块：CalcLargeRowsDgamma 相同流程
      * 尾块：拷贝尾行 dy、x、rstd，计算后通过 VFHandleTailRowsWithTwoBuffer
        将尾块结果累加到正常块结果中
      * 再对合并后的结果做 VFBinaryReduceSumWithoutTail
      * UpdateCache 写入缓存

Step 2: 处理 "row不对齐尾块"（tailBlockCountwithPadDG 个，通常为1）
    - 逻辑同 Step 1，但尾块使用固定的偏移（所有剩余行）

Step 3: 处理 "正常主块"（powerOfTwoBlockCountDG 个）
    - 直接调用 CalcLargeRowsDgamma，无尾行处理
```

### 3.5 `GetCacheID` 原理

```cpp
__aicore__ inline int64_t GetCacheID(const int64_t idx) {
    return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1;
}
```

利用 `idx ^ (idx + 1)` 的结果中 1 的个数（popcount）减 1，得到当前索引在二叉树中的**层级深度**。这确保了相邻块的结果在正确的层级合并，最终收敛到根节点（完整累加结果）。

---

## 4. Dgamma BigM 模板（`RmsNormGradDgammaBigM`）

### 4.1 触发条件

`op_host/rms_norm_grad_regbase_big_m_tiling.cpp` 的 `IsCapable`：

```cpp
// 条件1: 按N轴分核数不超过总核数一半（否则N轴分核更优）
if (cols_ > static_cast<int64_t>(vlFp32_ * aivCoreNum_ / 2)) return false;

// 条件2: M >= 2*N 且 M >= MFACTOR_DEFAULT * aivCoreNum_ / 2（M足够大）
if (rows_ < cols_ * 2 || rows_ < static_cast<int64_t>(64 * aivCoreNum_ / 2)) return false;
```

**核心判断**：当 M（行数）远大于 N（列数），且按 N 轴分核无法充分利用核资源时，改用 **M 轴分核**策略。

### 4.2 整体架构：两阶段计算

BigM 模板采用 **Stage0（核内计算）+ Stage1（核间累加）** 的两阶段设计：

```
Stage 0: 每个核独立处理一部分行，计算局部 dgamma，写入 workspace
SyncAll: 核间同步（所有核等待 Stage0 完成）
Stage 1: 仅 0 核执行，从 workspace 读取所有核的局部结果，累加得到最终 dgamma
```

### 4.3 Stage 0：核内计算

#### M 轴分核策略

- 将 `rows` 均分为 `usedCoreNumDgamma_` 份，每份 `mPerBlock` 行。
- 存在 `remainder` 个核多处理 1 行（`mToProcessMainBlock = mPerBlock + 1`），其余核处理 `mToProcessTailBlock = mPerBlock` 行。
- 每核再根据 `MFACTOR_DEFAULT`（64）将行分成 `mFactorBlockAligned` 大小的块。

#### 单核内部循环（`ProcessStg0`）

```
对 N 轴的每个 nfactor 块（N 轴也分块，默认 nFactorBlockAligned）:
    对 M 轴的每个 basicBlock:
        1. ProcessMainBlock:
           - CopyInDyAndX: 拷贝 dy、x（mfactor x nfactor）
           - CopyInRstd: 拷贝 rstd（mfactor）
           - ComputeDgammaTmpMain: 计算 dy * x * rstd，存到 dgammaCalcTensor_
        2. ProcessFoldBlock（若有尾行）:
           - 处理未对齐到 mFactorBlockAligned 的尾行
           - ComputeDgammaTmpFold: 同上，但结果累加到 dgammaCalcTensor_（非覆盖）
        3. ProcessSummation:
           - ReduceSum<RA, true>(reduceOutTmpTensor_, dgammaCalcTensor_, srcShape)
           - UpdateCache: 将 ReduceSum 结果按层级累加到 reduceCacheTensor_

    最后将 reduceCacheTensor_[ResultCacheID] 拷贝到 dgammaTmpOutQueue_
    CopyOutDgammaTmpStg0: 输出到 workspace（dgammaTmpGm_）
```

#### 关键参数（Tiling 计算）

| 参数 | 计算方式 |
|------|---------|
| `mLoop` | `mToProcess / mFactorBlockAligned`（完整块数） |
| `mTotalLoop` | `CeilDiv(mToProcess, mFactorBlockAligned)`（含尾块的总块数） |
| `mTail` | `mToProcess - mLoop * mFactorBlockAligned`（尾行数） |
| `basicBlockLoop` | `FindNearestPower2(mTotalLoop)`（小于等于总块数的最大2的幂） |
| `mainFoldCount` | `mLoop - basicBlockLoop`（超出2的幂的完整块数） |
| `cacheBufferCount` | `log2(basicBlockLoop) + 1`（二叉树缓存层数） |
| `resultCacheID` | `GetCacheID(basicBlockLoop - 1)`（最终结果所在缓存层） |

#### `ComputeDgammaTmpMain` / `ComputeDgammaTmpFold`

使用 **MicroAPI / RegTensor** 实现高精度向量化计算：

```cpp
for each row i:
    DataCopy(rstdReg, rstd[i]);  // 广播加载 rstd
    for each vector j:
        LoadOneTensor(xReg, x, mask, offset);  // 加载 x（支持 fp16/bf16 -> fp32 转换）
        Mul(xReg, xReg, rstdReg, mask);        // x * rstd
        LoadOneTensor(dyReg, dy, mask, offset); // 加载 dy
        Mul(xReg, xReg, dyReg, mask);          // dy * x * rstd
        DataCopy(dst + offset, xReg, mask);    // 存到 dgammaCalcTensor_
```

`ComputeDgammaTmpFold` 与 `Main` 的区别：结果需要**累加**到已有 buffer（而非覆盖），用于处理尾块。

### 4.4 Stage 1：核间累加

仅 0 核执行：

```
InitBufferStg1: 重置 Pipe，分配 dgammaTmpInQue_（DOUBLE_BUFFER）和 dgammaOutQue_

对 A 轴（即 N 轴）的每个 aInner 块:
    1. CopyInDgammaTmp: 从 workspace 读取所有核的局部结果
       - blockCount = dgammaUsedCoreNum
       - 每个 blockLen = curALen * sizeof(float)
    2. ReduceSum<RA, true>(dgammaOut, dgammaTmpIn, srcShape={usedCoreNum, aInnerAligned})
       - 对所有核的局部结果按核维度做 ReduceSum
    3. CopyOutDgamma: 将最终结果写回 GM（dgammaGm_）
```

### 4.5 与 RegbaseDgamma 的核心差异

| 维度 | RegbaseDgamma | RmsNormGradDgammaBigM |
|------|---------------|----------------------|
| 分核方向 | 按 **N 轴（列）**分核 | 按 **M 轴（行）**分核 |
| 行数假设 | 中小行数，UB 可装下部分或全部 | 大行数，必须分块 |
| 累加方式 | 核内二叉树寄存器累加 | Stage0 核内 ReduceSum + Stage1 核间 ReduceSum |
| 跨核协作 | 无（各核独立输出） | Stage1 需 0 核读取所有核结果做最终累加 |
| Workspace | 不需要 | 需要 `usedCoreNumDgamma_ * cols_ * sizeof(float)` |
| 同步 | 无 | `SyncAll`（Stage0 -> Stage1） |
| 向量 API | 传统 Vector API + MicroAPI | 纯 MicroAPI（RegTensor） |

---

## 5. 附录：DX 全载模板（`RegbaseDxFullLoad`）简介

虽然用户主要关注 dgamma，但在 arch35 的 Tiling Key 路由中，`RegbaseDxFullLoad` 与 dgamma 全载/BigM 是成对出现的，故简要说明：

### 5.1 触发条件

`cols <= UB_FACTOR_DX_FULL_LOAD`（6144），即列宽较小时，UB 可以一次性装下 gamma 和多行数据。

### 5.2 计算流程

```
1. CopyInGamma: 将 gamma 一次性拷贝到 UB（只执行一次）
2. 对每 ubFactorN_ 行数据循环:
   a. CopyInDy / CopyInX / CopyInRstd
   b. 向量计算第一阶段:
      - 对每行每向量: reduce = dy * gamma * x * rstd
      - 结果写到 reduceBuf
   c. MultiReduceSum: 对 reduceBuf 按行做 AR 模式 ReduceSum，得到每行的 sum
   d. 向量计算第二阶段:
      - mean = sum / cols
      - dx = (dy * gamma - x * rstd * mean) * rstd
   e. CopyOutDx
```

### 5.3 与 dx split d 的区别

- **FullLoad**：gamma 只加载一次，行数据按 `ubFactorN_` 分批处理，适合列宽较小场景。
- **SplitD**：gamma 和数据都按列分块，适合列宽较大（`cols > 6144`）场景。

---

## 6. 总结对比表

| 特性 | Dgamma 全载 (`Process`) | Dgamma WithLargeRows (`ProcessWithLargeRows`) | Dgamma BigM (`RmsNormGradDgammaBigM`) |
|------|------------------------|-----------------------------------------------|--------------------------------------|
| **适用行数** | 中小行数（UB 可装下全部） | 大行数（UB 需分块） | 极大行数（M >> N） |
| **分核方向** | N 轴（列） | N 轴（列） | M 轴（行） |
| **UB 内行策略** | 一次性全载 | 分块（`rowsPerUBDG_`，2的幂） | 分块（`mFactorBlockAligned`，64） |
| **累加机制** | 单核内二分寄存器累加 | 单核内跨块二叉树缓存累加 | Stage0 核内 ReduceSum + Stage1 核间 ReduceSum |
| **尾行处理** | `VFDuplicateRows` + `VFHandleTailRows` | `CalcLargeRowsDgammaWithPad`（双 buffer 尾行） | `ProcessFoldBlock`（尾行 fold 累加） |
| **跨核同步** | 无 | 无 | `SyncAll` + 0 核 Stage1 |
| **Workspace** | 无 | 无 | 需要 |
| **Tiling Key** | 7000 / 7010 | 7001 / 7011 | 9000 / 9010 |
| **核心 API** | Vector API + MicroAPI | Vector API + MicroAPI | 纯 MicroAPI（RegTensor） |
