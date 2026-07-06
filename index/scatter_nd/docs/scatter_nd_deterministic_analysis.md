# ScatterND 算子详细分析

## 一、算子公式与功能

### 算子功能

ScatterNd 根据 `indices` 指定的位置，将 `updates` 中的数据散布（scatter）到一个全零的输出张量中。若多个 index 指向同一位置，对应的 update 值**累加**（而非覆盖）。

### 数学公式

给定三个输入：

| 输入 | Shape | 说明 |
|------|-------|------|
| `indices` | `[d₀, d₁, ..., dₙ₋₂, K]` | 索引张量，最后一维 K 表示每个 index 的维度数 |
| `updates` | `[d₀, d₁, ..., dₙ₋₂, s₀, s₁, ...]` | 更新值张量 |
| `shape` | `[S₀, S₁, ..., Sₘ₋₁]` | 输出张量的目标 shape（1D tensor） |

输出 `y` 的 shape 为 `[S₀, S₁, ..., Sₘ₋₁]`，其中 `K ≤ m`。

**初始化**：

$$y[j_0, j_1, \dots, j_{m-1}] = 0, \quad \forall (j_0, j_1, \dots, j_{m-1})$$

**Scatter 累加**：

$$y[\text{idx}_0, \text{idx}_1, \dots, \text{idx}_{K-1}, j_K, \dots, j_{m-1}] \mathrel{+}= \text{updates}[i_0, i_1, \dots, i_{n-2}, j_K, \dots, j_{m-1}]$$

其中：
- `(i₀, i₁, ..., iₙ₋₂)` 遍历 indices 的前 `n-1` 维的所有组合
- `(idx₀, idx₁, ..., idx_{K-1}) = indices[i₀, i₁, ..., iₙ₋₂]` 是该 index 行指定的 K 维坐标
- `(j_K, ..., j_{m-1})` 遍历 updates 的末尾维度

等价于将 output 视为 2D 矩阵 `[rankFusedAxis, afterAxis]`：

$$y_{\text{flat}}[\text{linearIdx}, :] \mathrel{+}= \text{updates}_{\text{flat}}[p, :]$$

其中：

$$\text{linearIdx} = \sum_{k=0}^{K-1} \text{indices}[p, k] \times \text{stride}[k], \quad \text{stride}[k] = \prod_{d=k+1}^{m-1} S_d$$

$$p \in [0, \text{preAxis}), \quad \text{preAxis} = \prod_{i=0}^{n-2} d_i$$

若 `linearIdx` 越界（任一维度 `indices[p,k] < 0` 或 `≥ S_k`），则跳过该 index 行。

### 示例

```
shape    = [4, 3]           → output 为 4×3 全零矩阵
indices  = [[0], [2], [0]]  → 3 行，K=1
updates  = [[1,2,3], [4,5,6], [7,8,9]]  → 3 行，每行 3 个元素

output[0,:] += updates[0,:] = [1,2,3]
output[2,:] += updates[1,:] = [4,5,6]
output[0,:] += updates[2,:] = [7,8,9]    ← index 0 重复，累加

最终 output = [[8, 10, 12],
               [0,  0,  0],
               [4,  5,  6],
               [0,  0,  0]]
```

此例中 `preAxis=3, afterAxis=3, rankFusedAxis=4`，index `[0]` 出现两次，其对应的 updates 行被累加到 output 的第 0 行。确定性场景下，无论执行顺序如何，最终结果必须一致。

---

## 二、总体架构

ScatterND 算子的实现分为三个模板入口（`scatter_nd_apt.cpp:42-157`），通过 `tilingData.isDeterminTemplate` 字段分发：

| 场景 | 类 | 命名空间 |
|------|------|---------|
| 空 tensor | `ScatterNdEmptyImpl` | `ScatterNdEmpty` |
| **非确定性 (SIMT)** | `ScatterNd<INDICES_T, PARAMS_T, TYPE_T>` | `ScatterNdSimt` |
| **确定性** | `ScatterNdDeterministicImpl<T, U>` | `ScatterNdDeterministic` |

确定性仅在 `context->GetDeterministic() == true` 且 `updateDtype` 为 `float/float16` 时启用（`scatter_nd_tiling_base.cpp:141`）。int32 类型的 updates 不支持确定性，直接走 SIMT 路径。

---

## 三、Tiling 策略

Tiling 入口在 `DoOpTiling()`（`scatter_nd_tiling_base.cpp:385-413`），根据 `isDeterminTemplate_` 分为两条路径：

### 3.1 非确定性 Tiling（SIMT）

执行 `BlockTiling()` + `UbTiling()`：

**BlockTiling**（`scatter_nd_tiling_base.cpp:202-223`）：
- **updates 分块**：`blockFactor = ceilDiv(updateShapeSize, coreNum)`，对齐到 `alignFactor`（UB block size / typeSize），得到 `blockTilingSize`。每个 core 处理一块 updates 数据。
- **output 清零分块**：同理对 `outputShapeSize` 做分块，得到 `clrBlockTilingSize`，用于初始化输出为 0。
- 计算尾块大小 `tailBlockTilingSize` / `clrTailBlockTilingSize`。

**UbTiling**（`scatter_nd_tiling_base.cpp:225-253`）：
- 将 UB 分成双 buffer（`halfUbSize`）。
- `sliceSize = updateShapeSize / indiceNum`：每个 index 对应的 update 切片大小。
- 计算每次 scatter 操作所需 UB：`sliceUb = sliceSize * typeSize + rankSize * indiceTypeSize`。
- 若一个 slice 放不下 halfUB，则 `ubTilingSize = (halfUB - rankSize*indiceTypeSize) / typeSize`。
- 否则计算最多能放多少个 index：`maxIndiceCnt = halfUB / sliceUb`，`ubTilingSize = maxIndiceCnt * sliceSize`。

### 3.2 确定性 Tiling

入口 `ScatterNdDeterministicTiling()`（`scatter_nd_tiling_base.cpp:255-383`），分为**两个子分支**：

#### (A) 非量化分支（Non-Quant）

触发条件（`scatter_nd_tiling_base.cpp:259-262`）：
- UB 的一半 < `3 * 4B * afterAxis + UB_RESERVED`，或
- `preAxis < coreNum / 2`，或
- `afterAxis * 4B > MAX_SIZE_QUANT (128*32=4096)`

策略：**按列分核 + AtomicAdd**
- `perCoreHandleCol = ceilDiv(afterAxis, coreNum)`：每个 core 负责 output 的若干列
- `logicCoreNum = ceilDiv(afterAxis, perCoreHandleCol)`
- indices 按 `indicesUbFactor` 分批搬入 UB，updates 按 `updatesUbFactor` 分批
- 通过 AtomicAdd 保证确定性（不依赖执行顺序）

#### (B) 量化分支（Quant）

不满足上述条件时进入，`isDeterministic_ = 1`。

策略：**Sort + Sum + Quantize/DeQuantize 三阶段流水线**

1. **indices 分核**：`perCoreHandleIndices = ceilDiv(preAxis, coreNum)`，每个 core 处理若干行 indices
2. **UB 容量计算**：通过迭代 `getRestAvailableSize()` 确定 `indicesUbFactor`（每次能搬入 UB 的 indices 行数）
3. **isIdxSplit 判定**（`scatter_nd_tiling_base.cpp:319-334`）：根据 `preAxis / rankFusedAxis` 比率与阈值比较，决定反量化阶段是按 indices 行切分还是按 output 行切分
   - `isIdxSplit=0`：按 output 行分核（`perCoreHandleOutputRows`）
   - `isIdxSplit=1`：按 indices 行分核（复用 logicCoreNum）

**Workspace 计算**（`scatter_nd_tiling_base.cpp:453-465`）：
```
workspaceSize = 16MB(预留) +
  logicCoreNum * perCoreHandleIndices * afterAxis * indiceDtypeSize +  // sorted indices
  logicCoreNum * perCoreHandleIndices * postVarAlignSize * 4B +        // sum values (float)
  outputShapeSize * 2 * 4B +                                           // maxValue + maxValueCount
  rankStrideFusedAxis * 4B                                             // stride
```

---

## 四、Kernel 实现

### 4.1 非确定性 Kernel（SIMT）

文件：`scatter_nd.h`，类 `ScatterNd<INDICES_T, PARAMS_T, TYPE_T>`

**核心流程**（`Process()`，`scatter_nd.h:162-214`）：

```
1. 清零 output：InitOutput(clrGm[offset], size, 0)
2. SyncAll()
3. 对每个 UB loop:
   a. CopyIn: 将 indices 和 updates 搬入 UB
   b. SimtCompute: 启动 1024 线程并行处理
      - 每个线程处理若干 update 元素
      - 通过 globalIdx / sliceSize 计算对应 indice 行
      - 通过 stride 计算 output 偏移
      - 越界检查后执行 asc_atomic_add(output[dst], x[index])
   c. FreeTensor
```

**SimtCompute**（`scatter_nd.h:49-72`）的关键计算：
```
quotient = globalIdx / sliceSize      // 第几个 index
scatterAxisIdx = globalIdx % sliceSize // index 内的偏移
idx = Σ(indiceVal[dim] * stride[dim])  // 多维 index → 线性偏移
dst = idx * sliceSize + scatterAxisIdx
atomic_add(output[dst], update[globalIdx])
```

使用 `Simt::UintDiv` + magic number 做快速整数除法。

### 4.2 确定性 Kernel

文件：`scatter_nd_deterministic.h`，类 `ScatterNdDeterministicImpl<T, U>`

#### (A) 非量化分支（`isDeterministic == 0`）

**核心流程**（`Process()` 前半段 → `ProcessAtomicAdd()`）：

```
1. 初始化 output 为 0（InitGlobalMemory）
2. SyncAll()
3. ProcessAtomicAdd():
   - 按 indicesUbFactor 分批搬入 indices
   - ComputOutOfset(): 向量化计算每个 index 对应的 output 线性偏移
     * 使用 MicroAPI::DataCopyGather 从 indices 中按 stride 收集
     * 越界 index 标记为 -1
   - 对每个有效 index:
     * 计算 varRefOffset = outOffset * afterAxis
     * 按 updatesUbFactor 分批搬入 updates
     * SetAtomicAdd → DataCopyPad → SetAtomicNone
     * PipeBarrier<PIPE_MTE3> 保证同一 index 的累加顺序
```

确定性保证：每个 core 只负责 output 的若干列（`perCoreHandleCol`），不同 core 写不同列，无竞争；同一 core 内通过 `PipeBarrier` 保证顺序。

#### (B) 量化分支（`isDeterministic == 1`）

**三阶段流水线**（`Process()`，`scatter_nd_deterministic.h:1025-1106`）：

**阶段一：Sort + Sum（logicCoreNum 个 core 并行）**

```
for each UB loop of indices:
  1. CopyInIndicesAndUpdates(): 搬入 indices 和 updates 到 UB
  2. ProcessSortAndSum():
     a. ComputOutOfset(): 计算每个 index 的 output 线性偏移
     b. Sort(): 对 offset 做 RadixSort，得到 sortedIndices + originIndex
     c. ComputeUniqueIdNum(): 向量化找 unique offset（相邻比较 NE）
        - 使用 DataCopyUnAlign 做偏移比较
        - GatherMask 收集 unique 位置
     d. ComputeUinqueIdTimes(): 计算每个 unique id 出现的次数（相邻差）
     e. ComputeSum/ComputeSumWithCast():
        - 对每个 unique id，将所有重复 index 对应的 updates 行累加
        - half 类型需 cast 到 float 再累加（ComputeSumWithCast）
        - float 类型直接累加（ComputeSum）
  3. CopySumOutToWs():
     - 将 sum 结果写入 workspace（logicCoreSumValue）
     - 将 unique id 写入 workspace（coreLogicCoreSumId）
     - 对每行 sum 取 Abs，AtomicMax 写入 workspaceMaxValue
     - AtomicAdd 计数到 workspaceMaxValueCount
```

**阶段二：Quantize（logicCoreNum 个 core 并行）**

```
SyncAll()
pipe_.Reset()  // 重新分配 buffer
for each UB loop:
  1. CopySumAndIdxIn(): 从 workspace 搬回 sum 和 id
  2. ComputeRValueAndQuantize():
     - 对每个 unique id:
       a. 从 workspace 搬入对应的 R 值（max abs value）
       b. 读取 RCounts（atomic count）
       c. QuantizeForSum():
          - scale = R * RCounts（若为 0 则用 1）
          - quantized = Cast<int32>(sum / scale * 2^30)
       d. CopyQuantizedSumOutToIntWs():
          - SetAtomicAdd<int> → DataCopyPad → SetAtomicNone
          - 将量化后的 int32 sum 原子加到 workspaceInt32Res
```

**阶段三：DeQuantize（deQuantizeCoreNum 个 core 并行）**

```
SyncAll()
pipe_.Reset()

if isIdxSplit == 1:
  // 按 indices 行切分
  for each UB loop:
    CopyCoreLogicCoreSumIdIn(): 搬入 sum id
    ComputeRValueAndDeQuantize_idxSplit():
      - 对每个 id，搬入 R 值和 int32 sum
      - DeQuantizeForSum():
          float_result = int32_sum * R * RCounts / 2^30
          cast to T if needed
      - CopyOutDeQuantizedSum(): 写入 output y
else:
  // 按 output 行切分
  for each UB loop:
    CopyIntSumIn(): 搬入 int32 sum
    ComputeRValueAndDeQuantize():
      - 逐行搬入 R 值，读取 RCounts
      - DeQuantizeForSum() 反量化
      - CopyOutDeQuantizedSum(): 写入 output y
```

### 4.3 确定性保证的核心思想

| 方面 | 非确定性 (SIMT) | 确定性 |
|------|-----------------|--------|
| **重复 index 处理** | `asc_atomic_add` 直接写 GM，结果取决于线程调度顺序 | Sort → 先归约相同 index 的 updates → 再写入 |
| **float 精度** | 直接 atomic add，浮点累加顺序不确定 | 量化为 int32 做 atomic add（整数加法满足交换律），再反量化 |
| **分核策略** | 按 updates 元素均匀分核 | 按 indices 行或 output 行分核，保证同一 index 在同一 core 内处理 |
| **写入方式** | 多线程 atomic_add 到同一地址 | 阶段一 local sum → 阶段二 quantize + atomic_add(int32) → 阶段三 dequantize 写最终结果 |

量化分支的确定性关键：
1. **Sort** 保证相同 offset 的 indices 被归到一起
2. **Local Sum** 在 UB 内确定性累加（无并发竞争）
3. **Quantize** 将 float sum 转为 int32（`sum / (R * count) * 2^30`），int32 的 atomic_add 结果与顺序无关
4. **DeQuantize** 从 int32 恢复 float（`int32_sum * R * count / 2^30`），结果唯一确定

---

## 五、确定性 + 非量化分支 详细分析

### 5.1 数据模型

给定 ScatterNd 的输入：
- `indices`: shape `[d0, d1, ..., d_{n-2}, rankSize]`，总元素数 `indiceShapeSize`
- `updates`: shape `[d0, d1, ..., d_{n-2}, s0, s1, ...]`，总元素数 `updateShapeSize`
- `output`: 由 `shape` 参数指定，总元素数 `outputSize`

在 `GetShapeAttrsInfo()`（`scatter_nd_tiling_base.cpp:148-160`）中计算三个关键维度：

```
preAxis      = indiceShapeSize / rankSize     // indices 的行数（展平前导维度）
afterAxis    = updateShapeSize / preAxis       // 每行 update 的元素数（"列数"）
rankFusedAxis = outputSize / afterAxis        // output 视为 2D 矩阵时的行数
```

即将 output 逻辑上视为 `[rankFusedAxis, afterAxis]` 的 2D 矩阵，每个 index 行映射到其中一行，每行有 `afterAxis` 个元素。

### 5.2 进入条件

`ScatterNdDeterministicTiling()`（`scatter_nd_tiling_base.cpp:255-262`）中判断：

```cpp
halfUBSize = ubSize / 2;
DeterministicFlag = (halfUBSize < 3 * 4 * afterAxis + 128*256)   // UB 太小
                 || (preAxis < coreNum / 2)                        // indices 行太少
                 || (afterAxis * 4 > 4096);                        // 列太多，量化不可行
```

`DeterministicFlag == true` → 进入非量化分支（`isDeterministic_` 保持 0）。

### 5.3 Tiling 切分策略

核心思想：**按列分核**，每个 core 负责 output 的若干列，不同 core 写不同列，从根本上消除跨 core 写冲突。

#### 5.3.1 分核（`scatter_nd_tiling_base.cpp:265-268`）

```
perCoreHandleCol = ceilDiv(afterAxis, coreNum)     // 每核负责的列数
logicCoreNum     = ceilDiv(afterAxis, perCoreHandleCol)  // 实际参与计算的核数
tailCoreHandleCol = afterAxis - (logicCoreNum - 1) * perCoreHandleCol  // 尾核实际列数
```

示意图（假设 `afterAxis=100, coreNum=4`）：
```
Core 0: col [0,  25)    ← perCoreHandleCol = 25
Core 1: col [25, 50)
Core 2: col [50, 75)
Core 3: col [75, 100)   ← tailCoreHandleCol = 25
```

#### 5.3.2 UB 容量分配（`scatter_nd_tiling_base.cpp:269-279`）

UB 先扣除对齐开销后分双 buffer：
```cpp
ubSize = (ubSize_platform - 2*2*32) / 2;
```

然后分两种情况：

**情况 A**：`perCoreHandleCol * typeSize + indiceShapeSize * indiceTypeSize > ubSize`
（列数据 + 全部 indices 放不下 UB）

```
indicesUbFactor = 256 (MIN_PRE_NUM)           // indices 每次搬 256 行
indicesUbSize   = 256 * rankSize * indiceTypeSize
updatesUbFactor = FloorAlign((ubSize - indicesUbSize) / typeSize, ubBlock)
```

**情况 B**：能放下

```
updatesUbFactor = CeilAlign(perCoreHandleCol, ubBlock)   // 列数对齐到 UB block
indicesUbFactor = FloorAlign(ubSize - updatesUbFactor * typeSize * 2, ubBlock)
                  / (rankSize * indiceTypeSize)           // 剩余空间放 indices 行数
```

#### 5.3.3 循环次数计算（`scatter_nd_tiling_base.cpp:281-286`）

```
// indices 外层循环：遍历所有 preAxis 行
indicesLoopSize      = ceilDiv(preAxis, indicesUbFactor)
indicesTailUbFactor  = preAxis - (indicesLoopSize - 1) * indicesUbFactor

// updates 内层循环：每个 index 行内遍历 perCoreHandleCol 列
updatesLoopSize      = ceilDiv(perCoreHandleCol, updatesUbFactor)
updatesTailUbFactor  = perCoreHandleCol - (updatesLoopSize - 1) * updatesUbFactor

// 尾核的 updates 循环（列数不同）
tailCoreColsLoopSize     = ceilDiv(tailCoreHandleCol, updatesUbFactor)
tailCoreColsTailUbFactor = tailCoreHandleCol - (tailCoreColsLoopSize - 1) * updatesUbFactor
```

#### 5.3.4 BlockDim 和 Workspace

- **BlockDim** = `coreNum`（`PostTiling()`，`scatter_nd_tiling_base.cpp:473-474`），所有物理核都启动
- **Workspace** = `16MB`（`GetWorkspaceSize()`，`scatter_nd_tiling_base.cpp:455`），非量化分支不需要额外 workspace

### 5.4 Kernel 实现

#### 5.4.1 Init 阶段（`scatter_nd_deterministic.h:158-177`）

```cpp
// 每个 core 的 output 指针偏移到自己负责的列
yGm_.SetGlobalBuffer(y + blockIdx * perCoreHandleCol);

// indices 全局共享（所有 core 读同一份）
indicesGm_.SetGlobalBuffer(indices);

// updates 指针偏移到当前 core 负责的列起始
updatesGm_.SetGlobalBuffer(updates + blockIdx * perCoreHandleCol);

// 所有 core 协作清零 output（按 outputSize 均分）
initPerCore = outputSize / coreNum;
yGmInit_.SetGlobalBuffer(y + blockIdx * initPerCore);
InitGlobalMemory(yGmInit_, initCoreReal, (T)0);

// 等待清零完成
WaitFlag(MTE3_MTE2);

// 分配 UB buffer
pipe_.InitBuffer(dataQueue_,  DOUBLE_BUF, updatesUbFactor * sizeof(T));     // updates 双缓冲
pipe_.InitBuffer(indicesBuf_,           indicesUbFactor * rankSize * sizeof(U)); // indices 单缓冲
pipe_.InitBuffer(outOfstBuf_,           indicesUbFactor * sizeof(U));        // 偏移结果
pipe_.InitBuffer(calcBuf_,    MAX_RANK_COUNT * sizeof(U));                   // stride
pipe_.InitBuffer(outputShapeBuf_, MAX_SHAPE_RANK * sizeof(U));               // shape

SyncAll();  // 全局同步，确保所有 core 完成清零
```

**内存布局示意**（`afterAxis=100, perCoreHandleCol=25`，output 为 `[R, 100]`）：

```
output GM:
┌──────────────────────────────────────────────────┐
│ row0: [col0..24][col25..49][col50..74][col75..99] │
│ row1: [col0..24][col25..49][col50..74][col75..99] │
│ ...                                               │
└──────────────────────────────────────────────────┘
            ↑Core0    ↑Core1     ↑Core2    ↑Core3

updates GM (layout = [preAxis, afterAxis]):
┌──────────────────────────────────────────────────┐
│ row0: [col0..24][col25..49][col50..74][col75..99] │
│ row1: [col0..24][col25..49][col50..74][col75..99] │
│ ...                                               │
└──────────────────────────────────────────────────┘
Core k 的 updatesGm_ 起始 = updates + k*25
→ Core k 读 row i 时: updates[i*100 + k*25] 恰好对应 output row 的同列区间
```

#### 5.4.2 Process 阶段

`Process()`（`scatter_nd_deterministic.h:1025-1032`）：
```cpp
if (isDeterministic == 0) {
    if (blockIdx < logicCoreNum) {
        ProcessAtomicAdd();
    }
    return;
}
```

#### 5.4.3 ProcessAtomicAdd（`scatter_nd_deterministic.h:374-399`）

```cpp
// 1. 加载 stride 和 outputShape 到 UB
for (i = 0..6) calcLocal(i) = strideList[i];
for (i = 0..7) outputShapeLocal(i) = outPutShape[i];

// 2. 外层循环：按 indicesUbFactor 分批处理所有 indices 行
for (loopIdx = 0; loopIdx < indicesLoopSize - 1; ++loopIdx) {
    offset = loopIdx * indicesUbFactor;
    ProcessSingleLoopIndices(offset, indicesUbFactor);
}
// 尾批
offset = (indicesLoopSize - 1) * indicesUbFactor;
ProcessSingleLoopIndices(offset, indicesTailUbFactor);
```

#### 5.4.4 ProcessSingleLoopIndices（`scatter_nd_deterministic.h:332-372`）

这是核心处理函数，处理一批 indices 行：

```
Step 1: 搬入 indices
─────────────────────
DataCopyPad(indicesLocal, indicesGm[indicesOffset * rankSize],
            {1, indicesLen * rankSize * sizeof(U)})
WaitFlag(MTE2_V)   // 等 MTE2 搬完，Vector 才能读

Step 2: 向量化计算 output 偏移
─────────────────────────────
ComputOutOfset(indicesLocal, indicesLen, rankSize)
WaitFlag(V_S)      // 等 Vector 算完，Scalar 才能读结果

Step 3: 逐行 scatter
─────────────────────
for (i = 0; i < indicesLen; ++i) {
    // 越界检查
    if (outOfst(i) < 0 || outOfst(i) >= rankFusedAxis) continue;

    // 目标行在 output 中的行号 → 列起始偏移
    varRefOffset = outOfst(i) * afterAxis;
    // 源数据在 updates 中的列起始偏移
    updatesOffset = (indicesOffset + i) * afterAxis;

    // 内层循环：按 updatesUbFactor 分批搬运该行的列数据
    for (j = 0; j < updatesLoopSize - 1; ++j) {
        CopyInUpdates(updatesOffset, updatesUbFactor);
        updatesOffset += updatesUbFactor;
        CopyOutUpdates(varRefOffset, updatesUbFactor);
        varRefOffset += updatesUbFactor;
    }
    // 尾批
    CopyInUpdates(updatesOffset, updatesTailUbFactor);
    CopyOutUpdates(varRefOffset, updatesTailUbFactor);
}
```

#### 5.4.5 ComputOutOfset 向量化实现（`scatter_nd_deterministic.h:261-306`）

将多维 indices 转为 output 的线性行号，使用向量寄存器并行处理多个 index 行：

```
for each VReg-sized chunk of indices rows:
    outReg = 0                              // 累加器：线性偏移
    orderReg = [0, 1, 2, ...] * rankSize    // 每行的起始 index
    invalidMask = ALL_FALSE

    for dim = 0 to rankSize-1:
        stride = calcLocal[dim]
        shapeBound = outputShapeLocal[dim]

        // 从 indices 中按 orderReg 做 gather 读取当前维度的值
        inReg = DataCopyGather(indicesLocalPtr, orderReg)

        // 越界检测: indiceVal < 0 || indiceVal >= shapeBound
        invalidMask |= (inReg < 0) | (inReg >= shapeBound)

        // 累加: offset += indiceVal * stride
        outReg += inReg * stride
        orderReg += 1   // 移到下一维度

    // 越界的行标记为 -1
    outReg = Select(invalidMask ? -1 : outReg)
    Store outReg → outOfstLocal
```

#### 5.4.6 CopyInUpdates / CopyOutUpdates（`scatter_nd_deterministic.h:237-259`）

```
CopyInUpdates(offset, dataLen):
    updatesLocal = dataQueue_.AllocTensor()
    DataCopyPad(updatesLocal, updatesGm_[offset], {1, dataLen * sizeof(T)})
    dataQueue_.EnQue(updatesLocal)       // 双缓冲：搬入和计算并行

CopyOutUpdates(offset, dataLen):
    updatesLocal = dataQueue_.DeQue()
    SetAtomicAdd<T>()                    // 开启 GM 原子加
    DataCopyPad(yGm_[offset], updatesLocal, {1, dataLen * sizeof(T)})
    SetAtomicNone()                      // 关闭原子加
    PipeBarrier<PIPE_MTE3>()             // 关键：保证同一 index 的多次写入有序
    dataQueue_.FreeTensor(updatesLocal)
```

### 5.5 确定性保证机制

```
output[R, afterAxis] 按列划分给不同 core:

Core 0: 写 col [0, perCoreHandleCol)
Core 1: 写 col [perCoreHandleCol, 2*perCoreHandleCol)
...

同一行 R 的不同列 → 不同 core → 物理地址不重叠 → 无竞争
同一 core 内重复 index → PipeBarrier<PIPE_MTE3> 保证顺序写入
```

| 层级 | 确定性机制 |
|------|-----------|
| **跨 core** | 按列划分，每个 core 写 output 的不同列，物理地址无交集，不需要 atomic |
| **同 core 内** | indices 按顺序逐行处理（标量 for 循环），同一 index 的多次 scatter 通过 `PipeBarrier<PIPE_MTE3>` 保证 MTE3 流水线完成前一次写后再执行下一次 |
| **双缓冲** | `dataQueue_` 使用 `DOUBLE_BUF`，CopyIn 和 CopyOut 可以流水并行，但 PipeBarrier 保证了同一 index 不会乱序 |

**与非确定性 SIMT 的关键区别**：
- SIMT 版本：1024 线程并行处理不同 update 元素，多线程 `asc_atomic_add` 到同一 GM 地址，浮点加法不满足结合律 → 结果不确定
- 确定性非量化版本：每个 core 独占若干列，indices 串行处理，即使两个不同 index 映射到 output 同一行，它们写的是同一行的不同列段（属于不同 core），因此完全无竞争

---

## 六、关键源文件索引

| 文件 | 说明 |
|------|------|
| `op_host/arch35/scatter_nd_tiling.cpp` | Tiling 入口，注册接口 |
| `op_host/arch35/scatter_nd_tiling_base.cpp` | Tiling 计算实现 |
| `op_host/arch35/scatter_nd_tiling_base.h` | Tiling 数据结构定义 |
| `op_kernel/scatter_nd_apt.cpp` | Kernel 分发入口 |
| `op_kernel/arch35/scatter_nd.h` | 非确定性 SIMT kernel |
| `op_kernel/arch35/scatter_nd_deterministic.h` | 确定性 kernel（非量化 + 量化） |
| `op_kernel/arch35/scatter_nd_empty.h` | 空 tensor 处理 |
