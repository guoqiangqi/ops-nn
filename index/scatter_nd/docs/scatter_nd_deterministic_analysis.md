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

合轴后，三组数据均简化为 2D：

| 张量 | 合轴后 Shape | 说明 |
|------|-------------|------|
| `indices` | `[indexNum, indexRank]` | `indexNum` 个 index，每个 `indexRank` 维坐标（即 K） |
| `updates` | `[indexNum, column]` | 每个 index 对应一行 update，长度为 `column` |
| `output`  | `[batch, column]` | `indexNum` 个 index 散布到 `batch` 行中的某些行 |

其中：
- `indexNum`：indices 的行数，即 index 个数
- `indexRank`：每个 index 的坐标维度数 K
- `batch`：output 合轴后行数 = 前 K 维各维大小乘积
- `column`：output 合轴后列数 = 后 m-K 维各维大小乘积

$$y_{\text{flat}}[\text{linearIdx}, :] \mathrel{+}= \text{updates}_{\text{flat}}[p, :]$$

其中：

$$\text{linearIdx} = \sum_{k=0}^{\text{indexRank}-1} \text{indices}[p, k] \times \text{stride}[k], \quad \text{stride}[k] = \prod_{d=k+1}^{m-1} S_d$$

$$p \in [0, \text{indexNum}), \quad \text{indexNum} = \prod_{i=0}^{n-2} d_i$$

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

此例中 `indexNum=3, column=3, batch=4`，index `[0]` 出现两次，其对应的 updates 行被累加到 output 的第 0 行。确定性场景下，无论执行顺序如何，最终结果必须一致。

### 轴简化（高维 → 2D）详解

#### 核心思想

output 原本是 m 维 `[S₀, S₁, ..., Sₘ₋₁]`。以 **K 为分界点**切成两段，各自融合成一个轴：

```
output [S₀, S₁, ..., Sₖ₋₁ | Sₖ, Sₖ₊₁, ..., Sₘ₋₁]
        ←── 前 K 维 ──→   ←── 后 m-K 维 ──→
           融合成"行"          融合成"列"
        = batch      = column

→ output 简化为 2D: [batch, column]
```

- **前 K 维**由 `indices` 定位（每行 K 个坐标 × stride 求和 → 行号 `linearIdx`）
- **后 m-K 维**由 `updates` 整块填充（不需要索引）

高维 scatter 退化为简单的 2D 行累加：`output[linearIdx, :] += updates[p, :]`

其中 stride 和 linearIdx 按完整 output 计算：

```
stride[k] = ∏_{d=k+1}^{m-1} S_d      // 第 k 维的步长（含后续所有维）

linearIdx = Σ_{k=0}^{K-1} indices[p,k] × stride[k]
```

由于 K ≤ m，stride[k]（k < K）始终包含后 m-K 维的乘积（即 column），因此 `linearIdx` 恒为 `column` 的整数倍，`linearIdx / column` 即为 2D 矩阵的行号。

#### 示例 1：K = m（点索引，update 为标量）

```
shape   = [4, 3]                  → m=2
indices = [[0,0], [2,1], [0,2]]   → shape=[3,2], K=2=m
updates = [10, 20, 30]            → shape=[3]，标量（m-K=0 维）
```

**轴简化**：
- 前 K=2 维 `[4,3]` → 融合成行：`batch = 4×3 = 12`
- 后 m-K=0 维 → 融合成列：`column = 1`
- output 变成 `[12, 1]` 的列向量

**stride**：`stride[0]=3, stride[1]=1`

**计算每个 index 的 linearIdx**：
```
[0,0] → 0×3 + 0×1 = 0    → output[0]  += 10
[2,1] → 2×3 + 1×1 = 7    → output[7]  += 20
[0,2] → 0×3 + 2×1 = 2    → output[2]  += 30
```

**结果**（把 `[12,1]` 还原成 `[4,3]`）：
```
output = [[10,  0, 30],
          [ 0,  0,  0],
          [ 0, 20,  0],
          [ 0,  0,  0]]
```

#### 示例 2：K < m（切片索引，文档原例）

```
shape   = [4, 3]                  → m=2
indices = [[0], [2], [0]]         → shape=[3,1], K=1
updates = [[1,2,3],
           [4,5,6],
           [7,8,9]]               → shape=[3,3]，每块 3 个元素
```

**轴简化**：
- 前 K=1 维 `[4]` → 融合成行：`batch = 4`
- 后 m-K=1 维 `[3]` → 融合成列：`column = 3`
- output 变成 `[4, 3]` 矩阵

**stride**：`stride[0] = S₁ = 3`

**计算 linearIdx**：
```
[0] → 0×3 = 0 → rowIdx = 0/3 = 0 → output[0, :] += [1,2,3]
[2] → 2×3 = 6 → rowIdx = 6/3 = 2 → output[2, :] += [4,5,6]
[0] → 0×3 = 0 → rowIdx = 0/3 = 0 → output[0, :] += [7,8,9]   ← 重复，累加！
```

**结果**：
```
output = [[8, 10, 12],    ← 1+7, 2+8, 3+9
          [0,  0,  0],
          [4,  5,  6],
          [0,  0,  0]]
```

#### 示例 3：4 维 output（最能看清"两段各自融合"）

```
shape   = [2, 3, 4, 5]            → m=4
indices = [[1, 0], [0, 2]]        → shape=[2,2], K=2
updates = shape [2, 4, 5]         → 每块是 4×5=20 个元素
           (具体值省略)
```

**轴简化**（关键！）：
```
output [2, 3, 4, 5]
       ←─前K=2维─→←─后m-K=2维─→
       [2, 3]        [4, 5]
         ↓              ↓
   batch     column
     = 2×3 = 6       = 4×5 = 20

→ output 简化为 [6, 20] 的 2D 矩阵
```

**stride**（完整 output 的步长）：
```
stride[0] = S₁×S₂×S₃ = 3×4×5 = 60
stride[1] = S₂×S₃     = 4×5   = 20
```

**计算 linearIdx 与行号**：
```
[1, 0] → 1×60 + 0×20 = 60 → rowIdx = 60/20 = 3 → output[3, :] += updates[0, :]  (20个元素)
[0, 2] → 0×60 + 2×20 = 40 → rowIdx = 40/20 = 2 → output[2, :] += updates[1, :]  (20个元素)
```

**对应回原 4D**：
```
output[1, 0, :, :] += updates[0, :, :]   ← rowIdx=3 对应 [1,0]
output[0, 2, :, :] += updates[1, :, :]   ← rowIdx=2 对应 [0,2]
```

验证 rowIdx=3 还原：`3 / 3 = 1`（第0维），`3 % 3 = 0`（第1维）→ `[1,0]` ✓

**2D 矩阵示意**：
```
        column=20列
      ┌────────────────────┐
row0  │ output[0,0,:,:]  20 │
row1  │ output[0,1,:,:]  20 │
row2  │ output[0,2,:,:]  20 │ ← [0,2] 累加到这里
row3  │ output[1,0,:,:]  20 │ ← [1,0] 累加到这里
row4  │ output[1,1,:,:]  20 │
row5  │ output[1,2,:,:]  20 │
      └────────────────────┘
```

#### 小结

| 步骤 | 操作 |
|------|------|
| 1. 定分界点 | 用 K 把 output 分成"前 K 维"和"后 m-K 维" |
| 2. 融合前段 | 前 K 维各维大小相乘 → `batch`（行数） |
| 3. 融合后段 | 后 m-K 维各维大小相乘 → `column`（列数） |
| 4. 算行号 | `indices[p]` 的 K 个坐标 × stride 求和 → `linearIdx`，`rowIdx = linearIdx / column` |
| 5. 2D 累加 | `output[rowIdx, :] += updates[p, :]` |

前 K 维负责"定位到哪一行"，后 m-K 维负责"整行填什么数据"，两者各自融合成一个轴，高维 scatter 就变成了 2D 矩阵的行累加。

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
- 计算每次 scatter 操作所需 UB：`sliceUb = sliceSize * typeSize + indexRank * indiceTypeSize`。
- 若一个 slice 放不下 halfUB，则 `ubTilingSize = (halfUB - indexRank*indiceTypeSize) / typeSize`。
- 否则计算最多能放多少个 index：`maxIndiceCnt = halfUB / sliceUb`，`ubTilingSize = maxIndiceCnt * sliceSize`。

### 3.2 确定性 Tiling

入口 `ScatterNdDeterministicTiling()`（`scatter_nd_tiling_base.cpp:255-383`），分为**两个子分支**：

#### (A) 非量化分支（Non-Quant）

触发条件（`scatter_nd_tiling_base.cpp:259-262`）：
- UB 的一半 < `3 * 4B * column + UB_RESERVED`，或
- `indexNum < coreNum / 2`，或
- `column * 4B > MAX_SIZE_QUANT (128*32=4096)`

策略：**按列分核 + AtomicAdd**
- `columnFactor = ceilDiv(column, coreNum)`：每个 core 负责 output 的若干列
- `logicCoreNum = ceilDiv(column, columnFactor)`
- indices 按 `indexFactor` 分批搬入 UB，updates 按 `updateFactor` 分批
- 通过 AtomicAdd 保证确定性（不依赖执行顺序）

#### (B) 量化分支（Quant）

不满足上述条件时进入，`isDeterministic_ = 1`。

策略：**Sort + Sum + Quantize/DeQuantize 三阶段流水线**

1. **indices 分核**：`perCoreHandleIndices = ceilDiv(indexNum, coreNum)`，每个 core 处理若干行 indices
2. **UB 容量计算**：通过迭代 `getRestAvailableSize()` 确定 `indexFactor`（每次能搬入 UB 的 indices 行数）
3. **isIdxSplit 判定**（`scatter_nd_tiling_base.cpp:319-334`）：根据 `indexNum / batch` 比率与阈值比较，决定反量化阶段是按 indices 行切分还是按 output 行切分
   - `isIdxSplit=0`：按 output 行分核（`perCoreHandleOutputRows`）
   - `isIdxSplit=1`：按 indices 行分核（复用 logicCoreNum）

**Workspace 计算**（`scatter_nd_tiling_base.cpp:453-465`）：
```
workspaceSize = 16MB(预留) +
  logicCoreNum * perCoreHandleIndices * column * indiceDtypeSize +  // sorted indices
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
   - 按 indexFactor 分批搬入 indices
   - ComputOutOfset(): 向量化计算每个 index 对应的 output 线性偏移
     * 使用 MicroAPI::DataCopyGather 从 indices 中按 stride 收集
     * 越界 index 标记为 -1
   - 对每个有效 index:
     * 计算 varRefOffset = outOffset * column
     * 按 updateFactor 分批搬入 updates
     * SetAtomicAdd → DataCopyPad → SetAtomicNone
     * PipeBarrier<PIPE_MTE3> 保证同一 index 的累加顺序
```

确定性保证：每个 core 只负责 output 的若干列（`columnFactor`），不同 core 写不同列，无竞争；同一 core 内通过 `PipeBarrier` 保证顺序。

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
- `indices`: shape `[d0, d1, ..., d_{n-2}, indexRank]`，总元素数 `indiceShapeSize`，合轴后为 `[indexNum, indexRank]`
- `updates`: shape `[d0, d1, ..., d_{n-2}, s0, s1, ...]`，总元素数 `updateShapeSize`，合轴后为 `[indexNum, column]`
- `output`: 由 `shape` 参数指定，总元素数 `outputSize`，合轴后为 `[batch, column]`

在 `GetShapeAttrsInfo()`（`scatter_nd_tiling_base.cpp:148-160`）中计算三个关键维度：

```
indexNum = indiceShapeSize / indexRank   // indices 的行数（index 个数）
column   = updateShapeSize / indexNum    // 每行 update 的元素数（output 列数）
batch    = outputSize / column           // output 视为 2D 矩阵时的行数
```

即将 output 逻辑上视为 `[batch, column]` 的 2D 矩阵，每个 index 行映射到其中一行，每行有 `column` 个元素。

### 命名约定

本文档统一使用以下命名（对应源码中的原始命名）：

| 命名 | 含义 |
|------|------|
| `indexNum` | indices 合轴后行数（index 个数） |
| `indexRank` | 每个 index 的坐标维度数 K |
| `batch` | output 合轴后行数 |
| `column` | output 合轴后列数 |
| `columnFactor` | 每核负责的列数（column 切分粒度） |
| `batchFactor` | UB 内一次批量累加的 output 行数（batch 切分粒度） |
| `indexFactor` | 每次搬入 UB 的 indices 行数（index 切分粒度） |
| `updateFactor` | 每次搬入 UB 的 updates 元素数（update 切分粒度） |
| `Tin` | 输入类型（updates），float16 或 float32 |
| `Tout` | 累加/输出类型（output_accum），float16 输入时提升为 float32 |

### 5.2 进入条件

`ScatterNdDeterministicTiling()`（`scatter_nd_tiling_base.cpp:255-262`）中判断：

```cpp
halfUBSize = ubSize / 2;
DeterministicFlag = (halfUBSize < 3 * 4 * column + 128*256)   // UB 太小
                 || (indexNum < coreNum / 2)                        // indices 行太少
                 || (column * 4 > 4096);                        // 列太多，量化不可行
```

`DeterministicFlag == true` → 进入非量化分支（`isDeterministic_` 保持 0）。

### 5.3 Tiling 切分策略

核心思想：**按列分核**，每个 core 负责 output 的若干列，不同 core 写不同列，从根本上消除跨 core 写冲突。

#### Tiling 执行顺序

非量化分支的 tiling **先分核、后分 UB**，顺序如下（`scatter_nd_tiling_base.cpp:255-281`）：

| 步骤 | 操作 | 代码位置 | 作用 |
|------|------|---------|------|
| 1. UB 预处理 | `ubSize_ = (ubSize_ - 2*2*32) / 2` | line 255 | 扣 128B 对齐开销 + 双 buffer |
| 2. **分核（按列）** | `columnFactor = ceilDiv(column, coreNum)` | line 256-259 | 确定每核写 output 的哪些列 |
| 3. 对齐粒度 | `postUbBlock = ubBlockSize / updateDtypeSize` | line 260 | UB block 对齐单位 |
| 4. **UB 容量分配** | 计算 `indexFactor` / `updateFactor` | line 261-271 | 单核视角下切分 indices/updates |
| 5. 循环次数 | `indicesLoopSize` / `updatesLoopSize` / 尾核循环 | line 273-281 | 计算双层循环迭代数 |

**逻辑**：先确定每个 core 负责 output 的哪些列（`columnFactor`），再在单核视角下把 indices 和 updates 切到 UB 能放下的大小。分核决定了"写哪块"，UB 切分决定了"一次搬多少"。

#### 5.3.1 分核（`scatter_nd_tiling_base.cpp:265-268`）

```
columnFactor = ceilDiv(column, coreNum)     // 每核负责的列数
logicCoreNum     = ceilDiv(column, columnFactor)  // 实际参与计算的核数
tailCoreHandleCol = column - (logicCoreNum - 1) * columnFactor  // 尾核实际列数
```

示意图（假设 `column=100, coreNum=4`）：
```
Core 0: col [0,  25)    ← columnFactor = 25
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

**情况 A**：`columnFactor * typeSize + indiceShapeSize * indiceTypeSize > ubSize`
（列数据 + 全部 indices 放不下 UB）

```
indexFactor = 256 (MIN_PRE_NUM)           // indices 每次搬 256 行
indicesUbSize   = 256 * indexRank * indiceTypeSize
updateFactor = FloorAlign((ubSize - indicesUbSize) / typeSize, ubBlock)
```

**情况 B**：能放下

```
updateFactor = CeilAlign(columnFactor, ubBlock)   // 列数对齐到 UB block
indexFactor = FloorAlign(ubSize - updateFactor * typeSize * 2, ubBlock)
                  / (indexRank * indiceTypeSize)           // 剩余空间放 indices 行数
```

#### 5.3.3 循环次数计算（`scatter_nd_tiling_base.cpp:281-286`）

```
// indices 外层循环：遍历所有 indexNum 行
indicesLoopSize      = ceilDiv(indexNum, indexFactor)
indicesTailUbFactor  = indexNum - (indicesLoopSize - 1) * indexFactor

// updates 内层循环：每个 index 行内遍历 columnFactor 列
updatesLoopSize      = ceilDiv(columnFactor, updateFactor)
updatesTailUbFactor  = columnFactor - (updatesLoopSize - 1) * updateFactor

// 尾核的 updates 循环（列数不同）
tailCoreColsLoopSize     = ceilDiv(tailCoreHandleCol, updateFactor)
tailCoreColsTailUbFactor = tailCoreHandleCol - (tailCoreColsLoopSize - 1) * updateFactor
```

#### 5.3.4 BlockDim 和 Workspace

- **BlockDim** = `coreNum`（`PostTiling()`，`scatter_nd_tiling_base.cpp:473-474`），所有物理核都启动
- **Workspace** = `16MB`（`GetWorkspaceSize()`，`scatter_nd_tiling_base.cpp:455`），非量化分支不需要额外 workspace

### 5.4 Kernel 实现

#### 5.4.1 Init 阶段（`scatter_nd_deterministic.h:158-177`）

```cpp
// 每个 core 的 output 指针偏移到自己负责的列
yGm_.SetGlobalBuffer(y + blockIdx * columnFactor);

// indices 全局共享（所有 core 读同一份）
indicesGm_.SetGlobalBuffer(indices);

// updates 指针偏移到当前 core 负责的列起始
updatesGm_.SetGlobalBuffer(updates + blockIdx * columnFactor);

// 所有 core 协作清零 output（按 outputSize 均分）
initPerCore = outputSize / coreNum;
yGmInit_.SetGlobalBuffer(y + blockIdx * initPerCore);
InitGlobalMemory(yGmInit_, initCoreReal, (T)0);

// 等待清零完成
WaitFlag(MTE3_MTE2);

// 分配 UB buffer
pipe_.InitBuffer(dataQueue_,  DOUBLE_BUF, updateFactor * sizeof(T));     // updates 双缓冲
pipe_.InitBuffer(indicesBuf_,           indexFactor * indexRank * sizeof(U)); // indices 单缓冲
pipe_.InitBuffer(outOfstBuf_,           indexFactor * sizeof(U));        // 偏移结果
pipe_.InitBuffer(calcBuf_,    MAX_RANK_COUNT * sizeof(U));                   // stride
pipe_.InitBuffer(outputShapeBuf_, MAX_SHAPE_RANK * sizeof(U));               // shape

SyncAll();  // 全局同步，确保所有 core 完成清零
```

**内存布局示意**（`column=100, columnFactor=25`，output 为 `[R, 100]`）：

```
output GM:
┌──────────────────────────────────────────────────┐
│ row0: [col0..24][col25..49][col50..74][col75..99] │
│ row1: [col0..24][col25..49][col50..74][col75..99] │
│ ...                                               │
└──────────────────────────────────────────────────┘
            ↑Core0    ↑Core1     ↑Core2    ↑Core3

updates GM (layout = [indexNum, column]):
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

// 2. 外层循环：按 indexFactor 分批处理所有 indices 行
for (loopIdx = 0; loopIdx < indicesLoopSize - 1; ++loopIdx) {
    offset = loopIdx * indexFactor;
    ProcessSingleLoopIndices(offset, indexFactor);
}
// 尾批
offset = (indicesLoopSize - 1) * indexFactor;
ProcessSingleLoopIndices(offset, indicesTailUbFactor);
```

#### 5.4.4 ProcessSingleLoopIndices（`scatter_nd_deterministic.h:332-372`）

这是核心处理函数，处理一批 indices 行：

```
Step 1: 搬入 indices
─────────────────────
DataCopyPad(indicesLocal, indicesGm[indicesOffset * indexRank],
            {1, indicesLen * indexRank * sizeof(U)})
WaitFlag(MTE2_V)   // 等 MTE2 搬完，Vector 才能读

Step 2: 向量化计算 output 偏移
─────────────────────────────
ComputOutOfset(indicesLocal, indicesLen, indexRank)
WaitFlag(V_S)      // 等 Vector 算完，Scalar 才能读结果

Step 3: 逐行 scatter
─────────────────────
for (i = 0; i < indicesLen; ++i) {
    // 越界检查
    if (outOfst(i) < 0 || outOfst(i) >= batch) continue;

    // 目标行在 output 中的行号 → 列起始偏移
    varRefOffset = outOfst(i) * column;
    // 源数据在 updates 中的列起始偏移
    updatesOffset = (indicesOffset + i) * column;

    // 内层循环：按 updateFactor 分批搬运该行的列数据
    for (j = 0; j < updatesLoopSize - 1; ++j) {
        CopyInUpdates(updatesOffset, updateFactor);
        updatesOffset += updateFactor;
        CopyOutUpdates(varRefOffset, updateFactor);
        varRefOffset += updateFactor;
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
    orderReg = [0, 1, 2, ...] * indexRank    // 每行的起始 index
    invalidMask = ALL_FALSE

    for dim = 0 to indexRank-1:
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
output[R, column] 按列划分给不同 core:

Core 0: 写 col [0, columnFactor)
Core 1: 写 col [columnFactor, 2*columnFactor)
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

### 5.6 替代方案：UB 内累加（无 AtomicAdd）

当前非量化分支依赖 `SetAtomicAdd` + `PipeBarrier` 保证确定性。若不使用 AtomicAdd，可在 UB 内维护累加缓冲，遍历完所有 indices 后一次性写回 GM（普通写，每个地址只写一次）。

#### 5.6.1 核心思路

```
每个 core 维护 UB 累加缓冲 output_accum[batchFactor, columnFactor]
遍历所有 indices:
  对每个 index → 算 rowIdx → 若 rowIdx 在当前行块内 → output_accum[rowIdx, :] += updates[i, :]
全部遍历完后: output_accum → 一次性写回 GM
```

- **优点**：完全不需要 AtomicAdd、不需要排序、不需要 PipeBarrier
- **代价**：UB 需额外预留累加缓冲；output 较大时需分行块多趟遍历 indices

#### 5.6.2 数据类型与缓冲策略

##### 类型区分：Tin 与 Tout

由于 float16 累加存在精度问题，累加缓冲使用更高精度类型：

| 类型 | 说明 | 对应数据 |
|------|------|---------|
| `Tin` | 输入类型 | updates（GM → UB），可能为 float16 或 float32 |
| `Tout` | 累加/输出类型 | output_accum（UB 内累加），float16 时提升为 float32 |

当 `Tin = float16` 时，`Tout = float32`；当 `Tin = float32` 时，`Tout = float32`。

##### 双缓冲策略

| 缓冲 | 类型 | 双缓冲 | 说明 |
|------|------|--------|------|
| indices_buf | `U` | 是 | indices 搬入，与计算流水重叠 |
| outOfst_buf | `U` | 是 | 偏移结果，与下批搬入重叠 |
| input_buf | `Tin` | 是 | updates gather 搬入，A/B 交替 |
| output_accum | `Tout` | **否** | 累加结果，需持续累积，单缓冲 |
| stride/shape | `U` | 否 | 固定小缓冲 |

**output_accum 不开双缓冲**：它是累加目标，整个行块处理期间持续累积，不能被覆盖。

##### UB 空间预算

UB 空间分为两块**正交**的缓冲，互不影响大小：

```
UB = 流水缓冲 (由 indexFactor 决定)                    + 累加缓冲 (由 batchFactor 决定)
   = [2 * indexFactor * columnFactor * sizeof(Tin)       [batchFactor * columnFactor * sizeof(Tout)]
      + 2 * indexFactor * indexRank * sizeof(U)          ← 单缓冲
      + 2 * indexFactor * sizeof(U)]
      ← 均双缓冲
```

- **流水缓冲**：input_buf(双) + indices_buf(双) + outOfst_buf(双)，取决于 indexFactor 和 columnFactor
- **累加缓冲**：output_accum(单)，取决于 batchFactor 和 columnFactor

`indexFactor` 决定"每批搬多少行 index"，`batchFactor` 决定"UB 内累积多少行 output"，两者独立。

#### 5.6.3 Tiling 切分逻辑

##### 优先级

```
index 全载 > column 全载 > batch (剩余空间反推)
```

batchFactor 优先级最低，永远用剩余空间反推。index 和 column 的全载判断逐级递进，前者吃满后才考虑后者。

##### UB 约束方程

给定 indexFactor 和 columnFactor，先预留 1 行 output_accum，剩余空间反推 batchFactor：

```
pipeline = 2 * indexFactor * columnFactor * sizeof(Tin)          // input_buf 双缓冲
         + 2 * indexFactor * indexRank * sizeof(U)               // indices_buf 双缓冲
         + 2 * indexFactor * sizeof(U)                           // outOfst_buf 双缓冲

output_accum_1row = columnFactor * sizeof(Tout)

remaining = UB - pipeline - output_accum_1row

batchFactor = 1 + remaining / (columnFactor * sizeof(Tout))
batchFactor = min(batchFactor, batch)
```

##### 切分流程

```
MIN_COL_BYTES = 256      // columnFactor 最小有效字节数

Step 1: 最低约束下求最大 index 切分
  假设 batchFactor=1, columnFactor*sizeof(Tin)=256B (最小有效 column)

  pipeline_min = 2 * indexFactor * 256
               + 2 * indexFactor * (indexRank+1) * sizeof(U)
  output_accum_1row = (256 / sizeof(Tin)) * sizeof(Tout)

  indexFactor_max = (UB - output_accum_1row)
                  / (2 * (256 + (indexRank+1) * sizeof(U)))

Step 2: 判断 index 能否全载
  if indexNum ≤ indexFactor_max:
    // index 全载
    indexFactor = indexNum

    // 反算 column 切分: 用 indexFactor=indexNum, batch=1, 求 max columnFactor
    available = UB - 2 * indexNum * (indexRank+1) * sizeof(U)
    columnFactor_calc = available / (2 * indexNum * sizeof(Tin) + sizeof(Tout))

    if column ≤ columnFactor_calc:
      // column 全载
      columnFactor = column
    else:
      // column 切分
      columnFactor = columnFactor_calc

  else:
    // index 不能全载
    indexFactor = indexFactor_max
    columnFactor = 256 / sizeof(Tin)    // 保持最低 column

Step 3: 反推 batch (所有情况最后一步)
  pipeline = 2 * indexFactor * columnFactor * sizeof(Tin)
           + 2 * indexFactor * (indexRank+1) * sizeof(U)
  output_accum_1row = columnFactor * sizeof(Tout)
  remaining = UB - pipeline - output_accum_1row

  batchFactor = 1 + remaining / (columnFactor * sizeof(Tout))
  batchFactor = min(batchFactor, batch)

Step 4: 分核 (column 和 batch 的余数统一分配)
  // 外层工作单元 = column 切分数 × batch 切分数
  colChunks = ceilDiv(column, columnFactor)
  batchChunks = ceilDiv(batch, batchFactor)
  totalWorkUnits = colChunks * batchChunks

  // 工作单元均分到各核, 尾块自动落到最后几个核
  perCoreWorkUnits = ceilDiv(totalWorkUnits, coreNum)
  logicCoreNum = ceilDiv(totalWorkUnits, perCoreWorkUnits)

  // 每个 core 负责 [workUnitStart, workUnitStart+perCoreWorkUnits) 范围
  // 每个工作单元对应一个 (colIdx, batchIdx) 组合:
  //   colIdx = workUnitId / batchChunks
  //   batchIdx = workUnitId % batchChunks
  // 尾核的工作单元数可能少于 perCoreWorkUnits
  tailCoreWorkUnits = totalWorkUnits - (logicCoreNum - 1) * perCoreWorkUnits
```

##### 四种结果

| 情况 | index 全载 | column 全载 | batchFactor | 说明 |
|------|-----------|------------|-------------|------|
| **A** | 是 | 是 | ≥1 | 全载，最优 |
| **B** | 是 | 否 | =1 | index 全载，column 切分 |
| **C** | 否 | 否(256B) | =1 | index 切分，column 保持最低 |
| **D** | 是 | 是 | >1 | index+column 全载，剩余空间放大 batch |

##### 优先级决策树

```
          index 全载?
         /          \
       是            否
       │             │
  column 全载?    indexFactor = indexFactor_max
   /     \         columnFactor = 256B / sizeof(Tin)
  是      否        │
  │       │       batchFactor = 1 (通常)
 column   columnFactor
  =column  =columnFactor_calc
  │       │
  └───┬───┘
      │
 反推 batchFactor (剩余空间)
 batchFactor = 1 + remaining / (columnFactor * sizeof(Tout))
      │
      ▼
 分核: colChunks × batchChunks → 均分到 coreNum
```

#### 5.6.4 结果示例

##### 示例 1：output 较小，全载（情况 A/D）

```
batch=4, column=10, indexNum=3, UB=192KB
Tin=float16(2B), Tout=float32(4B), U=int32(4B), indexRank=1

Step 1: indexFactor_max
  pipeline_min = 2*indexFactor*256 + 2*indexFactor*2*4 = indexFactor*576
  output_accum_1row = 128*4 = 512B
  indexFactor_max = (192KB - 512) / 576 ≈ 340

Step 2: indexNum=3 ≤ 340 → index 全载
  indexFactor = 3
  available = 192KB - 2*3*2*4 = 192KB - 48 = 196528B
  columnFactor_calc = 196528 / (2*3*2 + 4) = 196528 / 16 = 12283
  column=10 ≤ 12283 → column 全载
  columnFactor = 10

Step 3: 反推 batch
  pipeline = 2*3*10*2 + 2*3*2*4 = 120 + 48 = 168B
  output_accum_1row = 10*4 = 40B
  remaining = 192KB - 168 - 40 ≈ 196368B
  batchFactor = 1 + 196368/40 = 4910 → min(4910, 4) = 4

→ index=3, column=10, batch=4, T=1 ✓ 全载
```

##### 示例 2：index 全载但 column 切分（情况 B）

```
batch=10000, column=4096, indexNum=100, UB=192KB
Tin=float16(2B), Tout=float32(4B), U=int32(4B), indexRank=1

Step 1: indexFactor_max
  indexFactor_max = (192KB - 512) / 576 ≈ 340

Step 2: indexNum=100 ≤ 340 → index 全载
  indexFactor = 100
  available = 192KB - 2*100*2*4 = 192KB - 1600 = 194560B
  columnFactor_calc = 194560 / (2*100*2 + 4) = 194560 / 404 ≈ 481
  column=4096 > 481 → column 切分
  columnFactor = 481

Step 3: 反推 batch
  pipeline = 2*100*481*2 + 1600 = 192400 + 1600 = 194000B
  output_accum_1row = 481*4 = 1924B
  remaining = 192KB - 194000 - 1924 < 0 → batchFactor = 1

→ index=100(全载), column=481(切分), batch=1
  T = 1 * ceilDiv(4096,481) * 10000 = 1 * 9 * 10000 = 90000
```

##### 示例 3：index 不能全载（情况 C）

```
batch=10000, column=4096, indexNum=10000, UB=192KB
Tin=float16(2B), Tout=float32(4B), U=int32(4B), indexRank=1

Step 1: indexFactor_max
  indexFactor_max = (192KB - 512) / 576 ≈ 340

Step 2: indexNum=10000 > 340 → index 不能全载
  indexFactor = 340
  columnFactor = 256 / 2 = 128

Step 3: 反推 batch
  pipeline = 2*340*128*2 + 2*340*2*4 = 174080 + 5440 = 179520B
  output_accum_1row = 128*4 = 512B
  remaining = 192KB - 179520 - 512 = 16640B
  batchFactor = 1 + 16640/512 = 1 + 32 = 33

→ index=340(切分), column=128(最低), batch=33
  T = ceilDiv(10000,340) * ceilDiv(4096,128) * ceilDiv(10000,33)
    = 30 * 32 * 304 = 291840
  → batchFactor 接近 1 时应考虑回退到 AtomicAdd 方案
```

#### 5.6.5 关键设计点

1. **优先级链**：index 全载 > column 全载 > batch 反推，前者吃满后才考虑后者
2. **最低约束求 indexFactor_max**：假设 column=256B、batch=1，算出 index 切分上限
3. **index 全载判断**：`indexNum ≤ indexFactor_max` 则全载，否则取 indexFactor_max
4. **column 全载判断**：用实际 indexFactor 反算 columnFactor_calc，与 column 比较
5. **batch 永远最后反推**：`batchFactor = 1 + remaining / (columnFactor * sizeof(Tout))`，用剩余空间
6. **256B 下限**：columnFactor * sizeof(Tin) ≥ 256B，保证 DMA 搬移效率
7. **回退判断**：当 batchFactor 始终接近 1 时（column 过大或 index 过多），应回退到当前 AtomicAdd 方案

#### 5.6.6 Kernel 计算流水图

##### 分核与工作单元映射

```
// Tiling 阶段已确定:
colChunks = ceilDiv(column, columnFactor)
batchChunks = ceilDiv(batch, batchFactor)
totalWorkUnits = colChunks * batchChunks
perCoreWorkUnits = ceilDiv(totalWorkUnits, coreNum)

// Kernel 中每个 core 的工作单元范围
blockIdx = GetBlockIdx()
workUnitStart = blockIdx * perCoreWorkUnits
workUnitEnd = min(workUnitStart + perCoreWorkUnits, totalWorkUnits)

// 每个 workUnitId 映射到 (colIdx, batchIdx)
colIdx = workUnitId / batchChunks
batchIdx = workUnitId % batchChunks

colStart = colIdx * columnFactor
colLen = min(columnFactor, column - colStart)       // 尾块

bStart = batchIdx * batchFactor
batchLen = min(batchFactor, batch - bStart)          // 尾块
```

**余数统一处理**：column 和 batch 的尾块（`colLen < columnFactor` 或 `batchLen < batchFactor`）自然融入工作单元映射，不需要特殊核处理。

##### 整体循环结构

```
for workUnitId = workUnitStart to workUnitEnd-1:     ← 分核: 每 core 处理若干工作单元
│
│  // 映射到 (colIdx, batchIdx)
│  colIdx = workUnitId / batchChunks
│  batchIdx = workUnitId % batchChunks
│  colStart = colIdx * columnFactor
│  colLen = min(columnFactor, column - colStart)    // 尾块处理
│  bStart = batchIdx * batchFactor
│  batchLen = min(batchFactor, batch - bStart)      // 尾块处理
│
│  ① 清零 output_accum[0..batchLen-1, :]            ← V 流水线 (Tout)
│
│  ② 遍历所有 indices (分批, 每批 indexFactor 行):
│     for each indices batch:
│        a. CopyIn indices → indices_buf (双缓冲)    ← MTE2
│        b. ComputOutOfset: 计算 1D 偏移             ← V
│           无效位置 (越界) → 置为 -1
│           附带产物: maxOffset (本批最大有效偏移)
│           若 maxOffset == -1 → 全部越界, 跳过 c/d
│           结果 → outOfst_buf (双缓冲)
│        c. 清零 input_buf + GatherDataCopy          ← V + MTE2
│           先清零 input_buf[0..indexFactor-1, 0..colLen-1]
│           按偏移搬入 update 行:
│           updates[originIdx[i], colStart:colStart+colLen] → input_buf[i, :] (Tin, 双缓冲)
│           (offset==-1 的行保持清零状态)
│        d. Accumulate: 遍历 batchLen 内每行         ← V
│           for localRow = 0 to batchLen-1:
│             output_accum[localRow, :] += input_buf[i, :]
│           (Tin → Tout 类型转换: float16 先 cast 到 float32 再累加)
│
│  ③ 写回: 整个 batchLen 一起拷出                    ← MTE3 (普通写)
│          output_accum[0..batchLen-1, :] → yGm[bStart..bStart+batchLen, colStart:colStart+colLen]
│          (Tout → Tin 类型转换: float32 cast 回 float16 后写回)
```

##### 关键优化点

1. **ComputeOutOfset 附带 maxOffset**：计算偏移时同步求本批最大有效偏移，若为 -1 说明全部越界，跳过 GatherDataCopy 和 Accumulate，节省 DMA 和计算开销

2. **input_buf 每批清零**：GatherDataCopy 前先清零 input_buf，越界行（offset==-1）保持 0 值，累加时加 0 不影响结果。这样避免逐行条件判断，可以向量化统一处理

3. **batchFactor 内循环累加**：Accumulate 阶段遍历 batchFactor 内每行，逐行从 input_buf 累加到 output_accum

4. **整个 batchFactor 一起拷出**：写回时不逐行写，整个 batchFactor 行一次性 DataCopyPad 到 GM，减少 MTE3 次数

##### 单批 indices 的流水线时序

每批 indices 的处理分为 5 个阶段，**indices_buf、outOfst_buf、input_buf 均双缓冲**：

```
               ┌── MTE2 ──┐┌── V ────┐┌── V+MTE2 ──────┐┌── V ──┐
               │          ││         ││                ││       │
Batch 0:       │ CopyIn   ││Compute  ││ Clear+Gather   ││Accum  │
               │ indices  │││Offset   ││ Update         ││       │
               │ → idxA   ││→ ofstA  ││→ inA(Tin)      ││(Tout) │
               │          ││+maxOffA ││                ││       │
               └──────────┘└─────────┘└────────────────┘└───────┘
                                          ┌── MTE2 ──┐┌── V ────┐┌── V+MTE2 ──────┐┌── V ──┐
Batch 1:                                  │ CopyIn   ││Compute  ││ Clear+Gather   ││Accum  │
                                          │ indices  │││Offset   ││ Update         ││       │
                                          │ → idxB   ││→ ofstB  ││→ inB(Tin)      ││(Tout) │
                                          │          ││+maxOffB ││                ││       │
                                          └──────────┘└─────────┘└────────────────┘└───────┘

时间轴 →→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→
```

若 `maxOffset == -1`，则跳过 Clear+Gather 和 Accumulate 阶段：

```
               ┌── MTE2 ──┐┌── V ────┐
               │          ││         │
Batch N:       │ CopyIn   ││Compute  │  maxOffset=-1 → 跳过后续
               │ indices  │││Offset   │
               │ → idxA   ││→ 全-1   │
               └──────────┘└─────────┘
                                        (直接进入下一批)
```

##### 流水线阶段说明

| 阶段 | 流水线 | 缓冲(双) | 类型 | 操作 | 依赖 |
|------|--------|---------|------|------|------|
| **a. CopyIn indices** | MTE2 | indices_buf | `U` | 从 GM 搬入 `indexFactor` 行 indices | 无 |
| **b. ComputOutOfset** | V | outOfst_buf | `U` | 计算 K 维坐标 × stride → 1D 偏移；越界标记 -1；**附带 maxOffset** | 依赖 a |
| **c. Clear+Gather** | V+MTE2 | input_buf | `Tin` | 先清零 input_buf，再用偏移 gather 搬入 update 列段（maxOffset==-1 时跳过） | 依赖 b |
| **d. Accumulate** | V | output_accum(单) | `Tout` | 遍历 batchFactor 内每行，`output_accum[r, :] += Cast<Tout>(input_buf[i, :])` | 依赖 c |

##### ComputOutOfset 向量化（含 maxOffset 计算）

与当前非量化分支的 `ComputOutOfsetVecImpl` 相同（`scatter_nd_deterministic.h:280-326`），增加 maxOffset 产物：

```
对每批 indices (indexFactor 行):
  outReg = 0                          // 累加器
  orderReg = [0,1,2,...] * indexRank   // 每行起始位置
  maxOffset = -1                       // 本批最大有效偏移

  for dim = 0 to indexRank-1:
    inReg = DataCopyGather(indices, orderReg)   // 收集当前维度坐标
    invalidMask |= (inReg < 0) | (inReg >= shapeBound)  // 越界检测
    outReg += inReg * stride[dim]      // 累加偏移
    orderReg += 1

  outReg = Select(invalidMask ? -1 : outReg)    // 越界 → -1

  // 附带产物: 求 maxOffset (仅对有效偏移)
  validMask = !invalidMask
  maxOffset = ReduceMax(outReg, validMask)       // 有效行中的最大偏移
  // 若全部越界, maxOffset 保持 -1

  Store outReg → outOfstBuf
  Store maxOffset → scalar (供后续判断)
```

##### Clear+Gather 搬入 update

```
// 第一步: 清零 input_buf (避免脏数据)
Duplicate(input_buf[0..indexFactor-1, :], 0)

// 若 maxOffset == -1, 跳过 Gather (全部越界, input_buf 保持全零)
if maxOffset == -1:
    continue

// 第二步: 按偏移 gather 搬入 (有效行覆盖清零值, 无效行保持 0)
对 outOfstBuf 中每个有效偏移 (≠ -1):
  updateRow = originIndex[i]           // 原始行号
  gmOffset = updateRow * column + colStart

  GatherDataCopy:
    src: updatesGm[gmOffset]           // GM 中散布的 update 行 (Tin)
    dst: input_buf[i, :]               // UB 中连续存放 (Tin)
    len: columnFactor                  // 当前 column 列段大小
```

**关键**：
- 清零后越界行保持 0 值，累加时加 0 不影响结果
- maxOffset==-1 时跳过整个 Gather，节省 DMA 开销
- update 行在 GM 中是散布的，GatherDataCopy 收集到 UB 连续存放

##### 累加阶段

```
// 遍历 batchFactor 内每行, 逐行累加
for i = 0 to indexFactor-1:
  offset = outOfstBuf[i]
  // 无需检查 offset==-1: input_buf 已清零, 加 0 无影响

  localRow = offset - bStart           // 映射到 UB 内行号
  if localRow < 0 || localRow >= batchFactor: continue   // 跳过不在当前行块

  // 向量化加法 (Tin → Tout 类型提升):
  //   若 Tin=float16: Cast input_buf[i,:] to float32, 再 Add 到 output_accum
  //   若 Tin=float32: 直接 Add
  tmpReg = Cast<Tout>(input_buf[i, :])
  Add(output_accum[localRow, :], tmpReg, columnFactor)
```

##### 写回阶段

```
// 整个 batchFactor 一起拷出
// output_accum (Tout) → yGm (Tin)
// 若 Tout=float32, Tin=float16: 需 Cast<float16> 后写回
// 若 Tout=float32, Tin=float32: 直接写回
result = Cast<Tin>(output_accum[0..batchFactor-1, :])
DataCopyPad(yGm[bStart..bStart+batchFactor, colStart:colEnd], result)
```

##### 完整流水线示意（含分核 + column 和 batch 循环）

```
┌──────────────────────────────────────────────────────────────────┐
│ 分核: totalWorkUnits = colChunks × batchChunks                   │
│   Core 0: workUnit [0 .. perCoreWorkUnits)                       │
│   Core 1: workUnit [perCoreWorkUnits .. 2*perCoreWorkUnits)      │
│   ...                                                            │
│   Core N: workUnit [.. totalWorkUnits)  ← 尾核可能少于满额       │
│                                                                  │
│ 每个 workUnit → (colIdx, batchIdx) → (colStart, bStart)          │
│   colIdx = workUnitId / batchChunks                              │
│   batchIdx = workUnitId % batchChunks                            │
│   colLen = min(columnFactor, column - colStart)    ← 尾块        │
│   batchLen = min(batchFactor, batch - bStart)      ← 尾块        │
└──────────────────────────────────────────────────────────────────┘

Core k 的工作流程:
┌──────────────────────────────────────────────────────────────────┐
│ workUnit 0 (colIdx=0, batchIdx=0):                              │
│   colStart=0, bStart=0, colLen=columnFactor, batchLen=batchFactor│
│                                                                  │
│   V:  clear output_accum[0..batchLen-1, :]         ← 清零        │
│   MTE2+V+V+MTE2+V:  indexBatch0 (idx→offset→clr+gather→accum)  │
│   MTE2+V+V+MTE2+V:  indexBatch1                     ← 双缓冲流水 │
│   ...                                                          │
│   MTE3: output_accum → yGm[bStart, colStart:colStart+colLen]  │
│              ← 整个 batchLen 一起拷出                           │
│                                                                  │
│ workUnit 1 (colIdx=0, batchIdx=1):                              │
│   colStart=0, bStart=batchFactor, ...                           │
│   V:  clear output_accum (重新清零)                              │
│   MTE2+V+V+MTE2+V:  indexBatch0 (重新遍历全部 indices)          │
│   ...                                                          │
│   MTE3: output_accum → yGm[...]                                │
│                                                                  │
│ ... (until core k's workUnits done)                            │
│                                                                  │
│ workUnit N (colIdx=last, batchIdx=last):  ← 尾块               │
│   colLen < columnFactor, batchLen < batchFactor                │
│   → 清零/搬入/累加/写回 均用实际 colLen/batchLen               │
└──────────────────────────────────────────────────────────────────┘
```

#### 5.6.7 与当前方案对比

| 维度 | 当前（AtomicAdd） | UB 累加方案 |
|------|-----------------|-----------|
| output_accum | 无 | `batchFactor * columnFactor * sizeof(Tout)` (单缓冲) |
| 流水缓冲双缓冲 | dataQueue 双缓冲 | indices_buf + outOfst_buf + input_buf 均双缓冲 |
| 类型区分 | Tin = Tout = T | Tin (输入), Tout (累加, float16→float32) |
| 写回方式 | 每个 index 立即 AtomicAdd 到 GM | column 列块处理完后一次性普通写 |
| indices 遍历次数 | 1× | `ceilDiv(column, columnFactor) × ceilDiv(batch, batchFactor)` × |
| update 搬入方式 | DataCopyPad 顺序搬入 | **GatherDataCopy** 按偏移 gather 搬入 |
| 需要 Atomic | 是 | **否** |
| 需要排序 | 否 | **否** |
| 需要 PipeBarrier | 是 | **否** |
| UB 压力 | 小 | **大**（多了累加缓冲 + 三组双缓冲） |
| 流水线 | CopyIn → AtomicAdd (2 阶段) | CopyIn → Offset → Gather → Accum (4 阶段) |

当 `columnFactor = column` 且 `batchFactor ≥ batch` 时（output 小），indices 只需遍历 1 次，是最优方案。当 output 较大时，需在 column 和 batchFactor 两个维度多趟遍历，趟数取决于 UB 容量分配。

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
