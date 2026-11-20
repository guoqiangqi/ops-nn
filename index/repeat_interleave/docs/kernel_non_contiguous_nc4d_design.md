# RepeatInterleave 非连续输入 NDDMA 直读设计（任意 repeat 轴，rank ≤ 4）

## 0. 文档信息

| 项 | 值 |
|---|---|
| 状态 | kernel + tiling 已实现并验证（方案C：`(outer, K, inner)` 三段分解，repeat 轴可为任意维）；op_api 路由与正式 UT 待补 |
| 基线 | `dab8cba10`（upstream） |
| 分支 | `feat/repeat-interleave-nc4d` |
| tiling key | `103`（`RepeatInterleave_103`） |
| 适用 arch | dav-3510 / dav-5102 / dav-9201 / dav-9202（ascend950 / ascend350 / mc62 / ascend960dt / ascend960pr） |
| 验证环境 | CANN 9.2.0，CCE 编译（ascend950 任务 1 通过）+ tiling UT 探针（无真机） |

---

## 1. 背景与目标

`repeat_interleave(x, repeats, dim)` 沿指定轴展开。当 `x` 是**视图**（viewOffset + 每维 strided）时，
同一个逻辑行（固定其余坐标、沿 repeat 轴取一个元素/一段）在 GM 中不再连续。

目标：**只改造读入端**，用 NDDMA 多维搬运指令把非连续视图行直接读成连续 UB 数据；
repeat 展开与写回沿用既有 SIMD（VF）模板。约束：

- viewShape 维度 ≤ 4；
- **repeat 轴可为任意维**（首维、中间维、末维均可），不再固定 `dim == 0`；
- 任意一根或多根轴可非连续（含 repeat 轴本身）；
- 每次填 UB 的数据**只发一条 NDDMA**（不出现 head/body/tail 多段拆分）。

---

## 2. 收敛口径

| 条件 | 处理 |
|---|---|
| 输入不是视图 | 让给存量模板（本类 `IsCapable` 返回 false） |
| viewShape rank ∉ [1, 4] | tiling `GRAPH_FAILED` |
| `axis ∉ [0, rank)` | tiling `GRAPH_FAILED`（由基类 `CheckShape` 拦截） |
| dtype == BOOL | `GRAPH_FAILED` |
| repeats dtype ∉ {int32, int64} | `GRAPH_FAILED` |
| 任一 stride < 0 或 ≥ 2^40 | `GRAPH_FAILED` |
| 任一 size > 1 的轴 stride == 0（轴广播） | `GRAPH_FAILED`（outer / repeat 轴 / inner 统一处理） |
| 越界（`offset + maxAddr > storageSize - 1`） | `GRAPH_FAILED` |
| repeats 长度 ∉ {1, K}（且非 0 维） | `GRAPH_FAILED` |
| arch ∉ {dav-3510, dav-5102, dav-9201, dav-9202} | `GRAPH_FAILED`（由 op_api 侧回退物化） |

> 视图输入一律由本类接管（即使 strides 恰好连续）。原因：存量模板读 `GetStorageShape()`，
> 对视图会按底层 storage 计算，结果错误；本类按 viewShape/viewStrides 计算，天然覆盖连续视图。

---

## 3. 形状抽象

以 repeat 轴为分界，把 viewShape 切成三段：

```
outer = (shape[0], ..., shape[axis-1])     // 轴左侧，逐坐标参与基址
K     = shape[axis]                        // repeat 轴长度
inner = (shape[axis+1], ..., shape[rank-1]) // 轴右侧，交给单条 NDDMA
```

对应 strides：

```
outerStride[d] = stride[d]        (d < axis)
axisStride     = stride[axis]
tailDimStride  = stride[axis+1..] (size>1 的 inner 轴，外→内)
```

地址模型：

```
rowBase(o..., k) = Σ_d o_d * outerDimStride[d] + k * axisStride
addr(o..., k, i...) = rowBase(o..., k) + Σ_j inner_j * tailDimStride[j]
```

- `outer` 中 `size == 1` 的轴剔除（不参与寻址）；`outerCount = ∏ shape[0..axis-1]`。
- `inner` 中 `size == 1` 的轴剔除；剩下的按外→内记为 `tailDim[]`（≤ 3 个），
  `rowElemCount = ∏ shape[axis+1..rank-1]`。
- `K` 不剔除（repeat 轴本身）。
- 总行数 `rowCount = outerCount * K`，每行由 `(outerIdx, k)` 唯一确定。

示例：

| viewShape | axis | outerDim | K | tailDim（外→内） | rowElemCount |
|---|---|---|---|---|---|
| `(8, 64)` | 0 | `[]` | 8 | `[64]` | 64 |
| `(4, 2, 100, 200)` | 1 | `[4]` | 2 | `[100, 200]` | 20000 |
| `(4, 2, 100, 200)` | 2 | `[4, 2]` | 100 | `[200]` | 200 |
| `(2, 4, 4, 6)` | 3 | `[2, 4, 4]` | 6 | `[]` | 1 |

> repeat 轴为末维时 inner 为空（`tailDimNum == 0`）：每行只有 1 个元素，
> kernel 退化为逐元素搬运，写回时 `repeatCopies` 个元素在输出上连续。

---

## 4. 为什么可以做到"一次填充一条 NDDMA"

NDDMA 一次只能表达一个**笛卡尔矩形**：每层 `loopSize` 对所有外层迭代相同。
任意窗口 `[colStart, colStart+copyElemCount)` 在 inner 坐标空间一般是阶梯形（首残行/整行/末残行），
必须拆 1~3 段。本设计通过 **tiling 保证窗口边界落在内层块边界上**，使窗口恒为矩形：

设 tailDim 从内往外的后缀块为 `suffixProd[j]`（`suffixProd[tailDimNum-1] = tailDimSize[tailDimNum-1]`，
`suffixProd[j] = suffixProd[j+1] * tailDimSize[j]`，即第 j 维及其内层所有尾轴的元素数）。选择：

```
targetTileSize  = ceil(rowElemCount / desiredColTileNum)
alignCap        = min(maxFillElems, targetTileSize)
alignUnitSize   = 不超过 alignCap 的最粗后缀块；若 innermost > alignCap 则取 1
dmaLevel        = min(覆盖维数 + 1, tailDimNum)               // align=1 时为 1
copyBlockSize   = min((maxFillElems / alignUnitSize) * alignUnitSize, rowElemCount)
```

行长 `rowElemCount` 是 `alignUnitSize` 的整数倍，因此所有块（含最后一块）都是 `alignUnitSize` 的整数倍：

- 最内 `dmaLevel-1` 个维被**整块覆盖**（满矩形）；
- 再外一层维只覆盖**连续的一段**（`partialElemCount = copyElemCount / innerFullElemCount`）；
- 更外层维在这次填充中是**固定坐标**。

于是单次 NDDMA 的 1/2/3 层描述符即可完整表达，不需要 head/tail 拆分。

**部分维边界截断**：即使 fill 按 `alignUnitSize` 对齐，也可能跨过"部分维"（`partialDimIdx =
tailDimNum - dmaLevel`）的边界；跨维处 GM 地址会跳变，统一步长的描述符无法表达。因此 kernel 侧统一按
`partialDimSpan = ∏_{j≥partialDimIdx} tailDimSize[j]` 分段，段内再按 `copyBlockSize` 切填充，
段末尾的 fill 自动截断。这样任意 tile 大小都安全，同时修掉了"fill 跨中间尾轴"的隐患。

若最内层维大于 `alignCap`（一个完整内层块都放不下），退化处理：`alignUnitSize = 1, dmaLevel = 1`，
fill 被 `partialDimSpan`（此时等于最内层维）截断 → 每次填充仍落在同一最内层维内部。

```
图 1  对齐粒度 alignUnitSize 与块长 copyBlockSize

tailDim = [A, B, C]，alignUnitSize = B*C（覆盖最内 2 维），copyBlockSize = m*alignUnitSize

rowElemCount = A*B*C
         |<-- unit -->|
 slice:  [ u0 ][ u1 ][ u2 ][ u3 ][ u4 ][ u5 ][ u6 ] ...   每个 u = B*C 个元素
         |<---- copyBlockSize ------>|<---- copyBlockSize ------>|
          fill0 (m 个 u)        fill1 (m 个 u)         最后一块仍为 unit 的整数倍
          +- 每次填充都是矩形: 最内层整块 + 外层连续一段 -+

最内层维 C > alignCap（一个完整内层块都放不下）:
  alignUnitSize = 1, dmaLevel = 1
  innermost dim: |<-- copyBlockSize -->|<-- copyBlockSize -->| ... |<- tail ->|
  fill 由 partialDimSpan 截断，每次填充仍完整落在同一最内层维内
```

---

## 5. NDDMA 描述符

记 tailDim 维尺寸/步长为 `tailDimSize[j]/tailDimStride[j]`（外→内），`tailDimNum` 为 inner 非退化维数，
`dmaLevel` 为本次使用的层数。**行基址由调用方给出**（outer 坐标 + `k * axisStride`），reader 不负责任何行间跳变：

```
partialDimIdx = tailDimNum - dmaLevel                       // 部分覆盖维
innerFullElemCount   = innerDimProd[partialDimIdx]           // 内部满维乘积 = 部分维在其下层的元素数
partialElemCount = copyElemCount / innerFullElemCount        // 部分维覆盖个数

rowBase = Σ_d o_d * outerDimStride[d] + k * axisStride
base    = rowBase
        + Σ_{j < partialDimIdx} ((colStart / innerDimProd[j]) % tailDimSize[j]) * tailDimStride[j]   // 固定维
        + ((colStart / innerDimProd[partialDimIdx]) % tailDimSize[partialDimIdx]) * tailDimStride[partialDimIdx] // 部分维起点
```

描述符（索引 0 = 最内层）：

| 层 | loopSize | loopSrcStride | loopDstStride |
|---|---|---|---|
| 0（满） | `tailDimSize[tailDimNum-1]` | `tailDimStride[tailDimNum-1]` | 1 |
| 1（满） | `tailDimSize[tailDimNum-2]` | `tailDimStride[tailDimNum-2]` | `tailDimSize[tailDimNum-1]` |
| `dmaLevel-1`（部分） | `partialElemCount` | `tailDimStride[partialDimIdx]` | `innerFullElemCount` |

`dmaLevel = 1` 时只有部分层（`partialElemCount = copyElemCount`）；`dmaLevel = 2/3` 时按上表取前 dmaLevel 层。
每次 `DataCopy` 前调用 `NdDmaDci()` 刷新 NDDMA DataCache（多核一致性）。

实现见 `op_kernel/arch35/repeat_interleave_nc_reader.h`（`NcRowReader::Load`，入参为 `rowBase`）。

```
图 2  NDDMA 描述符与 tailDim 维的对应（索引 0 = 最内层）

inner 坐标网格（对固定行 (o..., k)）:
        c: 0 .. C-1
   b=0  +-----------+   ^
   b=1  |           |   | strideB
   ...  |   B x C   |   v
   b=B-1+-----------+
        <--- strideC --->
   a 维: 每跨一个 a 区块跳 strideA

dmaLevel=3（窗口 = m 个完整 a-slice）:
   NDDMA 第 2 层 : loopSize = m,       srcStride = sA, dstStride = B*C
   NDDMA 第 1 层 : loopSize = B,       srcStride = sB, dstStride = C
   NDDMA 第 0 层 : loopSize = C,       srcStride = sC, dstStride = 1
   -> UB 目标布局 [a][b][c] 紧凑

dmaLevel=2（窗口 = 若干整 b 行，落在同一 a 内）:
   NDDMA 第 1 层 : loopSize = copyElemCount/C, srcStride = sB, dstStride = C
   NDDMA 第 0 层 : loopSize = C,               srcStride = sC, dstStride = 1

dmaLevel=1（窗口 = 最内层行内一段）:
   NDDMA 第 0 层 : loopSize = copyElemCount,   srcStride = sC, dstStride = 1
```

---

## 6. Tiling 算法

实现见 `op_host/arch35/repeat_interleave_tiling_nc.cpp`。

### 6.1 视图信息

```
viewShape[4]、viewStride[4]（补齐，缺失轴 size=1/stride=0）
storageSize = GetStorageShape().GetShapeSize()
viewOffset  = max(0, GetInputOffset())
inputShape_ = viewShape（供基类 CheckShape 使用）
axis        = 归一化到 [0, rank)
```

### 6.2 三段分解

```
outerCount  = ∏_{i < axis} viewShape[i]
outerDim[]  = { (size, stride) | i < axis 且 size > 1 }        // ≤ 3 个
axisLen     = viewShape[axis]
axisStride  = viewStride[axis]
rowElemCount= ∏_{i > axis} viewShape[i]
tailDim[]   = { (size, stride) | i > axis 且 size > 1 }        // ≤ 3 个
rowCount    = outerCount * axisLen
```

### 6.3 UB 预算（按需分配，不再均分）

三块缓冲各自按实际需求定容，剩余空间全部给 xOut：

```
repeats  : scalar 时只留 32 个元素；tensor 时取 min(K, 16KB/sizeof(U)) 再向上对齐 32
maxFill  : floor((ubSize - 预留 - repeats字节) / (4*sizeof(T)))，向下对齐 32
           // 4 = xIn 双缓冲 2 份 + xOut 至少能放下一份完整填充的 2 份
xInCapacity  = ceil(copyBlockSize, 32)，且不超过 maxFill
xOutCapacity = 剩余字节 / (2*sizeof(T))，不超过 65535*copyBlockSize
```

- xIn 只需容纳一次实际填充（`copyBlockSize`），不需要和 xOut 一样大。
- xOut 拿剩余空间后，单次展开份数上限为 `xOutCapacity/copyElemCount`，比均分方案能一次展开更多份，减少 VF/写回循环次数。
- repeats 只用于按 repeat 轴查表，标量时几乎不占空间；tensor 时用固定字节预算分块，避免按 UB 大小分配造成浪费。
- `NC_UB_RESERVED_BYTES = 2KB` 作为 TPipe/对齐余量。

### 6.4 对齐粒度与层数

先按核数确定"希望把每行切成几块"（§6.5），再用目标列块大小给对齐粒度加一个上限，见 §4 公式。特例：

- `tailDimNum == 0`（repeat 轴为末维，每行仅 1 个元素）：`alignUnitSize=1, copyBlockSize=1, dmaLevel=1`；
- `suffixProd[tailDimNum-1] > alignCap`（最内层维放不下）：`alignUnitSize=1, copyBlockSize=min(maxFillElems, rowElemCount), dmaLevel=1`。

### 6.5 分核

二维切分：**行组 × 行内 tile**。行是 `(outerIdx, k)` 的展平下标，`rowStartIdx / axisLen = outerIdx`，
`rowStartIdx % axisLen = k`。先定行组，再按"剩余核数"决定列块数：

```
rowGroupNum        = min(rowCount, totalCoreNum)
rowsPerCore        = ceil(rowCount / rowGroupNum)，rowGroupNum 再按实际回算
minTileElems       = max(32, 512 / sizeof(T))                  // 列块元素数下限（约 512B）
desiredColTileNum  = min(totalCoreNum / rowGroupNum, rowElemCount / minTileElems)
                     若行长跨度 < 128KB（小算子）或 tailDimNum == 0，则固定为 1
targetTileSize     = ceil(rowElemCount / desiredColTileNum)
alignUnitSize      = 按 §6.4 选择（受 targetTileSize 约束）
colTileElemCount   = ceil(ceil(rowElemCount / desiredColTileNum) / alignUnitSize) * alignUnitSize
colTileNum         = ceil(rowElemCount / colTileElemCount)
usedCoreNum        = rowGroupNum * colTileNum
```

- 核 c 处理行区间 `[(c/colTileNum)*rowsPerCore, +rowsPerCore)`，行内 tile `[(c%colTileNum)*colTileElemCount, +colTileElemCount)`。
- `colTileElemCount` 是 `alignUnitSize` 的整数倍 → tile 内每次填充仍对齐；部分维边界由 kernel 的 `partialDimSpan` 截断。
- 行跨度用 `1 + Σ(tailDimSize[j]-1)*tailDimStride[j]` 估算；太小说明是稠密小算子，多开核没有收益。
- 整行放得进 UB 时不再退化成"一行一核"：`desiredColTileNum` 仍会按核数把行切开。

```
图 3  二维分核拓扑：usedCoreNum = rowGroupNum * colTileNum

                      colTileIdx = 0        1             colTileNum-1
rowGroup = 0      blockIdx = 0        1          ...  colTileNum-1      行区间 [0, each)
rowGroup = 1      blockIdx = colTileNum  colTileNum+1  ...  2*colTileNum-1   行区间 [each, 2*each)
   ...
rowGroup = r-1                                                      最后一段(可能不足 each)

解算:
  rowStartIdx  = (blockIdx / colTileNum) * rowsPerCore
  colTileStart = (blockIdx % colTileNum) * colTileElemCount
  rowEndIdx    = min(rowStartIdx + rowsPerCore, rowCount)
  tileElemCount   = min(colTileElemCount, rowElemCount - colTileStart)

两种典型配置:
  (a) rowCount >= 核数: rowGroupNum = 核数, colTileNum = 1, each = ceil(rowCount/核数) -> 按行均分
  (b) rowCount <  核数: rowGroupNum = rowCount, each = 1, colTileNum ~= 核数/rowCount -> 每核一行, 行内再切 tile

行与轴坐标换算:
  outerIdx = rowStartIdx / axisLen
  k        = rowStartIdx % axisLen
  行基址    = GetOuterBase(outerIdx) + k * axisStride
```

---

## 7. Kernel 执行流程

实现见 `op_kernel/arch35/repeat_interleave_nc.h`。

```
图 4  UB 空间分配（TPipe 初始化，按需定容）

ubSize
+----------------------------------------------------------+
| xIn  buf0 : xInCapacity  * sizeof(T)                     |  双缓冲
| xIn  buf1 : xInCapacity  * sizeof(T)                     |
+----------------------------------------------------------+
| xOut buf0 : xOutCapacity * sizeof(T)                     |  双缓冲
| xOut buf1 : xOutCapacity * sizeof(T)                     |
+----------------------------------------------------------+
| repeats   : repeatCapacity * sizeof(U)                   |  单缓冲
+----------------------------------------------------------+
| 预留      : NC_UB_RESERVED_BYTES (2KB)                   |
+----------------------------------------------------------+

xInCapacity  = ceil(copyBlockSize, 32)          // 一次填充的真实大小
xOutCapacity = 剩余空间 / (2*sizeof(T))         // 上限 65535*copyBlockSize
repeatCapacity = scalar ? 32 : min(K, 16KB/sizeof(U))，向上对齐 32

单次填充内的使用:
  xIn : [ copyElemCount ]                                     copyElemCount  <= copyBlockSize <= xInCapacity
  xOut: [ copyElemCount ][ copyElemCount ] ... [ copyElemCount ]              repeatCopies 份, repeatCopies <= xOutCapacity/copyElemCount
        <---------- repeatCopies * copyElemCount ---------->
```

```
Init:
  reader.Init(xGm, tailDimNum, tailDimSize[], tailDimStride[], dmaLevel)
  InitBuffer(repeats, 1, repeatCapacity*sizeof(U))
  InitBuffer(xIn,  2, xInCapacity*sizeof(T))
  InitBuffer(xOut, 2, xOutCapacity*sizeof(T))

Process:
  rowStartIdx/rowEndIdx/colTileStart/tileElemCount 由 blockIdx 解出
  outerIdx = rowStartIdx / axisLen
  k        = rowStartIdx % axisLen
  gmOuterBase = GetOuterBase(outerIdx)          // Σ coord_d * outerDimStride[d]
  outElemCursor = outerIdx * totalOutAxis * rowElemCount
                + SumRepeatsBefore(k) * rowElemCount
  for rowIdx in [rowStartIdx, rowEndIdx):
      R = repeats[k]（scalar 模式直接取 tiling 值）
      if R > 0: ProcessRow(gmOuterBase + k*axisStride, colTileStart, tileElemCount, R, outElemCursor)
      outElemCursor += R * rowElemCount
      k++; if k == axisLen: { k = 0; outerIdx++; gmOuterBase = GetOuterBase(outerIdx) }

ProcessRow:
  // 先按"部分维"边界分段，段内再按 copyBlockSize 切填充，保证每段都是矩形
  for colStart = colTileStart; colStart < colTileEnd; colStart = segEnd:
      segEnd = min(colStart 所在 partialDimSpan 段的末尾, colTileEnd)
      for fillStart = colStart; fillStart < segEnd; fillStart += copyBlockSize:
          ProcessFill(...)

ProcessFill:
  NDDMA: reader.Load(xIn, gmRowBase, colStart, copyElemCount)        // 单条
  repeatCopies 上限 = min(R, xOutCapacity/copyElemCount, 65535)
  while 剩余:
      VF:  xIn[0..copyElemCount) -> xOut[0..repeatCopies*copyElemCount)（复制 repeatCopies 份）
      DataCopy:
          copyElemCount == rowElemCount → 连续写 repeatCopies*copyElemCount 个元素
          否则            → LoopMode {src stride=copyElemCount, dst stride=rowElemCount}
```

输出位置：`outElemBase + r*rowElemCount + colStart`（r ∈ [0, R)）。
`outElemBase` 是**该行在输出中的首地址**，已经包含 `outerIdx * totalOutAxis * rowElemCount`
（输出 outer 块步长 = `totalOutAxis * rowElemCount`）与 `Σ_{j<k} repeats[j] * rowElemCount`。

```
图 5  单次填充的数据流与输出位置

   GM 视图第 (outerIdx, k) 行 [colStart, colStart+copyElemCount)
             |
             |  (1) 1 条 NDDMA (dmaLevel 1~3)
             v
   xIn[0..copyElemCount)                      UB，紧凑
             |
             |  (2) VF 复制 repeatCopies 份
             v
   xOut[0..repeatCopies*copyElemCount)              UB
             |
             |  (3) DataCopy
             |      copyElemCount == rowElemCount : 连续块 repeatCopies*copyElemCount
             |      否则            : LoopMode { srcStride=copyElemCount, dstStride=rowElemCount }
             v
   y[outElemBase + r*rowElemCount + colStart, +copyElemCount)   r ∈ [0, repeatCopies)

   输出布局（第 k 行重复 R 次）:
     y: [ copy0 ][ copy1 ] ... [ copyR-1 ]      每份 rowElemCount
         ^outElemBase   +rowElemCount
     一行写完后 outElemCursor += R*rowElemCount, 进入下一行
```

---

## 8. 数据结构与接口

### 8.1 tiling data（key 103）

| 字段 | 含义 |
|---|---|
| `rowCount` | 总行数 = `outerCount * axisLen` |
| `rowElemCount` | 每行 inner 元素数 |
| `axisLen / axisStride` | repeat 轴长度 K / 步长 |
| `outerCount` | outer 元素个数 |
| `outerDimNum / outerDimSize[3] / outerDimStride[3]` | outer 中 size>1 的维数 / 长度 / 步长（外→内） |
| `totalOutAxis` | 输出 repeat 轴长度（`yShape[axis]`，等于 Σ repeats） |
| `tailDimNum / tailDimSize[3] / tailDimStride[3]` | inner 中 size>1 的维数 / 长度 / 步长（外→内） |
| `dmaLevel` | 单次填充使用的 NDDMA 层数（1~3） |
| `alignUnitSize / copyBlockSize` | 对齐粒度 / 块长（实际填充还会被 tile 与部分维边界截断） |
| `xInCapacity` | xIn 单缓冲元素数（一次填充的真实大小） |
| `xOutCapacity` | xOut 单缓冲元素数（决定单次展开份数上限） |
| `repeatCapacity` | repeats 缓冲元素数（scalar 时最小块，tensor 时按字节预算分块） |
| `usedCoreNum / rowsPerCore / tailCoreRows` | 分核 |
| `colTileNum / colTileElemCount` | 每行列块数 / 每块元素数 |
| `repeatScalarValue` | `-1` 表示 tensor repeats；否则为标量值（含单元素 tensor） |

### 8.2 分发

`repeat_interleave_apt.cpp` 增加 key 103 分支，模板 `RepeatInterleaveNcImpl<DTYPE_X, DTYPE_REPEATS>`，
由 `__NPU_ARCH__ ∈ {3510, 5102}` 守卫；其余 arch 不编译该路径。

### 8.3 编译

`op_kernel/CMakeLists.txt` 的 `COMPUTE_UNITS` 增加 `ascend950 ascend350`
（否则 NDDMA 实现不进 950/350 产物）。

---

## 9. 判定与防御

- 判定单点：本 tiling 类（`IsCapable = InputIsView`）。
- 视图输入若任一校验失败 → `GRAPH_FAILED`，**绝不按连续布局静默读取**。
- 非视图输入 → `GetShapeAttrsInfo` 委托基类、`IsCapable=false` → 存量模板接管。
- arch 守卫：tiling 拒绝非 3510/5102；kernel 侧 `#if` 不编译 NDDMA 代码。
- 待补：op_api 侧在 eager 路径做 arch/dtype 判定后 `CreateView` 直传；当前 eager 仍走 `Contiguous`
  物化，因此 NC 路径仅图模式/直调 tiling 可达。

---

## 10. 验证记录（本地，无真机）

| 项 | 结果 |
|---|---|
| tiling 编译 | `repeat_interleave_tiling_nc.cpp` / `repeat_interleave_tiling_arch35.cpp` SUCCESS |
| CCE 编译 | ascend950（dav-3510）与 ascend350（dav-5102）key 103 SUCCESS |
| UB 预算仿真 | 200k 组随机 dtype/UB/填充组合：三块缓冲总和不超 UB，xIn/xOut 均能放下一次填充 |
| 旧探针（dim0） | 33/33（29 存量 + 4 方案B探针）；探针已删除，未入库 |

任意轴能力的关键回归点（需后续真机/仿真补测）：

| # | 场景 | 期望 |
|---|---|---|
| 1 | `(4,2,100,200)`, axis=1 | outer=4, K=2, inner=100×200；输出 outer 块步长 = `K'*20000` |
| 2 | `(4,2,100,200)`, axis=2 | outer=4×2, K=100, inner=200；行跨 outer 边界时游标不跳变 |
| 3 | `(2,4,4,6)`, axis=3 | tailDimNum=0，逐元素搬运，写回连续 |
| 4 | axis=0 且 strides 非连续 | 与旧行为一致（outerDimNum=0） |

---

## 11. 已知限制与后续工作

1. **op_api 路由**：eager 路径补 `IsNcDirectSupported` + `CreateView`（零拷贝直传）+ 强制 V1。
2. **数值验证**：需真机/指令级仿真验证 LoopMode 非零 `srcStride` 写回；
   仿真需覆盖 dmaLevel 1/2/3、部分维边界截断（`partialDimSpan`）、列切分、scalar/tensor repeats、
   以及 repeat 轴位于首/中/末三种位置。
3. **分核启发式参数**：`NC_MIN_TILE_BYTES=512`、`NC_MIN_ROW_SPAN_BYTES=128KB` 是先验值，
   真机数据出来后可按场景调整；调整只影响性能，不影响正确性。
4. **前缀和开销（记录，暂未实现）**：行切模式下每核扫描 `[0, k0)`，复杂度 O(coreNum × K)，
   关键路径约 K 次标量读。可复用存量前缀和实现：
   - `CumSumTiling()`（`repeat_interleave_tiling_base.cpp`）计算前缀和阶段的 tiling 字段；
   - `CumSumExclusive`（`cum_sum_exclusive.h`）把 exclusive 前缀和
     `P[i] = Σ_{j<i} repeats[j]` 写入 userWs；
   - 消费端：`outElemCursor = outerIdx * totalOutAxis * rowElemCount + P[k0] * rowElemCount`；
   - 接入：tiling 增加 `useCumSum` 开关（tensor repeats && rowGroupNum > 1 && K ≥ 阈值），
     `blockDim = max(usedCoreNum, cumSumCoreNum)`；apt 中先跑 `CumSumExclusive` → `SyncAll()` →
     `pipe.Reset()` → NC kernel；
   - 注意：`CumSumTiling()` 会改写基类的 `ubFactor_`，需先算前缀和字段再算 NC 填充计划；
     workspace 需增加 `K×sizeof(V) + cumSumCoreNum×sizeof(V)`。
5. **正式 UT 与文档**：本轮探针不入库；后续补 `tests/ut/op_host` 与 `tests/ut/op_api` 用例。
   视图输入的 UT 需要 faker 支持 `TensorV2` + stride，当前公共 faker 的 `InputTensors` 会被 `Build()`
   覆盖，需先扩展测试基础设施。
6. **>4D 视图**：当前直接报错；可在 tiling 前做轴合并（row-major collapse）再判定，
   或把 `NC_OUTER_DIM_NUM/NC_TAIL_DIM_NUM` 扩到 5（NDDMA 指令支持 5 层 loop）。

---

## 12. 风险清单

| 风险 | 影响 | 缓解 |
|---|---|---|
| `viewOffset` 未折入 GM_ADDR | 读错基址 | 依赖框架视图指针语义；真机首测项 |
| LoopMode `loop1SrcStride≠0` 语义 | 部分行写回错位 | 真机首测；备选逐行 DataCopy |
| tiling 对齐不变式被破坏 | 单次 NDDMA 读到阶梯区域 | tiling 为唯一保证；kernel 不感知窗口形状，需 UT 覆盖边界 |
| outer 混合进制分解越界 | 读错 outer 块 | `outerCount` 与各维 size 在 tiling 校验；kernel 只在 rowEnd 前调用 |
| 行切前缀和过慢 | 小 rowElemCount 大 K 场景性能差 | 后续 workspace 前缀和 |
| 负 repeats 值 | 游标回退 | 输入合法性由 op_api/上层保证（与存量一致） |
