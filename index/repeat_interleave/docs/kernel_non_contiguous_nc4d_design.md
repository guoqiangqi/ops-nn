# RepeatInterleave 非连续输入 NDDMA 直读设计（4D 抽象）

## 0. 文档信息

| 项 | 值 |
|---|---|
| 状态 | kernel + tiling 已实现并验证；op_api 路由与正式 UT 待补 |
| 基线 | `dab8cba10`（upstream） |
| 分支 | `feat/repeat-interleave-nc4d` |
| tiling key | `103`（`RepeatInterleave_103`） |
| 适用 arch | dav-3510 / dav-5102（ascend950 / ascend350 / mc62） |
| 验证环境 | CANN 9.2.0，CCE 编译 + tiling UT 探针（无真机） |

---

## 1. 背景与目标

`repeat_interleave(x, repeats, dim=0)` 在连续输入下按行处理：第 rowIdx 行重复 `repeats[rowIdx]` 次。
当 `x` 是**视图**（viewOffset + 每维 strided）时，同一个逻辑行的元素在 GM 中不再连续。

目标：**只改造读入端**，用 NDDMA 多维搬运指令把非连续视图行直接读成连续 UB 数据；
repeat 展开与写回沿用既有 SIMD（VF）模板。约束：

- viewShape 维度 ≤ 4；
- 任意一根或多根轴可非连续（含 dim0）；
- repeat 轴固定 `dim == 0`；
- 每次填 UB 的数据**只发一条 NDDMA**（不出现 head/body/tail 多段拆分）。

---

## 2. 收敛口径

| 条件 | 处理 |
|---|---|
| 输入不是视图 | 让给存量模板（本类 `IsCapable` 返回 false） |
| viewShape rank ∉ [1, 4] | tiling `GRAPH_FAILED` |
| `dim != 0` | `GRAPH_FAILED` |
| dtype == BOOL | `GRAPH_FAILED` |
| repeats dtype ∉ {int32, int64} | `GRAPH_FAILED` |
| 任一 stride < 0 或 ≥ 2^40 | `GRAPH_FAILED` |
| `D > 1` 且 `rowStride == 0`（行广播） | `GRAPH_FAILED` |
| 参与寻址的尾轴 stride == 0（轴广播） | `GRAPH_FAILED` |
| 越界（`offset + maxAddr > storageSize - 1`） | `GRAPH_FAILED` |
| repeats 长度 ∉ {1, D}（且非 0 维） | `GRAPH_FAILED` |
| arch ∉ {dav-3510, dav-5102} | `GRAPH_FAILED`（由 op_api 侧回退物化） |

> 视图输入一律由本类接管（即使 strides 恰好连续）。原因：存量模板读 `GetStorageShape()`，
> 对视图会按底层 storage 计算，结果错误；本类按 viewShape/viewStrides 计算，天然覆盖连续视图。

---

## 3. 形状抽象

viewShape 尾部补齐为 4 维 `(D, A, B, C)`，缺失轴补 1；对应 strides `(sD, sA, sB, sC)`。

> 符号与代码名对照：`D` → `rowCount`，`A/B/C` → `tailDimSize[0..2]`（外→内，已剔除 size==1 的轴），
> `sD` → `rowStride`，`sA/sB/sC` → `tailDimStride[0..2]`。

```
行内展平下标 i ∈ [0, rowElemCount)，rowElemCount = A*B*C
addr(rowIdx, i) = rowIdx*sD + a*sA + b*sB + c*sC，其中 a,b,c 是 i 在 (A,B,C) 下的坐标
```

- `D`：dim0 长度，repeat 轴；`sD` 可为任意非负值（`D>1` 时须 > 0）。
- 尾轴中 `size == 1` 的轴不参与寻址，直接剔除；剩下的按外→内记为 `tailDim[]`（≤3 个）。

示例：

| viewShape | 补齐后 | tailDim（外→内） |
|---|---|---|
| `(8, 64)` | `(8, 64, 1, 1)` | `[64]` |
| `(4, 2, 100, 200)` | 同 | `[2, 100, 200]` |
| `(4, 1, 3, 1, 5)`（超 4 维，拒绝） | — | — |

---

## 4. 为什么可以做到"一次填充一条 NDDMA"

NDDMA 一次只能表达一个**笛卡尔矩形**：每层 `loopSize` 对所有外层迭代相同。
任意窗口 `[colStart, colStart+copyElemCount)` 在 `(a,b,c)` 空间一般是阶梯形（首残行/整行/末残行），
必须拆 1~3 段。本设计通过 **tiling 保证窗口边界落在外层块边界上**，使窗口恒为矩形：

设 tailDim 从内往外的后缀积为 `innerDimProd[j]`（`innerDimProd[tailDimNum-1] = tailDim[tailDimNum-1]`，
`innerDimProd[j] = innerDimProd[j+1] * tailDimSize[j]`）。选择：

```
alignUnitSize  = 不超过 ubFactor 的最粗后缀积（即最内 m 个维的乘积）；
dmaLevel     = min(m + 1, tailDimNum)；
copyBlockSize = min((ubFactor / alignUnitSize) * alignUnitSize, rowElemCount)  —— alignUnitSize 的整数倍；
```

行长 `rowElemCount` 是 `alignUnitSize` 的整数倍，因此所有块（含最后一块）都是 `alignUnitSize` 的整数倍：

- 最内 `dmaLevel-1` 个维被**整块覆盖**（满矩形）；
- 再外一层维只覆盖**连续的一段**（`partialElemCount = copyElemCount / innerFullElemCount`）；
- 更外层维在这次填充中是**固定坐标**。

于是单次 NDDMA 的 1/2/3 层描述符即可完整表达，不需要 head/tail 拆分。

若最内层维本身就大于 ubFactor（无法整块装入），退化处理：`dmaLevel = 1`，`copyBlockSize = ubFactor`，
循环粒度改为"逐最内层行"，每次填充仍落在最内层行内部 → 仍是矩形。

```
图 1  对齐粒度 alignUnitSize 与块长 copyBlockSize

tailDim = [A, B, C]，alignUnitSize = B*C（覆盖最内 2 维），copyBlockSize = m*alignUnitSize

rowElemCount = A*B*C
         |<-- unit -->|
 slice:  [ u0 ][ u1 ][ u2 ][ u3 ][ u4 ][ u5 ][ u6 ] ...   每个 u = B*C 个元素
         |<---- copyBlockSize ------>|<---- copyBlockSize ------>|
          fill0 (m 个 u)        fill1 (m 个 u)         最后一块仍为 unit 的整数倍
          +- 每次填充都是矩形: 最内层整块 + 外层连续一段 -+

最内层维 C > ubFactor（一个 u 都放不下）:
  innermost row: |<-- copyBlockSize -->|<-- copyBlockSize -->| ... |<- tail ->|
  循环按"最内层行"推进，每次填充仍完整落在同一最内层行内
```

---

## 5. NDDMA 描述符

记 tailDim 维尺寸/步长为 `tailDimSize[j]/tailDimStride[j]`（外→内），`tailDimNum` 为尾轴非退化维数，`dmaLevel` 为本次使用的层数：

```
partialDimIdx = tailDimNum - dmaLevel                       // 部分覆盖维
innerFullElemCount   = innerDimProd[partialDimIdx]           // 内部满维乘积 = 部分维在其下层的元素数
partialElemCount = copyElemCount / innerFullElemCount             // 部分维覆盖个数

base = rowIdx*sD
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

实现见 `op_kernel/arch35/repeat_interleave_nc_reader.h`（`NcRowReader::Load`）。

```
图 2  NDDMA 描述符与 tailDim 维的对应（索引 0 = 最内层）

view 第 rowIdx 行的地址网格:
        c: 0 .. C-1
   b=0  +-----------+   ^
   b=1  |           |   | strideB
   ...  |   B x C   |   v
   b=B-1+-----------+
        <--- strideC --->
   a 维: 每跨一个 a 区块跳 strideA

dmaLevel=3（窗口 = m 个完整 a-slice）:
   NDDMA dmaLevel 2 : loopSize = m,       srcStride = sA, dstStride = B*C
   NDDMA dmaLevel 1 : loopSize = B,       srcStride = sB, dstStride = C
   NDDMA dmaLevel 0 : loopSize = C,       srcStride = sC, dstStride = 1
   -> UB 目标布局 [a][b][c] 紧凑

dmaLevel=2（窗口 = 若干整 b 行，落在同一 a 内）:
   NDDMA dmaLevel 1 : loopSize = copyElemCount/C, srcStride = sB, dstStride = C
   NDDMA dmaLevel 0 : loopSize = C,       srcStride = sC, dstStride = 1

dmaLevel=1（窗口 = 最内层行内一段）:
   NDDMA dmaLevel 0 : loopSize = copyElemCount,   srcStride = sC, dstStride = 1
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
```

### 6.2 UB 预算

```
ubFactor = ubSize / 2 / (2*sizeof(T) + sizeof(U))，向下对齐 32
```

对应 xIn 双缓冲 + xOut 双缓冲 + repeats 单缓冲。

### 6.3 对齐粒度与层数

见 §4 公式；特例：

- `tailDimNum == 0`（每行仅 1 个元素）：`alignUnitSize=1, copyBlockSize=1, dmaLevel=1`；
- `innerDimProd[tailDimNum-1] > ubFactor`（最内层维放不下）：`alignUnitSize=innerDimProd[tailDimNum-1], copyBlockSize=ubFactor, dmaLevel=1`。

### 6.4 分核

二维切分：**行组 × 行内 tile**。

```
rowGroupNum        = min(D, totalCoreNum)
rowsPerCore= ceil(D / rowGroupNum)，rowGroupNum 再按实际回算
fillAlignSize        = (alignUnitSize <= ubFactor) ? copyBlockSize : innermostDimSize
colTileNum         = min(totalCoreNum / rowGroupNum, max(1, rowElemCount / (2*fillAlignSize)))
colTileElemCount      = ceil(ceil(rowElemCount / colTileNum) / fillAlignSize) * fillAlignSize   // 对齐到填充粒度
colTileNum         = ceil(rowElemCount / colTileElemCount)
usedCoreNum     = rowGroupNum * colTileNum
```

- 核 c 处理行区间 `[(c/colTileNum)*each, +each)`，行内 tile `[(c%colTileNum)*colTileElemCount, +colTileElemCount)`。
- `colTileElemCount` 是 `fillAlignSize` 的整数倍 → tile 内每次填充仍是矩形。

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
  rowEndIdx    = min(rowStartIdx + rowsPerCore, D)
  tileElemCount   = min(colTileElemCount, rowElemCount - colTileStart)

两种典型配置:
  (a) D >= 核数: rowGroupNum = 核数, colTileNum = 1, each = ceil(D/核数)   -> 按行均分
  (b) D <  核数: rowGroupNum = D,   each = 1, colTileNum ~= 核数/D        -> 每核一行, 行内再切 tile
```
- 行区间起点 `rowStartIdx > 0` 时，核需自行累加 `repeats[0..rowStartIdx)` 得到输出起始行（见 §8）。

---

## 7. Kernel 执行流程

实现见 `op_kernel/arch35/repeat_interleave_nc.h`。

```
图 4  UB 空间分配（TPipe 初始化）

ubSize
+----------------------------------------------------------+
| xIn  buf0 : ubFactor * sizeof(T)                         |  双缓冲
| xIn  buf1 : ubFactor * sizeof(T)                         |
+----------------------------------------------------------+
| xOut buf0 : ubFactor * sizeof(T)                         |  双缓冲
| xOut buf1 : ubFactor * sizeof(T)                         |
+----------------------------------------------------------+
| repeats   : ubFactor * sizeof(U)                         |  单缓冲
+----------------------------------------------------------+

ubFactor = ubSize / 2 / (2*sizeof(T) + sizeof(U)), 向下对齐 32

单次填充内的使用:
  xIn : [ copyElemCount ]                                     copyElemCount  <= copyBlockSize <= ubFactor
  xOut: [ copyElemCount ][ copyElemCount ] ... [ copyElemCount ]              repeatCopies 份, repeatCopies <= ubFactor/copyElemCount
        <---------- repeatCopies * copyElemCount ---------->
```

```
Init:
  reader.Init(xGm, rowStride, tailDimNum, tailDimSize[], tailDimStride[], dmaLevel)
  InitBuffer(repeats, 1, ubFactor*sizeof(U))
  InitBuffer(xIn,  2, ubFactor*sizeof(T))
  InitBuffer(xOut, 2, ubFactor*sizeof(T))

Process:
  rowStartIdx/rowEndIdx/colTileStart/tileElemCount 由 blockIdx 解出
  outElemCursor = SumRepeatsBefore(rowStartIdx) * rowElemCount
  for rowIdx in [rowStartIdx, rowEndIdx):
      R = repeats[rowIdx]（scalar 模式直接取 tiling 值）
      if R > 0: ProcessRow(rowIdx, colTileStart, tileElemCount, R, outElemCursor)
      outElemCursor += R * rowElemCount

ProcessRow:
  alignUnitSize <= ubFactor:
      for colStart = colTileStart; colStart < colTileEnd; colStart += copyBlockSize:
          ProcessFill(rowIdx, colStart, min(copyBlockSize, colTileEnd-colStart), R, outElemBase)
  else（逐最内层行）:
      for innerDimStart in colTileStart; innerDimStart < colTileEnd; innerDimStart += innermost:
          for colStart = innerDimStart; colStart < innerDimEnd; colStart += copyBlockSize:
              ProcessFill(...)

ProcessFill:
  NDDMA: reader.Load(xIn, rowIdx, colStart, copyElemCount)          // 单条
  repeatCopies 上限 = min(R, ubFactor/copyElemCount, 65535)
  while 剩余:
      VF:  xIn[0..copyElemCount) -> xOut[0..repeatCopies*copyElemCount)（复制 repeatCopies 份）
      DataCopy:
          copyElemCount == rowElemCount → 连续写 repeatCopies*copyElemCount 个元素
          否则            → LoopMode {src stride=copyElemCount, dst stride=rowElemCount}
```

输出位置：`outElemBase + r*rowElemCount + colStart`（r ∈ [0, R)）。

```
图 5  单次填充的数据流与输出位置

   GM 视图第 rowIdx 行 [colStart, colStart+copyElemCount)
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

   输出布局（第 rowIdx 行重复 R 次）:
     y: [ copy0 ][ copy1 ] ... [ copyR-1 ]      每份 rowElemCount
         ^outElemBase   +rowElemCount
     一行写完后 outElemCursor += R*rowElemCount, 进入下一个 rowIdx
```

---

## 8. 数据结构与接口

### 8.1 tiling data（key 103）

| 字段 | 含义 |
|---|---|
| `rowCount / rowElemCount / rowStride` | 行数、每行元素数、行间步长 |
| `tailDimNum / tailDimSize[3] / tailDimStride[3]` | 尾轴非退化维数 / 长度 / 步长（外→内） |
| `dmaLevel` | 单次填充使用的 NDDMA 层数（1~3） |
| `alignUnitSize / copyBlockSize / innermostDimSize` | 对齐粒度 / 块长 / 最内层维长度 |
| `ubFactor` | UB 缓冲元素数 |
| `usedCoreNum / rowsPerCore / tailCoreRows` | 分核 |
| `colTileNum / colTileElemCount` | 每行列块数 / 每块元素数 |
| `repeatScalarValue` | `-1` 表示 tensor repeats；否则为标量值（含单元素 tensor） |
| `totalOutRows` | 输出 dim0 长度（用于 scalar repeats 反推） |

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
| CCE 编译 | ascend950 / ascend350 / mc62 / ascend960dt 全部 SUCCESS |
| tiling 探针 | 36/36（29 存量 + 4 直读 + 3 防御失败）；探针已删除，未入库 |

直读用例（期望 tiling 数据逐字段核对）：

| # | 场景 | key | dmaLevel | unit/copyBlockSize | 分核 |
|---|---|---|---|---|---|
| 1 | `(2,4,4,6)/(960,240,36,2)` 全轴跨步 | 103 | 3 | 96 / 96 | 2 核 |
| 2 | `(4,2,100,200)/(48000,24000,200,1)` | 103 | 2 | 200 / 10400 | 4 核 |
| 3 | `(3,1,1,20000)/(21000,21000,21000,1)` 最内层超大 | 103 | 1 | 20000 / 10560 | 3 核 |
| 4 | `(1,10,100,100)/(200000,20000,200,1)` 行内 tile | 103 | 3 | 10000 / 10000 | 5 核 |

防御用例：rank=5、axis=1、BOOL 均 `GRAPH_FAILED`。

---

## 11. 已知限制与后续工作

1. **op_api 路由**：eager 路径补 `IsNcDirectSupported` + `CreateView`（零拷贝直传）+ 强制 V1。
2. **数值验证**：需真机/指令级仿真验证 LoopMode 非零 `srcStride` 写回；
   仿真需覆盖 dmaLevel 1/2/3、CP 切分、scalar/tensor repeats。
3. **前缀和开销（记录，暂未实现）**：行切模式下每核扫描 `[0, rowStartIdx)`，复杂度 O(coreNum × D)，
   关键路径约 D 次标量读。可复用存量前缀和实现，方案如下：
   - `CumSumTiling()`（`repeat_interleave_tiling_base.cpp`）计算前缀和阶段的 tiling 字段；
   - `CumSumExclusive`（`cum_sum_exclusive.h`）把 exclusive 前缀和
     `P[i] = Σ_{j<i} repeats[j]` 写入 userWs；消费端（`repeat_interleave_base.h`）直接拿它作
     输出行偏移，与 NC 所需的 `outElemCursor = P[rowStartIdx] × rowElemCount` 语义一致；
   - 接入：tiling 增加 `useCumSum` 开关（tensor repeats && rowGroupNum > 1 && D ≥ 阈值），
     `blockDim = max(usedCoreNum, cumSumCoreNum)`；apt 中先跑 `CumSumExclusive` → `SyncAll()` →
     `pipe.Reset()` → NC kernel；NC kernel 用 `P[rowStartIdx]` 替代 `SumRepeatsBefore`；
   - 注意：`CumSumTiling()` 会覆盖 `ubFactor_`，需先算前缀和字段再算 NC 填充计划；
     workspace 需增加 `D×sizeof(V) + cumSumCoreNum×sizeof(V)`，V 与 `isCumSumCast_` 一致；
   - 小 D（低于阈值）仍用现有扫描，避免额外的全局同步开销。
4. **正式 UT 与文档**：本轮探针不入库；后续补 `tests/ut/op_host` 与 `tests/ut/op_api` 用例。
5. **>4D 视图**：当前直接报错；可在 tiling 前做轴合并（row-major collapse）再判定。

---

## 12. 风险清单

| 风险 | 影响 | 缓解 |
|---|---|---|
| `viewOffset` 未折入 GM_ADDR | 读错基址 | 依赖框架视图指针语义；真机首测项 |
| LoopMode `loop1SrcStride≠0` 语义 | 部分行写回错位 | 真机首测；备选逐行 DataCopy |
| tiling 对齐不变式被破坏 | 单次 NDDMA 读到阶梯区域 | tiling 为唯一保证；kernel 不感知窗口形状，需 UT 覆盖边界 |
| 行切前缀和过慢 | 小 rowElemCount 大 D 场景性能差 | 后续 workspace 前缀和 |
| 负 repeats 值 | 游标回退 | 输入合法性由 op_api/上层保证（与存量一致） |
