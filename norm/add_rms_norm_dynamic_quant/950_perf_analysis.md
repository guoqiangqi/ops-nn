# AddRmsNormDynamicQuant 950 Tiling+Kernel 联合性能分析

> tiling 决定了 kernel 的执行路径、UB 分配、循环结构，kernel 的性能瓶颈又受 tiling 参数直接约束。二者必须联合分析。

---

## 一、三个 Tiling 模板的 Tiling→Kernel 完整链路

### 1.1 模板选择流程（SetTilingParams）

```
SetTilingParams():
  ┌─ 优先级1: Perf（全载优化）
  │    条件: N ≤ 16384 且 CalFullLoadBaseM(N) ≥ 1
  │    baseN = numN, baseM = min(fullLoadBaseM, mPerCore)
  │    → KernelAddRmsNormDynamicQuantRegbasePerf
  │
  ├─ 优先级2: Normal（逐行处理）
  │    条件: CalUBTotalSize(1, numN) ≤ maxUbSize
  │    baseN = numN, baseM = 公式计算（可能 > 1）
  │    → KernelAddRmsNormDynamicQuantRegbase
  │
  └─ 优先级3: SplitReduce（切 N 维）
       条件: CalUBTotalSize(1, xReduceAlignNum, SPLIT) ≤ maxUbSize
       baseN = powerSplit, baseM = 1
       → KernelAddRmsNormDynamicQuantRegbaseSplitReduce
```

---

## 二、逐模板 Tiling↔Kernel 问题分析

### 2.1 Perf 模板（Tiling Type = 2）

#### Tiling 侧：CalFullLoadBaseM 的 UB 模型

**位置**: `tiling_arch35.cpp:373-412`

```
常驻部分 (LastUbSize):
  gamma               = baseNDtypeAlign * 2B
  smoothScale1        = baseNDtypeAlign * 2B     (如果存在)
  smoothScale2        = baseNDtypeAlign * 2B     (如果存在)
  beta                = baseNDtypeAlign * 2B     (如果存在)
  ALIGN_SPACE         = 1KB

每行部分 (mutilBaseM):
  x1/x2/xout          = 3 * baseNDtypeAlign * 2B  ← 3块同时存在，无复用
  xoutTmp(fp32)       = baseNDtypeAlign * 4B
  y1 × double buffer  = 2 * baseNB8Align * 1B     ← 开了DB
  y1Tmp               = baseNB32Align * 4B
  rstd/xReduceTmp     = 2 × 4B
  scale1 × double     = 2 × 4B                     ← 开了DB
  xTmp                = firstVcaddLength * 4B
```

**核心问题 A：x1/x2/xout 三块不重叠，占了每行 UB 的最大头**

`mutilBaseM` 中 `3 * baseNDtypeAlign * 2B`（x1+x2+xout）是最大的单项。以 N=4096、fp16 为例：
- x1: 4096×2 = 8KB
- x2: 4096×2 = 8KB
- xout: 4096×2 = 8KB
- 合计 **24KB** 仅用于输入输出

但实际执行时序是：**x1+x2 同时 CopyIn → Add → 写出 xout → x1/x2 释放**。如果 x1/x2/xout 复用同一块 UB（buffer 复用），每行只需 `baseNDtypeAlign * 2B`（最大的一块），而非 3 倍。

**Tiling 影响**：`CalFullLoadBaseM` 按当前不复用的模型算 baseM。如果做复用：
```
当前: mutilBaseM = 3*baseNDtypeAlign*2 + baseNDtypeAlign*4 + ...
复用后: mutilBaseM = 1*baseNDtypeAlign*2 + baseNDtypeAlign*4 + ...
节省: 2*baseNDtypeAlign*2B ≈ 2*4KB = 8KB/行
```
baseM 可以增大约 `(lastUbSize/当前mutilBaseM - lastUbSize/复用后mutilBaseM)` 行。以 200KB 可用 UB、N=4096 为例，baseM 可能从 4→6，**外循环减少 33%**。

#### Kernel 侧：Perf kernel 的执行流

```
Perf Process():
  CopyInGamma()        → MTE2: gamma/smooth 常驻
  CopyInDynamicQuant()
  for mOuterIdx in mOuterCnt:              ← 外循环由 tiling 的 baseM 决定
    CopyInXMutiMoveAlign(gmOffset, realM)  → MTE2: 一次性搬 baseM 行 x1+x2
    CalculateXAdd(...)                      → V: 逐行 x1+x2 → fp32 xoutTmp
    CopyOutX(gmOffset, realM)               → MTE3: 逐行写 xout (fp16)
    CalculateSquareReduceSum(...)           → V: baseM 次 VF ReduceSum
    CalculateRstd(...)                      → V: baseM 次 Newton-Raphson
    ComputeMutlScale(...)                   → V: baseM 行 × repeatTimes VL 循环
    ComputeMutlY(...)                       → V: baseM 行 × repeatTimes VL 循环
    CopyOutY(gmOffset, realM)               → MTE3: baseM 行 y1/y2
    CopyOutScale(...)                       → MTE3: baseM 个 scale
```

**核心问题 B：CopyIn→Compute→CopyOut 完全串行，无流水**

整个外循环是：
```
[MTE2: CopyIn x1,x2] → [V: Add+Rstd+Scale+Y] → [MTE3: CopyOut x,y,scale]
                      等 MTE2                    等 V
```

MTE2 结束前 Vector 完全空闲，V 结束前 MTE3 完全空闲。即使在 baseM>1 的内循环中，x1/x2 的 CopyIn 和 Add 也是串行的（因为 inQueueX1/X2 buffer_num=1）。

**Tiling 制约**：即使想开输入 double buffer，tiling 的 `CalFullLoadBaseM` 不考虑输入 DB（x1/x2 只按 1 份计算）。如果 kernel 要开 DB，tiling 的 UB 模型必须同步更新。

#### ComputeMutlScale 中逐行 scalar ReduceMax

**位置**: `regbase_perf.h:628-668`

```
for (uint16_t curA = 0; curA < curAloops; curA++) {
    // ... N 维 VF 循环: Abs+Max
    ReduceMax(scaleReg, scaleReg, maskRegFull);  // 1次 scalar ReduceMax
    Muls(scaleReg, scaleReg, DIV_FACTOR, maskRegOne);  // 1次 scalar Muls
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr+curA, scaleReg, maskRegOne);
}
```

每行 3 条 scalar 指令，baseM 行 = `3×baseM` 条。对于 baseM=4，12 条 scalar 指令。每条 scalar 延迟约 20-40 cycles（含流水线排空），总计 `12×30 = 360 cycles` 的 scalar 开销。在 N=4096 时，VF 计算大约需要 `64 repeats × 8 cycles ≈ 512 cycles/行 × 4 行 ≈ 2048 cycles`，scalar 占比约 **17%**。

**Tiling 关联**：baseM 越大，scalar 比例越低（因为 N 维 VF 循环不变，scalar 按行数增长）。但如果能批量 ReduceMax（先攒所有行的 max 到连续 buffer，再一次性处理），可以将 scalar 操作从 `O(baseM)` 降到 `O(1)`。

---

### 2.2 Normal 模板（Tiling Type = 0）

#### Tiling 侧：baseM 的计算

**位置**: `tiling_arch35.cpp:458-479`

```cpp
tmpUBSize = CalUBTotalSize(1, numN);  // M=1 时的总 UB
tilingParams.baseM = (maxUbSize - rstdRemainUBSize - justNUBSize) /
                     (tmpUBSize - rstdRemainUBSize - justNUBSize + rstdCount * sizeof(float));
```

`CalUBTotalSize(M, N)` 的 UB 模型假设**所有 buffer 同时存在**：
```
x1 + x2 + xout       = 3 × baseNReduceAlign × dtypeSize   ← M=1 时仍占 3 份
xoutTmp               = baseNReduceAlign × 4B
reduceBuf             = reduceSumBufAlign × 4B
gamma                 = baseNDtypeAlign × 2B
smoothScale1/2        = quantBufCnt × baseNDtypeAlign × 2B
y1                    = baseNB8Align × 1B
y1Tmp                 = baseNB32Align × 4B
beta                  = baseNDtypeAlign × 2B (可选)
y2 + y2Tmp            = (可选)
rstd + scale1         = 2 × AlignB32(M) × 4B              ← 唯一跟 M 相关的部分
scale2                = AlignB32(M) × 4B (可选)
```

**核心问题 C：Normal 模板的 baseM 计算只让 M 影响了 rstd/scale 的大小**

UB 中 M 相关的只有 `rstd/scale1/scale2`（各 `AlignB32(baseM)×4B`），其余全是 N 的固定开销。这意味着：
- 当 N 较大时，固定开销占 UB 大头，baseM 算出来很小（可能只有 1-3）
- **x1/x2/xout 的 3 份 UB 在 baseM=1 时仍然是 3 份**，但这三者的生命周期完全不重叠

**具体数值**（N=8192, fp16, 有 smooth1+smooth2, 无 beta）：
```
固定部分 (N相关):
  x1+x2+xout = 3 × 8192 × 2 = 48KB       ← 最大头
  xoutTmp    = 8192 × 4 = 32KB
  gamma      = 8192 × 2 = 16KB
  smooth1    = 8192 × 2 = 16KB
  smooth2    = 8192 × 2 = 16KB
  reduceBuf  ≈ 256 × 4 = 1KB
  y1         = 8192 × 1 = 8KB
  y1Tmp      = 8192 × 4 = 32KB
  y2         = 8192 × 1 = 8KB
  y2Tmp      = 8192 × 4 = 32KB
  小计 ≈ 209KB

M 相关部分 (每增 1 行):
  rstd+scale1+scale2 ≈ (2+1) × 32B = 96B/行   ← 极小

200KB UB 时: baseM = (200KB - 209KB) / 96B → 0（放不下！）
```

这个例子中 N=8192 时 **Normal 模板根本不会被选中**（CalUBTotalSize(1,8192) > maxUbSize），会 fallback 到 SplitReduce。但 N=4096 时：
```
固定部分 ≈ ~100KB
200KB UB: baseM ≈ (200K - 100K) / (100K - 100K + ...) ≈ 1-2
```
baseM 很小，外循环 `mOuterCnt = CeilDiv(mCore, baseM)` 很大，**每行的启动开销（CopyIn/CopyOut Queue 操作）被放大**。

#### Kernel 侧：Normal kernel 的逐行处理

**位置**: `regbase.h:125-141` (SubProcess)

```cpp
for (uint64_t mInnerIdx = 0; mInnerIdx < mInnerCnt; mInnerIdx++) {
    CopyInX(inQueueX1_, x1Gm_, gmOffsetXY, numN_, 0, baseNDtypeAlign_ - numN_);
    CopyInX(inQueueX2_, x2Gm_, gmOffsetXY, numN_, 0, baseNDtypeAlign_ - numN_);
    Compute(..., mInnerIdx, gmOffsetXY);
    CopyOutY(y1Gm_, outQueueY1_, gmOffsetXY, numN_);
}
```

**baseM=1 时每行经历**：
1. MTE2: CopyIn x1 (Queue Alloc+EnQue)
2. MTE2: CopyIn x2 (Queue Alloc+EnQue)
3. V: Compute (DeQue x1/x2, ReduceSumRstd, ComputeYScale, EnQue y/x)
4. MTE3: CopyOutX (DeQue xout, DataCopyPad, FreeTensor)
5. MTE3: CopyOutY (DeQue y1/y2, DataCopyPad, FreeTensor)
6. MTE3: CopyOutScale (DeQue scale, DataCopyImpl, FreeTensor)

每行 6 次 Queue 操作 + 3 次 DataCopyOut。**Queue 的 Alloc/EnQue/DeQue/FreeTensor 每次约 10-20 cycles**，6 次约 60-120 cycles/行。如果 mCore=1024，**纯 Queue 开销 ≈ 60K-120K cycles**，而实际计算每行约 200-500 cycles，Queue 开销占比 **20-60%**。

**Tiling 根因**：baseM 太小 → 外循环次数太多 → Queue 启动开销被放大。而 baseM 小的根因是 tiling 的 UB 模型不允许 buffer 复用。

---

### 2.3 SplitReduce 模板（Tiling Type = 1）

#### Tiling 侧

**位置**: `tiling_arch35.cpp:482-499`

```cpp
// baseN = powerSplit (由 CalUBTotalSize(1, xReduceAlignNum, SPLIT) 决定)
// baseM = 1 (固定)
tilingParams.powerSplit = tmpPowerCutN;
tilingParams.powerLoop = tmpLoop;  // = floor(N / powerSplit)
```

UB 模型 (`CalUBTotalSize(1, baseN, SPLIT)`) 比 Normal 模板多了：
```
level1Buf + level2Buf + level3Buf = 3 × ONCE_VECTOR_SIZE × 4B = 3 × 256 × 4 = 3KB
tempBuf = V_LENGTH × 4B = 256 × 4 = 1KB
```

但 rstd/scale 只占 `2 × B32_BLOCK_NUM × 4B = 64B`（不是按 M 算，按固定 8 元素算）。

**核心问题 D：SplitReduce 强制 baseM=1，每行 N 维被切成 nCnt 份**

每行处理流程：
```
SubProcessRstd:      nCnt 次 ComputeFormerHandle → nCnt 次 GM workspace 读写
SubProcessReduceMax:  nCnt 次 CopyInGamma+Quant → nCnt 次 GM workspace 读写
SubProcessScale:      1 次 scalar Muls
SubProcessY:         nCnt 次 GM workspace 读 → nCnt 次 CopyOutY
```

**每行的 GM workspace 操作**：
- `SubProcessRstd`: 写 xOutTmp 到 workspace（nCnt 次 DataCopy）
- `SubProcessReduceMax`: 读 xOutTmp + 写 smoothNorm（nCnt × 2 次 DataCopy）
- `SubProcessY`: 读 smoothNorm（nCnt 次 DataCopy）

总计每行 `4 × nCnt` 次 workspace DataCopy。每行 `4 × N × 4B` 的 GM 读写。

**Tiling 的 workspace 分配**：
```cpp
tilingParams.workspaceSize = WORKSPACE_COUNT * usedCoreNum * numN * sizeof(float);
// = 3 * coreNum * N * 4B
```

三份 workspace：y1Tmp + xOutTmp + y2Tmp，每个 core 一份 N×4B。但 nCnt 循环中每次只处理 baseN（远小于 N），**workspace 可以只分配 baseN 而非 N**，减少 `3 × (N - baseN) × coreNum × 4B`。

**Tiling 关联**：tiling 为每个 core 分配了 `N` 长度的 workspace，但 kernel 只需要当前 baseN 分片的 workspace。优化后 workspace 可降为 `3 × coreNum × baseN × 4B`。

#### Kernel 侧：SplitReduce 的 GM 通信瓶颈

**位置**: `regbase_split_reduce.h:247-253, 366-372`

每次 workspace 读写都伴随手写 event sync：
```cpp
SetFlag<HardEvent::V_MTE3>(eventVMTE3);
WaitFlag<HardEvent::V_MTE3>(eventVMTE3);    // 阻塞 V 等 MTE3
RmsNorm::DataCopyImpl<float>(...);           // MTE3 操作
SetFlag<HardEvent::MTE3_V>(eventMTE3V);
WaitFlag<HardEvent::MTE3_V>(eventMTE3V);    // 阻塞 MTE3 等 V
```

**V_MTE3 + MTE3_V 双向阻塞**：V 写完后必须等 MTE3 搬完才能继续。这在 nCnt 循环中重复 nCnt 次/行 × mCore 行。如果 N=16384、baseN=2048，nCnt=8，mCore=1024，则总共 **8192 次双向阻塞**。

**Tiling 根因**：SplitReduce 模板的 baseN 切得太细（每次只能放下 xReduceAlignNum），导致 nCnt 过大。如果 tiling 允许 buffer 复用，baseN 可以更大，nCnt 更小，workspace 操作更少。

---

## 三、跨模板的 Tiling+Kernel 联合问题

### 3.1 Tiling UB 模型不考虑 buffer 生命周期

**三个模板共用的 `CalUBTotalSize` 假设所有 buffer 同时存在**。但实际上：

```
时间轴: CopyIn(x1,x2) → Add+Cast → Rstd → Scale → Y → CopyOut
        |← x1/x2 存活 →|
                         |← xout 存活 →|
                         |← xoutTmp 存活 ────────────→|
                                       |← rstd 存活 →|
                                                      |← yTmp 存活 →|
                                                      |← y 存活 →|
```

x1/x2 和 xout/xoutTmp 的存活期不重叠 → 可以复用。
rstd 和 yTmp 的存活期不重叠 → 可以复用。
reduceSum 和 yTmp 的存活期不重叠 → 可以复用。

如果 tiling 模型支持**分阶段最大同时分配**（而非全量分配），UB 容量可以大幅下降，从而允许更大的 baseM/baseN。

### 3.2 Tiling 不区分 Perf/Normal kernel 的计算效率差异

Perf kernel 使用纯 VF 实现（`CalculateSquareReduceSum` + `CalculateRstd` + `ComputeMutlScale`），Normal kernel 使用旧 Intrinsic API（`NormCommon::ReduceSumRstd` + `ComputeYScale`）。

两者的**计算效率不同**，但 tiling 选择模板时**只看 UB 是否放得下**，不看计算路径的性能差异。导致某些场景（如 N=8192、baseM 算出 1-2 时）走 Normal 模板但性能远不如 Perf 模板。

实际上 Perf 模板的 `FULL_LOAD_R_MAX = 16384` 是一个硬限制。如果 N=8192 且 baseM=1，理论上 Perf 模板也能处理，但 tiling 选择了 Normal。应该让 Perf 覆盖更多场景（包括 baseM=1）。

### 3.3 Tiling 的 powerSplit 计算在 Normal 模板中浪费

**位置**: `tiling_arch35.cpp:528-531`

```cpp
if (TILING_TYPE_NORMAL == tilingParams.tilingType) {
    uint64_t tmpPower = std::floor(std::log(tilingParams.baseNReduceAlign) / std::log(LOG_2));
    tilingParams.powerSplit = std::pow(LOG_2, tmpPower);
}
```

Normal 模板计算了 `powerSplit`，但 Normal kernel（`KernelAddRmsNormDynamicQuantRegbase`）使用 `NormCommon::ReduceSumRstd`，并不使用 `powerSplit`。这个值被传到 kernel 但未使用。

更重要的是：如果 Normal kernel 改为 VF 实现，需要 `powerSplit` 做 binary reduce，此时当前的 `powerSplit = floor(log2(baseNReduceAlign))` 可能不是最优值。VF binary reduce 的效率取决于 `powerSplit` 与 V_LENGTH 的关系，当前计算方式没有考虑这一点。

### 3.4 Normal 模板的 baseM 公式近似误差

**位置**: `tiling_arch35.cpp:473-477`

```cpp
tilingParams.baseM = (maxUbSize - rstdRemainUBSize - justNUBSize) /
                     (tmpUBSize - rstdRemainUBSize - justNUBSize + rstdCount * sizeof(float));
```

这个公式是线性近似（假设 UB = a + b*M），但实际的 UB 分配有 B32 对齐：
```cpp
uint64_t ubFactorRstd = CeilAlign(baseM, B32_BLOCK_NUM);  // kernel 中
```

`CeilAlign(baseM, 8)` 使 rstd/scale 的 UB 在 baseM=1 时是 32B，baseM=9 时从 36B 跳到 72B（×2）。线性近似在边界处可能多算或少算，导致：
- **多算**：baseM 被低估，UB 没用满
- **少算**：kernel InitBuffer 时 UB 不够，运行时错误

### 3.5 Empty 模板的 workspace 和 tiling 不匹配

**位置**: `tiling_empty.cpp:259`

```cpp
ge::graphStatus AddRmsNormDynamicQuantEmptyTiling::GetWorkspaceSize()
{
    workspaceSize_ = MIN_WORKSPACE_SIZE;  // 16MB
}
```

Empty kernel 几乎不做计算（只往 scale 写 -inf），但 tiling 分配了 16MB workspace。这 16MB 在多算子并发时完全浪费。Empty 模板应该分配 0 workspace。

---

## 四、优化路线图（Tiling+Kernel 联合）

### Phase 1: Tiling UB 模型重构 — 释放 UB 空间

| 改动 | 涉及文件 | 效果 |
|------|---------|------|
| 修改 `CalUBTotalSize` / `CalUsedSize` 支持 buffer 复用模型 | tiling_arch35.cpp | Perf 模板 baseM 增大 30-50% |
| x1/x2/xout 分阶段计算（最大同时存在 = max(x1+x2, xout) 而非 x1+x2+xout） | tiling_arch35.cpp | Normal 模板 baseM 增大 50-100% |
| reduceBuf/rstd/yTmp 分阶段计算 | tiling_arch35.cpp | SplitReduce 模板 baseN 可增大 |

### Phase 2: Kernel buffer 复用 — 落地 Tiling 的优化假设

| 改动 | 涉及文件 | 效果 |
|------|---------|------|
| Perf kernel: x1/x2/xout 使用同一块 UB，按阶段 Alloc/Free | regbase_perf.h | UB 减 ~16KB，baseM 可更大 |
| Normal kernel: x1/x2 复用同一 Queue，Compute 后手动释放 | regbase.h | Queue 开销减半 |
| SplitReduce kernel: workspace 只存 baseN 而非 N | regbase_split_reduce.h + tiling | workspace 减 3×(N-baseN)×core×4B |

### Phase 3: Double Buffer — 依赖 Phase 1/2 释放的 UB 空间

| 改动 | 涉及文件 | 效果 |
|------|---------|------|
| Perf kernel: inQueueX1/X2 改 buffer_num=2 | regbase_perf.h + tiling CalFullLoadBaseM | MTE2/V 流水重叠 |
| Normal kernel: inQueueX1 改 buffer_num=2 | regbase.h + tiling CalUBTotalSize | 每行 CopyIn 和 Compute 重叠 |
| Tiling 同步更新 UB 模型（输入 buffer ×2） | tiling_arch35.cpp | baseM 可能略降，但流水收益更大 |

### Phase 4: VF 优化 — 减少 scalar 开销

| 改动 | 涉及文件 | 效果 |
|------|---------|------|
| ComputeMutlScale: 批量 ReduceMax（攒 M 个 max 到连续 buffer，最后统一 Muls） | regbase_perf.h | scalar 从 O(M) → O(1) |
| ComputeMutlY: Div → Muls（存 div_factor 而非 scale） | regbase_common.h | 每行每 repeat 省 ~26 cycles |
| CalculateRstd: 减为 1 轮 Newton-Raphson（或直接 Div+Sqrt） | regbase_perf.h | VF 指令减半，寄存器减 4 个 |
| 合并 VF0+VF1 为一个 `__VEC_SCOPE__` | regbase_common.h | 省 1 次 PipeBarrier + scope 切换 |

### Phase 5: 流水和时序优化

| 改动 | 涉及文件 | 效果 |
|------|---------|------|
| SplitReduce: 消除手写 V_MTE3/MTE3_V sync，用 Queue 的 EnQue/DeQue 自动管理 | regbase_split_reduce.h | 消除 8192 次双向阻塞 |
| Perf kernel: 外循环 MTE3(CopyOut iter0) ∥ V(Compute iter1) ∥ MTE2(CopyIn iter2) | regbase_perf.h | 流水线利用率 33%→70%+ |
| Empty kernel: workspace 改为 0 | tiling_empty.cpp | 省 16MB HBM |
| Normal/SplitReduce: DEFAULT_SYS_WORKSPACE 改为按需计算 | tiling_arch35.cpp | Normal/Perf 省固定 16MB |

### 预期性能提升

| 模板 | 当前瓶颈 | Phase 1-3 后 | Phase 4-5 后 |
|------|---------|-------------|-------------|
| Perf | 串行无流水 + baseM 受限 | baseM 增大 + 输入 DB → **~40% 提升** | 批量 scalar + 合并 VF → **再 ~15%** |
| Normal | baseM=1-2 + Queue 开销 + 无 DB | baseM 增大 + 复用 → **~50% 提升** | DB + pipeline → **再 ~25%** |
| SplitReduce | nCnt 过大 + workspace 巨大 + 阻塞 | baseN 增大 → nCnt 减半 → **~30%** | 去 sync + workspace 优化 → **再 ~20%** |
