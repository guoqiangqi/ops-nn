# AddRmsNormDynamicQuant: 910B vs 950 (Regbase) 实现差异对比

## 模板对应关系

| 910B 模板 | 950 模板 | 语义定位 |
|-----------|---------|---------|
| Normal (key=1) | Perf (key=100+2) | 最优路径：多行并行 + 权重复用 |
| SingleRow (key=2) | Normal/Regbase (key=100+0) | 次选路径：逐行处理完整 D 维 |
| SliceD (key=3) | Split/RegbaseSpiltReduce (key=100+1) | 兜底路径：切 D 维 + workspace |
| 无对应 | Empty (key=500) | 950 独有：N=0 空张量退化场景 |

---

## 一、架构与编程模型

| 维度 | 910B (`__CCE_AICORE__ == 220`) | 950 (`__CCE_AICORE__ == 310`) |
|------|------|------|
| **芯片** | Ascend 910B | Ascend 950 (arch35) |
| **编程模型** | AscendC 传统 Vector API | AscendC + MicroAPI (`__VEC_SCOPE__` 寄存器级编程) |
| **数据搬运** | `DataCopyPad` + 自封装 `DataCopyEx/Stride` | `RmsNorm::DataCopyImpl`（带 pad 参数封装） |
| **流水同步** | `PipeBarrier<PIPE_V>()` 显式 barrier | MicroAPI `LocalMemBar<VEC_STORE, VEC_LOAD>()` 更精细 |
| **Reduce 原语** | `WholeReduceSum/Max` + 手写二分折叠 | MicroAPI `ReduceSum/ReduceMax` 硬件指令 |
| **量化类型** | INT8, INT4 | INT8, FP8(E4M3/E5M2), HiFloat8 |
| **Overflow 控制** | 无 | `SetOverflowMode<T_Y>()` 动态切换溢出模式 |
| **Cube 参与度** | 默认调度 | Empty 模板显式 `KERNEL_TYPE_AIV_ONLY` |

---

## 二、Tiling 入口路由

```
Tiling4AddRmsNormDynamicQuant()
│
├── IsRegbaseSocVersion? → false (910B)
│     └── AddRmsNormDynamicQuantTilingHelper::DoTiling()
│           ├── DoBlockTiling()      → 分核
│           ├── DoUbTiling()         → 依次尝试 Normal → SingleRow → SliceD
│           └── SetTilingData()      → tilingKey = 1/2/3
│
└── IsRegbaseSocVersion? → true (950)
      ├── isEmptyTensor (N=0)? → EmptyTiling (key=500)
      └── RegbaseTiling::DoOpTiling()
            ├── 分核 (mPerCore/mLastCore)
            ├── SetTilingParams()    → 依次尝试 Perf → Normal → Split
            └── GetTilingKey()       → key = 100 + 10*smooth + 40*beta + type
```

**路由差异**：
- 910B：两步（block tiling + UB tiling），helper 类内部串行
- 950：三步路由（Empty 判断 → 分核 → 分UB），使用 TilingBaseClass 框架（GetShapeAttrsInfo → GetPlatformInfo → DoOpTiling → ...）

---

## 三、分核逻辑对比

两者分核算法**完全相同**，仅变量名不同：

```
// 910B
firstDimPerCore_ = CeilDiv(numFirstDim_, socCoreNums_);
useCore_         = CeilDiv(numFirstDim_, firstDimPerCore_);
firstDimPerCore_ = CeilDiv(numFirstDim_, useCore_);           // 重新均分
firstDimPerCoreTail_ = numFirstDim_ - firstDimPerCore_ * (useCore_ - 1);

// 950
mPerCore_    = CeilDiv(numM, totalCoreNum);
usedCoreNum_ = CeilDiv(numM, mPerCore_);
mLastCore_   = numM - (usedCoreNum_ - 1) * mPerCore_;
```

Kernel 侧也完全对称：

```
// 910B base.h
mCore_ = (blockIdx_ != numCore - 1) ? firstDimPerCore : firstDimPerCoreTail;

// 950 regbase*.h
mCore_ = (blockIdx_ == blockNum_ - 1) ? mLastCore_ : mPerCore_;
```

---

## 四、分 UB 逻辑对比

### 4.1 第一档：Normal(910B) vs Perf(950)

**定位**：两者都是最优路径——多行并行、权重复用、D 维完整放入 UB。

#### Tiling 判定

| 维度 | 910B Normal | 950 Perf |
|------|------------|----------|
| **判定方式** | 算 `ubAvailable / rowCommons`，`rowStep >= 1` 即可 | `CalFullLoadBaseM()` 算最大 `baseM`，要求 `baseM >= 1 && numN <= 16384` |
| **行数上限** | `rowStep <= MAX_ROW_STEP(16)`，硬上限 | `min(fullLoadBaseM, mPerCore)`，无硬上限，受 UB 容量动态计算 |
| **N 维限制** | 无显式限制 | `numN <= 16384` (FULL_LOAD_R_MAX) |
| **退出条件** | 放得下就选 | `fullLoadBaseM >= 1 && N <= 16384` 才选 |

#### UB 空间预算

| 910B Normal | 950 Perf |
|-------------|----------|
| `ubConst = 3~4 × D_aligned × sizeof(T) + 768B`（权重常驻） | `LastUbSize = maxUb - gamma - smooth - beta - 1KB`（先扣除权重） |
| `rowCommons = (2+2+1+1)×4B × D_aligned + 8B` | `multiBaseM = 3×D×dtype + D×4B + 2×D×1B×2 + D×4B + 2×4B + 2×4B + vcadd×4B` |
| `rowStep = ubAvailable / rowCommons` | `fullLoadBaseM = LastUbSize / multiBaseM` |
| 简单除法，不迭代 | 循环校验 `CalUsedSize <= maxUbSize`，逐步递减 `baseM` |

**差异**：950 的计算更精细——先扣除权重再算行可用空间，而且通过循环校验确保不越界。910B 的估算更粗放（常量 768B 预留）。

#### UB Buffer 对比

| Buffer | 910B Normal | 950 Perf |
|--------|------------|----------|
| x1/x2 输入 | `2 × rowStep × D_aligned × 2B`（双行 stride 拷入） | `baseM × D_aligned × sizeof(T)` × 2（多行批量 `DataCopyPad`） |
| x 输出 | `2 × rowStep × D_aligned × 2B`（复用 outRowsQue） | `baseM × D_aligned × sizeof(T)` |
| fp32 中间 | `rowStep × D_aligned × 4B` × 2（xBuf + yBuf） | `baseM × D_aligned × 4B`（xOutTmp） |
| 量化输出 y | 与 x 输出共用 outRowsQue（ReinterpretCast） | `DOUBLE_BUFFER × baseM × D_B8Aligned × sizeof(T_Y)` |
| scale 输出 | `2 × numRowsAligned × 4B`（TBuf） | `DOUBLE_BUFFER × AlignB32(baseM) × 4B`（TQue） |
| reduce 临时 | 无独立 buffer（复用 yBufFp32） | `AlignB32(baseM) × 4B`（xReduceTmp）+ `baseM × vcaddResult × 4B`（xTmp） |
| 权重 | `D_aligned × 2B` × 3~4（TBuf） | `D_aligned × sizeof(T)` × 3~4（TQue） |
| 双缓冲 | 无 | y 和 scale 使用 `BUFFER_NUM=2` 双缓冲 |

**关键差异**：
- 910B 用 `TBuf` 管理 scale，950 用 `TQue`（支持 EnQue/DeQue 流水）
- 950 的 y 和 scale 有独立双缓冲，910B 的 y 与 x 共用 outRowsQue
- 910B 的 x1/x2 用 stride 方式拷入（`DataCopyExStride`），950 用批量多行 `DataCopyPad`

#### Reduce 实现

| 910B Normal | 950 Perf |
|------------|----------|
| `ReduceSumHalfInterval`：手写二分折叠（`findPowerTwo` + 循环 `Add` → `WholeReduceSum`） | `CalculateSquareReduceSum`：MicroAPI 寄存器级，按 N 大小分四档 |
| 每行单独 reduce，循环 `nums` 次 | 同样每行单独 reduce，但用 `__VEC_SCOPE__` 减少指令开销 |
| `1/sqrt(sum * avgFactor + eps)` 直接算 rstd | `ComputeRstdNewtonRaphson`：Newton-Raphson 迭代，硬件级 `Rsqrt` 近似 + 精化 |

**950 的 Reduce 四档策略**（`regbase_perf.h:335-343`）：
- `N <= VL`：单拍 `ReduceSum`
- `VL < N <= 2×VL`：两拍折叠
- `2×VL < N <= 2×VL^2`：二分累加一轮
- `N > 2×VL^2`：二分累加两轮

#### 量化实现

| 910B Normal | 950 Perf |
|------------|----------|
| `Cast(fp32→int32) → SetDeqScale(1.0) → Cast(int32→fp16) → Cast(fp16→int8/int4)` | INT8: `Truncate → Cast(fp32→fp16) → Cast(fp16→int8)`；FP8: 直接 `Cast(fp32→fp8)` |
| 固定 int8/int4 两种 | 支持 int8 / fp8_e4m3 / fp8_e5m2 / hifloat8 四种 |
| 无溢出控制 | `SetOverflowMode<T_Y>(0)` 关闭饱和，算完恢复 |

---

### 4.2 第二档：SingleRow(910B) vs Normal/Regbase(950)

**定位**：D 维完整放入 UB，但只能逐行处理。

#### Tiling 判定

| 维度 | 910B SingleRow | 950 Normal |
|------|---------------|------------|
| **前置条件** | Normal 放不下 | Perf 放不下 |
| **判定方式** | `ubRequired <= ubSize`（固定公式估算 1 行） | `CalUBTotalSize(1, numN) <= maxUbSize`（详细逐项计算） |
| **baseM** | 固定 1 | 公式估算（`UBSize - 固定量 - N相关量) / 行增量`） |
| **行数** | 固定每次 1 行 | 也可多行（`baseM` 可能 > 1），但 scale/rstd 按 `AlignB32(baseM)` 分配 |

**注意**：950 的 Normal 模板名字虽然叫"Normal"，但它实际与 910B 的 SingleRow 对应——都是第二档。950 的 Normal 本身也支持多行（`baseM > 1`），处理方式介于 910B 的 Normal 和 SingleRow 之间。

#### UB Buffer 对比

| Buffer | 910B SingleRow | 950 Normal |
|--------|---------------|------------|
| x1/x2 | `2 × D_aligned × 2B`（1 行） | `baseNReduceAlign × sizeof(T)` × 2（1 行，ReduceAlign 可能 > DtypeAlign） |
| x fp32 | `D_aligned × 4B` × 2（xBuf + yBuf） | `baseNReduceAlign × 4B`（xOutTmp，单 buffer 复用） |
| y 量化输出 | `D_aligned × 2B`（yQue，y1+y2 拼接） | `baseNB8Align × sizeof(T_Y)`（独立） |
| scale | `2 × 128 × 4B`（scalesQue，128 行批量缓存） | `AlignB32(baseM) × 4B`（outQueueScale1） |
| smooth1 | `D_aligned × 2B`（smoothBuf 常驻） | `D_aligned × sizeof(T)`（inQueueSmoothScale1 常驻） |
| gamma | 每行重新拷贝 | 一次性拷入复用 |
| reduce | `ReduceSumHalfInterval`（in-place） | `NormCommon::ReduceSumRstd`（封装好的 reduce + rstd） |

**关键差异**：
- 910B SingleRow 的 scale 按 128 行批量 `DataCopy`，减少 GM 写入频率；950 Normal 逐块输出 scale
- 910B 的 y1/y2 拼在同一个 `yQue` 中（`[0]` 和 `[D_aligned]`），950 的 y1/y2 有独立的 `outQueueY1_/outQueueY2_`
- 910B 每行重新拷贝 gamma，950 gamma 一次拷入多行复用
- 950 的 `ReduceSumRstd` 把 Add(x1,x2) + Reduce + rstd 计算封装在一起

---

### 4.3 第三档：SliceD(910B) vs Split/RegbaseSpiltReduce(950)

**定位**：D 维太大放不下 UB，需要切 D 维 + workspace 暂存。

#### Tiling 判定

| 维度 | 910B SliceD | 950 Split |
|------|------------|-----------|
| **兜底策略** | 始终返回 true | 始终可选中（前面两档都放不下时） |
| **切片大小** | 固定 `8864`（int8）或 `8832`（int4） | 动态计算：从最小对齐单位开始，不断倍增到 UB 允许的最大值 |
| **baseN** | 等于固定切片长度 | `powerSplit`（2 的幂，动态值） |
| **baseM** | 固定 1 | 固定 1 |
| **尾片处理** | `lastDimSliceLenTail = D % sliceLen` | 分三阶段：tailLoop + tailTail + masterLoop（更复杂） |

#### Workspace 分配

| 910B SliceD | 950 Split |
|-------------|-----------|
| `useCore × numLastDim × sizeof(float) × (1或2)` | `3 × usedCoreNum × numN × sizeof(float)` |
| 行数由 smooth/quant 标志决定（1 或 2） | 固定 3 份：xOutTmp + y1Tmp + y2Tmp |

#### Reduce 实现

| 910B SliceD | 950 Split |
|------------|-----------|
| 跨片段手动累加：`localSum += ReduceSquareSumSlice(sliceLen)` | 多级归约：`SubProcessRstd` 使用 level1/2/3 三级 buffer |
| `ReduceSumHalfInterval` 逐片 reduce | `ComputeFormerHandle` 逐片 reduce 后写入 level buffer |
| `1/sqrt(localSum * avgFactor + eps)` | `ComputeMultiLevelRstd` 多级合并 + Newton-Raphson |
| ReduceMax 跨片段手动比较 `tmpMax > localMax` | `SubProcessReduceMax` 逐片 ReduceMax 后合并 |

**950 Split 的 Reduce 三阶段**（`regbase_split_reduce.h:142-184`）：

```
Stage1 (tailLoop): 将尾部片段成对 reduce 到 level1
Stage2 (tailTail): 处理最后的残余片段
Stage3 (masterLoop): 处理主循环部分，直接 reduce 到 level1
最终: level1 → level2 → level3 → ComputeMultiLevelRstd
```

这比 910B 的简单 `localSum +=` 更高效，因为中间结果按 2 的幂组织，减少最终合并的深度。

#### 处理流程对比

| 步骤 | 910B SliceD | 950 Split |
|------|------------|-----------|
| Pass1 | 逐片段 Add + 写 workspace + 累加 localSum | `SubProcessRstd`：逐片段 Add + 写 workspace + 多级归约 → rstd |
| Pass2 | 逐片段读 workspace → ×rstd → ×gamma → ×smooth → 写 workspace + 累积 localMax | `SubProcessReduceMax`：逐片段读 workspace → ×rstd → ×gamma → ×smooth → Abs/ReduceMax + 写 workspace |
| Pass3 | 逐片段读 workspace → ×scale → 量化 → 写 GM | `SubProcessScale + SubProcessY`：算 scale → 逐片段读 workspace → 量化 → 写 GM |

两者流程结构一致，都是三遍扫描（Add+Reduce → Norm+Smooth+Max → Scale+Quant），但 950 的每一步都使用 MicroAPI 寄存器操作。

---

## 五、Empty 模板（950 独有）

910B 没有独立的 Empty 路径。当 N=0 时 910B 可能在更上层被拦截。950 专门实现了 `AddRmsNormDynamicQuantEmptyTiling` + `KernelAddRmsNormDynamicQuantEmpty`：

- **分核**：`numM <= 4096` 单核，否则用满
- **分 UB**：按 `2^k` 分块，只分配 scale 输出 buffer
- **Kernel 行为**：`Duplicate(-inf)` 写 scale，不读输入
- **tilingKey**：固定 500

详见 `add_rms_norm_dynamic_quant_tiling_arch35_analysis.md` 第七章。

---

## 六、TilingData 结构对比

| 字段 | 910B TilingData | 950 RegbaseTilingData | 950 EmptyTilingData |
|------|----------------|----------------------|---------------------|
| 总行数 | `numFirstDim` | `numM` | `numM` |
| 总列数 | `numLastDim` | `numN` | `numN` (=0) |
| 每核行数 | `firstDimPerCore` | `mPerCore` | `mPerCore` |
| 尾核行数 | `firstDimPerCoreTail` | `mLastCore` | `mLastCore` |
| UB 每次行数 | `firstDimPerLoop` | `baseM` | `mPerUB` |
| N 维切片长度 | `lastDimSliceLen` | `baseN` | - |
| N 维切片循环数 | `lastDimLoopNum` | - | - |
| N 维切片尾长 | `lastDimSliceLenTail` | - | - |
| N 维对齐长度 | `numLastDimAligned` | `baseNDtypeAlign` / `baseNReduceAlign` | - |
| Reduce 二分块 | - | `powerSplit` | - |
| Reduce 主循环倍数 | - | `powerLoop` | - |
| epsilon | `epsilon` | `epsilon` | - |
| 平均因子 | `avgFactor` | `avgFactor` | - |
| smooth1 标志 | `smoothNum1` | 编码在 tilingKey 中 | `hasSmoothScale1` |
| smooth2 标志 | `smoothNum2` | 编码在 tilingKey 中 | `hasSmoothScale2` |
| beta 标志 | `betaFlag` | 编码在 tilingKey 中 | - |
| 输出量化标志 | `outQuant1Flag` / `outQuant2Flag` | 编码在 tilingKey 中 | - |
| UB 块循环次数 | - | - | `coreUbBlockCount` / `lastCoreBlockCount` |
| UB 尾块行数 | - | - | `mTailUb` / `mlastCoreTailUb` |

**关键差异**：
- 910B 把 smooth/beta/quant 标志作为独立 tiling 字段传入 kernel
- 950 把这些标志编码在 tilingKey 中，kernel 通过编译期宏 `#define HAS_SMOOTH_SCALE1` 解析，实现**零运行时开销的条件分支**
- 950 额外存 `baseNReduceAlign`（Reduce 对齐可能比 Dtype 对齐更宽，512 vs 32），910B 只有一种对齐

---

## 七、TilingKey 编码对比

| 910B | 950 |
|------|-----|
| key=0: 空跑 | key=199: 空跑 |
| key=1: Normal | key=100~170 (尾数0): Regbase Normal |
| key=2: SingleRow | key=100~170 (尾数2): Regbase Perf |
| key=3: SliceD | key=100~170 (尾数1): RegbaseSpiltReduce |
| - | key=500: Empty |

950 的 key 编码信息密度更高：

```
key = 100 + 10 * ((hasSmooth1 << 1) | hasSmooth2) + (hasBeta ? 40 : 0) + tilingType
      ^^^^    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^   ^^^^^^^^^^
      基址     smooth 组合(0/2/3)                       beta              模板类型
```

kernel 侧通过 `INPUT_KEY = (TILING_KEY % 100) / 10` 解码出 smooth/beta 组合。

---

## 八、Kernel 实现细节对比

### 8.1 向量计算风格

```
910B (AscendC 传统 API):
  Cast(xLocalFp32, x1Local, RoundMode::CAST_NONE, elementCount);
  PipeBarrier<PIPE_V>();
  Add(xLocalFp32, yLocalFp32, xLocalFp32, elementCount);
  PipeBarrier<PIPE_V>();

950 (MicroAPI):
  __VEC_SCOPE__ {
    RegTensor<float> x1, x2, sum;
    MaskReg mask = UpdateMask<float>(count);
    LoadCastRegVF(x1, x1Addr, idx, mask);   // load + cast 合一
    LoadCastRegVF(x2, x2Addr, idx, mask);
    Add(sum, x1, x2, mask);
    DataCopy<float>(dstAddr + offset, sum, mask);
  }
```

950 的 MicroAPI：
- 操作在寄存器级别（`RegTensor`），减少 UB 访问
- Load + Cast 合并为一条指令（`LoadCastRegVF`）
- 无需显式 `PipeBarrier`，用 `LocalMemBar` 精确同步

### 8.2 Scale/Quant 计算

```
910B:
  Abs → ReduceMaxInplace(手动二分) → GetValue → 手动算 scale → Muls → Cast(int32) → SetDeqScale → Cast(fp16) → Cast(int8)

950 (INT8):
  Abs → MicroAPI ReduceMax → Muls(DIV_FACTOR) → Truncate → Cast(fp32→fp16) → Cast(fp16→int8)
950 (FP8):
  Cast(fp32→fp8) 直接转换
```

950 的量化路径更短，特别是 FP8 类型只需一次 Cast。

### 8.3 权重拷贝策略

| 策略 | 910B | 950 |
|------|------|-----|
| Normal/Perf | 权重拷贝一次，多行共享 | 同 |
| SingleRow/Regbase | smooth1 拷贝一次常驻；gamma 每行重新拷贝 | gamma/smooth/beta 全部一次拷入常驻 |
| SliceD/Split | gamma 按片段偏移拷贝 | gamma 按片段偏移拷贝 |

950 的 Normal（对应 910B SingleRow）权重复用更好。

---

## 九、总结

| 维度 | 910B 特点 | 950 特点 |
|------|----------|----------|
| **编程复杂度** | AscendC API，显式管理 buffer 和 barrier | MicroAPI 寄存器级，更底层但更高效 |
| **量化类型** | INT8 + INT4 | INT8 + FP8 × 3，无 INT4 |
| **编译期优化** | 运行时 if/else 判断 smooth/beta 标志 | 编译期宏展开，零开销分支 |
| **Reduce 算法** | 手写二分折叠 + `WholeReduceSum` | MicroAPI 硬件 Reduce + Newton-Raphson rstd |
| **双缓冲流水** | 仅 Normal 有隐式复用 | Perf 模板 y/scale 显式双缓冲 |
| **D 维切片策略** | 固定 ~8864 | 动态 2 的幂倍增 |
| **空张量处理** | 无专门路径 | Empty 模板独立处理 |
| **TilingData** | 字段多，运行时传递标志 | 字段精简，标志编码到 tilingKey |
