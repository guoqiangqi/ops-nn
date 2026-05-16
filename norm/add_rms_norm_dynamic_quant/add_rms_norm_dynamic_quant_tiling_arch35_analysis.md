# AddRmsNormDynamicQuant Arch35 (Regbase/Ascend950) Tiling 分析

## 一、整体流程

```
Tiling4AddRmsNormDynamicQuant (入口)
  └── IsRegbaseSocVersion? → true
        ├── isEmptyTensor (gamma维度=0)? → AddRmsNormDynamicQuantEmptyTiling (tilingKey=500)
        └── AddRmsNormDynamicQuantRegbaseTiling::DoTiling()
              ├── GetShapeAttrsInfo() → 校验形状/dtype，解析 [M, N]
              ├── GetPlatformInfo()   → 获取 totalCoreNum、maxUbSize
              ├── DoOpTiling()        → 分核 + 分UB（三档模板选择）
              │     ├── CalBlockTiling()   → 按 M 维分核
              │     ├── SetTilingParams()  → 分UB（Perf → Normal → Split）
              │     └── SetTilingData()    → 写入 tiling data
              ├── GetWorkspaceSize()  → 仅 Split 模式需要 workspace
              ├── PostTiling()        → SetBlockDim + workspace 设置
              └── GetTilingKey()      → 编码 tilingKey
```

形状同样抽象为 `[M=numM, N=numN]`，M 是外层维度乘积，N 是 gamma 维度乘积。

---

## 二、分核逻辑（DoOpTiling 中的 Block Tiling）

代码位置：`add_rms_norm_dynamic_quant_tiling_arch35.cpp:512-514`

```cpp
mPerCore_    = CeilDiv(numM, totalCoreNum);
usedCoreNum_ = CeilDiv(numM, mPerCore_);
mLastCore_   = numM - (usedCoreNum_ - 1) * mPerCore_;
```

与 910B 路径逻辑完全相同：

| 参数 | 含义 |
|------|------|
| `mPerCore` | 前 N-1 个核各处理的行数 |
| `usedCoreNum` | 实际使用的核数（可能 < totalCoreNum） |
| `mLastCore` | 最后一个核处理的行数（尾核） |

### Kernel 侧对应

三个模板均在各自的 `CalBlockTail()` 中处理：

```cpp
mCore_ = (blockIdx_ == blockNum_ - 1) ? mLastCore_ : mPerCore_;
```

GM 偏移量：
```cpp
gmOffset = blockIdx_ * mPerCore_ * numN_;     // 数据偏移
scalesGmOffset = blockIdx_ * mPerCore_;        // scale 偏移
```

---

## 三、分 UB 逻辑（SetTilingParams）

三种模板按优先级选择，与 910B 的区别是**三档命名和含义完全不同**：

```
SetTilingParams() {
    1. Perf (TILING_TYPE_PERF = 2)   → 优先：全载多行，使用 MicroAPI 二分累加
    2. Normal (TILING_TYPE_NORMAL = 0) → 次选：逐行处理 N 完整，不切 D 维
    3. Split (TILING_TYPE_SPILT = 1)   → 兜底：切 D 维 + workspace
}
```

### 3.1 Perf 模板（tilingType=2）

**选择条件**（`SetTilingParams:446-453`）：

```cpp
int64_t fullLoadBaseM = CalFullLoadBaseM(numN, tmpPower);
if (fullLoadBaseM >= 1 && numN <= FULL_LOAD_R_MAX) {  // FULL_LOAD_R_MAX = 16384
    baseN = numN;     // N 维完整放入 UB
    baseM = min(fullLoadBaseM, mPerCore);
    tilingType = TILING_TYPE_PERF;
}
```

**`CalFullLoadBaseM` 计算过程**（`arch35.cpp:373-411`）：

```
1. 先算 powerSplit = 2^floor(log2(baseNDtypeAlign - 1))  // 二分累加初始块大小
2. 计算 firstVcaddLength = 对齐后的中间 buffer 长度
3. 算 LastUbSize = maxUbSize - gamma - smoothScale1 - smoothScale2 - beta - 1KB预留
4. 算 multiBaseM = 每行需要消耗的 UB 空间：
     = 3 * baseNDtypeAlign * dtypeSize    // x1/x2/xout
     + baseNDtypeAlign * 4B               // xoutTmp(fp32)
     + 2 * baseNB8Align * 1B              // y1 (double buffer)
     + baseNB32Align * 4B                 // y1Tmp
     + 2 * 4B                             // rstd + xReduceTmp
     + 2 * 4B                             // Scale1 (double buffer)
     + firstVcaddLength * 4B              // xTmp
     + (optional: y2 + Scale2 double buffer)
5. fullLoadBaseM = LastUbSize / multiBaseM
6. 循环校验直到 CalUsedSize <= maxUbSize
```

**Perf 模板的 UB 布局**（`regbase_perf.h:90-121`）：

| Buffer | 大小 | 说明 |
|--------|------|------|
| `inQueueX1_` | `baseM × baseNDtypeAlign × sizeof(T_X)` | x1 多行批量输入 |
| `inQueueX2_` | `baseM × baseNDtypeAlign × sizeof(T_X)` | x2 多行批量输入 |
| `outQueueX_` | `baseM × baseNDtypeAlign × sizeof(T_X)` | x1+x2 输出 |
| `xOutTmpBuf_` | `baseM × baseNDtypeAlign × 4B` | x1+x2 的 fp32 中间结果 |
| `outQueueY1_` | `DOUBLE_BUFFER × baseM × baseNB8Align × sizeof(T_Y)` | y1 双缓冲输出 |
| `outQueueScale1_` | `DOUBLE_BUFFER × AlignB32(baseM) × 4B` | scale1 双缓冲 |
| `rstdBuf_` | `AlignB32(baseM) × 4B` | rstd 结果 |
| `xReduceTmpBuf_` | `AlignB32(baseM) × 4B` | reduce 中间结果 |
| `xTmpBuf_` | `baseM × firstVcaddResult × 4B` | 二分累加临时空间 |
| `y1TmpBuf_` | `baseM × baseNB32Align × 4B` | y1 量化前的 fp32 缓存 |
| `inQueueGamma_` | `baseNDtypeAlign × sizeof(T_X)` | gamma |
| `inQueueSmoothScale1/2_` | `numN_aligned × sizeof(T_X)` | smooth (可选) |
| `inQueueBeta_` | `baseNDtypeAlign × sizeof(T_X)` | beta (可选) |

**关键特点**：
- 一次拷入 `baseM` 行 x1/x2，使用 MicroAPI 的 `__VEC_SCOPE__` 进行向量运算
- 二分累加（Binary Add）计算 `ReduceSquareSum`，根据 N 大小选择不同的 reduce 策略：
  - `N <= VL`：直接单寄存器 ReduceSum
  - `VL < N <= 2*VL`：两拍折叠
  - `2*VL < N <= 2*VL^2`：二分累加一轮
  - `N > 2*VL^2`：二分累加两轮
- Newton-Raphson 迭代计算 rstd（`ComputeRstdNewtonRaphson`），比 910B 的 `1/sqrt()` 更高效
- y1/y2 和 scale 使用双缓冲（`DOUBLE_BUFFER=2`），实现计算和拷出的流水

### 3.2 Normal 模板（tilingType=0）

**选择条件**（`SetTilingParams:456-478`）：

```cpp
tmpUBSize = CalUBTotalSize(1, numN);  // 1 行 + 完整 N
if (tmpUBSize <= maxUbSize) {
    baseN = numN;
    // 估算可放的行数（公式推导见代码注释）
    baseM = (maxUbSize - rstdRemainUBSize - justNUBSize) /
            (tmpUBSize - rstdRemainUBSize - justNUBSize + rstdCount * sizeof(float));
    tilingType = TILING_TYPE_NORMAL;
}
```

**`CalUBTotalSize(1, N)` UB 预算**（`arch35.cpp:327-371`）：

```
totalSize =
    3 * baseNReduceAlign * dtypeSize       // x1/x2/xout (ReduceAlign >= DtypeAlign)
  + 1 * baseNReduceAlign * 4B              // xoutTmp
  + 1 * reduceSumBufAlign * 4B             // reduceBuf
  + 1 * baseNDtypeAlign * dtypeSize        // gamma
  + quantBufCnt * baseNDtypeAlign * dtypeSize  // smooth1/2
  + 1 * baseNB8Align * sizeof(int8_t)      // y1
  + 1 * baseNB32Align * 4B                 // y1Tmp
  + (optional: beta, y2, y2Tmp)
  + NORMAL模式额外:
      2 * AlignB32(baseM) * 4B             // rstd/scale1
      + (optional: scale2)
```

**Normal 模板的 UB 布局**（`regbase.h:93-123`）：

| Buffer | 大小 | 说明 |
|--------|------|------|
| `inQueueX1_` | `baseNReduceAlign × sizeof(T_X)` | x1 单行 |
| `inQueueX2_` | `baseNReduceAlign × sizeof(T_X)` | x2 单行 |
| `outQueueX_` | `baseNReduceAlign × sizeof(T_X)` | x1+x2 输出 |
| `inQueueGamma_` | `baseNDtypeAlign × sizeof(T_X)` | gamma |
| `outQueueY1_` | `baseNB8Align × sizeof(T_Y)` | y1 |
| `outQueueScale1_` | `AlignB32(baseM) × 4B` | scale1 (多行共享 buffer) |
| `xOutTmpBuf_` | `baseNReduceAlign × 4B` | fp32 中间 |
| `y1TmpBuf_` | `baseNB32Align × 4B` | y1 fp32 缓存 |
| `rstdBuf_` | `AlignB32(baseM) × 4B` | rstd |
| `reduceSumBuf_` | `reduceSumBufAlign × 4B` | reduce 中间 |

**关键特点**：
- 逐行处理，每次 CopyIn 1 行 x1/x2
- 权重 gamma/smooth/beta 一次性拷入 UB，多行复用
- scale/rstd buffer 按 `AlignB32(baseM)` 分配，多行共用
- Reduce 使用 `NormCommon::ReduceSumRstd`，内含 ReduceSum + rstd 计算
- **不需要 workspace**

### 3.3 Split 模板（tilingType=1）

**选择条件**（`SetTilingParams:480-497`）：

```cpp
tmpUBSize = CalUBTotalSize(1, xReduceAlignNum, TILING_TYPE_SPILT);  // 1 行 + 最小 N 片段
if (tmpUBSize <= maxUbSize) {
    // 不断倍增找最大 baseN
    while (CalUBTotalSize(1, tmpPowerCutN * 2, SPILT) <= maxUbSize) {
        tmpPowerCutN *= 2;
    }
    powerSplit = tmpPowerCutN;   // 每片的 N 维大小
    // 算 powerLoop（主循环倍数）
    while (tmpLoop * 2 * powerSplit <= numN) { tmpLoop *= 2; }
    baseM = 1;
    baseN = powerSplit;
    tilingType = TILING_TYPE_SPILT;
}
```

**workspace 分配**（`arch35.cpp:574-576`）：

```cpp
workspaceSize = 3 * usedCoreNum * numN * sizeof(float);
//   ^^^^^ 3份: xOutTmp + y1Tmp + y2Tmp
```

**Split 模板的 UB 布局**（`regbase_split_reduce.h:109-139`）：

| Buffer | 大小 | 说明 |
|--------|------|------|
| `inQueueX1_` | `baseNReduceAlign × sizeof(T_X)` | x1 片段 |
| `inQueueX2_` | `baseNReduceAlign × sizeof(T_X)` | x2 片段 |
| `outQueueX_` | `baseNReduceAlign × sizeof(T_X)` | x1+x2 片段输出 |
| `xOutTmpBuf_` | `baseNReduceAlign × 4B` | fp32 片段 |
| `y1TmpBuf_` | `baseNB32Align × 4B` | y1 fp32 缓存 |
| `rstdBuf_` | `B32_BLOCK_NUM × 4B` | rstd（仅 1 元素） |
| `outQueueScale1_` | `B32_BLOCK_NUM × 4B` | scale1（仅 1 元素） |
| `level1/2/3Buf_` | `ONCE_VECTOR_SIZE × 4B` × 3 | 多级 reduce 缓存 |
| `tempBuf_` | `V_LENGTH × 4B` | reduce 临时 |

**关键特点**：
- D 维被切成 `baseN`（`= powerSplit`）大小的片段，每行需要多轮
- 需要 workspace 中间暂存：xOutTmp(fp32)、y1Tmp(rmsOut×smooth)、y2Tmp
- Reduce 采用**多级归约**：level1 → level2 → level3，实现跨片段的 ReduceSum
- 处理流程最复杂，分为三个 Pass：

```
对每一行:
  Pass1: SubProcessRstd
    逐片段 Add(x1,x2) → 写 GM(x) + workspace(xOutTmp)
    同时多级归约累加 ReduceSquareSum → 算 rstd
  Pass2: SubProcessReduceMax
    逐片段从 workspace 读 xOutTmp → ×rstd → ×gamma → ×smooth → Abs → ReduceMax
    结果写 workspace(y1Tmp/y2Tmp)
  Pass3: SubProcessScale + SubProcessY
    算最终 scale = quantFactor / max
    逐片段从 workspace 读 yTmp → ×scale → 量化 → 写 GM(y1/y2)
```

---

## 四、三种模板差异对比

| 维度 | Perf (type=2) | Normal (type=0) | Split (type=1) |
|------|--------------|-----------------|----------------|
| **Kernel 类** | `RegbasePerf` | `Regbase` | `RegbaseSpiltReduce` |
| **baseN** | `numN`（完整） | `numN`（完整） | `powerSplit`（片段，2的幂） |
| **baseM** | 多行（最大可达 mPerCore） | 多行（公式估算） | 1 行 |
| **N 维处理** | 一次性完整 | 一次性完整 | 分片多次 |
| **Reduce 方式** | MicroAPI 二分累加 + Newton-Raphson | ReduceSumRstd 封装 | 多级归约(level1/2/3) |
| **输出量化** | MicroAPI `__VEC_SCOPE__` 流水 | MicroAPI `__VEC_SCOPE__` | MicroAPI `__VEC_SCOPE__` |
| **双缓冲** | y/scale 双缓冲流水 | 无 | 无 |
| **需 workspace** | 否 | 否 | 是（3 × cores × N × 4B） |
| **性能** | 最优（多行 + 双缓冲 + N-R） | 次优 | 最差（多次 GM 读写） |
| **N 维限制** | `numN <= 16384` | 无硬限制（UB 放得下即可） | 无硬限制 |

**选择优先级**：Perf → Normal → Split

---

## 五、TilingKey 编码规则

代码位置：`add_rms_norm_dynamic_quant_tiling_arch35.cpp:595-609`

```
tilingKey = 100                        // TILING_OFFSET_REGBASE
          + 10 * smoothScale编码         // TILING_OFFSET_HAS_QUANT
          + (hasBeta ? 40 : 0)          // TILING_HAS_BETA
          + tilingType                  // 0=Normal, 1=Split, 2=Perf

smoothScale编码 = (hasSmoothScale1 << 1) | hasSmoothScale2
                = 0: 无 smooth
                = 2: 只有 smoothScale1
                = 3: 同时有 smoothScale1 和 smoothScale2
```

**完整 TilingKey 映射**：

| Key | smooth1 | smooth2 | beta | 模板 |
|-----|---------|---------|------|------|
| 100 | x | x | x | Regbase Normal |
| 120 | y | x | x | Regbase Normal |
| 130 | x | y | x | Regbase Normal |
| 140 | y | x | y | Regbase Normal |
| 160 | y | y | x | Regbase Normal |
| 170 | y | y | y | Regbase Normal |
| 101 | x | x | x | RegbaseSpiltReduce |
| 121 | y | x | x | RegbaseSpiltReduce |
| ... | ... | ... | ... | ... |
| 102 | x | x | x | RegbasePerf |
| 122 | y | x | x | RegbasePerf |
| ... | ... | ... | ... | ... |
| 199 | - | - | - | 空跑（不需要执行） |
| 500 | - | - | - | Empty 空张量 |

**注意**：`smooth2` 存在时 `smooth1` 必须存在（有校验），所以 key=130/131/132 实际上不会出现。

---

## 六、与 910B 路径的核心差异

| 维度 | 910B (ascend910b) | 950 (arch35/regbase) |
|------|-------------------|----------------------|
| **编程模型** | AscendC 传统 API | AscendC + MicroAPI (`__VEC_SCOPE__`) |
| **Reduce** | `ReduceSumHalfInterval`（固定算法） | 二分累加 / Newton-Raphson / 多级归约 |
| **量化类型** | INT8, INT4 | INT8, FP8(E4M3/E5M2), HiFloat8 |
| **UB 切分** | 三级：Normal/SingleRow/SliceD | 三级：Perf/Normal/Split |
| **多行流水** | Normal 模板支持最多 16 行 | Perf 模板支持更多行 + 双缓冲 |
| **Scale 输出** | 逐块/128行批量/逐行 | 逐块（Normal/Perf）/ 逐行（Split） |
| **workspace** | 仅 SliceD 需要 | 仅 Split 需要 |
| **权重复用** | Normal: 全部复用；SingleRow: 部分 | Normal/Perf: 全部复用；Split: 逐片段拷贝 |

---

## 七、Empty 模板（tilingKey=500）— 空张量场景

当 gamma 的维度值为 0 时（即 N=0），走 Empty 路径。此时实际数据量为 0，无需做任何计算，只需按 shape 要求输出 scale（填充为 `-inf`）。

### 7.1 触发条件

```cpp
// add_rms_norm_dynamic_quant_tiling.cpp:455-458
auto colStorageShape = optiling::EnsureNotScalar(colShape->GetStorageShape());
uint32_t col_val = colStorageShape.GetDim(0);
bool isEmptyTensor = (col_val == 0);

if (IsRegbaseSocVersion(context)) {
    if (isEmptyTensor) {
        AddRmsNormDynamicQuantEmptyTiling emptyTiling(context);
        return emptyTiling.DoTiling();
    }
    // ... 走 Regbase/Perf/Split
}
```

### 7.2 分核逻辑（CalcUsedCoreNum）

代码位置：`add_rms_norm_dynamic_quant_tiling_empty.cpp:315-334`

```cpp
if (numM <= PER_CORE_MAX_SIZE) {   // PER_CORE_MAX_SIZE = 4096
    usedCoreNum_ = 1;
    mPerCore_ = numM_;
    mLastCore_ = numM_;
} else {
    usedCoreNum_ = aivCoreNum_;           // 用满全部核
    mPerCore_ = CeilDiv(numM_, usedCoreNum_);
    mLastCore_ = numM_ - mPerCore_ * (usedCoreNum_ - 1);
    CalcTilingData();                     // 分 UB
}
```

**与 Regbase 主路径的区别**：
- `numM <= 4096` 时只用 1 个核（因为空张量无实际计算，开销主要在 scale 输出）
- `numM > 4096` 时用满全部核

### 7.3 分 UB 逻辑（CalcTilingData）

代码位置：`add_rms_norm_dynamic_quant_tiling_empty.cpp:292-313`

```cpp
if (ubSize >= BUFFER_NUM * mPerCore * sizeof(float)) {
    // UB 能放下所有行的 scale，不需要分 UB
    coreUbBlockCount_ = 0;
    mTailUb_ = mPerCore_;
    lastCoreBlockCount_ = 0;
    mlastCoreTailUb_ = mLastCore_;
} else {
    // UB 放不下，按 2 的幂次分块
    maxRowsNum_ = ubSize / (BUFFER_NUM * sizeof(float));
    mPerUB_ = 2 ^ NearestLowerPowerOfTwo(maxRowsNum_);  // 取最近的 2^k
    coreUbBlockCount_ = CeilDiv(mPerCore_, mPerUB_) - 1; // 满块循环次数
    mTailUb_ = mPerCore_ - mPerUB_ * coreUbBlockCount_;  // 尾块大小
    // 尾核同理...
    lastCoreBlockCount_ = CeilDiv(mLastCore_, mPerUB_) - 1;
    mlastCoreTailUb_ = mLastCore_ - mPerUB_ * lastCoreBlockCount_;
}
```

**核心逻辑**：每行 scale 仅占 1 个 float（4B），双缓冲需要 `2 × mPerCore × 4B`。如果 UB 放得下则一次性处理；否则按 2 的幂次分块。

### 7.4 TilingData 字段

```
AddRmsNormDynamicQuantEmptyTilingData:
  numM              // 总行数
  hasSmoothScale1   // smooth1 是否存在（决定是否输出 scale2）
  hasSmoothScale2   // smooth2 是否存在
  usedCoreNum       // 使用核数
  mPerCore          // 每核行数
  mLastCore         // 尾核行数
  ubSize            // UB 大小
  mPerUB            // 每次 UB 处理的行数（2的幂）
  coreUbBlockCount  // 非尾核的满 UB 块循环次数
  lastCoreBlockCount// 尾核的满 UB 块循环次数
  mTailUb           // 非尾核的尾块行数
  mlastCoreTailUb   // 尾核的尾块行数
```

### 7.5 Kernel 侧处理

代码位置：`op_kernel/arch35/add_rms_norm_dynamic_quant_empty.h`

```cpp
Process() {
    for (curLoop = 0; curLoop < loopCount_; curLoop++) {
        outputOffset = curLoop * mPerUB_ + scalesGmOffset;
        CalcScale(outputOffset, mPerUB_);     // Duplicate(-inf) → CopyOutScale
    }
    CalcScale(outputOffset, tailUb_);         // 处理尾块
}

CalcScale(gmOffset, realM) {
    // 将 scale buffer 填充为 -infinity 并写出到 GM
    Duplicate(scale1Local, -infinity, realM);
    CopyOutScale(scale1Gm_, outQueueScale1_, gmOffset, realM);
    if (hasScale2Out_) {
        CopyOutScale(scale2Gm_, outQueueScale2_, gmOffset, realM);
    }
}
```

**特点**：
- 只输出 scale（填 `-inf`），不读任何输入、不做计算
- workspace = 16MB（最小值），不实际使用
- UB 中仅分配 scale 输出队列，双缓冲用于流水写出
- Kernel 入口中用 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 跳过 Cube 核调度

### 7.6 与 Regbase 主路径的关系

Empty 是独立于 Perf/Normal/Split 之外的第四条路径，在 tiling 入口处最先判断：

```
IsRegbaseSocVersion?
  ├── isEmptyTensor? → Empty (key=500)
  └── Regbase::DoTiling() → Perf / Normal / Split (key=100~199)
```

它不属于三档模板的任何一档，而是处理退化场景（N=0）的特殊分支。

---

## 八、文件索引

| 文件路径 | 说明 |
|---------|------|
| `op_host/add_rms_norm_dynamic_quant_tiling_arch35.cpp` | Regbase Tiling 主逻辑 |
| `op_host/add_rms_norm_dynamic_quant_tiling.h` | TilingData 结构体 + 类声明 |
| `op_kernel/add_rms_norm_dynamic_quant_apt.cpp` | Kernel 入口，`__CCE_AICORE__==310` 分发到三个 regbase 模板 |
| `op_kernel/arch35/add_rms_norm_dynamic_quant_regbase.h` | Normal 模板：逐行处理完整 N |
| `op_kernel/arch35/add_rms_norm_dynamic_quant_regbase_perf.h` | Perf 模板：多行批量 + 二分累加 + 双缓冲 |
| `op_kernel/arch35/add_rms_norm_dynamic_quant_regbase_split_reduce.h` | Split 模板：切 D 维 + 多级归约 + workspace |
| `op_kernel/arch35/add_rms_norm_dynamic_quant_regbase_common.h` | 公共函数（ComputeYScale、ComputeReduceMax、量化转换） |
| `op_host/add_rms_norm_dynamic_quant_tiling_empty.cpp` | Empty Tiling 逻辑（N=0 空张量场景） |
| `op_kernel/arch35/add_rms_norm_dynamic_quant_empty.h` | Empty Kernel：仅输出 scale（填充 -inf） |
