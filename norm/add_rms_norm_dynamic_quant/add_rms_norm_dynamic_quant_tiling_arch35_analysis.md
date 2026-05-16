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

---

## 九、950 数值分析：Perf / Normal / Split 模板切换边界

### 9.1 分析条件

| 参数 | 值 |
|------|-----|
| 平台 | Ascend 950 (Regbase/Arch35) |
| totalCoreNum | 64 |
| maxUbSize | 253 KB = **259,072 bytes** |
| 输入 dtype | bfloat16 (dtSize = 2) |
| 输出 dtype | (int8, int8, bfloat16, float32, float32) |
| hasSmoothScale1 | **true** |
| hasSmoothScale2 | **true** |
| hasBeta | **true** |
| quantBufCnt | 2 (smoothScale1 + smoothScale2) |
| hasY2Scale2 | true (smoothScale2 → y2 输出) |

**推导参数**：

| 参数 | 公式 | 值 |
|------|------|-----|
| xDtypeAlignNum | BLOCK_SIZE / dtSize | 16 |
| xReduceAlignNum | 512 / dtSize | 256 |
| vecLength | VRegSize / sizeof(float) | 64 |

---

### 9.2 核心发现：NORMAL 模板永远不会被选中

这是最关键的结论。当 **smoothScale1 + smoothScale2 + beta 全部存在** 时：

| 模板 | x1/x2/xout 使用的对齐方式 | 对齐粒度 | N维有效边界 |
|------|--------------------------|---------|------------|
| **PERF** (`CalUsedSize`) | `baseNDtypeAlign` | **16 字节** | N ≤ **9,888** |
| **NORMAL** (`CalUBTotalSize`) | `baseNReduceAlign` | **256 字节** | N ≤ **9,216** |

**原因**：`CalUBTotalSize`（NORMAL 的 UB 预算函数）对 x1/x2/xout/xoutTmp 四个大 buffer 使用 `baseNReduceAlign`（256 字节对齐），而 `CalUsedSize`（PERF 的 UB 预算函数）对同样的 buffer 使用 `baseNDtypeAlign`（16 字节对齐）。256 字节对齐粒度比 16 字节大 16 倍，每行额外浪费大量空间。

因此：

```
  N:  0 ────────── 9216 ── 9217 ───────────────── 9888 ── 9889 ──────────→
      ├────────────┤───────┤───────────────────────┤───────┤───────────────→
      │  PERF ✓    │NORMAL ✓    PERF ✓            │PERF ✓ │ SPLIT only   │
      │            │NORMAL ✗                       │       │ (no NORMAL!) │
      └────────────┴───────────────────────────────┴───────┴───────────────→
        两个都行            仅 PERF 可用                直接跳 SPLIT
```

**结论**：NORMAL 的有效范围 [1, 9216] 是 PERF 有效范围 [1, 9888] 的**真子集**，所以 NORMAL 永远不会被选中。模板直接从 PERF 跳到 SPLIT。

---

### 9.3 PERF 模板分析：fullLoadBaseM 随 N 增大而缩小

#### CalUsedSize(baseM=1) 公式（全可选输入）

```
CalUsedSize(1, baseNB8Align, baseNB32Align, baseNDtypeAlign, firstVcaddLength)
  = 8 × baseNDtypeAlign + 1024               // gamma + smooth1+2 + ALIGN + beta
  + 10 × baseNDtypeAlign                      // x1/x2/xout + xoutTmp (per row)
  + 2 × baseNB8Align + 4 × baseNB32Align     // y1×double + y1Tmp
  + 128                                       // rstd + Scale1×double
  + 4 × firstVcaddLength                      // xTmp
  + 2 × baseNB8Align + 64                     // y2×double + Scale2×double
  = 18 × A + 4 × B + 4 × C + 1216 + 4 × F

其中 A=baseNDtypeAlign, B=baseNB8Align, C=baseNB32Align, F=firstVcaddLength
当 N 对齐到 lcm(256,32,16,8)=256 时: A=B=C=N, 简化为 26N + 1728 + 4F
```

#### fullLoadBaseM 数值表

| N (numN) | DtypeAlign | B8Align | tmpPower | firstVcadd | fullLoadBaseM | UB(1行) | UB利用率 | ≤253KB? |
|----------|-----------|---------|----------|------------|--------------|---------|---------|---------|
| 256 | 256 | 256 | 128 | 32 | **53** | 8,000 | 3.1% | ✓ |
| 512 | 512 | 512 | 256 | 32 | **27** | 14,656 | 5.7% | ✓ |
| 1,024 | 1,024 | 1,024 | 512 | 32 | **13** | 27,968 | 10.8% | ✓ |
| 2,048 | 2,048 | 2,048 | 1,024 | 32 | **6** | 54,592 | 21.1% | ✓ |
| 4,096 | 4,096 | 4,096 | 2,048 | 32 | **3** | 107,840 | 41.6% | ✓ |
| 6,144 | 6,144 | 6,144 | 4,096 | 64 | **1** | 161,216 | 62.2% | ✓ |
| 7,168 | 7,168 | 7,168 | 4,096 | 64 | **1** | 187,840 | 72.5% | ✓ |
| 8,192 | 8,192 | 8,192 | 4,096 | 64 | **1** | 214,464 | 82.8% | ✓ |
| 9,216 | 9,216 | 9,216 | 8,192 | 128 | **1** | 241,344 | 93.2% | ✓ |
| 9,472 | 9,472 | 9,472 | 8,192 | 128 | **1** | 248,000 | 95.7% | ✓ |
| 9,728 | 9,728 | 9,728 | 8,192 | 128 | **1** | 254,656 | 98.3% | ✓ |
| 9,856 | 9,856 | 9,856 | 8,192 | 128 | **1** | 257,984 | 99.6% | ✓ |
| **9,888** | **9,888** | **9,888** | **8,192** | **128** | **1** | **258,816** | **99.9%** | **✓ 极限** |
| 9,889 | 9,904 | 9,920 | 8,192 | 128 | 0 | 259,264 | 100.1% | ✗ |
| 9,904 | 9,904 | 9,920 | 8,192 | 128 | 0 | 259,296 | 100.1% | ✗ |
| 10,240 | 10,240 | 10,240 | 8,192 | 128 | 0 | 267,968 | 103.4% | ✗ |

**边界分析**：

- N=9,888：`CalUsedSize(1) = 26×9888 + 1728 + 4×128 = 258,816 ≤ 259,072` ✓，仅剩 **256 bytes**
- N=9,889：`baseNDtypeAlign` 从 9,888 跳到 9,904（16 字节对齐），`baseNB8Align` 从 9,888 跳到 9,920（32 字节对齐），超限 **192 bytes**
- 这是一个硬边界，N ∈ [9,889, 9,904] 的 baseNDtypeAlign 全部是 9,904，没有任何 N > 9,888 能让 PERF 通过

#### PERF baseM 详情（以 numM=4,096、mPerCore=64 为例）

| N | fullLoadBaseM | 实际 baseM | UB 实际使用 | UB 利用率 |
|---|--------------|-----------|------------|----------|
| 256 | 53 | 53 | 255,424 | 98.6% |
| 512 | 27 | 27 | 258,176 | 99.7% |
| 1,024 | 13 | 13 | 250,880 | 96.8% |
| 2,048 | 6 | 6 | 239,552 | 92.5% |
| 4,096 | 3 | 3 | 255,552 | 98.6% |
| 6,144 | 1 | 1 | 161,216 | 62.2% |
| 8,192 | 1 | 1 | 214,464 | 82.8% |
| 9,216 | 1 | 1 | 241,344 | 93.2% |
| 9,728 | 1 | 1 | 254,656 | 98.3% |
| 9,856 | 1 | 1 | 257,984 | 99.6% |
| 9,888 | 1 | 1 | 258,816 | 99.9% |

**规律**：
- N ≤ 4,096：fullLoadBaseM > 1，受 mPerCore 限制，UB 利用率高
- N > 6,144：fullLoadBaseM = 1（单行），baseM 由 mPerCore 决定（mPerCore=1 时 baseM=1）
- 越接近边界，UB 利用率越高（97%+ → 99.9%）

---

### 9.4 NORMAL 模板边界验证

#### CalUBTotalSize(1, N) 公式（全可选输入）

```
CalUBTotalSize(1, N, NORMAL) =
    10 × baseNReduceAlign                      // x1/x2/xout + xoutTmp (256字节对齐!)
  + 8 × baseNDtypeAlign                        // gamma + smooth1+2 + beta
  + 2 × baseNB8Align                           // y1 + y2
  + 8 × baseNB32Align                          // y1Tmp + y2Tmp
  + 4 × reduceSumBufLenAlign                   // reduceBuf
  + 96                                         // rstd + scale1 + scale2 (3 × AlignB32(1) × 4)
```

#### 关键 N 值的 NORMAL 检查

| N | baseNReduceAlign | CalUBTotalSize(1,N) | ≤ 259,072? | 差值 |
|---|-----------------|--------------------|-----------|-----|
| 9,216 | 9,216 | 258,432 | ✓ | -640 |
| **9,217** | **9,472** | **261,280** | **✗** | **+2,208** |
| 9,472 | 9,472 | 265,632 | ✗ | +6,560 |
| 9,888 | 9,984 | 278,240 | ✗ | +19,168 |
| 9,889 | 9,984 | 278,496 | ✗ | +19,424 |

**边界跳变分析**：

N=9,217 时，`baseNReduceAlign = CeilAlign(9217, 256) = 9472`（从 9216 跳到 9472）。仅 x1/x2/xout/xoutTmp 四个 buffer 就多占 `10 × (9472 - 9216) = 2,560 bytes`，导致总 UB 超出。

---

### 9.5 为什么 NORMAL 完全被 PERF 覆盖

**定量对比**（N=9,216，对齐良好的情况）：

| 项目 | PERF (`CalUsedSize`) | NORMAL (`CalUBTotalSize`) | 差异 |
|------|---------------------|--------------------------|------|
| x1/x2/xout 对齐 | 16 字节 → A=9,216 | 256 字节 → R=9,216 | N=9,216 时刚好相等 |
| x1/x2/xout 开销 | 6×A = 55,296 | 6×R = 55,296 | 0 |
| xoutTmp 开销 | 4×A = 36,864 | 4×R = 36,864 | 0 |
| gamma+smooth+beta | 8×A = 73,728 | 8×A = 73,728 | 0 |
| y1+y2 (B8) | 4×B = 36,864 | 2×B = 18,432 | PERF 多 18,432 |
| y1Tmp+y2Tmp (B32) | 8×C = 73,728 | 8×C = 73,728 | 0 |
| rstd+scale | 3×8×4 = 96 | 3×8×4 = 96 | 0 |
| xTmp | 128×4 = 512 | 0 | PERF 多 512 |
| double buffer | y1×2, Scale×2 | 无 | PERF 多 ~128 |
| reduceBuf | 无 | 288 | NORMAL 多 288 |
| **合计** | **258,816** | **258,432** | PERF 多 384 |

对齐良好时两者差不多。但**一旦 N 不对齐到 256**，NORMAL 的 baseNReduceAlign 比 PERF 的 baseNDtypeAlign 多浪费大量空间：

```
例：N = 9,217
  PERF: baseNDtypeAlign = CeilAlign(9217, 16) = 9232    (浪费 15)
  NORMAL: baseNReduceAlign = CeilAlign(9217, 256) = 9472 (浪费 255)
  NORMAL 多浪费 10 × (9472 - 9232) = 2,400 bytes → 直接超限
```

**结论**：256 字节对齐使得 NORMAL 在 N > 9,216 的任何值都无法工作，而 PERF 用 16 字节对齐能撑到 N = 9,888。

---

### 9.6 SPLIT 模板参数

#### powerSplit 确定

从 `xReduceAlignNum = 256` 开始倍增，直到 `CalUBTotalSize(1, nextN, SPLIT) > maxUbSize`：

| baseN（尝试值） | CalUBTotalSize(1, N, SPLIT) | ≤ 253KB? |
|----------------|---------------------------|----------|
| 256 | 10,624 | ✓ |
| 512 | 17,776 | ✓ |
| 1,024 | 32,128 | ✓ |
| 2,048 | 60,832 | ✓ |
| 4,096 | 118,240 | ✓ |
| 8,192 | 233,056 | ✓ |
| **16,384** | **462,688** | **✗** |

**powerSplit = 8,192**（每段 D 维切片大小）

#### SPLIT 额外开销（相对于 PERF/NORMAL）

```
workspace = 3 × usedCoreNum × numN × sizeof(float) bytes
          = 12 × usedCoreNum × numN bytes

例：numM=64, numN=16384, usedCoreNum=64
  workspace = 3 × 64 × 16384 × 4 = 12,582,912 bytes ≈ 12MB
```

#### powerLoop 确定（控制 reduce 循环倍数）

```
while (tmpLoop × 2 × powerSplit ≤ numN)
    tmpLoop *= 2;
```

| numN | powerSplit | powerLoop | 实际切分 |
|------|-----------|-----------|---------|
| 9,889 | 8,192 | 1 | 2 轮 (8192 + 1697) |
| 10,000 | 8,192 | 1 | 2 轮 (8192 + 1808) |
| 16,384 | 8,192 | 2 | 2 轮 (8192 × 2) |
| 32,768 | 8,192 | 4 | 4 轮 (8192 × 4) |
| 65,536 | 8,192 | 8 | 8 轮 (8192 × 8) |
| 131,072 | 8,192 | 16 | 16 轮 (8192 × 16) |

---

### 9.7 分核（Block Tiling）数值表

```cpp
mPerCore   = CeilDiv(numM, 64)
usedCoreNum = CeilDiv(numM, mPerCore)
mLastCore  = numM - (usedCoreNum - 1) × mPerCore
```

| numM | mPerCore | usedCoreNum | mLastCore | 说明 |
|------|----------|-------------|-----------|------|
| 1 | 1 | 1 | 1 | 只用 1 核 |
| 32 | 1 | 32 | 1 | 用 32 核 |
| 64 | 1 | 64 | 1 | 用满 64 核，每核 1 行 |
| 65 | 2 | 33 | 1 | 最后一核 1 行 |
| 128 | 2 | 64 | 2 | 用满 64 核，每核 2 行 |
| 256 | 4 | 64 | 4 | |
| 512 | 8 | 64 | 8 | |
| 1,024 | 16 | 64 | 16 | |
| 4,096 | 64 | 64 | 64 | |
| 10,000 | 157 | 64 | 52 | |

---

### 9.8 典型 Shape 的完整 Tiling 结果

#### (M, N) 按对角线枚举

模板**仅取决于 N**，与 M 无关。M 只影响分核和 baseM（受 mPerCore 上限约束）。

| (M, N) | 模板 | baseM | baseN | powerSplit | powerLoop | useCore | mPerCore | mLast |
|--------|------|-------|-------|-----------|-----------|---------|----------|-------|
| (1, 1) | PERF | 1 | 1 | 8 | 1 | 1 | 1 | 1 |
| (1, 2) | PERF | 1 | 2 | 8 | 1 | 1 | 1 | 1 |
| (2, 1) | PERF | 1 | 1 | 8 | 1 | 2 | 1 | 1 |
| (1, 16) | PERF | 1 | 16 | 8 | 1 | 1 | 1 | 1 |
| (16, 16) | PERF | 1 | 16 | 8 | 1 | 16 | 1 | 1 |
| (64, 1,024) | PERF | min(13,1)=1 | 1,024 | 512 | 1 | 64 | 1 | 1 |
| (1,024, 1,024) | PERF | min(13,16)=13 | 1,024 | 512 | 1 | 64 | 16 | 16 |
| (4,096, 4,096) | PERF | min(3,64)=3 | 4,096 | 2,048 | 1 | 64 | 64 | 64 |
| (4,096, 8,192) | PERF | min(1,64)=1 | 8,192 | 4,096 | 1 | 64 | 64 | 64 |
| (4,096, 9,888) | PERF | min(1,64)=1 | 9,888 | 8,192 | 1 | 64 | 64 | 64 |
| **(1, 9,889)** | **SPLIT** | 1 | 8,192 | 8,192 | 1 | 1 | 1 | 1 |
| (64, 9,889) | SPLIT | 1 | 8,192 | 8,192 | 1 | 64 | 1 | 1 |
| (128, 9,889) | SPLIT | 1 | 8,192 | 8,192 | 1 | 64 | 2 | 2 |
| (4,096, 9,889) | SPLIT | 1 | 8,192 | 8,192 | 1 | 64 | 64 | 64 |
| (64, 10,000) | SPLIT | 1 | 8,192 | 8,192 | 1 | 64 | 1 | 1 |
| (64, 16,384) | SPLIT | 1 | 8,192 | 8,192 | 2 | 64 | 1 | 1 |
| (64, 32,768) | SPLIT | 1 | 8,192 | 8,192 | 4 | 64 | 1 | 1 |
| (64, 65,536) | SPLIT | 1 | 8,192 | 8,192 | 8 | 64 | 1 | 1 |

---

### 9.9 不同可选输入组合下的模板边界

以上分析基于 smoothScale1 + smoothScale2 + beta **全部存在**。不同组合的边界不同：

| 可选输入组合 | quantBufCnt | hasY2Scale2 | hasBeta | PERF→SPLIT N边界 | NORMAL N边界 | NORMAL是否可用 |
|-------------|-------------|-------------|---------|-----------------|-------------|--------------|
| 无 smooth, 无 beta | 0 | false | false | ~14,336 | ~15,296 | **有窄窗口** |
| 仅 smoothScale1 | 1 | false | false | ~12,500 | ~13,800 | **有窄窗口** |
| smooth1 + smooth2 | 2 | true | false | ~10,500 | ~11,200 | **有窄窗口** |
| smooth1 + smooth2 + beta | 2 | true | true | **~9,889** | **~9,217** | **永远不选** |

**关键阈值**：当 `quantBufCnt + hasBeta` 的组合使得 `CalUBTotalSize` 的 `baseNReduceAlign` 浪费超过 PERF 和 NORMAL 的间距时，NORMAL 就不再被使用。在所有可选输入都存在的情况下，这个条件被触发。

---

### 9.10 模板切换总结

```
950 平台，253KB UB，全可选输入 (smooth1+2, beta)，bfloat16 条件下：

  N ∈ [1, 9888]     →  PERF（全载模板）
                       baseM: 53(N=256) → 1(N≥6144)
                       UB 利用率: 3.1% → 99.9%

  N ∈ [9889, +∞)    →  SPLIT（切D模板）
                       baseN = powerSplit = 8192
                       powerLoop: 1 → 2 → 4 → 8 ... (随 N 倍增)
                       workspace = 3 × usedCoreNum × N × 4 bytes

  NORMAL 模板：      永远不会被选中
                       (PERF 覆盖范围 > NORMAL 覆盖范围)

  PERF → SPLIT 切换点：N = 9889
  切换原因：baseNDtypeAlign 从 9888 跳到 9904 (16字节对齐)
            CalUsedSize(1) = 259,264 > 259,072 (超限 192 bytes)
```
