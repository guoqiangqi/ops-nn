# 算子 int32/uint32 溢出风险检视报告

> **检视范围**: `math/add_lora`、`math/stft`、`math/transform_bias_rescale_qkv`
> **检视日期**: 2026-05-30
> **检视依据**: code-review-int32-uint32 技能规范

---

## 一、算子功能概述

### 1. AddLora

LoRA（Low-Rank Adaptation）增量算子。根据 `indices` 索引将输入 `x` 分组，分别与对应的 `weightA`、`weightB` 做矩阵乘，结果缩放后累加到 `y` 上输出。

- **公式**: `out = y[:, yOffset:yOffset+H2] + (x_i · weightA[i] · weightB[i]) × scale`
- **关键 shape**: `y[B, H3]`, `x[B, H1]`, `weightB[W, L, H2, R]`, `weightA[W, L, R, H1]`, `indices[B]`
- **Tiling 侧上限**: `MAX_BATCH_SIZE=65536`, `MAX_HIDDEN_SIZE=131072`, `MAX_RANK_SIZE=128`, `MAX_WEIGHT_NUM=32`, `MAX_LAYER_NUM=32`

### 2. STFT

短时傅里叶变换（Short-Time Fourier Transform）。在滑动窗口内对输入信号做 FFT。

- **公式**: `X[w,m] = Σ window[k] · self[m·hopLength+k] · exp(-j·2πwk/nFft)`
- **两条路径**:
  - **Performance**（tiling key 0，固定 nfft=400/hop=160）
  - **Generalized**（tiling key 1/2/3，通用参数）
- **关键 shape**: `x[L]` 或 `[B, L]`，`window[winLength]`，输出 `[N, T]` 或 `[B, N, T]`

### 3. TransformBiasRescaleQkv

多头注意力 QKV 偏置加和缩放算子。

- **公式**: `q_o = (q_i + q_bias) / √dim_per_head`，`k_o = k_i + k_bias`，`v_o = v_i + v_bias`
- **关键 shape**: `qkv[B, T, 3·numHeads·dimPerHead]`，`qkvBias[3·numHeads·dimPerHead]`
- **Kernel 侧统一使用 `int64_t` 做偏移计算**

---

## 二、溢出风险清单

### 🔴 R1: AddLora — `GlobalTensorInit` 中 SetGlobalBuffer 元素数量 uint32 乘法溢出

**文件**: [`add_lora_base.h`](add_lora/op_kernel/add_lora_base.h) 第 202-205 行

```cpp
yGm_.SetGlobalBuffer((__gm__ half*)y, batch * y_column);                              // L202
xGm_.SetGlobalBuffer((__gm__ half*)x, batch * H1);                                    // L203
waGm_.SetGlobalBuffer((__gm__ half*)weightA, wBatch * layer * R * H1);                // L204
wbGm_.SetGlobalBuffer((__gm__ half*)weightB, wBatch * layer * R * H2);                // L205
```

**Tiling 侧校验**: ✅ 有显式上限。[`add_lora_tiling.cpp`](add_lora/op_host/add_lora_tiling.cpp) 第 290-309 行校验 `H1_ ≤ 131072`, `H2_ ≤ 131072`, `H3_ ≤ 131072`。但 **未校验 `batch * H1` 等乘积**。

**触发举例**: FP16 输入，64GB 显存。
- `batch = 65536`, `y_column(=H3) = 131072`
- `batch * y_column = 65536 × 131072 = 8,589,934,592 > UINT32_MAX(4,294,967,295)`
- 溢出后值 = `8,589,934,592 - 2^32 = 4,294,967,296`（截断为低 32 位 = 0）
- `wBatch=32, layer=32, R=128, H1=131072` → `wBatch * layer * R * H1 = 17,179,869,184 > UINT32_MAX`
- 64GB 显存下 FP16 单 tensor 最多 ~3.2e10 元素，`batch * H1 = 8.59e9` 在显存约束内可达

**后果**: GlobalTensor 元素数量错误 → 数据搬运越界或数据损坏

**修复**: 在乘法链首操作数加 `static_cast<uint64_t>`：
```cpp
yGm_.SetGlobalBuffer((__gm__ half*)y, static_cast<uint64_t>(batch) * y_column);
xGm_.SetGlobalBuffer((__gm__ half*)x, static_cast<uint64_t>(batch) * H1);
waGm_.SetGlobalBuffer((__gm__ half*)weightA, static_cast<uint64_t>(wBatch) * layer * R * H1);
wbGm_.SetGlobalBuffer((__gm__ half*)weightB, static_cast<uint64_t>(wBatch) * layer * R * H2);
```

---

### 🔴 R2: AddLora — `GlobalTensorInit` 中 workspace 偏移量 uint32 乘法溢出

**文件**: [`add_lora_base.h`](add_lora/op_kernel/add_lora_base.h) 第 209-213 行

```cpp
uint32_t xIndiceWorkspaceOffset = dataMoveWorkspaceOffset + batch * H1 * sizeof(half);
uint32_t mm1WorkspaceOffset = xIndiceWorkspaceOffset + CeilCubeBlock(batch) * CUBE_BLOCK * R * sizeof(half);
uint32_t mm2WorkspaceOffset = mm1WorkspaceOffset + CeilCubeBlock(batch) * CUBE_BLOCK * H2 * sizeof(half);
```

**Tiling 侧校验**: ✅ H1/H2 ≤ 131072，但 **未校验 `batch * H1 * sizeof(half)` 乘积**。

**触发举例**:
- `batch = 65536`, `H1 = 131072`, `sizeof(half) = 2`
- `batch * H1 * sizeof(half) = 65536 × 131072 × 2 = 17,179,869,184 > UINT32_MAX`
- 溢出后值 = `17,179,869,184 mod 2^32 = 0`
- `CeilCubeBlock(65536) * 16 * 131072 * 2 = 4096 × 16 × 131072 × 2 = 17,179,869,184 > UINT32_MAX`
- 64GB 显存下可达

**后果**: workspace 偏移量错误 → 各子缓冲区地址重叠或越界 → 数据损坏

**修复**: 将偏移量变量改为 `uint64_t`，并在乘法链首加转换：
```cpp
uint64_t xIndiceWorkspaceOffset = dataMoveWorkspaceOffset + static_cast<uint64_t>(batch) * H1 * sizeof(half);
uint64_t mm1WorkspaceOffset = xIndiceWorkspaceOffset + static_cast<uint64_t>(CeilCubeBlock(batch)) * CUBE_BLOCK * R * sizeof(half);
uint64_t mm2WorkspaceOffset = mm1WorkspaceOffset + static_cast<uint64_t>(CeilCubeBlock(batch)) * CUBE_BLOCK * H2 * sizeof(half);
```

---

### 🔴 R3: AddLora — `CopyIn` 中 xGmOffset / weightOffset uint32 乘法溢出

**文件**: [`add_lora_base.h`](add_lora/op_kernel/add_lora_base.h) 第 334 行和第 354 行

```cpp
uint32_t xGmOffset = (mInCoreOffset) * H1 + kIdx_ * kOffset;                                    // L334
uint32_t weightOffset = weightIdx * layer * H1 * R + layer_idx * H1 * R + kIdx_ * kOffset;      // L354
```

**Tiling 侧校验**: ✅ H1 ≤ 131072，但 **未校验乘积**。

**触发举例**:
- `mInCoreOffset = 65535`, `H1 = 131072` → `mInCoreOffset * H1 = 8,589,803,520 > UINT32_MAX`
- `weightIdx=31, layer=31, H1=131072, R=128` → `31 × 31 × 131072 × 128 = 16,122,511,360 > UINT32_MAX`

**后果**: GM 偏移错误 → 读取错误的 x/weightA 数据 → 计算结果损坏

**修复**: 改为 `uint64_t`：
```cpp
uint64_t xGmOffset = static_cast<uint64_t>(mInCoreOffset) * H1 + kIdx_ * kOffset;
uint64_t weightOffset = static_cast<uint64_t>(weightIdx) * layer * H1 * R + static_cast<uint64_t>(layer_idx) * H1 * R + kIdx_ * kOffset;
```

---

### 🔴 R4: AddLora — `CopyWbB` 中 weightOffset uint32 乘法溢出

**文件**: [`add_lora_base.h`](add_lora/op_kernel/add_lora_base.h) 第 449 行

```cpp
uint32_t weightOffset = weightIdx * layer * H2 * R + layer_idx * H2 * R;
```

**触发举例**: `weightIdx=31, layer=31, H2=131072, R=128` → `31 × 31 × 131072 × 128 = 16,122,511,360 > UINT32_MAX`

**后果**: weightB 偏移错误 → 读取错误权重 → 结果数据损坏

**修复**: 同 R3，改为 `uint64_t` 并在乘法链首加转换。

---

### 🔴 R5: AddLora — `CopyL0C2GM` / `CopyOutRes` 中 resOffset / dstOffset uint32 乘法溢出

**文件**: [`add_lora_base.h`](add_lora/op_kernel/add_lora_base.h) 第 500 行和第 636-638 行

```cpp
uint32_t resOffset = (mInCoreOffset)*H2 + nIncoreOffset + nidx * nSplit;                        // L500
uint32_t dstOffset = mOffsetBatch.GetValue(mOffset) * y_column + y_offset + ...;                // L637
uint32_t resOffset = mOffset * H2 + nidx * DEFAULT_UB_SPLIT_NUM + nIncoreOffset;                // L638
```

**触发举例**:
- `mInCoreOffset=65535, H2=131072` → `65535 × 131072 = 8,589,803,520 > UINT32_MAX`
- `mOffset=65535, y_column=131072` → 同上

**后果**: 输出写入位置错误 → 内存越界 / 数据损坏

**修复**: 改为 `uint64_t` 并在乘法链首加转换。

---

### 🔴 R6: AddLora — `QueryDataMove` 中 xIndiceAddr uint32 乘法溢出

**文件**: [`add_lora_base.h`](add_lora/op_kernel/add_lora_base.h) 第 578 行

```cpp
uint32_t xIndiceAddr = indiceOffset * H1 + countIndiceBatch.GetValue(currBatchIdx) * H1;
```

**触发举例**: `indiceOffset=65535, H1=131072` → `65535 × 131072 = 8,589,803,520 > UINT32_MAX`

**后果**: x 数据重排偏移错误 → 数据损坏

**修复**: 改为 `uint64_t`。

---

### 🔴 R7: AddLora — Tiling 侧 `GetWorkspaceSize` 中 uint32 乘法溢出

**文件**: [`add_lora_tiling.cpp`](add_lora/op_host/add_lora_tiling.cpp) 第 382-385 行

```cpp
size_t usrWorkspaceSize =
    tilingData_.get_batch() * tilingData_.get_H1() * sizeof(uint16_t) +
    Ops::Base::CeilDiv(tilingData_.get_batch(), CUBESIZE) * CUBESIZE * tilingData_.get_R() * sizeof(uint16_t) +
    Ops::Base::CeilDiv(tilingData_.get_batch(), CUBESIZE) * CUBESIZE * tilingData_.get_H2() * sizeof(uint16_t) + ...;
```

**分析**: `get_batch()` 和 `get_H1()` 均返回 `uint32_t`。`get_batch() * get_H1()` 在 uint32 域计算后溢出，再与 `sizeof(uint16_t)`（size_t）相乘时已太晚。

**触发举例**: `batch=65536, H1=131072` → `65536 × 131072 = 8,589,934,592 > UINT32_MAX`，溢出后 = 0。workspace 大小严重不足。

**后果**: workspace 分配过小 → kernel 运行时写入越界

**修复**:
```cpp
size_t usrWorkspaceSize =
    static_cast<size_t>(tilingData_.get_batch()) * tilingData_.get_H1() * sizeof(uint16_t) +
    static_cast<size_t>(Ops::Base::CeilDiv(tilingData_.get_batch(), CUBESIZE)) * CUBESIZE * tilingData_.get_R() * sizeof(uint16_t) +
    static_cast<size_t>(Ops::Base::CeilDiv(tilingData_.get_batch(), CUBESIZE)) * CUBESIZE * tilingData_.get_H2() * sizeof(uint16_t) + ...;
```

---

### 🟡 R8: STFT Generalized — `Process()` 中 realOffset 等 uint32 乘法链溢出后赋给 int64_t

**文件**: [`stft_generalized.h`](stft/op_kernel/stft_generalized.h) 第 162-173 行

```cpp
int64_t realOffset = (bOffset + i) * tiling->matmulM * tiling->matmulN + mOffset * tiling->matmulN +
                     nIdx * mFactor * tiling->matmulNCoreFactor;
```

**Tiling 侧校验**: ❌ 无显式上限校验 `matmulM * matmulN` 乘积。[`stft_tiling_generalized.cpp`](stft/op_host/stft_tiling_generalized.cpp) 第 570-571 行仅计算 `matmulM = nfft/2+1`, `matmulN = inputSize/hop+1`，未校验乘积。

**触发举例**: FP32 输入，64GB 显存。
- `nfft = 65536` → `matmulM = 32769`
- `inputSize = 1,000,000`, `hop = 1` → `matmulN = 1,000,001`
- `(bOffset+i) * matmulM * matmulN`：`1 × 32769 × 1000001 = 32,769,032,769 > UINT32_MAX`
- 乘法在 uint32 域溢出后才赋给 int64_t
- 64GB 显存下 FP32 单 tensor 最多 ~1.6e10 元素，`matmulM * matmulN ≈ 3.28e10` 接近但可能超出单 tensor 约束。考虑 workspace 中有 `batch * matmulM * matmulN * 2` 个元素，实际受 workspace 约束。

**后果**: matmul 输出偏移错误 → 结果写入错误位置 → 数据损坏

**修复**: 在乘法链首加 `static_cast<int64_t>`：
```cpp
int64_t realOffset = static_cast<int64_t>(bOffset + i) * tiling->matmulM * tiling->matmulN + ...;
```

---

### 🟡 R9: STFT Generalized Complex — `Init()` 中 workspace 大小 uint32 乘法溢出

**文件**: [`stft_generalized_complex.h`](stft/op_kernel/stft_generalized_complex.h) 第 59 行和第 69 行

```cpp
size_t splitWindowWorkspaceSize = tiling->batch * tiling->matmulN * tiling->nfftAlign;     // L59
size_t matmulWorkspaceSize = tiling->batch * tiling->matmulM * tiling->matmulN;            // L69
```

**Tiling 侧校验**: ❌ 无显式上限校验乘积。

**触发举例**: COMPLEX64 输入。
- `batch = 256`, `matmulN = 100000`, `nfftAlign = 65536`
- `batch * matmulN = 256 × 100000 = 25,600,000,000 > UINT32_MAX`
- 乘法在 uint32 域溢出后赋给 size_t

**后果**: workspace 大小错误 → 缓冲区重叠或越界

**修复**:
```cpp
size_t splitWindowWorkspaceSize = static_cast<size_t>(tiling->batch) * tiling->matmulN * tiling->nfftAlign;
size_t matmulWorkspaceSize = static_cast<size_t>(tiling->batch) * tiling->matmulM * tiling->matmulN;
```

---

### 🟡 R10: STFT Generalized Complex — `Process()` 中 inputOffset uint32 乘法溢出

**文件**: [`stft_generalized_complex.h`](stft/op_kernel/stft_generalized_complex.h) 第 156-157 行

```cpp
int64_t inputOffset = (bOffset + i) * (tiling->inputSize + tiling->nfft) * COMPLEX_COEFFICIENT +
                      nOffset * tiling->hopLength * COMPLEX_COEFFICIENT;
```

**分析**: `(bOffset + i)` 为 uint32_t，`(tiling->inputSize + tiling->nfft)` 为 uint32_t。乘积在 uint32 域计算。

**触发举例**: `bOffset+i = 256`, `inputSize = 10,000,000`, `nfft = 65536`
- `(inputSize + nfft) = 10,065,536`
- `256 × 10,065,536 = 2,576,777,216 > UINT32_MAX`
- 溢出后 `* COMPLEX_COEFFICIENT(=2)` 进一步放大误差

**后果**: 输入数据偏移错误 → 读取错误数据

**修复**:
```cpp
int64_t inputOffset = static_cast<int64_t>(bOffset + i) * (tiling->inputSize + tiling->nfft) * COMPLEX_COEFFICIENT + ...;
```

---

### 🟡 R11: STFT Performance — `stft_tiling_align.cpp` 中 workspace 计算 int32 乘法溢出

**文件**: [`stft_tiling_align.cpp`](stft/op_host/stft_tiling_align.cpp) 第 292-294 行

```cpp
size_t matmulWorkspaceSize =
    ((batch * frameCount * matmulM * 2 * sizeof(float) + WORKSPACE_ALIGN_SIZE - 1) / WORKSPACE_ALIGN_SIZE) *
    WORKSPACE_ALIGN_SIZE;
```

**分析**: `batch` 为 int32_t，`frameCount` 为 int32_t，`matmulM` 为 int32_t。乘法链在 int32 域计算。

**触发举例**: `batch = 256`, `frameCount = 100000`, `matmulM = 201`
- `256 × 100000 = 25,600,000`（safe）
- `× 201 = 5,145,600,000 > INT32_MAX(2,147,483,647)` → 溢出！
- 但此路径仅在 `nfft=400, hop=160` 时激活，frameCount = inputSize/160+1。inputSize 需达到 `100000 × 160 = 16,000,000` 才触发。FP32 下 16M 样本 ≈ 64MB，在 64GB 显存内可达。

**后果**: workspace 大小计算错误 → kernel 运行时越界

**修复**:
```cpp
size_t matmulWorkspaceSize =
    ((static_cast<size_t>(batch) * frameCount * matmulM * 2 * sizeof(float) + WORKSPACE_ALIGN_SIZE - 1) / WORKSPACE_ALIGN_SIZE) *
    WORKSPACE_ALIGN_SIZE;
```

---

### 🔴 R12: AddLora — `CopyInA` (single_core) 中 weightOffset uint32 乘法溢出

**文件**: [`add_lora_single_core.h`](add_lora/op_kernel/add_lora_single_core.h) 第 93 行

```cpp
uint32_t weightOffset = weightIdx * layer * H1 * R + layer_idx * H1 * R + kIdx_ * kOffset;
```

与 R3 相同的模式，在 single core 路径中复现。

**触发举例**: 同 R3。

**修复**: 同 R3。

---

## 三、安全算子

### ✅ TransformBiasRescaleQkv — 无溢出风险

该算子在 kernel 侧统一使用 `int64_t` 进行 shape 和偏移计算（[`transform_bias_rescale_qkv.h`](transform_bias_rescale_qkv/op_kernel/transform_bias_rescale_qkv.h) 第 79-99 行），tiling 侧也使用 `int64_t` 存储 batch/token/dim/numHeads/dimPerHead（[`transform_bias_rescale_qkv_tiling.h`](transform_bias_rescale_qkv/op_host/transform_bias_rescale_qkv_tiling.h) 第 26-33 行）。所有乘法链（如 `inTokenStride = NUM_THREE * dim`、`inBatchStride = inTokenStride * token`、`outBatchStride = outHeadStride * numHeads`）均在 int64 域计算，不存在 32 位溢出风险。

---

## 四、风险汇总表

| 编号 | 算子 | 等级 | 文件 | 行号 | 模式 |
|------|------|------|------|------|------|
| R1 | AddLora | 🔴 高 | add_lora_base.h | 202-205 | uint32 乘法链赋给 uint32 |
| R2 | AddLora | 🔴 高 | add_lora_base.h | 209-211 | uint32 workspace 偏移 |
| R3 | AddLora | 🔴 高 | add_lora_base.h | 334, 354 | uint32 GM 偏移 |
| R4 | AddLora | 🔴 高 | add_lora_base.h | 449 | uint32 weightB 偏移 |
| R5 | AddLora | 🔴 高 | add_lora_base.h | 500, 637-638 | uint32 输出偏移 |
| R6 | AddLora | 🔴 高 | add_lora_base.h | 578 | uint32 indice 偏移 |
| R7 | AddLora | 🔴 高 | add_lora_tiling.cpp | 382-385 | uint32 乘法后赋给 size_t |
| R8 | STFT | 🟡 中 | stft_generalized.h | 162-173 | uint32 乘法链赋给 int64 |
| R9 | STFT | 🟡 中 | stft_generalized_complex.h | 59, 69 | uint32 乘法后赋给 size_t |
| R10 | STFT | 🟡 中 | stft_generalized_complex.h | 156-157 | uint32 乘法链赋给 int64 |
| R11 | STFT | 🟡 中 | stft_tiling_align.cpp | 292-294 | int32 乘法链 |
| R12 | AddLora | 🔴 高 | add_lora_single_core.h | 93 | uint32 weight 偏移 |
| - | TransformBiasRescaleQkv | ✅ 安全 | - | - | 统一 int64_t |

---

## 五、风险等级说明

| 等级 | 条件 |
|------|------|
| 🔴 高 | 典型模型参数即可触发，且会导致内存越界或数据损坏 |
| 🟡 中 | 需要极端参数组合，当前典型模型不会触发；或代码有风险模式但在 64GB 显存约束下实际无法达到触发阈值 |
| ✅ 安全 | 已使用显式类型转换，或数值范围严格受限 |

**说明**:
- AddLora 的 R1-R7、R12 评为 🔴 高，因为 tiling 侧允许 `batch=65536` 且 `H1/H2/H3=131072` 同时存在，乘积必然超过 UINT32_MAX，在典型 LoRA 推理场景（大 batch + 大 hidden size）下可触发。
- STFT 的 R8-R11 评为 🟡 中，因为需要较大的 nfft 和 inputSize 组合，且受 workspace 显存约束，但极端参数下仍可达。

---

## 六、通用修复模式

```cpp
// 模式 1：乘法链起始位置加 static_cast<int64_t>
// Before:
int64_t result = a * b * c;  // a, b, c 都是 int32_t
// After:
int64_t result = static_cast<int64_t>(a) * b * c;

// 模式 2：变量类型从 int32_t/uint32_t 改为 int64_t/uint64_t
// Before:
uint32_t offset = a * b;
// After:
uint64_t offset = static_cast<uint64_t>(a) * b;

// 模式 3：循环累加前确保操作数已提升
// Before:
uint64_t xBaseOffset = 0;
for (...) { xBaseOffset += m * k; }
// After:
uint64_t xBaseOffset = 0;
for (...) { xBaseOffset += static_cast<uint64_t>(m) * k; }
```
