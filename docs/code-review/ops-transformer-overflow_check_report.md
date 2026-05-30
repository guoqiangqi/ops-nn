# Int32/Uint32 溢出风险检查报告

## 概述

本报告对以下四个算子的 C++ 内核代码及 Tiling 代码进行了 int32/uint32 整数溢出风险的系统性检视：

| 算子 | 目录 | 类型 |
|------|------|------|
| QuantGroupedMatmulDequant | [`gmm/quant_grouped_matmul_dequant/`](gmm/quant_grouped_matmul_dequant/) | 量化分组矩阵乘+反量化 |
| BlockSparseAttentionGrad | [`attention/block_sparse_attention_grad/`](attention/block_sparse_attention_grad/) | 块稀疏注意力反向 |
| DenseLightningIndexerGradKlLoss | [`attention/dense_lightning_indexer_grad_kl_loss/`](attention/dense_lightning_indexer_grad_kl_loss/) | Lightning Indexer KL散度反向 |
| DenseLightningIndexerSoftmaxLse | [`attention/dense_lightning_indexer_softmax_lse/`](attention/dense_lightning_indexer_softmax_lse/) | Lightning Indexer Softmax LSE |

**硬件约束**：NPU 显存 64GB，FP16 下单个 tensor 最多约 3.2×10¹⁰ 个元素（≈34GB 有效数据量）。

---

## 一、QuantGroupedMatmulDequant 算子

### 算子功能

量化分组矩阵乘反量化算子。输入 x（FP16）、quantized_weight（INT8）、weight_scale（FP32/INT64），对每个 group 执行量化矩阵乘并反量化输出 FP16 结果。支持 pertoken/pertensor 量化模式、dynamic quant、smooth quant 等。

### Tiling 数据结构类型收窄

[`quant_grouped_matmul_dequant_tiling.h`](gmm/quant_grouped_matmul_dequant/op_host/quant_grouped_matmul_dequant_tiling.h:146) 中 tiling data 字段均为 `uint32_t`：

```cpp
TILING_DATA_FIELD_DEF(uint32_t, originE);   // group数
TILING_DATA_FIELD_DEF(uint32_t, originM);   // M维度
TILING_DATA_FIELD_DEF(uint32_t, originN);   // N维度
TILING_DATA_FIELD_DEF(uint32_t, originK);   // K维度
TILING_DATA_FIELD_DEF(uint32_t, fracN);     // N/16
TILING_DATA_FIELD_DEF(uint32_t, fracK);     // K/32
```

而 [`QuantMatmulDequantParam`](gmm/quant_grouped_matmul_dequant/op_host/quant_grouped_matmul_dequant_tiling.h:74) 中对应字段为 `uint64_t`，tiling 侧计算使用 64 位，但下发到 kernel 时收窄为 32 位。

### 🔴 R1: `SetGlobalBuffer` 中 `originM * originK` 溢出

**文件**: [`quant_grouped_matmul_dequant_base.h:171`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_grouped_matmul_dequant_base.h:171)

```cpp
xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), tilingData->originM * tilingData->originK);
```

**tiling 侧校验**: ❌ 无显式上限校验。[`quant_grouped_matmul_dequant_tiling.cpp:45-46`](gmm/quant_grouped_matmul_dequant/op_host/quant_grouped_matmul_dequant_tiling.cpp:45) 仅从 shape 获取 `originM`/`originK` 并转为 `uint64_t`，但未校验乘积是否超过 `UINT32_MAX`。下发到 kernel 的 tiling struct 中为 `uint32_t`。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [262144, 16384]（M=262144, K=16384）
- 单 tensor 大小: 262144 × 16384 × 2B = 8GB（可达）
- `originM * originK` = 262144 × 16384 = 4,294,967,296 > UINT32_MAX(4,294,967,295)
- 溢出后 = 0，`SetGlobalBuffer` 认为 tensor 大小为 0 → 后续访问越界

**后果**: GlobalTensor 大小错误 → 内存越界访问 → 数据损坏或核崩溃

**修复建议**:
```cpp
xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x),
    static_cast<uint64_t>(tilingData->originM) * tilingData->originK);
```

---

### 🔴 R2: `SetGlobalBuffer` 中 `fracK * fracN * K_FRACTAL * NM_FRACTAL` 乘法链溢出

**文件**: [`quant_grouped_matmul_dequant_base.h:172`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_grouped_matmul_dequant_base.h:172)

```cpp
quantizedWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(quantized_weight),
    tilingData->fracK * tilingData->fracN * K_FRACTAL_INT8 * NM_FRACTAL_INT8);
```

**tiling 侧校验**: ❌ 无显式上限校验。`fracK = originK/32`，`fracN = originN/16`，均为 `uint32_t`。

**触发举例**: FP16 输入，64GB 显存，非 grouped 场景。
- weight.shape = [16384, 65536, 16, 32]（fracK=512, fracN=4096）
- 单 weight tensor: 512 × 4096 × 16 × 32 × 1B = 1GB（可达）
- `fracK * fracN * 32 * 16` = 512 × 4096 × 32 × 16 = 1,073,741,824（安全）
- 增大到 fracK=2048, fracN=4096: 2048 × 4096 × 32 × 16 = 4,294,967,296 > UINT32_MAX
- 对应 originK=65536, originN=65536，weight 大小 = 65536×65536×1B = 4GB（可达）
- 溢出后 = 0

**后果**: weight tensor 大小错误 → 读取错误数据或越界

**修复建议**:
```cpp
quantizedWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(quantized_weight),
    static_cast<uint64_t>(tilingData->fracK) * tilingData->fracN * K_FRACTAL_INT8 * NM_FRACTAL_INT8);
```

---

### 🔴 R3: `SetGlobalBuffer` 中 `originM * originN` 溢出

**文件**: [`quant_grouped_matmul_dequant_base.h:182`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_grouped_matmul_dequant_base.h:182)

```cpp
yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), tilingData->originM * tilingData->originN);
```

**tiling 侧校验**: ❌ 无显式上限校验。

**触发举例**: FP16 输入，64GB 显存。
- y.shape = [65536, 65536]（M=65536, N=65536）
- 单 tensor: 65536 × 65536 × 2B = 8GB（可达）
- `originM * originN` = 65536 × 65536 = 4,294,967,296 > UINT32_MAX
- 溢出后 = 0

**后果**: 输出 tensor 大小错误 → 写入越界

**修复建议**:
```cpp
yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y),
    static_cast<uint64_t>(tilingData->originM) * tilingData->originN);
```

---

### 🔴 R4: Grouped 场景 `originE * fracK * fracN * 16 * 32` 乘法链溢出

**文件**: [`quant_matmul_dequant_grouped.h:132`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_matmul_dequant_grouped.h:132)

```cpp
quantizedWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(quantized_weight),
    tilingData->originE * tilingData->fracK * tilingData->fracN * NM_FRACTAL_INT8 * K_FRACTAL_INT8);
```

**tiling 侧校验**: ❌ 无显式上限校验。`originE`、`fracK`、`fracN` 均为 `uint32_t`。

**触发举例**: FP16 输入，64GB 显存，MoE 场景。
- originE=128, fracK=512, fracN=64（originK=16384, originN=1024）
- weight 总大小: 128 × 512 × 64 × 16 × 32 × 1B = 2GB（可达）
- `128 * 512 * 64 * 16 * 32` = 2,147,483,648（安全，但接近 INT32_MAX）
- 增大到 originE=128, fracK=1024, fracN=64: 128 × 1024 × 64 × 16 × 32 = 4,294,967,296 > UINT32_MAX
- 对应 originK=32768, weight 总大小 = 128 × 32768 × 1024 × 1B = 4GB（可达）
- 溢出后 = 0

**后果**: weight tensor 大小错误 → 数据损坏

**修复建议**:
```cpp
quantizedWeightGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(quantized_weight),
    static_cast<uint64_t>(tilingData->originE) * tilingData->fracK * tilingData->fracN * NM_FRACTAL_INT8 * K_FRACTAL_INT8);
```

---

### 🔴 R5: Grouped 场景 `originE * originN` 溢出

**文件**: [`quant_matmul_dequant_grouped.h:134-136`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_matmul_dequant_grouped.h:134)

```cpp
wScaleGmInt64.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(weight_scale),
    tilingData->originE * tilingData->originN);
// 或
wScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight_scale),
    tilingData->originE * tilingData->originN);
```

**tiling 侧校验**: ❌ 无显式上限校验。

**触发举例**: originE=128, originN=33554432（N=33M）
- `128 * 33554432` = 4,294,967,296 > UINT32_MAX
- weight_scale 大小: 128 × 33554432 × 4B = 16GB（可达）
- 溢出后 = 0

**后果**: scale tensor 大小错误 → 反量化结果错误

**修复建议**:
```cpp
wScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight_scale),
    static_cast<uint64_t>(tilingData->originE) * tilingData->originN);
```

---

### 🟡 R6: `xZNGM` workspace 大小计算溢出

**文件**: [`quant_grouped_matmul_dequant_normal.h:65`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_grouped_matmul_dequant_normal.h:65)

```cpp
xZNGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(usrWorkspace),
    (tilingData->originM + NM_FRACTAL_INT8 - 1) / NM_FRACTAL_INT8 * NM_FRACTAL_INT8 * tilingData->originKAligned32);
```

**tiling 侧校验**: ❌ 无显式上限校验。`originKAligned32` 为 `uint32_t`。

**触发举例**: originM=262144, originKAligned32=16384
- `(262144+15)/16*16` = 262144（对齐后不变）
- `262144 * 16384` = 4,294,967,296 > UINT32_MAX
- 溢出后 = 0

**后果**: workspace tensor 大小错误

**修复建议**:
```cpp
xZNGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(usrWorkspace),
    static_cast<uint64_t>((tilingData->originM + NM_FRACTAL_INT8 - 1) / NM_FRACTAL_INT8 * NM_FRACTAL_INT8) * tilingData->originKAligned32);
```

---

### 🟡 R7: `ProcessX` 中 `fracMIdx * NM_FRACTAL_INT8 * originK` 溢出

**文件**: [`quant_grouped_matmul_dequant_normal.h:217`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_grouped_matmul_dequant_normal.h:217)

```cpp
uint32_t mOffset = fracMIdx * NM_FRACTAL_INT8 * tilingData->originK;
```

**tiling 侧校验**: ❌ 无显式上限校验。`fracMIdx`、`NM_FRACTAL_INT8`(16)、`originK` 均为 `uint32_t`。

**触发举例**: fracMIdx=16384, originK=16384
- `16384 * 16 * 16384` = 4,294,967,296 > UINT32_MAX
- 对应 originM = 16384 × 16 = 262144, originK = 16384
- x tensor: 262144 × 16384 × 2B = 8GB（可达）
- 溢出后 = 0，mOffset 错误

**后果**: 读取 x 数据偏移错误 → 计算结果损坏

**修复建议**:
```cpp
uint64_t mOffset = static_cast<uint64_t>(fracMIdx) * NM_FRACTAL_INT8 * tilingData->originK;
```

---

### 🟡 R8: `ProcessXScale` 中 `i * originK` 溢出

**文件**: [`quant_grouped_matmul_dequant_base.h:91`](gmm/quant_grouped_matmul_dequant/op_kernel/quant_grouped_matmul_dequant_base.h:91)

```cpp
uint32_t mOffset = i * tilingData->originK;
```

**tiling 侧校验**: ❌ 无显式上限校验。`i` 为 `uint32_t`（循环变量），`originK` 为 `uint32_t`。

**触发举例**: i=262144, originK=16384
- `262144 * 16384` = 4,294,967,296 > UINT32_MAX
- 对应 originM ≥ 262144 × CoreNum（跨核分配后 i 可达此量级）

**后果**: dynamic quant 场景下 xScale 计算偏移错误

**修复建议**:
```cpp
uint64_t mOffset = static_cast<uint64_t>(i) * tilingData->originK;
```

---

## 二、BlockSparseAttentionGrad 算子

### 算子功能

块稀疏注意力反向算子。计算 sparse attention 的梯度 dQ、dK、dV。通过 BlockSparseMask 指定稀疏模式，支持 TND/BNSD 两种布局。核心计算包括：S=Q×K^T、dP=dOut×V^T（Cube1）、dQ=dS×K（Cube2）、dK=dS^T×Q 和 dV=P^T×dOut（Cube3），以及 softmax 梯度计算。

### Tiling 数据结构

[`block_sparse_attention_grad_tiling.h`](attention/block_sparse_attention_grad/op_host/block_sparse_attention_grad_tiling.h:22) 中关键字段：

```cpp
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, numHeads);
TILING_DATA_FIELD_DEF(uint32_t, kvHeads);
TILING_DATA_FIELD_DEF(uint32_t, headDim);
TILING_DATA_FIELD_DEF(uint32_t, maxQSeqlen);
TILING_DATA_FIELD_DEF(uint32_t, maxKvSeqlen);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, preQSeqLengths);  // 前缀和
TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, preKVSeqLengths);
```

### 🔴 R9: Tiling 侧 BNSD 场景 `batch * numHeads * maxQSeqlen * headDim` 溢出

**文件**: [`block_sparse_attention_grad_tiling.cpp:427`](attention/block_sparse_attention_grad/op_host/block_sparse_attention_grad_tiling.cpp:427)

```cpp
dQOutSize_ = batch_ * numHeads_ * maxQSeqlen_ * headDim_ * sizeof(float);
```

**tiling 侧校验**: ❌ 无显式上限校验。`batch_`、`numHeads_`、`maxQSeqlen_`、`headDim_` 均为 `uint32_t`。`dQOutSize_` 为 `uint64_t`，但乘法链在 `uint32_t` 域执行。

**触发举例**: BNSD 布局，FP16 输入，64GB 显存。
- batch=8, numHeads=128, maxQSeqlen=131072, headDim=128
- query tensor: [8, 128, 131072, 128] × 2B = 32GB（可达）
- 乘法链: 8 × 128 = 1024 → 1024 × 131072 = 134,217,728 → 134,217,728 × 128 = 17,179,869,184 > UINT32_MAX
- 溢出后: 17,179,869,184 mod 2³² = 0
- `dQOutSize_` = 0 × 4 = 0
- workspace 分配不足 → 后续写入越界

**后果**: workspace 大小计算错误 → 内存越界写入 → 程序崩溃

**修复建议**:
```cpp
dQOutSize_ = static_cast<uint64_t>(batch_) * numHeads_ * maxQSeqlen_ * headDim_ * sizeof(float);
```

---

### 🔴 R10: Kernel 侧 TND 场景 `preQSeqLengths * numHeads * headDim` 溢出

**文件**: [`block_sparse_attention_grad_kernel.h:229`](attention/block_sparse_attention_grad/op_kernel/block_sparse_attention_grad_kernel.h:229)

```cpp
taskInfo.qOffset = preQSeqLengths * numHeads * headDim + taskInfo.curHeadIdx * headDim;
```

**tiling 侧校验**: `preQSeqLengths` 为 `uint32_t` 数组，存储 TND 场景下 Q 的前缀 token 数。无显式上限校验。

**触发举例**: TND 布局，FP16 输入。
- totalTokens=262144, numHeads=128, headDim=128
- preQSeqLengths[coreIdx] 最大可达 262144
- `262144 * 128 * 128` = 4,294,967,296 > UINT32_MAX
- 溢出后 = 0，qOffset 错误
- query tensor: [262144, 128, 128] × 2B = 8GB（可达）

**后果**: Q/dQ 的 GM 偏移错误 → 读取/写入错误位置 → 数据损坏

**修复建议**:
```cpp
taskInfo.qOffset = static_cast<uint64_t>(preQSeqLengths) * numHeads * headDim
                 + static_cast<uint64_t>(taskInfo.curHeadIdx) * headDim;
```

---

### 🟡 R11: Kernel 侧 `batchBlocks = numHeads * maskQBlockNum * maskKvBlockNum` 溢出

**文件**: [`block_sparse_attention_grad_kernel.h:370`](attention/block_sparse_attention_grad/op_kernel/block_sparse_attention_grad_kernel.h:370)

```cpp
uint32_t batchBlocks = numHeads * maskQBlockNum * maskKvBlockNum;
uint32_t headBlocks = maskQBlockNum * maskKvBlockNum;
```

**tiling 侧校验**: `maskQBlockNum = ceil(maxQSeqlen/blockShapeX)`，`maskKvBlockNum = ceil(maxKvSeqlen/blockShapeY)`。blockShapeX/Y 默认 128。

**触发举例**: numHeads=128, maxQSeqlen=131072, maxKvSeqlen=131072, blockShape=128
- maskQBlockNum = 1024, maskKvBlockNum = 1024
- `batchBlocks` = 128 × 1024 × 1024 = 134,217,728（安全）
- 极端: numHeads=128, maxQSeqlen=8388608（8M tokens）: maskQBlockNum=65536
  - 128 × 65536 × 65536 = 549,755,813,888 > UINT32_MAX
  - 但 8M tokens × 128 heads × 128 dim × 2B = 274GB > 64GB（不可达）

**后果**: 在 64GB 约束下实际不可达，但代码模式存在风险

**风险等级**: 🟡 中（64GB 约束下不可达）

**修复建议**:
```cpp
uint64_t batchBlocks = static_cast<uint64_t>(numHeads) * maskQBlockNum * maskKvBlockNum;
```

---

### 🟡 R12: Kernel 侧 `maskOffset = curBatchIdx * batchBlocks` 溢出

**文件**: [`block_sparse_attention_grad_kernel.h:399`](attention/block_sparse_attention_grad/op_kernel/block_sparse_attention_grad_kernel.h:399)

```cpp
uint64_t maskOffset = curInfo.curBatchIdx * batchBlocks + curInfo.curHeadIdx * headBlocks + ...;
```

**分析**: `curBatchIdx` 为 `uint32_t`，`batchBlocks` 为 `uint32_t`。乘法在 `uint32_t` 域执行后才赋给 `uint64_t maskOffset`。

**触发举例**: batchBlocks=134,217,728, curBatchIdx=32
- `32 * 134,217,728` = 4,294,967,296 > UINT32_MAX
- 但需要 batch=32 × 128 heads × 131072 seq × 128 dim × 2B = 137GB > 64GB（不可达）

**风险等级**: 🟡 中（64GB 约束下不可达）

**修复建议**:
```cpp
uint64_t maskOffset = static_cast<uint64_t>(curInfo.curBatchIdx) * batchBlocks + ...;
```

---

## 三、DenseLightningIndexerGradKlLoss 算子

### 算子功能

Dense Lightning Indexer 的 KL 散度反向算子。计算 queryIndex、keyIndex、weight 的梯度。核心计算包括：BMM1（Q×K^T）、BMM2（QIndex×KIndex^T）、ReLU 梯度、Softmax 梯度、BMM3/4（dK/dQ 计算）等。支持 TND/BSND 布局和确定性模式。

### Tiling 数据结构

[`dense_lightning_indexer_grad_kl_loss_tiling_data.h`](attention/dense_lightning_indexer_grad_kl_loss/op_kernel/dense_lightning_indexer_grad_kl_loss_tiling_data.h:84) 中：

```cpp
class DLIGradKLLossBaseParams {
    int32_t bSize;          // batch数
    int32_t n2Size;         // KV head数 (32/64/128)
    int32_t n2IndexSize;    // KV index head数 (1)
    int32_t gSizeQuery;     // GQA group size
    int32_t gSizeQueryIndex;
    int32_t s1Size;         // Q序列长度
    int32_t s2Size;         // KV序列长度
    int32_t dSizeQuery;     // head dim (128)
    int32_t dSizeQueryIndex;
};
```

### 🔴 R13: `dKeyIndexFloatSzie` 计算中 `bSize * s2Size * n2IndexSize * dSizeQueryIndex` 溢出

**文件**: [`dense_lightning_indexer_grad_kl_loss_base.h:232`](attention/dense_lightning_indexer_grad_kl_loss/op_kernel/dense_lightning_indexer_grad_kl_loss_base.h:232)

```cpp
int64_t dKeyIndexFloatSzie = constInfo.bSize * constInfo.s2Size * constInfo.n2IndexSize * constInfo.dSizeQueryIndex * sizeof(float);
```

**tiling 侧校验**: `bSize`、`s2Size`、`n2IndexSize`、`dSizeQueryIndex` 均为 `int32_t`/`uint32_t`。[`dense_lightning_indexer_grad_kl_loss_tiling.cpp`](attention/dense_lightning_indexer_grad_kl_loss/op_host/dense_lightning_indexer_grad_kl_loss_tiling.cpp:861) 中从 shape 获取并直接赋值，无乘积上限校验。

**触发举例**: BSND 布局，FP16 输入，64GB 显存。
- bSize=256, s2Size=131072, n2IndexSize=1, dSizeQueryIndex=128
- key tensor: [256, 131072, 128, 128] × 2B = 8GB（可达）
- 乘法链（int32_t 域）:
  - 256 × 131072 = 33,554,432（安全）
  - 33,554,432 × 1 = 33,554,432（安全）
  - 33,554,432 × 128 = 4,294,967,296 > INT32_MAX(2,147,483,647) → 有符号溢出！
  - 也 > UINT32_MAX(4,294,967,295) → 无符号也溢出
- 溢出后值不确定（有符号溢出为 UB），可能导致 workspace 大小错误

**后果**: workspace 大小计算错误 → 内存越界

**修复建议**:
```cpp
int64_t dKeyIndexFloatSzie = static_cast<int64_t>(constInfo.bSize) * constInfo.s2Size * constInfo.n2IndexSize * constInfo.dSizeQueryIndex * sizeof(float);
```

---

### 🟡 R14: `bmm1Offset` 计算中 `n1Size * S1_BASE_STEP * S2_BASE_STEP` 潜在溢出

**文件**: [`dense_lightning_indexer_grad_kl_loss_base.h:224`](attention/dense_lightning_indexer_grad_kl_loss/op_kernel/dense_lightning_indexer_grad_kl_loss_base.h:224)

```cpp
int64_t bmm1Offset = constInfo.n1Size * S1_BASE_STEP * S2_BASE_STEP * sizeof(float);
```

**分析**: `n1Size` 为 `uint32_t`（约束为 32/64/128），`S1_BASE_STEP`=128（`uint32_t`），`S2_BASE_STEP`=1024（`uint32_t`），`sizeof(float)`=4（`size_t`）。

**触发举例**:
- n1Size=128: 128 × 128 × 1024 = 16,777,216（安全）
- 16,777,216 × 4 = 67,108,864（安全，且已提升为 `size_t`）
- 即使 n1Size=128（最大值），中间结果仍在 `uint32_t` 范围内

**风险等级**: ✅ 安全（n1Size 约束为 {32, 64, 128}，乘积不超 UINT32_MAX）

---

### 🟡 R15: `coreTotalOffset` 计算中 `aicIdx * (sum)` 潜在风险

**文件**: [`dense_lightning_indexer_grad_kl_loss_base.h:238-239`](attention/dense_lightning_indexer_grad_kl_loss/op_kernel/dense_lightning_indexer_grad_kl_loss_base.h:238)

```cpp
int64_t coreTotalOffset = constInfo.aicIdx *
    (bmm1Offset * 2 + bmm2Offset * 2 + psySyncSize * 2 * DOUBLE_BUFFER + reluGradSize *2 + dWeightFloatSzie + dQueryIndexFloatSzie);
```

**分析**: `aicIdx` 为 `uint32_t`（最大 24），括号内为 `int64_t`。`uint32_t * int64_t` 会提升为 `int64_t`，安全。

**风险等级**: ✅ 安全

---

### 🟡 R16: Tiling 侧 workspace 计算中 `bSize * s2Size * n2IndexSize * dSizeQueryIndex` 溢出

**文件**: [`dense_lightning_indexer_grad_kl_loss_tiling.cpp:946`](attention/dense_lightning_indexer_grad_kl_loss/op_host/dense_lightning_indexer_grad_kl_loss_tiling.cpp:946)

```cpp
dKeyIndexGmSize = bSize * s2Size * n2IndexSize * dSizeQueryIndex * sizeof(float);
```

**分析**: `bSize`、`s2Size`、`n2IndexSize`、`dSizeQueryIndex` 均为 `int32_t`/`int64_t` 混合。在 BSND 分支中，`bSize` 为 `int32_t`，`s2Size` 为 `int32_t`。

**触发举例**: 与 R13 相同场景。bSize=256, s2Size=131072, n2IndexSize=1, dSizeQueryIndex=128:
- 256 × 131072 × 1 × 128 = 4,294,967,296 > INT32_MAX → 溢出

**后果**: workspace 大小计算错误

**修复建议**:
```cpp
dKeyIndexGmSize = static_cast<int64_t>(bSize) * s2Size * n2IndexSize * dSizeQueryIndex * sizeof(float);
```

---

## 四、DenseLightningIndexerSoftmaxLse 算子

### 算子功能

Dense Lightning Indexer 的 Softmax Log-Sum-Exp 分支算子。计算 `res = AttentionMask(ReduceSum(W ⊙ ReLU(QIndex × KIndex^T)))`，然后计算 maxIndex 和 sumIndex 供后续 DenseLightningIndexerGradKlLoss 使用。

### Tiling 数据结构

[`dense_lightning_indexer_softmax_lse_tiling.h`](attention/dense_lightning_indexer_softmax_lse/op_host/dense_lightning_indexer_softmax_lse_tiling.h:83) 中：

```cpp
TILING_DATA_FIELD_DEF(uint32_t, bSize)
TILING_DATA_FIELD_DEF(uint32_t, n2Size)
TILING_DATA_FIELD_DEF(uint32_t, gSize)
TILING_DATA_FIELD_DEF(uint64_t, s1Size)   // 注意：s1Size 为 uint64_t
TILING_DATA_FIELD_DEF(uint64_t, s2Size)   // s2Size 为 uint64_t
```

### ✅ R17: `singleCoreMm1ResSize` 计算安全

**文件**: [`dense_lightning_indexer_softmax_lse.h:203`](attention/dense_lightning_indexer_softmax_lse/op_kernel/dense_lightning_indexer_softmax_lse.h:203)

```cpp
uint64_t singleCoreMm1ResSize = WS_DOUBLE * constInfo.mBaseSize * constInfo.s2BaseSize * sizeof(MM1_OUT_T);
```

**分析**: `WS_DOUBLE`=2（`uint32_t`），`mBaseSize`=`s1BaseSize * gSize`=8×gSize（`uint32_t`），`s2BaseSize`=512（`uint32_t`），`sizeof(float)`=4（`size_t`）。

**最大值**: gSize=128 → mBaseSize=1024。2 × 1024 × 512 = 1,048,576（安全）。× 4 = 4,194,304（安全，已提升为 `size_t`）。

**风险等级**: ✅ 安全

---

### ✅ R18: `reduceSumResSize` 计算安全

**文件**: [`dense_lightning_indexer_softmax_lse.h:209-210`](attention/dense_lightning_indexer_softmax_lse/op_kernel/dense_lightning_indexer_softmax_lse.h:209)

```cpp
uint64_t reduceSumResSize = constInfo.s1BaseSize *
    DenseLISoftmaxLseCommon::Align(maxS2Size, (uint64_t)constInfo.s2BaseSize) * sizeof(float);
```

**分析**: `Align` 的第二个参数为 `uint64_t`，返回值也为 `uint64_t`。`s1BaseSize`(uint32_t) × Align结果(uint64_t) 会提升为 `uint64_t`。安全。

**风险等级**: ✅ 安全

---

### 🟡 R19: `CalcRunInfo` 中 `queryCoreOffset` 计算

**文件**: [`dense_lightning_indexer_softmax_lse.h:433`](attention/dense_lightning_indexer_softmax_lse/op_kernel/dense_lightning_indexer_softmax_lse.h:433)

```cpp
queryCoreOffset = tndBIdxOffset + runInfo.gS1Idx * constInfo.mBaseSize * constInfo.headDim;
```

**分析**: `tndBIdxOffset` 为 `uint64_t`（line 430: `actualSeqQPrefixSum * constInfo.qHeadNum * constInfo.headDim`，其中 `actualSeqQPrefixSum` 为 `uint64_t`）。`gS1Idx` 为 `uint32_t`，`mBaseSize` 为 `uint32_t`，`headDim` 为 `uint64_t`。`uint32_t * uint32_t * uint64_t`：前两个乘法在 `uint32_t` 域，但 `gS1Idx * mBaseSize` 最大值约为 `(s1Size/8) * 1024`。如果 s1Size=131072, gSize=128: gS1Idx 最大 = 131072×128/512 = 32768。32768 × 1024 = 33,554,432（安全）。然后 × headDim(128, uint64_t) 提升为 uint64_t。安全。

**风险等级**: ✅ 安全（在 64GB 约束下中间结果不超 UINT32_MAX）

---

## 五、风险汇总

| 编号 | 算子 | 风险等级 | 文件 | 行号 | 描述 | 64GB可达性 |
|------|------|---------|------|------|------|-----------|
| R1 | QuantGroupedMatmulDequant | 🔴 高 | quant_grouped_matmul_dequant_base.h | 171 | `originM * originK` 溢出 | ✅ 可达 |
| R2 | QuantGroupedMatmulDequant | 🔴 高 | quant_grouped_matmul_dequant_base.h | 172 | `fracK * fracN * 32 * 16` 溢出 | ✅ 可达 |
| R3 | QuantGroupedMatmulDequant | 🔴 高 | quant_grouped_matmul_dequant_base.h | 182 | `originM * originN` 溢出 | ✅ 可达 |
| R4 | QuantGroupedMatmulDequant | 🔴 高 | quant_matmul_dequant_grouped.h | 132 | `originE * fracK * fracN * 16 * 32` 溢出 | ✅ 可达 |
| R5 | QuantGroupedMatmulDequant | 🔴 高 | quant_matmul_dequant_grouped.h | 134-136 | `originE * originN` 溢出 | ✅ 可达 |
| R6 | QuantGroupedMatmulDequant | 🟡 中 | quant_grouped_matmul_dequant_normal.h | 65 | workspace 大小溢出 | ✅ 可达 |
| R7 | QuantGroupedMatmulDequant | 🟡 中 | quant_grouped_matmul_dequant_normal.h | 217 | `fracMIdx * 16 * originK` 溢出 | ✅ 可达 |
| R8 | QuantGroupedMatmulDequant | 🟡 中 | quant_grouped_matmul_dequant_base.h | 91 | `i * originK` 溢出 | ✅ 可达 |
| R9 | BlockSparseAttentionGrad | 🔴 高 | block_sparse_attention_grad_tiling.cpp | 427 | BNSD `batch*heads*seq*dim` 溢出 | ✅ 可达 |
| R10 | BlockSparseAttentionGrad | 🔴 高 | block_sparse_attention_grad_kernel.h | 229 | TND `preQSeqLengths*heads*dim` 溢出 | ✅ 可达 |
| R11 | BlockSparseAttentionGrad | 🟡 中 | block_sparse_attention_grad_kernel.h | 370 | `batchBlocks` 溢出 | ❌ 不可达 |
| R12 | BlockSparseAttentionGrad | 🟡 中 | block_sparse_attention_grad_kernel.h | 399 | `maskOffset` 溢出 | ❌ 不可达 |
| R13 | DenseLightningIndexerGradKlLoss | 🔴 高 | dense_lightning_indexer_grad_kl_loss_base.h | 232 | `bSize*s2Size*n2*dSize` 溢出 | ✅ 可达 |
| R14 | DenseLightningIndexerGradKlLoss | ✅ 安全 | dense_lightning_indexer_grad_kl_loss_base.h | 224 | `n1Size*128*1024` 不溢出 | - |
| R15 | DenseLightningIndexerGradKlLoss | ✅ 安全 | dense_lightning_indexer_grad_kl_loss_base.h | 238 | `aicIdx * int64_t` 已提升 | - |
| R16 | DenseLightningIndexerGradKlLoss | 🔴 高 | dense_lightning_indexer_grad_kl_loss_tiling.cpp | 946 | Tiling侧 workspace 溢出 | ✅ 可达 |
| R17 | DenseLightningIndexerSoftmaxLse | ✅ 安全 | dense_lightning_indexer_softmax_lse.h | 203 | 乘积在安全范围内 | - |
| R18 | DenseLightningIndexerSoftmaxLse | ✅ 安全 | dense_lightning_indexer_softmax_lse.h | 209 | 已提升为 uint64_t | - |
| R19 | DenseLightningIndexerSoftmaxLse | ✅ 安全 | dense_lightning_indexer_softmax_lse.h | 433 | 中间结果不超 UINT32_MAX | - |

### 统计

| 风险等级 | 数量 |
|---------|------|
| 🔴 高 | 9 |
| 🟡 中 | 5 |
| ✅ 安全 | 5 |

---

## 六、通用修复建议

### 6.1 Tiling 侧

1. **在 tiling 侧增加乘积上限校验**：在 `SetTilingData` 或 `GetTilingData` 中，对 `originM * originK`、`originM * originN`、`originE * fracK * fracN * 512` 等关键乘积进行 `uint64_t` 域校验，超过 `UINT32_MAX` 时报错拦截。

2. **考虑将 tiling struct 中关键字段改为 `uint64_t`**：如 `originM`、`originN`、`originK`、`originE` 等，避免 kernel 侧类型收窄导致的溢出。

### 6.2 Kernel 侧

1. **所有 `SetGlobalBuffer` 的 size 参数**：确保使用 `static_cast<uint64_t>` 在乘法链起始位置进行类型提升。

2. **所有 GM 偏移计算**：使用 `uint64_t` 或 `int64_t` 类型，避免 `uint32_t` 乘法链。

3. **修复模式**：
```cpp
// 模式 1：乘法链起始位置加 static_cast<uint64_t>
SetGlobalBuffer(addr, static_cast<uint64_t>(tilingData->originM) * tilingData->originK);

// 模式 2：变量类型从 uint32_t 改为 uint64_t
uint64_t mOffset = static_cast<uint64_t>(fracMIdx) * NM_FRACTAL_INT8 * tilingData->originK;

// 模式 3：循环累加前确保操作数已提升
uint64_t offset = static_cast<uint64_t>(batchIdx) * batchBlocks + ...;
```

---

*报告生成时间: 2026-05-30*
*检查工具: code-review-int32-uint32 skill*
