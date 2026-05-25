# Embedding 算子 AICore 异常分析报告

## 文档信息

| 项目 | 内容 |
|------|------|
| 算子路径 | `/workspace/CANN/ops-nn/index/embedding` |
| 目标平台 | ascend950 (DAV_2201) |
| 问题现象 | 压测 aclnnEmbedding 接口时出现 AICore 异常 |
| 分析范围 | Embedding 算子完整调用链（含 GatherV2 子路径） |
| 生成日期 | 2026-05-21 |

---

## 一、算子概述

### 1.1 功能说明

Embedding 算子根据 `indices` 张量中的索引值，从 `weight`（形状为 `[N, D]`）的第一维度查找对应的嵌入向量，输出形状为 `[indices.shape..., D]`。

### 1.2 执行路径

算子存在三条执行路径，根据输入特征自动选择：

| 路径 | 入口条件 | Kernel 文件 |
|------|----------|-------------|
| GatherV2（通用） | 默认 fallback | `gather_v2/op_kernel/arch35/gather_v2_*.h` |
| SIMT TwoDim（自定义） | 2D weight + 小规模 | `embedding/op_kernel/arch35/embedding_simt_two_dim.h` |
| NoContiguous（自定义） | 非连续输入 + 2D | `embedding/op_kernel/arch35/embedding_simt_no_contiguous.h` |

路径选择逻辑位于 `op_api/aclnn_embedding.cpp:270-293`：

```
IsUseNoContiguous(weight, indices, out)?
  → Yes: CalNoContiguous → l0op::Embedding (自定义 NoContiguous kernel)
  → No:
      CheckHighperf(weight, indices)?
        → Yes: l0op::GatherV2WithImplMode (HIGH_PERFORMANCE 模式)
        → No:
            CheckEmbeddingKernel(weight, indices)?
              → Yes: l0op::Embedding (自定义 SIMT TwoDim kernel)
              → No: l0op::GatherV2 (通用路径) ← 本次分析重点
```

### 1.3 关键源文件索引

| 文件 | 功能 |
|------|------|
| `op_api/aclnn_embedding.cpp` | L2 入口，参数校验与路径分发 |
| `op_api/embedding.cpp` | L0 Embedding kernel 调用封装 |
| `op_kernel/embedding.cpp` | AICore kernel 入口 |
| `op_kernel/arch35/embedding_simt_two_dim.h` | SIMT TwoDim kernel 实现 |
| `op_kernel/arch35/embedding_simt_no_contiguous.h` | NoContiguous kernel 实现 |
| `op_host/arch35/embedding_tiling_simt.cpp` | SIMT TwoDim tiling 实现 |
| `op_host/arch35/embedding_no_contiguous_tiling.cpp` | NoContiguous tiling 实现 |
| `op_host/embedding_infershape.cpp` | 输出 shape 推导 |
| `../gather_v2/op_api/gather_v2.cpp` | L0 GatherV2 调用封装 |
| `../gather_v2/op_kernel/arch35/gather_v2_simt_two_dim.h` | GatherV2 SIMT TwoDim kernel |
| `../gather_v2/op_kernel/arch35/gather_v2_simd_two_dim.h` | GatherV2 SIMD TwoDim kernel |
| `../gather_v2/op_kernel/arch35/gather_v2.h` | GatherV2 通用 SIMT kernel |
| `../gather_v2/op_kernel/arch35/gather_v2_simd.h` | GatherV2 通用 SIMD kernel |
| `../gather_v2/op_kernel/arch35/gather_v2_after_gather_full_load.h` | GatherV2 FullLoad kernel |
| `../gather_v2/op_kernel/arch35/gather_v2_ga_all_load.h` | GatherV2 GaAllLoad kernel |
| `../gather_v2/op_host/arch35/gather_v2_tiling.cpp` | GatherV2 tiling 实现 |
| `../gather_v2/op_kernel/gather_v2_apt.cpp` | GatherV2 AICore kernel 入口 |

---

## 二、Embedding 自定义 Kernel 路径分析

### 2.1 SIMT TwoDim 路径

**Kernel 核心逻辑**（`embedding_simt_two_dim.h:55-68`）：

```cpp
INDICES_T indicesValue = indices[gatherI];
INDEX_SIZE_T indicesValueI = static_cast<INDEX_SIZE_T>(indicesValue);
INDEX_SIZE_T xIndex = indicesValueI * innerSize + innerI;
y[yIndex] = x[xIndex];
```

**问题：完全无索引保护**。当 `indicesValue` 为负值时，`static_cast` 转为无符号大数，导致 `xIndex` 远超 weight 显存范围，直接触发 AICore 访问违例。

### 2.2 NoContiguous 路径

**Kernel 核心逻辑**（`embedding_simt_no_contiguous.h:70-80`）：

```cpp
COM_T indicesVal = static_cast<COM_T>(indicesUb[gatherIdx - indicesBase]);
COM_T xIndex = indicesVal * xDim0Stride + innerIdx * xDim1Stride;
y[yIndex] = x[xIndex];
```

同样没有索引边界检查。

### 2.3 Host 层校验缺失

`aclnn_embedding.cpp` 的 `CheckParams` 函数（第121-135行）仅检查：
- 空指针
- 数据类型合法性
- 最大维度限制（8维）
- 输出与 indices 维度匹配关系

**完全没有检查 indices 值的范围合法性**，不校验是否在 `[0, weight.shape[0])` 范围内。

### 2.4 未实现的功能

`embedding_tiling_simt.h:119-120` 中声明了以下字段但从未使用：

```cpp
bool negativeIndexSupport_ = false;
bool supportOutOfBoundIndex_ = false;
```

`aclnn_embedding.cpp:39` 中定义了常量 `SUPPORT_OUT_OF_BOUND_INDEX = 2` 但从未使用。

表明负索引和越界索引的支持是未完成的功能，但算子未对非法输入做防御性处理。

---

## 三、GatherV2 路径深度分析（确认路径）

### 3.1 调用链路

```
aclnnEmbeddingGetWorkspaceSize
  ├─ l0op::Contiguous(weight)              // 非连续转连续
  ├─ l0op::Contiguous(indices)             // 非连续转连续
  ├─ l0op::GatherV2(weightContiguous, axis=0, indicesContiguous,
  │                   batchDims=0,
  │                   negativeIndexSupport=false)    ← 关键参数
  │    └─ GatherV2AiCore → gather_v2 kernel
  └─ l0op::ViewCopy(embeddingResult, out)  // 结果写回用户 tensor
```

**关键参数**：Embedding 调用 GatherV2 时固定传递 `negativeIndexSupport=false`（`aclnn_embedding.cpp:290`，使用默认参数）。

### 3.2 GatherV2 Tiling 路径选择

Embedding 场景下 weight 为 2D `[N, D]`，axis=0，batchDims=0，经过 `MargeAxis()` 后：
- `batchSize_=1, outerSize_=1, gatherDimSize_=N, gatherSize_=indicesSize, innerSize_=D(改进后)`

Tiling 路径优先级判断逻辑（`gather_v2_tiling.cpp:566-609`）：

| 优先级 | 路径 | Tiling 模式 | 条件 | Embedding 场景命中概率 |
|--------|------|-------------|------|----------------------|
| 1 | SimdTwoDim | `TILING_SIMD_TWO_DIM` | isTwoDim && innerSize*类型字节 >= 阈值 | D 较大时命中 |
| 2 | LastGather | `TILING_LAST_GATHER` | innerSize==1 且其他条件 | 几乎不命中 |
| 3 | GaAllLoad | `TILING_GA_ALL_LOAD` | 特殊 UB 条件 | 少数情况 |
| 4 | **SimtTwoDim** | `TILING_SIMT_TWO_DIM` | isTwoDim (batch=1, outer=1) | **最常见的 fallback** |
| 5 | AfterGdim | `TILING_AFTER_GDIM` | 复杂条件 | 被 SimtTwoDim 拦截 |
| 6 | Simd/Simt | `TILING_SIMD`/`TILING_SIMT` | 通用 | 被上层路径拦截 |

**典型压测场景会走 SimdTwoDim（大 D）或 SimtTwoDim（小 D）路径。**

### 3.3 各子路径索引保护机制分析

#### 3.3.1 SimtTwoDim 路径（最可疑）

**文件**：`gather_v2_simt_two_dim.h:59-78`

```cpp
// 完整的 GatherSimt 函数核心逻辑
INDICES_T indicesValue = indices[gatherI];
if constexpr(NIS) {              // NIS = negativeIndexSupport = false
    if (unlikely(indicesValue < 0)) {
        indicesValue += gatherDimSize;  // 不会执行！
    }
}
INDEX_SIZE_T indicesValueI = static_cast<INDEX_SIZE_T>(indicesValue);
INDEX_SIZE_T xIndex = indicesValueI * innerSize + innerI;   // ← 先计算地址（可能非法）
bool idxOutOfBound = indicesValue < 0 || indicesValueI >= gatherDimSize;
y[yIndex] = idxOutOfBound ? 0 : x[xIndex];                  // ← 再判断是否使用
```

**保护机制**：存在三元表达式判断，理论上非法索引不会写入结果。

**隐患**：
1. `x[xIndex]` 的地址在判断之前已经计算完成
2. 当 `indicesValue` 为负值时，`static_cast<uint32_t>(-1) = 4294967295`
3. `xIndex = 4294967295 * innerSize + innerI` → 极大值或溢出回绕
4. 在 NPU SIMT VF_CALL 模式下，编译器可能生成**投机加载指令**（speculative load）
5. 即使三元表达式最终选择了 `0`，投机加载产生的非法 GM 地址仍可能触发硬件 ECC 校验错误或地址越界异常

#### 3.3.2 通用 SIMT 路径

**文件**：`gather_v2.h:58-85`

```cpp
INDICES_T indicesValue = indices[indicesIndex];
if constexpr(NIS) {
    if (unlikely(indicesValue < 0)) {
        indicesValue += gatherDimSize;
    }
}
INDEX_SIZE_T indicesValueI = static_cast<INDEX_SIZE_T>(indicesValue);
INDEX_SIZE_T xIndex = (tmp1 * gatherDimSize + indicesValueI) * innerSize + innerI;
bool idxOutOfBound = indicesValue < 0 || indicesValueI >= gatherDimSize;
y[yIndex] = idxOutOfBound ? 0 : x[xIndex];
```

与 SimtTwoDim 路径存在**完全相同的问题**。

#### 3.3.3 SimdTwoDim 路径（保护更完善）

**文件**：`gather_v2_simd_two_dim.h:157-184`

```cpp
INDICES_T index = GetIndex(yIdx, indiceEndIdx);
if (tilingData_->negativeIndexSupport != 0) {  // = 0，不执行负索引补偿
    index = index < 0 ? index + tilingData_->gatherDimSize : index;
}
int64_t xIndex = index * tilingData_->innerSize;
int64_t offset = xIndex * tilingData_->dtypeSize;
if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
    CopyIn(xLocal[j * colsAlign], xGm_, offset, 1, ...);  // 安全路径
} else {
    Duplicate<int8_t>(xLocal[j * colsAlign], 0, ...);       // 填零，不访问 x
}
```

**保护机制**：`CopyIn`（GM→UB 的 DataCopy）在 `if` 分支内，只有合法索引才会执行。非法索引直接走 `Duplicate` 填零，**不会产生非法 GM 地址**。

#### 3.3.4 通用 SIMD 路径

**文件**：`gather_v2_simd.h:204-234`

与 SimdTwoDim 类似，`CopyIn` 在 `if (likely(index >= 0 && index < gatherDimSize_))` 分支内，保护完善。

#### 3.3.5 FullLoad 路径

**文件**：`gather_v2_after_gather_full_load.h:112-133`

```cpp
U indicesValueI = static_cast<U>(indicesValue);
U xIndex = indicesValueI * innerSize + innerI;
bool idxOutOfBound = indicesValue < 0 || indicesValueI >= gatherDimSize;
y[yIndex] = idxOutOfBound ? 0 : srcTensor[xIndex];  // srcTensor 是 UB 缓冲区
```

与 SIMT 路径相同的问题模式，且 `srcTensor` 是 UB 缓冲区，UB 空间有限，非法 xIndex 更容易越界。

**注意**：此路径在 Embedding 场景下被 SimtTwoDim 拦截，正常不会命中。

#### 3.3.6 GaAllLoad 路径

**文件**：`gather_v2_ga_all_load.h:420-473`

`FixIndicesVf` 函数会先将非法索引修正为 -1，然后统一 +1 并乘以 `aSizeAligned`，使非法索引指向 UB 中预初始化的零缓冲区。**保护机制最完善。**

**注意**：此路径在 Embedding 场景下极少命中。

### 3.4 保护机制对比总结

| 子路径 | 保护方式 | 是否先计算非法地址 | AICore 风险 |
|--------|----------|-------------------|------------|
| SimtTwoDim | 三元表达式事后判断 | **是** | **高** |
| 通用 SIMT | 三元表达式事后判断 | **是** | **高** |
| SimdTwoDim | if 分支，仅合法索引 CopyIn | 否 | 低 |
| 通用 SIMD | if 分支，仅合法索引 CopyIn | 否 | 低 |
| FullLoad | 三元表达式事后判断（UB） | **是** | **高** |
| GaAllLoad | FixIndices 预修正 | 否 | 低 |

---

## 四、根因分析

### 4.1 所有可能原因汇总

#### 原因 1：SIMT 路径投机加载非法地址（**最高概率**）

**问题位置**：
- `gather_v2_simt_two_dim.h:74-77`
- `gather_v2.h:81-84`

**机制**：SIMT kernel 先计算 `x[xIndex]` 地址（可能非法），再通过三元表达式判断是否使用结果。NPU SIMT VF_CALL 模式下编译器可能生成投机加载，非法 GM 地址触发硬件异常。

**触发条件**：indices 中包含负值或 >= gatherDimSize 的值。

**验证方法**：用全合法索引（`0 <= idx < N`）压测，如果不再 AICore 则确认是此原因。

#### 原因 2：Contiguous 操作产生非法数据

**问题位置**：`aclnn_embedding.cpp:274-278`

**机制**：当输入 tensor 的 stride 含有特殊值（如 stride=0 的广播 tensor），`l0op::Contiguous` 可能分配不足的 buffer 或拷贝不完整，导致后续 GatherV2 读取到错误的索引值。

**触发条件**：输入 indices 非连续且 stride 模式特殊。

#### 原因 3：yIndexBase 计算溢出导致 y 写越界

**问题位置**：`gather_v2_simt_two_dim.h:110`

```cpp
INDEX_SIZE_T yIndexBase = blockIdx * tilingData_->perCoreElements;
```

**机制**：当 `INDEX_SIZE_T = uint32_t` 且 `blockIdx * perCoreElements > UINT32_MAX` 时，yIndexBase 溢出回绕，导致 `y[yIndex]` 写入错误位置。

**触发条件**：超大规模 tensor，`ySize_` 在 `INT32_MAX` 边界附近。

#### 原因 4：ViewCopy 越界（非 GatherV2 本身）

**问题位置**：`aclnn_embedding.cpp:297`

**机制**：GatherV2 输出是按改进 dtype 分配的中间 tensor，用户提供的 `out` 按原始 dtype。如果 `out` 非连续或 shape/stride 不一致，ViewCopy 可能越界写入。AICore 错误可能在 ViewCopy 阶段触发。

**触发条件**：输出 tensor 非连续或 shape 异常。

#### 原因 5：XDtypeImprove 导致 innerSize 与 kernel 不一致

**问题位置**：`gather_v2_tiling.cpp:290`

```cpp
innerSize_ = innerSize_ / (XDtypeImprove() / ge::GetSizeByDataType(xDtype_));
```

**机制**：小字节数据类型（int8/uint8/bool）的 innerSize 可能被除以改进系数，导致 kernel 以更宽数据类型访问。如果 weight 的实际字节大小不满足对齐要求，可能产生非对齐访问。

**触发条件**：weight 为小字节类型且 innerSize 较小。

#### 原因 6：压测并发场景下 workspace 冲突

**问题位置**：`gather_v2_tiling.cpp:842-845`

```cpp
workspaceSize_ = 16 * 1024 * 1024;  // 固定 16MB
```

**机制**：多个 Embedding 算子并发执行时，workspace 内存可能被重叠分配（取决于框架调度策略），导致数据竞争。

**触发条件**：高并发压测。

#### 原因 7：极端 shape 下 Tiling 退化

**问题位置**：`gather_v2_tiling.cpp:455-460`

**机制**：当 `ySize_` 极小（如 1）时，`needCoreNum=1, perCoreElements=1, threadNum=2048`，2048 个线程中仅 1 个工作。某些硬件场景下 idle 线程的寄存器状态可能异常。

**触发条件**：极小规模输入。

### 4.2 根因概率排序

| 优先级 | 原因 | 概率 | 关键特征 |
|--------|------|------|----------|
| **1** | SIMT 路径投机加载非法地址 | **最高** | AICore ECC/地址异常，indices 含负值或越界值 |
| **2** | Contiguous 产生非法 indices 数据 | **高** | 输入 indices 非连续/特殊 stride |
| **3** | yIndexBase 溢出 | **中** | 超大规模 tensor（ySize > 2^32 边界附近） |
| **4** | ViewCopy 越界（非 GatherV2 本身） | **中** | 输出 tensor 非连续 |
| **5** | XDtypeImprove 导致不一致 | **低** | 特定小字节类型组合 |
| **6** | workspace 并发冲突 | **低** | 仅在并发压测时出现 |
| **7** | Tiling 退化 | **极低** | 极小规模输入 |

---

## 五、解决方案

### 5.1 快速排查步骤

#### 步骤 1：确认 AICore 错误类型

| 错误类型 | 可能原因 |
|----------|----------|
| ECC 错误 | 原因 1（非法地址访问） |
| DM (Data Movement) 错误 | 原因 3/4（写越界） |
| Synchronize 错误 | 原因 6（并发冲突） |

#### 步骤 2：确认 Tiling Key

在 `GatherV2TilingBase::GetTilingKey()`（`gather_v2_tiling.cpp:615`）中加日志打印 tiling key：

| Tiling Key 范围 | 子路径 | 风险等级 |
|----------------|--------|----------|
| `2000000001-2000000108` | SimtTwoDim | **高** |
| `1000000299` | SimdTwoDim | 低 |
| `1000000099` | 通用 Simd | 低 |
| `10000000000000000000+` | 通用 Simt | **高** |
| `1100000001-1100000108` | LastGather | 低 |
| `3000/3100` | GaAllLoad | 低 |
| `3000000000` | Empty | 无 |

#### 步骤 3：用合法索引验证

构造 indices 全部在 `[0, N)` 范围内的压测用例：
- 如果**不再 AICore** → 确认是**非法索引 + 投机加载**问题（原因 1）
- 如果**仍然 AICore** → 排查 Contiguous/ViewCopy/tiling overflow（原因 2-6）

#### 步骤 4：分离定位

在 `aclnnEmbeddingGetWorkspaceSize` 中分别对三步操作添加独立的 stream synchronize 和结果校验：
1. `l0op::Contiguous` 之后同步检查
2. `l0op::GatherV2` 之后同步检查
3. `l0op::ViewCopy` 之后同步检查

### 5.2 代码修复方案

#### 方案 A：修改 GatherV2 SIMT kernel 保护逻辑（推荐）

**目标**：先判断索引合法性，再计算地址，避免产生非法 GM 地址。

**修改文件**：`gather_v2_simt_two_dim.h`

```cpp
// ===== 修改前（当前代码，第 62-78 行）=====
for (INDEX_SIZE_T index = ...; index < currentCoreElements; ...) {
    INDEX_SIZE_T yIndex = yIndexBase + index;
    INDEX_SIZE_T gatherI = Simt::UintDiv(yIndex, m0, shift0);
    INDEX_SIZE_T innerI = yIndex - gatherI * innerSize;

    INDICES_T indicesValue = indices[gatherI];
    if constexpr(NIS) {
        if (unlikely(indicesValue < 0)) {
            indicesValue += gatherDimSize;
        }
    }
    INDEX_SIZE_T indicesValueI = static_cast<INDEX_SIZE_T>(indicesValue);
    INDEX_SIZE_T xIndex = indicesValueI * innerSize + innerI;
    bool idxOutOfBound = indicesValue < 0 || indicesValueI >= gatherDimSize;
    y[yIndex] = idxOutOfBound ? 0 : x[xIndex];
}

// ===== 修改后 =====
for (INDEX_SIZE_T index = ...; index < currentCoreElements; ...) {
    INDEX_SIZE_T yIndex = yIndexBase + index;
    INDEX_SIZE_T gatherI = Simt::UintDiv(yIndex, m0, shift0);
    INDEX_SIZE_T innerI = yIndex - gatherI * innerSize;

    INDICES_T indicesValue = indices[gatherI];
    if constexpr(NIS) {
        if (unlikely(indicesValue < 0)) {
            indicesValue += gatherDimSize;
        }
    }
    // 先判断再计算地址，避免投机加载非法地址
    if (indicesValue < 0 || static_cast<INDEX_SIZE_T>(indicesValue) >= gatherDimSize) {
        y[yIndex] = 0;
    } else {
        INDEX_SIZE_T indicesValueI = static_cast<INDEX_SIZE_T>(indicesValue);
        INDEX_SIZE_T xIndex = indicesValueI * innerSize + innerI;
        y[yIndex] = x[xIndex];
    }
}
```

**同步修改文件**：`gather_v2.h` 中通用 SIMT 的 `GatherSimt` 函数（第 58-85 行），采用相同模式修改。

#### 方案 B：在 Embedding L2 层传递 negativeIndexSupport=true

**修改文件**：`aclnn_embedding.cpp`

```cpp
// ===== 修改前（第 290 行）=====
embeddingResult = l0op::GatherV2(weightContiguous, EMBEDDING_DIM,
                                  indicesContiguous, uniqueExecutor.get());

// ===== 修改后 =====
embeddingResult = l0op::GatherV2(weightContiguous, EMBEDDING_DIM,
                                  indicesContiguous, uniqueExecutor.get(),
                                  0,    // batchDims = 0
                                  true); // negativeIndexSupport = true
```

**局限性**：仅解决负索引问题，无法解决正越界（index >= gatherDimSize），仍需方案 A 配合。

#### 方案 C：在 L2 层增加 indices clamp 操作

**修改文件**：`aclnn_embedding.cpp`

在 `l0op::Contiguous(indices)` 之后、`l0op::GatherV2` 之前，增加 indices 的 clamp 操作：

```cpp
// 新增：将 indices 限制在 [0, gatherDimSize) 范围内
int64_t gatherDimSize = weightContiguous->GetViewShape().GetDim(EMBEDDING_DIM);
auto indicesClamped = l0op::Clamp(indicesContiguous, 0, gatherDimSize - 1,
                                   uniqueExecutor.get());
// 用 indicesClamped 替代 indicesContiguous
embeddingResult = l0op::GatherV2(weightContiguous, EMBEDDING_DIM,
                                  indicesClamped, uniqueExecutor.get());
```

**优点**：在数据层面保证索引合法，不依赖 kernel 内部保护。
**缺点**：增加一次额外的算子调用，有性能开销。

#### 方案 D：强制走 SIMD 路径

**原理**：SIMD 路径的保护更完善（CopyIn 在 if 分支内），不会产生非法 GM 地址。

**修改方式**：在 GatherV2 tiling 中调整 `IsSimdTwoDim` 的阈值，使更多场景走 SimdTwoDim 而非 SimtTwoDim。

**修改文件**：`gather_v2_tiling.cpp`

```cpp
// 修改 IsSimdTwoDim() 的判断条件（第 551-559 行），降低阈值
bool Gatherv2TilingBase::IsSimdTwoDim() {
    bool isTwoDim = batchSize_ == 1 && outerSize_ == 1;
    bool isSimd = (innerSize_ * improveDtypeSize_ >= SIMD_TWO_DIM_THRES || ...);
    return isTwoDim && isSimd;
}
```

**局限性**：SIMD 路径有 UB 大小限制，不适用于所有规模。且修改 GatherV2 公共逻辑可能影响其他调用方。

#### 方案 E：排查非 GatherV2 组件

如果排查发现 AICore 错误不在 GatherV2 kernel 中，则分别检查：
1. `l0op::Contiguous` 是否对特殊 stride 输入产生错误结果
2. `l0op::ViewCopy` 是否对非连续输出写入越界

---

## 六、压测数据规范建议

为避免压测过程中因非法输入触发 AICore，建议在压测脚本中确保：

1. **indices 范围合法**：所有值 >= 0 且 < weight.shape[0]
2. **随机 indices 取模**：`indices = random_indices % weight.shape[0]`
3. **不含 NaN/Inf**：indices 中不包含浮点特殊值
4. **不含极大值**：indices 值不超过 INT32_MAX/INT64_MAX
5. **非连续输入验证**：如需测试非连续输入，stride 值合理且不为 0
6. **输出 tensor 匹配**：out 的 shape 为 `[indices.shape..., weight.shape[1]]`

---

## 七、附录

### 7.1 关键常量定义

| 常量 | 值 | 含义 |
|------|-----|------|
| `EMBEDDING_DIM` | 0 | Embedding 的 gather axis |
| `MAX_SUPPORT_DIM` | 8 | 最大支持维度数 |
| `WEIGHT_BYTE_BOUNDS` | 98304 | 全缓存模板阈值 |
| `SIMT_THRES` | 2048 | SIMT 内部大小阈值 |
| `SIMD_TWO_DIM_THRES` | 2048 | SIMD TwoDim 路径阈值 |
| `MAX_THREAD_NUM` | 2048 | SIMT 最大线程数 |
| `WORKSPACE_SIZE` | 16MB | 固定 workspace 大小 |
| `DCACHE_SIZE` | 128KB | 数据缓存大小 |

### 7.2 Tiling Key 编码规则

#### Embedding 自定义 kernel

| Tiling Key | 含义 |
|------------|------|
| `101-108` | NoContiguous, int32 索引, 1/2/4/8 字节数据 |
| `111-118` | NoContiguous, int64 索引, 1/2/4/8 字节数据 |
| `2000000001` | SIMT TwoDim, 1 字节数据, int32 索引 |
| `2000000002` | SIMT TwoDim, 2 字节数据, int32 索引 |
| `2000000004` | SIMT TwoDim, 4 字节数据, int32 索引 |
| `2000000008` | SIMT TwoDim, 8 字节数据, int32 索引 |

#### GatherV2 kernel

| Tiling Key | 含义 |
|------------|------|
| `1000000299` | SimdTwoDim |
| `2000000001-2000000108` | SimtTwoDim |
| `1100000001-1100000108` | LastGather |
| `3000/3100` | GaAllLoad |
| `1000000099` | 通用 Simd |
| `10000000000000000000+` | 通用 Simt |
| `3000000000` | Empty |

### 7.3 数据类型支持列表

#### weight (x) 支持的数据类型

DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16,
DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_BOOL, DT_DOUBLE,
DT_COMPLEX64, DT_COMPLEX32

#### indices 支持的数据类型

DT_INT32, DT_INT64
