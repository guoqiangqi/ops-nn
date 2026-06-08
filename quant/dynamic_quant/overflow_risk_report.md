# dynamic_quant 算子整数溢出风险分析报告

## 一、算子概述

dynamic_quant 算子实现动态量化功能，支持 perToken/perChannel/MoE 等多种量化模式。包含两条架构路径：
- **非arch35路径**（`__CCE_AICORE__ < 220` 或 `== 220`）：基类 [dynamic_quant_base.h](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/dynamic_quant_base.h) 使用 `uint64_t` 存储偏移量成员变量 → **基本安全**
- **arch35路径**（`__NPU_ARCH__ == 3510`）：基类 [dynamic_quant_regbase_base.h](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_base.h) 使用 `uint32_t` 存储偏移量成员变量 → **高风险**

**核心问题**：arch35 路径的 `DynamicQuantRegbaseBase` 基类将所有偏移量相关成员变量声明为 `uint32_t`，当 `rowLen × rowPerHeadCore` 超过 `UINT32_MAX(4,294,967,295)` 时发生溢出。

## 二、风险点详细分析

### 🔴 R1: lenHead/lenTail 乘法溢出（arch35 基类）

**文件**: [dynamic_quant_regbase_base.h:111](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_base.h#L111)

**代码片段**:
```cpp
// 第260-262行：成员变量声明
uint32_t blockIdx, sizeFloatLen, sizeHalfLen, outAlignLen, multiRowNum;
uint32_t rowPerHeadCore, rowPerTailCore;
uint32_t lenHead, lenTail, lenMultiRow, lenGMMultiRow, outLen;

// 第111行：InitCommonParams()
lenHead = rowPerHeadCore * tilingData_.rowLen;   // uint32_t × uint32_t → uint32_t
lenTail = rowPerTailCore * tilingData_.rowLen;   // uint32_t × uint32_t → uint32_t
```

**Tiling侧校验**: ❌ 无显式上限。[dynamic_quant_tiling_arch35.cpp:491](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_host/dynamic_quant_tiling_arch35.cpp#L491) 中 `rowLen` 直接从 `GetDim()` 赋值，无上限校验。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [4096, 1280000] → rowLen=1,280,000, rowNum=4096
- vectorCoreNum=120 → rowPerHeadCore = ceil(4096/120) = 35
- `lenHead = 35 × 1,280,000 = 44,800,000` ✅ 不溢出
- **触发场景**: x.shape = [4096, 1280000] 且 vectorCoreNum 较少时
  - rowPerHeadCore = ceil(4096/1) = 4096（单核场景）
  - `lenHead = 4096 × 1,280,000 = 5,242,880,000 > UINT32_MAX(4,294,967,295)`
  - 溢出后 = 5,242,880,000 - 4,294,967,296 = **947,912,704**（偏移错误）
- 64GB 显存可达性：FP16 下 4096×1,280,000 = 5.24B 元素 × 2B = **10.48GB** ✅ 可达

**后果**: `lenHead` 溢出后，所有基于 `lenHead` 的 GM 偏移计算全部错误，导致读取/写入错误的 GM 地址 → **内存越界，数据损坏**

**修复建议**:
```cpp
uint64_t lenHead, lenTail, lenMultiRow, lenGMMultiRow, outLen;
// 或在乘法处显式提升
lenHead = static_cast<uint64_t>(rowPerHeadCore) * tilingData_.rowLen;
```

---

### 🔴 R2: lenGMMultiRow 乘法溢出（arch35 基类）

**文件**: [dynamic_quant_regbase_base.h:161](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_base.h#L161)

**代码片段**:
```cpp
lenGMMultiRow = multiRowNum * tilingData_.rowLen;  // uint32_t × uint32_t → uint32_t
```

**Tiling侧校验**: ❌ 同 R1，无上限校验。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [8, 2147483648]（rowLen=2,147,483,648）
- multiRowNum=2
- `lenGMMultiRow = 2 × 2,147,483,648 = 4,294,967,296 > UINT32_MAX`
- 8×2.15B×2B ≈ 34GB ✅ 64GB 可达

**后果**: `lenGMMultiRow` 用于 `inGm[loopNum * lenGMMultiRow]` 等 GM 偏移，溢出后 DataCopy 读/写错误地址 → **内存越界**

**修复建议**: 同 R1，将 `lenGMMultiRow` 改为 `uint64_t`

---

### 🔴 R3: GM 缓冲区偏移 `blockIdx * lenHead` 溢出

**文件**: 多个 arch35 kernel 文件：
- [dynamic_quant_regbase_full_load.h:93](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_full_load.h#L93)
- [dynamic_quant_regbase_moe_full_load.h:104](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_full_load.h#L104)
- [dynamic_quant_regbase_large_shape_db.h:195](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_large_shape_db.h#L195)

**代码片段**:
```cpp
inGm.SetGlobalBuffer((__gm__ xDtype*)x + blockIdx * lenHead, lenHead);
// blockIdx(uint32_t) × lenHead(uint32_t) → uint32_t 溢出
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [8192, 1280000], vectorCoreNum=120
- rowPerHeadCore = 69, lenHead = 69 × 1,280,000 = 88,320,000
- blockIdx=49 → `49 × 88,320,000 = 4,327,680,000 > UINT32_MAX`
- 溢出后 = 4,327,680,000 - 4,294,967,296 = **32,712,704**
- 8192×1.28M×2B ≈ 20.97GB ✅ 64GB 可达

**后果**: GM 基地址偏移错误 → 读取其他核的数据或越界 → **数据损坏/内存越界**

**修复建议**:
```cpp
inGm.SetGlobalBuffer((__gm__ xDtype*)x + static_cast<uint64_t>(blockIdx) * lenHead, lenHead);
```

---

### 🔴 R4: `headCoreNum * lenHead` 尾核偏移溢出

**文件**: 多个 arch35 kernel：
- [dynamic_quant_regbase_full_load.h:103](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_full_load.h#L103)
- [dynamic_quant_regbase_moe_full_load.h:114](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_full_load.h#L114)

**代码片段**:
```cpp
inGm.SetGlobalBuffer(
    (__gm__ xDtype*)x + tilingData_.headCoreNum * lenHead
    + (blockIdx - tilingData_.headCoreNum) * lenTail, lenTail);
// headCoreNum(uint32_t) × lenHead(uint32_t) → uint32_t 溢出
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**:
- headCoreNum=96, lenHead=44,800,000 → `96 × 44,800,000 = 4,300,800,000 > UINT32_MAX`
- 溢出后 = 4,300,800,000 - 4,294,967,296 = **5,832,704**

**后果**: 尾核的 GM 基地址偏移错误 → **数据损坏/内存越界**

**修复建议**:
```cpp
inGm.SetGlobalBuffer(
    (__gm__ xDtype*)x + static_cast<uint64_t>(tilingData_.headCoreNum) * lenHead
    + static_cast<uint64_t>(blockIdx - tilingData_.headCoreNum) * lenTail, lenTail);
```

---

### 🔴 R5: `loopNum * lenGMMultiRow` GM 数据偏移溢出

**文件**: 多个 arch35 kernel：
- [dynamic_quant_regbase_full_load.h:134](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_full_load.h#L134)
- [dynamic_quant_regbase_moe_full_load.h:170](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_full_load.h#L170)
- [dynamic_quant_regbase_full_load.h:202](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_full_load.h#L202)

**代码片段**:
```cpp
DataCopyPad(inLocal, inGm[loopNum * lenGMMultiRow], copyParams, padParams);
// loopNum(int32_t) × lenGMMultiRow(uint32_t) → uint32_t 溢出

DataCopyPad(outGm[loopCount * lenGMMultiRow], yLocal, copyParams);
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [4096, 1280000], vectorCoreNum=1（单核）
- rowPerHeadCore = 4096, multiRowNum=4, loopCnt=1024
- lenGMMultiRow = 4 × 1,280,000 = 5,120,000
- `1023 × 5,120,000 = 5,237,760,000 > UINT32_MAX`
- 溢出后 = 5,237,760,000 - 4,294,967,296 = **942,792,704**
- 4096×1.28M×2B ≈ 10.48GB ✅ 64GB 可达

**后果**: DataCopy 的源/目标偏移错误 → **读写错误地址，数据损坏**

**修复建议**:
```cpp
DataCopyPad(inLocal, inGm[static_cast<uint64_t>(loopNum) * lenGMMultiRow], copyParams, padParams);
```

---

### 🔴 R6: MoE smoothOffset 乘法溢出

**文件**: 多个 arch35 MoE kernel：
- [dynamic_quant_regbase_moe_full_load.h:147](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_full_load.h#L147)
- [dynamic_quant_regbase_moe_full_load.h:212](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_full_load.h#L212)
- [dynamic_quant_regbase_moe_large_shape.h:338](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_large_shape.h#L338)
- [dynamic_quant_regbase_moe_large_shape_pertensor.h:375](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_large_shape_pertensor.h#L375)
- [dynamic_quant_regbase_moe_large_shape_pertensor.h:480](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_large_shape_pertensor.h#L480)

**代码片段**:
```cpp
uint32_t smoothOffset = smoothIndex * tilingData_.rowLen;
// smoothIndex(uint32_t) × rowLen(uint32_t) → uint32_t 溢出
```

**Tiling侧校验**: ❌ 无上限校验。smoothIndex 来自 group_index 张量，其值由用户输入决定。

**触发举例**: FP16 输入，MoE 场景。
- x.shape = [4096, 1280000], groupNum=8
- smoothIndex 最大可达 rowNum-1 = 4095
- `4095 × 1,280,000 = 5,241,600,000 > UINT32_MAX`
- 溢出后 = 5,241,600,000 - 4,294,967,296 = **946,632,704**
- 4096×1.28M×2B ≈ 10.48GB ✅ 64GB 可达

**后果**: smooth scale 读取偏移错误 → 量化结果错误 → **数据损坏**

**修复建议**:
```cpp
uint64_t smoothOffset = static_cast<uint64_t>(smoothIndex) * tilingData_.rowLen;
```

---

### 🔴 R7: Perchannel tiling→kernel 类型收窄（int64_t → uint32_t）

**文件**: 多个 perchannel kernel：
- [dynamic_quant_regbase_perchannel_full_load.h:139-141](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_full_load.h#L139-L141)
- [dynamic_quant_regbase_perchannel_recompute.h:243-248](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_recompute.h#L243-L248)
- [dynamic_quant_regbase_perchannel_split_m.h:193-198](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_split_m.h#L193-L198)

**代码片段**:
```cpp
// tiling struct 中 mLen/nLen 为 int64_t
int64_t mLen;
int64_t nLen;
int64_t nBlockSize;

// kernel 成员变量为 uint32_t
uint32_t mLen_ = 0;
uint32_t nLen_ = 0;
uint32_t nBlockSize_ = 0;

// 赋值时隐式收窄
mLen_ = tilingData->mLen;       // int64_t → uint32_t 截断
nLen_ = tilingData->nLen;       // int64_t → uint32_t 截断
nBlockSize_ = tilingData->nBlockSize; // int64_t → uint32_t 截断
```

**Tiling侧校验**: ❌ tiling 侧 `mLen`/`nLen` 直接从 shape 维度获取，仅校验 >0，无上限校验。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [1, 4294967296, 2] → mLen=4,294,967,296
- `mLen_ = 0`（截断）→ 后续所有偏移计算全部错误
- 4.29B×2×2B ≈ 17.2GB ✅ 64GB 可达

**后果**: mLen/nLen 截断后，所有基于这些值的偏移计算全部错误 → **内存越界，数据损坏**

**修复建议**: 将 kernel 侧 `mLen_`/`nLen_`/`nBlockSize_` 等改为 `int64_t` 或 `uint64_t`

---

### 🔴 R8: Perchannel 偏移乘法链溢出

**文件**: 多个 perchannel kernel：
- [dynamic_quant_regbase_perchannel_full_load.h:178](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_full_load.h#L178)
- [dynamic_quant_regbase_perchannel_split_m.h:308](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_split_m.h#L308)
- [dynamic_quant_regbase_perchannel_split_m.h:585-586](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_split_m.h#L585-L586)

**代码片段**:
```cpp
// full_load: 第178行
uint64_t xOffset = batchBlockIdx * batchBlockSize_ * nLen_ * mLen_ + nBlockIdx * nBlockSize_;
// 全部在 uint32_t 域计算，中间结果溢出后才赋给 uint64_t

// split_m: 第308行
uint64_t xOffset = bIdx * nLen_ * mLen_ + mIdx * mBlockSize_ * nLen_ + nIdx * nBlockSize_;
// bIdx(uint32_t) × nLen_(uint32_t) × mLen_(uint32_t) → uint32_t 溢出
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [4, 65536, 65536] → mLen=65536, nLen=65536, totalBatchLen=4
- `nLen_ * mLen_ = 65536 × 65536 = 4,294,967,296 > UINT32_MAX`
- 溢出后 = 0 → `xOffset = bIdx * 0 + ... = nBlockIdx * nBlockSize_`
- 4×65536×65536×2B ≈ 34.4GB ✅ 64GB 可达

**后果**: 偏移计算错误 → 读写错误的 GM 地址 → **内存越界，数据损坏**

**修复建议**:
```cpp
uint64_t xOffset = static_cast<uint64_t>(batchBlockIdx) * batchBlockSize_ * nLen_ * mLen_
                 + static_cast<uint64_t>(nBlockIdx) * nBlockSize_;
```

---

### 🔴 R9: Perchannel outBufferSize_ 乘法溢出

**文件**:
- [dynamic_quant_regbase_perchannel_full_load.h:154-156](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_full_load.h#L154-L156)
- [dynamic_quant_regbase_perchannel_recompute.h:265-267](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_recompute.h#L265-L267)

**代码片段**:
```cpp
uint32_t outBufferSize_ = 0;
outBufferSize_ = batchBlockSize_ * mLen_ * nBlockSize_;  // uint32_t × uint32_t × uint32_t
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**: FP16 输入，perchannel full_load。
- batchBlockSize=1, mLen=65536, nBlockSize=65536
- `outBufferSize_ = 1 × 65536 × 65536 = 4,294,967,296 > UINT32_MAX`
- 溢出后 = 0 → InitBuffer 分配 0 字节缓冲区 → 后续写入越界

**后果**: UB 缓冲区分配大小错误（0字节）→ 后续 DataCopy 写入越界 → **UB 内存越界，硬件异常**

**修复建议**: 将 `outBufferSize_` 改为 `uint64_t`

---

### 🟡 R10: MoE baseRow 溢出（int32_t）

**文件**: 多个 arch35 MoE kernel：
- [dynamic_quant_regbase_full_load.h:422](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_full_load.h#L422)
- [dynamic_quant_regbase_moe_full_load.h:459](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_moe_full_load.h#L459)

**代码片段**:
```cpp
int32_t baseRow = 0;
baseRow = blockIdx * rowPerHeadCore;  // uint32_t × uint32_t → 隐式转 int32_t
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**: 需 rowNum > INT32_MAX，64GB 下不可达（需 512GB+）。

**后果**: baseRow 溢出为负数后，scaleGm/offsetGm 偏移为负 → **内存越界**

**修复建议**: 将 `baseRow` 改为 `int64_t` 或 `uint64_t`

---

### 🟡 R11: Perchannel recompute xShift 溢出

**文件**: [dynamic_quant_regbase_perchannel_recompute.h:104](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_perchannel_recompute.h#L104)

**代码片段**:
```cpp
uint32_t xShift = mBlockSize_ * nLen_;  // uint32_t × uint32_t → uint32_t
xOffset += xShift;  // 循环累加
```

**Tiling侧校验**: ❌ 无上限校验。但 mBlockSize_ 受 UB 大小约束。

**触发举例**: 极端场景 nLen=8,388,608(8M), mBlockSize=512 → `512 × 8,388,608 = 4,294,967,296 > UINT32_MAX`。但 512×8M×2B = 8GB 远超 UB 容量，实际不会出现。

**修复建议**: 将 `xShift` 改为 `uint64_t`

---

### 🟡 R12: Tiling 侧 rowLen 隐式截断（int64_t → uint32_t）

**文件**: [dynamic_quant_tiling_arch35.cpp:491](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_host/dynamic_quant_tiling_arch35.cpp#L491)

**代码片段**:
```cpp
rowLen = xShape->GetStorageShape().GetDim(xShape->GetStorageShape().GetDimNum() - 1);
// GetDim() 返回 int64_t，rowLen 是 uint32_t → 隐式截断
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**: x.shape = [4, 5000000000]（rowLen=5,000,000,000）→ 截断为 `705,032,704`。4×5B×2B ≈ 37.3GB ✅ 64GB 可达。

**后果**: rowLen 截断后，tiling 参数和 kernel 计算全部错误 → **全局数据损坏**

**修复建议**: 增加上限校验或将 `rowLen` 改为 `int64_t`

---

### 🟡 R13: Tiling 侧 rowNum 隐式截断（uint64_t → uint32_t）

**文件**: [dynamic_quant_tiling_arch35.cpp:499](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_host/dynamic_quant_tiling_arch35.cpp#L499)

**代码片段**:
```cpp
uint64_t tempHeadCoreNum = 1;
for (size_t i = 0; i < dimNum; i++) {
    tempHeadCoreNum *= xShape->GetStorageShape().GetDim(i);
}
rowNum = tempHeadCoreNum;  // uint64_t → uint32_t 隐式截断
```

**Tiling侧校验**: ❌ 无上限校验。

**触发举例**: x.shape = [65536, 65536, 2] → `tempHeadCoreNum = 8,589,934,592` → 截断为 `0`。65536×65536×2×2B ≈ 16GB ✅ 64GB 可达。

**后果**: rowNum 截断后，coreNum、rowPerHeadCore 等全部错误 → **全局数据损坏**

**修复建议**: 增加上限校验，或将 `rowNum` 改为 `uint64_t`

---

### 🟡 R14: 非arch35 DynamicQuantSingleRow 偏移溢出

**文件**: [dynamic_quant_single_row.h:54-55](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/dynamic_quant_single_row.h#L54-L55), [第117行](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/dynamic_quant_single_row.h#L117)

**代码片段**:
```cpp
uint32_t blkRowOffset_ = 0;
uint32_t maxHandleNum_ = 0;

blkRowOffset_ = blockIdx_ * tilingD_->rowPerHeadCore;  // uint32_t × uint32_t
inGm.SetGlobalBuffer((__gm__ xDtype*)x + blkRowOffset_ * tilingD_->rowLen);  // uint32_t × uint32_t
maxHandleNum_ = tilingD_->multiRowNumHeadCore * tilingD_->rowLen;  // uint32_t × uint32_t
```

**Tiling侧校验**: ⚠️ 非arch35 tiling 有 `rowLen > maxUbLen` 校验，但非绝对上限。

**触发举例**: FP16 输入，64GB 显存。
- x.shape = [4096, 1280000], vectorCoreNum=120
- blockIdx_=119 → `blkRowOffset_ = 119 × 35 = 4165`
- `blkRowOffset_ × rowLen = 4165 × 1,280,000 = 5,331,200,000 > UINT32_MAX`
- 溢出后 = 5,331,200,000 - 4,294,967,296 = **1,036,232,704**
- 4096×1.28M×2B ≈ 10.48GB ✅ 64GB 可达

**后果**: GM 基地址偏移错误 → **内存越界，数据损坏**

**修复建议**: 将 `blkRowOffset_` 和 `maxHandleNum_` 改为 `uint64_t`

---

## 三、安全项确认

| 编号 | 检查项 | 文件 | 结论 |
|------|--------|------|------|
| S1 | 非arch35 DynamicQuantBase 基类 | dynamic_quant_base.h | ✅ 所有偏移量成员为 uint64_t |
| S2 | Arch35 large_shape_db 行内偏移 | dynamic_quant_regbase_large_shape_db.h | ✅ 使用 int64_t（但核间偏移仍不安全，见R3） |

## 四、[4096, 1280000] Shape 综合触发分析

| 路径 | 风险 | 是否触发 |
|------|------|---------|
| PerToken (non-arch35) | offsetBase = i * rowLen | ✅ 安全（基类 uint64_t） |
| Large Shape (non-arch35) | offsetBase = i * rowLen | ✅ 安全（基类 uint64_t） |
| MOE (non-arch35) | smoothOffset = smoothIndex * rowLen | ✅ 安全（基类 uint64_t） |
| PerChannel Full Load (arch35) | xOffset = batchBlockIdx * batchBlockSize_ * nLen_ * mLen_ | 🔴 **溢出** |
| PerChannel Recompute (arch35) | xStartOffset = batchIndex * mLen_ * nLen_ | 🔴 **溢出** |
| PerChannel Split M (arch35) | xOffset = bIdx * nLen_ * mLen_ | 🔴 **溢出** |
| Full Load (arch35) | blockIdx * lenHead | 🟡 边界安全（多核时安全） |
| SingleRow (non-arch35) | blkRowOffset_ * rowLen | 🔴 **溢出** |

**具体数值**:
- `nLen = 1280000`, `mLen = 4096`
- `nLen * mLen = 5,242,880,000 > 4,294,967,295 (UINT32_MAX)`
- 64GB 显存下输入 tensor 大小 = `4096 * 1280000 * 2` ≈ **9.6 GB → 完全可达**

## 五、风险汇总表

| 编号 | 风险等级 | 文件 | 问题描述 | 64GB可达 |
|------|---------|------|---------|----------|
| R1 | 🔴高 | regbase_base.h:111 | `lenHead = rowPerHeadCore * rowLen` uint32溢出 | ✅ |
| R2 | 🔴高 | regbase_base.h:161 | `lenGMMultiRow = multiRowNum * rowLen` uint32溢出 | ✅ |
| R3 | 🔴高 | 多个arch35 kernel | `blockIdx * lenHead` GM偏移溢出 | ✅ |
| R4 | 🔴高 | 多个arch35 kernel | `headCoreNum * lenHead` 尾核偏移溢出 | ✅ |
| R5 | 🔴高 | 多个arch35 kernel | `loopNum * lenGMMultiRow` 数据偏移溢出 | ✅ |
| R6 | 🔴高 | 5个MoE kernel | `smoothIndex * rowLen` smooth偏移溢出 | ✅ |
| R7 | 🔴高 | 3个perchannel kernel | tiling int64→kernel uint32 类型收窄 | ✅ |
| R8 | 🔴高 | 3个perchannel kernel | 偏移乘法链 `bIdx*nLen_*mLen_` uint32溢出 | ✅ |
| R9 | 🔴高 | 2个perchannel kernel | `outBufferSize_ = batchBlockSize_*mLen_*nBlockSize_` 溢出 | ✅ |
| R10 | 🟡中 | 4个MoE kernel | `baseRow = blockIdx*rowPerHeadCore` int32溢出 | ❌ |
| R11 | 🟡中 | perchannel_recompute.h:104 | `xShift = mBlockSize_*nLen_` uint32溢出 | ❌ |
| R12 | 🟡中 | tiling_arch35.cpp:491 | `rowLen` int64→uint32 隐式截断 | ✅ |
| R13 | 🟡中 | tiling_arch35.cpp:499 | `rowNum` uint64→uint32 隐式截断 | ✅ |
| R14 | 🟡中 | single_row.h:54-55 | `blkRowOffset_*rowLen` uint32偏移溢出 | ✅ |

## 六、根因分析与统一修复建议

### 根因

arch35 路径的 `DynamicQuantRegbaseBase` 基类将偏移量成员变量统一声明为 `uint32_t`，而非 arch35 路径的 `DynamicQuantBase` 使用 `uint64_t`。这是所有 🔴高风险问题的根因。

### 统一修复方案

**方案一（推荐）**：将 [dynamic_quant_regbase_base.h](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_base.h) 中偏移量相关成员变量从 `uint32_t` 改为 `uint64_t`：

```cpp
// 修改前（第260-264行）:
uint32_t blockIdx, sizeFloatLen, sizeHalfLen, outAlignLen, multiRowNum;
uint32_t rowPerHeadCore, rowPerTailCore;
uint32_t lenHead, lenTail, lenMultiRow, lenGMMultiRow, outLen;
uint32_t outLenHead, outLenTail, originOutSize;
uint32_t loopCnt = 0;
uint32_t remainRow = 0;

// 修改后:
uint64_t blockIdx, sizeFloatLen, outAlignLen, multiRowNum;
uint64_t rowPerHeadCore, rowPerTailCore;
uint64_t lenHead, lenTail, lenMultiRow, lenGMMultiRow, outLen;
uint64_t outLenHead, outLenTail, originOutSize;
uint64_t loopCnt = 0;
uint64_t remainRow = 0;
```

**方案二（perchannel 专用）**：将 perchannel kernel 中的 `mLen_`/`nLen_`/`nBlockSize_` 等从 `uint32_t` 改为 `int64_t`，与 tiling struct 中的类型保持一致。

**Tiling 侧补充**：在 [dynamic_quant_tiling_arch35.cpp](file:///d:/project/gitcode/ops-nn/quant/dynamic_quant/op_host/dynamic_quant_tiling_arch35.cpp) 的 `CalculateCoreNum()` 中增加 `rowLen` 和 `rowNum` 的上限校验。
