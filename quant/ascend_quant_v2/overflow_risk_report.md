# ascend_quant_v2 算子整数溢出风险分析报告

## 一、算子概述

ascend_quant_v2 算子实现 Ascend 量化功能，支持 perTensor/perChannel/perHead 三种量化模式，以及 NZ 格式输入。包含两条执行路径：
- **非Regbase路径**：使用 `AscendQuantV2TilingData`（部分字段为 uint32_t/int32_t）
- **Regbase路径**：使用 `QuantizeTilingData`（所有字段均为 int64_t）

## 二、Tiling 数据结构类型对照

| 字段 | 非Regbase路径 | Regbase路径 | Kernel侧使用类型 |
|------|------|------|------|
| numCore | **uint32_t** | int64_t | uint32_t→隐式提升int64_t |
| blockAxis | **int32_t** | int64_t | int32_t |
| ubAxis | **int32_t** | int64_t | int32_t |
| dim0/dim1/dim2 | int64_t | int64_t | int64_t |
| blockUnion/Factor/TailFactor | int64_t | int64_t | int64_t |
| baseN/baseLen | int64_t | int64_t | int64_t |

## 三、风险点详细分析

### 🟡 R1: GetXInCopyParams 中 srcStride 隐式截断为 uint32_t

**文件**: [ascend_quant_v2.h:118-119](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_kernel/ascend_quant_v2.h#L118-L119)

**代码片段**:
```cpp
if (lastDimLen > xLen) {
    copyParams.srcStride = (lastDimLen - xLen) * sizeof(T);  // int64_t → uint32_t 隐式截断
} else {
    copyParams.srcStride = 0;
}
```

**同类位置**: [ascend_quant_v2.h:113-114](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_kernel/ascend_quant_v2.h#L113-L114) (dstStride), [ascend_quant_v2.h:138-148](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_kernel/ascend_quant_v2.h#L138-L148) (GetOutCopyParams)

**Tiling侧校验情况**: ❌ 无显式上限校验。`dim1` 由 `MergeInputShape` 计算得到，tiling 侧未对 dim1 的最大值做任何限制检查。

**触发举例**:
- 假设 FP32 输入，perChannel 模式，x.shape = `[1, 1,100,000,000]`（1.1亿列）
- 64GB 显存下：`1 * 1.1e8 * 4 = 440MB`，完全可达
- `lastDimLen = dim1 = 1,100,000,000`，`xLen = baseLen ≈ 128`
- `srcStride = (1,100,000,000 - 128) * 4 = 4,399,999,488 > UINT32_MAX(4,294,967,295)` → **溢出！**
- 溢出后值 = `4,399,999,488 - 4,294,967,296 = 105,032,192`
- **关键缓解因素**：当 `dim1` 极大时，tiling 会设 `baseN_=1`，此时 `blockCount=1`，硬件不使用 srcStride，因此**实际不会导致数据错误**

**后果**: 若未来代码重构使 blockCount > 1 时使用此 srcStride，将导致源地址跨步错误，读取错误数据

**修复建议**:
```cpp
int64_t srcStrideVal = (lastDimLen - xLen) * sizeof(T);
if (srcStrideVal > UINT32_MAX) {
    copyParams.srcStride = 0;  // blockCount=1 时 stride 无意义
} else {
    copyParams.srcStride = static_cast<uint32_t>(srcStrideVal);
}
```

---

### 🟡 R2: GetOutCopyParams 中 dstStride/srcStride 隐式截断

**文件**: [ascend_quant_v2.h:138-148](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_kernel/ascend_quant_v2.h#L138-L148)

**代码片段**:
```cpp
if (lastDimLen > yLen) {
    if (ORIG_DTYPE_Y == DT_INT4) {
        copyParams.dstStride = (lastDimLen - yLen) * sizeof(int8_t) / INT4_NUMS_IN_INT8_SPACE;
    } else {
        copyParams.dstStride = (lastDimLen - yLen) * sizeof(int8_t);  // int64_t → uint32_t
    }
} else {
    copyParams.dstStride = 0;
}
if (runTilingData.baseLen > yLenReal) {
    copyParams.srcStride = (runTilingData.baseLen - yLenReal) * sizeof(int8_t) / BLOCK_SIZE;
} else {
    copyParams.srcStride = 0;
}
```

**Tiling侧校验情况**: ❌ 无。`lastDimLen = dim1` 无上限校验。

**触发举例**: 与 R1 同理，`dstStride = (dim1 - yLen) * 1`，当 dim1 > 4,294,967,295 + yLen 时溢出。对于 int8 输出：dim1 需 > ~43亿才溢出，64GB 下 `43亿 * 1字节 = 4.3GB`，**可达**。但与 R1 相同的缓解因素：dim1 极大时 baseN_=1，dstStride 不被硬件使用。

**后果**: 同 R1，当前不会触发实际错误，但属于潜在风险

**修复建议**: 同 R1，增加溢出保护或改用安全类型

---

### 🟡 R3: NZ 路径缺少 K 维度对 16 整除的校验

**文件**: [ascend_quant_v2_nz.h:80-81](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_kernel/ascend_quant_v2_nz.h#L80-L81)

**代码片段**:
```cpp
int64_t kloop = K / 16 / needCoreNum;
int64_t tail = K - 16 * needCoreNum * kloop;
```

**Tiling侧校验情况**: ❌ 无。[ascend_quant_v2_tiling.cpp:533](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_host/ascend_quant_v2_tiling.cpp#L533) 中 `needCoreNum_ = K_ / length` 仅做整除截断，未校验 K 是否为 16 的倍数。

**触发举例**:
- 假设 NZ 格式输入，K = 17（非 16 的倍数）
- `needCoreNum = 17 / 16 = 1`
- `kloop = 17 / 16 / 1 = 1`
- `tail = 17 - 16 * 1 * 1 = 1`
- 内层循环偏移计算可能出现 UB 越界

**后果**: NZ 格式下 K 非 16 整数倍时，偏移计算错误，可能导致 UB 越界或 GM 越界读取

**修复建议**:
```cpp
if (K_ % length != 0) {
    OP_LOGE(context_->GetNodeName(), "K must be multiple of 16 for NZ format, got K=%ld", K_);
    return ge::GRAPH_FAILED;
}
```

---

### 🟡 R4: NZ 路径 nloop 计算缺少整除校验

**文件**: [ascend_quant_v2_nz.h:86](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_kernel/ascend_quant_v2_nz.h#L86)

**代码片段**:
```cpp
int64_t nloop = E * N / 64;  // 若 E*N 不是 64 的倍数，尾数丢失
```

**Tiling侧校验情况**: ❌ 无。`CalcTilingNz` 中未校验 `E * N` 是否为 64 的倍数。

**触发举例**:
- E=1, N=65 → nloop = 65/64 = 1，剩余 1 个元素未被处理

**后果**: 尾部数据未被量化，输出部分数据缺失

**修复建议**:
```cpp
int64_t nloop = E * N / 64;
int64_t nloopTail = (E * N) % 64;
// 增加 tail 处理逻辑，或在 tiling 侧校验 E*N 必须为 64 的倍数
```

---

### 🟡 R5: Tiling 侧缺少 shape 维度上限校验（防御性编程缺失）

**文件**: [ascend_quant_v2_tiling.cpp:227-260](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_host/ascend_quant_v2_tiling.cpp#L227-L260) (MergeInputShape)

**代码片段**:
```cpp
if (isPerTensor_) {
    for (size_t idx = 0; idx < input.GetDimNum() - 1; ++idx) {
        shape1 = shape1 * input.GetDim(idx);  // 连乘无溢出检查
    }
}
```

**Tiling侧校验情况**: ❌ 无显式上限校验。

**触发举例**: 假设 8 维输入 `[256, 256, 256, 256, 256, 256, 256, 256]`，perTensor 模式，`shape1 = 256^7 ≈ 7.2e16`，再乘 256 后 `1.84e19 > INT64_MAX` → int64_t 溢出。但 64GB 显存下 `256^8 * 2字节 = 36PB`，**不可达**。

**后果**: 若框架未做充分校验且用户构造极端 shape，MergeInputShape 连乘溢出导致 dim1 为负值或错误值

**修复建议**:
```cpp
if (shape1 > INT64_MAX / input.GetDim(idx)) {
    OP_LOGE(context_->GetNodeName(), "merged shape overflow, dim1 would exceed int64_t max");
    return ge::GRAPH_FAILED;
}
shape1 = shape1 * input.GetDim(idx);
```

---

### 🟡 R6: NZ 路径 offset_n = K * i * 64 大 shape 下潜在溢出

**文件**: [ascend_quant_v2_nz.h:90](file:///d:/project/gitcode/ops-nn/quant/ascend_quant_v2/op_kernel/ascend_quant_v2_nz.h#L90)

**代码片段**:
```cpp
int64_t offset_n = K * i * 64;
```

**Tiling侧校验情况**: ❌ 无。E/K/N 无上限校验。

**分析**: 在 64GB 显存约束下，`K * nloop * 64 ≈ E * K * N ≤ 1.6e10`（FP32），远小于 INT64_MAX。**当前安全**。

**后果**: 若未来硬件显存大幅增加（如 TB 级），此偏移可能溢出

**修复建议**: 无需立即修复，但建议在 tiling 侧增加 `E * K * N` 的上限校验作为防御

---

## 四、安全项确认

| 编号 | 检查项 | 文件 | 结论 |
|------|--------|------|------|
| S1 | Kernel 侧 gmXOffset_ 偏移计算（PerChannel/PerTensor） | ascend_quant_v2_fp16.h:60, fp32.h:57, bf16.h:57 | ✅ 全 int64_t 乘法链，安全 |
| S2 | Kernel 侧 gmXOffset_ 偏移计算（PerHead 四重乘积） | ascend_quant_v2_fp32.h:475 | ✅ int64_t 域，安全 |
| S3 | Kernel 侧 CopyXAndCompute 中 xoffset 累加 | ascend_quant_v2_fp16.h:94 | ✅ int64_t，安全 |
| S4 | Tiling→Kernel 类型收窄（Regbase路径） | QuantizeTilingData 全 int64_t | ✅ 无收窄 |
| S5 | blockIdx_ 存储为 int32_t | 各 kernel 类 | ✅ NPU核心数 < 1000 |
| S6 | DataCopyExtParams blockLen 隐式赋值 | ascend_quant_v2.h:111 | ✅ 受 UB 约束 |
| S7 | DataCopyExtParams blockCount 隐式赋值 | ascend_quant_v2.h:110 | ✅ 受 UB 约束 |
| S8 | CalcPerHeadUBFactor 中 shape1 * shape2 | ascend_quant_v2_tiling.cpp:615 | ✅ int64_t 域，安全 |

## 五、[4096, 1280000] Shape 专项分析

以 FP16 输入 x.shape = `[4096, 1280000]` 为例：

| 参数 | 值 | 计算过程 |
|------|-----|---------|
| 总元素数 | 5,242,880,000 (≈5.2e9) | 4096 × 1,280,000 |
| 总显存 | 10.5 GB | 5.2e9 × 2 bytes |
| perChannel dim0 | 4096 | 合轴后 shape0 |
| perChannel dim1 | 1,280,000 | 合轴后 shape1 |
| perTensor dim1 | 5,242,880,000 | 4096 × 1,280,000 |
| gmXOffset_ (perChannel, blockIdx=4095) | 5,241,600,000 | 4095 × 1 × 1,280,000 ✅ |
| srcStride (perChannel, FP16) | 2,559,744 | (1,280,000 - 128) × 2 ✅ |
| srcStride (perChannel, FP32) | 5,119,488 | (1,280,000 - 128) × 4 ✅ |
| srcStride (perTensor, FP32) | **20,971,519,488** | (5,242,880,000 - 128) × 4 → **溢出** (但 baseN=1 不使用) |

**结论**: perChannel 模式下所有计算安全。perTensor 模式下 srcStride 溢出但因 baseN_=1 不被硬件使用。

## 六、风险汇总表

| 编号 | 风险描述 | 风险等级 | 64GB下可达 | 当前实际影响 |
|------|---------|---------|-----------|------------|
| R1 | GetXInCopyParams srcStride 隐式截断 uint32_t | 🟡 中 | ✅ 可达（perTensor+大dim1） | 低（baseN=1时不使用stride） |
| R2 | GetOutCopyParams dstStride 隐式截断 uint32_t | 🟡 中 | ✅ 可达 | 低（同R1） |
| R3 | NZ路径 K 非16倍数无校验 | 🟡 中 | ✅ 可达 | 中（可能导致数据错误） |
| R4 | NZ路径 nloop 整除丢失尾数 | 🟡 中 | ✅ 可达 | 中（尾部数据丢失） |
| R5 | MergeInputShape 连乘无溢出检查 | 🟡 中 | ❌ 不可达（需PB级显存） | 低（防御性缺失） |
| R6 | NZ offset_n = K*i*64 潜在溢出 | 🟡 中 | ❌ 不可达（受64GB约束） | 低 |

## 七、修复优先级建议

| 优先级 | 风险 | 修复方案 |
|--------|------|---------|
| P1 | R3/R4: NZ校验缺失 | tiling 侧增加 K%16==0 和 (E*N)%64==0 校验 |
| P2 | R1/R2: stride截断 | 对 srcStride/dstStride 赋值前增加溢出检查，或当 blockCount=1 时显式设为 0 |
| P3 | R5: 连乘溢出 | MergeInputShape 中增加乘法溢出检查 |
