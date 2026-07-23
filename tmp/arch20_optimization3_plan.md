# arch20 kernel 优化点 3 实施计划

## 目标

用 cutoff 阈值 + 向量化 masked_fill 替代 scatter，消除 310P 路径 3 的性能瓶颈。

## 算法

### 当前算法（scatter）
```
sorted_value → top-k mask → softmax → cumsum → 逐个 scatter 回原位
```

### 新算法（cutoff + masked_fill）
```
Phase 1: sorted_value → top-k mask → softmax → cumsum → 找阈值（logit 阈值）
Phase 2: original_logits → 向量化比对 logit < 阈值 → -inf → 写输出
```

### 阈值正确性

升序排序 + cumsum 单调递增 → cumsum ≤ 1-p 的元素就是最小的那些 → 存在 logit 阈值：

```
sorted_value: [v0 < v1 < ... < v_cutoff < v_cutoff+1 < ... < vN-1]
               ← cumsum ≤ 1-p →    ← cumsum > 1-p →
               
topPThreshold = v_cutoff+1（第一个保留的值）
finalThreshold = max(kthValue, topPThreshold)

原始 logits: logit < finalThreshold → -inf, else 保留
```

**证明：** sorted_value 是 original_logits 的升序排列。logit < topPThreshold 的元素在排序后位于 cutoff 之前，cumsum ≤ 1-p，应被过滤。logit >= topPThreshold 的元素位于 cutoff 之后，cumsum > 1-p，应保留。

**边界：**
- 重复值可能多过滤/少过滤 1 个 → symmetric_diff acc 允许
- p=nullptr（top-k only）→ finalThreshold = kthValue，跳过 softmax/cumsum
- k=nullptr（top-p only）→ finalThreshold = topPThreshold，kthValue = -inf
- "至少保留 1 个"→ 阈值 ≤ sorted_value[N-1]（最大值），最大值始终保留 ✓

## 文件改动

### 1. def.cpp — 加 optional input

```cpp
this->Input("original_logits")
    .ParamType(OPTIONAL)
    .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
```

加在第 4 个 Input（k）之后。所有平台的 config 都会看到这个 input，但 optional 允许为空。

### 2. binary config（所有平台）— 加 input 条目

每个 binary json 的 inputs 数组加：
```json
{
  "name": "original_logits",
  "index": 4,
  "dtype": "float32",  // 按平台支持
  "format": "ND",
  "paramType": "optional",
  "shape": [-2]
}
```

### 3. tiling.cpp — 310P 条件分支，不影响其他平台

**不改其他平台的逻辑。** 用 `socVersion_ == NpuArch::DAV_2002` 条件分支：

```cpp
void CalDataPerCore() {
    // 共享部分（不改）：dataNumInit, ubFactorElement, calUbSize 等
    
    if (socVersion_ == NpuArch::DAV_2002) {
        // 310P: 不需要 GROUP_SIZE, outTensorBytes, mGmCumsumGTIndex, mGmRemVals
        // workspace 只需 batchSize * sizeof(float) 存阈值
    } else {
        // 其他平台：原有逻辑完全不动
        constexpr uint32_t GROUP_SIZE = BLOCK_BYTES / sizeof(outputT);
        numGroups_ = batchSize_ / GROUP_SIZE;
        // ... 原有 GROUP_SIZE, outTensorBytes 逻辑
    }
}

// RunKernelTiling:
if (socVersion_ == NpuArch::DAV_2002) {
    currentWorkspace[0] = syncWorkspaceSize + batchSize_ * sizeof(float);
} else {
    currentWorkspace[0] = syncWorkspaceSize + batchSize_ * BLOCK_BYTES * 2;  // 原有
}
```

### 4. aclnn_apply_top_k_top_p.cpp — 传 logits

```cpp
// 旧:
auto res = l0op::ApplyTopKTopPWithSorted(sortedValue, sortedIndices, 
    pContiguous, kContiguous, uniqueExecutor.get());
viewCopyResult = l0op::ViewCopy(res, out, uniqueExecutor.get());

// 新:
auto res = l0op::ApplyTopKTopPWithSorted(sortedValue, sortedIndices,
    pContiguous, kContiguous, logitsContiguous, uniqueExecutor.get());
viewCopyResult = l0op::ViewCopy(res, out, uniqueExecutor.get());
```

注意：l0op 函数签名变了（加一个参数）。如果 l0op 是从 IR 自动生成的，改 IR 就行。如果是手动声明的，需要找到声明文件修改。

### 5. kernel 实例化 (.cpp) — 函数签名加参数

```cpp
extern "C" __global__ __aicore__ void apply_top_k_top_p_with_sorted(
    GM_ADDR sorted_value, GM_ADDR sorted_indices, GM_ADDR p, GM_ADDR k,
    GM_ADDR out, GM_ADDR workSpace, GM_ADDR tiling,
    GM_ADDR original_logits)  // 新增
{
    // 310P:
    #if __CCE_AICORE__ == 200
        op.InitTilingData(tilingData, sorted_value, sorted_indices, p, k, out, original_logits, workSpace);
        op.InitBuffer(&pipe);
        op.Process();
    #else
        // 其他平台：忽略 original_logits，走原路径
        op.InitTilingData(tilingData, sorted_value, sorted_indices, p, k, out, workSpace);
        op.InitBuffer(&pipe);
        op.Process();  // 原始 Process，不改
    #endif
}
```

### 6. arch20 kernel (.h) — 完整重写

#### UB Buffer 布局（简化）

```
sortedValueInQueue:  ubFactorElementAligned_ + K_MAX  （排序数据，Phase 1 用）
pInQueue:            BLOCK_BYTES
kInQueue:            BLOCK_BYTES
calBuf:
  sortedValueLocalFp32: ubFactorElementAligned_ + K_MAX  （fp32 副本，fp16 用）
  kthValueLocal:        DATA_PER_BLOCK_B32
  negInfLocal:          DATA_PER_BLOCK_B32
  tmpLocal/softMaxRes:  ubFactorElementAligned_
  cumSumRes:            ubFactorElementAligned_
  cumSumTmp:            ubFactorElementAligned_
  reduceLocal:          ubFactorElementAligned_ * BLOCK_BYTES
  logitsLocal:          ubFactorElementAligned_  （Phase 2 读原始 logits，复用 sortedValueLocal 空间）
  logitsLocalFp32:      ubFactorElementAligned_  （复用 sortedValueLocalFp32 空间）
  maskLocal:            ubFactorElementAligned_  （复用 tmpLocal 空间）
  thresholdLocal:       DATA_PER_BLOCK_B32
```

**关键优化：** Phase 1 和 Phase 2 分开执行（SyncAll 隔开），UB buffer 可以复用：
- sortedValueLocal ↔ logitsLocal（不同阶段用）
- sortedValueLocalFp32 ↔ logitsLocalFp32
- tmpLocal ↔ maskLocal

**删除的 buffer：**
- sortedIndicesInQueue（不再需要 sorted_indices）
- outQueue/outTensor（输出直接从 V 管线写 GM）
- mGmCumsumGTIndex, mGmRemVals（workspace 简化）

#### Process() 结构

```cpp
void Process() {
    for (b = 0; b < loopBatch_; b++) {
        // Phase 1: 算阈值（标量，留在寄存器里，不写 GM）
        float threshold = ComputeThreshold(b);
        
        // Phase 2: 直接用阈值，向量化应用
        ApplyThreshold(b, threshold);
    }
    // 无 SyncAll，无 thresholdGm workspace
}
```

**不需要 SyncAll：** 每个 core 算自己的 batch 阈值并直接应用，无跨 core 依赖。
**不需要 threshold workspace：** 阈值是标量（1 个 float），留在寄存器里。
**UB buffer 复用：** Phase 1 用 sortedValueLocal，Phase 2 覆盖为 logitsLocal（同一个 batch 内，顺序执行）。

#### ComputeThreshold(b) — Phase 1

```cpp
float ComputeThreshold(uint32_t b) {
    baseGmIdx_ = (batchOffset_ + b) * vocabSize_;
    
    // 1. 加载尾部 1024，算 kthValue + softmax + reduceSum（复用 InitProcess）
    InitProcess(b);
    
    // 2. top-k only: 直接返回 kthValue
    if (p == nullptr) return kthValue;
    
    // 3. 扫描前面 chunk，累加 reduceSum（复用 GetFirstKLoop）
    int32_t firstKLoop = 0;
    GetFirstKLoop(b, firstKLoop);
    reduceSumValueInvert = 1 / reduceSumValue;
    
    // 4. 找 topPThreshold（新函数，替代 ScatterFromFirstKLoop）
    float cumsumData = 0;
    float topPThreshold = FindTopPThreshold(b, firstKLoop, cumsumData);
    
    // 5. 检查尾部 1024（新，替代 ProcessRemain 的尾部 scatter）
    topPThreshold = FindTopPThresholdTail(b, cumsumData, topPThreshold);
    
    // 6. 组合阈值
    if (k == nullptr) return topPThreshold;        // top-p only
    return max(kthValue, topPThreshold);            // combined
}
```

#### FindTopPThreshold(b, firstKLoop, cumsumData) — 新

```cpp
float FindTopPThreshold(uint32_t b, int32_t firstKLoop, float& cumsumData) {
    for (loopInner = firstKLoop; loopInner < loopInner_; loopInner++) {
        // 加载 chunk（sorted_value，不需要 sorted_indices）
        DataCopy(sortedValueLocal, mGmSortedValue_[...], ...);
        if (fp16) { Cast + MTE2ToVSync; }
        
        // GetKthResult（第一次）
        if (!hadGreaterK) { GetKthResult(...); hadGreaterK = true; }
        
        // 计算 cumsum
        CumSumWithAddsAndExpImpl(0, loopDataNum, cumsumInner, cumsumData);
        VToSSync();
        
        cumsumData = cumSumRes.GetValue(loopDataNum - 1);  // carry
        
        if (cumsumData > pValue) {
            // 在这个 chunk 内找精确位置
            for (i = 0; i < loopDataNum; i++) {
                if (cumSumRes.GetValue(i) > pValue) {
                    return calLocalFp32.GetValue(i);  // sorted_value at crossing
                }
            }
        }
        // cumsum 还没越过 1-p，继续下一个 chunk
    }
    return -INFINITY;  // 前面 chunk 没找到，在尾部找
}
```

**性能：** chunk 内扫描最多 1024 次 GetValue（S 管线读 UB，快）。找到后立即返回，不扫描后续 chunk。

#### FindTopPThresholdTail(b, cumsumData, topPThreshold) — 新

```cpp
float FindTopPThresholdTail(uint32_t b, float cumsumData, float topPThreshold) {
    if (topPThreshold != -INFINITY) return topPThreshold;  // 前面已找到
    
    // 尾部 1024 的 cumsum（数据已在 InitProcess 加载）
    CumSumWithAddsAndExpImpl(ubFactorElementAligned_, dataNumInit_, dataNumInitAligned_, cumsumData);
    VToSSync();
    
    // 找越过点
    for (i = 0; i < dataNumInit_; i++) {
        if (cumSumRes.GetValue(i) > pValue) {
            return calLocalFp32[ubFactorElementAligned_].GetValue(i);
        }
    }
    
    // 没找到（所有 cumsum ≤ 1-p），保留最大值
    return calLocalFp32[ubFactorElementAligned_].GetValue(dataNumInit_ - 1);
}
```

#### ApplyThreshold(b) — Phase 2（核心新函数）

```cpp
void ApplyThreshold(uint32_t b) {
    // 读阈值
    float threshold = thresholdGm.GetValue(b);
    Duplicate(thresholdLocal, threshold, DATA_PER_BLOCK_B32);  // 广播到 UB
    PipeBarrier<PIPE_V>();
    
    int64_t baseGm = (batchOffset_ + b) * vocabSize_;
    uint32_t numChunks = vocabSize_ / ubFactorElementAligned_;
    
    for (c = 0; c < numChunks; c++) {
        int64_t gmOffset = baseGm + c * ubFactorElementAligned_;
        
        // 1. 从 GM 读原始 logits（MTE2）
        DataCopy(logitsLocal, originalLogitsGm[gmOffset], ubFactorElementAligned_);
        MTE2ToVSync();
        
        // 2. fp16 → fp32（V）
        if constexpr (fp16) {
            Cast(logitsLocalFp32, logitsLocal, RoundMode::CAST_NONE, ubFactorElementAligned_);
            PipeBarrier<PIPE_V>();
        }
        
        // 3. 比对：logit < threshold → mask（V）
        Compare(maskLocal, logitsLocalFp32, thresholdLocal, CMPMODE::LT, 
                MASK_64, repeatTimes, repeatParams);
        PipeBarrier<PIPE_V>();
        
        // 4. 选择：mask ? -inf : logit（V）
        Select(logitsLocal, maskLocal, negInfLocal, logitsLocal,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, MASK_64, repeatTimes, repeatParams);
        PipeBarrier<PIPE_V>();
        
        // 5. 写输出到 GM（MTE3）
        VToMTE3Sync();
        DataCopy(mGmOut_[gmOffset], logitsLocal, ubFactorElementAligned_);
    }
    
    // 尾部非对齐（用 overlap 技巧，优化点 4）
    uint32_t tailCount = vocabSize_ - numChunks * ubFactorElementAligned_;
    if (tailCount > 0) {
        ApplyThresholdTail(b, baseGm, numChunks, tailCount, threshold);
    }
}
```

**每个 chunk（1024 元素）的操作：**
| 操作 | 管线 | 时间 |
|------|------|------|
| DataCopy GM→UB | MTE2 | 1 次 DMA |
| Cast fp16→fp32 | V | 1 次向量 |
| Compare | V | 1 次向量（64/repeat × 16 repeats） |
| Select | V | 1 次向量 |
| DataCopy UB→GM | MTE3 | 1 次 DMA |

**对比当前路径 3 scatter（每个保留元素）：**
| 操作 | 管线 | 时间 |
|------|------|------|
| SetValue | S | 1 次标量（经过 cache） |
| DataCacheCleanAndInvalid | - | 1 次（每 batch） |

**性能对比（vocab=50000, p=0.9, 保留 5000 个）：**
- 当前：5000 次 S 管线 SetValue + 50000 次 MTE3 填 -inf = 5000 S + 49 MTE3
- 新：50000/1024 ≈ 49 次 (MTE2 + V×3 + MTE3) = 49 组流水线操作
- V 管线批量处理 64 元素/repeat，49 chunks × 16 repeats = 784 次 V 操作
- **消除 5000 次 S 管线 GM 写，用 784 次 V 管线替代**

### 7. 其他平台 kernel — 不改代码

函数签名多一个参数 `GM_ADDR original_logits`，但函数体不引用它。C 调用约定下多一个参数无害。

### 8. tiling data 结构

**删除：**
- GROUP_SIZE 相关字段
- outTensorBytes

**新增：**
- `hasOriginalLogits`（bool，是否提供了原始 logits）

**保留：**
- batchSize, vocabSize, dataNumInit, ubFactorElement, ubFactorElementAligned, tailUbFactorElement, tailUbFactorElementAligned, calUbSize, iterateTimes

## 性能优化要点

1. **Phase 1 和 Phase 2 分开 + SyncAll** — UB buffer 复用（sortedValueLocal ↔ logitsLocal）
2. **不加载 sorted_indices** — 省一次 GM→UB DataCopy per chunk
3. **top-k only 模式跳过 softmax/cumsum** — 直接用 kthValue 作为阈值
4. **chunk 内找阈值用 S 管线 GetValue** — 最多 1024 次读 UB（快），找到后 break
5. **Phase 2 全向量化** — Compare + Select 批量处理 64 元素/repeat
6. **尾部用 overlap 技巧**（优化点 4）— 避免 SetValue 写 GM
7. **无 FillNegInf** — 输出从原始 logits 构建，不需要预填 -inf
8. **无 DataCacheCleanAndInvalid** — 无 SetValue 写 GM，无 cache 问题
9. **无 SyncAll 奇偶分相** — Phase 2 各 core 写不同 batch 区域，无 cache 冲突
10. **workspace 大幅缩小** — 从 `batchSize * 64` 降到 `batchSize * 4` 字节

## 风险

1. **l0op 接口** — 如果 l0op::ApplyTopKTopPWithSorted 不是从 IR 自动生成的，需要手动改声明
2. **binary config** — 所有平台的 json 都要加 input 条目
3. **精度** — 重复值可能导致 1 元素差异（可接受）
4. **其他平台兼容** — 函数签名变了，需确认 CANN 框架正确传递新参数

## 实施顺序

1. def.cpp + binary config（加 optional input）
2. tiling.cpp（简化 workspace + 去 GROUP_SIZE）
3. aclnn（传 logitsContiguous）
4. kernel 实例化（函数签名）
5. arch20 kernel 重写（Phase 1 复用 + Phase 2 新写）
6. 其他平台 kernel 验证（签名变了但代码不改）
7. 测试验证
