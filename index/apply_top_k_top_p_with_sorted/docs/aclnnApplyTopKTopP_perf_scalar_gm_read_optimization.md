# ApplyTopKTopP 性能优化：标量 GM 读取循环批量化

## 1. 问题描述

在 `apply_top_k_top_p_opt.h`（TopKTopP 路径）和 `apply_top_p_with_sorted.h`（CompareSelectTask 路径）中，存在多处**逐元素标量读取 Global Memory** 的循环，导致严重性能劣化。

### 涉及热点

| 文件 | 函数 | 循环用途 | 最坏复杂度 |
|---|---|---|---|
| `apply_top_k_top_p_opt.h` | `ProcessTopKTopPOpt` | kthStartIdx 向前扩展（查找所有 == kthValue 的元素） | O(vocabSize) |
| `apply_top_k_top_p_opt.h` | `ProcessTopKTopPOpt` | excludeCount 向后扫描（查找 firstIdx 前 == threshold 的元素） | O(vocabSize) |
| `apply_top_k_top_p_opt.h` | `ProcessTopKTopPOpt` | exclude 写回循环（逐元素读 index + 写 -inf） | O(excludeCount) |
| `apply_top_p_with_sorted.h` | `CompareSelectTask` | equalCount 向前扫描（统计 firstIndex 后连续相等元素） | O(vocabSize) |

### 性能影响

- `GlobalTensor::GetValue(0)` 为标量 GM 读取，每次触发独立 DMA 事务，延迟约 100+ cycles
- 当输入含大量重复值（如量化模型 fp16/bf16 精度有限，或 beam search 后 logits 高度集中）时，循环可达数千次迭代
- 单次 `DataCopyPad` 批量读取 scatterLength（通常 1024+）个元素的延迟与单次标量读取相当
- 原实现的 exclude 写回循环中，每个元素独立执行 `SToMTE3Sync` + `DataCopyPad` + `MTE3ToSSync`，同步开销被放大 N 倍

## 2. 优化方案

核心思路：**将逐元素 GM 标量读取替换为分块 DataCopyPad 批量搬运到 UB，再在 UB 内做标量扫描。**

### 2.1 通用模式：向后搜索（kthStartIdx / excludeCount）

```
原始（慢）:
while (pos > 0) {
    val = mGmSortedValue_[sortedBase + pos - 1].GetValue(0);  // 标量 GM 读
    if (val < target) break;
    pos--;
}

优化后（快）:
while (pos > 0) {
    chunkLen = min(pos, scatterLength);
    chunkStart = pos - chunkLen;
    DataCopyPad(localBuf, mGmSortedValue_[sortedBase + chunkStart], {...});  // 批量 DMA
    MTE2ToSSync();
    for (i = chunkLen - 1; i >= 0; i--) {
        val = localBuf.GetValue(i);  // UB 标量读（寄存器级延迟）
        if (val < target) { pos = chunkStart + i + 1; goto done; }
    }
    pos = chunkStart;
}
```

### 2.2 通用模式：向前搜索（equalCount）

```
原始（慢）:
for (ei = startPos; ei < vocabSize_; ei++) {
    val = mGmSortedValue_[base + ei].GetValue(0);  // 标量 GM 读
    if (val != target) break;
    count++;
}

优化后（快）:
searchFrom = startPos;
while (searchFrom < vocabSize_ && !done) {
    chunkLen = min(vocabSize_ - searchFrom, scatterLength);
    DataCopyPad(localBuf, mGmSortedValue_[base + searchFrom], {...});  // 批量 DMA
    MTE2ToSSync();
    for (i = 0; i < chunkLen; i++) {
        val = localBuf.GetValue(i);  // UB 标量读
        if (val != target) { done = true; break; }
        count++;
    }
    searchFrom += chunkLen;
}
```

### 2.3 写回优化（exclude 写 -inf）

```
原始（慢）:
for (ei = 0; ei < excludeCount; ei++) {
    lineIndex = mGmSortedIndices_.GetValue(sortedBase + excludeStart + ei);  // 标量 GM 读 index
    scatterAlignedLocal.SetValue(0, NEG_INF);  // 每次重复设置
    SToMTE3Sync();                              // 每次同步
    DataCopyPad(mGmOut_[lineIndex], ...);       // 逐元素写
    MTE3ToSSync();                              // 每次同步
}

优化后（快）:
writeTimes = CeilDiv(excludeCount, scatterLength);
for (wi = 0; wi < writeTimes; wi++) {
    curLen = ...;
    DataCopyPad(scatterIdxLocal, mGmSortedIndices_[idxGmOff], {...});  // 批量读 index
    MTE2ToSSync();
    scatterAlignedLocal.SetValue(0, NEG_INF);  // 每 chunk 设置一次
    SToMTE3Sync();                              // 每 chunk 同步一次
    for (ei = 0; ei < curLen; ei++) {
        lineIndex = scatterIdxLocal.GetValue(ei);  // UB 读 index（快）
        DataCopyPad(mGmOut_[lineIndex], ...);       // 写 -inf（不可避免的 scatter）
    }
    MTE3ToSSync();                              // 每 chunk 结尾同步一次
}
```

## 3. 性能收益分析

| 场景 | 原始开销 | 优化后开销 | 加速比 |
|---|---|---|---|
| N 个重复元素搜索 | N × GM_LATENCY | ceil(N/scatterLength) × DMA_LATENCY + N × UB_LATENCY | ~scatterLength× (UB 延迟可忽略) |
| exclude 写回 N 元素 | N × (GM_READ + 2×SYNC + DMA_WRITE) | ceil(N/scatterLength) × (DMA_READ + 1×SYNC) + N × DMA_WRITE | 减少 ~2N 次冗余同步 |

典型参数下（scatterLength=1024, GM_LATENCY≈100 cycles, UB_LATENCY≈1 cycle）：
- 1024 个重复元素：原始约 102400 cycles → 优化后约 1200 cycles（~85× 加速）
- 搜索部分的加速在重复元素数量 > 32 时即可观测

## 4. 适用条件与注意事项

- 优化利用现有 `scatterValLocal` / `sortedValueLocal` 缓冲区，无额外 UB 占用
- 批量读取后的 UB 标量扫描仍为 O(N) 计算复杂度，但常数因子极小
- 对于重复元素极少的场景（< 32），优化效果有限但不会劣化（首次 bulk read 即找到边界）
- 缓冲区复用安全性：搜索阶段使用的 scatterValLocal/scatterIdxLocal 与后续 softmax/cumsum 阶段使用的 sfLocalFp32 等位于相同 UB 区域但时序不重叠，各阶段独立使用不冲突
