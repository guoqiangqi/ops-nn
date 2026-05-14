# AdaptiveAvgPool2dGrad 关键Bug修正总结

## 发现的关键问题

### 问题1: Buffer计算逻辑混合（严重）
**错误代码**：
```cpp
const int64_t wInputInnerAligned = CeilAlign(wInputInner, transColAlign);  // 错误！
const int64_t inputPlaneSize = hInputInner * wInputInnerAligned;  // 混用了small kernel方式
```

**问题分析**：
- 混用了big kernel命名（gradInputBuffer）和small kernel计算逻辑
- inputPlaneSize错误地使用了wInputInnerAligned
- 导致buffer大小计算不准确，可能UB溢出

**正确修正**（参照3d big kernel）：
```cpp
const int64_t hInputInner = CeilDiv(hOutputInner * gradInputH, gradOutputH) + 1;
const int64_t wInputInner = CeilDiv(wOutputInner * gradInputW, gradOutputW) + 1;
// 不对wInputInner align！
const int64_t inputPlaneSize = hInputInner * wInputInner;  // 正确

const int64_t wOutputInnerAligned = CeilAlign(wOutputInner, transColAlign);  // 只对output align
const int64_t outputPlaneSize = hOutputInner * wOutputInnerAligned;

splitData.gradInputBufferSize = CeilAlign(highAxisInner * inputPlaneSize * inputBytes, ALIGN_NUM);
splitData.outputBufferSize = highAxisInner * outputPlaneSize * FLOAT32_SIZE;  // 不需要CeilAlign
```

### 问题2: DoUBTiling Outer/Tail值缺失（功能错误）
**错误代码**：
```cpp
void DoUBTiling() {
    if (TrySplitNC()) {
        return;  // 直接return，没有计算Outer/Tail！
    }
    ...
    // Outer/Tail计算
    splitData.wOutputOuter = CeilDiv(gradOutputW, wOutputInner);
    ...
}
```

**问题分析**：
- TrySplitNC成功路径跳过了Outer/Tail计算
- 导致DoBlockTiling使用未初始化的wOutputOuter等值
- 严重的功能错误，会导致计算结果错误

**正确修正**：
```cpp
void DoUBTiling() {
    if (TrySplitNC()) {
        DoBufferCalculate();  // 需要计算buffer
        
        // 必须计算Outer/Tail
        splitData.wOutputOuter = CeilDiv(gradOutputW, wOutputInner);
        splitData.wOutputTail = ...;
        splitData.hOutputOuter = CeilDiv(gradOutputH, hOutputInner);
        splitData.hOutputTail = ...;
        splitData.highAxisOuter = CeilDiv(inputNCSize, highAxisInner);
        splitData.highAxisTail = ...;
        return;
    }
    ...
}
```

## 正确的Buffer结构（参照3d big kernel）

### Buffer数量
- **2个buffer**：gradInputBuffer + outputBuffer
- **Double buffer**：每个buffer × 2

### Buffer计算
```cpp
// 输入buffer：存储梯度输入数据
gradInputBufferSize = CeilAlign(highAxisInner * (hInputInner * wInputInner) * inputBytes, ALIGN_NUM);

// 输出buffer：直接按FP32预留，用于累积计算
outputBufferSize = highAxisInner * (hOutputInner * wOutputInnerAligned) * FLOAT32_SIZE;

// 总大小
totalBufferSize = (gradInputBufferSize + outputBufferSize) * DOUBLE_BUFFER;
```

### 关键差异
| 维度 | Input Buffer | Output Buffer |
|------|--------------|---------------|
| W维度 | **不需要align** | **需要align** |
| 计算dtype | 原dtype (FP16/BF16/FP32) | **固定FP32** |
| CeilAlign | **需要**（对32字节） | **不需要** |

## Kernel侧需要适配

**Buffer定义**：
```cpp
TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_;  // 对应gradInputBuffer
TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;    // 对应outputBuffer（FP32）

// 使用FP32计算
LocalTensor<float> outputLocal = outputQue_.AllocTensor<float>();
Duplicate(outputLocal, 0.0f, count);  // FP32初始化
... // FP32累积计算
Cast(outputLocal.ReinterpretCast<T>(), outputLocal, RoundMode::CAST_RINT, count);  // 转回原dtype
```

## 参照来源
- **3d big kernel tiling**：`adaptive_avg_pool3d_grad_ncdhw_big_kernel_tiling.cpp`
- **关键函数**：DoBufferCalculate, DoUBTiling
- **Line 53-69**：Buffer计算逻辑
- **Line 109-141**：TrySplitNC和Outer/Tail计算

## 性能优势
1. **节省50% UB空间**：从5个buffer减少到2个
2. **避免内存拷贝**：直接在outputBuffer上进行FP32计算
3. **逻辑统一**：big/small kernel共用一份tiling

## 提交记录
- Commit 1: Optimize buffer usage（去掉computeSrc/AccumBuffer）
- Commit 2: Unify tiling（去掉SmallKernel后缀）
- Commit 3: Fix critical buffer calculation bugs（本次修正）
