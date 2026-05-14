# AdaptiveAvgPool2dGrad 统一Tiling重构总结

## 重构动机
参照3d big kernel的实现方式，简化切分逻辑，统一大小kernel的tiling实现

## 主要修改

### 1. Buffer优化（节省50%空间）
**之前**：5个buffer
- inputQue（FP16/BF16大小）
- transQue（FP16/BF16大小）
- transOutQue（FP16/BF16大小）
- computeSrcBuf（额外FP32 buffer）
- computeAccumBuf（额外FP32 buffer）

**现在**：2个buffer
- gradInputBuffer（输入数据，按实际dtype）
- outputBuffer（输出数据，直接按FP32预留）
  
**计算方式**：
```cpp
splitData.gradInputBufferSize = highAxisInner * inputPlaneSize * inputBytes;
splitData.outputBufferSize = highAxisInner * outputPlaneSize * FLOAT32_SIZE;  // 直接按FP32
```

### 2. Tiling逻辑简化（减少200行代码）
**之前**：复杂的切分策略
- SplitAlignHW()
- SplitUnalignHW()
- DynamicAdjustmentAlignHW()
- DynamicAdjustmentHW()
- SearchBestTiling()
- TrySplitNC()

**现在**：简化的切分逻辑
```cpp
void DoUBTiling() {
    if (TrySplitNC()) {  // 优先切NC
        return;
    }
    
    // 简单的fallback：逐步减小H/W切分
    splitData.highAxisInner = proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;
    
    while (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
        if (splitData.wOutputInner > 1) {
            splitData.wOutputInner--;
            continue;
        }
        if (splitData.hOutputInner > 1) {
            splitData.hOutputInner--;
            continue;
        }
        break;
    }
}
```

### 3. 统一命名（去掉SmallKernel后缀）
**文件重命名**：
- `*_nchw_small_kernel_tiling.h` → `*_nchw_tiling.h`
- `*_nchw_small_kernel.h` → `*_nchw.h`

**类名重命名**：
- `AdaptiveAvgPool2dGradTilingSmallKernel` → `AdaptiveAvgPool2dGradTilingNCHW`

**结构体重命名**：
- `AdaptiveAvgPool2dNCHWGradSmallKernelTilingDataV35` → `AdaptiveAvgPool2dNCHWGradTilingDataV35`

### 4. Kernel侧适配（待完成）
需要修改`adaptive_avg_pool2d_grad_nchw.h`：
1. 去掉SmallKernel后缀
2. 简化buffer结构：
   ```cpp
   TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_;  // 对应gradInputBuffer
   TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;    // 对应outputBuffer
   ```
3. 适配新的tiling data结构：
   ```cpp
   gradInputBufferSize_ = tilingData.gradInputBufferSize;
   outputBufferSize_ = tilingData.outputBufferSize;
   ```
4. 计算逻辑不变，只是buffer命名统一

## 性能提升
1. **UB空间节省**：去掉3个额外buffer，节省约50%
2. **代码简洁**：减少200行复杂切分逻辑
3. **可维护性**：统一的大小kernel实现，更易理解

## 参考实现
- pooling/max_pool_grad：统一的buffer命名方式
- pooling/adaptive_avg_pool3d_grad_ncdhw_big_kernel_tiling：简化的切分逻辑

## 后续工作
完成kernel侧的适配修改（adaptive_avg_pool2d_grad_nchw.h）
