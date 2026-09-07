# max_pool3d_grad 大 Kernel 适配设计文档

## 1. 背景

max_pool3d_grad 的 NCDHW 路径在 arch35 上已有 small kernel 实现（Gather 路径），
当 `dKernel × hKernel × wKernel >= 128` 时，Gather 路径的向量计算开销过大，
需要适配 big kernel 路径（逐 output 位置加载 kernel 窗口，做 ReduceMax+argmax）。

2D 的 big kernel 已在 `pooling/pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_big_kernel.h` 中实现，
本次适配将 2D 的逻辑扩展到 3D（增加 D 轴）。

## 2. 已完成的工作

### 2.1 tiling 适配（已完成）

- `DoBufferCalculate` 中新增 `isBigKernel` 分支：
  - 大 kernel：`inputBufferSize = dKernel × hKernel × wKernel × wInputAligned × inputBytes`（kernel 窗口大小）
  - 小 kernel：`inputBufferSize = 整个 input tile`（原有逻辑）
- forward/backward 分时复用 UB：`totalBufferSize = argmaxBufferSize + max(forwardSize, backwardSize)`
- 判断条件：`kv = dKernel × hKernel × wKernel >= 128`

### 2.2 kernel 框架（已完成）

- `isBigKernel_` / `maxCount_` 在 `Init` 中初始化
- `Process()` 中 `if (isBigKernel_)` 路由到 `ForwardBigKernel`
- 5 个函数声明已就位：`ForwardBigKernel`、`CalcKernelSize`、`NoSplitKernelProcess`、`SplitKernelProcess`、`ComputeSingleArgmax`
- forward/backward 分时复用 `TBufPool` 已就位
- `inputCalcBuff_` 用于 IS_PAD 场景的 pad 去除

## 3. 待实现的函数

以下 5 个函数目前只有声明，需参照 2D 实现（`max_pool_grad_nchw_big_kernel.h`）扩展 D 轴。

### 3.1 ForwardBigKernel

**功能**：遍历所有 output 位置，逐位置加载 kernel 窗口求 argmax。

**2D 实现**（参考）：
```cpp
// 2D: highIdx × hIdx × wIdx 三层循环
for (highIdx) {
    for (hIdx) {
        for (wIdx) {
            CalcKernelSize(highIdx, hIdx, wIdx, curkH, curkW, curInOffset, curOriginIndex);
            if (curkH * curkW <= maxCount_) {
                NoSplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset, inputAddr);
            } else {
                SplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset, inputAddr);
            }
        }
    }
}
```

**3D 适配**：
- 增加 `dIdx` 层循环：`highIdx × dIdx × hIdx × wIdx` 四层
- `CalcKernelSize` 增加 `dIdx` 参数，返回 `curkD`
- `bufferOffset` 计算改为：`highIdx × dArgmaxActual × hArgmaxActual × wArgmaxActual + dIdx × hArgmaxActual × wArgmaxActual + hIdx × wArgmaxActual + wIdx`
- 判断条件改为：`curkD * curkH * curkW <= maxCount_`
- 初始化 argmaxBuf 为 -1

```cpp
// 3D 伪代码
void ForwardBigKernel(__ubuf__ TYPE_ORIG_X* inputAddr, __ubuf__ TYPE_ARGMAX* argmaxAddr) {
    // 初始化 argmax 为 -1
    Duplicate(argmaxLocal, TYPE_ARGMAX(-1), argmaxBufferSize / sizeof(TYPE_ARGMAX));
    PipeBarrier<PIPE_ALL>();

    int64_t tileDHW = dArgmaxActual_ * hArgmaxActual_ * wArgmaxActual_;
    for (highIdx) {
        for (dIdx) {
            for (hIdx) {
                for (wIdx) {
                    CalcKernelSize(highIdx, dIdx, hIdx, wIdx, curkD, curkH, curkW, curInOffset, curOriginIndex);
                    if (curkD <= 0 || curkH <= 0 || curkW <= 0) continue;
                    int64_t bufferOffset = highIdx * tileDHW + dIdx * hArgmaxActual_ * wArgmaxActual_
                                           + hIdx * wArgmaxActual_ + wIdx;
                    if (curkD * curkH * curkW <= maxCount_) {
                        NoSplitKernelProcess(curkD, curkH, curkW, curInOffset, curOriginIndex, bufferOffset, inputAddr);
                    } else {
                        SplitKernelProcess(curkD, curkH, curkW, curInOffset, curOriginIndex, bufferOffset, inputAddr);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}
```

### 3.2 CalcKernelSize

**功能**：计算每个 output 位置对应的 kernel 窗口在 input 中的位置和有效大小（边界裁剪）。

**2D 实现**（参考）：
```cpp
// 2D: 只处理 H/W
curOriginH = ho * strideH - padH;
curOriginW = wo * strideW - padW;
curkH = kernelH;
curkW = kernelW;
// H 边界裁剪
if (curOriginH < 0) { curkH += curOriginH; curOriginH = 0; }
if (curOriginH + curkH > hOutput) { curkH = hOutput - curOriginH; }
// W 边界裁剪
if (curOriginW < 0) { curkW += curOriginW; curOriginW = 0; }
if (curOriginW + curkW > wOutput) { curkW = wOutput - curOriginW; }
curOriginIndex = curOriginH * wOutput + curOriginW;
curInOffset = ncOffset * inHW + curOriginIndex;
```

**3D 适配**：
- 增加 D 轴的 `curOriginD`、`curkD` 边界裁剪
- `curOriginIndex` 改为 3D：`curOriginD * hOutput * wOutput + curOriginH * wOutput + curOriginW`
- `curInOffset` 改为：`ncOffset * dOutput * hOutput * wOutput + curOriginIndex`
- 增加 `dDilation` 支持（2D 无 dilation，3D 已有）

```cpp
// 3D 伪代码
void CalcKernelSize(highIdx, dIdx, hIdx, wIdx, curkD, curkH, curkW, curInOffset, curOriginIndex) {
    int64_t ncOffset = highAxisIndex_ * highAxisInner_ + highIdx;
    int64_t do = dArgmaxActualStart_ + dIdx;  // 新增
    int64_t ho = hArgmaxActualStart_ + hIdx;
    int64_t wo = wArgmaxActualStart_ + wIdx;

    int64_t curOriginD = do * strideD - padD;  // 新增
    int64_t curOriginH = ho * strideH - padH;
    int64_t curOriginW = wo * strideW - padW;
    curkD = kernelD_;  // 新增
    curkH = kernelH_;
    curkW = kernelW_;

    // D 边界裁剪（新增）
    if (curOriginD < 0) { curkD += curOriginD; curOriginD = 0; }
    if (curOriginD + curkD > dOutput_) { curkD = dOutput_ - curOriginD; }
    // H 边界裁剪
    if (curOriginH < 0) { curkH += curOriginH; curOriginH = 0; }
    if (curOriginH + curkH > hOutput_) { curkH = hOutput_ - curOriginH; }
    // W 边界裁剪
    if (curOriginW < 0) { curkW += curOriginW; curOriginW = 0; }
    if (curOriginW + curkW > wOutput_) { curkW = wOutput_ - curOriginW; }

    curOriginIndex = curOriginD * hOutput_ * wOutput_ + curOriginH * wOutput_ + curOriginW;
    curInOffset = ncOffset * dOutput_ * hOutput_ * wOutput_ + curOriginIndex;
}
```

### 3.3 NoSplitKernelProcess

**功能**：当 kernel 窗口能一次性放入 UB 时，加载整个窗口并求 argmax。

**2D 实现**（参考）：
```cpp
// 2D: CopyInMultiRows 加载 kH × kW 的 2D 窗口
CopyInMultiRows(curInOffset, curkW, curkH);
ComputeSingleArgmax<false, false>(curkW * curkH, curkW, curOriginIndex, bufferOffset, inputAddr);
```

**3D 适配**：
- 需要加载 `kD × kH × kW` 的 3D 窗口
- 可按 D 轴逐层加载（每层 `kH × kW`），或用 LoopMode 一次加载
- `dataCount = curkD * curkH * curkW`

```cpp
// 3D 伪代码
void NoSplitKernelProcess(curkD, curkH, curkW, curInOffset, curOriginIndex, bufferOffset, inputAddr) {
    // 按 D 层逐层加载 kH × kW
    for (int64_t d = 0; d < curkD; d++) {
        int64_t offset = curInOffset + d * hOutput_ * wOutput_;
        CopyInMultiRows(offset, curkW, curkH, inputAddr, d * curkW * curkH);
    }
    ComputeSingleArgmax<false, false>(curkD * curkH * curkW, curkW, curOriginIndex, bufferOffset, inputAddr);
}
```

**注意**：`CopyInMultiRows` 也需新增 3D 版本，增加目标偏移参数，使逐 D 层加载的数据拼接在 UB 中。

### 3.4 SplitKernelProcess

**功能**：当 kernel 窗口放不下 UB 时，拆分加载，逐步合并 argmax 结果。

**2D 实现**（参考）：
```cpp
// 2D: 按 H 或 W 拆分
if (curkW <= maxCount_) {
    // 按 H 拆分：每次加载 maxCount/curkW 行
    hFactor = maxCount_ / curkW;
    for (hLoop) {
        CopyInMultiRows(offset, curkW, curhFactor);
        ComputeSingleArgmax<true, false>(curkW * curhFactor, curkW, ...);
    }
} else {
    // 按 W 拆分：每次加载 maxCount 个元素
    for (hLoop) {
        for (wLoop) {
            CopyInSingleRow(offset, curFactor);
            ComputeSingleArgmax<true, true>(curFactor, curkW, ...);
        }
    }
}
```

**3D 适配**：
- 拆分优先级：W > H > D（先按 W 拆，放不下再按 H，再放不下按 D）
- 三种拆分模式：
  1. `curkW <= maxCount_`：按 D/H 拆分，每次加载 `maxCount_ / curkW` 个 H 行（跨 D 层）
  2. `curkW > maxCount_` 但 `curkH × curkW` 可拆：按 W 拆分，逐行加载
  3. 极端情况：按 D/H/W 三层拆分

```cpp
// 3D 伪代码（简化版）
void SplitKernelProcess(curkD, curkH, curkW, curInOffset, curOriginIndex, bufferOffset, inputAddr) {
    InitMergeBuffer(bufferOffset, curOriginIndex);
    if (curkD <= 0 || curkH <= 0 || curkW <= 0 || maxCount_ <= 0) return;

    if (curkW <= maxCount_) {
        // 按 H 拆分（跨 D 层逐层处理）
        int64_t hFactor = maxCount_ / curkW;
        for (int64_t d = 0; d < curkD; d++) {
            int64_t hLoops = (curkH + hFactor - 1) / hFactor;
            for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
                int64_t curhFactor = min(hFactor, curkH - hLoop * hFactor);
                int64_t offset = curInOffset + d * hOutput_ * wOutput_ + hLoop * hFactor * wOutput_;
                CopyInMultiRows(offset, curkW, curhFactor, inputAddr);
                ComputeSingleArgmax<true, false>(curkW * curhFactor, curkW, ..., bufferOffset, inputAddr);
            }
        }
    } else {
        // 按 W 拆分（逐行逐 W 块）
        for (int64_t d = 0; d < curkD; d++) {
            for (int64_t h = 0; h < curkH; h++) {
                int64_t wLoops = (curkW + maxCount_ - 1) / maxCount_;
                for (int64_t wLoop = 0; wLoop < wLoops; wLoop++) {
                    int64_t curFactor = min(maxCount_, curkW - wLoop * maxCount_);
                    int64_t offset = curInOffset + d * hOutput_ * wOutput_ + h * wOutput_ + wLoop * maxCount_;
                    CopyInSingleRow(offset, curFactor, inputAddr);
                    ComputeSingleArgmax<true, true>(curFactor, curkW, ..., bufferOffset, inputAddr);
                }
            }
        }
    }
}
```

### 3.5 ComputeSingleArgmax

**功能**：在加载的 kernel 窗口数据上求 max + argmax，结果存到 argmaxBuf。

**2D 实现**（参考）：
```cpp
// 2D: 逐 VReg 批次 Compare+Select，最后 ReduceMaxWithIndex
// CalcRealIndex: 把局部 index 转换为 input 全局 index
CalcRealIndex<int32_t, SPLITKW>(realResIndex, index, curKw, wOutput, curOriginIndex);
```

**3D 适配**：
- `CalcRealIndex` 需要考虑 D 轴偏移
- 2D 的 `CalcRealIndex` 根据 `SPLITKW` 标志决定是否按 W 拆分计算 index
- 3D 需增加 `SPLITKD` 或统一用 3D index 转换

```cpp
// 3D CalcRealIndex 伪代码
// localIndex 是窗口内的局部索引 (0 ~ dataCount-1)
// 需要转换为 input 全局索引
int32_t localD = localIndex / (curkH * curkW);
int32_t localH = (localIndex % (curkH * curkW)) / curkW;
int32_t localW = localIndex % curkW;
// 映射到 input 全局位置
int32_t globalD = curOriginD + localD;
int32_t globalH = curOriginH + localH;
int32_t globalW = curOriginW + localW;
realResIndex = globalD * hOutput * wOutput + globalH * wOutput + globalW;
```

**注意**：`CalcRealIndex` 的实现取决于 `SPLITKW` 等模板参数的含义。
2D 中 `SPLITKW=true` 表示按 W 拆分加载，index 计算需要特殊处理。
3D 需要增加 `SPLITKD` 标志或改为统一的 3D index 计算。

## 4. 辅助函数

### 4.1 CopyInMultiRows（需新增 3D 版本）

2D 版本加载 `blockCount` 行，每行 `blockLen` 个元素。
3D 版本需要支持：
- 从 GM 加载 3D 窗口的某一 D 层的 `kH × kW` 数据
- 支持目标偏移（多 D 层拼接在 UB 中）

### 4.2 InitMergeBuffer

2D 版本初始化 argmax[bufferOffset] = initIndex，maxVal = -inf。
3D 版本逻辑相同，无需修改。

### 4.3 辅助常量

需确认以下变量在 3D 中是否已定义：
- `inDHW_`：`dOutput_ * hOutput_ * wOutput_`（2D 只有 `inHW_`）
- `dArgmaxActualStart_`：D 轴 argmax 起始位置（已有）

## 5. 数据流

```
Process() 每次迭代：
  1. ScalarCompute(loopNum)                    // 计算索引、边界
  2. if (isBigKernel_):
     a. forwardBufPool_.AllocBuffer(inputBuf)  // 分配 kernel 窗口大小的 UB
     b. ForwardBigKernel(inputAddr, argmaxAddr) // 逐 output 位置求 argmax
     c. forwardBufPool_.Reset()                 // 释放正向 UB
  3. else:
     a. InitForwardStageBuffers()               // 分配 inputQue_
     b. CopyInForward()                         // 一次性加载 input tile
     c. ForwardCompute()                        // Gather 路径求 argmax
     d. forwardBufPool_.Reset()
  4. InitBackwardStageBuffers()                 // 分配 outputQue_ + gradQue_
  5. CopyInBackward()                           // 加载 grad
  6. BackwardScatter()                          // 用 argmax scatter grad 到 output
  7. CopyOut()                                  // 输出
  8. backwardBufPool_.Reset()
```

## 6. 风险点

1. **D 轴拆分的性能**：3D 大 kernel 的 D 轴拆分会增加 GM 读取次数（逐 D 层加载），需评估性能影响。

2. **maxCount_ 的计算**：3D 的 `inputBufferSize` 计算方式与 2D 不同（tiling 中 `kernelVolume * wInputAligned`），需确认 `maxCount_` 能否正确反映单次最大加载量。

3. **bufferOffset 越界**：3D 的 argmax buffer 偏移计算更复杂，需确保不越界。

4. **IS_PAD 场景**：大 kernel 路径目前未处理 IS_PAD 场景的 input 去除 pad，需确认是否走 small kernel 路径。

5. **dilation 支持**：2D big kernel 不支持 dilation（IsCapable 中拒绝），3D 需确认是否也拒绝。
