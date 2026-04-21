SOLO Coder

思考过程

好的，让我读取kernel中剩余的关键流程代码：

pooling\adaptive_max_pool3d_grad\op_kernel\arch35\adaptive_max_pool3d_grad_ncdhw_simd.h

现在让我也读取 DoSingleNCNcdhw 和 AdaptiveIndexConvNcdhw 的完整代码：

pooling\adaptive_max_pool3d_grad\op_kernel\arch35\adaptive_max_pool3d_grad_ncdhw_simd.h

pooling\adaptive_max_pool3d_grad\op_kernel\arch35\adaptive_max_pool3d_grad_ncdhw_simd.h

好的，现在我已经掌握了所有代码。下面完整讲解kernel流程实现。

## Kernel 流程实现详解
### 一、入口函数 Process
```
void Process() {
    if (blockIdx_ >= usedCoreNum_) return;  // 多余的核直接返回
    
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);   // 1. 计算当前block的标量参数
        ProcessPerLoop();         // 2. 执行一次 CopyIn→Compute→CopyOut
    }
}
```
执行模型 ：

```
核0: [block0, block1, block2]  (normalCoreProcessNum=3)
核1: [block3, block4, block5]
核2: [block6, block7, block8]
核3: [block9]                  (tailCoreProcessNum=1)

每个block = ScalarCompute + CopyIn + Compute + CopyOut
```
### 二、ScalarCompute：计算当前block的标量参数
```
void ScalarCompute(int64_t loopNum) {
    // 1. 从一维baseBlockIdx反算4D索引
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    
    highAxisIndex_ = baseBlockIdx / (dOuter × hOuter × wOuter);
    tempTail = baseBlockIdx % (dOuter × hOuter × wOuter);
    dAxisIndex_ = tempTail / (hOuter × wOuter);
    tempTail2 = tempTail % (hOuter × wOuter);
    hAxisIndex_ = tempTail2 / wOuter;
    wAxisIndex_ = tempTail2 % wOuter;
    
    // 2. 根据是否是最后一个block决定Actual维度
    highAxisActual_ = (highAxisIndex_ == highAxisOuter_-1) ? highAxisTail_ : 
    highAxisInner_;
    dOutputActual_  = (dAxisIndex_ == dOutputOuter_-1)    ? dOutputTail_  : 
    dOutputInner_;
    hOutputActual_  = (hAxisIndex_ == hOutputOuter_-1)    ? hOutputTail_  : 
    hOutputInner_;
    wOutputActual_  = (wAxisIndex_ == wOutputOuter_-1)    ? wOutputTail_  : 
    wOutputInner_;
    
    // 3. W对齐
    wOutputAligned_ = CeilAlign(wOutputActual_, 32);
    
    // 4. Corner计算（当前block对应的输入空间范围）
    dStLeftCornerIdx = GetStart(dAxisIndex_ × dOutputInner_, dInput_, dOutput_);
    hStLeftCornerIdx = GetStart(hAxisIndex_ × hOutputInner_, hInput_, hOutput_);
    wStLeftCornerIdx = GetStart(wAxisIndex_ × wOutputInner_, wInput_, wOutput_);
    dEndRightCornerIdx = GetEnd(dAxisIndex_ × dOutputInner_ + dOutputActual_ - 1, 
    dInput_, dOutput_);
    hEndRightCornerIdx = GetEnd(hAxisIndex_ × hOutputInner_ + hOutputActual_ - 1, 
    hInput_, hOutput_);
    wEndRightCornerIdx = GetEnd(wAxisIndex_ × wOutputInner_ + wOutputActual_ - 1, 
    wInput_, wOutput_);
    
    // 5. 实际输入范围
    dGradInputActual_ = dEndRightCornerIdx - dStLeftCornerIdx;
    hGradInputActual_ = hEndRightCornerIdx - hStLeftCornerIdx;
    wGradInputActual_ = wEndRightCornerIdx - wStLeftCornerIdx;
    wGradInputAligned_ = CeilAlign(wGradInputActual_, 32);
    
    // 6. ProBatchSize clamping
    curWProBatchSize_ = min(wProBatchSize_, wOutputActual_);
    curHProBatchSize_ = min(hProBatchSize_, hOutputActual_);
    curDProBatchSize_ = min(dProBatchSize_, dOutputActual_);
}
```
关键概念图解 ：

```
全局输出空间 D_out=6, dOutputInner=4, dOutputOuter=2

dAxisIndex_=0:  dOutputActual=4, dStLeftCorner=0,  dEndRightCorner=4
dAxisIndex_=1:  dOutputTail=2,   dStLeftCorner=4,  dEndRightCorner=6

对应输入空间 D_in=12:
  dAxisIndex_=0: dGradInputActual = 4-0 = 4 (输入位置0~3)
  dAxisIndex_=1: dGradInputActual = 6-4 = 2 (输入位置8~11, 但只有2个有效)
```
### 三、CopyIn：从GM加载到UB
```
void CopyIn() {
    // 1. 计算GM偏移
    int64_t gradOutputGmOffset = 
        highAxisIndex_ × highAxisInner_ × D×H×W_out +   // NC偏移
        dAxisIndex_ × dOutputInner_ × H×W_out +          // D偏移
        hAxisIndex_ × hOutputInner_ × W_out +            // H偏移
        wAxisIndex_ × wOutputInner_;                      // W偏移
    
    // 2. 加载grad (2D loop mode: 外层D循环, 最外层NC循环)
    LoopModeParams loopMode;
    loopMode.loop1Size = dOutputActual_;           // D维度循环次数
    loopMode.loop2Size = highAxisActual_;           // NC维度循环次数
    loopMode.loop1SrcStride = H_out × W_out × sizeof(T);    // GM中D间步进
    loopMode.loop2SrcStride = D_out × H_out × W_out × sizeof(T); // GM中NC间步进
    loopMode.loop1DstStride = hOutputActual_ × wOutputAligned_ × sizeof(T); // UB
    中D间步进
    loopMode.loop2DstStride = dOutputActual_ × hOutputActual_ × wOutputAligned_ × 
    sizeof(T); // UB中NC间步进
    
    DataCopyPad(gradLocal, gradGm_[gradOutputGmOffset], copyInParam, params);
    
    // 3. 加载argmax (同理，但INDEX类型可能不同)
    DataCopyPad(argmaxLocal, argmaxGm_[gradOutputGmOffset], copyInParamT2, 
    paramsT2);
}
```
GM到UB的布局转换 ：

```
GM (连续存储，W_out=2):
NC0: [g000,g001, g010,g011, g100,g101, g110,g111]
      ↑od=0,oh=0    ↑od=0,oh=1    ↑od=1,oh=0    ↑od=1,oh=1

UB (W对齐到32):
NC0: [g000,g001,pad×30, g010,g011,pad×30,
      g100,g101,pad×30, g110,g111,pad×30]
     ↑oh=0,ow=0~1      ↑oh=1,ow=0~1
     ↑od=0                              ↑od=1
```
### 四、Compute：核心计算
```
void Compute() {
    // 1. 分配并清零outputBuf
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, 0, calCount);
    PipeBarrier<PIPE_V>();
    
    // 2. 获取输入UB地址
    __local_mem__ computeType* yAddr = yLocal.GetPhyAddr();
    __local_mem__ T* gradAddr = gradLocal.GetPhyAddr();
    __local_mem__ INDEX* argmaxAddr = argmaxLocal.GetPhyAddr();
    
    // 3. 选择并行路径
    uint32_t wConcurrentCount = wOutputActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hOutputActual_ / curHProBatchSize_;
    uint32_t dConcurrentCount = dOutputActual_ / curDProBatchSize_;
    
    if (wConcurrentCount × 2 × sizeof(INDEX) > V_REG_SIZE)
        → singleLineProcessVF     // 1D
    else if (wConcurrentCount × hConcurrentCount × 2 × sizeof(INDEX) > V_REG_SIZE)
        → multipleLineHwProcessVF // 2D
    else if (wConcurrentCount × hConcurrentCount × dConcurrentCount × 2 × sizeof
    (INDEX) > V_REG_SIZE)
        → multipleLineDhwProcessVF // 3D
    else
        → multipleLineProcessVF2   // 4D (需要helpBuf)
    
    // 4. 类型转换 (half→float计算后→half写回)
    if (T != computeType) {
        Cast(yLocal, yLocal, CAST_RINT, calCount);
    }
}
```
### 五、DoSingleNCNcdhw：单NC样本的核心计算
这是1D/2D/3D路径调用的函数：

```
void DoSingleNCNcdhw(yAddr, gradAddr, argmaxAddr, parallelRegIndex, 
                     argmaxMaskCount, hwInputConstReg, wInputConstReg,
                     dStartCorner, hStartCorner, wStartCorner,
                     wGradInputAligned, highOutputOffset, hGradInputActual,
                     dMaxReg, hMaxReg, wMaxReg) {
    
    // Step 1: Gather读取argmax和grad
    //   从UB中按parallelRegIndex指定的位置读取
    DataCopyGather(argmaxReg, argmaxAddr, parallelRegIndex, mask);
    DataCopyGather(gradReg, gradAddr, parallelRegIndex, mask);
    
    // Step 2: 索引转换 (argmax flat index → 输出UB偏移)
    AdaptiveIndexConvNcdhw(argmaxReg, dIndexReg, hIndexReg, wIndexReg, ...);
    
    // Step 3: 边界检查 (可选，isCheckRange=1时)
    if (IS_CHECK_RANGE) {
        FilterMask3D(pregArgmax, dIndexReg, hIndexReg, wIndexReg, dMaxReg, 
        hMaxReg, wMaxReg);
    }
    
    // Step 4: Scatter写入梯度
    GradientAcc(yAddr, gradReg, argmaxReg, pregArgmax);
}
```
### 六、AdaptiveIndexConvNcdhw：索引转换核心
```
void AdaptiveIndexConvNcdhw(argmaxReg, dIndexReg, hIndexReg, wIndexReg,
                            hwInputConstReg, wInputConstReg,
                            dStartCorner, hStartCorner, wStartCorner,
                            hGradInputActual, wGradInputAligned,
                            highOutputOffset, highOutputPlaneActual,
                            highArgmaxPlaneActual) {
    
    // Step 1: 将argmax flat index分解为D/H/W坐标
    //   argmax = d × (H_in × W_in) + h × W_in + w
    dTmpIndex = argmax / (H_in × W_in);       // d坐标
    rem = argmax - dTmpIndex × (H_in × W_in); // 去掉D后的余数
    hTmpIndex = rem / W_in;                    // h坐标
    wTmpIndex = rem - hTmpIndex × W_in;        // w坐标
    
    // Step 2: 减去corner（将全局输入坐标转为block内局部坐标）
    dIndex = dTmpIndex - dStartCorner;
    hIndex = hTmpIndex - hStartCorner;
    wIndex = wTmpIndex - wStartCorner;
    
    // Step 3: 计算输出UB偏移
    //   offset = hIndex × wGradInputAligned + wIndex
    argmaxReg = hIndex × wGradInputAligned + wIndex;
    //   offset += highOutputOffset (NC样本起始偏移)
    argmaxReg += highOutputOffset;
    //   offset += dIndex × (hGradInputActual × wGradInputAligned) (D维度跳跃)
    dhwTmpIndex = dIndex × (hGradInputActual × wGradInputAligned);
    argmaxReg += dhwTmpIndex;
    
    // Step 4: 4D路径加NC维度跳跃
    if (IS_MUL_NC == 1) {
        // VReg中第i个元素的NC索引 = i / highArgmaxPlaneActual
        highIncReg = Arange(0..63);
        highIncReg = highIncReg / highArgmaxPlaneActual;  // 得到NC索引
        highIncReg = highIncReg × highOutputPlaneActual;  // NC间输出偏移
        argmaxReg += highIncReg;
    }
}
```
图解索引转换 ：

```
输入: argmax = 40, D_in=4, H_in=4, W_in=4
      corner = (0, 0, 0)
      wGradInputAligned = 32, hGradInputActual = 4

Step 1: 分解
  d = 40 / 16 = 2
  rem = 40 % 16 = 8
  h = 8 / 4 = 2
  w = 8 % 4 = 0
  → 输入空间坐标 (2, 2, 0)

Step 2: 减corner (全0，不变)
  d = 2, h = 2, w = 0

Step 3: 计算UB偏移
  offset = 2 × 32 + 0 = 64           (h×wAligned + w)
  offset += 0                          (highOutputOffset)
  offset += 2 × (4 × 32) = 256        (d × hActual × wAligned)
  offset = 64 + 256 = 320

Step 4: 如果是4D路径，VReg位置4 → ncIndex=0 → 不加NC偏移
  最终: 320
```
### 七、GradientAcc：Scatter写入
```
void GradientAcc(yAddr, gradReg, argmaxReg, pregArgmax) {
    // 1. 先从输出UB读取当前值（可能已有其他位置写入）
    DataCopyGather(scatterAccResReg, yAddr, argmaxReg, pregArgmax);
    
    // 2. 累加梯度
    Add(scatterAccResReg, scatterAccResReg, gradReg, pregArgmax);
    
    // 3. 写回输出UB
    DataCopyScatter(yAddr, scatterAccResReg, argmaxReg, pregArgmax);
}
```
为什么用 Gather→Add→Scatter 而不是直接 ScatterAdd？

因为 MicroAPI 没有 DataCopyScatterAdd 指令。所以需要三步：

1. Gather读取目标位置当前值
2. 向量加
3. Scatter写回
注意 ：这里在UB级别操作，不存在并发写入问题（单核串行执行）。并发写入只发生在GM级别（多核写同一位置），由 SetAtomicAdd 处理。

### 八、CopyOut：从UB写回GM
```
void CopyOut() {
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();
    
    // 1. 如果有重叠，开启原子加
    if (isOverLap_) SetAtomicAdd<T>();
    
    // 2. 逐NC样本写回
    for (ncIdx = 0; ncIdx < highAxisActual_; ncIdx++) {
        // GM偏移 = 全局NC偏移 + corner在输入空间的位置
        ncGmOffset = (highAxisIndex_ × highAxisInner_ + ncIdx) × 
        gradInputPlaneSize_
                    + dStLeftCornerIdx × H_in × W_in
                    + hStLeftCornerIdx × W_in
                    + wStLeftCornerIdx;
        
        // UB偏移 = NC样本在UB中的起始位置
        ncUbOffset = ncIdx × dGradInputActual_ × hGradInputActual_ × 
        wGradInputAligned_;
        
        // 2D DataCopy: D×H行，每行wGradInputActual个元素
        copyParams.blockCount = dGradInputActual_ × hGradInputActual_;
        copyParams.blockLen = wGradInputActual_ × sizeof(T);
        copyParams.srcStride = (wGradInputAligned_ - wGradInputActual_) × sizeof
        (T);  // UB中跳过padding
        copyParams.dstStride = (W_in - wGradInputActual_) × sizeof(T);  // GM中跳
        过非本block的W
        
        DataCopyPad(yGm_[ncGmOffset], yLocal[ncUbOffset], copyParams);
    }
    
    // 3. 关闭原子加
    if (isOverLap_) SetAtomicNone();
}
```
CopyOut布局转换 ：

```
UB (W对齐到32):
[d0h0: val0,val1,...,val3,pad×28]  ← wGradInputActual=4, wGradInputAligned=32
[d0h1: val0,val1,...,val3,pad×28]
[d0h2: val0,val1,...,val3,pad×28]
[d0h3: val0,val1,...,val3,pad×28]
[d1h0: ...]
...

GM (连续存储，W_in=4):
[d0h0: val0,val1,val2,val3]  ← 无padding
[d0h1: val0,val1,val2,val3]
...

DataCopy参数:
  blockCount = dGradInputActual × hGradInputActual = 4×4 = 16行
  blockLen = 4 × 4 = 16字节 (4个float)
  srcStride = (32-4) × 4 = 112字节 (UB中跳过28个padding float)
  dstStride = (4-4) × 4 = 0字节 (GM中W_in=wGradInputActual，无跳跃)
```
### 九、完整流程图
```
┌─────────────────────────────────────────────────────────────────────┐
│  Process()                                                          │
│  for (loopNum = 0; loopNum < curCoreProcessNum_; loopNum++)         │
│  {                                                                  │
│      ScalarCompute(loopNum);                                        │
│      ProcessPerLoop();                                              │
│  }                                                                  │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─── ScalarCompute ───────────────────────────────────────────┐   │
│  │ baseBlockIdx = blockIdx × normal + loopNum                  │   │
│  │ highAxisIndex = baseBlockIdx / (dOuter×hOuter×wOuter)       │   │
│  │ dAxisIndex, hAxisIndex, wAxisIndex = ...                    │   │
│  │ highAxisActual = Tail or Inner                              │   │
│  │ dOutputActual, hOutputActual, wOutputActual = Tail or Inner │   │
│  │ wOutputAligned = CeilAlign(wOutputActual, 32)               │   │
│  │ dStLeftCorner = GetStart(...)                               │   │
│  │ dGradInputActual = GetEnd(...) - GetStart(...)              │   │
│  │ wGradInputAligned = CeilAlign(wGradInputActual, 32)         │   │
│  │ curWProBatchSize = min(wProBatchSize, wOutputActual)        │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                            ↓                                        │
│  ┌─── CopyIn ──────────────────────────────────────────────────┐   │
│  │ gradOutputGmOffset = NC×DHW + D×HW + H×W + W              │   │
│  │ DataCopyPad(gradLocal, gradGm_[offset], 2D loop mode)      │   │
│  │ DataCopyPad(argmaxLocal, argmaxGm_[offset], 2D loop mode)  │   │
│  │                                                             │   │
│  │ GM: (NC, D_out, H_out, W_out) → UB: (NC, D, H, W_aligned) │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                            ↓                                        │
│  ┌─── Compute ─────────────────────────────────────────────────┐   │
│  │ Duplicate(yLocal, 0, calCount)  // 清零outputBuf           │   │
│  │                                                             │   │
│  │ 选择并行路径:                                               │   │
│  │ ┌─────────────────────────────────────────────────────┐     │   │
│  │ │ 1D: singleLineProcessVF                             │     │   │
│  │ │   GenInitial1DIndices → 逐行处理W                   │     │   │
│  │ │   每行: repeatimes满VReg + wRemain残余              │     │   │
│  │ ├─────────────────────────────────────────────────────┤     │   │
│  │ │ 2D: multipleLineHwProcessVF                         │     │   │
│  │ │   DhwGenInitial2DIndices + DhwGen2DIndexOne         │     │   │
│  │ │   3个__VEC_SCOPE__: block/batch/tail               │     │   │
│  │ ├─────────────────────────────────────────────────────┤     │   │
│  │ │ 3D: multipleLineDhwProcessVF                        │     │   │
│  │ │   GenInitial3DIndices + Gen3DIndexOne               │     │   │
│  │ │   6个__VEC_SCOPE__: D_full/D_batch/D_tail × H_full/tail │ │   │
│  │ ├─────────────────────────────────────────────────────┤     │   │
│  │ │ 4D: multipleLineProcessVF2                          │     │   │
│  │ │   helpBuf预计算8种索引模式                           │     │   │
│  │ │   8个循环段: high×D×H×W full/tail组合               │     │   │
│  │ └─────────────────────────────────────────────────────┘     │   │
│  │                                                             │   │
│  │ 每个路径内部调用:                                           │   │
│  │   DoSingleNCNcdhw (1D/2D/3D) 或 DoMulNCNcdhw (4D)         │   │
│  │     ├── GetConCurrentInput: DataCopyGather读取argmax+grad  │   │
│  │     ├── AdaptiveIndexConvNcdhw: flat index → UB偏移        │   │
│  │     ├── FilterMask3D: 边界检查 (可选)                      │   │
│  │     └── GradientAcc: Gather→Add→Scatter                    │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                            ↓                                        │
│  ┌─── CopyOut ─────────────────────────────────────────────────┐   │
│  │ if (isOverLap) SetAtomicAdd<T>()                            │   │
│  │ for (ncIdx = 0; ncIdx < highAxisActual; ncIdx++) {          │   │
│  │     ncGmOffset = 全局NC偏移 + corner偏移                    │   │
│  │     ncUbOffset = ncIdx × dGrad×hGrad×wGradAligned           │   │
│  │     DataCopyPad(yGm_[ncGmOffset], yLocal[ncUbOffset],      │   │
│  │                 blockCount=d×h, blockLen=w×sizeof(T),       │   │
│  │                 srcStride=padding, dstStride=GM跳跃)         │   │
│  │ }                                                           │   │
│  │ if (isOverLap) SetAtomicNone()                              │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```
### 十、关键设计决策
决策 原因 outputBuf不用双缓冲 输出需要清零+累积，不能用双缓冲覆盖 gradBuf/argmaxBuf用双缓冲 隐藏CopyIn延迟，计算block0时可以加载block1 GradientAcc用Gather→Add→Scatter MicroAPI没有ScatterAdd指令 4D路径用helpBuf 8种索引模式超出单 __VEC_SCOPE__ 的VReg限制 CopyOut逐NC写回 每个NC样本的GM偏移不同（corner不同） ProBatchSize clamping Tail block的Actual可能小于ProBatchSize SIMD_DOUBLE=2 路径选择时预留2倍余量，确保VReg不溢出

这就是kernel从入口到出口的完整流程实现。核心数据流是 GM→UB→VReg→UB→GM ，核心计算是 Gather argmax+grad → 索引转换 → Scatter 写梯度 。