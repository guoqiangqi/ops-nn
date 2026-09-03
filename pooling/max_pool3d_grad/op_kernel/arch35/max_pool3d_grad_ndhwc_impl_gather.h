/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_impl_gather.h
 * \brief NDHWC Small Kernel 正向 Gather 实现
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_IMPL_GATHER_H
#define MAX_POOL3D_GRAD_NDHWC_IMPL_GATHER_H

#include "max_pool3d_grad_ndhwc_small_kernel.h"
#include "max_pool3d_grad_ndhwc_impl_big_kernel.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

namespace MaxPool3DGradNDHWCNameSpace {

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
    const Pool3DGradNDHWCTilingData& tilingData)
{
    tilingData_ = tilingData;
    
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }
    
    xGm_.SetGlobalBuffer((__gm__ T*)origX);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    argmaxGm_.SetGlobalBuffer((__gm__ INDEX_T*)origY);
    
    cDim_ = tilingData_.cDim;
    curCoreProcessNum_ = tilingData_.base.normalCoreProcessNum;
    isBigKernel_ = tilingData_.isBigKernel;
    
    // 1. 持久化 buffer（跨 forward/backward）
    argmaxBuff_.InitBuffer(tilingData_.base.argmaxBufferSize);
    helpBuf_.InitBuffer(HELP_BUFFER);
    
    // 2. TBufPool alias: forward/backward 分时复用同一块 UB
    int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
    int64_t backwardSize = tilingData_.base.gradBufferSize * BUFFER_NUM + 
                           tilingData_.base.outputBufferSize * BUFFER_NUM;
    totalStageBufferSize_ = (forwardSize > backwardSize) ? forwardSize : backwardSize;
    
    forwardBufPool_.InitBufPool(forwardSize);
    backwardBufPool_.InitBufPool(backwardSize, forwardBufPool_);  // alias
    
    // 3. 大 kernel 专属变量
    if (isBigKernel_) {
        maxCount_ = tilingData_.base.inputBufferSize / sizeof(T);
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }
    
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.Get<INDEX_T>().GetPhyAddr();
    
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);
        
        // === Forward: input → Gather → argmax ===
        __ubuf__ T* inputAddr = (__ubuf__ T*)forwardBufPool_.AllocBuffer(tilingData_.base.inputBufferSize * BUFFER_NUM);
        ForwardScalarCompute();
        ForwardCopyIn(inputAddr);
        Forward(inputAddr);
        forwardBufPool_.Reset();
        
        // === Backward: grad → Scatter → output ===
        __ubuf__ T* gradAddr = (__ubuf__ T*)backwardBufPool_.AllocBuffer(tilingData_.base.gradBufferSize * BUFFER_NUM);
        __ubuf__ T* outputAddr = (__ubuf__ T*)backwardBufPool_.AllocBuffer(tilingData_.base.outputBufferSize * BUFFER_NUM);
        CopyInGrad(gradAddr);
        Backward(gradAddr, outputAddr);
        CopyOut(outputAddr);
        backwardBufPool_.Reset();
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_.base.normalCoreProcessNum + loopNum;
    
    // 5D 分解: N → C → D → H → W
    int64_t cOuter = tilingData_.cOutputOuter;
    int64_t dOuter = tilingData_.base.dOutputOuter;
    int64_t hOuter = tilingData_.base.hOutputOuter;
    int64_t wOuter = tilingData_.base.wOutputOuter;
    
    nAxisIndex_ = baseBlockIdx / (cOuter * dOuter * hOuter * wOuter);
    int64_t rem1 = baseBlockIdx % (cOuter * dOuter * hOuter * wOuter);
    cAxisIndex_ = rem1 / (dOuter * hOuter * wOuter);
    int64_t rem2 = rem1 % (dOuter * hOuter * wOuter);
    dAxisIndex_ = rem2 / (hOuter * wOuter);
    int64_t rem3 = rem2 % (hOuter * wOuter);
    hAxisIndex_ = rem3 / wOuter;
    wAxisIndex_ = rem3 % wOuter;
    
    // 计算实际大小（处理尾部）
    nOutputActual_ = (nAxisIndex_ == tilingData_.base.highAxisOuter - 1) ? 
                     tilingData_.base.highAxisTail : tilingData_.base.highAxisInner;
    cOutputActual_ = (cAxisIndex_ == cOuter - 1) ? 
                     tilingData_.cOutputTail : tilingData_.cOutputInner;
    dOutputActual_ = (dAxisIndex_ == dOuter - 1) ? 
                     tilingData_.base.dOutputTail : tilingData_.base.dOutputInner;
    hOutputActual_ = (hAxisIndex_ == hOuter - 1) ? 
                     tilingData_.base.hOutputTail : tilingData_.base.hOutputInner;
    wOutputActual_ = (wAxisIndex_ == wOuter - 1) ? 
                     tilingData_.base.wOutputTail : tilingData_.base.wOutputInner;
    
    // 从输出反推输入范围
    dArgmaxActualStart_ = PStart(dAxisIndex_ * tilingData_.base.dOutputInner, 
                                  tilingData_.base.padD, tilingData_.base.dKernel, 
                                  tilingData_.base.dilationD, tilingData_.base.dStride);
    dArgmaxActualEnd_ = PEnd(dAxisIndex_ * tilingData_.base.dOutputInner + dOutputActual_ - 1, 
                              tilingData_.base.padD, tilingData_.base.dStride, tilingData_.base.dArgmax);
    hArgmaxActualStart_ = PStart(hAxisIndex_ * tilingData_.base.hOutputInner, 
                                  tilingData_.base.padH, tilingData_.base.hKernel, 
                                  tilingData_.base.dilationH, tilingData_.base.hStride);
    hArgmaxActualEnd_ = PEnd(hAxisIndex_ * tilingData_.base.hOutputInner + hOutputActual_ - 1, 
                              tilingData_.base.padH, tilingData_.base.hStride, tilingData_.base.hArgmax);
    wArgmaxActualStart_ = PStart(wAxisIndex_ * tilingData_.base.wOutputInner, 
                                  tilingData_.base.padW, tilingData_.base.wKernel, 
                                  tilingData_.base.dilationW, tilingData_.base.wStride);
    wArgmaxActualEnd_ = PEnd(wAxisIndex_ * tilingData_.base.wOutputInner + wOutputActual_ - 1, 
                              tilingData_.base.padW, tilingData_.base.wStride, tilingData_.base.wArgmax);
    
    dArgmaxActual_ = dArgmaxActualEnd_ - dArgmaxActualStart_;
    hArgmaxActual_ = hArgmaxActualEnd_ - hArgmaxActualStart_;
    wArgmaxActual_ = wArgmaxActualEnd_ - wArgmaxActualStart_;
    
    // C 轴偏移
    cAxisGradOffset_ = cAxisIndex_ * tilingData_.cOutputInner;
    
    // 辅助变量
    isPad_ = (tilingData_.base.padD != 0 || tilingData_.base.padH != 0 || tilingData_.base.padW != 0 ||
              tilingData_.base.padDBack != 0 || tilingData_.base.padHBack != 0 || tilingData_.base.padWBack != 0);
    vlT2_ = 256 / sizeof(INDEX_T);  // VReg 容量（以 INDEX_T 元素数计）
    argmaxBufferSize_ = tilingData_.base.argmaxBufferSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInForward()
{
    // TODO: 实现
    // 从 GM 加载 origX 到 UB
    // NDHWC 格式：blockLen = wInputActual * C * sizeof(T)
    // 使用 DataCopyPad 处理 padding
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardComputeTile(__ubuf__ T* inputAddr)
{
    // TODO: 实现
    // 遍历当前 tile 的所有输出位置
    // for (nIdx, dIdx, hIdx, wIdx) {
    //     ProcessWNDHWC(inputAddr, argmaxAddr, nIdx, dIdx, hIdx, wIdx);
    // }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::ProcessWNDHWC(
    __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx)
{
    // TODO: 实现
    // 1. 根据 gatherMode_ 选择 Gather 策略
    // 2. 调用对应的 Gather 方法 (SingleRowGather / MultiRowGather / MultiDepGather / MultiNcGather)
    // 3. 在 Gather 方法中执行 MaxPool + argmax 记录
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::ConvertIndexNDHWC(
    __ubuf__ INDEX_T* argmaxAddr, int64_t offset,
    int64_t d, int64_t h, int64_t w)
{
    // TODO: 实现
    // 将 Gather 索引转换为 NDHWC 线性索引
    // NDHWC 索引 = ((d * hOut + h) * wOut + w) * C + c
    // 使用 FastDiv 优化除法
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::SingleRowGather(
    __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx)
{
    // TODO: 实现
    // W 维度大，逐行处理
    // 三层循环：d, h, w
    // 内层：Gather + Max + argmax 记录
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultiRowGather(
    __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx)
{
    // TODO: 实现
    // H×W 适中，多行并行
    // 两层循环：d, h
    // 内层：Gather + Max + argmax 记录
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultiDepGather(
    __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx)
{
    // TODO: 实现
    // D×H×W 适中，多深度并行
    // 单层循环：d
    // 内层：Gather + Max + argmax 记录
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultiNcGather(
    __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx)
{
    // TODO: 实现
    // N×D×H×W 全部适中，无外层循环
    // 直接：Gather + Max + argmax 记录
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::PStart(
    int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride)
{
    int64_t pos = index * stride - pad;
    return (pos > 0) ? pos : 0;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::PEnd(
    int64_t index, int64_t pad, int64_t stride, int64_t pooledSize)
{
    int64_t pos = index * stride - pad + 1;
    return (pos < pooledSize) ? pos : pooledSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardScalarCompute()
{
    // TODO: 实现
    // 计算正向阶段的输入偏移和 padding 信息
    // 参考 NCDHW 的 ForwardScalarCompute
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardCopyIn(__ubuf__ T* inputAddr)
{
    // TODO: 实现
    // 从 GM 加载 origX 到 inputAddr
    // NDHWC 格式：blockLen = wInputActual * C * sizeof(T)
    // 使用 DataCopyPad 处理 padding
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::Forward(__ubuf__ T* inputAddr)
{
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.Get<INDEX_T>().GetPhyAddr();
    
    if (isBigKernel_) {
        ForwardBigKernel(inputAddr);
    } else {
        ForwardComputeTile(inputAddr);
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::Backward(
    __ubuf__ T* gradAddr, __ubuf__ T* outputAddr)
{
    // TODO: 实现
    // 反向 Scatter：从 gradAddr 读取 grad，从 argmaxBuff_ 读取 argmax
    // 根据 argmax scatter grad 到 outputAddr
    // 参考 NCDHW 的 Backward
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInGrad(__ubuf__ T* gradAddr)
{
    // TODO: 实现
    // 从 GM 加载 grad 到 gradAddr
    // NDHWC 格式：blockLen = wOutputActual * C * sizeof(T)
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyOut(__ubuf__ T* outputAddr)
{
    // TODO: 实现
    // 从 outputAddr 写回 GM
    // NDHWC 格式：blockLen = wOutputActual * C * sizeof(T)
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_IMPL_GATHER_H
