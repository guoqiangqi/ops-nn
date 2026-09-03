/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * @file max_pool3d_grad_ndhwc_impl_scatter.h
 * @brief NDHWC 格式 MaxPool3DGrad 反向 Scatter 实现
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
#define MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H

#include "max_pool3d_grad_ndhwc_impl_gather.h"
#include "max_pool3d_grad_small_kernel_scatter.h"

namespace MaxPool3DGradNDHWCNameSpace {

// ==================== 反向 Scatter 入口 ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::BackwardScatter()
{
    // TODO: 实现
    // 1. 分配 outputQue_ 缓冲区
    // 2. 调用 CopyInGrad() 加载 grad 数据
    // 3. 调用 BackwardCompute() 执行 scatter 计算
    // 4. 调用 CopyOut() 写回结果
    // 5. 释放缓冲区
}

// ==================== CopyInGrad ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInGrad()
{
    // TODO: 实现
    // 1. 从 gradGm_ 加载 grad 数据到 gradQue_
    // 2. NDHWC 格式：blockLen = wGradActual * cDim * sizeof(T)
    // 3. 使用 DataCopyPad 处理 padding
    // 4. 设置 LoopMode 参数（loop1Size = dGradActual, loop2Size = hGradActual）
}

// ==================== BackwardCompute ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::BackwardCompute()
{
    // TODO: 实现
    // 根据 VReg 容量选择四级 Scatter 策略：
    //
    // uint32_t wConcurrentCount = wArgmaxActual_ / curWProBatchSize_;
    // uint32_t hConcurrentCount = hArgmaxActual_ / curHProBatchSize_;
    // uint32_t dConcurrentCount = dArgmaxActual_ / curDProBatchSize_;
    //
    // if (wConcurrentCount * DOUBLE * sizeof(INDEX_T) > V_REG_SIZE) {
    //     SingleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    // } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(INDEX_T) > V_REG_SIZE) {
    //     MultipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    // } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE * sizeof(INDEX_T) > V_REG_SIZE) {
    //     MultipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr);
    // } else {
    //     MultipleLineProcessVF2(yAddr, gradAddr, argmaxAddr);
    // }
}

// ==================== 四级 Scatter 策略 ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::SingleLineProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: 实现
    // W 维度大，逐行处理
    // 三层循环：highIdx, dIdx, hIdx
    // 内层：wRepeatIdx, wBatchIdx
    // 调用 DoSingleNCNdhwcFastDiv 或 DoMulNCNdhwcFastDiv
}

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineHwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: 实现
    // H×W 适中，多行并行
    // 两层循环：highIdx, dIdx
    // 内层：hProBatchIdx, wBatchIdx（并发处理多行）
    // 调用 DoSingleNCNdhwcFastDiv 或 DoMulNCNdhwcFastDiv
}

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineDhwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: 实现
    // D×H×W 适中，多深度并行
    // 单层循环：highIdx
    // 内层：dProBatchIdx, hProBatchIdx, wBatchIdx（并发处理多个深度）
    // 调用 DoSingleNCNdhwcFastDiv 或 DoMulNCNdhwcFastDiv
}

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineProcessVF2(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: 实现
    // N×D×H×W 全部适中，无外层循环
    // 直接并发处理所有维度
    // 调用 DoMulNCNdhwcFastDiv（多 NC 并发）
}

// ==================== CopyOut ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyOut()
{
    // TODO: 实现
    // 1. 从 outputQue_ 获取结果
    // 2. 写回 yGm_
    // 3. NDHWC 格式：offset = (nIdx * dOutput * hOutput * wOutput + dIdx * hOutput * wOutput + 
    //                           hIdx * wOutput + wIdx) * cDim
    // 4. 使用 DataCopyPad 处理 padding
    // 5. 设置 LoopMode 参数（loop1Size = dOutputActual, loop2Size = hOutputActual）
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
