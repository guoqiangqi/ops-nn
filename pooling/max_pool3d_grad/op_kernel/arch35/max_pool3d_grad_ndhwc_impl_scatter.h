/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
