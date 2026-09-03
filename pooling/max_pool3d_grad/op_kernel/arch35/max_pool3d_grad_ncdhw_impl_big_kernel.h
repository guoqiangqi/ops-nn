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
 * \file max_pool3d_grad_ncdhw_impl_big_kernel.h
 * \brief NCDHW Big Kernel 正向实现（逐位置 MaxPool + argmax）
 */

#ifndef MAX_POOL3D_GRAD_NCDHW_IMPL_BIG_KERNEL_H
#define MAX_POOL3D_GRAD_NCDHW_IMPL_BIG_KERNEL_H

#include "max_pool3d_grad_small_kernel.h"

namespace MaxPool3DSmallKernelNameSpace {

// ==================== ForwardBigKernel ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ForwardBigKernel(
    __ubuf__ TYPE_ORIG_X* inputAddr, __ubuf__ TYPE_ARGMAX* argmaxAddr)
{
    // TODO: 实现
    // 1. 初始化 argmax 为 -1
    // 2. 遍历每个输出位置 (highIdx, dIdx, hIdx, wIdx)
    // 3. CalcKernelSize 计算有效 kernel 窗口
    // 4. 分发到 NoSplit 或 Split 路径
}

// ==================== CalcKernelSize ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CalcKernelSize(
    int64_t highIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx,
    int64_t& curKD, int64_t& curKH, int64_t& curKW,
    int64_t& curInOffset, int64_t& curOriginIndex)
{
    // TODO: 实现
    // 3D 裁剪：对 D/H/W 各维度，根据 stride/pad 计算有效 kernel 窗口
    // curOriginD = do * strideD_ - padD_;  curKD = kernelD_;
    // clip [curOriginD, curOriginD+curKD) to [0, dOutput_)
    // 同理 H, W
    // curOriginIndex = curOriginD * hOutput_ * wOutput_ + curOriginH * wOutput_ + curOriginW
    // curInOffset = ncOffset * inDHW_ + curOriginIndex
}

// ==================== NoSplitKernelProcess ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::NoSplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW,
    int64_t curInOffset, int64_t curOriginIndex,
    int64_t bufferOffset, __ubuf__ TYPE_ORIG_X* inputAddr)
{
    // TODO: 实现
    // 场景：整个 kernel 窗口可以一次性加载到 inputAddr
    // 1. CopyInMultiRows_3D: 加载 3D kernel 窗口到 inputAddr
    // 2. ComputeSingleArgmax<false, false>: 计算 Max + argmax
}

// ==================== SplitKernelProcess ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::SplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW,
    int64_t curInOffset, int64_t curOriginIndex,
    int64_t bufferOffset, __ubuf__ TYPE_ORIG_X* inputAddr)
{
    // TODO: 实现
    // 场景：kernel 窗口过大，需要分块加载
    // 分块优先级：D → H → W
    //
    // if (curKH * curKW <= maxCount_):
    //     CASE A: 沿 D 分块
    //     dFactor = maxCount_ / (curKH * curKW)
    //     for (dLoop): CopyIn + ComputeSingleArgmax<true, false>
    // elif (curKW <= maxCount_):
    //     CASE B: 沿 H 分块
    //     hFactor = maxCount_ / curKW
    //     for (dLoop, hLoop): CopyIn + ComputeSingleArgmax<true, false>
    // else:
    //     CASE C: 沿 W 分块（逐行加载）
    //     for (dLoop, hLoop, wLoop): CopyInSingleRow + ComputeSingleArgmax<true, true>
}

// ==================== ComputeSingleArgmax ====================

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
template <bool MERGE, bool SPLITKW>
__aicore__ inline void Pool3DGradSmallKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ComputeSingleArgmax(
    int64_t dataCount, int64_t curKW,
    int64_t curOriginIndex, int64_t bufferOffset,
    __ubuf__ TYPE_ORIG_X* inputAddr)
{
    // TODO: 实现
    // 参考 2D max_pool_grad_nchw_big_kernel.h:328-416
    // 1. 填充尾部为 -inf
    // 2. VReg 分块循环：LoadOneTensor + Compare(GT/NE) + Select + Max
    // 3. ReduceMaxWithIndex
    // 4. CalcRealIndex_3D: depth*(H*W) + row*W + col + offset
    // 5. if MERGE: 与 maxValBuf_ 比较，取全局最大
    // 6. 写 argmaxAddr[bufferOffset]
}

} // namespace MaxPool3DSmallKernelNameSpace

#endif // MAX_POOL3D_GRAD_NCDHW_IMPL_BIG_KERNEL_H
