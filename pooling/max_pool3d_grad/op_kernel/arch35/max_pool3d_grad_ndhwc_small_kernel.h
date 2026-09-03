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
 * \file max_pool3d_grad_ndhwc_small_kernel.h
 * \brief NDHWC Small Kernel 类声明
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H
#define MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"

namespace MaxPool3DGradNDHWCNameSpace {

using namespace AscendC;
using namespace Pool3DGradNameSpace;

// Gather 模式常量
constexpr int64_t GATHER_SINGLE_ROW = 0;
constexpr int64_t GATHER_MULTI_ROW = 1;
constexpr int64_t GATHER_MULTI_PLANE = 2;
constexpr int64_t GATHER_MULTI_BATCH = 3;

// Buffer 常量
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t MERGE_BUF_ALIGN = 32;
constexpr int32_t HELP_BUFFER = 5120;

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCSmallKernel {
public:
    __aicore__ inline MaxPool3DGradNDHWCSmallKernel() {}
    
    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, 
                                 const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

private:
    // 正向阶段方法
    __aicore__ inline void ForwardScalarCompute();
    __aicore__ inline void ForwardCopyIn(__ubuf__ T* inputAddr);
    __aicore__ inline void Forward(__ubuf__ T* inputAddr);
    __aicore__ inline void ForwardComputeTile(__ubuf__ T* inputAddr);
    __aicore__ inline void ProcessWNDHWC(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                          int64_t nIdx, int64_t cIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void ConvertIndexNDHWC(__ubuf__ INDEX_T* argmaxAddr, int64_t offset,
                                              int64_t d, int64_t h, int64_t w);
    
    // 大 kernel 正向方法
    __aicore__ inline void ForwardBigKernel(__ubuf__ T* inputAddr);
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx,
                                           int64_t& curKD, int64_t& curKH, int64_t& curKW,
                                           int64_t& curInOffset, int64_t& curOriginIndex);
    __aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW,
                                                 int64_t curInOffset, int64_t curOriginIndex,
                                                 int64_t argmaxOffset);
    __aicore__ inline void SplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW,
                                               int64_t curInOffset, int64_t curOriginIndex,
                                               int64_t argmaxOffset);
    template <bool MERGE>
    __aicore__ inline void ComputeSingleArgmax(__ubuf__ T* inputAddr, int64_t curKD, int64_t curKH, int64_t curKW,
                                                int64_t curInOffset, int64_t curOriginIndex,
                                                int64_t argmaxOffset);
    
    // 3 套正向 compute 路径
    __aicore__ inline void BigCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeWCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeDHWCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    
    // 反向阶段方法
    __aicore__ inline void Backward(__ubuf__ T* gradAddr, __ubuf__ T* outputAddr);
    __aicore__ inline void BackwardScatter(__ubuf__ T* gradAddr, __ubuf__ T* outputAddr);
    __aicore__ inline void CopyInGrad(__ubuf__ T* gradAddr);
    __aicore__ inline void BackwardCompute(__ubuf__ T* gradAddr, __ubuf__ T* outputAddr);
    __aicore__ inline void CopyOut(__ubuf__ T* outputAddr);
    
    // 3 套反向 scatter 路径
    __aicore__ inline void BigCBackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeWCBackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeDHWCBackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);
    
    // 四级 Gather 策略（正向）
    __aicore__ inline void SingleRowGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                            int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiRowGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                           int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiDepGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                           int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiNcGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                          int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    
    // 四级 Scatter 策略（反向）
    __aicore__ inline void SingleLineProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineHwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                    __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineDhwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                     __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineProcessVF2(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                   __ubuf__ INDEX_T* argmaxAddr);
    
    // 辅助方法
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, 
                                      int64_t dilation, int64_t stride);
    __aicore__ inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize);

    // Tiling 数据
    Pool3DGradNDHWCTilingData tilingData_;
    
    // Global tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<INDEX_T> argmaxGm_;
    
    // 持久化 buffer（跨 forward/backward）
    TBuf<QuePosition::VECCALC> argmaxBuff_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    
    // TBufPool alias: forward/backward 分时复用同一块 UB
    TBufPool<TPosition::VECCALC> forwardBufPool_;
    TBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;
    
    // 当前 tile 信息
    int64_t blockIdx_ = 0;
    int64_t loopNum_ = 0;
    int64_t curCoreProcessNum_ = 0;
    
    // 输出 tile 位置 (5级分解: N → C → D → H → W)
    int64_t nAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    
    // 输出 tile 实际大小
    int64_t nOutputActual_ = 0;
    int64_t cOutputActual_ = 0;
    int64_t cOutputAligned_ = 0;
    int64_t dOutputActual_ = 0;
    int64_t hOutputActual_ = 0;
    int64_t wOutputActual_ = 0;
    
    // C 轴偏移
    int64_t cAxisGradOffset_ = 0;
    
    // 输入范围（从输出反推）
    int64_t dArgmaxActualStart_ = 0;
    int64_t dArgmaxActualEnd_ = 0;
    int64_t hArgmaxActualStart_ = 0;
    int64_t hArgmaxActualEnd_ = 0;
    int64_t wArgmaxActualStart_ = 0;
    int64_t wArgmaxActualEnd_ = 0;
    
    int64_t dArgmaxActual_ = 0;
    int64_t hArgmaxActual_ = 0;
    int64_t wArgmaxActual_ = 0;
    
    // NDHWC 专属
    int64_t cDim_ = 0;
    
    // 大 kernel 专属
    int64_t isBigKernel_ = 0;
    int64_t maxCount_ = 0;
    
    // 正向阶段偏移
    int64_t highInputOffset_ = 0;
    int64_t forwardDInputOffset_ = 0;
    int64_t forwardHInputOffset_ = 0;
    int64_t forwardWInputOffset_ = 0;
    
    // 输入 pad 大小
    int64_t dInputActualPad_ = 0;
    int64_t hInputActualPad_ = 0;
    int64_t wInputActualAlignedPad_ = 0;
    
    // Padding 偏移
    int64_t leftOffsetToInputLeft_ = 0;
    int64_t rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0;
    int64_t downOffsetToInputDown_ = 0;
    int64_t frontOffsetToInputFront_ = 0;
    int64_t backOffsetToInputBack_ = 0;
    int64_t dInputActualNoPad_ = 0;
    int64_t hInputActualNoPad_ = 0;
    int64_t wInputActualNoPad_ = 0;
    
    // 辅助变量
    bool isPad_ = false;
    int64_t vlT2_ = 0;
    int64_t argmaxBufferSize_ = 0;
};

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H
