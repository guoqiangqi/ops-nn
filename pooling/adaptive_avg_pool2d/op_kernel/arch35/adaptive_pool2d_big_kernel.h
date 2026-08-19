/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_pool2d_big_kernel.h
 * \brief 2D adaptive pooling big kernel — inherits common base, adds 2D-specific CopyIn.
 */

#ifndef ADAPTIVE_POOL2D_BIG_KERNEL_H_
#define ADAPTIVE_POOL2D_BIG_KERNEL_H_

#include <type_traits>
#include "kernel_operator.h"
#include "adaptive_avg_pool2d_struct.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../adaptive_pool_common/arch35/adaptive_pool_big_kernel_base.h"

namespace AdaptivePool2dOp {
using namespace AscendC;
using namespace AdaptiveAvgPool2dOp;
using namespace AdaptivePoolOp;

template <typename T>
class AdaptivePool2dBigKernel : public AdaptivePoolBigKernelBase<T, AdaptivePool2dBigKernelTilingData, false> {
    using Base = AdaptivePoolBigKernelBase<T, AdaptivePool2dBigKernelTilingData, false>;

public:
    __aicore__ inline AdaptivePool2dBigKernel(const AdaptivePool2dBigKernelTilingData& tilingData, TPipe& pipe)
        : Base(tilingData, pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y) { Base::Init(x, y); }
    __aicore__ inline void UnAlignCopyIn(int64_t offset, int64_t blockLen, int64_t blockCount);
    __aicore__ inline void CopyIn(int64_t offset, int64_t blockLen, int64_t blockCount);
};

template <typename T>
__aicore__ inline void AdaptivePool2dBigKernel<T>::CopyIn(int64_t offset, int64_t blockLen, int64_t blockCount)
{
    LocalTensor<T> xLocal = this->inputQue_.template AllocTensor<T>();
    DataCopyExtParams copyParamsWs;
    copyParamsWs.blockCount = blockCount;
    copyParamsWs.blockLen = blockLen * sizeof(T);
    copyParamsWs.srcStride = (this->tilingData_.wInDim - blockLen) * sizeof(T);
    copyParamsWs.dstStride = 0;

    uint32_t rightPadLen = ops::CeilAlign(static_cast<uint32_t>(blockLen),
                                          static_cast<uint32_t>(ALIGN_BLOCK / sizeof(T))) -
                           blockLen;
    DataCopyPadExtParams<T> padWs{true, 0, static_cast<uint8_t>(rightPadLen), static_cast<T>(0)};
    DataCopyPad(xLocal, this->xGm_[offset], copyParamsWs, padWs);
    this->inputQue_.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void AdaptivePool2dBigKernel<T>::UnAlignCopyIn(int64_t offset, int64_t blockLen, int64_t blockCount)
{
    LocalTensor<T> xLocal = this->inputQue_.template AllocTensor<T>();
    // NDDMA loopInfo init
    NdDmaLoopInfo<DIM3> loopInfo;
    loopInfo.loopSize[DIM0] = blockLen;
    loopInfo.loopSize[DIM1] = blockCount;
    loopInfo.loopSize[DIM2] = 1;

    loopInfo.loopSrcStride[DIM0] = DIGHT1;
    loopInfo.loopSrcStride[DIM1] = this->tilingData_.wInDim;
    loopInfo.loopSrcStride[DIM2] = this->inHW_;

    loopInfo.loopDstStride[DIM0] = DIGHT1;
    loopInfo.loopDstStride[DIM1] = blockLen;
    loopInfo.loopDstStride[DIM2] = blockLen * blockCount;

    static constexpr NdDmaConfig mulConfig = {false};
    NdDmaParams<T, DIM3> paramsMain = {loopInfo};
    DataCopy<T, DIM3, mulConfig>(xLocal, this->xGm_[offset], paramsMain);
    this->inputQue_.EnQue(xLocal);
}
} // namespace AdaptivePool2dOp
#endif // ADAPTIVE_POOL2D_BIG_KERNEL_H_
