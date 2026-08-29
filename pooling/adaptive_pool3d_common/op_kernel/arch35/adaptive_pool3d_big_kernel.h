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
 * \file adaptive_pool3d_big_kernel.h
 * \brief 3D adaptive pooling big kernel — inherits common base, adds 3D-specific CopyIn (LoopMode).
 */

#ifndef ADAPTIVE_POOL3D_BIG_KERNEL_H_
#define ADAPTIVE_POOL3D_BIG_KERNEL_H_

#include <type_traits>
#include "kernel_operator.h"
#include "adaptive_pool3d_tiling_struct.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../adaptive_pool_common/arch35/adaptive_pool_big_kernel_base.h"

namespace AdaptivePool3d {
using namespace AscendC;
using namespace AdaptivePoolOp;

template <typename T>
class AdaptivePool3dBigKernel
    : public AdaptivePoolBigKernelBase<T, AdaptivePool3DTiling::AdaptivePool3dBigKernelTilingData, true> {
    using Base = AdaptivePoolBigKernelBase<T, AdaptivePool3DTiling::AdaptivePool3dBigKernelTilingData, true>;

public:
    __aicore__ inline AdaptivePool3dBigKernel(const AdaptivePool3DTiling::AdaptivePool3dBigKernelTilingData& tilingData,
                                              TPipe& pipe)
        : Base(tilingData, pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y) { Base::Init(x, y); }
    __aicore__ inline void CopyIn(int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopCount,
                                  T padValue = static_cast<T>(0));
};

template <typename T>
__aicore__ inline void AdaptivePool3dBigKernel<T>::CopyIn(int64_t offset, int64_t blockLen, int64_t blockCount,
                                                          int64_t loopCount, T padValue)
{
    LocalTensor<T> xLocal = this->inputQue_.template AllocTensor<T>();
    int64_t alignBlockLen = ops::CeilAlign(blockLen, static_cast<int64_t>(ALIGN_BLOCK / sizeof(T)));
    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = loopCount;
    loopModeParams.loop2Size = 1;
    loopModeParams.loop1SrcStride = this->inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = this->inDHW_ * sizeof(T);
    loopModeParams.loop1DstStride = alignBlockLen * blockCount * sizeof(T);
    loopModeParams.loop2DstStride = loopCount * alignBlockLen * blockCount * sizeof(T);

    DataCopyPadExtParams<T> padParams = DataCopyPadExtParams<T>(true, 0, static_cast<uint8_t>(alignBlockLen - blockLen),
                                                                padValue);

    DataCopyExtParams copyParams;
    copyParams.blockCount = blockCount;
    copyParams.blockLen = blockLen * sizeof(T);
    copyParams.srcStride = (this->tilingData_.wInDim - blockLen) * sizeof(T);
    copyParams.dstStride = 0;

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(xLocal, this->xGm_[offset], copyParams, padParams);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    this->inputQue_.EnQue(xLocal);
}
} // namespace AdaptivePool3d
#endif // ADAPTIVE_POOL3D_BIG_KERNEL_H_
