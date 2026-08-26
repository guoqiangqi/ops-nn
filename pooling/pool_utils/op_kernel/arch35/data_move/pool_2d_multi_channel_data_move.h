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
 * \file pool_2d_multi_channel_data_move.h
 * \brief
 */

#ifndef POOL_2D_MULTI_CHANNEL_DATA_MOVE_H_
#define POOL_2D_MULTI_CHANNEL_DATA_MOVE_H_

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"

namespace PoolUtils {
namespace DataMove {

using namespace AscendC;

struct MultiChannelCopyParams {
    int64_t srcOffset;
    int64_t n;
    int64_t rows;
    int64_t cols;
    int64_t channels;
    int64_t alignChannels;
    int64_t winDim;
    int64_t splitMode;
};

struct MultiChannelCopyOutParams {
    int64_t gmOffset;
    int64_t n;
    int64_t rows;
    int64_t cols;
    int64_t channels;
};

template <typename T>
__aicore__ inline void CopyInMultiChannels(TQue<QuePosition::VECIN, 2>& inputQue, const GlobalTensor<T>& xGm,
                                           const MultiChannelCopyParams& params)
{
    LocalTensor<T> xLocal = inputQue.AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    uint32_t dstStride = (params.alignChannels - params.channels) * sizeof(T) / Ops::Base::GetUbBlockSize();
    DataCopyExtParams extParams;
    extParams.blockCount = params.n * params.rows * params.cols;
    extParams.blockLen = params.channels * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = dstStride;
    // w不切，地址连续
    if (params.splitMode != 1) {
        DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
    } else {
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = params.rows;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = params.winDim * params.channels * sizeof(T);
        loopParams.loop1DstStride = params.cols * params.alignChannels * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        extParams.blockCount = params.cols;
        DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
    inputQue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void CopyOutMultiChannels(TQue<QuePosition::VECOUT, 2>& maxUBOutput, const GlobalTensor<T>& maxGm,
                                            const MultiChannelCopyOutParams& params)
{
    LocalTensor<T> maxOutLocal = maxUBOutput.DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = params.n * params.rows * params.cols;
    extParams.blockLen = params.channels * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[params.gmOffset], maxOutLocal, extParams);
    maxUBOutput.FreeTensor<T>(maxOutLocal);
}

} // namespace DataMove
} // namespace PoolUtils

#endif // POOL_2D_MULTI_CHANNEL_DATA_MOVE_H_
