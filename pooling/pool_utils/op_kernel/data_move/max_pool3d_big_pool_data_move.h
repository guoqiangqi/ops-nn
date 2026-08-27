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
 * \file max_pool3d_big_pool_data_move.h
 * \brief AdaptiveMaxPool3D/MaxPool3DWithArgmaxV2 big pool 模板共用的输入搬入与最大值搬出接口。
 */

#ifndef POOL_UTILS_DATA_MOVE_MAX_POOL3D_BIG_POOL_DATA_MOVE_H_
#define POOL_UTILS_DATA_MOVE_MAX_POOL3D_BIG_POOL_DATA_MOVE_H_

#include <cstdint>

#include "kernel_operator.h"

#include "pool_utils/compute/max_pool3d_big_pool_compute.h"

namespace PoolUtils {
namespace DataMove {
namespace BigPool {

/*
 * 功能：d/h/w 三轴均连续时，一次性搬入 blockLen 个元素。
 */
template <typename T, int32_t BUFFER_NUM>
__aicore__ inline int64_t DhwCopyInput(AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM>& inputQue,
                                       const AscendC::GlobalTensor<T>& xGm, int64_t offset, int64_t blockLen,
                                       int64_t blockNum, T paddingValue)
{
    AscendC::LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    int64_t blockLenAlign = PoolUtils::Compute::BigPool::CeilValue(blockLen, blockNum);
    int64_t alignNum = blockLenAlign - blockLen;
    AscendC::DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = alignNum != 0;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = padExtParams.isPad ? alignNum : 0;
    padExtParams.paddingValue = paddingValue;

    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = blockLen * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, xGm[offset], extParams, padExtParams);
    inputQue.EnQue(xLocal);
    return blockLenAlign;
}

/*
 * 功能：h/w 两轴连续时，按 d 方向 blockCount 次搬入。
 * 说明：srcStride 超过 UINT32_MAX 时退化为逐块搬运。
 */
template <typename T, int32_t BUFFER_NUM>
__aicore__ inline int64_t HwCopyInput(AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM>& inputQue,
                                      const AscendC::GlobalTensor<T>& xGm, int64_t offset, int64_t blockLen,
                                      int64_t blockCount, int64_t inHW, int64_t blockNum, T paddingValue)
{
    AscendC::LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    int64_t blockLenAlign = PoolUtils::Compute::BigPool::CeilValue(blockLen, blockNum);
    int64_t alignNum = blockLenAlign - blockLen;
    AscendC::DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = alignNum != 0;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = padExtParams.isPad ? alignNum : 0;
    padExtParams.paddingValue = paddingValue;

    if (UINT32_MAX >= (inHW - blockLen) * sizeof(T)) {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T);
        extParams.srcStride = (inHW - blockLen) * sizeof(T);
        extParams.dstStride = 0;
        AscendC::DataCopyPad(xLocal, xGm[offset], extParams, padExtParams);
    } else {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = blockLen * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        for (int i = 0; i < blockCount; i++) {
            AscendC::DataCopyPad(xLocal[i * blockLenAlign], xGm[offset + i * inHW], extParams, padExtParams);
        }
    }
    inputQue.EnQue(xLocal);
    return blockLenAlign * blockCount;
}

/*
 * 功能：仅 w 轴连续时，按 d/h 两层展开搬入。
 * 说明：srcStride 超过 UINT32_MAX 时退化为逐行搬运。
 */
template <typename T, int32_t BUFFER_NUM>
__aicore__ inline int64_t WCopyInput(AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM>& inputQue,
                                     const AscendC::GlobalTensor<T>& xGm, int64_t offset, int64_t blockLen,
                                     int64_t blockCount, int64_t dLen, int64_t w, int64_t inHW, int64_t blockNum,
                                     T paddingValue)
{
    AscendC::LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    int64_t blockLenAlign = PoolUtils::Compute::BigPool::CeilValue(blockLen, blockNum);
    int64_t alignNum = blockLenAlign - blockLen;
    AscendC::DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = alignNum != 0;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = padExtParams.isPad ? alignNum : 0;
    padExtParams.paddingValue = paddingValue;

    if (UINT32_MAX >= (w - blockLen) * sizeof(T)) {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T);
        extParams.srcStride = (w - blockLen) * sizeof(T);
        extParams.dstStride = 0;
        for (int i = 0; i < dLen; i++) {
            AscendC::DataCopyPad(xLocal[i * blockLenAlign * blockCount], xGm[offset + i * inHW], extParams,
                                 padExtParams);
        }
    } else {
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = blockLen * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        for (int i = 0; i < dLen * blockCount; i++) {
            AscendC::DataCopyPad(xLocal[i * blockLenAlign], xGm[offset + i * w], extParams, padExtParams);
        }
    }
    inputQue.EnQue(xLocal);
    return blockLenAlign * blockCount * dLen;
}

/*
 * 功能：将当前 kernel 的最大值搬出到 gm。
 * 说明：bf16 场景归约结果为 fp32，需要先 Cast 回 bf16 再搬出。
 */
template <typename T>
__aicore__ inline void CopyMaxOut(AscendC::TBuf<>& maxUB, const AscendC::GlobalTensor<T>& maxGm, int64_t curIdx,
                                  int64_t inputDataTypeKey)
{
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = 1 * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    if (inputDataTypeKey == 2) {
        AscendC::LocalTensor<float> maxfloat32 = maxUB.Get<float>();
        AscendC::LocalTensor<bfloat16_t> maxbfloat16 = maxUB.Get<bfloat16_t>();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(maxbfloat16, maxfloat32, AscendC::RoundMode::CAST_RINT, 8);
        AscendC::PipeBarrier<PIPE_V>();
        event_t eventIDVToMTE3 =
            static_cast<event_t>(AscendC::GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
    }
    AscendC::LocalTensor<T> maxOutLocal = maxUB.Get<T>();
    AscendC::DataCopyPad(maxGm[curIdx], maxOutLocal[0], extParams);
}

} // namespace BigPool
} // namespace DataMove
} // namespace PoolUtils

#endif // POOL_UTILS_DATA_MOVE_MAX_POOL3D_BIG_POOL_DATA_MOVE_H_
