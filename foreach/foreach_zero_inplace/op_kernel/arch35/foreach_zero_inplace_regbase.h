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
 * \file foreach_zero_inplace_regbase.h
 * \brief Ascend 950 implementation of foreach_zero_inplace.
 */
#ifndef FOREACH_ZERO_INPLACE_REGBASE_H
#define FOREACH_ZERO_INPLACE_REGBASE_H

#include "../../foreach_utils/arch35/foreach_regbase_common.h"

namespace ForeachZeroInplace {
using namespace AscendC;

template <typename T, typename Tiling>
class ForeachZeroInplaceRegbase {
public:
    __aicore__ inline void Init(GM_ADDR inputs, const Tiling* tilingData, TPipe* tPipe)
    {
        blockIdx_ = GetBlockIdx();
        inputDesc_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(inputs));
        ParseTilingData(tilingData);
        tPipe->InitBuffer(outputQueue_, BUFFER_NUM, inputsTensorUbSize_ * sizeof(T));
        maxDataCount_ = inputsTensorUbSize_;
    }

    __aicore__ inline void Process()
    {
        for (uint16_t i = tensorStart_; i <= tensorEnd_; i++) {
            int64_t cursorStart = (i == tensorStart_) ? tensorStartOffset_ : 0;
            int64_t cursorEnd = (i == tensorEnd_) ? tensorEndOffset_ : tensorDataCountList_[i] - 1;
            int64_t dataCount = cursorEnd - cursorStart + 1;
            if (dataCount <= 0) {
                continue;
            }

            outputTensorGM_.SetGlobalBuffer(GetTensorAddr(i) + cursorStart);
            SingleTensorProcess(dataCount);
        }
    }

private:
    __aicore__ inline void ParseTilingData(const Tiling* tilingData)
    {
        inputsTensorUbSize_ = tilingData->inputsTensorUbSize;
        tensorDataCountList_ = tilingData->tensorDataCountList;
        tensorStart_ = tilingData->tensorStartList[blockIdx_];
        tensorEnd_ = tilingData->tensorEndList[blockIdx_];
        tensorStartOffset_ = tilingData->tensorStartOffsetList[blockIdx_];
        tensorEndOffset_ = tilingData->tensorEndOffsetList[blockIdx_];
    }

    __aicore__ inline void SingleTensorProcess(int64_t dataCount)
    {
        int64_t loopCount = (dataCount + maxDataCount_ - 1) / maxDataCount_;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentDataCount =
                (i == loopCount - 1) ? dataCount - (loopCount - 1) * maxDataCount_ : maxDataCount_;
            ComputeAndCopyOut(i, currentDataCount);
        }
    }

    __aicore__ inline void ComputeAndCopyOut(int64_t index, int64_t dataCount)
    {
        LocalTensor<T> outputLocal = outputQueue_.template AllocTensor<T>();
        Duplicate(outputLocal, static_cast<T>(0), dataCount);
        outputQueue_.template EnQue<T>(outputLocal);

        outputLocal = outputQueue_.template DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputTensorGM_[index * maxDataCount_], outputLocal, copyParams);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline __gm__ T* GetTensorAddr(uint16_t index)
    {
        return reinterpret_cast<__gm__ T*>(inputDesc_.GetDataPtr<__gm__ T>(index));
    }

private:
    static constexpr int32_t BUFFER_NUM = 2;

    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;
    GlobalTensor<T> outputTensorGM_;
    ListTensorDesc inputDesc_;

    int64_t blockIdx_ = 0;
    uint32_t maxDataCount_ = 0;
    uint32_t inputsTensorUbSize_ = 0;
    const int64_t* tensorDataCountList_ = nullptr;
    uint16_t tensorStart_ = 0;
    uint16_t tensorEnd_ = 0;
    int64_t tensorStartOffset_ = 0;
    int64_t tensorEndOffset_ = 0;
};
} // namespace ForeachZeroInplace

#endif // FOREACH_ZERO_INPLACE_REGBASE_H
