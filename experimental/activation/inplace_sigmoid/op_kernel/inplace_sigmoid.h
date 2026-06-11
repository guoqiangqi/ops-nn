/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_ACTIVATION_INPLACE_SIGMOID_H_
#define EXPERIMENTAL_ACTIVATION_INPLACE_SIGMOID_H_

#include <cstdint>
#include <type_traits>

#include "inplace_sigmoid_tiling_data.h"
#include "inplace_sigmoid_tiling_key.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace NsInplaceSigmoid {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t QUEUE_DEPTH = 1;

template <typename T>
struct IsIntegerDtype {
    static constexpr bool value =
        std::is_same_v<T, int16_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>;
};

template <typename T>
class KernelInplaceSigmoid {
public:
    __aicore__ inline KernelInplaceSigmoid() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const InplaceSigmoidTilingData *tilingData)
    {
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx < tilingData->formerNum) {
            blockLength_ = tilingData->formerLength;
            int64_t offset = tilingData->formerLength * blockIdx;
            xGm_.SetGlobalBuffer((__gm__ T *)x + offset, tilingData->formerLength);
            yGm_.SetGlobalBuffer((__gm__ T *)y + offset, tilingData->formerLength);
        } else {
            blockLength_ = tilingData->tailLength;
            int64_t offset = tilingData->formerLength * tilingData->formerNum;
            xGm_.SetGlobalBuffer((__gm__ T *)x + offset, tilingData->tailLength);
            yGm_.SetGlobalBuffer((__gm__ T *)y + offset, tilingData->tailLength);
        }

        tileLength_ = tilingData->tileLength;
        pipe_.InitBuffer(inQueue_, QUEUE_DEPTH, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueue_, QUEUE_DEPTH, tileLength_ * sizeof(T));

        if constexpr (std::is_same_v<T, float>) {
            pipe_.InitBuffer(tmpBuf0_, tileLength_ * sizeof(float));
        } else {
            pipe_.InitBuffer(tmpBuf0_, tileLength_ * sizeof(float));
            pipe_.InitBuffer(tmpBuf1_, tileLength_ * sizeof(float));
            if constexpr (IsIntegerDtype<T>::value) {
                pipe_.InitBuffer(tmpBufHalf_, tileLength_ * sizeof(half));
            }
        }
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }

        int64_t tailTileLength = blockLength_ - (tileNum - 1) * tileLength_;
        for (int64_t i = 0; i < tileNum - 1; ++i) {
            CopyIn(i, tileLength_);
            Compute(tileLength_);
            CopyOut(i, tileLength_);
        }

        CopyIn(tileNum - 1, tailTileLength);
        Compute(tailTileLength);
        CopyOut(tileNum - 1, tailTileLength);
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t curTileLength)
    {
        LocalTensor<T> xLocal = inQueue_.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(xLocal, xGm_[progress * tileLength_], copyParams, padParams);
        inQueue_.EnQue<T>(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t curTileLength)
    {
        LocalTensor<T> yLocal = outQueue_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(curTileLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[progress * tileLength_], yLocal, copyParams);
        outQueue_.FreeTensor(yLocal);
    }

    __aicore__ inline void Compute(int64_t curTileLength)
    {
        LocalTensor<T> xLocal = inQueue_.DeQue<T>();
        LocalTensor<T> yLocal = outQueue_.AllocTensor<T>();

        if constexpr (std::is_same_v<T, float>) {
            LocalTensor<float> oneLocal = tmpBuf0_.Get<float>();
            Muls(xLocal, xLocal, -1.0f, curTileLength);
            Exp(xLocal, xLocal, curTileLength);
            Adds(xLocal, xLocal, 1.0f, curTileLength);
            Duplicate(oneLocal, 1.0f, curTileLength);
            Div(yLocal, oneLocal, xLocal, curTileLength);
        } else {
            LocalTensor<float> xFp32 = tmpBuf0_.Get<float>();
            LocalTensor<float> oneLocal = tmpBuf1_.Get<float>();
            CastInputToFloat(xFp32, xLocal, curTileLength);
            Muls(xFp32, xFp32, -1.0f, curTileLength);
            Exp(xFp32, xFp32, curTileLength);
            Adds(xFp32, xFp32, 1.0f, curTileLength);
            Duplicate(oneLocal, 1.0f, curTileLength);
            Div(xFp32, oneLocal, xFp32, curTileLength);
            CastFloatToOutput(yLocal, xFp32, curTileLength);
        }

        outQueue_.EnQue<T>(yLocal);
        inQueue_.FreeTensor(xLocal);
    }

    __aicore__ inline void CastInputToFloat(LocalTensor<float> &dst, LocalTensor<T> &src, int64_t curTileLength)
    {
        if constexpr (IsIntegerDtype<T>::value) {
            LocalTensor<half> tmpHalf = tmpBufHalf_.Get<half>();
            Cast(tmpHalf, src, RoundMode::CAST_NONE, curTileLength);
            Cast(dst, tmpHalf, RoundMode::CAST_NONE, curTileLength);
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, curTileLength);
        }
    }

    __aicore__ inline void CastFloatToOutput(LocalTensor<T> &dst, LocalTensor<float> &src, int64_t curTileLength)
    {
        if constexpr (IsIntegerDtype<T>::value) {
            LocalTensor<half> tmpHalf = tmpBufHalf_.Get<half>();
            Cast(tmpHalf, src, RoundMode::CAST_TRUNC, curTileLength);
            Cast(dst, tmpHalf, RoundMode::CAST_TRUNC, curTileLength);
        } else {
            Cast(dst, src, RoundMode::CAST_ROUND, curTileLength);
        }
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> inQueue_;
    TQue<QuePosition::VECOUT, QUEUE_DEPTH> outQueue_;
    TBuf<QuePosition::VECCALC> tmpBuf0_;
    TBuf<QuePosition::VECCALC> tmpBuf1_;
    TBuf<QuePosition::VECCALC> tmpBufHalf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

}  // namespace NsInplaceSigmoid

#endif  // EXPERIMENTAL_ACTIVATION_INPLACE_SIGMOID_H_
