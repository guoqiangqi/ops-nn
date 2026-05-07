/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_ACTIVATION_RELU_GRAD_V2_H_
#define EXPERIMENTAL_ACTIVATION_RELU_GRAD_V2_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_grad_v2_tiling_data.h"
#include "relu_grad_v2_tiling_key.h"

namespace NsReluGradV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t DATA_COPY_ALIGN_BYTES = 32;
constexpr int64_t COMPARE_ALIGN_BYTES = 256;

__aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
{
    return ((value + align - 1) / align) * align;
}

template <typename T>
class KernelReluGradScalar {
public:
    __aicore__ inline KernelReluGradScalar() {}

    __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                const ReluGradV2TilingData *tilingData, TPipe *pipe)
    {
        pipe_ = pipe;
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx < tilingData->formerNum) {
            blockLength_ = tilingData->formerLength;
            int64_t offset = tilingData->formerLength * blockIdx;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->formerLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->formerLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->formerLength);
        } else {
            blockLength_ = tilingData->tailLength;
            int64_t offset = tilingData->formerLength * tilingData->formerNum;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->tailLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->tailLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->tailLength);
        }

        tileLength_ = tilingData->tileLength;
        pipe_->InitBuffer(inQueueGradients_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(inQueueFeatures_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(outQueueBackprops_, BUFFER_NUM, tileLength_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }

        int64_t alignNum = DATA_COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
        for (int64_t i = 0; i < tileNum; ++i) {
            int64_t validLength = tileLength_;
            if (i == tileNum - 1) {
                validLength = blockLength_ - (tileNum - 1) * tileLength_;
            }
            int64_t alignedLength = AlignUp(validLength, alignNum);
            CopyIn(i, validLength, alignedLength);
            Compute(validLength);
            CopyOut(i, validLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t validLength, int64_t alignedLength)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedLength - validLength), static_cast<T>(0)};

        LocalTensor<T> gradientsLocal = inQueueGradients_.AllocTensor<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.AllocTensor<T>();

        DataCopyPad(gradientsLocal, gradientsGm_[progress * tileLength_], copyParams, padParams);
        DataCopyPad(featuresLocal, featuresGm_[progress * tileLength_], copyParams, padParams);

        inQueueGradients_.EnQue(gradientsLocal);
        inQueueFeatures_.EnQue(featuresLocal);
    }

    __aicore__ inline void Compute(int64_t validLength)
    {
        LocalTensor<T> gradientsLocal = inQueueGradients_.DeQue<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.DeQue<T>();
        LocalTensor<T> backpropsLocal = outQueueBackprops_.AllocTensor<T>();

        for (int64_t idx = 0; idx < validLength; ++idx) {
            bool keepGradient = false;
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
                float featureValue = static_cast<float>(featuresLocal.GetValue(idx));
                keepGradient = featureValue > 0.0f || featureValue != featureValue;
            } else {
                T featureValue = featuresLocal.GetValue(idx);
                keepGradient = featureValue > static_cast<T>(0);
            }
            if (keepGradient) {
                backpropsLocal.SetValue(idx, gradientsLocal.GetValue(idx));
            } else {
                backpropsLocal.SetValue(idx, static_cast<T>(0));
            }
        }

        outQueueBackprops_.EnQue<T>(backpropsLocal);
        inQueueGradients_.FreeTensor(gradientsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t validLength)
    {
        LocalTensor<T> backpropsLocal = outQueueBackprops_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(backpropsGm_[progress * tileLength_], backpropsLocal, copyParams);
        outQueueBackprops_.FreeTensor(backpropsLocal);
    }

private:
    TPipe *pipe_ = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueGradients_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueFeatures_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueBackprops_;
    GlobalTensor<T> gradientsGm_;
    GlobalTensor<T> featuresGm_;
    GlobalTensor<T> backpropsGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

template <typename T>
class KernelReluGradVector {
public:
    __aicore__ inline KernelReluGradVector() {}

    __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                const ReluGradV2TilingData *tilingData, TPipe *pipe)
    {
        pipe_ = pipe;
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx < tilingData->formerNum) {
            blockLength_ = tilingData->formerLength;
            int64_t offset = tilingData->formerLength * blockIdx;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->formerLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->formerLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->formerLength);
        } else {
            blockLength_ = tilingData->tailLength;
            int64_t offset = tilingData->formerLength * tilingData->formerNum;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->tailLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->tailLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->tailLength);
        }

        tileLength_ = tilingData->tileLength;
        pipe_->InitBuffer(inQueueGradients_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(inQueueFeatures_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(outQueueBackprops_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(compareMaskBuf_, tileLength_ * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }

        int64_t compareAlignNum = COMPARE_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
        for (int64_t i = 0; i < tileNum; ++i) {
            int64_t validLength = tileLength_;
            if (i == tileNum - 1) {
                validLength = blockLength_ - (tileNum - 1) * tileLength_;
            }
            int64_t compareLength = AlignUp(validLength, compareAlignNum);
            CopyIn(i, validLength, compareLength);
            Compute(compareLength);
            CopyOut(i, validLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t validLength, int64_t compareLength)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(compareLength - validLength), static_cast<T>(0)};

        LocalTensor<T> gradientsLocal = inQueueGradients_.AllocTensor<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.AllocTensor<T>();

        DataCopyPad(gradientsLocal, gradientsGm_[progress * tileLength_], copyParams, padParams);
        DataCopyPad(featuresLocal, featuresGm_[progress * tileLength_], copyParams, padParams);

        inQueueGradients_.EnQue(gradientsLocal);
        inQueueFeatures_.EnQue(featuresLocal);
    }

    __aicore__ inline void Compute(int64_t compareLength)
    {
        LocalTensor<T> gradientsLocal = inQueueGradients_.DeQue<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.DeQue<T>();
        LocalTensor<T> backpropsLocal = outQueueBackprops_.AllocTensor<T>();
        LocalTensor<uint8_t> compareMask = compareMaskBuf_.Get<uint8_t>();

        Duplicate(backpropsLocal, static_cast<T>(0), static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        CompareScalar(compareMask, featuresLocal, static_cast<T>(0), CMPMODE::LE, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        Select<T, uint8_t>(backpropsLocal, compareMask, backpropsLocal, gradientsLocal,
                           SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<uint32_t>(compareLength));

        outQueueBackprops_.EnQue<T>(backpropsLocal);
        inQueueGradients_.FreeTensor(gradientsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t validLength)
    {
        LocalTensor<T> backpropsLocal = outQueueBackprops_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(backpropsGm_[progress * tileLength_], backpropsLocal, copyParams);
        outQueueBackprops_.FreeTensor(backpropsLocal);
    }

private:
    TPipe *pipe_ = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueGradients_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueFeatures_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueBackprops_;
    TBuf<TPosition::VECCALC> compareMaskBuf_;
    GlobalTensor<T> gradientsGm_;
    GlobalTensor<T> featuresGm_;
    GlobalTensor<T> backpropsGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

template <typename T>
class KernelReluGradCastScalar {
public:
    __aicore__ inline KernelReluGradCastScalar() {}

    __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                const ReluGradV2TilingData *tilingData, TPipe *pipe)
    {
        pipe_ = pipe;
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx < tilingData->formerNum) {
            blockLength_ = tilingData->formerLength;
            int64_t offset = tilingData->formerLength * blockIdx;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->formerLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->formerLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->formerLength);
        } else {
            blockLength_ = tilingData->tailLength;
            int64_t offset = tilingData->formerLength * tilingData->formerNum;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->tailLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->tailLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->tailLength);
        }

        tileLength_ = tilingData->tileLength;
        pipe_->InitBuffer(inQueueGradients_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(inQueueFeatures_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(outQueueBackprops_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(gradientsFp32Buf_, tileLength_ * sizeof(float));
        pipe_->InitBuffer(featuresFp32Buf_, tileLength_ * sizeof(float));
        pipe_->InitBuffer(backpropsFp32Buf_, tileLength_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }

        int64_t alignNum = DATA_COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
        for (int64_t i = 0; i < tileNum; ++i) {
            int64_t validLength = tileLength_;
            if (i == tileNum - 1) {
                validLength = blockLength_ - (tileNum - 1) * tileLength_;
            }
            int64_t alignedLength = AlignUp(validLength, alignNum);
            CopyIn(i, validLength, alignedLength);
            Compute(validLength);
            CopyOut(i, validLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t validLength, int64_t alignedLength)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedLength - validLength), static_cast<T>(0)};

        LocalTensor<T> gradientsLocal = inQueueGradients_.AllocTensor<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.AllocTensor<T>();

        DataCopyPad(gradientsLocal, gradientsGm_[progress * tileLength_], copyParams, padParams);
        DataCopyPad(featuresLocal, featuresGm_[progress * tileLength_], copyParams, padParams);

        inQueueGradients_.EnQue(gradientsLocal);
        inQueueFeatures_.EnQue(featuresLocal);
    }

    __aicore__ inline void Compute(int64_t validLength)
    {
        LocalTensor<T> gradientsLocal = inQueueGradients_.DeQue<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.DeQue<T>();
        LocalTensor<T> backpropsLocal = outQueueBackprops_.AllocTensor<T>();
        LocalTensor<float> gradientsFp32 = gradientsFp32Buf_.Get<float>();
        LocalTensor<float> featuresFp32 = featuresFp32Buf_.Get<float>();
        LocalTensor<float> backpropsFp32 = backpropsFp32Buf_.Get<float>();

        Cast(gradientsFp32, gradientsLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(validLength));
        Cast(featuresFp32, featuresLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(validLength));
        PipeBarrier<PIPE_V>();

        for (int64_t idx = 0; idx < validLength; ++idx) {
            float featureValue = featuresFp32.GetValue(idx);
            if (featureValue > 0.0f || featureValue != featureValue) {
                backpropsFp32.SetValue(idx, gradientsFp32.GetValue(idx));
            } else {
                backpropsFp32.SetValue(idx, 0.0f);
            }
        }

        Cast(backpropsLocal, backpropsFp32, RoundMode::CAST_ROUND, static_cast<uint32_t>(validLength));
        outQueueBackprops_.EnQue<T>(backpropsLocal);
        inQueueGradients_.FreeTensor(gradientsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t validLength)
    {
        LocalTensor<T> backpropsLocal = outQueueBackprops_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(backpropsGm_[progress * tileLength_], backpropsLocal, copyParams);
        outQueueBackprops_.FreeTensor(backpropsLocal);
    }

private:
    TPipe *pipe_ = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueGradients_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueFeatures_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueBackprops_;
    TBuf<TPosition::VECCALC> gradientsFp32Buf_;
    TBuf<TPosition::VECCALC> featuresFp32Buf_;
    TBuf<TPosition::VECCALC> backpropsFp32Buf_;
    GlobalTensor<T> gradientsGm_;
    GlobalTensor<T> featuresGm_;
    GlobalTensor<T> backpropsGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

template <typename T>
class KernelReluGradCastVector {
public:
    __aicore__ inline KernelReluGradCastVector() {}

    __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                const ReluGradV2TilingData *tilingData, TPipe *pipe)
    {
        pipe_ = pipe;
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx < tilingData->formerNum) {
            blockLength_ = tilingData->formerLength;
            int64_t offset = tilingData->formerLength * blockIdx;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->formerLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->formerLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->formerLength);
        } else {
            blockLength_ = tilingData->tailLength;
            int64_t offset = tilingData->formerLength * tilingData->formerNum;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->tailLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->tailLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->tailLength);
        }

        tileLength_ = tilingData->tileLength;
        pipe_->InitBuffer(inQueueGradients_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(inQueueFeatures_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(outQueueBackprops_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(featuresFp32Buf_, tileLength_ * sizeof(float));
        pipe_->InitBuffer(compareMaskBuf_, tileLength_ * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }

        int64_t compareAlignNum = COMPARE_ALIGN_BYTES / static_cast<int64_t>(sizeof(float));
        for (int64_t i = 0; i < tileNum; ++i) {
            int64_t validLength = tileLength_;
            if (i == tileNum - 1) {
                validLength = blockLength_ - (tileNum - 1) * tileLength_;
            }
            int64_t compareLength = AlignUp(validLength, compareAlignNum);
            CopyIn(i, validLength, compareLength);
            Compute(compareLength);
            CopyOut(i, validLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t validLength, int64_t compareLength)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(compareLength - validLength), static_cast<T>(0)};

        LocalTensor<T> gradientsLocal = inQueueGradients_.AllocTensor<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.AllocTensor<T>();

        DataCopyPad(gradientsLocal, gradientsGm_[progress * tileLength_], copyParams, padParams);
        DataCopyPad(featuresLocal, featuresGm_[progress * tileLength_], copyParams, padParams);

        inQueueGradients_.EnQue(gradientsLocal);
        inQueueFeatures_.EnQue(featuresLocal);
    }

    __aicore__ inline void Compute(int64_t compareLength)
    {
        LocalTensor<T> gradientsLocal = inQueueGradients_.DeQue<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.DeQue<T>();
        LocalTensor<T> backpropsLocal = outQueueBackprops_.AllocTensor<T>();
        LocalTensor<float> featuresFp32 = featuresFp32Buf_.Get<float>();
        LocalTensor<uint8_t> compareMask = compareMaskBuf_.Get<uint8_t>();

        Cast(featuresFp32, featuresLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        Duplicate(backpropsLocal, static_cast<T>(0), static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        CompareScalar(compareMask, featuresFp32, 0.0f, CMPMODE::LE, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        Select<T, uint8_t>(backpropsLocal, compareMask, backpropsLocal, gradientsLocal,
                           SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<uint32_t>(compareLength));

        outQueueBackprops_.EnQue<T>(backpropsLocal);
        inQueueGradients_.FreeTensor(gradientsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t validLength)
    {
        LocalTensor<T> backpropsLocal = outQueueBackprops_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(backpropsGm_[progress * tileLength_], backpropsLocal, copyParams);
        outQueueBackprops_.FreeTensor(backpropsLocal);
    }

private:
    TPipe *pipe_ = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueGradients_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueFeatures_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueBackprops_;
    TBuf<TPosition::VECCALC> featuresFp32Buf_;
    TBuf<TPosition::VECCALC> compareMaskBuf_;
    GlobalTensor<T> gradientsGm_;
    GlobalTensor<T> featuresGm_;
    GlobalTensor<T> backpropsGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

template <typename T>
class KernelReluGradCastFp32Vector {
public:
    __aicore__ inline KernelReluGradCastFp32Vector() {}

    __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops,
                                const ReluGradV2TilingData *tilingData, TPipe *pipe)
    {
        pipe_ = pipe;
        int64_t blockIdx = GetBlockIdx();
        if (blockIdx < tilingData->formerNum) {
            blockLength_ = tilingData->formerLength;
            int64_t offset = tilingData->formerLength * blockIdx;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->formerLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->formerLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->formerLength);
        } else {
            blockLength_ = tilingData->tailLength;
            int64_t offset = tilingData->formerLength * tilingData->formerNum;
            gradientsGm_.SetGlobalBuffer((__gm__ T *)gradients + offset, tilingData->tailLength);
            featuresGm_.SetGlobalBuffer((__gm__ T *)features + offset, tilingData->tailLength);
            backpropsGm_.SetGlobalBuffer((__gm__ T *)backprops + offset, tilingData->tailLength);
        }

        tileLength_ = tilingData->tileLength;
        pipe_->InitBuffer(inQueueGradients_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(inQueueFeatures_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(outQueueBackprops_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_->InitBuffer(gradientsFp32Buf_, tileLength_ * sizeof(float));
        pipe_->InitBuffer(featuresFp32Buf_, tileLength_ * sizeof(float));
        pipe_->InitBuffer(compareMaskBuf_, tileLength_ * sizeof(uint8_t));
    }

    __aicore__ inline void Process()
    {
        int64_t tileNum = (blockLength_ + tileLength_ - 1) / tileLength_;
        if (tileNum == 0) {
            return;
        }

        int64_t compareAlignNum = COMPARE_ALIGN_BYTES / static_cast<int64_t>(sizeof(float));
        for (int64_t i = 0; i < tileNum; ++i) {
            int64_t validLength = tileLength_;
            if (i == tileNum - 1) {
                validLength = blockLength_ - (tileNum - 1) * tileLength_;
            }
            int64_t compareLength = AlignUp(validLength, compareAlignNum);
            CopyIn(i, validLength, compareLength);
            Compute(compareLength);
            CopyOut(i, validLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t validLength, int64_t compareLength)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(compareLength - validLength), static_cast<T>(0)};

        LocalTensor<T> gradientsLocal = inQueueGradients_.AllocTensor<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.AllocTensor<T>();

        DataCopyPad(gradientsLocal, gradientsGm_[progress * tileLength_], copyParams, padParams);
        DataCopyPad(featuresLocal, featuresGm_[progress * tileLength_], copyParams, padParams);

        inQueueGradients_.EnQue(gradientsLocal);
        inQueueFeatures_.EnQue(featuresLocal);
    }

    __aicore__ inline void Compute(int64_t compareLength)
    {
        LocalTensor<T> gradientsLocal = inQueueGradients_.DeQue<T>();
        LocalTensor<T> featuresLocal = inQueueFeatures_.DeQue<T>();
        LocalTensor<T> backpropsLocal = outQueueBackprops_.AllocTensor<T>();
        LocalTensor<float> gradientsFp32 = gradientsFp32Buf_.Get<float>();
        LocalTensor<float> featuresFp32 = featuresFp32Buf_.Get<float>();
        LocalTensor<uint8_t> compareMask = compareMaskBuf_.Get<uint8_t>();

        Cast(gradientsFp32, gradientsLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(compareLength));
        Cast(featuresFp32, featuresLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        CompareScalar(compareMask, featuresFp32, 0.0f, CMPMODE::LE, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        Duplicate(featuresFp32, 0.0f, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        Select<float, uint8_t>(gradientsFp32, compareMask, featuresFp32, gradientsFp32,
                               SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<uint32_t>(compareLength));
        PipeBarrier<PIPE_V>();
        Cast(backpropsLocal, gradientsFp32, RoundMode::CAST_ROUND, static_cast<uint32_t>(compareLength));

        outQueueBackprops_.EnQue<T>(backpropsLocal);
        inQueueGradients_.FreeTensor(gradientsLocal);
        inQueueFeatures_.FreeTensor(featuresLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t validLength)
    {
        LocalTensor<T> backpropsLocal = outQueueBackprops_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validLength * sizeof(T)), 0, 0, 0};
        DataCopyPad(backpropsGm_[progress * tileLength_], backpropsLocal, copyParams);
        outQueueBackprops_.FreeTensor(backpropsLocal);
    }

private:
    TPipe *pipe_ = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueGradients_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueFeatures_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueBackprops_;
    TBuf<TPosition::VECCALC> gradientsFp32Buf_;
    TBuf<TPosition::VECCALC> featuresFp32Buf_;
    TBuf<TPosition::VECCALC> compareMaskBuf_;
    GlobalTensor<T> gradientsGm_;
    GlobalTensor<T> featuresGm_;
    GlobalTensor<T> backpropsGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

}  // namespace NsReluGradV2

#endif
