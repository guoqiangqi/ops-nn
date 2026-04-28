/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file elu_grad_v2.h
 */
#ifndef ELU_GRAD_V2_H
#define ELU_GRAD_V2_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "elu_grad_v2_tiling_data.h"
#include "elu_grad_v2_tiling_key.h"

namespace NsEluGradV2 {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t COMPUTE_CHUNK = ELU_GRAD_V2_COMPUTE_CHUNK;

template <typename T>
class KernelEluGradV2 {
public:
    __aicore__ inline KernelEluGradV2() {}

    __aicore__ inline void Init(
        GM_ADDR grads, GM_ADDR activations, GM_ADDR y, const EluGradV2TilingData* tilingData)
    {
        uint32_t coreIdx = GetBlockIdx();
        uint32_t launchedCoreNum = GetBlockNum();

        startOffset_ = coreIdx * tilingData->coreSize;
        processLength_ =
            (coreIdx == launchedCoreNum - 1U) ? (tilingData->coreSize + tilingData->coreRemain) : tilingData->coreSize;
        tileLength_ = tilingData->blockSize;
        gradsGm_.SetGlobalBuffer((__gm__ T*)grads + startOffset_, processLength_);
        activationsGm_.SetGlobalBuffer((__gm__ T*)activations + startOffset_, processLength_);
        yGm_.SetGlobalBuffer((__gm__ T*)y + startOffset_, processLength_);

        isResult_ = tilingData->isResult;
        factorPos_ = tilingData->scale;
        factorNeg_ = tilingData->alpha * tilingData->scale * tilingData->inputScale;
        inputScale_ = tilingData->inputScale;

        pipe_.InitBuffer(inQueueGrads_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(inQueueAct_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(T));

        pipe_.InitBuffer(calcBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(maskBuf_, tileLength_ * sizeof(uint8_t));

        pipe_.InitBuffer(castGradsBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(castActBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(castYBuf_, tileLength_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t loopCount = processLength_ / tileLength_;
        uint32_t lastLength = processLength_ % tileLength_;

        for (uint32_t i = 0; i < loopCount; ++i) {
            CopyIn(i * tileLength_, tileLength_);
            Compute(tileLength_);
            CopyOut(i * tileLength_, tileLength_);
        }
        if (lastLength > 0U) {
            CopyIn(loopCount * tileLength_, lastLength);
            Compute(lastLength);
            CopyOut(loopCount * tileLength_, lastLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<T> gradsLocal = inQueueGrads_.AllocTensor<T>();
        LocalTensor<T> actLocal = inQueueAct_.AllocTensor<T>();
        if (length == tileLength_) {
            DataCopy(gradsLocal, gradsGm_[offset], length);
            DataCopy(actLocal, activationsGm_[offset], length);
        } else {
            AscendC::DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = length * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            AscendC::DataCopyPad(gradsLocal, gradsGm_[offset], copyParams, {false, 0, 0, 0});
            AscendC::DataCopyPad(actLocal, activationsGm_[offset], copyParams, {false, 0, 0, 0});
        }
        inQueueGrads_.EnQue(gradsLocal);
        inQueueAct_.EnQue(actLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<T> gradsRaw = inQueueGrads_.DeQue<T>();
        LocalTensor<T> actRaw = inQueueAct_.DeQue<T>();
        LocalTensor<T> yRaw = outQueueY_.AllocTensor<T>();

        uint32_t regularLength = (length / COMPUTE_CHUNK) * COMPUTE_CHUNK;
        uint32_t paddedLength = regularLength;
        if (length > regularLength) {
            paddedLength += COMPUTE_CHUNK;
        }

        LocalTensor<float> gradsF32;
        LocalTensor<float> actF32;
        LocalTensor<float> yF32;
        if constexpr (std::is_same_v<T, float>) {
            gradsF32 = gradsRaw;
            actF32 = actRaw;
            yF32 = yRaw;
        } else {
            gradsF32 = castGradsBuf_.Get<float>();
            actF32 = castActBuf_.Get<float>();
            yF32 = castYBuf_.Get<float>();
            Cast(gradsF32, gradsRaw, RoundMode::CAST_NONE, paddedLength);
            Cast(actF32, actRaw, RoundMode::CAST_NONE, paddedLength);
            PipeBarrier<PIPE_V>();
        }

        for (uint32_t offset = 0; offset < regularLength; offset += COMPUTE_CHUNK) {
            ComputeChunk(gradsF32, actF32, yF32, offset, COMPUTE_CHUNK);
        }
        if (length > regularLength) {
            // Run the short tail on a fully padded vector chunk to avoid irregular Exp/Select lengths.
            ComputeChunk(gradsF32, actF32, yF32, regularLength, COMPUTE_CHUNK);
        }

        if constexpr (!std::is_same_v<T, float>) {
            Cast(yRaw, yF32, RoundMode::CAST_RINT, paddedLength);
            PipeBarrier<PIPE_V>();
        }

        outQueueY_.EnQue(yRaw);
        inQueueGrads_.FreeTensor(gradsRaw);
        inQueueAct_.FreeTensor(actRaw);
    }

    __aicore__ inline void ComputeChunk(
        LocalTensor<float> gradsF32, LocalTensor<float> actF32, LocalTensor<float> yF32,
        uint32_t offset, uint32_t currentLength)
    {
        LocalTensor<float> tmp = calcBuf_.Get<float>();
        LocalTensor<uint8_t> mask = maskBuf_.Get<uint8_t>();
        LocalTensor<float> gradsChunk = gradsF32[offset];
        LocalTensor<float> actChunk = actF32[offset];
        LocalTensor<float> yChunk = yF32[offset];
        LocalTensor<float> tmpChunk = tmp[offset];
        LocalTensor<uint8_t> maskChunk = mask[offset];
        CompareScalar(maskChunk, actChunk, 0.0F, CMPMODE::LE, currentLength);

        if (isResult_) {
            Adds(tmpChunk, actChunk, factorNeg_ / inputScale_, currentLength);
            PipeBarrier<PIPE_V>();
            Muls(tmpChunk, tmpChunk, inputScale_, currentLength);
            PipeBarrier<PIPE_V>();
            Mul(tmpChunk, tmpChunk, gradsChunk, currentLength);
        } else {
            Muls(tmpChunk, actChunk, inputScale_, currentLength);
            PipeBarrier<PIPE_V>();
            Exp(tmpChunk, tmpChunk, currentLength);
            PipeBarrier<PIPE_V>();
            Muls(tmpChunk, tmpChunk, factorNeg_, currentLength);
            PipeBarrier<PIPE_V>();
            Mul(tmpChunk, tmpChunk, gradsChunk, currentLength);
        }
        PipeBarrier<PIPE_V>();

        Muls(actChunk, gradsChunk, factorPos_, currentLength);
        PipeBarrier<PIPE_V>();
        Select(yChunk, maskChunk, tmpChunk, actChunk, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentLength);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<T> yLocal = outQueueY_.DeQue<T>();
        if (length == tileLength_) {
            DataCopy(yGm_[offset], yLocal, length);
        } else {
            AscendC::DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = length * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            AscendC::DataCopyPad(yGm_[offset], yLocal, copyParams);
        }
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGrads_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueAct_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TBuf<QuePosition::VECCALC> calcBuf_;
    TBuf<QuePosition::VECCALC> maskBuf_;
    TBuf<QuePosition::VECCALC> castGradsBuf_;
    TBuf<QuePosition::VECCALC> castActBuf_;
    TBuf<QuePosition::VECCALC> castYBuf_;
    GlobalTensor<T> gradsGm_;
    GlobalTensor<T> activationsGm_;
    GlobalTensor<T> yGm_;
    uint32_t startOffset_ = 0;
    uint32_t processLength_ = 0;
    uint32_t tileLength_ = 0;
    float factorPos_ = 1.0F;
    float factorNeg_ = 1.0F;
    float inputScale_ = 1.0F;
    bool isResult_ = false;
};

} // namespace NsEluGradV2

#endif // ELU_GRAD_V2_H
