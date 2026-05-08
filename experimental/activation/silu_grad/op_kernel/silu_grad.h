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
 * @file silu_grad.h
 */
#ifndef SILU_GRAD_H
#define SILU_GRAD_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_grad_tiling_data.h"
#include "silu_grad_tiling_key.h"

namespace NsSiluGrad {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t COMPUTE_CHUNK = SILU_GRAD_COMPUTE_CHUNK;

template <typename T>
class KernelSiluGrad {
public:
    __aicore__ inline KernelSiluGrad() {}

    __aicore__ inline void Init(
        GM_ADDR dy, GM_ADDR x, GM_ADDR dx,
        const SiluGradTilingData* tilingData)
    {
        uint32_t coreIdx = GetBlockIdx();
        uint32_t launchedCoreNum = GetBlockNum();

        startOffset_ = coreIdx * tilingData->coreSize;
        processLength_ = (coreIdx == launchedCoreNum - 1U) ?
                         (tilingData->coreSize + tilingData->coreRemain) :
                         tilingData->coreSize;
        tileLength_ = tilingData->tilingSize;

        dyGm_.SetGlobalBuffer((__gm__ T*)dy + startOffset_, processLength_);
        xGm_.SetGlobalBuffer((__gm__ T*)x + startOffset_, processLength_);
        dxGm_.SetGlobalBuffer((__gm__ T*)dx + startOffset_, processLength_);

        pipe_.InitBuffer(inQueueDY_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueDX_, BUFFER_NUM, tileLength_ * sizeof(T));

        // 中间计算缓冲区 - 9个
        pipe_.InitBuffer(negXBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(expNegXBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(onePlusExpBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(sigmoidXBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(oneMinusSigmoidBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(xMulOneMinusBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(onePlusXMulBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(sigmoidMulBuf_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(constBuf_, tileLength_ * sizeof(float));

        // 类型转换缓冲区 - 3个
        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(castDYBuf_, tileLength_ * sizeof(float));
            pipe_.InitBuffer(castXBuf_, tileLength_ * sizeof(float));
            pipe_.InitBuffer(castDXBuf_, tileLength_ * sizeof(float));
        }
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
        LocalTensor<T> dyLocal = inQueueDY_.AllocTensor<T>();
        LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();

        if (length == tileLength_) {
            DataCopy(dyLocal, dyGm_[offset], length);
            DataCopy(xLocal, xGm_[offset], length);
        } else {
            AscendC::DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = length * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            AscendC::DataCopyPad(dyLocal, dyGm_[offset], copyParams, {false, 0, 0, 0});
            AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, {false, 0, 0, 0});
        }

        inQueueDY_.EnQue(dyLocal);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline LocalTensor<float> PreDeQueCastDY(uint32_t length)
    {
        if constexpr (std::is_same_v<T, float>) {
            return inQueueDY_.DeQue<float>();
        } else {
            LocalTensor<float> dyCalc = castDYBuf_.Get<float>();
            LocalTensor<T> dyRaw = inQueueDY_.DeQue<T>();
            Cast(dyCalc, dyRaw, RoundMode::CAST_NONE, length);
            inQueueDY_.FreeTensor(dyRaw);
            return dyCalc;
        }
    }

    __aicore__ inline LocalTensor<float> PreDeQueCastX(uint32_t length)
    {
        if constexpr (std::is_same_v<T, float>) {
            return inQueueX_.DeQue<float>();
        } else {
            LocalTensor<float> xCalc = castXBuf_.Get<float>();
            LocalTensor<T> xRaw = inQueueX_.DeQue<T>();
            Cast(xCalc, xRaw, RoundMode::CAST_NONE, length);
            inQueueX_.FreeTensor(xRaw);
            return xCalc;
        }
    }

    __aicore__ inline LocalTensor<float> PreAllocateDX()
    {
        if constexpr (std::is_same_v<T, float>) {
            return outQueueDX_.AllocTensor<float>();
        } else {
            return castDXBuf_.Get<float>();
        }
    }

    __aicore__ inline void PostReleaseCastEnQue(LocalTensor<float>& dxCalc, uint32_t length)
    {
        if constexpr (std::is_same_v<T, float>) {
            outQueueDX_.EnQue(dxCalc);
        } else {
            LocalTensor<T> dxLocal = outQueueDX_.AllocTensor<T>();
            Cast(dxLocal, dxCalc, RoundMode::CAST_ROUND, length);
            outQueueDX_.EnQue(dxLocal);
        }
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<float> dyLocal = PreDeQueCastDY(length);
        LocalTensor<float> xLocal = PreDeQueCastX(length);
        LocalTensor<float> dxLocal = PreAllocateDX();

        LocalTensor<float> negX = negXBuf_.Get<float>();
        LocalTensor<float> expNegX = expNegXBuf_.Get<float>();
        LocalTensor<float> onePlusExp = onePlusExpBuf_.Get<float>();
        LocalTensor<float> sigmoidX = sigmoidXBuf_.Get<float>();
        LocalTensor<float> oneMinusSigmoid = oneMinusSigmoidBuf_.Get<float>();
        LocalTensor<float> xMulOneMinus = xMulOneMinusBuf_.Get<float>();
        LocalTensor<float> onePlusXMul = onePlusXMulBuf_.Get<float>();
        LocalTensor<float> sigmoidMul = sigmoidMulBuf_.Get<float>();
        LocalTensor<float> constBuf = constBuf_.Get<float>();

        const float one = 1.0f;
        const float negOne = -1.0f;

        Duplicate(constBuf, negOne, length);
        Mul(negX, xLocal, constBuf, length);

        Exp(expNegX, negX, length);

        Duplicate(constBuf, one, length);
        Add(onePlusExp, constBuf, expNegX, length);

        Duplicate(constBuf, one, length);
        Div(sigmoidX, constBuf, onePlusExp, length);

        Duplicate(constBuf, one, length);
        Sub(oneMinusSigmoid, constBuf, sigmoidX, length);

        Mul(xMulOneMinus, xLocal, oneMinusSigmoid, length);

        Duplicate(constBuf, one, length);
        Add(onePlusXMul, constBuf, xMulOneMinus, length);

        Mul(sigmoidMul, sigmoidX, onePlusXMul, length);

        Mul(dxLocal, dyLocal, sigmoidMul, length);

        PostReleaseCastEnQue(dxLocal, length);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<T> dxLocal = outQueueDX_.DeQue<T>();
        if (length == tileLength_) {
            DataCopy(dxGm_[offset], dxLocal, length);
        } else {
            AscendC::DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = length * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            AscendC::DataCopyPad(dxGm_[offset], dxLocal, copyParams);
        }
        outQueueDX_.FreeTensor(dxLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDY_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueDX_;

    // 中间计算缓冲区 - 9个
    TBuf<QuePosition::VECCALC> negXBuf_;
    TBuf<QuePosition::VECCALC> expNegXBuf_;
    TBuf<QuePosition::VECCALC> onePlusExpBuf_;
    TBuf<QuePosition::VECCALC> sigmoidXBuf_;
    TBuf<QuePosition::VECCALC> oneMinusSigmoidBuf_;
    TBuf<QuePosition::VECCALC> xMulOneMinusBuf_;
    TBuf<QuePosition::VECCALC> onePlusXMulBuf_;
    TBuf<QuePosition::VECCALC> sigmoidMulBuf_;
    TBuf<QuePosition::VECCALC> constBuf_;

    // 类型转换缓冲区 - 3个（仅非float32路径）
    TBuf<QuePosition::VECCALC> castDYBuf_;
    TBuf<QuePosition::VECCALC> castXBuf_;
    TBuf<QuePosition::VECCALC> castDXBuf_;

    GlobalTensor<T> dyGm_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> dxGm_;

    uint32_t startOffset_ = 0;
    uint32_t processLength_ = 0;
    uint32_t tileLength_ = 0;
};

} // namespace NsSiluGrad

#endif // SILU_GRAD_H