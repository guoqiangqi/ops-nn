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
 * @file shrink.h
 * @brief Shrink Kernel class (arch35)
 *
 * Template parameters:
 *   - T: data type (half / float / bfloat16_t)
 *   - BUFFER_MODE: buffer mode (0=single, 1=double)
 *
 * BF16 strategy: Cast BF16→FP32 → shared FP32 Compute → Cast FP32→BF16
 * FP16/FP32 use native type directly. All paths share the same compute logic:
 *   1. Compares(self < -lambd) -> maskNeg
 *   2. Compares(self > lambd) -> maskPos
 *   3. outLocal = self + (-bias) using Adds
 *   4. Select using maskPos: where maskPos=1 keep self-bias, else pick 0
 *   5. midLocal = self + bias using Adds
 *   6. Select using maskNeg: where maskNeg=1 pick self+bias, else keep current
 */
#ifndef SHRINK_H
#define SHRINK_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "shrink_tiling_data.h"
#include "shrink_tiling_key.h"

namespace NsShrink {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class Shrink {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline Shrink() {};

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR out,
                                const ShrinkTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe_;
    // 2 queues (input, output) + 1 compute buffer (mid)
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;

    // Mid buffer: pure compute, no MTE pipeline needed, saves double-buffer overhead
    TBuf<TPosition::VECCALC> midBuf_;

    // Mask buffers for Compares output (bitmask: 1 bit per element)
    TBuf<TPosition::VECCALC> maskBuf1_;
    TBuf<TPosition::VECCALC> maskBuf2_;

    // BF16专用: FP32计算缓冲 (仅bfloat16_t实例化时分配)
    TBuf<TPosition::VECCALC> inBufFP32_;
    TBuf<TPosition::VECCALC> midBufFP32_;

    GlobalTensor<T> gmIn_;
    GlobalTensor<T> gmOut_;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float lambd_ = 0.5f;
    float bias_ = 0.0f;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::Init(
    GM_ADDR self, GM_ADDR out,
    const ShrinkTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    lambd_ = tilingData->lambd;
    bias_ = tilingData->bias;

    int64_t offset = tilingData->blockFactor * AscendC::GetBlockIdx();
    gmIn_.SetGlobalBuffer((__gm__ T*)self + offset, blockLength_);
    gmOut_.SetGlobalBuffer((__gm__ T*)out + offset, blockLength_);

    // 2 data queues + 1 compute buffer
    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(midBuf_, ubLength_ * (std::is_same_v<T, bfloat16_t> ? sizeof(float) : sizeof(T)));

    // Mask buffers: ubLength/8 bytes, 32-byte aligned, minimum 32 bytes
    int64_t maskBytes = (ubLength_ / 8 + 31) & ~31;
    if (maskBytes < 32) maskBytes = 32;
    pipe_.InitBuffer(maskBuf1_, maskBytes);
    pipe_.InitBuffer(maskBuf2_, maskBytes);

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        pipe_.InitBuffer(inBufFP32_,  ubLength_ * sizeof(float));
        pipe_.InitBuffer(midBufFP32_, ubLength_ * sizeof(float));
    }
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueue_.template AllocTensor<T>();

    // byteLen is uint16_t (max 65535); Tiling ensures currentNum * sizeof(T) <= 65535
    DataCopyPad(inLocal, gmIn_[progress * ubLength_],
        {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0},
        {false, 0, 0, 0});

    inputQueue_.EnQue(inLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outLocal = outputQueue_.template DeQue<T>();

    // byteLen is uint16_t (max 65535); Tiling ensures currentNum * sizeof(T) <= 65535
    DataCopyPad(gmOut_[progress * ubLength_], outLocal,
        {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0});

    outputQueue_.FreeTensor(outLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    // ComputeT: BF16 uses float32, FP16/FP32 use native type
    // All paths share the same compute logic below
    using ComputeT = typename std::conditional<std::is_same_v<T, bfloat16_t>, float, T>::type;

    LocalTensor<T>  inLocal  = inputQueue_.template DeQue<T>();
    LocalTensor<T>  outLocal = outputQueue_.template AllocTensor<T>();
    LocalTensor<uint8_t> maskNeg = maskBuf1_.template Get<uint8_t>();
    LocalTensor<uint8_t> maskPos = maskBuf2_.template Get<uint8_t>();

    int64_t computeAlign = 256 / sizeof(ComputeT);
    int64_t computeNum = ((currentNum + computeAlign - 1) / computeAlign) * computeAlign;

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        // ==================== BF16: 升精度到FP32, 复用FP32计算, 降精度回BF16 ====================
        LocalTensor<float>      ctIn  = inBufFP32_.template Get<float>();
        LocalTensor<float>      ctMid = midBufFP32_.template Get<float>();
        LocalTensor<float>      ctOut = midBuf_.template Get<float>();

        Cast(ctIn, inLocal, RoundMode::CAST_NONE, currentNum);

        // === 共享 FP32 Compute 逻辑 (与 FP32 路径一致) ===
        Compares(maskNeg, ctIn, static_cast<float>(-lambd_), CMPMODE::LT, computeNum);
        Compares(maskPos, ctIn, static_cast<float>(lambd_),  CMPMODE::GT, computeNum);
        float negBias = static_cast<float>(-bias_);
        Adds(ctOut, ctIn, negBias, currentNum);
        Duplicate(ctMid, 0.0f, currentNum);
        Select(ctOut, maskPos, ctOut, ctMid, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentNum);
        float posBias = static_cast<float>(bias_);
        Adds(ctMid, ctIn, posBias, currentNum);
        Select(ctOut, maskNeg, ctMid, ctOut, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentNum);
        // === 共享逻辑结束 ===

        Cast(outLocal, ctOut, RoundMode::CAST_RINT, currentNum);

    } else {
        // ==================== FP16 / FP32: 原生类型直接计算 ====================
        LocalTensor<T> ctMid = midBuf_.template Get<T>();

        Compares(maskNeg, inLocal, static_cast<T>(-lambd_), CMPMODE::LT, computeNum);
        Compares(maskPos, inLocal, static_cast<T>(lambd_),  CMPMODE::GT, computeNum);
        T negBias = static_cast<T>(-bias_);
        Adds(outLocal, inLocal, negBias, currentNum);
        Duplicate(ctMid, static_cast<T>(0.0f), currentNum);
        Select(outLocal, maskPos, outLocal, ctMid, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentNum);
        T posBias = static_cast<T>(bias_);
        Adds(ctMid, inLocal, posBias, currentNum);
        Select(outLocal, maskNeg, ctMid, outLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, currentNum);
    }

    outputQueue_.template EnQue<T>(outLocal);
    inputQueue_.FreeTensor(inLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::Process()
{
    if (blockLength_ <= 0) return;

    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsShrink

#endif // SHRINK_H
