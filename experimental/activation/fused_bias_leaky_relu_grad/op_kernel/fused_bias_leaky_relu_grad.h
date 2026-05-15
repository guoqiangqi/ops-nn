/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file fused_bias_leaky_relu_grad.h
 * \brief FusedBiasLeakyReluGrad kernel class definitions
 *
 * Computation: x_grad = scale * y_grad * (features > 0 ? 1 : negative_slope)
 *
 * Two kernel implementations selected at compile time via the tiling key:
 *   - FusedBiasLeakyReluGradDirect<T, BUFFER_MODE>: T = float, computes in fp32.
 *   - FusedBiasLeakyReluGradCastFp32<T, BUFFER_MODE>: T = half, casts inputs
 *     to fp32, computes in fp32, casts back to fp16.
 *
 * Both paths build the per-lane multiplier with a pure-arithmetic step function
 * (no Compare/Select), which keeps the buffer count small and avoids the
 * Compare-mask alignment requirement:
 *
 *     mult = max(min(features * BIG, 1.0f), 0.0f)   // step(features)
 *     mult = mult * (1 - negative_slope) + negative_slope
 *     out  = scale * y_grad * mult
 *
 * BIG = 1e30f saturates any fp32 feature whose absolute value is > 1e-22 to
 * +/-1, putting features <= 0 on the negative_slope branch (which matches the
 * legacy TBE 'le' branch). features == 0 maps to step = 0 -> negative_slope,
 * also matching legacy TBE.
 */
#ifndef FUSED_BIAS_LEAKY_RELU_GRAD_H
#define FUSED_BIAS_LEAKY_RELU_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fused_bias_leaky_relu_grad_tiling_data.h"
#include "fused_bias_leaky_relu_grad_tiling_key.h"

namespace NsFusedBiasLeakyReluGrad {

using namespace AscendC;

// Saturation factor used by the step-function trick. 1e30 is a comfortable
// fp32 saturator: any feature with |x| > 1e-22 collapses to +/-inf range and
// then to {0, 1} after Min/Max.
__aicore__ constexpr float STEP_SATURATION_BIG = 1.0e30f;

// ============================================================================
// FusedBiasLeakyReluGradDirect: fp32 native path
// ============================================================================
template <typename T, int BUFFER_MODE>
class FusedBiasLeakyReluGradDirect {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline FusedBiasLeakyReluGradDirect() {}

    __aicore__ inline void Init(GM_ADDR yGrad, GM_ADDR features, GM_ADDR xGrad,
                                 const FusedBiasLeakyReluGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueYGrad;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueFeatures;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> multBuf;

    GlobalTensor<T> inputGMYGrad;
    GlobalTensor<T> inputGMFeatures;
    GlobalTensor<T> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.2f;
    float scale_ = 1.414213562373f;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradDirect<T, BUFFER_MODE>::Init(
    GM_ADDR yGrad, GM_ADDR features, GM_ADDR xGrad,
    const FusedBiasLeakyReluGradTilingData* tilingData)
{
    int64_t blockOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
    int64_t remainder = tilingData->totalNum - blockOffset;
    blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
    ubLength_ = tilingData->ubFactor;
    negativeSlope_ = tilingData->negativeSlope;
    scale_ = tilingData->scale;

    if (blockLength_ <= 0) {
        return;
    }

    inputGMYGrad.SetGlobalBuffer((__gm__ T*)yGrad + blockOffset, blockLength_);
    inputGMFeatures.SetGlobalBuffer((__gm__ T*)features + blockOffset, blockLength_);
    outputGM.SetGlobalBuffer((__gm__ T*)xGrad + blockOffset, blockLength_);

    pipe.InitBuffer(inputQueueYGrad, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueFeatures, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(multBuf, ubLength_ * sizeof(T));
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradDirect<T, BUFFER_MODE>::CopyIn(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yGradLocal = inputQueueYGrad.template AllocTensor<T>();
    LocalTensor<T> featuresLocal = inputQueueFeatures.template AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(yGradLocal, inputGMYGrad[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(featuresLocal, inputGMFeatures[progress * ubLength_], copyParams, {false, 0, 0, 0});

    inputQueueYGrad.EnQue(yGradLocal);
    inputQueueFeatures.EnQue(featuresLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradDirect<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    LocalTensor<T> yGradLocal = inputQueueYGrad.template DeQue<T>();
    LocalTensor<T> featuresLocal = inputQueueFeatures.template DeQue<T>();
    LocalTensor<T> outLocal = outputQueue.template AllocTensor<T>();
    LocalTensor<T> mult = multBuf.Get<T>();

    int64_t computeNum = currentNum;
    T oneMinusAlpha = static_cast<T>(1.0f - negativeSlope_);
    T alpha = static_cast<T>(negativeSlope_);
    T scale = static_cast<T>(scale_);

    // step(features) = max(min(features * BIG, 1), 0)
    Muls(mult, featuresLocal, static_cast<T>(STEP_SATURATION_BIG), computeNum);
    PipeBarrier<PIPE_V>();
    Mins(mult, mult, static_cast<T>(1.0f), computeNum);
    PipeBarrier<PIPE_V>();
    Maxs(mult, mult, static_cast<T>(0.0f), computeNum);
    PipeBarrier<PIPE_V>();

    // mult = step * (1 - alpha) + alpha
    Muls(mult, mult, oneMinusAlpha, computeNum);
    PipeBarrier<PIPE_V>();
    Adds(mult, mult, alpha, computeNum);
    PipeBarrier<PIPE_V>();

    // out = y_grad * mult
    Mul(outLocal, yGradLocal, mult, computeNum);
    PipeBarrier<PIPE_V>();
    // out = out * scale
    Muls(outLocal, outLocal, scale, computeNum);

    outputQueue.template EnQue<T>(outLocal);
    inputQueueYGrad.FreeTensor(yGradLocal);
    inputQueueFeatures.FreeTensor(featuresLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradDirect<T, BUFFER_MODE>::CopyOut(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outLocal = outputQueue.template DeQue<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(outputGM[progress * ubLength_], outLocal, copyParams);
    outputQueue.FreeTensor(outLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradDirect<T, BUFFER_MODE>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

// ============================================================================
// FusedBiasLeakyReluGradCastFp32: fp16 path with fp32 intermediate
// ============================================================================
template <typename T, int BUFFER_MODE>
class FusedBiasLeakyReluGradCastFp32 {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline FusedBiasLeakyReluGradCastFp32() {}

    __aicore__ inline void Init(GM_ADDR yGrad, GM_ADDR features, GM_ADDR xGrad,
                                 const FusedBiasLeakyReluGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueYGrad;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueFeatures;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;

    TBuf<QuePosition::VECCALC> yGradFp32Buf;
    TBuf<QuePosition::VECCALC> featuresFp32Buf;
    TBuf<QuePosition::VECCALC> multBuf;

    GlobalTensor<T> inputGMYGrad;
    GlobalTensor<T> inputGMFeatures;
    GlobalTensor<T> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.2f;
    float scale_ = 1.414213562373f;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradCastFp32<T, BUFFER_MODE>::Init(
    GM_ADDR yGrad, GM_ADDR features, GM_ADDR xGrad,
    const FusedBiasLeakyReluGradTilingData* tilingData)
{
    int64_t blockOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
    int64_t remainder = tilingData->totalNum - blockOffset;
    blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
    ubLength_ = tilingData->ubFactor;
    negativeSlope_ = tilingData->negativeSlope;
    scale_ = tilingData->scale;

    if (blockLength_ <= 0) {
        return;
    }

    inputGMYGrad.SetGlobalBuffer((__gm__ T*)yGrad + blockOffset, blockLength_);
    inputGMFeatures.SetGlobalBuffer((__gm__ T*)features + blockOffset, blockLength_);
    outputGM.SetGlobalBuffer((__gm__ T*)xGrad + blockOffset, blockLength_);

    pipe.InitBuffer(inputQueueYGrad, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueFeatures, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(T));

    pipe.InitBuffer(yGradFp32Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(featuresFp32Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(multBuf, ubLength_ * sizeof(float));
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradCastFp32<T, BUFFER_MODE>::CopyIn(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yGradLocal = inputQueueYGrad.template AllocTensor<T>();
    LocalTensor<T> featuresLocal = inputQueueFeatures.template AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(yGradLocal, inputGMYGrad[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(featuresLocal, inputGMFeatures[progress * ubLength_], copyParams, {false, 0, 0, 0});

    inputQueueYGrad.EnQue(yGradLocal);
    inputQueueFeatures.EnQue(featuresLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradCastFp32<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    LocalTensor<T> yGradLocal = inputQueueYGrad.template DeQue<T>();
    LocalTensor<T> featuresLocal = inputQueueFeatures.template DeQue<T>();
    LocalTensor<T> outLocal = outputQueue.template AllocTensor<T>();

    LocalTensor<float> yGradFp32 = yGradFp32Buf.Get<float>();
    LocalTensor<float> featuresFp32 = featuresFp32Buf.Get<float>();
    LocalTensor<float> mult = multBuf.Get<float>();

    int64_t computeNum = currentNum;

    // Cast inputs fp16 -> fp32
    Cast(yGradFp32, yGradLocal, RoundMode::CAST_NONE, computeNum);
    Cast(featuresFp32, featuresLocal, RoundMode::CAST_NONE, computeNum);
    PipeBarrier<PIPE_V>();

    // step(features) = max(min(features_fp32 * BIG, 1), 0)
    Muls(mult, featuresFp32, STEP_SATURATION_BIG, computeNum);
    PipeBarrier<PIPE_V>();
    Mins(mult, mult, 1.0f, computeNum);
    PipeBarrier<PIPE_V>();
    Maxs(mult, mult, 0.0f, computeNum);
    PipeBarrier<PIPE_V>();

    // mult = step * (1 - negative_slope) + negative_slope
    Muls(mult, mult, 1.0f - negativeSlope_, computeNum);
    PipeBarrier<PIPE_V>();
    Adds(mult, mult, negativeSlope_, computeNum);
    PipeBarrier<PIPE_V>();

    // out_fp32 = y_grad_fp32 * mult (reuse yGradFp32 as out scratch)
    Mul(yGradFp32, yGradFp32, mult, computeNum);
    PipeBarrier<PIPE_V>();
    Muls(yGradFp32, yGradFp32, scale_, computeNum);
    PipeBarrier<PIPE_V>();

    // Cast back fp32 -> fp16
    Cast(outLocal, yGradFp32, RoundMode::CAST_RINT, computeNum);

    outputQueue.template EnQue<T>(outLocal);
    inputQueueYGrad.FreeTensor(yGradLocal);
    inputQueueFeatures.FreeTensor(featuresLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradCastFp32<T, BUFFER_MODE>::CopyOut(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outLocal = outputQueue.template DeQue<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(outputGM[progress * ubLength_], outLocal, copyParams);
    outputQueue.FreeTensor(outLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FusedBiasLeakyReluGradCastFp32<T, BUFFER_MODE>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsFusedBiasLeakyReluGrad

#endif // FUSED_BIAS_LEAKY_RELU_GRAD_H
