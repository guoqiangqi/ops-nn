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
 * \file fast_gelu_v2.h
 * \brief FastGeluV2 算子 kernel 类定义（arch35 架构）
 *
 * 计算公式：
 *   FastGeluV2(x) = x * (sgn(x) * [(a/2) * (clip(|x|, max=-b) + b)^2 + 0.5] + 0.5)
 *   sgn(x) = (x + eps) / |x + eps|, eps = 1e-12
 *
 * 模板参数：
 *   - T: 数据类型（float / half / bfloat16_t）
 *   - BUFFER_MODE: 缓冲模式（0=单缓冲, 1=双缓冲）
 *
 * 精度策略：
 *   float32 路径：直接在 float 精度下计算，无 Cast。
 *   float16 路径：输入/输出使用 half，12 步中间计算全部在 float32 下进行，首尾各一次 Cast。
 *     目的：规避 fp16 下 Mins/Adds 对称消除失效，以及 eps=1e-12 underflow 成 0 的问题。
 *   bfloat16 路径：输入/输出使用 bfloat16_t，12 步中间计算全部在 float32 下进行，首尾各一次 Cast。
 *     目的：Abs 和 Div API 在 Ascend950 上不支持 bfloat16_t，必须 Cast 到 float32 计算。
 *
 * Buffer 策略：
 *   float32：input queue (float) + output queue (float) + 3 个 tmp buffer (float)。
 *   float16：input queue (half) + output queue (half) + 3 个 tmp buffer (float32)。
 *   bfloat16：input queue (bfloat16_t) + output queue (bfloat16_t) + 3 个 tmp buffer (float32)。
 *   tmp buffer 在 tiling 中按 4 B/elem 预算，确保 UB 空间足够。
 */
#ifndef FAST_GELU_V2_H
#define FAST_GELU_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fast_gelu_v2_tiling_data.h"
#include "fast_gelu_v2_tiling_key.h"

namespace NsFastGeluV2 {

using namespace AscendC;

template <typename T, int BUFFER_MODE>
class FastGeluV2 {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;
    // Whether T is float (direct compute) or needs Cast to float (half/bfloat16)
    static constexpr bool NEED_CAST = !std::is_same<T, float>::value;

public:
    __aicore__ inline FastGeluV2(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const FastGeluV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

    // Core compute: 12-step FastGeluV2 in float precision
    __aicore__ inline void ComputeCore(
        AscendC::LocalTensor<float>& xFloat,
        AscendC::LocalTensor<float>& yFloat,
        AscendC::LocalTensor<float>& tmp1,
        AscendC::LocalTensor<float>& tmp2,
        AscendC::LocalTensor<float>& tmp3,
        int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;
    TBuf<QuePosition::VECCALC> tmpBuf3;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;

    // Pre-computed scalar parameters (set in Init), always fp32 precision
    float eps_;
    float aHalf_;    // a / 2
    float negB_;     // -b
    float paramB_;   // b
    float halfVal_;  // 0.5
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void FastGeluV2<T, BUFFER_MODE>::Init(GM_ADDR x, GM_ADDR y,
    const FastGeluV2TilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    // Initialize queues with buffer size (input/output: T)
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));

    // Initialize temporary buffers as float32 (all compute paths use fp32 intermediates)
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf3, ubLength_ * sizeof(float));

    // Pre-compute scalar constants (fp32 precision)
    eps_ = 1e-12f;
    aHalf_ = tilingData->paramA / 2.0f;
    negB_ = -(tilingData->paramB);
    paramB_ = tilingData->paramB;
    halfVal_ = 0.5f;
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FastGeluV2<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueueX.EnQue(xLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FastGeluV2<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

// Core 12-step compute in float precision (shared by all dtype paths)
template <typename T, int BUFFER_MODE>
__aicore__ inline void FastGeluV2<T, BUFFER_MODE>::ComputeCore(
    AscendC::LocalTensor<float>& xFloat,
    AscendC::LocalTensor<float>& yFloat,
    AscendC::LocalTensor<float>& tmp1,
    AscendC::LocalTensor<float>& tmp2,
    AscendC::LocalTensor<float>& tmp3,
    int64_t currentNum)
{
    // Step 1: tmp1 = xFloat + eps (x_eps)
    AscendC::Adds(tmp1, xFloat, eps_, currentNum);

    // Step 2: tmp2 = |x_eps|
    AscendC::Abs(tmp2, tmp1, currentNum);

    // Step 3: tmp1 = x_eps / |x_eps| (sgn)
    AscendC::Div(tmp1, tmp1, tmp2, currentNum);

    // Step 4: tmp2 = |xFloat|
    AscendC::Abs(tmp2, xFloat, currentNum);

    // Step 5: tmp2 = min(|x|, -b) (clipped)
    AscendC::Mins(tmp2, tmp2, negB_, currentNum);

    // Step 6: tmp2 = clipped + b (shifted)
    AscendC::Adds(tmp2, tmp2, paramB_, currentNum);

    // Step 7: tmp3 = shifted^2 (squared)
    AscendC::Mul(tmp3, tmp2, tmp2, currentNum);

    // Step 8: tmp3 = (a/2) * squared (scaled)
    AscendC::Muls(tmp3, tmp3, aHalf_, currentNum);

    // Step 9: tmp3 = scaled + 0.5
    AscendC::Adds(tmp3, tmp3, halfVal_, currentNum);

    // Step 10: tmp1 = sgn * scaled (inner_part)
    AscendC::Mul(tmp1, tmp1, tmp3, currentNum);

    // Step 11: tmp1 = inner_part + 0.5 (inner)
    AscendC::Adds(tmp1, tmp1, halfVal_, currentNum);

    // Step 12: yFloat = xFloat * inner
    AscendC::Mul(yFloat, xFloat, tmp1, currentNum);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FastGeluV2<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();

    // Get temporary buffers as float32
    AscendC::LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
    AscendC::LocalTensor<float> tmp2 = tmpBuf2.Get<float>();
    AscendC::LocalTensor<float> tmp3 = tmpBuf3.Get<float>();

    if constexpr (NEED_CAST) {
        // Cast path (half → float → compute → float → half)
        // Step 0: Cast xLocal (half) -> tmp1 (float32), tmp1 saves xFloat for step 12
        AscendC::Cast(tmp1, xLocal, AscendC::RoundMode::CAST_NONE, currentNum);

        // tmp2 is used as xFloat storage since tmp1 will be overwritten by ComputeCore
        // Copy xFloat to tmp2, use tmp1 for compute, then use tmp2 as xFloat in step 12
        // Actually, ComputeCore uses xFloat read-only in steps 1 and 4, and xFloat in step 12.
        // tmp1 is overwritten in step 1. So we need xFloat in a separate buffer.
        // Use tmp3 to save xFloat before calling ComputeCore? No, that's also overwritten.
        // Instead, inline the computation for the Cast path to properly manage buffer reuse.

        // Step 1: tmp2 = xFloat + eps (x_eps)  [xFloat in tmp1]
        AscendC::Adds(tmp2, tmp1, eps_, currentNum);

        // Step 2: tmp3 = |x_eps|
        AscendC::Abs(tmp3, tmp2, currentNum);

        // Step 3: tmp2 = x_eps / |x_eps| (sgn)
        AscendC::Div(tmp2, tmp2, tmp3, currentNum);

        // Step 4: tmp3 = |xFloat|  [xFloat still in tmp1]
        AscendC::Abs(tmp3, tmp1, currentNum);

        // Step 5: tmp3 = min(|x|, -b) (clipped)
        AscendC::Mins(tmp3, tmp3, negB_, currentNum);

        // Step 6: tmp3 = clipped + b (shifted)
        AscendC::Adds(tmp3, tmp3, paramB_, currentNum);

        // Step 7: tmp3 = shifted^2 (squared)
        AscendC::Mul(tmp3, tmp3, tmp3, currentNum);

        // Step 8: tmp3 = (a/2) * squared (scaled)
        AscendC::Muls(tmp3, tmp3, aHalf_, currentNum);

        // Step 9: tmp3 = scaled + 0.5
        AscendC::Adds(tmp3, tmp3, halfVal_, currentNum);

        // Step 10: tmp2 = sgn * scaled (inner_part)
        AscendC::Mul(tmp2, tmp2, tmp3, currentNum);

        // Step 11: tmp2 = inner_part + 0.5 (inner)
        AscendC::Adds(tmp2, tmp2, halfVal_, currentNum);

        // Step 12: tmp1 = xFloat * inner (yFloat)  [xFloat still in tmp1]
        AscendC::Mul(tmp1, tmp1, tmp2, currentNum);

        // Step 13: Cast yFloat (fp32) -> yLocal (half)
        AscendC::Cast(yLocal, tmp1, AscendC::RoundMode::CAST_RINT, currentNum);
    } else {
        // Direct path (float32): xLocal and yLocal are already float, no Cast needed
        // Reinterpret as float (T is float, so this is a no-op identity)
        auto xFloat = xLocal.template ReinterpretCast<float>();
        auto yFloat = yLocal.template ReinterpretCast<float>();
        ComputeCore(xFloat, yFloat, tmp1, tmp2, tmp3, currentNum);
    }

    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void FastGeluV2<T, BUFFER_MODE>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsFastGeluV2
#endif // FAST_GELU_V2_H
