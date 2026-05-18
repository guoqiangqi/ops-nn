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
 * \file hard_sigmoid_grad_bf16.h
 * \brief HardSigmoidGrad half / bfloat16 kernel class (arch35), Cast-to-fp32 compute path.
 *
 * Templated on the half-precision input element type T ∈ {half, bfloat16_t}.
 * The compute path is identical for both: Cast<T→fp32>, compute in fp32, Cast<fp32→T>.
 * Only the down-cast RoundMode differs (half uses CAST_RINT to nearest-even, bf16 uses
 * CAST_ROUND). This avoids the fp16 ε ≈ 9.77e-4 boundary precision risk at x ≈ ±3
 * documented in REVIEW_REPORT.md PREC-1.
 *
 * Compute flow:
 *   1. CopyIn:  DataCopyPad T gradOutput and self GM→UB
 *   2. Compute:
 *      a. Cast T→fp32 for both inputs   (CAST_NONE: lossless widening for both half/bf16)
 *      b. tmp = alpha * selfFp32 + beta (in fp32)
 *      c. result = gradOutputFp32 * alpha (in fp32, reuses selfFp32 buffer)
 *      d. mask = (tmp > 0) && (tmp < 1) via two-pass CompareScalar+Select
 *      e. Cast fp32 result → T          (CAST_RINT for half, CAST_ROUND for bf16)
 *   3. CopyOut: DataCopyPad T result UB→GM
 *
 * UB buffer plan (7 fp32-eq slots; mask negligible):
 *   Queued (×2 double buffered): inQueueGradOutput(T), inQueueSelf(T), outQueueResult(T)
 *                                = 3 T slots × 2 ≈ 3 fp32 slots (T = 2 bytes)
 *   Temp                     : gradFp32Buf(fp32), selfFp32Buf(fp32), tmpBuf(fp32)
 *                                = 3 fp32 slots
 *   Mask                     : maskBuf(uint8_t)  ≈ negligible
 *
 * ⚠️ ubFactor is host-aligned on max(ubBlockSize, 256B/sizeof(fp32)) = 64 fp32 elements,
 *    so CompareScalar's 256B-rounded read window always stays inside the fp32 tmpBuf.
 */
#ifndef HARD_SIGMOID_GRAD_BF16_H
#define HARD_SIGMOID_GRAD_BF16_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hard_sigmoid_grad_tiling_data.h"

namespace NsHardSigmoidGrad {

using namespace AscendC;

// Down-cast RoundMode trait: half uses CAST_RINT (nearest, banker's rounding),
// bf16 uses CAST_ROUND (truncate to nearest). Both are the conventional pairing
// for fp32→half / fp32→bf16 in Ascend C.
template <typename T>
struct CastDownRound;

template <>
struct CastDownRound<half> {
    static constexpr RoundMode value = RoundMode::CAST_RINT;
};

template <>
struct CastDownRound<bfloat16_t> {
    static constexpr RoundMode value = RoundMode::CAST_ROUND;
};

template <typename T>
class HardSigmoidGradCastFp32 {
    static constexpr int32_t BUFFER_NUM = 2; // double buffer

public:
    __aicore__ inline HardSigmoidGradCastFp32() {};

    __aicore__ inline void Init(GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
                                 const HardSigmoidGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGradOutput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSelf;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueResult;
    // fp32 temp buffers for Cast + compute
    TBuf<QuePosition::VECCALC> gradFp32Buf;
    TBuf<QuePosition::VECCALC> selfFp32Buf;
    TBuf<QuePosition::VECCALC> tmpBuf;
    // mask buffer for CompareScalar bitmask
    TBuf<QuePosition::VECCALC> maskBuf;

    GlobalTensor<T> gmGradOutput;
    GlobalTensor<T> gmSelf;
    GlobalTensor<T> gmGradInput;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float alpha_ = 0.16666666f;
    float beta_ = 0.5f;
};

template <typename T>
__aicore__ inline void HardSigmoidGradCastFp32<T>::Init(
    GM_ADDR gradOutput, GM_ADDR self, GM_ADDR gradInput,
    const HardSigmoidGradTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalLength - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ <= 0) {
        return;
    }
    ubLength_ = tilingData->ubFactor;
    alpha_ = tilingData->alpha;
    beta_ = tilingData->beta;

    gmGradOutput.SetGlobalBuffer((__gm__ T*)gradOutput + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    gmSelf.SetGlobalBuffer((__gm__ T*)self + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    gmGradInput.SetGlobalBuffer((__gm__ T*)gradInput + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    // T input/output queues (T element size, T = half or bfloat16_t, 2 bytes)
    pipe.InitBuffer(inQueueGradOutput, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inQueueSelf, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outQueueResult, BUFFER_NUM, ubLength_ * sizeof(T));
    // fp32 temp buffers (fp32 element size)
    pipe.InitBuffer(gradFp32Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(selfFp32Buf, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(float));
    // mask buffer: N fp32 elements => N/8 bytes bitmask, 32-byte aligned
    int64_t maskBufSize = ((ubLength_ + 7) / 8 + 31) / 32 * 32;
    if (maskBufSize < 32) maskBufSize = 32;
    pipe.InitBuffer(maskBuf, maskBufSize);
}

template <typename T>
__aicore__ inline void HardSigmoidGradCastFp32<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> gradLocal = inQueueGradOutput.template AllocTensor<T>();
    LocalTensor<T> selfLocal = inQueueSelf.template AllocTensor<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(gradLocal, gmGradOutput[progress * ubLength_], copyParams, {false, 0, 0, 0});
    DataCopyPad(selfLocal, gmSelf[progress * ubLength_], copyParams, {false, 0, 0, 0});

    inQueueGradOutput.EnQue(gradLocal);
    inQueueSelf.EnQue(selfLocal);
}

template <typename T>
__aicore__ inline void HardSigmoidGradCastFp32<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> gradLocal = inQueueGradOutput.template DeQue<T>();
    LocalTensor<T> selfLocal = inQueueSelf.template DeQue<T>();
    LocalTensor<T> resultLocal = outQueueResult.template AllocTensor<T>();

    LocalTensor<float> gradFp32 = gradFp32Buf.Get<float>();
    LocalTensor<float> selfFp32 = selfFp32Buf.Get<float>();
    LocalTensor<float> tmp = tmpBuf.Get<float>();
    LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();

    // Align count to 256-byte boundary for fp32 CompareScalar (256/4 = 64 elements).
    // Host has aligned ubFactor on max(ubBlockSize, 64), so alignedCount<=ubLength_ holds
    // for any currentNum in [1, ubLength_], guaranteeing CompareScalar stays inside tmpBuf.
    constexpr int64_t COMPARE_ALIGN = 64;
    int64_t alignedCount = (currentNum + COMPARE_ALIGN - 1) / COMPARE_ALIGN * COMPARE_ALIGN;

    // API-1 fix: pre-fill the FULL alignedCount window with -1.0 (outside (0,1)) BEFORE
    // the actual compute. This guarantees CompareScalar tail bits at indices
    // [currentNum, alignedCount) are deterministic without requiring a 32B-aligned
    // partial-tensor write (LocalTensor[currentNum] is generally NOT 32B-aligned when
    // currentNum is small, which would trigger 'UB address is not aligned' on aiv).
    // Subsequent Muls/Adds overwrite the first currentNum elements with valid data.
    // Host-side ubFactor is 256B-aligned (alignElem=64 fp32 ⇒ alignedCount<=ubLength_).
    Duplicate(tmp, -1.0f, alignedCount);

    // Step 1: Cast T -> fp32 (CAST_NONE: lossless widening for both half and bf16)
    Cast(gradFp32, gradLocal, RoundMode::CAST_NONE, currentNum);
    Cast(selfFp32, selfLocal, RoundMode::CAST_NONE, currentNum);

    // Step 2: tmp = alpha * selfFp32 + beta (in fp32)
    Muls(tmp, selfFp32, alpha_, currentNum);
    Adds(tmp, tmp, beta_, currentNum);

    // Step 3: result = gradOutputFp32 * alpha (reuse selfFp32 buffer)
    Muls(selfFp32, gradFp32, alpha_, currentNum);

    // Step 4: mask = (tmp > 0), select
    CompareScalar(mask, tmp, 0.0f, CMPMODE::GT, alignedCount);
    Select(selfFp32, mask, selfFp32, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, currentNum);

    // Step 5: mask = (tmp < 1), select
    CompareScalar(mask, tmp, 1.0f, CMPMODE::LT, alignedCount);
    Select(selfFp32, mask, selfFp32, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, currentNum);

    // Step 6: Cast fp32 result -> T (per-T RoundMode trait)
    Cast(resultLocal, selfFp32, CastDownRound<T>::value, currentNum);

    outQueueResult.EnQue(resultLocal);
    inQueueGradOutput.FreeTensor(gradLocal);
    inQueueSelf.FreeTensor(selfLocal);
}

template <typename T>
__aicore__ inline void HardSigmoidGradCastFp32<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> resultLocal = outQueueResult.template DeQue<T>();

    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(gmGradInput[progress * ubLength_], resultLocal, copyParams);
    outQueueResult.FreeTensor(resultLocal);
}

template <typename T>
__aicore__ inline void HardSigmoidGradCastFp32<T>::Process()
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

// Convenience alias kept for backward compatibility with previous callers.
using HardSigmoidGradBf16 = HardSigmoidGradCastFp32<bfloat16_t>;

} // namespace NsHardSigmoidGrad
#endif // HARD_SIGMOID_GRAD_BF16_H
