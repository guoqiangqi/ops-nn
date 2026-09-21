/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * @file shrink.h
 * @brief Shrink Kernel class (arch35)
 *
 * Template parameters:
 *   - T: data type (half / float)
 *   - BUFFER_MODE: buffer mode (0=single, 1=double)
 *
 * Computation:
 *   out = self - bias,  if self > lambd
 *   out = self + bias,  if self < -lambd
 *   out = 0,            if -lambd <= self <= lambd
 *
 * Precision strategy (keeps the original float attribute semantics):
 *   - fp32: compare/add/select directly on float tensors
 *   - fp16: Cast input up to float, compare against the original float lambd and
 *     add the original float bias in fp32, then cast the result back to half.
 *     lambd/bias are never narrowed to half before the comparisons/additions.
 *
 * Strategy (2 queues + float compute buffers: input, output, midBuf):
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

// fp16 round-to-nearest-even overflow boundary: |value| >= 65520 (half max
// 65504 + half of the top-binade ulp 32) rounds to +/-inf in the fp16 oracle.
constexpr float F16_RTNE_OVERFLOW_THRESHOLD = 65520.0f;

// Compares/Select require count * sizeof(element) to be 256B aligned; all
// compare/add/select lanes are float, so the alignment granularity is fixed.
constexpr int64_t COMPUTE_ALIGN_BYTES = 256;
constexpr int64_t COMPUTE_ALIGN_ELEMENTS = COMPUTE_ALIGN_BYTES / static_cast<int64_t>(sizeof(float));
// DataCopyPad padding is limited to one 32B block; the rest of the tail is
// zero-filled by an explicit Duplicate before any Compare reads it.
constexpr int64_t COPY_ALIGN_BYTES = 32;
// Compares writes one bitmask bit per element: n/8 bytes per mask buffer,
// 32B aligned (also the minimum TBuf allocation unit).
constexpr int64_t BITS_PER_BYTE = 8;
constexpr int64_t MASK_ALIGN_BYTES = 32;

template <typename T, int BUFFER_MODE>
class Shrink {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;

public:
    __aicore__ inline Shrink(){};

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR out, const ShrinkTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline int64_t ComputeNum(int64_t currentNum) const;
    __aicore__ inline int64_t CopyAlignedNum(int64_t currentNum) const;

private:
    TPipe pipe_;
    // 2 queues (input, output) in native dtype
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;

    // Compute buffers are always float:
    //   fp32: midBuf only (self+bias / dead-zone zero)
    //   fp16: castBuf (self as float) + midBuf + calcBuf (self-bias as float)
    TBuf<TPosition::VECCALC> midBuf_;
    TBuf<TPosition::VECCALC> castBuf_;
    TBuf<TPosition::VECCALC> calcBuf_;

    // Mask buffers for Compares output (bitmask: 1 bit per element)
    TBuf<TPosition::VECCALC> maskBuf1_;
    TBuf<TPosition::VECCALC> maskBuf2_;

    GlobalTensor<T> gmIn_;
    GlobalTensor<T> gmOut_;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float lambd_ = 0.5f;
    float bias_ = 0.0f;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline int64_t Shrink<T, BUFFER_MODE>::ComputeNum(int64_t currentNum) const
{
    return (currentNum + COMPUTE_ALIGN_ELEMENTS - 1) / COMPUTE_ALIGN_ELEMENTS * COMPUTE_ALIGN_ELEMENTS;
}

// Copy length rounded up to the next 32B block: the extra lanes are covered by
// the DataCopyPad right padding (which is limited to a single 32B block).
template <typename T, int BUFFER_MODE>
__aicore__ inline int64_t Shrink<T, BUFFER_MODE>::CopyAlignedNum(int64_t currentNum) const
{
    const int64_t copyAlignElements = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    return (currentNum + copyAlignElements - 1) / copyAlignElements * copyAlignElements;
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::Init(GM_ADDR self, GM_ADDR out, const ShrinkTilingData* tilingData)
{
    const int64_t blockIdx = AscendC::GetBlockIdx();
    // Balanced core split: first blockRemainder cores handle blockFactor+1 elements.
    blockLength_ = tilingData->blockFactor + ((blockIdx < tilingData->blockRemainder) ? 1 : 0);
    ubLength_ = tilingData->ubFactor;
    lambd_ = tilingData->lambd;
    bias_ = tilingData->bias;
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return; // empty tensor: zero iterations, no UB buffer touched
    }

    const int64_t offset = blockIdx * tilingData->blockFactor + ((blockIdx < tilingData->blockRemainder) ? blockIdx : tilingData->blockRemainder);
    gmIn_.SetGlobalBuffer((__gm__ T*)self + offset, blockLength_);
    gmOut_.SetGlobalBuffer((__gm__ T*)out + offset, blockLength_);

    // 2 data queues in native dtype
    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, ubLength_ * sizeof(T));
    // float compute buffers
    pipe_.InitBuffer(midBuf_, ubLength_ * sizeof(float));
    if constexpr (!AscendC::IsSameType<T, float>::value) {
        pipe_.InitBuffer(castBuf_, ubLength_ * sizeof(float));
        pipe_.InitBuffer(calcBuf_, ubLength_ * sizeof(float));
    }

    // Mask buffers: ubLength/BITS_PER_BYTE bytes, 32-byte aligned, minimum 32 bytes
    int64_t maskBytes = (ubLength_ / BITS_PER_BYTE + MASK_ALIGN_BYTES - 1) / MASK_ALIGN_BYTES * MASK_ALIGN_BYTES;
    if (maskBytes < MASK_ALIGN_BYTES) {
        maskBytes = MASK_ALIGN_BYTES;
    }
    pipe_.InitBuffer(maskBuf1_, maskBytes);
    pipe_.InitBuffer(maskBuf2_, maskBytes);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueue_.template AllocTensor<T>();

    // byteLen is uint16_t (max 65535); Tiling ensures ubFactor * sizeof(T) <= 65535.
    // The copy is padded with zeros up to the next 32B block (DataCopyPad limit);
    // Compute zero-fills the remaining tail up to the 256B-aligned computeNum.
    const int64_t padElements = CopyAlignedNum(currentNum) - currentNum;
    DataCopyPad(inLocal, gmIn_[progress * ubLength_], {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0},
                {padElements != 0, 0, static_cast<uint8_t>(padElements), 0});

    inputQueue_.EnQue(inLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outLocal = outputQueue_.template DeQue<T>();

    // Only the currentNum valid elements are written back; the padded tail stays in UB.
    DataCopyPad(gmOut_[progress * ubLength_], outLocal, {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0});

    outputQueue_.FreeTensor(outLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueue_.template DeQue<T>();
    LocalTensor<T> outLocal = outputQueue_.template AllocTensor<T>();
    LocalTensor<uint8_t> maskNeg = maskBuf1_.template Get<uint8_t>();
    LocalTensor<uint8_t> maskPos = maskBuf2_.template Get<uint8_t>();

    // Zero-fill the tail between the 32B-aligned copy and the 256B-aligned compute
    // count so that Compares never reads uninitialized UB bytes (the padding lands
    // in the dead zone and is never copied out).
    const int64_t computeNum = ComputeNum(currentNum);
    const int64_t copyAlignedNum = CopyAlignedNum(currentNum);
    if (computeNum > copyAlignedNum) {
        Duplicate(inLocal[static_cast<uint32_t>(copyAlignedNum)], static_cast<T>(0),
                  static_cast<int32_t>(computeNum - copyAlignedNum));
    }

    // Vector APIs run on the 256B-aligned count.
    const uint32_t computeCount = static_cast<uint32_t>(computeNum);

    if constexpr (AscendC::IsSameType<T, float>::value) {
        LocalTensor<float> midLocal = midBuf_.template Get<float>();
        // Phase 1: masks from the original float self, keeping float lambd semantics
        Compares(maskNeg, inLocal, -lambd_, CMPMODE::LT, computeCount);
        Compares(maskPos, inLocal, lambd_, CMPMODE::GT, computeCount);

        // Phase 2: out = self - bias, then dead-zone zero via maskPos
        Adds(outLocal, inLocal, -bias_, computeCount);
        Duplicate(midLocal, 0.0f, computeCount);
        Select(outLocal, maskPos, outLocal, midLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, computeCount);

        // Phase 3: mid = self + bias, then negative region via maskNeg
        Adds(midLocal, inLocal, bias_, computeCount);
        Select(outLocal, maskNeg, midLocal, outLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, computeCount);
    } else {
        // fp16: widen to fp32, compare/add with the original float lambd/bias, narrow back
        LocalTensor<float> inF32 = castBuf_.template Get<float>();
        LocalTensor<float> midF32 = midBuf_.template Get<float>();
        LocalTensor<float> outF32 = calcBuf_.template Get<float>();
        Cast(inF32, inLocal, RoundMode::CAST_NONE, computeCount);

        Compares(maskNeg, inF32, -lambd_, CMPMODE::LT, computeCount);
        Compares(maskPos, inF32, lambd_, CMPMODE::GT, computeCount);

        Adds(outF32, inF32, -bias_, computeCount);
        Duplicate(midF32, 0.0f, computeCount);
        Select(outF32, maskPos, outF32, midF32, SELMODE::VSEL_TENSOR_TENSOR_MODE, computeCount);

        Adds(midF32, inF32, bias_, computeCount);
        Select(outF32, maskNeg, midF32, outF32, SELMODE::VSEL_TENSOR_TENSOR_MODE, computeCount);

        // Narrow back with round-to-nearest-even. The device cast saturates
        // out-of-range values to half max, so the two selects below restore the
        // IEEE overflow-to-inf semantics of the fp16 oracle: |v| >= 65520
        // becomes +/-inf (masks are reused; their region bits are consumed).
        Cast(outLocal, outF32, RoundMode::CAST_RINT, computeCount);
        Compares(maskNeg, outF32, -F16_RTNE_OVERFLOW_THRESHOLD, CMPMODE::GT, computeCount);
        Select(outLocal, maskNeg, outLocal, AscendC::NumericLimits<T>::NegativeInfinity(),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, computeCount);
        Compares(maskPos, outF32, F16_RTNE_OVERFLOW_THRESHOLD, CMPMODE::LT, computeCount);
        Select(outLocal, maskPos, outLocal, AscendC::NumericLimits<T>::Infinity(),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, computeCount);
    }

    outputQueue_.template EnQue<T>(outLocal);
    inputQueue_.FreeTensor(inLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void Shrink<T, BUFFER_MODE>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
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

} // namespace NsShrink

#endif // SHRINK_H
