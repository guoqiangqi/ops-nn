/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CELU_V2_H
#define CELU_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "celu_v2_tiling_data.h"
#include "celu_v2_tiling_key.h"

namespace NsCeluV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t FP32_LANES = 256 / sizeof(float);
constexpr float KAHAN_LIMIT = 0.5f;
constexpr AscendC::Reg::CastTrait CAST_TO_FLOAT = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                   AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait CAST_FROM_FLOAT = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                     AscendC::Reg::MaskMergeMode::ZEROING,
                                                     AscendC::RoundMode::CAST_RINT};

template <typename T>
__simd_vf__ inline void CeluV2VF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t count, float alpha, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> inputNative, outputNative;
    AscendC::Reg::RegTensor<float> input, alphaReg, zeroReg, oneReg, u, expU, naive, logExp;
    AscendC::Reg::RegTensor<float> numerator, safeDenominator, kahan, absU, expm1Value, negative, positive, output;
    AscendC::Reg::MaskReg activeMask, zeroDenominatorMask, kahanMask;
    AscendC::Reg::Duplicate(alphaReg, alpha);
    AscendC::Reg::Duplicate(zeroReg, 0.0f);
    AscendC::Reg::Duplicate(oneReg, 1.0f);
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        const int32_t offset = static_cast<int32_t>(i) * static_cast<int32_t>(FP32_LANES);
        activeMask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (AscendC::IsSameType<T, float>::value) {
            AscendC::Reg::LoadAlign(input, src + offset);
        } else {
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inputNative, src + offset);
            AscendC::Reg::Cast<float, T, CAST_TO_FLOAT>(input, inputNative, activeMask);
        }

        AscendC::Reg::Div(u, input, alphaReg, activeMask);
        AscendC::Reg::Exp(expU, u, activeMask);
        AscendC::Reg::Adds(naive, expU, -1.0f, activeMask);
        AscendC::Reg::Ln(logExp, expU, activeMask);
        AscendC::Reg::Mul(numerator, u, naive, activeMask);

        AscendC::Reg::Compares<float, CMPMODE::EQ>(zeroDenominatorMask, logExp, 0.0f, activeMask);
        AscendC::Reg::Select<float>(safeDenominator, oneReg, logExp, zeroDenominatorMask);
        AscendC::Reg::Div(kahan, numerator, safeDenominator, activeMask);
        AscendC::Reg::Select<float>(kahan, u, kahan, zeroDenominatorMask);

        AscendC::Reg::Abs(absU, u, activeMask);
        AscendC::Reg::Compares<float, CMPMODE::LT>(kahanMask, absU, KAHAN_LIMIT, activeMask);
        AscendC::Reg::Select<float>(expm1Value, kahan, naive, kahanMask);
        AscendC::Reg::Mul(negative, expm1Value, alphaReg, activeMask);
        AscendC::Reg::Min(negative, negative, zeroReg, activeMask);
        AscendC::Reg::Max(positive, input, zeroReg, activeMask);
        AscendC::Reg::Add(output, positive, negative, activeMask);

        if constexpr (AscendC::IsSameType<T, float>::value) {
            AscendC::Reg::StoreAlign(dst + offset, output, activeMask);
        } else {
            AscendC::Reg::Cast<T, float, CAST_FROM_FLOAT>(outputNative, output, activeMask);
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, outputNative, activeMask);
        }
    }
}

template <typename T>
class CeluV2 {
public:
    __aicore__ inline CeluV2() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const CeluV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t actualLen);
    __aicore__ inline void Compute(int64_t actualLen);
    __aicore__ inline void CopyOut(int64_t progress, int64_t actualLen);

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> outputGm_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    float alpha_ = 1.0f;
};

template <typename T>
__aicore__ inline void CeluV2<T>::Init(GM_ADDR x, GM_ADDR y, const CeluV2TilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    blockLength_ = tilingData->blockFactor + ((blockIdx < tilingData->blockRemainder) ? 1 : 0);
    tileLength_ = tilingData->tileDataNum;
    alpha_ = tilingData->alpha;
    if (blockLength_ <= 0 || tileLength_ <= 0) {
        return;
    }
    const int64_t offset = blockIdx * tilingData->blockFactor +
                           ((blockIdx < tilingData->blockRemainder) ? blockIdx : tilingData->blockRemainder);
    inputGm_.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGm_.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, tileLength_ * static_cast<int64_t>(sizeof(T)));
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, tileLength_ * static_cast<int64_t>(sizeof(T)));
}

template <typename T>
__aicore__ inline void CeluV2<T>::CopyIn(int64_t progress, int64_t actualLen)
{
    LocalTensor<T> input = inputQueue_.template AllocTensor<T>();
    const uint32_t copyBytes = static_cast<uint32_t>(actualLen * static_cast<int64_t>(sizeof(T)));
    constexpr int64_t alignElements = 32 / sizeof(T);
    const int64_t alignedLen = ((actualLen + alignElements - 1) / alignElements) * alignElements;
    const uint8_t rightPadding = static_cast<uint8_t>(alignedLen - actualLen);
    const DataCopyExtParams copyParams = {1, copyBytes, 0, 0, 0};
    const DataCopyPadExtParams<T> padParams = {rightPadding != 0, 0, rightPadding, static_cast<T>(0)};
    DataCopyPad(input, inputGm_[progress * tileLength_], copyParams, padParams);
    inputQueue_.EnQue(input);
}

template <typename T>
__aicore__ inline void CeluV2<T>::Compute(int64_t actualLen)
{
    LocalTensor<T> input = inputQueue_.template DeQue<T>();
    LocalTensor<T> output = outputQueue_.template AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(actualLen);
    const uint16_t repeatTimes = static_cast<uint16_t>((count + FP32_LANES - 1) / FP32_LANES);
    asc_vf_call<CeluV2VF<T>>((__ubuf__ T*)output.GetPhyAddr(), (__ubuf__ T*)input.GetPhyAddr(), count, alpha_,
                             repeatTimes);
    outputQueue_.template EnQue<T>(output);
    inputQueue_.FreeTensor(input);
}

template <typename T>
__aicore__ inline void CeluV2<T>::CopyOut(int64_t progress, int64_t actualLen)
{
    LocalTensor<T> output = outputQueue_.template DeQue<T>();
    const uint32_t copyBytes = static_cast<uint32_t>(actualLen * static_cast<int64_t>(sizeof(T)));
    const DataCopyExtParams copyParams = {1, copyBytes, 0, 0, 0};
    DataCopyPad(outputGm_[progress * tileLength_], output, copyParams);
    outputQueue_.FreeTensor(output);
}

template <typename T>
__aicore__ inline void CeluV2<T>::Process()
{
    if (blockLength_ <= 0 || tileLength_ <= 0) {
        return;
    }
    const int64_t loopCount = blockLength_ / tileLength_ + ((blockLength_ % tileLength_) != 0 ? 1 : 0);
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t remaining = blockLength_ - i * tileLength_;
        const int64_t actualLen = (remaining < tileLength_) ? remaining : tileLength_;
        CopyIn(i, actualLen);
        Compute(actualLen);
        CopyOut(i, actualLen);
    }
}

} // namespace NsCeluV2
#endif // CELU_V2_H
