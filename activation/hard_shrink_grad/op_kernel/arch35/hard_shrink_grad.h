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
 * \file hard_shrink_grad.h
 * \brief HardShrinkGrad Kernel class (arch35)
 *
 * Template parameters:
 *   - T: data type (half / float / bfloat16_t)
 *   - BUFFER_MODE: buffer mode (current delivery uses single buffering)
 *
 * Computation: dx = (|x| <= lambd) ? 0 : dy
 *
 * Strategy (aligned with probe-validated patterns):
 *   - fp16: Cast self to fp32 for comparison, then select the original half gradient
 *   - fp32: Abs/Compares/Select directly on float (probe_fp32_db validated)
 *   - bf16: Cast self to fp32 for comparison, then select the original bf16 gradient
 *
 * Uses Compares (scalar comparison) + Select (VSEL_TENSOR_SCALAR_MODE).
 */

#ifndef HARD_SHRINK_GRAD_H
#define HARD_SHRINK_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "hard_shrink_grad_tiling_data.h"

namespace NsHardShrinkGrad {

using namespace AscendC;

__simd_vf__ inline void HardShrinkGradFp32VF(__ubuf__ float* outAddr, __ubuf__ float* gradAddr,
                                             __ubuf__ float* selfAddr, float lambd, uint32_t count,
                                             uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> gradReg, selfReg, absReg, zeroReg, outReg;
    AscendC::Reg::MaskReg mask, deadZoneMask;
    AscendC::Reg::Duplicate<float, float, AscendC::Reg::RegTensor<float>>(zeroReg, 0.0f);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        const uint32_t offset = static_cast<uint32_t>(i) * oneRepeatSize;
        uint32_t remaining = count - offset;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(gradReg, gradAddr + offset);
        AscendC::Reg::LoadAlign(selfReg, selfAddr + offset);
        AscendC::Reg::Abs(absReg, selfReg, mask);
        AscendC::Reg::Compares<float, CMPMODE::LE>(deadZoneMask, absReg, lambd, mask);
        AscendC::Reg::Select<float>(outReg, zeroReg, gradReg, deadZoneMask);
        AscendC::Reg::StoreAlign(outAddr + offset, outReg, mask);
    }
}

constexpr static AscendC::Reg::CastTrait g_hardShrinkGradCastWiden = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

template <typename T>
__simd_vf__ inline void HardShrinkGradLowPrecisionVF(__ubuf__ T* outAddr, __ubuf__ T* gradAddr,
                                                     __ubuf__ T* selfAddr, float lambd, uint32_t count,
                                                     uint32_t fp32Lane, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> gradReg, selfReg, zeroReg, outReg;
    AscendC::Reg::RegTensor<float> selfFloatReg, absReg;
    AscendC::Reg::MaskReg mask, deadZoneMask;
    AscendC::Reg::Duplicate<T, T, AscendC::Reg::RegTensor<T>>(zeroReg, static_cast<T>(0));
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        const uint32_t offset = static_cast<uint32_t>(i) * fp32Lane;
        uint32_t remaining = count - offset;
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gradReg, gradAddr + offset);
        AscendC::Reg::DataCopy<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(selfReg, selfAddr + offset);
        AscendC::Reg::Cast<float, T, g_hardShrinkGradCastWiden>(selfFloatReg, selfReg, mask);
        AscendC::Reg::Abs(absReg, selfFloatReg, mask);
        AscendC::Reg::Compares<float, CMPMODE::LE>(deadZoneMask, absReg, lambd, mask);
        AscendC::Reg::Select<T>(outReg, zeroReg, gradReg, deadZoneMask);
        AscendC::Reg::DataCopy<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(outAddr + offset, outReg, mask);
    }
}

template <typename T, int BUFFER_MODE>
class HardShrinkGrad {
    static constexpr int32_t BUFFER_NUM = 1;

public:
    __aicore__ inline HardShrinkGrad(){};

    __aicore__ inline void Init(GM_ADDR selfGrad, GM_ADDR self, GM_ADDR out,
                                const HardShrinkGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueGrad_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueSelf_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;

    GlobalTensor<T> gmGrad_;
    GlobalTensor<T> gmSelf_;
    GlobalTensor<T> gmOut_;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float lambd_ = 0.0f;
};

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardShrinkGrad<T, BUFFER_MODE>::Init(GM_ADDR selfGrad, GM_ADDR self, GM_ADDR out,
                                                            const HardShrinkGradTilingData* tilingData)
{
    const int64_t blockIdx = AscendC::GetBlockIdx();
    blockLength_ = tilingData->blockFactor + ((blockIdx < tilingData->blockRemainder) ? 1 : 0);
    ubLength_ = tilingData->ubFactor;
    lambd_ = tilingData->lambd;
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    const int64_t offset = blockIdx * tilingData->blockFactor +
                           ((blockIdx < tilingData->blockRemainder) ? blockIdx : tilingData->blockRemainder);
    gmGrad_.SetGlobalBuffer((__gm__ T*)selfGrad + offset, blockLength_);
    gmSelf_.SetGlobalBuffer((__gm__ T*)self + offset, blockLength_);
    gmOut_.SetGlobalBuffer((__gm__ T*)out + offset, blockLength_);

    // Input/output queues in native type T
    pipe_.InitBuffer(inputQueueGrad_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(inputQueueSelf_, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, ubLength_ * sizeof(T));

}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardShrinkGrad<T, BUFFER_MODE>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> gradLocal = inputQueueGrad_.template AllocTensor<T>();
    LocalTensor<T> selfLocal = inputQueueSelf_.template AllocTensor<T>();
    constexpr int64_t COPY_ALIGN_ELEMENTS = 32 / sizeof(T);
    const int64_t copyAlignedNum = (currentNum + COPY_ALIGN_ELEMENTS - 1) / COPY_ALIGN_ELEMENTS * COPY_ALIGN_ELEMENTS;
    const uint8_t rightPadding = static_cast<uint8_t>(copyAlignedNum - currentNum);

    DataCopyPad(gradLocal, gmGrad_[progress * ubLength_], {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0},
                {rightPadding != 0, 0, rightPadding, 0});
    DataCopyPad(selfLocal, gmSelf_[progress * ubLength_], {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0},
                {rightPadding != 0, 0, rightPadding, 0});

    inputQueueGrad_.EnQue(gradLocal);
    inputQueueSelf_.EnQue(selfLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardShrinkGrad<T, BUFFER_MODE>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outLocal = outputQueue_.template DeQue<T>();

    DataCopyPad(gmOut_[progress * ubLength_], outLocal, {1, static_cast<uint16_t>(currentNum * sizeof(T)), 0, 0});

    outputQueue_.FreeTensor(outLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardShrinkGrad<T, BUFFER_MODE>::Compute(int64_t currentNum)
{
    LocalTensor<T> gradLocal = inputQueueGrad_.template DeQue<T>();
    LocalTensor<T> selfLocal = inputQueueSelf_.template DeQue<T>();
    LocalTensor<T> outLocal = outputQueue_.template AllocTensor<T>();

    const uint32_t fp32Lane = AscendC::GetVecLen() / sizeof(float);
    const uint16_t repeatTimes = AscendC::CeilDivision(static_cast<uint32_t>(currentNum), fp32Lane);
    if constexpr (AscendC::IsSameType<T, float>::value) {
        asc_vf_call<HardShrinkGradFp32VF>((__ubuf__ float*)outLocal.GetPhyAddr(),
                                         (__ubuf__ float*)gradLocal.GetPhyAddr(),
                                         (__ubuf__ float*)selfLocal.GetPhyAddr(), lambd_,
                                         static_cast<uint32_t>(currentNum), fp32Lane, repeatTimes);
    } else {
        asc_vf_call<HardShrinkGradLowPrecisionVF<T>>((__ubuf__ T*)outLocal.GetPhyAddr(),
                                                     (__ubuf__ T*)gradLocal.GetPhyAddr(),
                                                     (__ubuf__ T*)selfLocal.GetPhyAddr(), lambd_,
                                                     static_cast<uint32_t>(currentNum), fp32Lane, repeatTimes);
    }

    outputQueue_.template EnQue<T>(outLocal);
    inputQueueGrad_.FreeTensor(gradLocal);
    inputQueueSelf_.FreeTensor(selfLocal);
}

template <typename T, int BUFFER_MODE>
__aicore__ inline void HardShrinkGrad<T, BUFFER_MODE>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0)
        return;

    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsHardShrinkGrad

#endif // HARD_SHRINK_GRAD_H
