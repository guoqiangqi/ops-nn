/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file welford_c310_impl.h
 * \brief
 */
#ifndef IMPL_NORMALIZATION_WELFORD_C310_IMPL_H
#define IMPL_NORMALIZATION_WELFORD_C310_IMPL_H

#include "kernel_tensor.h"
#include "kernel_pop_stack_buffer.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../../../lib/normalization/normalize.h"
#include "layernorm_c310_utils.h"

namespace AscendC {

template <typename T, const WelfordUpdateConfig& config = WFUPDATE_DEFAULT_CFG>
__aicore__ inline void WelfordUpdateImplForB16(__local_mem__ float* outMean, __local_mem__ float* outVar,
    __local_mem__ T* src, __local_mem__ float* inMean, __local_mem__ float* inVar, const WelfordUpdateParam& para)
{
    constexpr uint16_t sregLowerB32 = static_cast<uint16_t>(GetVecLen() / sizeof(float)); // 64
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg preg;

        MicroAPI::RegTensor<T> b16vreg;
        MicroAPI::RegTensor<T> vreg1;
        MicroAPI::RegTensor<T> vreg2;
        MicroAPI::RegTensor<float> f32vreg;
        MicroAPI::RegTensor<float> tmpVreg;
        MicroAPI::RegTensor<float> srcVreg;
        MicroAPI::RegTensor<float> meanVreg;
        MicroAPI::RegTensor<float> varVreg;
        MicroAPI::RegTensor<float> outMeanreg;
        MicroAPI::RegTensor<float> outVarreg;

        MicroAPI::RegTensor<uint16_t> zeroReg;
        uint32_t K = para.abComputeLength;
        uint32_t sregLower = static_cast<uint32_t>(Internal::LAYERNORM_B16_VF_LEN);

        if constexpr (config.isInplace) {
            uint32_t inPlaceLength = AlignUp(para.abLength - para.abComputeLength, 8);
            uint16_t repeatInplace = static_cast<uint16_t>(CeilDivision(inPlaceLength, Internal::LAYERNORM_B32_VF_LEN));
            uint32_t dstOffset = para.abLength - inPlaceLength;
            for (uint16_t i = 0; i < 1; ++i) {
                uint32_t sreg = inPlaceLength;
                uint32_t rowOffset = i * para.abLength;
                for (uint16_t j = 0; j < repeatInplace; ++j) {
                    preg = MicroAPI::UpdateMask<uint32_t>(sreg);
                    uint32_t srcOffset = rowOffset + j * sregLower;
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(meanVreg, inMean + dstOffset + srcOffset);
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(varVreg, inVar + dstOffset + srcOffset);
                    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(
                        outMean + dstOffset + srcOffset, meanVreg, preg);
                    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(
                        outVar + dstOffset + srcOffset, varVreg, preg);
                }
            }
        }

        MicroAPI::Duplicate(zeroReg, (uint16_t)0x0000);
        uint16_t repeat = static_cast<uint16_t>(CeilDivision(K, sregLower));
        for (uint16_t i = 0; i < 1; ++i) {
            uint32_t rowOffset = i * para.abLength;
            uint32_t sreg = static_cast<uint32_t>(K);
            for (uint16_t j = 0; j < static_cast<uint16_t>(repeat); ++j) {
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_NORM>(b16vreg, src + rowOffset + j * sregLower);
                MicroAPI::Interleave<uint16_t>((MicroAPI::RegTensor<uint16_t>&)vreg1,
                    (MicroAPI::RegTensor<uint16_t>&)vreg2, (MicroAPI::RegTensor<uint16_t>&)b16vreg,
                    (MicroAPI::RegTensor<uint16_t>&)zeroReg);

                // B16 is calculated in two parts. Each part is 64 elements.
                preg = MicroAPI::UpdateMask<uint32_t>(sreg);
                uint32_t firstOffset = rowOffset + (2 * j) * sregLowerB32;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(meanVreg, inMean + firstOffset);
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(varVreg, inVar + firstOffset);
                MicroAPI::Cast<float, T, layoutZMrgZ>(srcVreg, vreg1, preg);
                MicroAPI::Sub(tmpVreg, srcVreg, meanVreg, preg);
                MicroAPI::Muls(outMeanreg, tmpVreg, static_cast<float>(para.nRec), preg);
                MicroAPI::Add(outMeanreg, outMeanreg, meanVreg, preg);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(outMean + firstOffset, outMeanreg, preg);

                MicroAPI::Sub(f32vreg, srcVreg, outMeanreg, preg);
                MicroAPI::Mul(f32vreg, tmpVreg, f32vreg, preg);
                MicroAPI::Add(outVarreg, f32vreg, varVreg, preg);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(outVar + firstOffset, outVarreg, preg);

                // The back half
                preg = MicroAPI::UpdateMask<uint32_t>(sreg);
                uint32_t secondOffset = rowOffset + (2 * j + 1) * sregLowerB32;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(meanVreg, inMean + secondOffset);
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(varVreg, inVar + secondOffset);
                MicroAPI::Cast<float, T, layoutZMrgZ>(srcVreg, vreg2, preg);
                MicroAPI::Sub(tmpVreg, srcVreg, meanVreg, preg);
                MicroAPI::Muls(outMeanreg, tmpVreg, static_cast<float>(para.nRec), preg);
                MicroAPI::Add(outMeanreg, outMeanreg, meanVreg, preg);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(outMean + secondOffset, outMeanreg, preg);

                MicroAPI::Sub(f32vreg, srcVreg, outMeanreg, preg);
                MicroAPI::Mul(f32vreg, tmpVreg, f32vreg, preg);
                MicroAPI::Add(outVarreg, f32vreg, varVreg, preg);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(outVar + secondOffset, outVarreg, preg);
            }
        }
    }
}

template <typename T, const WelfordUpdateConfig& config = WFUPDATE_DEFAULT_CFG>
__aicore__ inline void WelfordUpdateImplForB32(__local_mem__ float* outMean, __local_mem__ float* outVar,
    __local_mem__ T* src, __local_mem__ float* inMean, __local_mem__ float* inVar, const WelfordUpdateParam& para)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg preg;
        MicroAPI::RegTensor<T> srcVreg;
        MicroAPI::RegTensor<float> f32vreg;
        MicroAPI::RegTensor<float> tmpVreg;

        MicroAPI::RegTensor<float> meanVreg;
        MicroAPI::RegTensor<float> varVreg;
        MicroAPI::RegTensor<float> outMeanreg;
        MicroAPI::RegTensor<float> outVarreg;

        uint32_t K = para.abComputeLength;
        uint32_t sregLower = (uint32_t)Internal::LAYERNORM_B32_VF_LEN;
        if constexpr (config.isInplace) {
            uint32_t inPlaceLength = AlignUp(para.abLength - para.abComputeLength, 8);
            uint16_t repeatInplace = static_cast<uint16_t>(CeilDivision(inPlaceLength, Internal::LAYERNORM_B32_VF_LEN));
            uint32_t dstOffset = para.abLength - inPlaceLength;
            for (uint16_t i = 0; i < 1; ++i) {
                uint32_t rowOffset = i * para.abLength;
                uint32_t sreg = inPlaceLength;
                for (uint16_t j = 0; j < repeatInplace; ++j) {
                    preg = MicroAPI::UpdateMask<uint32_t>(sreg);
                    uint32_t srcOffset = rowOffset + j * sregLower;
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(meanVreg, inMean + dstOffset + srcOffset);
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(varVreg, inVar + dstOffset + srcOffset);
                    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(
                        outMean + dstOffset + srcOffset, meanVreg, preg);
                    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(
                        outVar + dstOffset + srcOffset, varVreg, preg);
                }
            }
        }

        uint16_t repeat = static_cast<uint16_t>(CeilDivision(K, sregLower));
        for (uint16_t i = 0; i < 1; ++i) {
            uint32_t rowOffset = i * para.abLength;
            uint32_t sreg = static_cast<uint32_t>(K);
            for (uint16_t j = 0; j < static_cast<uint16_t>(repeat); ++j) {
                preg = MicroAPI::UpdateMask<uint32_t>(sreg);
                uint32_t offset = rowOffset + j * sregLower;
                MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_NORM>(srcVreg, src + offset);
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(meanVreg, inMean + offset);
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(varVreg, inVar + offset);

                MicroAPI::Sub(tmpVreg, srcVreg, meanVreg, preg);
                MicroAPI::Muls(outMeanreg, tmpVreg, static_cast<float>(para.nRec), preg);
                MicroAPI::Add(outMeanreg, outMeanreg, meanVreg, preg);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(outMean + offset, outMeanreg, preg);

                MicroAPI::Sub(f32vreg, srcVreg, outMeanreg, preg);
                MicroAPI::Mul(f32vreg, tmpVreg, f32vreg, preg);
                MicroAPI::Add(outVarreg, f32vreg, varVreg, preg);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(outVar + offset, outVarreg, preg);
            }
        }
    }
}

template <typename T, typename U = float, bool isReuseSource = false,
    const WelfordUpdateConfig& config = WFUPDATE_DEFAULT_CFG>
__aicore__ inline void WelfordUpdateImpl(const LocalTensor<U>& outputMean, const LocalTensor<U>& outputVariance,
    const LocalTensor<U>& inputMean, const LocalTensor<U>& inputVariance, const LocalTensor<T>& inputX,
    const WelfordUpdateParam& para)
{
    static_assert(SupportType<U, float>(), "current data type is not supported on current device!");
    __local_mem__ T* srcUb = (__local_mem__ T*)inputX.GetPhyAddr();
    __local_mem__ float* inMean = (__local_mem__ float*)inputMean.GetPhyAddr();
    __local_mem__ float* inVar = (__local_mem__ float*)inputVariance.GetPhyAddr();
    __local_mem__ float* outMean = (__local_mem__ float*)outputMean.GetPhyAddr();
    __local_mem__ float* outVar = (__local_mem__ float*)outputVariance.GetPhyAddr();

    if constexpr (SupportType<T, half, bfloat16_t>()) {
        WelfordUpdateImplForB16<T, config>(outMean, outVar, srcUb, inMean, inVar, para);
    } else { // fp32
        WelfordUpdateImplForB32<T, config>(outMean, outVar, srcUb, inMean, inVar, para);
    }
}
template <typename T, typename U = float, bool isReuseSource = false,
    const WelfordUpdateConfig& config = WFUPDATE_DEFAULT_CFG>
__aicore__ inline void WelfordUpdateImpl(const LocalTensor<U>& outputMean, const LocalTensor<U>& outputVariance,
    const LocalTensor<U>& inputMean, const LocalTensor<U>& inputVariance, const LocalTensor<T>& inputX,
    const LocalTensor<uint8_t>& sharedTmpBuffer, const WelfordUpdateParam& para)
{
    static_assert(SupportType<T, half, bfloat16_t, float>(), "current data type is not supported on current device!");
    WelfordUpdateImpl<T, float, isReuseSource, config>(
        outputMean, outputVariance, inputMean, inputVariance, inputX, para);
}

} // namespace AscendC
#endif // IMPL_NORMALIZATION_WELFORD_C310_IMPL_H
