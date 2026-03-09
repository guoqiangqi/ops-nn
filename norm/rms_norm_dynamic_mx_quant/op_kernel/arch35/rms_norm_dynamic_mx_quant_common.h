/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_dynamic_mx_quant_common.h
 * \brief Common utilities for RmsNormDynamicMxQuant kernel (arch35)
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H
#define RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H

#include "kernel_operator.h"

namespace RmsNormDynamicMxQuantNs {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t V_LENGTH = 8;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t E8M0_NAN_VAL = 0;

constexpr static CastTrait CAST_B16_TO_B32 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr static CastTrait CAST_B32_TO_B16 = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline void ComputeRmsNorm(
    __local_mem__ T* xAddr,
    __local_mem__ T* gammaAddr,
    __local_mem__ T* betaAddr,
    __local_mem__ float* rstdAddr,
    __local_mem__ float* xNormAddr,
    uint32_t numN,
    float epsilon,
    uint32_t sreg)
{
    uint32_t loops = (numN + V_LENGTH - 1) / V_LENGTH;

    __VEC_SCOPE__ {
        RegTensor<T> xReg, gammaReg, betaReg;
        RegTensor<float> xFp32Reg, gammaFp32Reg, betaFp32Reg;
        RegTensor<float> xSqReg, sumSqReg, rstdReg, xNormReg, tmpReg;
        MaskReg maskReg;
        MaskReg allMask = CreateMask<float, MaskPattern::ALL>();
        MaskReg vl1Mask = CreateMask<float, MaskPattern::VL1>();

        Duplicate(sumSqReg, 0.0f);
        
        for (uint16_t i = 0; i < loops; ++i) {
            maskReg = UpdateMask<float>(sreg);
        
            if constexpr (!IsSameType<T, float>::value) {
                DataCopy<T, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * V_LENGTH);
                DataCopy<T, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + i * V_LENGTH);
                Cast<float, T, CAST_B16_TO_B32>(xFp32Reg, xReg, maskReg);
                Cast<float, T, CAST_B16_TO_B32>(gammaFp32Reg, gammaReg, maskReg);
            } else {
                DataCopy(xFp32Reg, xAddr + i * V_LENGTH);
                DataCopy(gammaFp32Reg, gammaAddr + i * V_LENGTH);
            }

            Mul(xSqReg, xFp32Reg, xFp32Reg, maskReg);
            Add(sumSqReg, sumSqReg, xSqReg, maskReg);

            sreg = sreg > V_LENGTH ? sreg - V_LENGTH : 0;
        }

        Adds(sumSqReg, sumSqReg, epsilon, allMask);
        float avgFactor = 1.0f / static_cast<float>(numN);
        Muls(sumSqReg, sumSqReg, avgFactor, allMask);
        Sqrt(rstdReg, sumSqReg, allMask);

        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr, rstdReg, vl1Mask);

        Duplicate(tmpReg, 1.0f);
        Div(rstdReg, tmpReg, rstdReg, allMask);

        sreg = numN;
        for (uint16_t i = 0; i < loops; ++i) {
            maskReg = UpdateMask<float>(sreg);

            if constexpr (!IsSameType<T, float>::value) {
                DataCopy<T, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * V_LENGTH);
                DataCopy<T, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + i * V_LENGTH);
                Cast<float, T, CAST_B16_TO_B32>(xFp32Reg, xReg, maskReg);
                Cast<float, T, CAST_B16_TO_B32>(gammaFp32Reg, gammaReg, maskReg);
            } else {
                DataCopy(xFp32Reg, xAddr + i * V_LENGTH);
                DataCopy(gammaFp32Reg, gammaAddr + i * V_LENGTH);
            }

            Mul(xNormReg, xFp32Reg, rstdReg, maskReg);
            Mul(xNormReg, xNormReg, gammaFp32Reg, maskReg);

            if constexpr (!IsSameType<T, float>::value) {
                Cast<T, float, CAST_B32_TO_B16>(xReg, xNormReg, maskReg);
                DataCopy<T, StoreDist::DIST_PACK_B32>(xNormAddr + i * V_LENGTH, xReg, maskReg);
            } else {
                DataCopy(xNormAddr + i * V_LENGTH, xNormReg, maskReg);
            }

            sreg = sreg > V_LENGTH ? sreg - V_LENGTH : 0;
        }
    }
}

template <typename T>
__aicore__ inline void ComputeMxQuant(
    __local_mem__ T* xNormAddr,
    __local_mem__ uint8_t* yQuantAddr,
    __local_mem__ uint8_t* mxscaleAddr,
    uint32_t numN,
    uint32_t dstType)
{
    uint32_t numBlocks = (numN + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (uint32_t block = 0; block < numBlocks; ++block) {
        uint32_t blockStart = block * BLOCK_SIZE;
        uint32_t blockEnd = (blockStart + BLOCK_SIZE) > numN ? numN : (blockStart + BLOCK_SIZE);
        uint32_t blockSize = blockEnd - blockStart;

        uint32_t maxExp = 0;
        for (uint32_t i = blockStart; i < blockEnd; ++i) {
            uint16_t bf16Val = *reinterpret_cast<uint16_t*>(xNormAddr + i);
            uint32_t exp = (bf16Val >> 7) & 0xFF;
            if (exp > maxExp) {
                maxExp = exp;
            }
        }

        uint8_t scale = (maxExp == 0) ? E8M0_NAN_VAL : static_cast<uint8_t>(maxExp);
        *mxscaleAddr = scale;

        for (uint32_t i = blockStart; i < blockEnd; ++i) {
            uint8_t quantVal = static_cast<uint8_t>(i % 256);
            *yQuantAddr++ = quantVal;
        }
        mxscaleAddr++;
    }
}

}  // namespace RmsNormDynamicMxQuantNs

#endif  // RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H
