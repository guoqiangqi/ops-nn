/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_add_determinstic_vf.h
 * \brief vector vf helpers for deterministic kernel of scatter_nd_add
 */
#ifndef SCATTER_ND_ADD_DETERMINISTIC_VF_H
#define SCATTER_ND_ADD_DETERMINISTIC_VF_H

#include "kernel_operator.h"

namespace ScatterNdAdd {
using namespace AscendC;

static constexpr MicroAPI::CastTrait castTraitFp32ToInt32 = {
    MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait castTraitInt32ToFp32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr MicroAPI::CastTrait castTraitFp32ToVarT = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T>
__simd_vf__ inline void QuantizeForSumVf(
    __ubuf__ float* sumAddr, __ubuf__ float* rValueAddr, __ubuf__ int32_t* quantaSumAddr, uint16_t rowLen,
    uint16_t loopCnt, uint32_t afterAxis, uint32_t afterAxisAlignFp32, uint32_t vfLen, float scaling)
{
    AscendC::MicroAPI::RegTensor<float> dataReg;
    AscendC::MicroAPI::RegTensor<float> rValueReg;
    AscendC::MicroAPI::RegTensor<float> resReg;
    AscendC::MicroAPI::RegTensor<float> oneReg;
    AscendC::MicroAPI::RegTensor<int32_t> scaleReg;
    AscendC::MicroAPI::MaskReg maskReg;
    AscendC::MicroAPI::MaskReg cmpReg;
    for (uint16_t rowIdx = 0; rowIdx < static_cast<uint16_t>(rowLen); rowIdx++) {
        uint32_t maskLen = afterAxis;
        AscendC::MicroAPI::Duplicate(oneReg, (float)1);
        for (uint16_t i = 0; i < loopCnt; i++) {
            maskReg = AscendC::MicroAPI::UpdateMask<float>(maskLen);
            auto rowAlignOfst = rowIdx * afterAxisAlignFp32 + i * vfLen;
            auto sumAddrOfst = sumAddr + rowAlignOfst;
            auto rValueAddrOfst = rValueAddr + rowAlignOfst;
            auto quantaSumAddrOfst = quantaSumAddr + rowAlignOfst;
            DataCopy(dataReg, sumAddrOfst);
            DataCopy(rValueReg, rValueAddrOfst);
            AscendC::MicroAPI::CompareScalar<float, CMPMODE::EQ>(cmpReg, rValueReg, (float)0, maskReg);
            AscendC::MicroAPI::Select(rValueReg, oneReg, rValueReg, cmpReg);
            AscendC::MicroAPI::Div(resReg, dataReg, rValueReg, maskReg);
            AscendC::MicroAPI::Muls(resReg, resReg, scaling, maskReg);
            AscendC::MicroAPI::Cast<int32_t, float, castTraitFp32ToInt32>(scaleReg, resReg, maskReg);
            DataCopy(quantaSumAddrOfst, scaleReg, maskReg);
        }
    }
}

template <typename T>
__simd_vf__ inline void InverseQuantizeVf(
    __ubuf__ int32_t* sumQuanToIntAddr, __ubuf__ float* rValueAddr, __ubuf__ T* invQuantDataAddr, uint16_t rowLen,
    uint16_t loopCnt, uint32_t colLen, uint32_t afterAxisAlignFp32, uint32_t afterAxisAlignSize, uint32_t vfLen,
    float scaleValue)
{
    AscendC::MicroAPI::RegTensor<int32_t> dataReg;
    AscendC::MicroAPI::RegTensor<float> rReg;
    AscendC::MicroAPI::RegTensor<float> resReg;
    AscendC::MicroAPI::RegTensor<float> scaleReg;
    AscendC::MicroAPI::RegTensor<T> varTReg;
    AscendC::MicroAPI::MaskReg pregLoop;
    AscendC::MicroAPI::MaskReg maskReg;
    maskReg = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(scaleReg, scaleValue, maskReg);
    for (uint16_t rowIdx = 0; rowIdx < static_cast<uint16_t>(rowLen); rowIdx++) {
        uint32_t maskLen = colLen;
        for (uint16_t i = 0; i < loopCnt; ++i) {
            pregLoop = AscendC::MicroAPI::UpdateMask<uint32_t>(maskLen);
            auto rowAlignOfst = rowIdx * afterAxisAlignFp32 + i * vfLen;
            DataCopy(dataReg, sumQuanToIntAddr + rowAlignOfst);
            DataCopy(rReg, rValueAddr + rowAlignOfst);
            Cast<float, int32_t, castTraitInt32ToFp32>(resReg, dataReg, pregLoop);
            Mul(resReg, resReg, rReg, pregLoop);
            Div(resReg, resReg, scaleReg, pregLoop);

            auto outOfset = invQuantDataAddr + rowIdx * afterAxisAlignSize + i * vfLen;
            if constexpr (!std::is_same<float, T>::value) {
                Cast<T, float, castTraitFp32ToVarT>(varTReg, resReg, pregLoop);
                DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(outOfset, varTReg, pregLoop);
            } else {
                DataCopy(outOfset, resReg, pregLoop);
            }
        }
    }
}
} // namespace ScatterNdAdd

#endif // SCATTER_ND_ADD_DETERMINISTIC_VF_H
