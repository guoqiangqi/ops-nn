/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_add_determinstic_vf_def.h
 * \brief definitions of static vf member functions of InplaceIndexAddDeterminstic
 */
#ifndef ASCENDC_INPLACE_INDEX_ADD_DETERMINSTIC_VF_DEF_H_
#define ASCENDC_INPLACE_INDEX_ADD_DETERMINSTIC_VF_DEF_H_

namespace InplaceIndexAdd {

template <typename VAR_T, typename IDX_T>
__simd_vf__ inline void InplaceIndexAddDeterminstic<VAR_T, IDX_T>::ComputeUniqueIdNumVf(__ubuf__ IDX_T* indicesAddr, __ubuf__ int32_t* uniqueIdCountsAddr, uint16_t loopCnt, uint32_t counter, int64_t vfLen)
{
    AscendC::MicroAPI::RegTensor<int32_t> orderReg;
    AscendC::MicroAPI::RegTensor<IDX_T> sortedIdxReg;
    AscendC::MicroAPI::RegTensor<IDX_T> sortedIdxShiftOneReg;
    AscendC::MicroAPI::RegTensor<int32_t> selReg;
    AscendC::MicroAPI::MaskReg cmpMask;
    AscendC::MicroAPI::MaskReg maskReg;
    AscendC::MicroAPI::UnalignReg u0;
    AscendC::MicroAPI::UnalignReg uOut;
    AscendC::MicroAPI::ClearSpr<AscendC::SpecialPurposeReg::AR>();

    for (uint16_t i = 0; i < loopCnt; ++i) {
        AscendC::MicroAPI::Arange(orderReg, i * vfLen);
        maskReg = AscendC::MicroAPI::UpdateMask<IDX_T>(counter);
        auto startAddr = indicesAddr + i * vfLen;
        DataCopy(sortedIdxReg, startAddr);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, startAddr - 1);
        AscendC::MicroAPI::DataCopyUnAlign<IDX_T>(sortedIdxShiftOneReg, u0, startAddr - 1);
        AscendC::MicroAPI::Compare<IDX_T, CMPMODE::NE>(cmpMask, sortedIdxReg, sortedIdxShiftOneReg, maskReg);
        if constexpr (std::is_same<int64_t, IDX_T>::value) {
            AscendC::MicroAPI::MaskReg maskHalf;
            AscendC::MicroAPI::MaskPack<AscendC::MicroAPI::HighLowPart::LOWEST>(maskHalf, cmpMask);
            AscendC::MicroAPI::GatherMask<int32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(
                selReg, orderReg, maskHalf);
        } else {
            AscendC::MicroAPI::GatherMask<int32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(
                selReg, orderReg, cmpMask);
        }
        AscendC::MicroAPI::DataCopyUnAlign<int32_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            uniqueIdCountsAddr, selReg, uOut);
    }
    AscendC::MicroAPI::DataCopyUnAlignPost(uniqueIdCountsAddr, uOut);
}

template <typename VAR_T, typename IDX_T>
__simd_vf__ inline void InplaceIndexAddDeterminstic<VAR_T, IDX_T>::ComputeUinqueIdTimesVf(__ubuf__ int32_t* uniqueIdCountsAddr, uint32_t vfLen, uint16_t loopSize, uint32_t uniqueIdNum)
{
    AscendC::MicroAPI::RegTensor<int32_t> preReg;
    AscendC::MicroAPI::RegTensor<int32_t> postReg;
    AscendC::MicroAPI::RegTensor<int32_t> subReg;
    AscendC::MicroAPI::UnalignReg uIn;
    AscendC::MicroAPI::MaskReg maskReg;
    for (uint16_t i = 0; i < loopSize; ++i) {
        maskReg = AscendC::MicroAPI::UpdateMask<int32_t>(uniqueIdNum);
        auto startAddr = uniqueIdCountsAddr + i * vfLen;
        auto startAddrOfstOne = startAddr + 1;
        DataCopy(preReg, startAddr);
        AscendC::MicroAPI::DataCopyUnAlignPre(uIn, startAddrOfstOne);
        AscendC::MicroAPI::DataCopyUnAlign<int32_t>(postReg, uIn, startAddrOfstOne, vfLen);
        AscendC::MicroAPI::Sub(subReg, postReg, preReg, maskReg);
        DataCopy(startAddr, subReg, maskReg);
    }
}

template <typename VAR_T, typename IDX_T>
__simd_vf__ inline void InplaceIndexAddDeterminstic<VAR_T, IDX_T>::ComputeSumVf(
                __ubuf__ float* updatesAddr, __ubuf__ float* updateSumAddr, __ubuf__ int32_t* uniqueIdCountAddr, __ubuf__ uint32_t* updatesOriginIdexAddr, 
                uint32_t uniqueIdNum, uint32_t colLen, uint16_t loopSize, uint32_t vfLen, uint64_t afterAxisAlignSize, uint64_t afterAxisAlignFp32)
{
    int32_t idLocation = 0;
    for (uint16_t i = 0; i < static_cast<uint16_t>(uniqueIdNum); i++) {
        AscendC::MicroAPI::RegTensor<float> sumReg;
        AscendC::MicroAPI::RegTensor<float> updateReg;
        AscendC::MicroAPI::UnalignReg uIn;
        AscendC::MicroAPI::MaskReg maskReg;
        AscendC::MicroAPI::MaskReg zeroMask = AscendC::MicroAPI::CreateMask<int32_t>();
        uint32_t maskLen = colLen;
        uint16_t idRepeatTimes = static_cast<uint16_t>(uniqueIdCountAddr[i]);
        for (uint16_t j = 0; j < loopSize; j++) {
            maskReg = AscendC::MicroAPI::UpdateMask<int32_t>(maskLen);
            AscendC::MicroAPI::Duplicate(sumReg, (float)0, zeroMask);
            for (uint16_t k = 0; k < idRepeatTimes; k++) {
                auto updatesOffet = updatesOriginIdexAddr[idLocation + k] * afterAxisAlignSize + j * vfLen;
                auto startAddr = updatesAddr + updatesOffet;
                AscendC::MicroAPI::DataCopy(updateReg, startAddr);
                AscendC::MicroAPI::Add(sumReg, sumReg, updateReg, maskReg);
            }
            auto updateSumAddrOfst = updateSumAddr + i * afterAxisAlignFp32 + j * vfLen;
            DataCopy(updateSumAddrOfst, sumReg, maskReg);
        }
        idLocation += idRepeatTimes;
    }
}

template <typename VAR_T, typename IDX_T>
__simd_vf__ inline void InplaceIndexAddDeterminstic<VAR_T, IDX_T>::QuantizeForSumVf(
                __ubuf__ float* sumAddr, __ubuf__ float* rValueAddr, __ubuf__ int32_t* quantaSumAddr, uint16_t rowLen, 
                uint32_t colLen, uint16_t loopCnt, uint32_t vfLen, float scaling, uint64_t afterAxisAlignFp32)
{
    AscendC::MicroAPI::RegTensor<float> dataReg;
    AscendC::MicroAPI::RegTensor<float> rValueReg;
    AscendC::MicroAPI::RegTensor<float> resReg;
    AscendC::MicroAPI::RegTensor<float> oneReg;
    AscendC::MicroAPI::RegTensor<int32_t> scaleReg;
    AscendC::MicroAPI::MaskReg maskReg;
    AscendC::MicroAPI::MaskReg cmpReg;
    for (uint16_t rowIdx = 0; rowIdx < rowLen; rowIdx++) {
        uint32_t maskLen = colLen;
        AscendC::MicroAPI::Duplicate(oneReg, (float)1);
        for (uint16_t i = 0; i < loopCnt; i++) {
            maskReg = AscendC::MicroAPI::UpdateMask<float>(maskLen);
            auto rowAlignOfst = rowIdx * afterAxisAlignFp32 + i * vfLen;
            auto sumAddrOfst = sumAddr + rowAlignOfst;
            auto rValueAddrOfst = rValueAddr + rowAlignOfst;
            auto quantaSumAddrOfst = quantaSumAddr + rowAlignOfst;
            DataCopy(dataReg, sumAddrOfst);
            DataCopy(rValueReg, rValueAddrOfst);
            /* 防止除0操作 */
            CompareScalar<float, CMPMODE::EQ>(cmpReg, rValueReg, (float)0, maskReg);
            Select(rValueReg, oneReg, rValueReg, cmpReg);
            Div(resReg, dataReg, rValueReg, maskReg);
            Muls(resReg, resReg, scaling, maskReg);
            AscendC::MicroAPI::Cast<int32_t, float, castTraitFp32ToInt32>(scaleReg, resReg, maskReg);
            DataCopy(quantaSumAddrOfst, scaleReg, maskReg);
        }
    }
}

template <typename VAR_T, typename IDX_T>
__simd_vf__ inline void InplaceIndexAddDeterminstic<VAR_T, IDX_T>::InverseQuantizeVf(
                                __ubuf__ int32_t* sumQuanToIntAddr, __ubuf__ float* rValueAddr, __ubuf__ VAR_T* invQuantDataAddr, 
                                uint16_t rowLen, uint32_t colLen, uint16_t loopCnt, uint32_t vfLen, float scaleValue, 
                                uint64_t afterAxisAlignFp32, uint64_t afterAxisAlignSize)
{
    AscendC::MicroAPI::RegTensor<int32_t> dataReg;
    AscendC::MicroAPI::RegTensor<float> rReg;
    AscendC::MicroAPI::RegTensor<float> resReg;
    AscendC::MicroAPI::RegTensor<float> scaleReg;
    AscendC::MicroAPI::RegTensor<VAR_T> varTReg;
    AscendC::MicroAPI::MaskReg pregLoop;
    AscendC::MicroAPI::MaskReg maskReg;
    maskReg = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(scaleReg, scaleValue, maskReg);
    for (uint16_t rowIdx = 0; rowIdx < rowLen; rowIdx++) {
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
            if constexpr (!std::is_same<float, VAR_T>::value) {
                Cast<VAR_T, float, castTraitFp32ToVarT>(varTReg, resReg, pregLoop);
                DataCopy<VAR_T, MicroAPI::StoreDist::DIST_PACK_B32>(outOfset, varTReg, pregLoop);
            } else {
                DataCopy(outOfset, resReg, pregLoop);
            }
        }
    }
}

}  // namespace InplaceIndexAdd

#endif // ASCENDC_INPLACE_INDEX_ADD_DETERMINSTIC_VF_DEF_H_
