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
 * \file adaptive_pool3d_common.h
 * \brief
 */
#ifndef ADAPTIVE_POOL3D_COMMON_H_
#define ADAPTIVE_POOL3D_COMMON_H_
namespace AdaptivePool3d{
using namespace AscendC;

template <typename T, typename U>
__aicore__ inline void StoreOneValue(const __local_mem__ void* dstAddr, MicroAPI::RegTensor<U>& srcReg,
                                       MicroAPI::MaskReg& maskReg, uint32_t offset)
{
    auto addr = (__local_mem__ T*)dstAddr + offset;
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, srcReg, maskReg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::Cast<bfloat16_t, float, CASTB4TOB2>(regBf16, srcReg, maskReg);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regBf16, maskReg);
    } else if constexpr (sizeof(T) == DIGHT4) {
        MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(addr, (MicroAPI::RegTensor<T>&)srcReg, maskReg);
    } else {
        MicroAPI::UnalignReg uReg;
        MicroAPI::DataCopyUnAlign(addr, srcReg, uReg, 1);
        MicroAPI::DataCopyUnAlignPost(addr, uReg, 0);
    }
}

template <typename T, typename U>
__aicore__ inline void LoadOneValue(const __local_mem__ void* srcAddr, MicroAPI::RegTensor<U>& dstReg,
                                      MicroAPI::MaskReg& preg, uint32_t offset)
{
    auto addr = (__local_mem__ T*)srcAddr + offset;
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_BRC_B16>(regBf16, addr);
        MicroAPI::Cast<float, bfloat16_t, CASTB2TOB4>(dstReg, regBf16, preg);
    } else if constexpr (IsSameType<T, half>::value) {
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(dstReg, addr);
    } else if constexpr (sizeof(T) == DIGHT4) {
        MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(dstReg, addr);
    } else {
        MicroAPI::UnalignReg ureg;
        MicroAPI::DataCopyUnAlignPre(ureg, addr);
        MicroAPI::DataCopyUnAlign(dstReg, ureg, addr, 1);
    }
}

template <typename T, typename U>
__aicore__ inline void LoadXLocalToReg(const __local_mem__ void* srcAddr, MicroAPI::RegTensor<U>& dstReg,
                                     MicroAPI::MaskReg& preg, MicroAPI::AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::DataCopy(dstReg, (__local_mem__ half*)srcAddr, offset);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(regBf16, (__local_mem__ bfloat16_t*)srcAddr, offset);
        MicroAPI::Cast<float, bfloat16_t, CASTB2TOB4>(dstReg, regBf16, preg);
    } else {
        MicroAPI::DataCopy(dstReg, (__local_mem__ float*)srcAddr, offset);
    }
}

template <typename T>
__aicore__ inline void PadInfToLocalMem(const __local_mem__ void* dstAddr, uint32_t padNum, uint32_t offset, T padValue)
{
    MicroAPI::RegTensor<T> vReg;
    MicroAPI::UnalignReg uReg;
    MicroAPI::Duplicate(vReg, padValue);
    auto addr = (__local_mem__ T*)dstAddr + offset;
    MicroAPI::DataCopyUnAlign(addr, vReg, uReg, padNum);
    MicroAPI::DataCopyUnAlignPost(addr, uReg, 0);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

template <typename U, typename UINDEX>
__aicore__ inline void CalcMaxAndIndex(MicroAPI::RegTensor<U>& dstMax, MicroAPI::RegTensor<UINDEX>& dstIndex,
    MicroAPI::RegTensor<U>& srcMax, MicroAPI::RegTensor<UINDEX>& srcIndex, UINDEX idxDefaultValue)
{
    // select first max value or last nan from one reg
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskRegNotNan;
    MicroAPI::MaskReg maskRegNan;
    MicroAPI::RegTensor<U> vRegMaxNotNan;
    MicroAPI::RegTensor<U> vRegMaxNotNanAll;
    MicroAPI::RegTensor<UINDEX> uIndexReg;
    // calc last nan index
    MicroAPI::Duplicate(uIndexReg, idxDefaultValue);
    MicroAPI::Compare<U, CMPMODE::NE>(maskRegNan, srcMax, srcMax, maskAll); // nan mask
    MicroAPI::Select(uIndexReg, srcIndex, uIndexReg, maskRegNan);
    MicroAPI::ReduceMax(uIndexReg, uIndexReg, maskAll);

    // calc not nan max value and index
    MicroAPI::Compare<U, CMPMODE::EQ>(maskRegNotNan, srcMax, srcMax, maskAll);
    MicroAPI::ReduceMax(vRegMaxNotNan, srcMax, maskRegNotNan); 
    MicroAPI::Duplicate(vRegMaxNotNanAll, vRegMaxNotNan, maskAll);
    MicroAPI::Compare<U, CMPMODE::EQ>(maskRegNotNan, srcMax, vRegMaxNotNanAll, maskAll);
    MicroAPI::ReduceMin(dstIndex, srcIndex, maskRegNotNan);

    // compare nanIndex and -1 to get mask, select index
    MicroAPI::CompareScalar<UINDEX, CMPMODE::NE>(maskRegNan, uIndexReg, idxDefaultValue, maskAll);
    MicroAPI::Select(dstIndex, uIndexReg, dstIndex, maskRegNan);
    MicroAPI::ReduceMax(dstMax, srcMax, maskAll);

    // all value in the kernel is -inf
    MicroAPI::CompareScalar<UINDEX, CMPMODE::EQ>(maskRegNotNan, dstIndex, idxDefaultValue, maskAll);
    MicroAPI::Duplicate(uIndexReg, static_cast<UINDEX>(0));
    MicroAPI::Select(dstIndex, uIndexReg, dstIndex, maskRegNotNan);
}

template <typename TINDEX>
__aicore__ inline void CalcDivAndMod(MicroAPI::RegTensor<TINDEX>& totalReg, MicroAPI::RegTensor<TINDEX>& divisorReg,
    MicroAPI::RegTensor<TINDEX>& divReg, MicroAPI::RegTensor<TINDEX>& modReg)
{
    MicroAPI::MaskReg maskOne = MicroAPI::CreateMask<TINDEX, MicroAPI::MaskPattern::VL1>();
    MicroAPI::RegTensor<TINDEX> tmpReg;

    MicroAPI::Div(divReg, totalReg, divisorReg, maskOne);
    MicroAPI::Mul(tmpReg, divReg, divisorReg, maskOne);
    MicroAPI::Sub(modReg, totalReg, tmpReg, maskOne);
}

template <typename TINDEX, typename UINDEX, int32_t SPLIT_MODE>
__aicore__ inline void CalcRealIndex(MicroAPI::RegTensor<TINDEX>& resIndex, MicroAPI::RegTensor<UINDEX>& index,
    TINDEX wInDim, TINDEX inHW, TINDEX curkW, TINDEX curkHW, TINDEX curOffset)
{
    MicroAPI::MaskReg maskOne = MicroAPI::CreateMask<UINDEX, MicroAPI::MaskPattern::VL1>();
    MicroAPI::RegTensor<int32_t> regTmp;

    // calc index type use int16, need change to int32
    if constexpr (IsSameType<UINDEX, int16_t>::value) {
        MicroAPI::Cast<int32_t, int16_t, CASTB2TOB4>(regTmp, index, maskOne);
    } else {
        MicroAPI::Move(regTmp, index, maskOne);
    }

    // output index type use int64, need change to int64
    if constexpr (IsSameType<TINDEX, int64_t>::value) {
        MicroAPI::Cast<int64_t, int32_t, CASTB4TOB8>(resIndex, regTmp, maskOne);
    } else {
        MicroAPI::Move(resIndex, regTmp, maskOne);
    }

    if constexpr (SPLIT_MODE == SPLIT_W) {
        MicroAPI::Adds(resIndex, resIndex, curOffset, maskOne);
    } else if constexpr (SPLIT_MODE == SPLIT_H) {
        MicroAPI::RegTensor<TINDEX> regOffset;
        MicroAPI::RegTensor<TINDEX> regCurkW;
        MicroAPI::RegTensor<TINDEX> regHOffset;
        MicroAPI::Duplicate(regOffset, curOffset, maskOne);
        MicroAPI::Duplicate(regCurkW, curkW, maskOne);
        CalcDivAndMod<TINDEX>(resIndex, regCurkW, regHOffset, resIndex);
        MicroAPI::Muls(regHOffset, regHOffset, wInDim, maskOne);
        MicroAPI::Add(resIndex, resIndex, regHOffset, maskOne);
        MicroAPI::Add(resIndex, resIndex, regOffset, maskOne);
    } else {
        MicroAPI::RegTensor<TINDEX> regOffset;
        MicroAPI::RegTensor<TINDEX> regCurkW;
        MicroAPI::RegTensor<TINDEX> regCurkHW;
        MicroAPI::RegTensor<TINDEX> regDOffset;
        MicroAPI::RegTensor<TINDEX> regHOffset;
        MicroAPI::Duplicate(regOffset, curOffset, maskOne);
        MicroAPI::Duplicate(regCurkHW, curkHW, maskOne);
        MicroAPI::Duplicate(regCurkW, curkW, maskOne);
        CalcDivAndMod<TINDEX>(resIndex, regCurkHW, regDOffset, resIndex);
        CalcDivAndMod<TINDEX>(resIndex, regCurkW, regHOffset, resIndex);
        MicroAPI::Muls(regDOffset, regDOffset, inHW, maskOne);
        MicroAPI::Muls(regHOffset, regHOffset, wInDim, maskOne);
        MicroAPI::Add(resIndex, resIndex, regDOffset, maskOne);
        MicroAPI::Add(resIndex, resIndex, regHOffset, maskOne);
        MicroAPI::Add(resIndex, resIndex, regOffset, maskOne);
    }
}

template <typename T1, typename T2, typename TINDEX>
__aicore__ inline void UpdateMaxAndIndex(MicroAPI::RegTensor<T2>& res, MicroAPI::RegTensor<TINDEX>& realResIndex,
    const __local_mem__ T1* dstLocalAddr, const __local_mem__ TINDEX* indexLocalAddr, int32_t offset, int32_t isPadValue)
{
    // get data from local mem
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg notNanMaskReg;
    MicroAPI::MaskReg nanMaskReg;
    MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::VL1>();
    MicroAPI::MaskReg maskOne = MicroAPI::CreateMask<TINDEX, MicroAPI::MaskPattern::VL1>();
    MicroAPI::RegTensor<T2> lastRes;
    MicroAPI::RegTensor<TINDEX> lastResIndex;

    // get last res from local mem
    LoadOneValue<T1, T2>(dstLocalAddr, lastRes, pregOne, offset);
    LoadOneValue<TINDEX, TINDEX>(indexLocalAddr, lastResIndex, maskOne, offset);

    // calc last max value and mask
    MicroAPI::Compare<T2, CMPMODE::NE>(nanMaskReg, res, res, maskAll);
    MicroAPI::Compare<T2, CMPMODE::GT>(notNanMaskReg, res, lastRes, maskAll);
    MicroAPI::MaskXor(notNanMaskReg, notNanMaskReg, nanMaskReg, maskAll);
    MicroAPI::Select(res, res, lastRes, notNanMaskReg);

    // calc last index
    MicroAPI::CompareScalar<TINDEX, CMPMODE::EQ>(nanMaskReg, lastResIndex, isPadValue, maskAll);
    MicroAPI::Select(lastResIndex, realResIndex, lastResIndex, nanMaskReg);
    MicroAPI::Select(realResIndex, realResIndex, lastResIndex, notNanMaskReg); 
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
}

template <typename UINDEX, bool MULTI_W>
__aicore__ inline void CalGatherIdx(MicroAPI::RegTensor<UINDEX>& gIdxReg, MicroAPI::RegTensor<UINDEX>& gOffReg,
    UINDEX curkw, UINDEX gStride, uint16_t wLoops, UINDEX multiWOffset)
{
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<UINDEX, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<UINDEX> idxTempReg;
    MicroAPI::RegTensor<UINDEX> curkwReg;
    MicroAPI::RegTensor<UINDEX> strideReg;
    MicroAPI::MaskReg offMask;

    MicroAPI::Move(idxTempReg, gIdxReg, maskAll);
    MicroAPI::Duplicate(strideReg, gStride, maskAll);
    if constexpr (MULTI_W) {
        for (uint16_t i = 1; i < wLoops; i++) {
            MicroAPI::Adds(gOffReg, gOffReg, curkw, maskAll);
            MicroAPI::Compare<UINDEX, CMPMODE::GE>(offMask, idxTempReg, gOffReg, maskAll);
            MicroAPI::Duplicate(strideReg, gStride, offMask);
            MicroAPI::Add(gIdxReg, gIdxReg, strideReg, offMask);
        }
    } else {
        MicroAPI::Adds(gOffReg, gOffReg, curkw, maskAll);
        MicroAPI::Compare<UINDEX, CMPMODE::GE>(offMask, idxTempReg, gOffReg, maskAll);
        MicroAPI::Duplicate(strideReg, gStride, offMask);
        MicroAPI::Add(gIdxReg, gIdxReg, strideReg, offMask);
    }
    MicroAPI::Adds(gIdxReg, gIdxReg, multiWOffset, offMask);
}

template <typename T, typename U, typename UINDEX>
__aicore__ inline void GatherLoadXLocalToReg(const __local_mem__ void* srcAddr, MicroAPI::RegTensor<U>& dstReg,
    MicroAPI::RegTensor<UINDEX>& gIdxReg, MicroAPI::MaskReg& preg, U minValue)
{
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg padMask;
    MicroAPI::RegTensor<U> padReg;
    
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::DataCopyGather(dstReg, (__local_mem__ half*)srcAddr, (MicroAPI::RegTensor<uint16_t>&)gIdxReg, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::DataCopyGather(regBf16, (__local_mem__ bfloat16_t*)srcAddr, (MicroAPI::RegTensor<uint32_t>&)gIdxReg, preg);
        MicroAPI::UnPack((MicroAPI::RegTensor<uint32_t> &)dstReg, (MicroAPI::RegTensor<uint16_t> &)regBf16);
        MicroAPI::Cast<float, bfloat16_t, CASTB2TOB4>(dstReg, dstReg, preg);
    } else {
        MicroAPI::DataCopyGather(dstReg, (__local_mem__ float*)srcAddr, (MicroAPI::RegTensor<uint32_t>&)gIdxReg, preg);
    }
    MicroAPI::Duplicate(padReg, minValue);
    MicroAPI::MaskNot(padMask, preg, maskAll);
    MicroAPI::Select(dstReg, padReg, dstReg, padMask);
}

template <typename UINDEX>
__aicore__ inline void CalGatherBaseInfo(MicroAPI::RegTensor<UINDEX>& goffReg, MicroAPI::RegTensor<UINDEX>& gidxReg, 
    UINDEX curkW, UINDEX MultiCurkw, UINDEX repeatItems, UINDEX totalIdx, UINDEX wLoop)
{
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<UINDEX, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<UINDEX> totalReg;
    MicroAPI::RegTensor<UINDEX> divisorReg;
    MicroAPI::RegTensor<UINDEX> totalOffsetReg;
    MicroAPI::RegTensor<UINDEX> divReg;

    MicroAPI::Duplicate(goffReg, (wLoop - 1) * MultiCurkw);
    MicroAPI::Duplicate(totalReg, wLoop * curkW);
    MicroAPI::Duplicate(divisorReg, repeatItems);
    CalcDivAndMod(totalReg, divisorReg, divReg, gidxReg);
    MicroAPI::Duplicate(gidxReg, gidxReg, maskAll);
    MicroAPI::Add(gidxReg, goffReg, gidxReg, maskAll);
    MicroAPI::Adds(gidxReg, goffReg, 1, maskAll);
}
} // end AdaptivePool3d
#endif // end ADAPTIVE_POOL3D_COMMON_H_