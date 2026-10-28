/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_vf.h
 * \brief AddRmsNorm 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef ADD_RMS_NORM_VF_H_
#define ADD_RMS_NORM_VF_H_

#include "kernel_operator.h"
#include "../add_rms_norm_regbase_common.h"

namespace AddRmsNorm {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace NormCommon;

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由各宿主薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

// dstLocal = reduceSum((x1+x2)^2)，单行
template <typename T>
__simd_vf__ inline void AddRmsNormFormerV2VF(__ubuf__ T* mainAddr, __ubuf__ T* tailAddr, __ubuf__ T* masterAddr,
                                             __ubuf__ T* mainAddr2, __ubuf__ T* tailAddr2, __ubuf__ T* masterAddr2,
                                             __ubuf__ float* workAddr, __ubuf__ float* dstAddr, uint32_t offset,
                                             uint32_t remainSreg, uint16_t remainRepeats, uint32_t masterSreg,
                                             uint16_t masterRepeats, uint32_t mergeSreg, uint16_t mergeRepeats,
                                             uint32_t meanSreg)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vMean, vDupReg, rstdReg;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregMask;

    for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
        pregMask = UpdateMask<float>(remainSreg);
        LoadForHandleRemainV2(mainAddr, tailAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                              static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, tailA, tailB, pregMask,
                              mainAddr2, tailAddr2);
        Add(mainA, mainA, tailA, pregMask);
        Add(mainB, mainB, tailB, pregMask);
        Add(mainA, mainA, mainB, pregMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
    }
    for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
        pregMask = UpdateMask<float>(masterSreg);
        LoadForHandleMasterV2(masterAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                              static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, pregMask, masterAddr2);
        Add(mainA, mainA, mainB, pregMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vMean, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
        pregMask = UpdateMask<float>(mergeSreg);
        LoadAlign(mainA, workAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(mainB, workAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
        Add(mainA, mainA, mainB, pregMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    {
        pregMask = UpdateMask<float>(meanSreg);
        LoadAlign(mainA, workAddr + 0);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
    }
}

// rstdLocal = 1 / sqrt(reduceSum((x1+x2)^2) * avgFactor + epsilon)，多行一次 VF
template <typename T>
__simd_vf__ inline void AddRmsNormFormerV1MultiNVF(
    __ubuf__ T* mainAddr, __ubuf__ T* tailAddr, __ubuf__ T* masterAddr, __ubuf__ T* mainAddr2, __ubuf__ T* tailAddr2,
    __ubuf__ T* masterAddr2, __ubuf__ float* xFp32MainAddr, __ubuf__ float* xFp32TailAddr,
    __ubuf__ float* xFp32MasterAddr, __ubuf__ T* mainAddr3, __ubuf__ T* tailAddr3, __ubuf__ T* masterAddr3,
    __ubuf__ T* mainAddr4, __ubuf__ T* tailAddr4, __ubuf__ T* masterAddr4, __ubuf__ float* xFp32MainAddr3,
    __ubuf__ float* xFp32TailAddr3, __ubuf__ float* xFp32MasterAddr3, __ubuf__ float* workAddr,
    __ubuf__ float* rstdAddr, __ubuf__ float* workAddr1, __ubuf__ float* rstdAddr1, uint32_t remainTile,
    uint32_t masterTile, uint32_t mergeTile, uint32_t meanTile, uint16_t remainRepeats, uint16_t masterRepeats,
    uint16_t mergeRepeats, float avgFactor, float epsilon, uint32_t offset, uint32_t count, uint32_t curRows)
{
    for (uint16_t row = 0; row < static_cast<uint16_t>(curRows / 2); row++) {
        uint32_t remainSreg = remainTile;
        uint32_t masterSreg = masterTile;
        uint32_t meanSreg = meanTile;
        uint32_t mergeSreg = mergeTile;
        RegTensor<float> mainA, mainB, tailA, tailB, vMean, vDupReg, rstdReg;
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregMask;

        uint32_t remainSreg1 = remainTile;
        uint32_t masterSreg1 = masterTile;
        uint32_t mergeSreg1 = mergeTile;
        uint32_t meanSreg1 = meanTile;
        RegTensor<float> mainA3, mainB3, tailA3, tailB3, vMean3, vDupReg3, rstdReg3;
        MaskReg pregMain1 = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge1 = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregMask1;

        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregMask = UpdateMask<float>(remainSreg);
            LoadForHandleRemainV1(mainAddr, tailAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                  static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, tailA, tailB, pregMask,
                                  xFp32MainAddr, xFp32TailAddr, mainAddr2, tailAddr2);
            Add(mainA, mainA, tailA, pregMask);
            Add(mainB, mainB, tailB, pregMask);
            Add(mainA, mainA, mainB, pregMask);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
        }
        for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
            pregMask = UpdateMask<float>(masterSreg);
            LoadForHandleMasterV1(masterAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                  static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, pregMask,
                                  xFp32MasterAddr, masterAddr2);
            Add(mainA, mainA, mainB, pregMask);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vMean, pregMerge);
        }
        // unroll part
        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregMask1 = UpdateMask<float>(remainSreg1);
            LoadForHandleRemainV1(mainAddr3, tailAddr3, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                  static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA3, mainB3, tailA3, tailB3,
                                  pregMask1, xFp32MainAddr3, xFp32TailAddr3, mainAddr4, tailAddr4);
            Add(mainA3, mainA3, tailA3, pregMask1);
            Add(mainB3, mainB3, tailB3, pregMask1);
            Add(mainA3, mainA3, mainB3, pregMask1);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean3, mainA3, pregMask1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean3, pregMerge1);
        }
        for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
            pregMask1 = UpdateMask<float>(masterSreg1);
            LoadForHandleMasterV1(masterAddr3, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                  static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA3, mainB3, pregMask1,
                                  xFp32MasterAddr3, masterAddr4);
            Add(mainA3, mainA3, mainB3, pregMask1);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean3, mainA3, pregMask1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + remainRepeats + i, vMean3, pregMerge1);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregMask = UpdateMask<float>(mergeSreg);
            LoadAlign(mainA, workAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainB, workAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainA, mainA, mainB, pregMask);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
        }
        // unroll part
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregMask1 = UpdateMask<float>(mergeSreg1);
            LoadAlign(mainA3, workAddr1 + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainB3, workAddr1 + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainA3, mainA3, mainB3, pregMask1);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean3, mainA3, pregMask1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean3, pregMerge1);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        {
            pregMask = UpdateMask<float>(meanSreg);
            LoadAlign(mainA, workAddr + 0);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregMask);
            Muls(vMean, vMean, avgFactor, pregMerge);
            Adds(vMean, vMean, epsilon, pregMerge);
            Sqrt(vMean, vMean, pregMerge);
            Duplicate(vDupReg, float(1.0), pregMerge);
            Div(rstdReg, vDupReg, vMean, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + offset, rstdReg, pregMerge);
        }
        // unroll part
        {
            pregMask1 = UpdateMask<float>(meanSreg1);
            LoadAlign(mainA3, workAddr1 + 0);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean3, mainA3, pregMask1);
            Muls(vMean3, vMean3, avgFactor, pregMerge1);
            Adds(vMean3, vMean3, epsilon, pregMerge1);
            Sqrt(vMean3, vMean3, pregMerge1);
            Duplicate(vDupReg3, float(1.0), pregMerge1);
            Div(rstdReg3, vDupReg3, vMean3, pregMerge1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr1 + offset, rstdReg3, pregMerge1);
        }
        offset += 1;
        mainAddr += int64_t(count);
        tailAddr += int64_t(count);
        masterAddr += int64_t(count);
        mainAddr2 += int64_t(count);
        tailAddr2 += int64_t(count);
        masterAddr2 += int64_t(count);
        xFp32MainAddr += int64_t(count);
        xFp32TailAddr += int64_t(count);
        xFp32MasterAddr += int64_t(count);

        mainAddr3 += int64_t(count);
        tailAddr3 += int64_t(count);
        masterAddr3 += int64_t(count);
        mainAddr4 += int64_t(count);
        tailAddr4 += int64_t(count);
        masterAddr4 += int64_t(count);
        xFp32MainAddr3 += int64_t(count);
        xFp32TailAddr3 += int64_t(count);
        xFp32MasterAddr3 += int64_t(count);
    }
}

// （isWithTail 为真时的单行处理）
template <typename T>
__simd_vf__ inline void AddRmsNormFormerV1MultiNTailVF(
    __ubuf__ T* mainAddr5, __ubuf__ T* tailAddr5, __ubuf__ T* masterAddr5, __ubuf__ T* mainAddr6, __ubuf__ T* tailAddr6,
    __ubuf__ T* masterAddr6, __ubuf__ float* xFp32MainAddr5, __ubuf__ float* xFp32TailAddr5,
    __ubuf__ float* xFp32MasterAddr5, __ubuf__ float* workAddr1, __ubuf__ float* rstdAddr1, uint32_t tailOffset,
    uint32_t remainTile, uint32_t masterTile, uint32_t mergeTile, uint32_t meanTile, uint16_t remainRepeats,
    uint16_t masterRepeats, uint16_t mergeRepeats, float avgFactor, float epsilon)
{
    uint32_t remainSreg1 = remainTile;
    uint32_t masterSreg1 = masterTile;
    uint32_t meanSreg1 = meanTile;
    uint32_t mergeSreg1 = mergeTile;
    RegTensor<float> mainA1, mainB1, tailA1, tailB1, vMean1, vDupReg1, rstdReg1;
    MaskReg pregMerge1 = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregMain1 = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMask1;

    for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
        pregMask1 = UpdateMask<float>(remainSreg1);
        LoadForHandleRemainV1(mainAddr5, tailAddr5, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                              static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA1, mainB1, tailA1, tailB1, pregMask1,
                              xFp32MainAddr5, xFp32TailAddr5, mainAddr6, tailAddr6);
        Add(mainA1, mainA1, tailA1, pregMask1);
        Add(mainB1, mainB1, tailB1, pregMask1);
        Add(mainA1, mainA1, mainB1, pregMask1);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregMask1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
    }
    for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
        pregMask1 = UpdateMask<float>(masterSreg1);
        LoadForHandleMasterV1(masterAddr5, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                              static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA1, mainB1, pregMask1,
                              xFp32MasterAddr5, masterAddr6);
        Add(mainA1, mainA1, mainB1, pregMask1);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregMask1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + remainRepeats + i, vMean1, pregMerge1);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
        pregMask1 = UpdateMask<float>(mergeSreg1);
        LoadAlign(mainA1, workAddr1 + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(mainB1, workAddr1 + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
        Add(mainA1, mainA1, mainB1, pregMask1);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregMask1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    {
        pregMask1 = UpdateMask<float>(meanSreg1);
        LoadAlign(mainA1, workAddr1 + 0);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregMask1);
        Muls(vMean1, vMean1, avgFactor, pregMerge1);
        Adds(vMean1, vMean1, epsilon, pregMerge1);
        Sqrt(vMean1, vMean1, pregMerge1);
        Duplicate(vDupReg1, float(1.0), pregMerge1);
        Div(rstdReg1, vDupReg1, vMean1, pregMerge1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr1 + tailOffset, rstdReg1, pregMerge1);
    }
}

// （if constexpr 分支结构原样保留）：yLocal = xFp32 * rstd * gammaLocal，单行
template <typename T>
__simd_vf__ inline void AddRmsNormLatterYVF(__ubuf__ float* xAddr1, __ubuf__ float* xAddr2, __ubuf__ T* gammaAddr1,
                                            __ubuf__ T* gammaAddr2, __ubuf__ float* srcAddr2, __ubuf__ T* yAddr1,
                                            __ubuf__ T* yAddr2, __ubuf__ T* xOutAddr1, __ubuf__ T* xOutAddr2,
                                            uint32_t offset, uint32_t sreg, uint16_t repeatTimes)
{
    if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> yB16Reg1, yB16Reg2;
        RegTensor<float> xB32Reg1, xB32Reg2;
        RegTensor<T> gammaReg1, gammaReg2;
        RegTensor<float> rstdReg;
        RegTensor<float> dst1Reg, gammaFp32Reg1, yReg1;
        RegTensor<float> dst2Reg, gammaFp32Reg2, yReg2;
        RegTensor<T> xout16Reg1, xout16Reg2;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAlign(xB32Reg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign(xB32Reg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(gammaReg1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(gammaReg2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            Cast<float, T, castTraitB162B32>(gammaFp32Reg1, gammaReg1, maskReg);
            Cast<float, T, castTraitB162B32>(gammaFp32Reg2, gammaReg2, maskReg);
            Mul(dst1Reg, xB32Reg1, rstdReg, maskReg);
            Mul(dst2Reg, xB32Reg2, rstdReg, maskReg);
            Mul(yReg1, dst1Reg, gammaFp32Reg1, maskReg);
            Mul(yReg2, dst2Reg, gammaFp32Reg2, maskReg);
            Cast<T, float, castTraitB322B16>(yB16Reg1, yReg1, maskReg);
            Cast<T, float, castTraitB322B16>(yB16Reg2, yReg2, maskReg);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg1, maskReg);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg2, maskReg);
            // outX
            Cast<T, float, castTraitB322B16>(xout16Reg1, xB32Reg1, maskReg);
            Cast<T, float, castTraitB322B16>(xout16Reg2, xB32Reg2, maskReg);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(xOutAddr1 + static_cast<uint32_t>(i * V_LENGTH), xout16Reg1,
                                                    maskReg);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(xOutAddr2 + static_cast<uint32_t>(i * V_LENGTH), xout16Reg2,
                                                    maskReg);
        }
    } else if constexpr (IsSameType<T, float>::value) {
        RegTensor<float> rstdReg;
        RegTensor<float> xReg1, gammaReg1, yReg1, vRegTmp1;
        RegTensor<float> xReg2, gammaReg2, yReg2, vRegTmp2;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAlign(xReg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign(xReg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign(gammaReg1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign(gammaReg2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            Mul(vRegTmp1, xReg1, rstdReg, maskReg);
            Mul(vRegTmp2, xReg2, rstdReg, maskReg);
            Mul(yReg1, vRegTmp1, gammaReg1, maskReg);
            Mul(yReg2, vRegTmp2, gammaReg2, maskReg);
            StoreAlign(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yReg1, maskReg);
            StoreAlign(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yReg2, maskReg);
            // outX
            StoreAlign(xOutAddr1 + static_cast<uint32_t>(i * V_LENGTH), xReg1, maskReg);
            StoreAlign(xOutAddr2 + static_cast<uint32_t>(i * V_LENGTH), xReg2, maskReg);
        }
    }
}

// 在线合并被进位覆盖的低层 partial（recomputeSumLen 为 AR_RECOMPUTE_SUM_LEN，宿主取值传参）
__simd_vf__ inline void AddRmsNormSplitARUpdateCacheVF(__ubuf__ float* cachePtr, __ubuf__ float* srcPtr,
                                                       uint16_t cacheId, int64_t recomputeSumLen)
{
    RegTensor<float> aReg;
    RegTensor<float> bReg;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    LoadAlign<float, LoadDist::DIST_BRC_B32>(aReg, srcPtr);
    for (uint16_t j = 0; j < cacheId; ++j) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bReg, cachePtr + static_cast<uint32_t>(j * recomputeSumLen));
        AscendC::MicroAPI::Add(aReg, aReg, bReg, pregOne);
    }
    StoreAlign(cachePtr + cacheId * recomputeSumLen, aReg, pregOne);
}

__simd_vf__ inline void AddRmsNormSplitARCopyPartialVF(__ubuf__ float* dstPtr, __ubuf__ float* srcPtr)
{
    RegTensor<float> srcReg;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    LoadAlign<float, LoadDist::DIST_BRC_B32>(srcReg, srcPtr);
    StoreAlign(dstPtr, srcReg, pregOne);
}

// （loopCount 由宿主算好传参；arVectorLen 为 AR_VECTOR_LEN，宿主取值传参）
__simd_vf__ inline void AddRmsNormSplitARClearPartialVectorVF(__ubuf__ float* dstPtr, uint16_t loopCount,
                                                              uint32_t maskCount, int64_t arVectorLen)
{
    RegTensor<float> zeroReg;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        pregLoop = UpdateMask<float>(maskCount);
        Duplicate(zeroReg, 0.0f, pregLoop);
        StoreAlign(dstPtr + static_cast<uint32_t>(i * arVectorLen), zeroReg, pregLoop);
    }
}

// srcPtr 按 block 对齐，dstPtr 允许只偏移一个 float
__simd_vf__ inline void AddRmsNormSplitARStorePartialElementVF(__ubuf__ float* dstPtr, __ubuf__ float* srcPtr)
{
    RegTensor<float> srcReg;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    LoadAlign<float, LoadDist::DIST_BRC_B32>(srcReg, srcPtr);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr, srcReg, pregOne);
}

// xFp32 = x1 + x2（vlFp32 为类内 VL_FP32，宿主取值传参）
template <typename T>
__simd_vf__ inline void AddRmsNormSplitARComputeAddVF(__ubuf__ T* x1Ptr, __ubuf__ T* x2Ptr, __ubuf__ float* xFp32Ptr,
                                                      __ubuf__ T* xOutPtr, uint16_t loopCount, uint32_t maskCount,
                                                      uint32_t vlFp32)
{
    RegTensor<float> x1Reg;
    RegTensor<float> x2Reg;
    RegTensor<float> xSumReg;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * vlFp32;
        pregLoop = UpdateMask<float>(maskCount);
        NormCommon::LoadRegForDtypeCallee<T>(x1Ptr, x1Reg, pregLoop, offset);
        NormCommon::LoadRegForDtypeCallee<T>(x2Ptr, x2Reg, pregLoop, offset);
        Add(xSumReg, x1Reg, x2Reg, pregLoop);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32Ptr + offset, xSumReg, pregLoop);
        if constexpr (IsSameType<T, float>::value) {
            NormCommon::StoreRegForDtypeCallee<T>(xOutPtr, xSumReg, pregLoop, offset);
        }
    }
}

// 将本核 rstd 广播后，以 FP32 计算并按 T 写回
template <typename T>
__simd_vf__ inline void AddRmsNormSplitARComputeOutputFromXOutVF(__ubuf__ T* xPtr, __ubuf__ T* gammaPtr,
                                                                 __ubuf__ T* yPtr, __ubuf__ float* rstdPtr,
                                                                 uint16_t loopCount, uint32_t maskCount,
                                                                 uint32_t vlFp32)
{
    RegTensor<float> xSumReg;
    RegTensor<float> gammaReg;
    RegTensor<float> yReg;
    RegTensor<float> rstdReg;
    MaskReg pregLoop;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdPtr);
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * vlFp32;
        pregLoop = UpdateMask<float>(maskCount);
        NormCommon::LoadRegForDtypeCallee<T>(xPtr, xSumReg, pregLoop, offset);
        NormCommon::LoadRegForDtypeCallee<T>(gammaPtr, gammaReg, pregLoop, offset);
        Mul(yReg, xSumReg, rstdReg, pregLoop);
        Mul(yReg, yReg, gammaReg, pregLoop);
        NormCommon::StoreRegForDtypeCallee<T>(yPtr, yReg, pregLoop, offset);
    }
}

template <typename T>
__simd_vf__ inline void AddRmsNormSplitARComputeOutputFromInputsVF(__ubuf__ T* x1Ptr, __ubuf__ T* x2Ptr,
                                                                   __ubuf__ T* gammaPtr, __ubuf__ T* yPtr,
                                                                   __ubuf__ T* xOutPtr, __ubuf__ float* rstdPtr,
                                                                   uint16_t loopCount, uint32_t maskCount,
                                                                   uint32_t vlFp32)
{
    RegTensor<float> x1Reg;
    RegTensor<float> x2Reg;
    RegTensor<float> xSumReg;
    RegTensor<float> gammaReg;
    RegTensor<float> yReg;
    RegTensor<float> rstdReg;
    MaskReg pregLoop;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdPtr);
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * vlFp32;
        pregLoop = UpdateMask<float>(maskCount);
        NormCommon::LoadRegForDtypeCallee<T>(x1Ptr, x1Reg, pregLoop, offset);
        NormCommon::LoadRegForDtypeCallee<T>(x2Ptr, x2Reg, pregLoop, offset);
        Add(xSumReg, x1Reg, x2Reg, pregLoop);
        NormCommon::LoadRegForDtypeCallee<T>(gammaPtr, gammaReg, pregLoop, offset);
        Mul(yReg, xSumReg, rstdReg, pregLoop);
        Mul(yReg, yReg, gammaReg, pregLoop);
        NormCommon::StoreRegForDtypeCallee<T>(yPtr, yReg, pregLoop, offset);
        NormCommon::StoreRegForDtypeCallee<T>(xOutPtr, xSumReg, pregLoop, offset);
    }
}

template <typename T>
__simd_vf__ inline void AddRmsNormTransGammaCastVF(__ubuf__ T* gammaInUb, __ubuf__ float* gammaFp32InUb,
                                                   uint32_t gammaMaskCount)
{
    RegTensor<float> gammaReg;
    MaskReg gammaMask = UpdateMask<float>(gammaMaskCount);
    NormCommon::LoadRegForDtypeCallee<T>(gammaInUb, gammaReg, gammaMask, 0);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(gammaFp32InUb, gammaReg, gammaMask);
}

// 保存 FP32 x1+x2 并计算 rstd（vlFp32 / tileALen 为类内常量与成员，宿主取值传参）
template <typename T>
__simd_vf__ inline void AddRmsNormTransComputeAddRstdVF(__ubuf__ T* x1InUb, __ubuf__ T* x2InUb,
                                                        __ubuf__ float* xAddInUb, __ubuf__ T* xOutInUb,
                                                        __ubuf__ float* rstdTmp, uint16_t aChunks, uint16_t numRows,
                                                        uint32_t maskCount, uint32_t vlFp32, uint64_t tileALen,
                                                        float avgFactor, float epsilon)
{
    RegTensor<float> x1Reg;
    RegTensor<float> x2Reg;
    RegTensor<float> xSumReg;
    RegTensor<float> sqReg;
    RegTensor<float> sumReg;
    RegTensor<float> rstdReg;
    MaskReg pregLoop;
    for (uint16_t a = 0; a < aChunks; ++a) {
        uint32_t aOff = a * vlFp32;
        pregLoop = UpdateMask<float>(maskCount);
        Duplicate(sumReg, float(0.0), pregLoop);
        for (uint16_t r = 0; r < numRows; ++r) {
            uint32_t rowOff = r * tileALen + aOff;
            NormCommon::LoadRegForDtypeCallee<T>(x1InUb, x1Reg, pregLoop, rowOff);
            NormCommon::LoadRegForDtypeCallee<T>(x2InUb, x2Reg, pregLoop, rowOff);
            Add(xSumReg, x1Reg, x2Reg, pregLoop);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(xAddInUb + rowOff, xSumReg, pregLoop);
            NormCommon::StoreRegForDtypeCallee<T>(xOutInUb, xSumReg, pregLoop, rowOff);
            Mul(sqReg, xSumReg, xSumReg, pregLoop);
            Add(sumReg, sumReg, sqReg, pregLoop);
        }
        Muls(sumReg, sumReg, avgFactor, pregLoop);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<true>(sumReg, rstdReg, pregLoop, epsilon);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(rstdTmp + aOff, rstdReg, pregLoop);
    }
}

// 复用 FP32 x1+x2 与 rstd 生成 y
template <typename T>
__simd_vf__ inline void AddRmsNormTransComputeYVF(__ubuf__ float* xAddInUb, __ubuf__ T* yInUb, __ubuf__ float* rstdTmp,
                                                  __ubuf__ float* gammaFp32Tmp, uint16_t aChunks, uint16_t numRows,
                                                  uint32_t outputMaskCount, uint32_t vlFp32, uint64_t tileALen)
{
    RegTensor<float> xSumReg;
    RegTensor<float> gammaReg;
    RegTensor<float> yReg;
    RegTensor<float> rstdReg;
    MaskReg pregLoop;
    for (uint16_t a = 0; a < aChunks; ++a) {
        uint32_t aOff = a * vlFp32;
        pregLoop = UpdateMask<float>(outputMaskCount);
        LoadAlign(rstdReg, rstdTmp + aOff);
        for (uint16_t r = 0; r < numRows; ++r) {
            uint32_t rowOff = r * tileALen + aOff;
            LoadAlign(xSumReg, xAddInUb + rowOff);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(gammaReg, gammaFp32Tmp + r);
            Mul(yReg, xSumReg, rstdReg, pregLoop);
            Mul(yReg, yReg, gammaReg, pregLoop);
            NormCommon::StoreRegForDtypeCallee<T>(yInUb, yReg, pregLoop, rowOff);
        }
    }
}

// xOut = x1 + x2 并保存 FP32（vlFp32 为 VL_FP32，由宿主取值传参）
template <typename T>
__simd_vf__ inline void AddRmsNormXAddVF(__ubuf__ T* x1InUb, __ubuf__ T* x2InUb, __ubuf__ T* xOutInUb,
                                         __ubuf__ float* xFp32Tmp, uint16_t loopCount, uint32_t sreg, uint32_t vlFp32)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> xSum;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * vlFp32;
        pregLoop = UpdateMask<float>(sreg);
        NormCommon::LoadRegForDtypeCallee<T>(x1InUb, x1, pregLoop, offset);
        NormCommon::LoadRegForDtypeCallee<T>(x2InUb, x2, pregLoop, offset);
        Add(xSum, x1, x2, pregLoop);
        NormCommon::StoreRegForDtypeCallee<T>(xOutInUb, xSum, pregLoop, offset);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSum, pregLoop);
    }
}

// y = xFp32 * rstd * gamma（vlFp32 为 VL_FP32，由宿主取值传参）
template <typename T>
__simd_vf__ inline void AddRmsNormYVF(__ubuf__ float* xFp32Tmp, __ubuf__ T* gammaInUb, __ubuf__ T* yInUb,
                                      __ubuf__ float* rstdInUb, uint16_t loopRowsFold, uint16_t loopRowsHasLast,
                                      uint16_t loopCols, uint32_t reduceNum, uint32_t numColAlign, uint32_t vlFp32)
{
    RegTensor<float> x1Reg;
    RegTensor<float> x2Reg;
    RegTensor<float> gammaReg;
    RegTensor<float> rstd1Reg;
    RegTensor<float> rstd2Reg;
    RegTensor<float> mul1Reg;
    RegTensor<float> mul1UnrollReg;
    RegTensor<float> mul2Reg;
    RegTensor<float> mul2UnrollReg;

    for (uint16_t i = 0; i < loopRowsFold; ++i) {
        uint32_t sregCount = reduceNum;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + 2 * i);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd2Reg, rstdInUb + (2 * i + 1));
        for (uint16_t r = 0; r < loopCols; ++r) {
            uint32_t offset1 = (2 * i) * numColAlign + r * vlFp32;
            uint32_t offset2 = (2 * i + 1) * numColAlign + r * vlFp32;
            MaskReg regCurLoop = UpdateMask<float>(sregCount);
            NormCommon::LoadRegForDtypeCallee<float>(xFp32Tmp, x1Reg, regCurLoop, offset1);
            NormCommon::LoadRegForDtypeCallee<float>(xFp32Tmp, x2Reg, regCurLoop, offset2);
            Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
            Mul(mul1UnrollReg, x2Reg, rstd2Reg, regCurLoop);
            NormCommon::LoadRegForDtypeCallee<T>(gammaInUb, gammaReg, regCurLoop, static_cast<uint32_t>(r * vlFp32));
            Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
            Mul(mul2UnrollReg, mul1UnrollReg, gammaReg, regCurLoop);
            NormCommon::StoreRegForDtypeCallee<T>(yInUb, mul2Reg, regCurLoop, offset1);
            NormCommon::StoreRegForDtypeCallee<T>(yInUb, mul2UnrollReg, regCurLoop, offset2);
        }
    }
    for (uint16_t i = 0; i < loopRowsHasLast; ++i) {
        uint32_t sregCount = reduceNum;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + 2 * loopRowsFold);
        for (uint16_t r = 0; r < loopCols; ++r) {
            uint32_t offset = (2 * loopRowsFold) * numColAlign + r * vlFp32;
            MaskReg regCurLoop = UpdateMask<float>(sregCount);
            NormCommon::LoadRegForDtypeCallee<float>(xFp32Tmp, x1Reg, regCurLoop, offset);
            Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
            NormCommon::LoadRegForDtypeCallee<T>(gammaInUb, gammaReg, regCurLoop, static_cast<uint32_t>(r * vlFp32));
            Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
            NormCommon::StoreRegForDtypeCallee<T>(yInUb, mul2Reg, regCurLoop, offset);
        }
    }
}

} // namespace AddRmsNorm

#endif // ADD_RMS_NORM_VF_H_
