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
 * \file fused_add_rms_norm_regbase_compute.h
 * \brief FusedAddRmsNorm regbase compute helpers
 */
#ifndef FUSED_ADD_RMS_NORM_REGBASE_COMPUTE_H
#define FUSED_ADD_RMS_NORM_REGBASE_COMPUTE_H

#include "fused_add_rms_norm_regbase_common.h"

namespace FusedAddRmsNorm {
struct FormerReducePlan {
    uint32_t remainTile;
    uint32_t masterTile;
    uint32_t mergeTile;
    uint32_t meanTile;
    uint16_t remainRepeats;
    uint16_t masterRepeats;
    uint16_t mergeRepeats;
};

__aicore__ inline FormerReducePlan MakeFormerReducePlan(uint32_t count, uint32_t powerSplit)
{
    FormerReducePlan plan;
    plan.remainTile = count - powerSplit;
    plan.masterTile = powerSplit - plan.remainTile;
    plan.mergeTile = powerSplit / (2 * V_LENGTH);
    plan.remainRepeats = plan.remainTile / (2 * V_LENGTH);
    plan.masterRepeats = plan.masterTile / (2 * V_LENGTH);
    plan.mergeRepeats = plan.mergeTile / (2 * V_LENGTH);
    plan.meanTile = plan.mergeRepeats == 0 ? plan.mergeTile : plan.mergeRepeats;
    return plan;
}

__aicore__ inline void MergeWorkReduce(
    __local_mem__ float* workAddr, const FormerReducePlan& plan, MaskReg& pregMerge)
{
    RegTensor<float> mainA, mainB, vMean;
    MaskReg pregLoop;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < plan.mergeRepeats; ++i) {
        pregLoop = UpdateMask<float>(plan.mergeTile);
        DataCopy(mainA, workAddr + (i * 2 + 0) * V_LENGTH);
        DataCopy(mainB, workAddr + (i * 2 + 1) * V_LENGTH);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vMean, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

__aicore__ inline void StoreMean(
    __local_mem__ float* workAddr, __local_mem__ float* dstAddr, uint32_t offset, const FormerReducePlan& plan,
    MaskReg& pregMerge)
{
    RegTensor<float> mainA, vMean;
    MaskReg pregLoop = UpdateMask<float>(plan.meanTile);
    DataCopy(mainA, workAddr + 0);
    ReduceSum(vMean, mainA, pregLoop);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
}

__aicore__ inline void StoreRstd(
    __local_mem__ float* workAddr, __local_mem__ float* rstdAddr, uint32_t offset, const FormerReducePlan& plan,
    float avgFactor, float epsilon, MaskReg& pregMerge)
{
    RegTensor<float> mainA, vMean, vDupReg, rstdReg;
    MaskReg pregLoop = UpdateMask<float>(plan.meanTile);
    DataCopy(mainA, workAddr + 0);
    ReduceSum(vMean, mainA, pregLoop);
    Muls(vMean, vMean, avgFactor, pregMerge);
    Adds(vMean, vMean, epsilon, pregMerge);
    Sqrt(vMean, vMean, pregMerge);
    Duplicate(vDupReg, float(1.0), pregMerge);
    Div(rstdReg, vDupReg, vMean, pregMerge);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + offset, rstdReg, pregMerge);
}

template <typename T>
__aicore__ inline void CollectFormerV2(
    __local_mem__ T* mainAddr, __local_mem__ T* tailAddr, __local_mem__ T* masterAddr,
    __local_mem__ T* mainAddr2, __local_mem__ T* tailAddr2, __local_mem__ T* masterAddr2,
    __local_mem__ float* workAddr, const FormerReducePlan& plan, MaskReg& pregMerge)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vMean;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < plan.remainRepeats; ++i) {
        pregLoop = UpdateMask<float>(plan.remainTile);
        LoadForHandleRemainV2(
            mainAddr, tailAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, tailA, tailB,
            pregLoop, mainAddr2, tailAddr2);
        Add(mainA, mainA, tailA, pregLoop);
        Add(mainB, mainB, tailB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vMean, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
    }
    for (uint16_t i = 0; i < plan.masterRepeats; ++i) {
        pregLoop = UpdateMask<float>(plan.masterTile);
        LoadForHandleMasterV2(
            masterAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, pregLoop, masterAddr2);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vMean, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + plan.remainRepeats + i, vMean, pregMerge);
    }
    MergeWorkReduce(workAddr, plan, pregMerge);
}

template <typename T>
__aicore__ inline void ComputeFormerImplV2(
    LocalTensor<float>& dstLocal, LocalTensor<T>& xLocal1, LocalTensor<T>& xLocal2, LocalTensor<float>& workLocal,
    uint32_t offset, uint32_t count, uint32_t powerSplit)
{
    FormerReducePlan plan = MakeFormerReducePlan(count, powerSplit);
    __local_mem__ T* mainAddr = (__ubuf__ T*)xLocal1.GetPhyAddr();
    __local_mem__ T* tailAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(powerSplit);
    __local_mem__ T* masterAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(plan.remainTile);
    __local_mem__ T* mainAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr();
    __local_mem__ T* tailAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(powerSplit);
    __local_mem__ T* masterAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(plan.remainTile);
    __local_mem__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __local_mem__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        CollectFormerV2(mainAddr, tailAddr, masterAddr, mainAddr2, tailAddr2, masterAddr2, workAddr, plan, pregMerge);
        StoreMean(workAddr, dstAddr, offset, plan, pregMerge);
    }
}

template <typename T>
__aicore__ inline void CollectFormerV1(
    __local_mem__ T* mainAddr, __local_mem__ T* tailAddr, __local_mem__ T* masterAddr,
    __local_mem__ T* mainAddr2, __local_mem__ T* tailAddr2, __local_mem__ T* masterAddr2,
    __local_mem__ float* xFp32MainAddr, __local_mem__ float* xFp32TailAddr, __local_mem__ float* xFp32MasterAddr,
    __local_mem__ float* workAddr, const FormerReducePlan& plan, MaskReg& pregMerge)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vMean;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < plan.remainRepeats; ++i) {
        pregLoop = UpdateMask<float>(plan.remainTile);
        LoadForHandleRemainV1(
            mainAddr, tailAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, tailA, tailB,
            pregLoop, xFp32MainAddr, xFp32TailAddr, mainAddr2, tailAddr2);
        Add(mainA, mainA, tailA, pregLoop);
        Add(mainB, mainB, tailB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vMean, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
    }
    for (uint16_t i = 0; i < plan.masterRepeats; ++i) {
        pregLoop = UpdateMask<float>(plan.masterTile);
        LoadForHandleMasterV1(
            masterAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, pregLoop, xFp32MasterAddr,
            masterAddr2);
        Add(mainA, mainA, mainB, pregLoop);
        ReduceSum(vMean, mainA, pregLoop);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + plan.remainRepeats + i, vMean, pregMerge);
    }
    MergeWorkReduce(workAddr, plan, pregMerge);
}

template <typename T>
__aicore__ inline void ComputeFormerOneRow(
    LocalTensor<T>& xLocal1, LocalTensor<T>& xLocal2, LocalTensor<float>& xFp32, __local_mem__ float* workAddr,
    __local_mem__ float* rstdAddr, const FormerReducePlan& plan, float avgFactor, float epsilon, uint32_t rstdIndex,
    uint32_t count, uint32_t powerSplit, int64_t dataOffset)
{
    __local_mem__ T* mainAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + dataOffset;
    __local_mem__ T* tailAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(powerSplit) + dataOffset;
    __local_mem__ T* masterAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(plan.remainTile) + dataOffset;
    __local_mem__ T* mainAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + dataOffset;
    __local_mem__ T* tailAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(powerSplit) + dataOffset;
    __local_mem__ T* masterAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(plan.remainTile) + dataOffset;
    __local_mem__ float* xFp32MainAddr = (__ubuf__ float*)xFp32.GetPhyAddr() + dataOffset;
    __local_mem__ float* xFp32TailAddr = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(powerSplit) + dataOffset;
    __local_mem__ float* xFp32MasterAddr = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(plan.remainTile) + dataOffset;
    __VEC_SCOPE__
    {
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        CollectFormerV1(
            mainAddr, tailAddr, masterAddr, mainAddr2, tailAddr2, masterAddr2, xFp32MainAddr, xFp32TailAddr,
            xFp32MasterAddr, workAddr, plan, pregMerge);
        StoreRstd(workAddr, rstdAddr, rstdIndex, plan, avgFactor, epsilon, pregMerge);
    }
}

template <typename T>
__aicore__ inline void ComputeFormerImplV1MultiN(
    LocalTensor<T>& xLocal1, LocalTensor<T>& xLocal2, LocalTensor<float>& xFp32, LocalTensor<float>& workLocal,
    LocalTensor<float>& rstdLocal, float avgFactor, float epsilon, uint32_t offset, uint32_t count, uint32_t powerSplit,
    uint32_t curRows)
{
    FormerReducePlan plan = MakeFormerReducePlan(count, powerSplit);
    uint32_t pairRows = curRows / 2;
    int64_t unrollOffset = pairRows * count;
    __local_mem__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __local_mem__ float* workAddr1 = (__ubuf__ float*)workLocal.GetPhyAddr() + ONCE_VECTOR_SIZE * sizeof(float);
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr1 = (__ubuf__ float*)rstdLocal.GetPhyAddr() + pairRows;
    for (uint16_t row = 0; row < static_cast<uint16_t>(pairRows); row++) {
        ComputeFormerOneRow<T>(
            xLocal1, xLocal2, xFp32, workAddr, rstdAddr, plan, avgFactor, epsilon, offset + row, count, powerSplit,
            row * count);
        ComputeFormerOneRow<T>(
            xLocal1, xLocal2, xFp32, workAddr1, rstdAddr1, plan, avgFactor, epsilon, offset + row, count, powerSplit,
            unrollOffset + row * count);
    }
    if ((curRows - pairRows * 2) != 0) {
        int64_t tailDataOffset = unrollOffset + pairRows * count;
        ComputeFormerOneRow<T>(
            xLocal1, xLocal2, xFp32, workAddr1, rstdAddr1, plan, avgFactor, epsilon, offset + pairRows, count,
            powerSplit,
            tailDataOffset);
    }
}

template <typename T>
__aicore__ inline void ComputeLatterYB16(
    __local_mem__ float* xAddr1, __local_mem__ float* xAddr2, __local_mem__ T* gammaAddr1,
    __local_mem__ T* gammaAddr2, __local_mem__ T* yAddr1, __local_mem__ T* yAddr2,
    __local_mem__ T* xOutAddr1, __local_mem__ T* xOutAddr2, RegTensor<float>& rstdReg, uint32_t sreg,
    uint16_t repeatTimes)
{
    RegTensor<T> yB16Reg1, yB16Reg2, gammaReg1, gammaReg2, xout16Reg1, xout16Reg2;
    RegTensor<float> xB32Reg1, xB32Reg2, dst1Reg, gammaFp32Reg1, yReg1, dst2Reg, gammaFp32Reg2, yReg2;
    MaskReg maskReg;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        maskReg = UpdateMask<float>(sreg);
        DataCopy(xB32Reg1, xAddr1 + i * V_LENGTH);
        DataCopy(xB32Reg2, xAddr2 + i * V_LENGTH);
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(gammaReg1, gammaAddr1 + i * V_LENGTH);
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(gammaReg2, gammaAddr2 + i * V_LENGTH);
        Cast<float, T, castTraitB162B32>(gammaFp32Reg1, gammaReg1, maskReg);
        Cast<float, T, castTraitB162B32>(gammaFp32Reg2, gammaReg2, maskReg);
        Mul(dst1Reg, xB32Reg1, rstdReg, maskReg);
        Mul(dst2Reg, xB32Reg2, rstdReg, maskReg);
        Mul(yReg1, dst1Reg, gammaFp32Reg1, maskReg);
        Mul(yReg2, dst2Reg, gammaFp32Reg2, maskReg);
        Cast<T, float, castTraitB322B16>(yB16Reg1, yReg1, maskReg);
        Cast<T, float, castTraitB322B16>(yB16Reg2, yReg2, maskReg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(yAddr1 + i * V_LENGTH, yB16Reg1, maskReg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(yAddr2 + i * V_LENGTH, yB16Reg2, maskReg);
        Cast<T, float, castTraitB322B16>(xout16Reg1, xB32Reg1, maskReg);
        Cast<T, float, castTraitB322B16>(xout16Reg2, xB32Reg2, maskReg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(xOutAddr1 + i * V_LENGTH, xout16Reg1, maskReg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(xOutAddr2 + i * V_LENGTH, xout16Reg2, maskReg);
    }
}

__aicore__ inline void ComputeLatterYFp32(
    __local_mem__ float* xAddr1, __local_mem__ float* xAddr2, __local_mem__ float* gammaAddr1,
    __local_mem__ float* gammaAddr2, __local_mem__ float* yAddr1, __local_mem__ float* yAddr2,
    __local_mem__ float* xOutAddr1, __local_mem__ float* xOutAddr2, RegTensor<float>& rstdReg, uint32_t sreg,
    uint16_t repeatTimes)
{
    RegTensor<float> xReg1, gammaReg1, yReg1, vRegTmp1;
    RegTensor<float> xReg2, gammaReg2, yReg2, vRegTmp2;
    MaskReg maskReg;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        maskReg = UpdateMask<float>(sreg);
        DataCopy(xReg1, xAddr1 + i * V_LENGTH);
        DataCopy(xReg2, xAddr2 + i * V_LENGTH);
        DataCopy(gammaReg1, gammaAddr1 + i * V_LENGTH);
        DataCopy(gammaReg2, gammaAddr2 + i * V_LENGTH);
        Mul(vRegTmp1, xReg1, rstdReg, maskReg);
        Mul(vRegTmp2, xReg2, rstdReg, maskReg);
        Mul(yReg1, vRegTmp1, gammaReg1, maskReg);
        Mul(yReg2, vRegTmp2, gammaReg2, maskReg);
        DataCopy(yAddr1 + i * V_LENGTH, yReg1, maskReg);
        DataCopy(yAddr2 + i * V_LENGTH, yReg2, maskReg);
        DataCopy(xOutAddr1 + i * V_LENGTH, xReg1, maskReg);
        DataCopy(xOutAddr2 + i * V_LENGTH, xReg2, maskReg);
    }
}

template <typename T>
__aicore__ inline void ComputeLatterY(
    LocalTensor<float>& xFp32, LocalTensor<T>& gammaLocal, LocalTensor<T>& yLocal, LocalTensor<float>& rstdLocal,
    uint32_t offset, uint32_t count, LocalTensor<T> xOutLocal)
{
    uint32_t calCount = count / 2;
    uint32_t sreg = (uint32_t)calCount;
    uint16_t repeatTimes = CeilDivision(calCount, V_LENGTH);
    __local_mem__ float* xAddr1 = (__ubuf__ float*)xFp32.GetPhyAddr();
    __local_mem__ float* xAddr2 = (__ubuf__ float*)xFp32.GetPhyAddr() + calCount;
    __local_mem__ T* gammaAddr1 = (__ubuf__ T*)gammaLocal.GetPhyAddr();
    __local_mem__ T* gammaAddr2 = (__ubuf__ T*)gammaLocal.GetPhyAddr() + calCount;
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T* yAddr1 = (__ubuf__ T*)yLocal.GetPhyAddr();
    __local_mem__ T* yAddr2 = (__ubuf__ T*)yLocal.GetPhyAddr() + calCount;
    __local_mem__ T* xOutAddr1 = (__ubuf__ T*)xOutLocal.GetPhyAddr();
    __local_mem__ T* xOutAddr2 = (__ubuf__ T*)xOutLocal.GetPhyAddr() + calCount;
    __VEC_SCOPE__
    {
        RegTensor<float> rstdReg;
        DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + offset);
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            ComputeLatterYB16(
                xAddr1, xAddr2, gammaAddr1, gammaAddr2, yAddr1, yAddr2, xOutAddr1, xOutAddr2, rstdReg, sreg,
                repeatTimes);
        } else if constexpr (IsSameType<T, float>::value) {
            ComputeLatterYFp32(
                xAddr1, xAddr2, gammaAddr1, gammaAddr2, yAddr1, yAddr2, xOutAddr1, xOutAddr2, rstdReg, sreg,
                repeatTimes);
        }
    }
}
}
#endif  // FUSED_ADD_RMS_NORM_REGBASE_COMPUTE_H
