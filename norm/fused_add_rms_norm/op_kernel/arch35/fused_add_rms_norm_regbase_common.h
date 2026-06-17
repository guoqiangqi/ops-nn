/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_add_rms_norm_regbase_common.h
 * \brief FusedAddRmsNorm regbase common
 */
#ifndef FUSED_ADD_RMS_NORM_REGBASE_COMMON_H
#define FUSED_ADD_RMS_NORM_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"
#include "../../rms_norm/rms_norm_base.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"
#include "../../norm_common/reduce_common_regbase.h"
namespace FusedAddRmsNorm {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using AscendC::MicroAPI::Add;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;
using NormCommon::V_LENGTH;
using RmsNorm::castTraitB162B32;
using RmsNorm::castTraitB322B16;
using RmsNorm::CeilDiv;
using RmsNorm::DOUBLE_BUFFER_NUM;
using RmsNorm::is_same;
using RmsNorm::ONCE_VECTOR_SIZE;

#define FUSED_ADD_RMS_NORM_REGBASE_INIT_COMMON(TILING_PTR, X1_PTR, X2_PTR, GAMMA_PTR, Y_PTR, RSTD_PTR, X_PTR) \
    do { \
        ASSERT(GetBlockNum() != 0 && "Block dim can not be zero!"); \
        this->numRow = (TILING_PTR)->numRow; \
        this->numCol = (TILING_PTR)->numCol; \
        this->blockFactor = (TILING_PTR)->blockFactor; \
        this->ubFactor = (TILING_PTR)->ubFactor; \
        this->ubLoop = (TILING_PTR)->ubLoop; \
        this->rowFactor = (TILING_PTR)->rowFactor; \
        this->epsilon = (TILING_PTR)->epsilon; \
        this->colBufferLength = (TILING_PTR)->colBuferLength; \
        this->avgFactor = (TILING_PTR)->avgFactor; \
        this->rowWork = (GetBlockIdx() < GetBlockNum() - 1) ? \
            this->blockFactor : \
            this->numRow - (GetBlockNum() - 1) * this->blockFactor; \
        this->xGm1.SetGlobalBuffer((__gm__ T*)(X1_PTR) + GetBlockIdx() * this->blockFactor * this->numCol, \
            this->rowWork * this->numCol); \
        this->xGm2.SetGlobalBuffer((__gm__ T*)(X2_PTR) + GetBlockIdx() * this->blockFactor * this->numCol, \
            this->rowWork * this->numCol); \
        this->gammaGm.SetGlobalBuffer((__gm__ T*)(GAMMA_PTR), this->numCol); \
        this->yGm.SetGlobalBuffer((__gm__ T*)(Y_PTR) + GetBlockIdx() * this->blockFactor * this->numCol, \
            this->rowWork * this->numCol); \
        this->rstdGm.SetGlobalBuffer((__gm__ float*)(RSTD_PTR) + GetBlockIdx() * this->blockFactor, \
            this->blockFactor); \
        this->xOutGm.SetGlobalBuffer((__gm__ T*)(X_PTR) + GetBlockIdx() * this->blockFactor * this->numCol, \
            this->rowWork * this->numCol); \
    } while (0)

template <typename T>
__aicore__ inline void LoadRegAsFloat(RegTensor<float>& dst, __local_mem__ T* src, MaskReg& maskReg)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> srcReg;
        DataCopy<half, LoadDist::DIST_UNPACK_B16>(srcReg, src);
        Cast<float, half, castTraitB162B32>(dst, srcReg, maskReg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> srcReg;
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(srcReg, src);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, srcReg, maskReg);
    } else {
        DataCopy(dst, src);
    }
}

template <typename T>
__aicore__ inline void StoreRegFromFloat(__local_mem__ T* dst, RegTensor<float>& src, MaskReg& maskReg)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy(dst, src, maskReg);
    } else {
        RegTensor<T> dstReg;
        Cast<T, float, castTraitB322B16>(dstReg, src, maskReg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dst, dstReg, maskReg);
    }
}

__aicore__ inline void AddMasterRegs(
    RegTensor<float>& mainA, RegTensor<float>& mainB, RegTensor<float>& mainA2, RegTensor<float>& mainB2,
    MaskReg& maskReg)
{
    Add(mainA, mainA, mainA2, maskReg);
    Add(mainB, mainB, mainB2, maskReg);
}

__aicore__ inline void SquareMasterRegs(
    RegTensor<float>& mainA, RegTensor<float>& mainB, MaskReg& maskReg)
{
    Mul(mainA, mainA, mainA, maskReg);
    Mul(mainB, mainB, mainB, maskReg);
}

__aicore__ inline void AddRemainRegs(
    RegTensor<float>& mainA, RegTensor<float>& mainB, RegTensor<float>& tailA, RegTensor<float>& tailB,
    RegTensor<float>& mainA2, RegTensor<float>& mainB2, RegTensor<float>& tailA2, RegTensor<float>& tailB2,
    MaskReg& maskReg)
{
    AddMasterRegs(mainA, mainB, mainA2, mainB2, maskReg);
    Add(tailA, tailA, tailA2, maskReg);
    Add(tailB, tailB, tailB2, maskReg);
}

__aicore__ inline void SquareRemainRegs(
    RegTensor<float>& mainA, RegTensor<float>& mainB, RegTensor<float>& tailA, RegTensor<float>& tailB,
    MaskReg& maskReg)
{
    SquareMasterRegs(mainA, mainB, maskReg);
    Mul(tailA, tailA, tailA, maskReg);
    Mul(tailB, tailB, tailB, maskReg);
}

template <typename T>
__aicore__ inline void LoadRemainRegs(
    __local_mem__ T* mainAddr, __local_mem__ T* tailAddr, uint16_t offset1, uint16_t offset2,
    RegTensor<float>& mainA, RegTensor<float>& mainB, RegTensor<float>& tailA, RegTensor<float>& tailB,
    MaskReg& maskReg)
{
    LoadRegAsFloat<T>(mainA, mainAddr + offset1, maskReg);
    LoadRegAsFloat<T>(mainB, mainAddr + offset2, maskReg);
    LoadRegAsFloat<T>(tailA, tailAddr + offset1, maskReg);
    LoadRegAsFloat<T>(tailB, tailAddr + offset2, maskReg);
}

template <typename T>
__aicore__ inline void LoadMasterRegs(
    __local_mem__ T* masterAddr, uint16_t offset1, uint16_t offset2, RegTensor<float>& mainA,
    RegTensor<float>& mainB, MaskReg& maskReg)
{
    LoadRegAsFloat<T>(mainA, masterAddr + offset1, maskReg);
    LoadRegAsFloat<T>(mainB, masterAddr + offset2, maskReg);
}

__aicore__ inline void StoreRemainFp32(
    __local_mem__ float* mainAddr, __local_mem__ float* tailAddr, uint16_t offset1, uint16_t offset2,
    RegTensor<float>& mainA, RegTensor<float>& mainB, RegTensor<float>& tailA, RegTensor<float>& tailB,
    MaskReg& maskReg)
{
    DataCopy(mainAddr + offset1, mainA, maskReg);
    DataCopy(mainAddr + offset2, mainB, maskReg);
    DataCopy(tailAddr + offset1, tailA, maskReg);
    DataCopy(tailAddr + offset2, tailB, maskReg);
}

__aicore__ inline void StoreMasterFp32(
    __local_mem__ float* masterAddr, uint16_t offset1, uint16_t offset2, RegTensor<float>& mainA,
    RegTensor<float>& mainB, MaskReg& maskReg)
{
    DataCopy(masterAddr + offset1, mainA, maskReg);
    DataCopy(masterAddr + offset2, mainB, maskReg);
}

template <typename T>
__aicore__ inline void AdvanceYAddresses(
    __local_mem__ float*& xAddr1, __local_mem__ float*& xAddr2, __local_mem__ T*& yAddr1, __local_mem__ T*& yAddr2,
    __local_mem__ T*& xOutAddr1, __local_mem__ T*& xOutAddr2, uint32_t count)
{
    xAddr1 += count;
    xAddr2 += count;
    yAddr1 += count;
    yAddr2 += count;
    xOutAddr1 += count;
    xOutAddr2 += count;
}

template <typename T>
__aicore__ inline void ComputeYMultiNRow(
    __local_mem__ float* xAddr1, __local_mem__ float* xAddr2, __local_mem__ T* gammaAddr1,
    __local_mem__ T* gammaAddr2, __local_mem__ T* yAddr1, __local_mem__ T* yAddr2, __local_mem__ T* xOutAddr1,
    __local_mem__ T* xOutAddr2, RegTensor<float>& rstdReg, uint32_t sreg, uint16_t repeatTimes)
{
    RegTensor<float> xReg1, xReg2, gammaReg1, gammaReg2, yReg1, yReg2;
    RegTensor<float> dst1Reg, dst2Reg;
    MaskReg maskReg;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        maskReg = UpdateMask<float>(sreg);
        DataCopy(xReg1, xAddr1 + i * V_LENGTH);
        DataCopy(xReg2, xAddr2 + i * V_LENGTH);
        LoadRegAsFloat<T>(gammaReg1, gammaAddr1 + i * V_LENGTH, maskReg);
        LoadRegAsFloat<T>(gammaReg2, gammaAddr2 + i * V_LENGTH, maskReg);
        Mul(dst1Reg, xReg1, rstdReg, maskReg);
        Mul(dst2Reg, xReg2, rstdReg, maskReg);
        Mul(yReg1, dst1Reg, gammaReg1, maskReg);
        Mul(yReg2, dst2Reg, gammaReg2, maskReg);
        StoreRegFromFloat<T>(yAddr1 + i * V_LENGTH, yReg1, maskReg);
        StoreRegFromFloat<T>(yAddr2 + i * V_LENGTH, yReg2, maskReg);
        StoreRegFromFloat<T>(xOutAddr1 + i * V_LENGTH, xReg1, maskReg);
        StoreRegFromFloat<T>(xOutAddr2 + i * V_LENGTH, xReg2, maskReg);
    }
}

template <typename T>
__aicore__ inline void ComputeYMultiN(
    LocalTensor<float>& xLocal, LocalTensor<T>& gammaLocal, LocalTensor<T>& yLocal, LocalTensor<float>& rstdLocal,
    uint32_t offset, uint32_t count, LocalTensor<T>& xOutLocal, uint32_t curRows)
{
    uint32_t calCount = count / 2;
    uint16_t repeatTimes = CeilDivision(calCount, V_LENGTH);
    __local_mem__ float* xAddr1 = (__ubuf__ float*)xLocal.GetPhyAddr();
    __local_mem__ float* xAddr2 = (__ubuf__ float*)xLocal.GetPhyAddr() + calCount;
    __local_mem__ T* gammaAddr1 = (__ubuf__ T*)gammaLocal.GetPhyAddr();
    __local_mem__ T* gammaAddr2 = (__ubuf__ T*)gammaLocal.GetPhyAddr() + calCount;
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T* yAddr1 = (__ubuf__ T*)yLocal.GetPhyAddr();
    __local_mem__ T* yAddr2 = (__ubuf__ T*)yLocal.GetPhyAddr() + calCount;
    __local_mem__ T* xoutAddr1 = (__ubuf__ T*)xOutLocal.GetPhyAddr();
    __local_mem__ T* xoutAddr2 = (__ubuf__ T*)xOutLocal.GetPhyAddr() + calCount;
    __VEC_SCOPE__
    {
        for (uint16_t row = 0; row < static_cast<uint16_t>(curRows); row++) {
            RegTensor<float> rstdReg;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + offset);
            ComputeYMultiNRow<T>(
                xAddr1, xAddr2, gammaAddr1, gammaAddr2, yAddr1, yAddr2, xoutAddr1, xoutAddr2, rstdReg,
                static_cast<uint32_t>(calCount), repeatTimes);
            offset++;
            AdvanceYAddresses(xAddr1, xAddr2, yAddr1, yAddr2, xoutAddr1, xoutAddr2, count);
        }
    }
}

template <typename T>
__aicore__ inline void LoadForHandleRemainV1(
    __local_mem__ T* mainAddr, __local_mem__ T* tailAddr, uint16_t offset1, uint16_t offset2, RegTensor<float>& mainA,
    RegTensor<float>& mainB, RegTensor<float>& tailA, RegTensor<float>& tailB, MaskReg& pregLoop,
    __local_mem__ float* xFp32MainAddr, __local_mem__ float* xFp32TailAddr, __local_mem__ T* mainAddr2,
    __local_mem__ T* tailAddr2)
{
    RegTensor<float> mainA2, mainB2, tailA2, tailB2;
    LoadRemainRegs<T>(mainAddr, tailAddr, offset1, offset2, mainA, mainB, tailA, tailB, pregLoop);
    LoadRemainRegs<T>(mainAddr2, tailAddr2, offset1, offset2, mainA2, mainB2, tailA2, tailB2, pregLoop);
    AddRemainRegs(mainA, mainB, tailA, tailB, mainA2, mainB2, tailA2, tailB2, pregLoop);
    StoreRemainFp32(xFp32MainAddr, xFp32TailAddr, offset1, offset2, mainA, mainB, tailA, tailB, pregLoop);
    SquareRemainRegs(mainA, mainB, tailA, tailB, pregLoop);
}

template <typename T>
__aicore__ inline void LoadForHandleMasterV1(
    __local_mem__ T* masterAddr, uint16_t offset1, uint16_t offset2, RegTensor<float>& mainA, RegTensor<float>& mainB,
    MaskReg& pregLoop, __local_mem__ float* xFp32MasterAddr, __local_mem__ T* masterAddr2)
{
    RegTensor<float> mainA2, mainB2;
    LoadMasterRegs<T>(masterAddr, offset1, offset2, mainA, mainB, pregLoop);
    LoadMasterRegs<T>(masterAddr2, offset1, offset2, mainA2, mainB2, pregLoop);
    AddMasterRegs(mainA, mainB, mainA2, mainB2, pregLoop);
    StoreMasterFp32(xFp32MasterAddr, offset1, offset2, mainA, mainB, pregLoop);
    SquareMasterRegs(mainA, mainB, pregLoop);
}

template <typename T>
__aicore__ inline void LoadForHandleRemainV2(
    __local_mem__ T* mainAddr, __local_mem__ T* tailAddr, uint16_t offset1, uint16_t offset2, RegTensor<float>& mainA,
    RegTensor<float>& mainB, RegTensor<float>& tailA, RegTensor<float>& tailB, MaskReg& pregLoop,
    __local_mem__ T* mainAddr2, __local_mem__ T* tailAddr2)
{
    RegTensor<float> mainA2, mainB2, tailA2, tailB2;
    LoadRemainRegs<T>(mainAddr, tailAddr, offset1, offset2, mainA, mainB, tailA, tailB, pregLoop);
    LoadRemainRegs<T>(mainAddr2, tailAddr2, offset1, offset2, mainA2, mainB2, tailA2, tailB2, pregLoop);
    AddRemainRegs(mainA, mainB, tailA, tailB, mainA2, mainB2, tailA2, tailB2, pregLoop);
    SquareRemainRegs(mainA, mainB, tailA, tailB, pregLoop);
}

template <typename T>
__aicore__ inline void LoadForHandleMasterV2(
    __local_mem__ T* masterAddr, uint16_t offset1, uint16_t offset2, RegTensor<float>& mainA, RegTensor<float>& mainB,
    MaskReg& pregLoop, __local_mem__ T* masterAddr2)
{
    RegTensor<float> mainA2, mainB2;
    LoadMasterRegs<T>(masterAddr, offset1, offset2, mainA, mainB, pregLoop);
    LoadMasterRegs<T>(masterAddr2, offset1, offset2, mainA2, mainB2, pregLoop);
    AddMasterRegs(mainA, mainB, mainA2, mainB2, pregLoop);
    SquareMasterRegs(mainA, mainB, pregLoop);
}

template <typename T>
__aicore__ inline void ComputeFormerImplV2(
    LocalTensor<float>& dstLocal, LocalTensor<T>& xLocal1, LocalTensor<T>& xLocal2, LocalTensor<float>& workLocal,
    uint32_t offset, uint32_t count, uint32_t powerSplit)
{
    uint32_t remainTile = count - powerSplit;
    uint32_t remainSreg = remainTile;
    uint16_t remainRepeats = remainTile / (2 * V_LENGTH);

    uint32_t masterTile = powerSplit - remainTile;
    uint32_t masterSreg = masterTile;
    uint16_t masterRepeats = masterTile / (2 * V_LENGTH);

    uint32_t mergeTile = powerSplit / (2 * V_LENGTH);
    uint32_t mergeSreg = mergeTile;
    uint16_t mergeRepeats = mergeTile / (2 * V_LENGTH);

    uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;
    uint32_t meanSreg = meanTile;

    __local_mem__ T* mainAddr = (__ubuf__ T*)xLocal1.GetPhyAddr();
    __local_mem__ T* tailAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(powerSplit);
    __local_mem__ T* masterAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(remainTile);
    __local_mem__ T* mainAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr();
    __local_mem__ T* tailAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(powerSplit);
    __local_mem__ T* masterAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(remainTile);

    __local_mem__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __local_mem__ float* dstAddr = (__ubuf__ float*)dstLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        RegTensor<float> mainA, mainB, tailA, tailB, vMean, vDupReg, rstdReg;
        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregLoop = UpdateMask<float>(remainSreg);
            LoadForHandleRemainV2(
                mainAddr, tailAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, tailA, tailB,
                pregLoop, mainAddr2, tailAddr2);
            Add(mainA, mainA, tailA, pregLoop);
            Add(mainB, mainB, tailB, pregLoop);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vMean, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
        }
        for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
            pregLoop = UpdateMask<float>(masterSreg);
            LoadForHandleMasterV2(
                masterAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, pregLoop, masterAddr2);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vMean, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vMean, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregLoop = UpdateMask<float>(mergeSreg);
            DataCopy(mainA, workAddr + (i * 2 + 0) * V_LENGTH);
            DataCopy(mainB, workAddr + (i * 2 + 1) * V_LENGTH);
            Add(mainA, mainA, mainB, pregLoop);
            ReduceSum(vMean, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        {
            pregLoop = UpdateMask<float>(meanSreg);
            DataCopy(mainA, workAddr + 0);
            ReduceSum(vMean, mainA, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
        }
    }
}

template <typename T>
__aicore__ inline void ComputeFormerImplV1MultiN(
    LocalTensor<T>& xLocal1, LocalTensor<T>& xLocal2, LocalTensor<float>& xFp32, LocalTensor<float>& workLocal,
    LocalTensor<float>& rstdLocal, float avgFactor, float epsilon, uint32_t offset, uint32_t count, uint32_t powerSplit,
    uint32_t curRows)
{
    uint32_t remainTile = count - powerSplit;
    uint16_t remainRepeats = remainTile / (2 * V_LENGTH);

    uint32_t masterTile = powerSplit - remainTile;
    uint16_t masterRepeats = masterTile / (2 * V_LENGTH);

    uint32_t mergeTile = powerSplit / (2 * V_LENGTH);
    uint16_t mergeRepeats = mergeTile / (2 * V_LENGTH);

    uint32_t meanTile = mergeRepeats == 0 ? mergeTile : mergeRepeats;

    __local_mem__ T* mainAddr = (__ubuf__ T*)xLocal1.GetPhyAddr();
    __local_mem__ T* tailAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(powerSplit);
    __local_mem__ T* masterAddr = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(remainTile);
    __local_mem__ T* mainAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr();
    __local_mem__ T* tailAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(powerSplit);
    __local_mem__ T* masterAddr2 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(remainTile);
    __local_mem__ float *xFp32MainAddr, *xFp32TailAddr, *xFp32MasterAddr;

    xFp32MainAddr = (__ubuf__ float*)xFp32.GetPhyAddr();
    xFp32TailAddr = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(powerSplit);
    xFp32MasterAddr = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(remainTile);

    __local_mem__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();

    uint32_t curRowsAlign = CeilDiv((int32_t)curRows, 2);
    int64_t unrollOffset = (curRows / 2) * count;
    bool isWithTail = curRowsAlign - (curRows / 2);
    uint32_t tailOffset = offset + curRows / 2;

    __local_mem__ T* mainAddr3 = (__ubuf__ T*)xLocal1.GetPhyAddr() + unrollOffset;
    __local_mem__ T* tailAddr3 = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(powerSplit) + unrollOffset;
    __local_mem__ T* masterAddr3 = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(remainTile) + unrollOffset;
    __local_mem__ T* mainAddr4 = (__ubuf__ T*)xLocal2.GetPhyAddr() + unrollOffset;
    __local_mem__ T* tailAddr4 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(powerSplit) + unrollOffset;
    __local_mem__ T* masterAddr4 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(remainTile) + unrollOffset;
    __local_mem__ float *xFp32MainAddr3, *xFp32TailAddr3, *xFp32MasterAddr3;

    xFp32MainAddr3 = (__ubuf__ float*)xFp32.GetPhyAddr() + unrollOffset;
    xFp32TailAddr3 = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(powerSplit) + unrollOffset;
    xFp32MasterAddr3 = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(remainTile) + unrollOffset;

    __local_mem__ float* workAddr1 = (__ubuf__ float*)workLocal.GetPhyAddr() + ONCE_VECTOR_SIZE * sizeof(float);
    __local_mem__ float* rstdAddr1 = (__ubuf__ float*)rstdLocal.GetPhyAddr() + curRows / 2;

    __VEC_SCOPE__
    {
        for (uint16_t row = 0; row < static_cast<uint16_t>(curRows / 2); row++) {
            uint32_t remainSreg = remainTile;
            uint32_t masterSreg = masterTile;
            uint32_t mergeSreg = mergeTile;
            uint32_t meanSreg = meanTile;
            RegTensor<float> mainA, mainB, tailA, tailB, vMean, vDupReg, rstdReg;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop;

            uint32_t remainSreg1 = remainTile;
            uint32_t masterSreg1 = masterTile;
            uint32_t mergeSreg1 = mergeTile;
            uint32_t meanSreg1 = meanTile;
            RegTensor<float> mainA3, mainB3, tailA3, tailB3, vMean3, vDupReg3, rstdReg3;
            MaskReg pregMain1 = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge1 = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop1;

            for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
                pregLoop = UpdateMask<float>(remainSreg);
                LoadForHandleRemainV1(
                    mainAddr, tailAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, tailA, tailB,
                    pregLoop, xFp32MainAddr, xFp32TailAddr, mainAddr2, tailAddr2);
                Add(mainA, mainA, tailA, pregLoop);
                Add(mainB, mainB, tailB, pregLoop);
                Add(mainA, mainA, mainB, pregLoop);
                ReduceSum(vMean, mainA, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
            }
            for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
                pregLoop = UpdateMask<float>(masterSreg);
                LoadForHandleMasterV1(
                    masterAddr, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA, mainB, pregLoop, xFp32MasterAddr,
                    masterAddr2);
                Add(mainA, mainA, mainB, pregLoop);
                ReduceSum(vMean, mainA, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vMean, pregMerge);
            }
            // unroll part
            for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
                pregLoop1 = UpdateMask<float>(remainSreg1);
                LoadForHandleRemainV1(
                    mainAddr3, tailAddr3, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA3, mainB3, tailA3,
                    tailB3, pregLoop1, xFp32MainAddr3, xFp32TailAddr3, mainAddr4, tailAddr4);
                Add(mainA3, mainA3, tailA3, pregLoop1);
                Add(mainB3, mainB3, tailB3, pregLoop1);
                Add(mainA3, mainA3, mainB3, pregLoop1);
                ReduceSum(vMean3, mainA3, pregLoop1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean3, pregMerge1);
            }
            for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
                pregLoop1 = UpdateMask<float>(masterSreg1);
                LoadForHandleMasterV1(
                    masterAddr3, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA3, mainB3, pregLoop1,
                    xFp32MasterAddr3, masterAddr4);
                Add(mainA3, mainA3, mainB3, pregLoop1);
                ReduceSum(vMean3, mainA3, pregLoop1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + remainRepeats + i, vMean3, pregMerge1);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
                pregLoop = UpdateMask<float>(mergeSreg);
                DataCopy(mainA, workAddr + (i * 2 + 0) * V_LENGTH);
                DataCopy(mainB, workAddr + (i * 2 + 1) * V_LENGTH);
                Add(mainA, mainA, mainB, pregLoop);
                ReduceSum(vMean, mainA, pregLoop);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
            }
            // unroll part
            for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
                pregLoop1 = UpdateMask<float>(mergeSreg1);
                DataCopy(mainA3, workAddr1 + (i * 2 + 0) * V_LENGTH);
                DataCopy(mainB3, workAddr1 + (i * 2 + 1) * V_LENGTH);
                Add(mainA3, mainA3, mainB3, pregLoop1);
                ReduceSum(vMean3, mainA3, pregLoop1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean3, pregMerge1);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            {
                pregLoop = UpdateMask<float>(meanSreg);
                DataCopy(mainA, workAddr + 0);
                ReduceSum(vMean, mainA, pregLoop);
                Muls(vMean, vMean, avgFactor, pregMerge);
                Adds(vMean, vMean, epsilon, pregMerge);
                Sqrt(vMean, vMean, pregMerge);
                Duplicate(vDupReg, float(1.0), pregMerge);
                Div(rstdReg, vDupReg, vMean, pregMerge);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + offset, rstdReg, pregMerge);
            }
            // unroll part
            {
                pregLoop1 = UpdateMask<float>(meanSreg1);
                DataCopy(mainA3, workAddr1 + 0);
                ReduceSum(vMean3, mainA3, pregLoop1);
                Muls(vMean3, vMean3, avgFactor, pregMerge1);
                Adds(vMean3, vMean3, epsilon, pregMerge1);
                Sqrt(vMean3, vMean3, pregMerge1);
                Duplicate(vDupReg3, float(1.0), pregMerge1);
                Div(rstdReg3, vDupReg3, vMean3, pregMerge1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr1 + offset, rstdReg3, pregMerge1);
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
    uint32_t tailDataOffset = unrollOffset + (curRows / 2) * count;
    __local_mem__ T* mainAddr5 = (__ubuf__ T*)xLocal1.GetPhyAddr() + tailDataOffset;
    __local_mem__ T* tailAddr5 = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(powerSplit) + tailDataOffset;
    __local_mem__ T* masterAddr5 = (__ubuf__ T*)xLocal1.GetPhyAddr() + int64_t(remainTile) + tailDataOffset;
    __local_mem__ T* mainAddr6 = (__ubuf__ T*)xLocal2.GetPhyAddr() + tailDataOffset;
    __local_mem__ T* tailAddr6 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(powerSplit) + tailDataOffset;
    __local_mem__ T* masterAddr6 = (__ubuf__ T*)xLocal2.GetPhyAddr() + int64_t(remainTile) + tailDataOffset;
    __local_mem__ float *xFp32MainAddr5, *xFp32TailAddr5, *xFp32MasterAddr5;

    xFp32MainAddr5 = (__ubuf__ float*)xFp32.GetPhyAddr() + tailDataOffset;
    xFp32TailAddr5 = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(powerSplit) + tailDataOffset;
    xFp32MasterAddr5 = (__ubuf__ float*)xFp32.GetPhyAddr() + int64_t(remainTile) + tailDataOffset;

    if (isWithTail) {
        __VEC_SCOPE__
        {
            uint32_t remainSreg1 = remainTile;
            uint32_t masterSreg1 = masterTile;
            uint32_t mergeSreg1 = mergeTile;
            uint32_t meanSreg1 = meanTile;
            RegTensor<float> mainA1, mainB1, tailA1, tailB1, vMean1, vDupReg1, rstdReg1;
            MaskReg pregMain1 = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge1 = CreateMask<float, MaskPattern::VL1>();
            MaskReg pregLoop1;

            for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
                pregLoop1 = UpdateMask<float>(remainSreg1);
                LoadForHandleRemainV1(
                    mainAddr5, tailAddr5, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA1, mainB1, tailA1,
                    tailB1, pregLoop1, xFp32MainAddr5, xFp32TailAddr5, mainAddr6, tailAddr6);
                Add(mainA1, mainA1, tailA1, pregLoop1);
                Add(mainB1, mainB1, tailB1, pregLoop1);
                Add(mainA1, mainA1, mainB1, pregLoop1);
                ReduceSum(vMean1, mainA1, pregLoop1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
            }
            for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
                pregLoop1 = UpdateMask<float>(masterSreg1);
                LoadForHandleMasterV1(
                    masterAddr5, (i * 2 + 0) * V_LENGTH, (i * 2 + 1) * V_LENGTH, mainA1, mainB1, pregLoop1,
                    xFp32MasterAddr5, masterAddr6);
                Add(mainA1, mainA1, mainB1, pregLoop1);
                ReduceSum(vMean1, mainA1, pregLoop1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + remainRepeats + i, vMean1, pregMerge1);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
                pregLoop1 = UpdateMask<float>(mergeSreg1);
                DataCopy(mainA1, workAddr1 + (i * 2 + 0) * V_LENGTH);
                DataCopy(mainB1, workAddr1 + (i * 2 + 1) * V_LENGTH);
                Add(mainA1, mainA1, mainB1, pregLoop1);
                ReduceSum(vMean1, mainA1, pregLoop1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            {
                pregLoop1 = UpdateMask<float>(meanSreg1);
                DataCopy(mainA1, workAddr1 + 0);
                ReduceSum(vMean1, mainA1, pregLoop1);
                Muls(vMean1, vMean1, avgFactor, pregMerge1);
                Adds(vMean1, vMean1, epsilon, pregMerge1);
                Sqrt(vMean1, vMean1, pregMerge1);
                Duplicate(vDupReg1, float(1.0), pregMerge1);
                Div(rstdReg1, vDupReg1, vMean1, pregMerge1);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr1 + tailOffset, rstdReg1, pregMerge1);
            }
        }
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
    __local_mem__ float* srcAddr2 = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T* yAddr1 = (__ubuf__ T*)yLocal.GetPhyAddr();
    __local_mem__ T* yAddr2 = (__ubuf__ T*)yLocal.GetPhyAddr() + calCount;
    __local_mem__ T* xOutAddr1 = (__ubuf__ T*)xOutLocal.GetPhyAddr();
    __local_mem__ T* xOutAddr2 = (__ubuf__ T*)xOutLocal.GetPhyAddr() + calCount;

    if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        __VEC_SCOPE__
        {
            RegTensor<T> yB16Reg1, yB16Reg2;
            RegTensor<float> xB32Reg1, xB32Reg2;
            RegTensor<T> gammaReg1, gammaReg2;
            RegTensor<float> rstdReg;
            RegTensor<float> dst1Reg, gammaFp32Reg1, yReg1;
            RegTensor<float> dst2Reg, gammaFp32Reg2, yReg2;
            RegTensor<T> xout16Reg1, xout16Reg2;
            MaskReg maskReg;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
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
                // outX
                Cast<T, float, castTraitB322B16>(xout16Reg1, xB32Reg1, maskReg);
                Cast<T, float, castTraitB322B16>(xout16Reg2, xB32Reg2, maskReg);
                DataCopy<T, StoreDist::DIST_PACK_B32>(xOutAddr1 + i * V_LENGTH, xout16Reg1, maskReg);
                DataCopy<T, StoreDist::DIST_PACK_B32>(xOutAddr2 + i * V_LENGTH, xout16Reg2, maskReg);
            }
        }
    } else if constexpr (IsSameType<T, float>::value) {
        __VEC_SCOPE__
        {
            RegTensor<float> rstdReg;
            RegTensor<float> xReg1, gammaReg1, yReg1, vRegTmp1;
            RegTensor<float> xReg2, gammaReg2, yReg2, vRegTmp2;
            MaskReg maskReg;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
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
                // outX
                DataCopy(xOutAddr1 + i * V_LENGTH, xReg1, maskReg);
                DataCopy(xOutAddr2 + i * V_LENGTH, xReg2, maskReg);
            }
        }
    }
}
}  // namespace FusedAddRmsNorm
#endif  // _FUSED_ADD_RMS_NORM_REGBASE_H
