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
#include "../../../../../norm/rms_norm/op_kernel/rms_norm_base.h"
#include "../../../../../norm/rms_norm/op_kernel/arch35/rms_norm_regbase_common.h"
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

constexpr uint64_t ALIGN_32_FACTOR = 32;
constexpr int32_t CONST_FACTOR_2 = 2;
constexpr int32_t NDDMA_DIM = 5;
constexpr int32_t UNROLL_NUM = 2;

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
}  // namespace FusedAddRmsNorm
#endif  // FUSED_ADD_RMS_NORM_REGBASE_COMMON_H
