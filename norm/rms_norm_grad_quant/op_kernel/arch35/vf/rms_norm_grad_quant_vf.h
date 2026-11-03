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
 * \file rms_norm_grad_quant_vf.h
 * \brief RmsNormGradQuant 的 SIMD VF 计算段（__simd_vf__）与 VF 体内专用的 __simd_callee__ 辅助函数。
 *
 */

#ifndef RMS_NORM_GRAD_QUANT_VF_H_
#define RMS_NORM_GRAD_QUANT_VF_H_

#include "kernel_operator.h"
#include "../rms_norm_grad_quant_common.h"

namespace RmsNormGradQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// ---------------------------------------------------------------------------
// __simd_callee__ 辅助函数
// （自 rms_norm_grad_quant_dgamma_helper.h / rms_norm_grad_quant_dgamma_big_m.h /
// rms_norm_grad_quant_dx_full_load.h / rms_norm_grad_quant_dx_split_d.h 迁入，
// 仅被下方 VF 体内调用；原 __aicore__ 版本在非 VF 上下文无调用点，直接改标记/迁出，签名不变）
// ---------------------------------------------------------------------------

template <typename DY_TYPE, typename X_TYPE, typename RSTD_TYPE>
__simd_callee__ inline void CalcMulRes(__ubuf__ DY_TYPE* dyAddr, __ubuf__ X_TYPE* xAddr, __ubuf__ RSTD_TYPE* rstdAddr,
                                       __ubuf__ float* dgammaOutAddr, MaskReg& preg, uint32_t offset0, uint32_t k)
{
    RegTensor<float> xFp32, rstdFp32, dyFp32, temp_res, mul_res;

    if constexpr (IsSameType<DY_TYPE, float>::value) {
        LoadAlign<DY_TYPE, LoadDist::DIST_NORM>(dyFp32, (__ubuf__ float*)(dyAddr + offset0));
    } else {
        RegTensor<DY_TYPE> dstRegB16;
        LoadAlign<DY_TYPE, LoadDist::DIST_UNPACK_B16>(dstRegB16, (__ubuf__ DY_TYPE*)(dyAddr + offset0));
        Cast<float, DY_TYPE, castTraitB162B32>(dyFp32, dstRegB16, preg);
    }

    if constexpr (IsSameType<X_TYPE, float>::value) {
        LoadAlign<X_TYPE, LoadDist::DIST_NORM>(xFp32, (__ubuf__ float*)(xAddr + offset0));
    } else {
        RegTensor<X_TYPE> dstRegB16;
        LoadAlign<X_TYPE, LoadDist::DIST_UNPACK_B16>(dstRegB16, (__ubuf__ X_TYPE*)(xAddr + offset0));
        Cast<float, X_TYPE, castTraitB162B32>(xFp32, dstRegB16, preg);
    }

    LoadAlign<RSTD_TYPE, LoadDist::DIST_BRC_B32>(rstdFp32, ((__ubuf__ float*)rstdAddr + k));

    Mul(temp_res, xFp32, rstdFp32, preg);
    Mul(mul_res, dyFp32, temp_res, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dgammaOutAddr + offset0), mul_res, preg);
}

__simd_callee__ inline void reduceSumCompressedBy8(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset,
                                                   uint32_t ub_offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1, temp_reg1_0, temp_reg1_1, temp_reg2_0, temp_reg2_1, temp_reg3_0,
        temp_reg3_1, temp_reg4_0, temp_reg4_1, temp_reg5_0, temp_reg5_1, temp_reg6_0, temp_reg6_1, temp_reg7_0,
        temp_reg7_1;
    __ubuf__ float* currentAddr = dyAddr + REDUCEBY8ELENUM * ub_offset;

    //
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(currentAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(currentAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_0, (__ubuf__ float*)(currentAddr + 2 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_1, (__ubuf__ float*)(currentAddr + 3 * offset));
    AscendC::Reg::Add(temp_reg1_0, temp_reg1_0, temp_reg1_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_0, (__ubuf__ float*)(currentAddr + 4 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_1, (__ubuf__ float*)(currentAddr + 5 * offset));
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg2_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_0, (__ubuf__ float*)(currentAddr + 6 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_1, (__ubuf__ float*)(currentAddr + 7 * offset));
    AscendC::Reg::Add(temp_reg3_0, temp_reg3_0, temp_reg3_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg4_0, (__ubuf__ float*)(currentAddr + 8 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg4_1, (__ubuf__ float*)(currentAddr + 9 * offset));
    AscendC::Reg::Add(temp_reg4_0, temp_reg4_0, temp_reg4_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg5_0, (__ubuf__ float*)(currentAddr + 10 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg5_1, (__ubuf__ float*)(currentAddr + 11 * offset));
    AscendC::Reg::Add(temp_reg5_0, temp_reg5_0, temp_reg5_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg6_0, (__ubuf__ float*)(currentAddr + 12 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg6_1, (__ubuf__ float*)(currentAddr + 13 * offset));
    AscendC::Reg::Add(temp_reg6_0, temp_reg6_0, temp_reg6_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg7_0, (__ubuf__ float*)(currentAddr + 14 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg7_1, (__ubuf__ float*)(currentAddr + 15 * offset));
    AscendC::Reg::Add(temp_reg7_0, temp_reg7_0, temp_reg7_1, preg);

    //
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg1_0, preg);
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg3_0, preg);
    AscendC::Reg::Add(temp_reg4_0, temp_reg4_0, temp_reg5_0, preg);
    AscendC::Reg::Add(temp_reg6_0, temp_reg6_0, temp_reg7_0, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg2_0, preg);
    AscendC::Reg::Add(temp_reg4_0, temp_reg4_0, temp_reg6_0, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg4_0, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr + ub_offset), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy4(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset,
                                                   uint32_t ub_offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1, temp_reg1_0, temp_reg1_1, temp_reg2_0, temp_reg2_1, temp_reg3_0,
        temp_reg3_1;
    __ubuf__ float* currentAddr = dyAddr + COMPRESSBY8ELENUM * ub_offset;
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(currentAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(currentAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_0, (__ubuf__ float*)(currentAddr + 2 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_1, (__ubuf__ float*)(currentAddr + 3 * offset));
    AscendC::Reg::Add(temp_reg1_0, temp_reg1_0, temp_reg1_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_0, (__ubuf__ float*)(currentAddr + 4 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg2_1, (__ubuf__ float*)(currentAddr + 5 * offset));
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg2_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_0, (__ubuf__ float*)(currentAddr + 6 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg3_1, (__ubuf__ float*)(currentAddr + 7 * offset));
    AscendC::Reg::Add(temp_reg3_0, temp_reg3_0, temp_reg3_1, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg1_0, preg);
    AscendC::Reg::Add(temp_reg2_0, temp_reg2_0, temp_reg3_0, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg2_0, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr + ub_offset), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy2(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset,
                                                   uint32_t ub_offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1, temp_reg1_0, temp_reg1_1;

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(dyAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(dyAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_0, (__ubuf__ float*)(dyAddr + 2 * offset));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg1_1, (__ubuf__ float*)(dyAddr + 3 * offset));
    AscendC::Reg::Add(temp_reg1_0, temp_reg1_0, temp_reg1_1, preg);

    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg1_0, preg);
    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr + ub_offset), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy1(__ubuf__ float* dyAddr, MaskReg& preg, uint32_t offset)
{
    RegTensor<float> temp_reg0_0, temp_reg0_1;

    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(dyAddr));
    LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(dyAddr + offset));
    AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);

    StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(dyAddr), temp_reg0_0, preg);
}

__simd_callee__ inline void reduceSumCompressedBy8WithOutPad(__ubuf__ float* src1Addr, __ubuf__ float* src2Addr,
                                                             MaskReg& preg, uint32_t ub_offset, uint32_t vlFp32)
{
    for (uint16_t i = 0; i < 8; i++) {
        RegTensor<float> temp_reg0_0, temp_reg0_1;
        uint32_t tempOffset = i * vlFp32;
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(src1Addr + ub_offset + tempOffset));
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(src2Addr + ub_offset + tempOffset));
        AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);
        StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(src1Addr + ub_offset + tempOffset), temp_reg0_0,
                                                    preg);
    }
}

__simd_callee__ inline void reduceSumCompressedBy8WithPad(__ubuf__ float* src1Addr, __ubuf__ float* src2Addr,
                                                          MaskReg& preg, uint32_t ub_offset, uint32_t rowsBoundLine,
                                                          uint32_t vlFp32, uint32_t tailDataOffset)
{
    for (uint16_t i = 0; i < 8; i++) {
        RegTensor<float> temp_reg0_0, temp_reg0_1;
        uint32_t temp_off_set_0 = ub_offset + i * vlFp32;
        uint32_t temp_off_set_1 = tailDataOffset + temp_off_set_0 < rowsBoundLine ? tailDataOffset + temp_off_set_0 :
                                                                                    rowsBoundLine;
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_0, (__ubuf__ float*)(src1Addr + temp_off_set_0));
        LoadAlign<float, LoadDist::DIST_NORM>(temp_reg0_1, (__ubuf__ float*)(src2Addr + temp_off_set_1));

        AscendC::Reg::Add(temp_reg0_0, temp_reg0_0, temp_reg0_1, preg);
        StoreAlign<float, StoreDist::DIST_NORM_B32>((__ubuf__ float*)(src1Addr + temp_off_set_0), temp_reg0_0, preg);
    }
}

template <typename T1>
__simd_callee__ inline void LoadOneTensor(Reg::RegTensor<float>& dst, const __ubuf__ void* input, Reg::MaskReg& preg,
                                          uint32_t offset)
{
    if constexpr (!IsSameType<T1, float>::value) {
        Reg::RegTensor<T1> xFp16;
        LoadAlign<T1, Reg::LoadDist::DIST_UNPACK_B16>(xFp16, (__ubuf__ T1*)(input) + offset);
        Cast<float, T1, castTraitB162B32>(dst, xFp16, preg);
    } else {
        LoadAlign(dst, (__ubuf__ float*)(input) + offset);
    }
}

// RegbaseDxFullLoad::LoadTensorForDtypeTIn / RegbaseDxSplitD::LoadTensorForDtypeTIn（类私有成员迁出为自由函数）
template <typename T_IN>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, src);
    } else if constexpr (IsSameType<T_IN, int32_t>::value) {
        RegTensor<T_IN> xIn;
        LoadAlign<int32_t, LoadDist::DIST_BRC_B32>(xIn, src);
        Cast<float, T_IN, castTraitInt322Fp32>(dst, xIn, preg);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_BRC_B16>(xIn, src);
        Cast<float, T_IN, castTraitB162B32>(dst, xIn, preg);
    }
}

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由各宿主薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

__simd_vf__ inline void RmsNormGradQuantLevelMergeVF(__ubuf__ float* src1Addr, __ubuf__ float* src2Addr,
                                                     __ubuf__ float* src3Addr, __ubuf__ float* src4Addr,
                                                     __ubuf__ float* dstAddr, uint64_t offset, uint16_t repeatTimes,
                                                     uint32_t sreg)
{
    RegTensor<float> vRegA, vRegB, vRegC, vRegD, dstReg, vMean;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        pregLoop = UpdateMask<float>(sreg);
        LoadAlign(vRegA, src1Addr + static_cast<uint32_t>(i * V_LENGTH));
        LoadAlign(vRegB, src2Addr + static_cast<uint32_t>(i * V_LENGTH));
        LoadAlign(vRegC, src3Addr + static_cast<uint32_t>(i * V_LENGTH));
        LoadAlign(vRegD, src4Addr + static_cast<uint32_t>(i * V_LENGTH));
        Add(vRegA, vRegA, vRegB, pregLoop);
        Add(vRegC, vRegC, vRegD, pregLoop);
        Add(dstReg, vRegA, vRegC, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, dstReg, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + static_cast<uint32_t>(offset), vMean, pregMerge);
    }
}

__simd_vf__ inline void RmsNormGradQuantReduceSumImplVF(__ubuf__ float* mainAddr, __ubuf__ float* tailAddr,
                                                        __ubuf__ float* masterAddr, __ubuf__ float* workAddr,
                                                        __ubuf__ float* dstAddr, uint32_t offset,
                                                        uint32_t remainRepeats, uint32_t remainSreg,
                                                        uint16_t masterRepeats, uint32_t masterSreg,
                                                        uint32_t mergeRepeats, uint32_t mergeSreg, uint32_t meanSreg)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vMean;
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
        pregLoop = UpdateMask<float>(remainSreg);
        LoadAlign(mainA, mainAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(mainB, mainAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
        LoadAlign(tailA, tailAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(tailB, tailAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));

        Add(mainA, mainA, tailA, pregLoop);
        Add(mainB, mainB, tailB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + static_cast<uint32_t>(i), vMean, pregMerge);
    }
    for (uint16_t i = 0; i < masterRepeats; ++i) {
        pregLoop = UpdateMask<float>(masterSreg);
        LoadAlign(mainA, masterAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(mainB, masterAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
        Add(mainA, mainA, mainB, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + static_cast<uint32_t>(remainRepeats + i), vMean,
                                                             pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
        pregLoop = UpdateMask<float>(mergeSreg);
        LoadAlign(mainA, workAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(mainB, workAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
        Add(mainA, mainA, mainB, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + static_cast<uint32_t>(i), vMean, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    {
        pregLoop = UpdateMask<float>(meanSreg);
        LoadAlign(mainA, workAddr + 0);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
    }
}

// （块内 srcLocal.GetPhyAddr() 每行重取等价改为传入 srcBase 后按行偏移）
__simd_vf__ inline void RmsNormGradQuantMultiReduceSumImplVF(
    __ubuf__ float* srcBase, __ubuf__ float* workAddr, __ubuf__ float* dstAddr, uint32_t rows, uint32_t colsAlign2VL,
    uint32_t powerSplit, uint32_t remainTile, uint32_t masterTile, uint32_t mergeTile, uint32_t meanTile,
    uint32_t remainRepeats, uint16_t masterRepeats, uint32_t mergeRepeats)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vMean;
    for (uint16_t r = 0; r < (uint16_t)rows; ++r) {
        uint32_t remainSreg = remainTile;
        uint32_t masterSreg = masterTile;
        uint32_t mergeSreg = mergeTile;
        uint32_t meanSreg = meanTile;

        __ubuf__ float* mainAddr = srcBase + r * colsAlign2VL;
        __ubuf__ float* tailAddr = srcBase + r * colsAlign2VL + int64_t(powerSplit);
        __ubuf__ float* masterAddr = srcBase + r * colsAlign2VL + int64_t(remainTile);

        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregLoop = UpdateMask<float>(remainSreg);
            LoadAlign(mainA, mainAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainB, mainAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            LoadAlign(tailA, tailAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(tailB, tailAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));

            Add(mainA, mainA, tailA, pregLoop);
            Add(mainB, mainB, tailB, pregLoop);
            Add(mainA, mainA, mainB, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + static_cast<uint32_t>(i), vMean, pregMerge);
        }
        for (uint16_t i = 0; i < masterRepeats; ++i) {
            pregLoop = UpdateMask<float>(masterSreg);
            LoadAlign(mainA, masterAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainB, masterAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainA, mainA, mainB, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + static_cast<uint32_t>(remainRepeats + i),
                                                                 vMean, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregLoop = UpdateMask<float>(mergeSreg);
            LoadAlign(mainA, workAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainB, workAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainA, mainA, mainB, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + static_cast<uint32_t>(i), vMean, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        {
            pregLoop = UpdateMask<float>(meanSreg);
            LoadAlign(mainA, workAddr + 0);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + static_cast<uint32_t>(r), vMean, pregMerge);
        }
    }
}

__simd_vf__ inline void RmsNormGradQuantUpdateCacheVF(__ubuf__ float* dstBase, __ubuf__ float* srcAddr, int64_t cacheID,
                                                      int64_t count, uint16_t innerLoopTimes, uint32_t innerLoopStride)
{
    __ubuf__ float* cah = dstBase + cacheID * count;
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    pMask = AscendC::Reg::UpdateMask<float>(sreg);
    LoadAlign(aReg, (__ubuf__ float*)srcAddr);
    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
        LoadAlign(bReg, dstBase + static_cast<uint32_t>(j * innerLoopStride));
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
    }
    StoreAlign((__ubuf__ float*)cah, aReg, pMask);
}

template <typename DY_TYPE, typename X_TYPE, typename RSTD_TYPE>
__simd_vf__ inline void RmsNormGradQuantCalcPreDgammaVF(__ubuf__ DY_TYPE* dyAddr, __ubuf__ X_TYPE* xAddr,
                                                        __ubuf__ RSTD_TYPE* rstdAddr, __ubuf__ float* dgammaOutAddr,
                                                        uint16_t colsRegLoopCount, uint32_t vlFp32, int32_t curRowsNum)
{
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    // 计算二分累加前的乘法计算
    for (uint16_t k = 0; k < static_cast<uint16_t>(curRowsNum); k++) {
        CalcMulRes<DY_TYPE, X_TYPE, RSTD_TYPE>(dyAddr, xAddr, rstdAddr, dgammaOutAddr, pregMain,
                                               (k * colsRegLoopCount) * vlFp32, k);
    }
}

__simd_vf__ inline void RmsNormGradQuantDuplicateRowsVF(__ubuf__ float* srcAddr, uint32_t padRowsLen,
                                                        uint64_t rowsBoundLine)
{
    RegTensor<float> tempReg;
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    uint32_t sreg0 = padRowsLen;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    // 填充数据
    AscendC::Reg::Duplicate(tempReg, 0);
    AscendC::Reg::StoreAlign(srcAddr + static_cast<uint32_t>(rowsBoundLine), tempReg, pregLoop);
}

__simd_vf__ inline void RmsNormGradQuantBinaryReduceSumWithoutTailVF(__ubuf__ float* dgammaOutAddr, uint32_t vlFp32,
                                                                     uint32_t BinaryAddNumLevel2,
                                                                     uint32_t BinaryAddNumLevel1, int64_t rows)
{
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    // 计算二分累加level2
    for (uint16_t i = 0; i < static_cast<uint16_t>(BinaryAddNumLevel2); i++) {
        reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32, i * vlFp32);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    // 计算二分累加level1
    if (BinaryAddNumLevel1 == 1) {
        if (BinaryAddNumLevel2 == REDUCEBY8ELENUM) {
            reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32, 0);
        } else if (BinaryAddNumLevel2 == REDUCEBY4ELENUM) {
            reduceSumCompressedBy4(dgammaOutAddr, pregMain, vlFp32, 0);
        } else if (BinaryAddNumLevel2 == REDUCEBY2ELENUM) {
            reduceSumCompressedBy2(dgammaOutAddr, pregMain, vlFp32, 0);
        } else if (BinaryAddNumLevel2 == REDUCEBY1ELENUM) {
            reduceSumCompressedBy1(dgammaOutAddr, pregMain, vlFp32);
        }
    } else {
        for (uint16_t i = 0; i < BinaryAddNumLevel1; i++) {
            reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32, i * vlFp32);
        }
        // 计算二分累加level0
        if (BinaryAddNumLevel1 == REDUCEBY8ELENUM) {
            reduceSumCompressedBy8(dgammaOutAddr, pregMain, vlFp32, 0);
        } else if (BinaryAddNumLevel1 == REDUCEBY4ELENUM) {
            reduceSumCompressedBy4(dgammaOutAddr, pregMain, vlFp32, 0);
        } else if (BinaryAddNumLevel1 == REDUCEBY2ELENUM) {
            reduceSumCompressedBy2(dgammaOutAddr, pregMain, vlFp32, 0);
        } else if (BinaryAddNumLevel1 == REDUCEBY1ELENUM) {
            reduceSumCompressedBy1(dgammaOutAddr, pregMain, vlFp32);
        }
    }
    if (rows == REDUCEBY4ELENUM) {
        reduceSumCompressedBy4(dgammaOutAddr, pregMain, vlFp32, 0);
    } else if (rows == REDUCEBY2ELENUM) {
        reduceSumCompressedBy2(dgammaOutAddr, pregMain, vlFp32, 0);
    } else if (rows == REDUCEBY1ELENUM) {
        reduceSumCompressedBy1(dgammaOutAddr, pregMain, vlFp32);
    }
}

__simd_vf__ inline void RmsNormGradQuantHandleTailRowsVF(__ubuf__ float* dgammaOutAddr, uint32_t vlFp32,
                                                         int64_t rowsVal, uint16_t rowsTail, uint64_t tailDataOffset,
                                                         uint32_t BinaryAddTailNum)
{
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    uint64_t rowsBoundLine = rowsVal * vlFp32;
    for (uint16_t i = 0; i < static_cast<uint16_t>(BinaryAddTailNum - 1); i++) {
        reduceSumCompressedBy8WithOutPad(dgammaOutAddr, dgammaOutAddr + tailDataOffset, pregMain,
                                         i * vlFp32 * COMPRESSBY8ELENUM, vlFp32);
    }
    reduceSumCompressedBy8WithPad(dgammaOutAddr, dgammaOutAddr, pregMain,
                                  (BinaryAddTailNum - 1) * vlFp32 * COMPRESSBY8ELENUM, rowsBoundLine, vlFp32,
                                  tailDataOffset);
}

__simd_vf__ inline void RmsNormGradQuantHandleTailRowsWithTwoBufferVF(__ubuf__ float* dgammaOutAddr,
                                                                      __ubuf__ float* dgammaOutAddr1, uint32_t vlFp32,
                                                                      uint64_t tailRowsNum, uint32_t BinaryAddTailNum,
                                                                      uint32_t tailDataOffset)
{
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    uint64_t rowsBoundLine = tailRowsNum * vlFp32;
    for (uint16_t i = 0; i < static_cast<uint16_t>(BinaryAddTailNum - 1); i++) {
        reduceSumCompressedBy8WithOutPad(dgammaOutAddr, dgammaOutAddr1, pregMain, i * vlFp32 * COMPRESSBY8ELENUM,
                                         vlFp32);
    }
    reduceSumCompressedBy8WithPad(dgammaOutAddr, dgammaOutAddr1, pregMain,
                                  (BinaryAddTailNum - 1) * vlFp32 * COMPRESSBY8ELENUM, rowsBoundLine, vlFp32,
                                  tailDataOffset);
}

template <typename T>
__simd_vf__ inline void RmsNormGradQuantDgammaTmpMainVF(__ubuf__ float* dst, __ubuf__ T* x, __ubuf__ T* dy,
                                                        __ubuf__ float* rstd, uint16_t outerLoopTimes,
                                                        uint16_t innerLoopTimes, uint32_t outerStride,
                                                        uint32_t innerStride, uint32_t colSize)
{
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        uint32_t count = static_cast<uint32_t>(colSize);
        AscendC::Reg::RegTensor<float> rstdReg;
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg,
                                                               (__ubuf__ float*)rstd + static_cast<uint32_t>(i));

        AscendC::Reg::RegTensor<float> xReg;
        AscendC::Reg::RegTensor<float> dyReg;
        AscendC::Reg::MaskReg pMask;
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            uint32_t offset = i * outerStride + j * innerStride;
            LoadOneTensor<T>(xReg, x, pMask, offset);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
            LoadOneTensor<T>(dyReg, dy, pMask, offset);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, pMask);
            StoreAlign((__ubuf__ float*)dst + offset, xReg, pMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void RmsNormGradQuantDgammaTmpFoldVF(__ubuf__ float* dst, __ubuf__ T* x, __ubuf__ T* dy,
                                                        __ubuf__ float* rstd, uint16_t outerLoopTimes,
                                                        uint16_t innerLoopTimes, uint32_t outerStride,
                                                        uint32_t innerStride, uint32_t colSize)
{
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        uint32_t count = static_cast<uint32_t>(colSize);
        AscendC::Reg::RegTensor<float> rstdReg;
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg,
                                                               (__ubuf__ float*)rstd + static_cast<uint32_t>(i));

        AscendC::Reg::RegTensor<float> xReg;
        AscendC::Reg::RegTensor<float> dyReg;
        AscendC::Reg::MaskReg pMask;
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            uint32_t offset = i * outerStride + j * innerStride;
            LoadOneTensor<T>(xReg, x, pMask, offset);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
            LoadOneTensor<T>(dyReg, dy, pMask, offset);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, pMask);
            LoadOneTensor<float>(dyReg, dst, pMask, offset);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, pMask);
            StoreAlign((__ubuf__ float*)dst + offset, xReg, pMask);
        }
    }
}

__simd_vf__ inline void RmsNormGradQuantUpdateCacheBigMVF(__ubuf__ float* dstBase, __ubuf__ float* srcBase,
                                                          int64_t cacheID, int64_t stride, uint16_t outerLoopTimes,
                                                          uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                                          uint32_t innerLoopStride, uint32_t count)
{
    __ubuf__ float* cah = dstBase + cacheID * stride;

    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, srcBase + static_cast<uint32_t>(i * outerLoopStride));
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            LoadAlign(bReg, dstBase + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        StoreAlign((__ubuf__ float*)cah + static_cast<uint32_t>(i * outerLoopStride), aReg, pMask);
    }
}

template <typename T_DY, typename T_X, typename T_GAMMA>
__simd_vf__ inline void RmsNormGradQuantDxFullLoadComputeMulVF(__ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr,
                                                               __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                               __ubuf__ float* reduceAddr, uint16_t loopRow,
                                                               uint16_t repeatCount, int64_t colsVal,
                                                               int64_t colsAlignBlock, int64_t colsAlign2VL)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, mulReg0, mulReg2, mulReg3;
    for (uint16_t r = 0; r < loopRow; r++) {
        uint32_t sreg = colsVal;
        MaskReg maskReg = CreateMask<float, MaskPattern::ALL>();
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + static_cast<uint32_t>(r));
        for (uint16_t i = 0; i < repeatCount; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
            LoadAndCast(dyReg, dyAddr, maskReg, static_cast<uint32_t>(r * colsAlignBlock + i * oneRepeat));
            Mul(mulReg2, dyReg, gammaReg, maskReg);
            LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(r * colsAlignBlock + i * oneRepeat));
            Mul(mulReg0, xReg, rstdReg, maskReg);
            Mul(mulReg3, mulReg2, mulReg0, maskReg);
            StoreAlign(reduceAddr + static_cast<uint32_t>(r * colsAlign2VL + i * oneRepeat), mulReg3, maskReg);
        }
    }
}

// （dx = (dy*gamma - x*rstd*mean) * rstd 后按 scales/offsets 量化输出）
template <typename T_DY, typename T_X, typename T_GAMMA, typename T_DX, typename T_SCALES_X, typename T_OFFSET_X,
          bool HAS_OFFSET_X, bool DIV_MODE>
__simd_vf__ inline void RmsNormGradQuantDxFullLoadComputeDxVF(
    __ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr, __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
    __ubuf__ float* meanAddr, __ubuf__ T_DX* dxAddr, __ubuf__ T_SCALES_X* scalesXAddr, __ubuf__ T_OFFSET_X* offsetXAddr,
    uint16_t loopRow, uint16_t repeatCount, int64_t colsVal, int64_t colsAlignBlock, int64_t colsAlign2VL,
    int64_t colsAlignHiFP8In, float avgFactor1)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, meanReg, dxReg, mulReg0, mulReg2, mulReg4, subReg;
    RegTensor<float> scalesXReg, scalesXResultReg, offsetXReg;
    for (uint16_t r = 0; r < loopRow; r++) {
        uint32_t sreg = colsVal;
        int64_t cols = colsAlignBlock;
        int64_t colsAlignHiFP8 = colsAlignHiFP8In;
        MaskReg maskReg = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + static_cast<uint32_t>(r));
        LoadAlign<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr + static_cast<uint32_t>(r));
        Muls(meanReg, meanReg, avgFactor1, maskReg);
        for (uint16_t i = 0; i < repeatCount; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));

            LoadAndCast(dyReg, dyAddr, maskReg, static_cast<uint32_t>(r * cols + i * oneRepeat));
            Mul(mulReg2, dyReg, gammaReg, maskReg);

            LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(r * cols + i * oneRepeat));
            Mul(mulReg0, xReg, rstdReg, maskReg);
            Mul(mulReg4, mulReg0, meanReg, maskReg);
            Sub(subReg, mulReg2, mulReg4, maskReg);
            Mul(dxReg, subReg, rstdReg, maskReg);
            // cal quant
            LoadTensorForDtypeTIn(scalesXAddr, scalesXReg, maskReg);
            if constexpr (DIV_MODE) {
                Div(scalesXResultReg, dxReg, scalesXReg, maskReg);
            } else {
                Mul(scalesXResultReg, dxReg, scalesXReg, maskReg);
            }
            if constexpr (HAS_OFFSET_X) {
                LoadTensorForDtypeTIn(offsetXAddr, offsetXReg, maskReg);
                Add(scalesXResultReg, scalesXResultReg, offsetXReg, maskReg);
            }
            if constexpr (IsSameType<T_DX, hifloat8_t>::value) {
                RegTensor<T_DX> dxRegHif8;
                Cast<T_DX, float, castTraitFp322Hifp8>(dxRegHif8, scalesXResultReg, maskReg);
                StoreAlign<T_DX, StoreDist::DIST_PACK4_B32>(
                    dxAddr + static_cast<uint32_t>(r * colsAlignHiFP8 + i * oneRepeat), dxRegHif8, maskReg);
            } else if constexpr (IsSameType<T_DX, int8_t>::value) {
                RegTensor<T_DX> dxRegInt8;
                RegTensor<half> dxRegFp16;
                RegTensor<int32_t> dxRegInt32;
                Cast<int32_t, float, castTraitFp322Int32>(dxRegInt32, scalesXResultReg, maskReg);
                Cast<float, int32_t, castTraitInt322Fp32>(scalesXResultReg, dxRegInt32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(dxRegFp16, scalesXResultReg, maskReg);
                Cast<T_DX, half, castTraitFp162Int8>(dxRegInt8, dxRegFp16, maskReg);
                StoreAlign<T_DX, StoreDist::DIST_PACK4_B32>(
                    dxAddr + static_cast<uint32_t>(r * colsAlignHiFP8 + i * oneRepeat), dxRegInt8, maskReg);
            }
        }
    }
}

// （colsTail > V_LENGTH：整寄存器补零 + ShiftLefts 抹尾）
__simd_vf__ inline void RmsNormGradQuantDxFullLoadZeroTailMoreVF(__ubuf__ float* srcAddr, int64_t rows,
                                                                 uint32_t colsAlign2VL, uint32_t colsStartLastTwoVL,
                                                                 uint32_t colsStartLastOneVL,
                                                                 uint32_t colsValidLastTwoVL)
{
    RegTensor<float> xTailReg;
    RegTensor<float> xTailRegshiftLeft;
    RegTensor<float> srcReg;
    MaskReg pregTail = UpdateMask<float>(colsValidLastTwoVL);
    MaskReg maskRegAll = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    Duplicate(srcReg, 0.0f, maskRegAll);
    for (uint16_t r = 0; r < (uint16_t)rows; r++) {
        LoadAlign(xTailReg, srcAddr + static_cast<uint32_t>(r * colsAlign2VL + colsStartLastTwoVL));
        // 利用shiftleft将非对齐位置补0
        ShiftLefts((RegTensor<uint32_t>&)xTailRegshiftLeft, (RegTensor<uint32_t>&)xTailReg, static_cast<int16_t>(0),
                   pregTail);
        StoreAlign(srcAddr + static_cast<uint32_t>(r * colsAlign2VL + colsStartLastTwoVL), xTailRegshiftLeft,
                   maskRegAll);
        StoreAlign(srcAddr + static_cast<uint32_t>(r * colsAlign2VL + colsStartLastOneVL), srcReg, maskRegAll);
    }
}

// （colsTail == V_LENGTH：整寄存器补零）
__simd_vf__ inline void RmsNormGradQuantDxFullLoadZeroTailEqualVF(__ubuf__ float* srcAddr, int64_t rows,
                                                                  uint32_t colsAlign2VL, uint32_t colsStartLastOneVL)
{
    RegTensor<float> srcReg;
    MaskReg maskRegAll = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    Duplicate(srcReg, 0.0f, maskRegAll);
    for (uint16_t r = 0; r < (uint16_t)rows; r++) {
        StoreAlign(srcAddr + static_cast<uint32_t>(r * colsAlign2VL + colsStartLastOneVL), srcReg, maskRegAll);
    }
}

// （0 < colsTail < V_LENGTH：ShiftLefts 抹尾）
__simd_vf__ inline void RmsNormGradQuantDxFullLoadZeroTailLessVF(__ubuf__ float* srcAddr, int64_t rows,
                                                                 uint32_t colsAlign2VL, uint32_t colsStartLastOneVL,
                                                                 uint32_t colsValidLastOneVL)
{
    RegTensor<float> xTailReg;
    RegTensor<float> xTailRegshiftLeft;
    MaskReg pregTail = UpdateMask<float>(colsValidLastOneVL);
    MaskReg maskRegAll = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t r = 0; r < (uint16_t)rows; r++) {
        LoadAlign(xTailReg, srcAddr + static_cast<uint32_t>(r * colsAlign2VL + colsStartLastOneVL));
        // 利用shiftleft将非对齐位置补0
        ShiftLefts((RegTensor<uint32_t>&)xTailRegshiftLeft, (RegTensor<uint32_t>&)xTailReg, static_cast<int16_t>(0),
                   pregTail);
        StoreAlign(srcAddr + static_cast<uint32_t>(r * colsAlign2VL + colsStartLastOneVL), xTailRegshiftLeft,
                   maskRegAll);
    }
}

template <bool IsBody, typename T_DY, typename T_X, typename T_GAMMA>
__simd_vf__ inline void RmsNormGradQuantDxSplitDComputeMulVF(__ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr,
                                                             __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                             __ubuf__ float* reduceAddr, uint16_t repeatCount,
                                                             int64_t ubFactorD)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, mulReg0, mulReg2, mulReg3;
    MaskReg maskReg = CreateMask<float, MaskPattern::ALL>();
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);
    for (uint16_t i = 0; i < repeatCount; i++) {
        LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        LoadAndCast(dyReg, dyAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg2, dyReg, gammaReg, maskReg);
        LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg0, xReg, rstdReg, maskReg);
        Mul(mulReg3, mulReg2, mulReg0, maskReg);
        if constexpr (IsBody) {
            StoreAlign(reduceAddr + static_cast<uint32_t>(i * oneRepeat), mulReg3, maskReg);
        } else {
            StoreAlign(reduceAddr + static_cast<uint32_t>(ubFactorD + i * oneRepeat), mulReg3,
                       maskReg); // 注意补零
        }
    }
}

// （dx = (dy*gamma - x*rstd*mean) * rstd 后按 scales/offsets 量化输出）
template <typename T_DY, typename T_X, typename T_GAMMA, typename T_DX, typename T_SCALES_X, typename T_OFFSET_X,
          bool HAS_OFFSET_X, bool DIV_MODE>
__simd_vf__ inline void RmsNormGradQuantDxSplitDComputeLatterVF(__ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_DY* dyAddr,
                                                                __ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                                __ubuf__ float* meanAddr, __ubuf__ T_DX* dxAddr,
                                                                __ubuf__ T_SCALES_X* scalesXAddr,
                                                                __ubuf__ T_OFFSET_X* offsetXAddr, uint32_t sreg,
                                                                uint16_t repeatCount)
{
    constexpr uint32_t oneRepeat = V_LENGTH;
    RegTensor<float> gammaReg, dyReg, xReg, rstdReg, meanReg, dxReg, mulReg0, mulReg2, mulReg4, subReg;
    RegTensor<float> scalesXReg, scalesXResultReg, offsetXReg;
    MaskReg maskReg;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
    for (uint16_t i = 0; i < repeatCount; i++) {
        maskReg = UpdateMask<float>(sreg);
        LoadAndCast(gammaReg, gammaAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        LoadAndCast(dyReg, dyAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg2, dyReg, gammaReg, maskReg);
        LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(i * oneRepeat));
        Mul(mulReg0, xReg, rstdReg, maskReg);
        Mul(mulReg4, mulReg0, meanReg, maskReg);
        Sub(subReg, mulReg2, mulReg4, maskReg);
        Mul(dxReg, subReg, rstdReg, maskReg);
        // cal quant
        LoadTensorForDtypeTIn(scalesXAddr, scalesXReg, maskReg);
        if constexpr (DIV_MODE) {
            Div(scalesXResultReg, dxReg, scalesXReg, maskReg);
        } else {
            Mul(scalesXResultReg, dxReg, scalesXReg, maskReg);
        }
        if constexpr (HAS_OFFSET_X) {
            LoadTensorForDtypeTIn(offsetXAddr, offsetXReg, maskReg);
            Add(scalesXResultReg, scalesXResultReg, offsetXReg, maskReg);
        }
        if constexpr (IsSameType<T_DX, hifloat8_t>::value) {
            RegTensor<T_DX> dxRegHif8;
            Cast<T_DX, float, castTraitFp322Hifp8>(dxRegHif8, scalesXResultReg, maskReg);
            StoreAlign<T_DX, StoreDist::DIST_PACK4_B32>(dxAddr + static_cast<uint32_t>(i * oneRepeat), dxRegHif8,
                                                        maskReg);
        } else if constexpr (IsSameType<T_DX, int8_t>::value) {
            RegTensor<T_DX> dxRegInt8;
            RegTensor<half> dxRegFp16;
            RegTensor<int32_t> dxRegInt32;
            Cast<int32_t, float, castTraitFp322Int32>(dxRegInt32, scalesXResultReg, maskReg);
            Cast<float, int32_t, castTraitInt322Fp32>(scalesXResultReg, dxRegInt32, maskReg);
            Cast<half, float, castTraitFp322Fp16>(dxRegFp16, scalesXResultReg, maskReg);
            Cast<T_DX, half, castTraitFp162Int8>(dxRegInt8, dxRegFp16, maskReg);
            StoreAlign<T_DX, StoreDist::DIST_PACK4_B32>(dxAddr + static_cast<uint32_t>(i * oneRepeat), dxRegInt8,
                                                        maskReg);
        }
    }
}

} // namespace RmsNormGradQuant

#endif // RMS_NORM_GRAD_QUANT_VF_H_
