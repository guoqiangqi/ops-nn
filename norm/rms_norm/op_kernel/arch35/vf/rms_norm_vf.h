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
 * \file rms_norm_vf.h
 * \brief RmsNorm 的 SIMD VF 计算段（__simd_vf__）与 VF 体内专用的 __simd_callee__ 辅助函数。
 *
 */

#ifndef RMS_NORM_VF_H_
#define RMS_NORM_VF_H_

#include "kernel_operator.h"
#include "../rms_norm_regbase_common.h"

namespace RmsNorm {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;

// ---------------------------------------------------------------------------
// __simd_callee__ 辅助函数（自 rms_norm_regbase_common.h 迁入，仅被下方 VF 体内调用）
// ---------------------------------------------------------------------------

template <typename DG, bool IS_GEMMA>
__simd_callee__ inline void GemmaWithOutFloat(RegTensor<DG> gammaReg1, RegTensor<DG> gammaReg2,
                                              RegTensor<float>& gammaFp32Reg1, RegTensor<float>& gammaFp32Reg2,
                                              MaskReg pregMask)
{
    if constexpr (IS_GEMMA) {
        RegTensor<float> gammaTmp1, gammaTmp2;
        Cast<float, DG, castTraitB162B32>(gammaTmp1, gammaReg1, pregMask);
        Cast<float, DG, castTraitB162B32>(gammaTmp2, gammaReg2, pregMask);
        Adds(gammaFp32Reg1, gammaTmp1, 1.0f, pregMask);
        Adds(gammaFp32Reg2, gammaTmp2, 1.0f, pregMask);
    } else {
        Cast<float, DG, castTraitB162B32>(gammaFp32Reg1, gammaReg1, pregMask);
        Cast<float, DG, castTraitB162B32>(gammaFp32Reg2, gammaReg2, pregMask);
    }
}

template <typename DG, bool IS_GEMMA>
__simd_callee__ inline void GemmaWithFloat(__ubuf__ DG* gammaAddr1, __ubuf__ DG* gammaAddr2, RegTensor<DG>& gammaReg1,
                                           RegTensor<DG>& gammaReg2, MaskReg maskReg, uint16_t i)
{
    if constexpr (IS_GEMMA) {
        RegTensor<float> gammaTmp1, gammaTmp2;
        LoadAlign(gammaTmp1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
        LoadAlign(gammaTmp2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
        Adds(gammaReg1, gammaTmp1, 1.0f, maskReg);
        Adds(gammaReg2, gammaTmp2, 1.0f, maskReg);
    } else {
        LoadAlign(gammaReg1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
        LoadAlign(gammaReg2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
    }
}

template <typename T, bool SAVE_FP32>
__simd_callee__ inline void LoadSquareRemainTile(__ubuf__ T* mainAddr, __ubuf__ T* tailAddr, uint16_t offset1,
                                                 uint16_t offset2, RegTensor<float>& mainA, RegTensor<float>& mainB,
                                                 RegTensor<float>& tailA, RegTensor<float>& tailB, MaskReg& pregLoop,
                                                 __ubuf__ float* xFp32MainAddr = nullptr,
                                                 __ubuf__ float* xFp32TailAddr = nullptr)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16MainA, xFp16MainB, xFp16TailA, xFp16TailB;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainA, mainAddr + offset1);
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainB, mainAddr + offset2);
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16TailA, tailAddr + offset1);
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16TailB, tailAddr + offset2);
        Cast<float, half, castTraitB162B32>(mainA, xFp16MainA, pregLoop);
        Cast<float, half, castTraitB162B32>(mainB, xFp16MainB, pregLoop);
        Cast<float, half, castTraitB162B32>(tailA, xFp16TailA, pregLoop);
        Cast<float, half, castTraitB162B32>(tailB, xFp16TailB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MainAddr + offset1, mainA, pregLoop);
            StoreAlign(xFp32MainAddr + offset2, mainB, pregLoop);
            StoreAlign(xFp32TailAddr + offset1, tailA, pregLoop);
            StoreAlign(xFp32TailAddr + offset2, tailB, pregLoop);
        }
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBFp16MainA, xBFp16MainB, xBFp16TailA, xBFp16TailB;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainA, mainAddr + offset1);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainB, mainAddr + offset2);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16TailA, tailAddr + offset1);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16TailB, tailAddr + offset2);
        Cast<float, bfloat16_t, castTraitB162B32>(mainA, xBFp16MainA, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(mainB, xBFp16MainB, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(tailA, xBFp16TailA, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(tailB, xBFp16TailB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MainAddr + offset1, mainA, pregLoop);
            StoreAlign(xFp32MainAddr + offset2, mainB, pregLoop);
            StoreAlign(xFp32TailAddr + offset1, tailA, pregLoop);
            StoreAlign(xFp32TailAddr + offset2, tailB, pregLoop);
        }
    } else {
        LoadAlign(mainA, mainAddr + offset1);
        LoadAlign(mainB, mainAddr + offset2);
        LoadAlign(tailA, tailAddr + offset1);
        LoadAlign(tailB, tailAddr + offset2);
    }
    Mul(mainA, mainA, mainA, pregLoop);
    Mul(mainB, mainB, mainB, pregLoop);
    Mul(tailA, tailA, tailA, pregLoop);
    Mul(tailB, tailB, tailB, pregLoop);
}

template <typename T, bool SAVE_FP32>
__simd_callee__ inline void LoadSquareMasterTile(__ubuf__ T* masterAddr, uint16_t offset1, uint16_t offset2,
                                                 RegTensor<float>& mainA, RegTensor<float>& mainB, MaskReg& pregLoop,
                                                 __ubuf__ float* xFp32MasterAddr = nullptr)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16MainA, xFp16MainB;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainA, masterAddr + offset1);
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainB, masterAddr + offset2);
        Cast<float, half, castTraitB162B32>(mainA, xFp16MainA, pregLoop);
        Cast<float, half, castTraitB162B32>(mainB, xFp16MainB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MasterAddr + offset1, mainA, pregLoop);
            StoreAlign(xFp32MasterAddr + offset2, mainB, pregLoop);
        }
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBFp16MainA, xBFp16MainB;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainA, masterAddr + offset1);
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainB, masterAddr + offset2);
        Cast<float, bfloat16_t, castTraitB162B32>(mainA, xBFp16MainA, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(mainB, xBFp16MainB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MasterAddr + offset1, mainA, pregLoop);
            StoreAlign(xFp32MasterAddr + offset2, mainB, pregLoop);
        }
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
    } else {
        LoadAlign(mainA, masterAddr + offset1);
        LoadAlign(mainB, masterAddr + offset2);
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
    }
}

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由 rms_norm_regbase_common.h 的薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

__simd_vf__ inline void RmsNormComputeRstdVF(__ubuf__ float* rstdLocalAddr, uint32_t sreg, uint16_t repeatTimes,
                                             float avgFactor, float epsilon)
{
    RegTensor<float> vReg, srcReg, dstReg;
    MaskReg maskReg;
    for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
        maskReg = UpdateMask<float>(sreg);
        LoadAlign(srcReg, rstdLocalAddr + static_cast<uint32_t>(i * V_LENGTH));
        Muls(srcReg, srcReg, avgFactor, maskReg);
        Adds(dstReg, srcReg, epsilon, maskReg);
        Sqrt(vReg, dstReg, maskReg);
        Duplicate(srcReg, float(1.0), maskReg);
        Div(dstReg, srcReg, vReg, maskReg);
        StoreAlign(rstdLocalAddr + static_cast<uint32_t>(i * V_LENGTH), dstReg, maskReg);
    }
}

// yLocal = xLocal * rstd * gammaLocal，多行一次 VF
template <typename DX, typename DG, bool IS_GEMMA>
__simd_vf__ inline void RmsNormYMultiNVF(__ubuf__ float* xAddr1, __ubuf__ float* xAddr2, __ubuf__ DG* gammaAddr1,
                                         __ubuf__ DG* gammaAddr2, __ubuf__ float* rstdAddr, __ubuf__ DX* yAddr1,
                                         __ubuf__ DX* yAddr2, uint32_t calCount, uint16_t repeatTimes, uint32_t offset,
                                         uint32_t count, uint32_t curRows)
{
    if constexpr (!IsSameType<DX, float>::value && !IsSameType<DG, float>::value) {
        for (uint16_t row = 0; row < static_cast<uint16_t>(curRows); row++) {
            uint32_t sreg = (uint32_t)calCount;
            RegTensor<DX> yB16Reg1, yB16Reg2;
            RegTensor<DG> gammaReg1, gammaReg2;
            RegTensor<float> rstdReg;
            RegTensor<float> xReg1, dst1Reg, gammaFp32Reg1, yReg1;
            RegTensor<float> xReg2, dst2Reg, gammaFp32Reg2, yReg2;
            MaskReg pregMask;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + offset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                pregMask = UpdateMask<float>(sreg);
                LoadAlign(xReg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(xReg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign<DG, LoadDist::DIST_UNPACK_B16>(gammaReg1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign<DG, LoadDist::DIST_UNPACK_B16>(gammaReg2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
                GemmaWithOutFloat<DG, IS_GEMMA>(gammaReg1, gammaReg2, gammaFp32Reg1, gammaFp32Reg2, pregMask);
                Mul(dst1Reg, xReg1, rstdReg, pregMask);
                Mul(dst2Reg, xReg2, rstdReg, pregMask);
                Mul(yReg1, dst1Reg, gammaFp32Reg1, pregMask);
                Mul(yReg2, dst2Reg, gammaFp32Reg2, pregMask);
                Cast<DX, float, castTraitB322B16>(yB16Reg1, yReg1, pregMask);
                Cast<DX, float, castTraitB322B16>(yB16Reg2, yReg2, pregMask);
                StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg1,
                                                         pregMask);
                StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg2,
                                                         pregMask);
            }
            offset++;
            xAddr1 += count;
            xAddr2 += count;
            yAddr1 += count;
            yAddr2 += count;
        }
    } else if constexpr (!IsSameType<DX, float>::value and IsSameType<DG, float>::value) {
        for (uint16_t row = 0; row < static_cast<uint16_t>(curRows); row++) {
            uint32_t sreg = (uint32_t)calCount;
            RegTensor<DX> yB16Reg1, yB16Reg2;
            RegTensor<DG> gammaReg1, gammaReg2;
            RegTensor<float> rstdReg;
            RegTensor<float> xReg1, dst1Reg, yReg1;
            RegTensor<float> xReg2, dst2Reg, yReg2;
            MaskReg maskReg;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + offset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                LoadAlign(xReg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(xReg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
                GemmaWithFloat<DG, IS_GEMMA>(gammaAddr1, gammaAddr2, gammaReg1, gammaReg2, maskReg, i);
                Mul(dst1Reg, xReg1, rstdReg, maskReg);
                Mul(dst2Reg, xReg2, rstdReg, maskReg);
                Mul(yReg1, dst1Reg, gammaReg1, maskReg);
                Mul(yReg2, dst2Reg, gammaReg2, maskReg);
                Cast<DX, float, castTraitB322B16>(yB16Reg1, yReg1, maskReg);
                Cast<DX, float, castTraitB322B16>(yB16Reg2, yReg2, maskReg);
                StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg1,
                                                         maskReg);
                StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg2,
                                                         maskReg);
            }
            offset++;
            xAddr1 += count;
            xAddr2 += count;
            yAddr1 += count;
            yAddr2 += count;
        }
    } else {
        for (uint16_t row = 0; row < static_cast<uint16_t>(curRows); row++) {
            uint32_t sreg = (uint32_t)calCount;
            RegTensor<float> rstdReg;
            RegTensor<float> xReg1, gammaReg1, yReg1, vRegTmp1;
            RegTensor<float> xReg2, gammaReg2, yReg2, vRegTmp2;
            MaskReg maskReg;
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + offset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                LoadAlign(xReg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(xReg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
                GemmaWithFloat<DG, IS_GEMMA>(gammaAddr1, gammaAddr2, gammaReg1, gammaReg2, maskReg, i);
                Mul(vRegTmp1, xReg1, rstdReg, maskReg);
                Mul(vRegTmp2, xReg2, rstdReg, maskReg);
                Mul(yReg1, vRegTmp1, gammaReg1, maskReg);
                Mul(yReg2, vRegTmp2, gammaReg2, maskReg);
                StoreAlign(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yReg1, maskReg);
                StoreAlign(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yReg2, maskReg);
            }
            offset++;
            xAddr1 += count;
            xAddr2 += count;
            yAddr1 += count;
            yAddr2 += count;
        }
    }
}

// yLocal = xLocal * rstd * gammaLocal，单行
template <typename DX, typename DG, bool IS_GEMMA>
__simd_vf__ inline void RmsNormLatterYVF(__ubuf__ DX* xAddr1, __ubuf__ DX* xAddr2, __ubuf__ DG* gammaAddr1,
                                         __ubuf__ DG* gammaAddr2, __ubuf__ float* srcAddr2, __ubuf__ DX* yAddr1,
                                         __ubuf__ DX* yAddr2, uint32_t sreg, uint16_t repeatTimes, uint32_t offset)
{
    if constexpr (!IsSameType<DX, float>::value and !IsSameType<DG, float>::value) {
        RegTensor<DX> xB16Reg1, yB16Reg1, xB16Reg2, yB16Reg2;
        RegTensor<DG> gammaReg1, gammaReg2;
        RegTensor<float> rstdReg;
        RegTensor<float> xReg1, dst1Reg, gammaFp32Reg1, yReg1;
        RegTensor<float> xReg2, dst2Reg, gammaFp32Reg2, yReg2;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAlign<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign<DG, LoadDist::DIST_UNPACK_B16>(gammaReg1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign<DG, LoadDist::DIST_UNPACK_B16>(gammaReg2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            if constexpr (IS_GEMMA) {
                RegTensor<float> gammaTmp1, gammaTmp2;
                Cast<float, DG, castTraitB162B32>(gammaTmp1, gammaReg1, maskReg);
                Cast<float, DG, castTraitB162B32>(gammaTmp2, gammaReg2, maskReg);
                Adds(gammaFp32Reg1, gammaTmp1, 1.0f, maskReg);
                Adds(gammaFp32Reg2, gammaTmp2, 1.0f, maskReg);
            } else {
                Cast<float, DG, castTraitB162B32>(gammaFp32Reg1, gammaReg1, maskReg);
                Cast<float, DG, castTraitB162B32>(gammaFp32Reg2, gammaReg2, maskReg);
            }
            Cast<float, DX, castTraitB162B32>(xReg1, xB16Reg1, maskReg);
            Cast<float, DX, castTraitB162B32>(xReg2, xB16Reg2, maskReg);
            Mul(dst1Reg, xReg1, rstdReg, maskReg);
            Mul(dst2Reg, xReg2, rstdReg, maskReg);
            Mul(yReg1, dst1Reg, gammaFp32Reg1, maskReg);
            Mul(yReg2, dst2Reg, gammaFp32Reg2, maskReg);
            Cast<DX, float, castTraitB322B16>(yB16Reg1, yReg1, maskReg);
            Cast<DX, float, castTraitB322B16>(yB16Reg2, yReg2, maskReg);
            StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg1, maskReg);
            StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg2, maskReg);
        }
    } else if constexpr (!IsSameType<DX, float>::value and IsSameType<DG, float>::value) {
        RegTensor<DX> xB16Reg1, yB16Reg1, xB16Reg2, yB16Reg2;
        RegTensor<float> rstdReg;
        RegTensor<float> xReg1, dst1Reg, gammaFp32Reg1, yReg1;
        RegTensor<float> xReg2, dst2Reg, gammaFp32Reg2, yReg2;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAlign<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            if constexpr (IS_GEMMA) {
                RegTensor<float> gammaTmp1, gammaTmp2;
                LoadAlign(gammaTmp1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(gammaTmp2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
                Adds(gammaFp32Reg1, gammaTmp1, 1.0f, maskReg);
                Adds(gammaFp32Reg2, gammaTmp2, 1.0f, maskReg);
            } else {
                LoadAlign(gammaFp32Reg1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(gammaFp32Reg2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            }
            Cast<float, DX, castTraitB162B32>(xReg1, xB16Reg1, maskReg);
            Cast<float, DX, castTraitB162B32>(xReg2, xB16Reg2, maskReg);
            Mul(dst1Reg, xReg1, rstdReg, maskReg);
            Mul(dst2Reg, xReg2, rstdReg, maskReg);
            Mul(yReg1, dst1Reg, gammaFp32Reg1, maskReg);
            Mul(yReg2, dst2Reg, gammaFp32Reg2, maskReg);
            Cast<DX, float, castTraitB322B16>(yB16Reg1, yReg1, maskReg);
            Cast<DX, float, castTraitB322B16>(yB16Reg2, yReg2, maskReg);
            StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg1, maskReg);
            StoreAlign<DX, StoreDist::DIST_PACK_B32>(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yB16Reg2, maskReg);
        }
    } else {
        RegTensor<float> rstdReg;
        RegTensor<float> xReg1, gammaReg1, yReg1, vRegTmp1;
        RegTensor<float> xReg2, gammaReg2, yReg2, vRegTmp2;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAlign(xReg1, xAddr1 + static_cast<uint32_t>(i * V_LENGTH));
            LoadAlign(xReg2, xAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            if constexpr (IS_GEMMA) {
                RegTensor<float> gammaTmp1, gammaTmp2;
                LoadAlign(gammaTmp1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(gammaTmp2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
                Adds(gammaReg1, gammaTmp1, 1.0f, maskReg);
                Adds(gammaReg2, gammaTmp2, 1.0f, maskReg);
            } else {
                LoadAlign(gammaReg1, gammaAddr1 + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(gammaReg2, gammaAddr2 + static_cast<uint32_t>(i * V_LENGTH));
            }
            Mul(vRegTmp1, xReg1, rstdReg, maskReg);
            Mul(vRegTmp2, xReg2, rstdReg, maskReg);
            Mul(yReg1, vRegTmp1, gammaReg1, maskReg);
            Mul(yReg2, vRegTmp2, gammaReg2, maskReg);
            StoreAlign(yAddr1 + static_cast<uint32_t>(i * V_LENGTH), yReg1, maskReg);
            StoreAlign(yAddr2 + static_cast<uint32_t>(i * V_LENGTH), yReg2, maskReg);
        }
    }
}

__simd_vf__ inline void RmsNormComputeSumVF(__ubuf__ float* srcAddr, __ubuf__ float* dstAddr, uint32_t offset,
                                            uint32_t meanSreg)
{
    RegTensor<float> vReg, vMean;
    MaskReg pregLoop;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    {
        pregLoop = UpdateMask<float>(meanSreg);
        LoadAlign(vReg, srcAddr + 0);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, vReg, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
    }
}

template <typename T>
__simd_vf__ inline void RmsNormFormerV1MultiNVF(
    __ubuf__ T* mainAddr, __ubuf__ T* tailAddr, __ubuf__ T* masterAddr, __ubuf__ float* xFp32MainAddr,
    __ubuf__ float* xFp32TailAddr, __ubuf__ float* xFp32MasterAddr, __ubuf__ T* mainAddr1, __ubuf__ T* tailAddr1,
    __ubuf__ T* masterAddr1, __ubuf__ float* xFp32MainAddr1, __ubuf__ float* xFp32TailAddr1,
    __ubuf__ float* xFp32MasterAddr1, __ubuf__ float* workAddr, __ubuf__ float* rstdAddr, __ubuf__ float* workAddr1,
    __ubuf__ float* rstdAddr1, uint32_t remainTile, uint32_t masterTile, uint32_t mergeTile, uint32_t meanTile,
    uint16_t remainRepeats, uint16_t masterRepeats, uint16_t mergeRepeats, float avgFactor, float epsilon,
    uint32_t offset, uint32_t count, uint32_t curRows)
{
    for (uint16_t row = 0; row < static_cast<uint16_t>(curRows / 2); row++) {
        uint32_t remainSreg = remainTile;
        uint32_t masterSreg = masterTile;
        uint32_t mergeSreg = mergeTile;
        uint32_t meanSreg = meanTile;
        RegTensor<float> mainA, mainB, tailA, tailB, vMean, vDupReg, rstdReg;
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        uint32_t remainSreg1 = remainTile;
        uint32_t masterSreg1 = masterTile;
        uint32_t mergeSreg1 = mergeTile;
        uint32_t meanSreg1 = meanTile;
        RegTensor<float> mainA1, mainB1, tailA1, tailB1, vMean1, vDupReg1, rstdReg1;
        MaskReg pregMain1 = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge1 = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop1;

        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregLoop = UpdateMask<float>(remainSreg);
            LoadSquareRemainTile<T, true>(mainAddr, tailAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                          static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, tailA, tailB,
                                          pregLoop, xFp32MainAddr, xFp32TailAddr);
            Add(mainA, mainA, tailA, pregLoop);
            Add(mainB, mainB, tailB, pregLoop);
            Add(mainA, mainA, mainB, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
        }
        for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
            pregLoop = UpdateMask<float>(masterSreg);
            LoadSquareMasterTile<T, true>(masterAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                          static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, pregLoop,
                                          xFp32MasterAddr);
            Add(mainA, mainA, mainB, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vMean, pregMerge);
        }
        // unroll part
        for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
            pregLoop1 = UpdateMask<float>(remainSreg1);
            LoadSquareRemainTile<T, true>(mainAddr1, tailAddr1, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                          static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA1, mainB1, tailA1, tailB1,
                                          pregLoop1, xFp32MainAddr1, xFp32TailAddr1);
            Add(mainA1, mainA1, tailA1, pregLoop1);
            Add(mainB1, mainB1, tailB1, pregLoop1);
            Add(mainA1, mainA1, mainB1, pregLoop1);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
        }
        for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
            pregLoop1 = UpdateMask<float>(masterSreg1);
            LoadSquareMasterTile<T, true>(masterAddr1, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                          static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA1, mainB1, pregLoop1,
                                          xFp32MasterAddr1);
            Add(mainA1, mainA1, mainB1, pregLoop1);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + remainRepeats + i, vMean1, pregMerge1);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregLoop = UpdateMask<float>(mergeSreg);
            LoadAlign(mainA, workAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainB, workAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainA, mainA, mainB, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
        }
        // unroll part
        for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
            pregLoop1 = UpdateMask<float>(mergeSreg1);
            LoadAlign(mainA1, workAddr1 + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
            LoadAlign(mainB1, workAddr1 + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
            Add(mainA1, mainA1, mainB1, pregLoop1);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        {
            pregLoop = UpdateMask<float>(meanSreg);
            LoadAlign(mainA, workAddr + 0);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
            Muls(vMean, vMean, avgFactor, pregMerge);
            Adds(vMean, vMean, epsilon, pregMerge);
            Sqrt(vMean, vMean, pregMerge);
            Duplicate(vDupReg, float(1.0), pregMerge);
            Div(rstdReg, vDupReg, vMean, pregMerge);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr + offset, rstdReg, pregMerge);
        }
        // unroll part
        {
            pregLoop1 = UpdateMask<float>(meanSreg1);
            LoadAlign(mainA1, workAddr1 + 0);
            Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
            Muls(vMean1, vMean1, avgFactor, pregMerge1);
            Adds(vMean1, vMean1, epsilon, pregMerge1);
            Sqrt(vMean1, vMean1, pregMerge1);
            Duplicate(vDupReg1, float(1.0), pregMerge1);
            Div(rstdReg1, vDupReg1, vMean1, pregMerge1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr1 + offset, rstdReg1, pregMerge1);
        }
        offset += 1;
        mainAddr += int64_t(count);
        tailAddr += int64_t(count);
        masterAddr += int64_t(count);
        xFp32MainAddr += int64_t(count);
        xFp32TailAddr += int64_t(count);
        xFp32MasterAddr += int64_t(count);

        mainAddr1 += int64_t(count);
        tailAddr1 += int64_t(count);
        masterAddr1 += int64_t(count);
        xFp32MainAddr1 += int64_t(count);
        xFp32TailAddr1 += int64_t(count);
        xFp32MasterAddr1 += int64_t(count);
    }
}

template <typename T>
__simd_vf__ inline void RmsNormFormerV1MultiNTailVF(__ubuf__ T* mainAddr2, __ubuf__ T* tailAddr2,
                                                    __ubuf__ T* masterAddr2, __ubuf__ float* xFp32MainAddr2,
                                                    __ubuf__ float* xFp32TailAddr2, __ubuf__ float* xFp32MasterAddr2,
                                                    __ubuf__ float* workAddr1, __ubuf__ float* rstdAddr1,
                                                    uint32_t tailOffset, uint32_t remainTile, uint32_t masterTile,
                                                    uint32_t mergeTile, uint32_t meanTile, uint16_t remainRepeats,
                                                    uint16_t masterRepeats, uint16_t mergeRepeats, float avgFactor,
                                                    float epsilon)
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
        LoadSquareRemainTile<T, true>(mainAddr2, tailAddr2, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                      static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA1, mainB1, tailA1, tailB1,
                                      pregLoop1, xFp32MainAddr2, xFp32TailAddr2);
        Add(mainA1, mainA1, tailA1, pregLoop1);
        Add(mainB1, mainB1, tailB1, pregLoop1);
        Add(mainA1, mainA1, mainB1, pregLoop1);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
    }
    for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
        pregLoop1 = UpdateMask<float>(masterSreg1);
        LoadSquareMasterTile<T, true>(masterAddr2, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                      static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA1, mainB1, pregLoop1,
                                      xFp32MasterAddr2);
        Add(mainA1, mainA1, mainB1, pregLoop1);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + remainRepeats + i, vMean1, pregMerge1);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
        pregLoop1 = UpdateMask<float>(mergeSreg1);
        LoadAlign(mainA1, workAddr1 + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(mainB1, workAddr1 + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
        Add(mainA1, mainA1, mainB1, pregLoop1);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr1 + i, vMean1, pregMerge1);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    {
        pregLoop1 = UpdateMask<float>(meanSreg1);
        LoadAlign(mainA1, workAddr1 + 0);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean1, mainA1, pregLoop1);
        Muls(vMean1, vMean1, avgFactor, pregMerge1);
        Adds(vMean1, vMean1, epsilon, pregMerge1);
        Sqrt(vMean1, vMean1, pregMerge1);
        Duplicate(vDupReg1, float(1.0), pregMerge1);
        Div(rstdReg1, vDupReg1, vMean1, pregMerge1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr1 + tailOffset, rstdReg1, pregMerge1);
    }
}

template <typename T>
__simd_vf__ inline void RmsNormFormerV2VF(__ubuf__ T* mainAddr, __ubuf__ T* tailAddr, __ubuf__ T* masterAddr,
                                          __ubuf__ float* workAddr, __ubuf__ float* dstAddr, uint32_t remainSreg,
                                          uint32_t masterSreg, uint32_t mergeSreg, uint32_t meanSreg,
                                          uint16_t remainRepeats, uint16_t masterRepeats, uint16_t mergeRepeats,
                                          uint32_t offset)
{
    RegTensor<float> mainA, mainB, tailA, tailB, vMean, vDupReg, rstdReg;
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    for (uint16_t i = 0; i < (uint16_t)remainRepeats; ++i) {
        pregLoop = UpdateMask<float>(remainSreg);
        LoadSquareRemainTile<T, false>(mainAddr, tailAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                       static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, tailA, tailB,
                                       pregLoop);
        Add(mainA, mainA, tailA, pregLoop);
        Add(mainB, mainB, tailB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
    }
    for (uint16_t i = 0; i < (uint16_t)masterRepeats; ++i) {
        pregLoop = UpdateMask<float>(masterSreg);
        LoadSquareMasterTile<T, false>(masterAddr, static_cast<uint32_t>((i * 2 + 0) * V_LENGTH),
                                       static_cast<uint32_t>((i * 2 + 1) * V_LENGTH), mainA, mainB, pregLoop);
        Add(mainA, mainA, mainB, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + remainRepeats + i, vMean, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < (uint16_t)mergeRepeats; ++i) {
        pregLoop = UpdateMask<float>(mergeSreg);
        LoadAlign(mainA, workAddr + static_cast<uint32_t>((i * 2 + 0) * V_LENGTH));
        LoadAlign(mainB, workAddr + static_cast<uint32_t>((i * 2 + 1) * V_LENGTH));
        Add(mainA, mainA, mainB, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr + i, vMean, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    {
        pregLoop = UpdateMask<float>(meanSreg);
        LoadAlign(mainA, workAddr + 0);
        Reduce<AscendC::Reg::ReduceType::SUM>(vMean, mainA, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstAddr + offset, vMean, pregMerge);
    }
}

template <typename DX, typename DG, bool IS_GEMMA>
__simd_vf__ inline void RmsNormPerfComputeYVF(__ubuf__ DX* xLocalAddr, __ubuf__ DG* gammaLocalUbAddr,
                                              __ubuf__ float* rstdLocalUbAddr, __ubuf__ DX* yLocalUbAddr,
                                              uint32_t numCol, uint32_t colNumAlign, uint32_t VectorLenB32,
                                              uint16_t curAloops, uint16_t colLoops)
{
    RegTensor<float> RstdReg;
    RegTensor<float> gammaReg;

    RegTensor<float> xReg;
    RegTensor<float> mul1Reg;
    RegTensor<float> mul2Reg;

    for (uint16_t i = 0; i < curAloops; i++) {
        uint32_t sregElewiseNum = numCol;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdLocalUbAddr + i);
        for (uint16_t j = 0; j < colLoops; j++) {
            MaskReg pregCurLoop = UpdateMask<float>(sregElewiseNum);
            NormCommon::LoadRegForDtypeCallee(xLocalAddr, xReg, pregCurLoop,
                                              static_cast<uint32_t>(i * colNumAlign + j * VectorLenB32));
            Mul(mul1Reg, xReg, RstdReg, pregCurLoop);
            NormCommon::LoadRegForDtypeCallee(gammaLocalUbAddr, gammaReg, pregCurLoop,
                                              static_cast<uint32_t>(j * VectorLenB32));
            if constexpr (IS_GEMMA) {
                RegTensor<float> gammaAddReg;
                Adds(gammaAddReg, gammaReg, 1.0f, pregCurLoop);
                Mul(mul2Reg, mul1Reg, gammaAddReg, pregCurLoop);
            } else {
                Mul(mul2Reg, mul1Reg, gammaReg, pregCurLoop);
            }
            NormCommon::StoreRegForDtypeCallee(yLocalUbAddr, mul2Reg, pregCurLoop,
                                               static_cast<uint32_t>(i * colNumAlign + j * VectorLenB32));
        }
    }
}

} // namespace RmsNorm

#endif // RMS_NORM_VF_H_
