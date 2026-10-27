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
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainA, mainAddr + static_cast<uint32_t>(offset1));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainB, mainAddr + static_cast<uint32_t>(offset2));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16TailA, tailAddr + static_cast<uint32_t>(offset1));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16TailB, tailAddr + static_cast<uint32_t>(offset2));
        Cast<float, half, castTraitB162B32>(mainA, xFp16MainA, pregLoop);
        Cast<float, half, castTraitB162B32>(mainB, xFp16MainB, pregLoop);
        Cast<float, half, castTraitB162B32>(tailA, xFp16TailA, pregLoop);
        Cast<float, half, castTraitB162B32>(tailB, xFp16TailB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MainAddr + static_cast<uint32_t>(offset1), mainA, pregLoop);
            StoreAlign(xFp32MainAddr + static_cast<uint32_t>(offset2), mainB, pregLoop);
            StoreAlign(xFp32TailAddr + static_cast<uint32_t>(offset1), tailA, pregLoop);
            StoreAlign(xFp32TailAddr + static_cast<uint32_t>(offset2), tailB, pregLoop);
        }
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBFp16MainA, xBFp16MainB, xBFp16TailA, xBFp16TailB;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainA, mainAddr + static_cast<uint32_t>(offset1));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainB, mainAddr + static_cast<uint32_t>(offset2));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16TailA, tailAddr + static_cast<uint32_t>(offset1));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16TailB, tailAddr + static_cast<uint32_t>(offset2));
        Cast<float, bfloat16_t, castTraitB162B32>(mainA, xBFp16MainA, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(mainB, xBFp16MainB, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(tailA, xBFp16TailA, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(tailB, xBFp16TailB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MainAddr + static_cast<uint32_t>(offset1), mainA, pregLoop);
            StoreAlign(xFp32MainAddr + static_cast<uint32_t>(offset2), mainB, pregLoop);
            StoreAlign(xFp32TailAddr + static_cast<uint32_t>(offset1), tailA, pregLoop);
            StoreAlign(xFp32TailAddr + static_cast<uint32_t>(offset2), tailB, pregLoop);
        }
    } else {
        LoadAlign(mainA, mainAddr + static_cast<uint32_t>(offset1));
        LoadAlign(mainB, mainAddr + static_cast<uint32_t>(offset2));
        LoadAlign(tailA, tailAddr + static_cast<uint32_t>(offset1));
        LoadAlign(tailB, tailAddr + static_cast<uint32_t>(offset2));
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
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainA, masterAddr + static_cast<uint32_t>(offset1));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16MainB, masterAddr + static_cast<uint32_t>(offset2));
        Cast<float, half, castTraitB162B32>(mainA, xFp16MainA, pregLoop);
        Cast<float, half, castTraitB162B32>(mainB, xFp16MainB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MasterAddr + static_cast<uint32_t>(offset1), mainA, pregLoop);
            StoreAlign(xFp32MasterAddr + static_cast<uint32_t>(offset2), mainB, pregLoop);
        }
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBFp16MainA, xBFp16MainB;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainA, masterAddr + static_cast<uint32_t>(offset1));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBFp16MainB, masterAddr + static_cast<uint32_t>(offset2));
        Cast<float, bfloat16_t, castTraitB162B32>(mainA, xBFp16MainA, pregLoop);
        Cast<float, bfloat16_t, castTraitB162B32>(mainB, xBFp16MainB, pregLoop);
        if constexpr (SAVE_FP32) {
            StoreAlign(xFp32MasterAddr + static_cast<uint32_t>(offset1), mainA, pregLoop);
            StoreAlign(xFp32MasterAddr + static_cast<uint32_t>(offset2), mainB, pregLoop);
        }
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
    } else {
        LoadAlign(mainA, masterAddr + static_cast<uint32_t>(offset1));
        LoadAlign(mainB, masterAddr + static_cast<uint32_t>(offset2));
        Mul(mainA, mainA, mainA, pregLoop);
        Mul(mainB, mainB, mainB, pregLoop);
    }
}

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由 rms_norm_regbase_common.h 的薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

} // namespace RmsNorm

#endif // RMS_NORM_VF_H_
