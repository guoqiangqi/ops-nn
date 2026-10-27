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

} // namespace AddRmsNorm

#endif // ADD_RMS_NORM_VF_H_
