/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/*!
 * \file add_rms_norm_vf.h
 * \brief AddRmsNorm 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef ADD_RMS_NORM_VF_H_
#define ADD_RMS_NORM_VF_H_

#include "../add_rms_norm_regbase_common.h"
#include "kernel_operator.h"
namespace AddRmsNorm {
using AscendC::Reg::Cast;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::Mul;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
using namespace AscendC;
using namespace NormCommon;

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
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
            LoadAlign(xB32Reg1, xAddr1, arOff0);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
            LoadAlign(xB32Reg2, xAddr2, arOff1);
            AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(gammaReg1, gammaAddr1, arOff2);
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            LoadAlign<T, LoadDist::DIST_UNPACK_B16>(gammaReg2, gammaAddr2, arOff3);
            Cast<float, T, castTraitB162B32>(gammaFp32Reg1, gammaReg1, maskReg);
            Cast<float, T, castTraitB162B32>(gammaFp32Reg2, gammaReg2, maskReg);
            Mul(dst1Reg, xB32Reg1, rstdReg, maskReg);
            Mul(dst2Reg, xB32Reg2, rstdReg, maskReg);
            Mul(yReg1, dst1Reg, gammaFp32Reg1, maskReg);
            Mul(yReg2, dst2Reg, gammaFp32Reg2, maskReg);
            Cast<T, float, castTraitB322B16>(yB16Reg1, yReg1, maskReg);
            Cast<T, float, castTraitB322B16>(yB16Reg2, yReg2, maskReg);
            AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(yAddr1, yB16Reg1, arOff4, maskReg);
            AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(yAddr2, yB16Reg2, arOff5, maskReg);
            // outX
            Cast<T, float, castTraitB322B16>(xout16Reg1, xB32Reg1, maskReg);
            Cast<T, float, castTraitB322B16>(xout16Reg2, xB32Reg2, maskReg);
            AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(xOutAddr1, xout16Reg1, arOff6, maskReg);

            AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign<T, StoreDist::DIST_PACK_B32>(xOutAddr2, xout16Reg2, arOff7, maskReg);
        }
    } else if constexpr (IsSameType<T, float>::value) {
        RegTensor<float> rstdReg;
        RegTensor<float> xReg1, gammaReg1, yReg1, vRegTmp1;
        RegTensor<float> xReg2, gammaReg2, yReg2, vRegTmp2;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, srcAddr2 + offset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
            LoadAlign(xReg1, xAddr1, arOff8);
            AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, V_LENGTH);
            LoadAlign(xReg2, xAddr2, arOff9);
            AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            LoadAlign(gammaReg1, gammaAddr1, arOff10);
            AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            LoadAlign(gammaReg2, gammaAddr2, arOff11);
            Mul(vRegTmp1, xReg1, rstdReg, maskReg);
            Mul(vRegTmp2, xReg2, rstdReg, maskReg);
            Mul(yReg1, vRegTmp1, gammaReg1, maskReg);
            Mul(yReg2, vRegTmp2, gammaReg2, maskReg);
            AscendC::Reg::AddrReg arOff12 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign(yAddr1, yReg1, arOff12, maskReg);
            AscendC::Reg::AddrReg arOff13 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign(yAddr2, yReg2, arOff13, maskReg);
            // outX
            AscendC::Reg::AddrReg arOff14 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign(xOutAddr1, xReg1, arOff14, maskReg);
            AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<T>(i, V_LENGTH);
            StoreAlign(xOutAddr2, xReg2, arOff15, maskReg);
        }
    }
}

} // namespace AddRmsNorm

#endif // ADD_RMS_NORM_VF_H_
