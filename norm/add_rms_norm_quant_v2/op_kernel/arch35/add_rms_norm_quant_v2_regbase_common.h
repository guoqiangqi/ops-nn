/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_RMS_NORM_QUANT_V2_REGBASE_COMMON_H_
#define ADD_RMS_NORM_QUANT_V2_REGBASE_COMMON_H_

#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"
#include "../../add_rms_norm_quant/arch35/add_rms_norm_quant_regbase_common.h"



namespace AddRmsNormQuantV2 {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using RmsNorm::GetOverflowMode;
using RmsNorm::SetOverflowMode;
using RmsNorm::castTraitFp322Fp8;
using RmsNorm::castTraitFp322Hifp8;
using RmsNorm::CopyInX;
using RmsNorm::CopyOutX;
using RmsNorm::CopyOutY;
using RmsNorm::YCopyOutImpl;

constexpr uint64_t ALIGN_512_FACTOR = 512;
constexpr uint64_t ALIGN_32_FACTOR = 32;
constexpr uint64_t BLOCK_SIZE = 32;
constexpr uint64_t B32_BLOCK_NUM = 8;
constexpr uint64_t B8_BLOCK_NUM = 32;
constexpr int32_t CONST_FACTOR_2 = 2;
constexpr uint32_t SUM_COUNT = 2;
constexpr int32_t VL_SIZE = GetVRegSize();
constexpr int32_t V_LENGTH = (VL_SIZE / sizeof(float));

constexpr AscendC::MicroAPI::CastTrait castTraitF162F32 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN,
};
constexpr AscendC::MicroAPI::CastTrait castTraitFp322Int32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::MicroAPI::CastTrait castTraitInt322Fp32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::MicroAPI::CastTrait castTraitFp322Fp16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::MicroAPI::CastTrait castTraitFp162Int8 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC,
};

template <
    typename T_X, typename T_Y, typename T_SCALES = float, typename T_ZEROPOINTS = float, bool HAS_SCALES = true,
    bool HAS_ZEROPOINTS = false, bool HAS_BETA = false, bool DIV_MODE = true>
__aicore__ inline void ComputeY(
    LocalTensor<T_Y>& yLocal, LocalTensor<T_X>& xLocal, LocalTensor<float>& rstdLocal, LocalTensor<T_X>& gammaLocal,
    LocalTensor<T_X>& betaLocal, LocalTensor<T_SCALES>& scalesLocal, LocalTensor<T_ZEROPOINTS>& zeroPointsLocal, uint32_t rstdOffset, uint32_t count)
{
    uint32_t sreg = (uint32_t)count;
    uint16_t repeatTimes = CeilDivision(count, V_LENGTH);
    __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
    __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __local_mem__ T_X* gammaAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
    __local_mem__ T_X* betaAddr;
    if constexpr (HAS_BETA) { betaAddr = (__ubuf__ T_X*)betaLocal.GetPhyAddr(); }
    __local_mem__ T_SCALES* scalesAddr = (__ubuf__ T_SCALES*)scalesLocal.GetPhyAddr();
    __local_mem__ T_ZEROPOINTS* zeroPointsAddr = (__ubuf__ T_ZEROPOINTS*)zeroPointsLocal.GetPhyAddr();
    __local_mem__ T_Y* yAddr = (__ubuf__ T_Y*)yLocal.GetPhyAddr();

    if constexpr (IsSameType<T_X, float>::value) {
        __VEC_SCOPE__ {
            RegTensor<float> xReg, rstdReg, gammaReg, betaReg, scalesReg, zeroPointsReg;
            RegTensor<int32_t> yRegInt32; RegTensor<half> yRegFp16; RegTensor<T_Y> yReg; MaskReg maskReg;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                DataCopy(xReg, xAddr + i * V_LENGTH); DataCopy(gammaReg, gammaAddr + i * V_LENGTH);
                if constexpr (HAS_BETA) { DataCopy(betaReg, betaAddr + i * V_LENGTH); }
                if constexpr (HAS_SCALES) { DataCopy(scalesReg, scalesAddr + i * V_LENGTH); }
                if constexpr (HAS_ZEROPOINTS) { DataCopy(zeroPointsReg, zeroPointsAddr + i * V_LENGTH); }
                Mul(xReg, xReg, rstdReg, maskReg); Mul(xReg, xReg, gammaReg, maskReg);
                if constexpr (HAS_BETA) { Add(xReg, xReg, betaReg, maskReg); }
                if constexpr (HAS_SCALES) { if constexpr (DIV_MODE) { Div(xReg, xReg, scalesReg, maskReg); } else { Mul(xReg, xReg, scalesReg, maskReg); } }
                if constexpr (HAS_ZEROPOINTS) { Add(xReg, xReg, zeroPointsReg, maskReg); }
                if constexpr (IsSameType<T_Y, int8_t>::value) {
                    Cast<int32_t, float, castTraitFp322Int32>(yRegInt32, xReg, maskReg);
                    Cast<float, int32_t, castTraitInt322Fp32>(xReg, yRegInt32, maskReg);
                    Cast<half, float, castTraitFp322Fp16>(yRegFp16, xReg, maskReg);
                    Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
                } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                    Cast<T_Y, float, castTraitFp322Fp8>(yReg, xReg, maskReg);
                } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                    Cast<T_Y, float, castTraitFp322Hifp8>(yReg, xReg, maskReg);
                }
                DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + i * V_LENGTH, yReg, maskReg);
            }
        }
    } else {
        __VEC_SCOPE__ {
            RegTensor<T_X> xReg, gammaReg, betaReg;
            RegTensor<T_SCALES> scalesReg; RegTensor<T_ZEROPOINTS> zeroPointsReg;
            RegTensor<float> rstdReg, xRegFp32, gammaRegFp32, betaRegFp32, scalesRegFp32, zeroPointsRegFp32;
            RegTensor<int32_t> yRegInt32; RegTensor<half> yRegFp16; RegTensor<T_Y> yReg; MaskReg maskReg;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * V_LENGTH);
                DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + i * V_LENGTH);
                if constexpr (HAS_BETA) { DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(betaReg, betaAddr + i * V_LENGTH); }
                if constexpr (HAS_SCALES) {
                    if constexpr (IsSameType<T_SCALES, float>::value) { DataCopy(scalesRegFp32, scalesAddr + i * V_LENGTH); }
                    else { DataCopy<T_SCALES, LoadDist::DIST_UNPACK_B16>(scalesReg, scalesAddr + i * V_LENGTH); }
                }
                if constexpr (HAS_ZEROPOINTS) {
                    if constexpr (IsSameType<T_ZEROPOINTS, float>::value) { DataCopy(zeroPointsRegFp32, zeroPointsAddr + i * V_LENGTH); }
                    else if constexpr (IsSameType<T_ZEROPOINTS, int32_t>::value) { DataCopy(zeroPointsReg, zeroPointsAddr + i * V_LENGTH); }
                    else { DataCopy<T_ZEROPOINTS, LoadDist::DIST_UNPACK_B16>(zeroPointsReg, zeroPointsAddr + i * V_LENGTH); }
                }
                Cast<float, T_X, NormCommon::castTraitB162B32>(xRegFp32, xReg, maskReg);
                Cast<float, T_X, NormCommon::castTraitB162B32>(gammaRegFp32, gammaReg, maskReg);
                if constexpr (HAS_BETA) { Cast<float, T_X, NormCommon::castTraitB162B32>(betaRegFp32, betaReg, maskReg); }
                if constexpr (!IsSameType<T_SCALES, float>::value && HAS_SCALES) { Cast<float, T_SCALES, NormCommon::castTraitB162B32>(scalesRegFp32, scalesReg, maskReg); }
                if constexpr (HAS_ZEROPOINTS) {
                    if constexpr (IsSameType<T_ZEROPOINTS, int32_t>::value) { Cast<float, T_ZEROPOINTS, castTraitInt322Fp32>(zeroPointsRegFp32, zeroPointsReg, maskReg); }
                    else { Cast<float, T_ZEROPOINTS, NormCommon::castTraitB162B32>(zeroPointsRegFp32, zeroPointsReg, maskReg); }
                }
                Mul(xRegFp32, xRegFp32, rstdReg, maskReg); Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                if constexpr (HAS_BETA) { Add(xRegFp32, xRegFp32, betaRegFp32, maskReg); }
                if constexpr (HAS_SCALES) { if constexpr (DIV_MODE) { Div(xRegFp32, xRegFp32, scalesRegFp32, maskReg); } else { Mul(xRegFp32, xRegFp32, scalesRegFp32, maskReg); } }
                if constexpr (HAS_ZEROPOINTS) { Add(xRegFp32, xRegFp32, zeroPointsRegFp32, maskReg); }
                if constexpr (IsSameType<T_Y, int8_t>::value) {
                    Cast<int32_t, float, castTraitFp322Int32>(yRegInt32, xRegFp32, maskReg);
                    Cast<float, int32_t, castTraitInt322Fp32>(xRegFp32, yRegInt32, maskReg);
                    Cast<half, float, castTraitFp322Fp16>(yRegFp16, xRegFp32, maskReg);
                    Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
                } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                    Cast<T_Y, float, castTraitFp322Fp8>(yReg, xRegFp32, maskReg);
                } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                    Cast<T_Y, float, castTraitFp322Hifp8>(yReg, xRegFp32, maskReg);
                }
                DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + i * V_LENGTH, yReg, maskReg);
            }
        }
    }
}

template <typename T_X>
__aicore__ inline void CopyOutResOut(
    GlobalTensor<T_X>& resOutGm, TQue<QuePosition::VECOUT, 1>& outQueueResOut,
    uint64_t gmOffset, uint64_t numN)
{
    LocalTensor<T_X> resOutLocal = outQueueResOut.DeQue<T_X>();
    RmsNorm::DataCopyImpl<T_X>(resOutGm[gmOffset], resOutLocal, 1, numN);
    outQueueResOut.FreeTensor(resOutLocal);
}

template <typename T_X>
__aicore__ inline void CopyOutResOutMultiRow(
    GlobalTensor<T_X>& resOutGm, TQue<QuePosition::VECOUT, 1>& outQueueResOut,
    uint64_t offset, uint32_t realM, uint64_t baseN)
{
    LocalTensor<T_X> resOutLocal = outQueueResOut.DeQue<T_X>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(realM), static_cast<uint32_t>(baseN * sizeof(T_X)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0), 0};
    DataCopyPad(resOutGm[offset], resOutLocal, copyParams);
    outQueueResOut.FreeTensor(resOutLocal);
}

} // namespace AddRmsNormQuantV2
#endif // ADD_RMS_NORM_QUANT_V2_REGBASE_COMMON_H_
