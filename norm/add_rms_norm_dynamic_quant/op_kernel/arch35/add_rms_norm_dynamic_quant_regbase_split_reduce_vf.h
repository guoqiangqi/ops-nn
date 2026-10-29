/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPLIT_REDUCE_VF_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SPLIT_REDUCE_VF_H_

#include "add_rms_norm_dynamic_quant_regbase_common.h"

namespace AddRmsNormDynamicQuant {

// Keep the same division and conversion chain as ComputeY, without an FP32 UB round trip.
template <typename T_Y>
__aicore__ inline void StoreSplitQuantVF(__ubuf__ YCopyDtype<T_Y>* dst, RegTensor<float>& value,
                                         RegTensor<float>& scale, MaskReg& mask, uint16_t idx)
{
    RegTensor<float> rounded;
    RegTensor<half> halfValue;
    RegTensor<YCopyDtype<T_Y>> result;
    Div(value, value, scale, mask);
    if constexpr (IsSameType<T_Y, int8_t>::value) {
        Truncate<float, RoundMode::CAST_RINT>(rounded, value, mask);
        Cast<half, float, castTraitFp322Fp16>(halfValue, rounded, mask);
        Cast<T_Y, half, castTraitFp162Int8>(result, halfValue, mask);
        StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(dst + idx * V_LENGTH, result, mask);
    } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
        Cast<T_Y, float, castTraitFp322Fp8>(result, value, mask);
        StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(dst + idx * V_LENGTH, result, mask);
    } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
        Cast<T_Y, float, castTraitFp322Hifp8>(result, value, mask);
        StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(dst + idx * V_LENGTH, result, mask);
    } else if constexpr (IsSameType<T_Y, int4b_t>::value) {
        RegTensor<int16_t> int16Value;
        RegTensor<uint16_t> packed;
        RegTensor<uint8_t> int4Value;
        MaskReg halfMask = CreateMask<float, MaskPattern::H>();
        Cast<int16_t, float, castTraitFp322Int16>(int16Value, value, mask);
        Cast<half, int16_t, castTraitInt162Half>(halfValue, int16Value, mask);
        Pack(packed, (RegTensor<uint32_t>&)halfValue);
        Cast<int4x2_t, half, castTraitF162I8>((RegTensor<int4x2_t>&)int4Value, (RegTensor<half>&)packed, mask);
        StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(dst + idx * V_LENGTH / 2, int4Value, halfMask);
    }
}

template <typename T_X>
__aicore__ inline void RecomputeSplitResidual(LocalTensor<float>& residual, LocalTensor<T_X>& x1, LocalTensor<T_X>& x2,
                                              uint32_t count)
{
    auto dst = (__ubuf__ float*)residual.GetPhyAddr();
    auto src1 = (__ubuf__ T_X*)x1.GetPhyAddr();
    auto src2 = (__ubuf__ T_X*)x2.GetPhyAddr();
    uint16_t repeats = CeilDivision(count, V_LENGTH);
    __VEC_SCOPE__
    {
        RegTensor<float> a, b;
        for (uint16_t idx = 0; idx < repeats; idx++) {
            MaskReg mask = UpdateMask<float>(count);
            NormCommon::LoadCastRegVF(a, src1, idx, mask);
            NormCommon::LoadCastRegVF(b, src2, idx, mask);
            Add(a, a, b, mask);
            StoreAlign<float>(dst + idx * V_LENGTH, a, mask);
        }
    }
}

// Select optional inputs before entering the vector loop. Both quantized outputs share normalization.
template <typename T_X, typename T_Y, bool FINAL_PASS, bool Y3_MODE, bool Y4_MODE, bool DUAL_OUT, bool CACHE_QUANT,
          bool FUSED_ADD, bool HAS_BETA, bool HAS_SMOOTH1, bool HAS_SMOOTH2>
__aicore__ inline void ComputeSplitQuant(LocalTensor<float>& residual, LocalTensor<float>& rstd,
                                         LocalTensor<T_X>& gamma, LocalTensor<T_X>& beta, LocalTensor<T_X>& smooth1,
                                         LocalTensor<T_X>& smooth2, LocalTensor<float>& scale1,
                                         LocalTensor<float>& scale2, LocalTensor<YCopyDtype<T_Y>>& y1,
                                         LocalTensor<YCopyDtype<T_Y>>& y2, LocalTensor<float>& y3, LocalTensor<T_X>& y4,
                                         uint32_t count, LocalTensor<T_X>& x1, LocalTensor<T_X>& x2)
{
    auto xAddr = (__ubuf__ float*)residual.GetPhyAddr();
    auto rAddr = (__ubuf__ float*)rstd.GetPhyAddr();
    __ubuf__ T_X* x1Addr = nullptr;
    __ubuf__ T_X* x2Addr = nullptr;
    if constexpr (FUSED_ADD) {
        x1Addr = (__ubuf__ T_X*)x1.GetPhyAddr();
        x2Addr = (__ubuf__ T_X*)x2.GetPhyAddr();
    }
    auto gammaAddr = (__ubuf__ T_X*)gamma.GetPhyAddr();
    __ubuf__ T_X* betaAddr = nullptr;
    __ubuf__ T_X* smooth1Addr = nullptr;
    __ubuf__ T_X* smooth2Addr = nullptr;
    if constexpr (HAS_BETA) {
        betaAddr = (__ubuf__ T_X*)beta.GetPhyAddr();
    }
    if constexpr (HAS_SMOOTH1) {
        smooth1Addr = (__ubuf__ T_X*)smooth1.GetPhyAddr();
    }
    if constexpr (DUAL_OUT && HAS_SMOOTH2) {
        smooth2Addr = (__ubuf__ T_X*)smooth2.GetPhyAddr();
    }
    auto scale1Addr = (__ubuf__ float*)scale1.GetPhyAddr();
    __ubuf__ float* scale2Addr = nullptr;
    __ubuf__ YCopyDtype<T_Y>* y1Addr = nullptr;
    __ubuf__ YCopyDtype<T_Y>* y2Addr = nullptr;
    __ubuf__ float* y3Addr = nullptr;
    __ubuf__ T_X* y4Addr = nullptr;
    if constexpr (DUAL_OUT) {
        scale2Addr = (__ubuf__ float*)scale2.GetPhyAddr();
    }
    if constexpr (FINAL_PASS) {
        y1Addr = (__ubuf__ YCopyDtype<T_Y>*)y1.GetPhyAddr();
        if constexpr (DUAL_OUT) {
            y2Addr = (__ubuf__ YCopyDtype<T_Y>*)y2.GetPhyAddr();
        }
    } else {
        if constexpr (Y3_MODE) {
            y3Addr = (__ubuf__ float*)y3.GetPhyAddr();
        }
        if constexpr (Y4_MODE) {
            y4Addr = (__ubuf__ T_X*)y4.GetPhyAddr();
        }
    }
    uint16_t repeats = CeilDivision(count, V_LENGTH);
    __VEC_SCOPE__
    {
        RegTensor<float> x, x2Reg, r, g, b, s, value, scale1Reg, scale2Reg, max1Reg, max2Reg;
        MaskReg full = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        LoadAlign<float, LoadDist::DIST_BRC_B32>(r, rAddr);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(scale1Reg, scale1Addr);
        if constexpr (DUAL_OUT) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(scale2Reg, scale2Addr);
        }
        if constexpr (!FINAL_PASS) {
            Duplicate(max1Reg, static_cast<float>(-INFINITY), full);
            if constexpr (DUAL_OUT) {
                Duplicate(max2Reg, static_cast<float>(-INFINITY), full);
            }
        }
        for (uint16_t idx = 0; idx < repeats; idx++) {
            MaskReg mask = UpdateMask<float>(count);
            if constexpr (FUSED_ADD) {
                NormCommon::LoadCastRegVF(x, x1Addr, idx, mask);
                NormCommon::LoadCastRegVF(x2Reg, x2Addr, idx, mask);
                Add(x, x, x2Reg, mask);
            } else {
                LoadAlign<float>(x, xAddr + idx * V_LENGTH);
            }
            NormCommon::LoadCastRegVF(g, gammaAddr, idx, mask);
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVF(b, betaAddr, idx, mask);
            }
            Mul(x, x, r, mask);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (HAS_BETA && !Y3_MODE && !Y4_MODE) {
                MulDstAdd<float, MaskMergeMode::ZEROING>(x, g, b, mask);
            } else
#endif
            {
                Mul(x, x, g, mask);
                if constexpr (!FINAL_PASS && Y3_MODE) {
                    StoreRegForDtype<float>(y3Addr, x, mask, idx * V_LENGTH);
                }
                if constexpr (!FINAL_PASS && Y4_MODE) {
                    StoreRegForDtype<T_X>(y4Addr, x, mask, idx * V_LENGTH);
                }
                if constexpr (HAS_BETA) {
                    Add(x, x, b, mask);
                }
            }
            if constexpr (HAS_SMOOTH1) {
                NormCommon::LoadCastRegVF(s, smooth1Addr, idx, mask);
                Mul(value, x, s, mask);
            } else {
                Move(value, x);
            }
            if constexpr (FINAL_PASS) {
                StoreSplitQuantVF<T_Y>(y1Addr, value, scale1Reg, mask, idx);
            } else {
                if constexpr (CACHE_QUANT) {
                    // The FP32 residual at this offset has been consumed by the only active output.
                    StoreAlign<float>(xAddr + idx * V_LENGTH, value, mask);
                }
                Abs(value, value, mask);
                Max(max1Reg, max1Reg, value, full);
            }
            if constexpr (DUAL_OUT) {
                if constexpr (HAS_SMOOTH2) {
                    NormCommon::LoadCastRegVF(s, smooth2Addr, idx, mask);
                    Mul(value, x, s, mask);
                } else {
                    Move(value, x);
                }
                if constexpr (FINAL_PASS) {
                    StoreSplitQuantVF<T_Y>(y2Addr, value, scale2Reg, mask, idx);
                } else {
                    Abs(value, value, mask);
                    Max(max2Reg, max2Reg, value, full);
                }
            }
        }
        if constexpr (!FINAL_PASS) {
            Reduce<AscendC::Reg::ReduceType::MAX>(max1Reg, max1Reg, full);
            Max(max1Reg, max1Reg, scale1Reg, one);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scale1Addr, max1Reg, one);
            if constexpr (DUAL_OUT) {
                Reduce<AscendC::Reg::ReduceType::MAX>(max2Reg, max2Reg, full);
                Max(max2Reg, max2Reg, scale2Reg, one);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scale2Addr, max2Reg, one);
            }
        }
    }
}

} // namespace AddRmsNormDynamicQuant
#endif
