/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file add_rms_norm_dynamic_mx_quant_common.h
 * \brief
 */
#ifndef ADD_RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H
#define ADD_RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H
#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "../../norm_common/mx_quant_cast_traits.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "../inc/platform.h"
#include "add_rms_norm_dynamic_mx_quant_tiling_data.h"
#include "kernel_operator.h"
#include "kernel_operator_utils_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"

namespace AddRmsNormDynamicMxQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace MxQuantCastTraits;
using AscendC::Reg::Add;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

template <typename Tp, Tp v>
struct IntegralConstant {
    static constexpr Tp value = v;
};
using trueType = IntegralConstant<bool, true>;
using falseType = IntegralConstant<bool, false>;
template <typename, typename>
struct IsSame : public falseType {};
template <typename Tp>
struct IsSame<Tp, Tp> : public trueType {};

// Derives IS_FP4 from T_Y at compile-time — no manual bool template param
// needed.
template <typename T_Y>
struct IsFP4Type : public falseType {};
template <>
struct IsFP4Type<fp4x2_e2m1_t> : public trueType {};
template <>
struct IsFP4Type<fp4x2_e1m2_t> : public trueType {};

constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;
constexpr int64_t DOUBLE_BUFFER_NUM = 2;
constexpr static int64_t VECTOR_LENGTH = static_cast<int64_t>(platform::GetVRegSize());
// FP4 output of one step is stored in two halves, each packing a B16 vreg worth
// of 4-bit elements into bytes.
constexpr int64_t OUT_ELE_NUM_ONE_BLK = VECTOR_LENGTH / static_cast<int64_t>(sizeof(half)) / DIGIT_TWO;
constexpr int64_t OUT_ALL = VECTOR_LENGTH;
constexpr int64_t MX_STEP_PROCESS_NUM = VECTOR_LENGTH;
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
constexpr uint16_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
constexpr uint16_t INVALID_FLOAT16 = 0x7c00;
constexpr uint16_t MX_FP8_E4M3_MAX_EXP = 0x0400;
constexpr uint16_t MX_FP8_E5M2_MAX_EXP = 0x0780;
constexpr uint16_t BF16_ONE = 0x3f80;
constexpr uint16_t MX_ABS_MASK_FOR_16BIT = 0x7fff;
constexpr uint32_t MX_FP8_E5M2_MAX = 0x37924925;
constexpr uint32_t MX_FP8_E4M3_MAX = 0x3b124925;

constexpr int32_t NEG_ZERO = 0x80000000;
constexpr float ONE_FOURTH = 0.25;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t NEG_ONE = -1;
constexpr float FOUR = 4.0;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t FP4_E1M2_MAX_EXP = 0x0000;
constexpr int64_t MODE_ROUND = 0;
constexpr int64_t MODE_FLOOR = 1;
constexpr int64_t MODE_RINT = 4;

constexpr static uint32_t VL_F32 = platform::GetVRegSize() / sizeof(float);                             // 64
constexpr static uint32_t VL_B16 = platform::GetVRegSize() / sizeof(half);                              // 128
constexpr static uint16_t ELEMENT_AFTER_REDUCE = platform::GetVRegSize() / Ops::Base::GetUbBlockSize(); // 8
constexpr static uint32_t BLOCK_F32_ALIGN_NUM = Ops::Base::GetUbBlockSize() / sizeof(float);            // 8
constexpr static uint32_t UB_BLOCK_SIZE = Ops::Base::GetUbBlockSize();

// Each recompute cache slot is one UB block wide so that slots stay block
// aligned.
constexpr int64_t AR_RECOMPUTE_SUM_BUFFER_BYTES = static_cast<int64_t>(UB_BLOCK_SIZE);
constexpr int64_t AR_RECOMPUTE_SUM_LEN = AR_RECOMPUTE_SUM_BUFFER_BYTES / sizeof(float);

__aicore__ inline uint64_t CeilDiv(uint64_t x, uint64_t y) { return y == 0 ? x : (x + y - 1) / y; }

__aicore__ inline uint64_t CeilAlign(uint64_t x, uint64_t y) { return y == 0 ? x : (x + y - 1) / y * y; }

template <typename T>
__aicore__ inline T Min(T a, T b)
{
    return a > b ? b : a;
}

__aicore__ inline int64_t GetCacheId(const int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1;
}

// 仅被 VF 体内调用的辅助函数（原 __aicore__，整改为 __simd_callee__，签名不变）
template <typename T_IN>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitB162B32>(dst, xIn, preg);
    }
}

template <typename T_OUT>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg,
                                                    uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        StoreAlign<T_OUT, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitB322B16>(xOut, src, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
    }
}

constexpr uint32_t CUBLAS_ZERO_FOR_ALL = 0x00000000;
constexpr uint32_t CUBLAS_EXP254 = 0x000000fe;
constexpr uint32_t CUBLAS_HALF_FOR_MAN = 0x00400000;

// 仅被 VF 体内调用的辅助函数（原 __aicore__，整改为 __simd_callee__，签名不变）
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode, typename T_Y>
__simd_callee__ inline void ComputeFP4FromHalf(AscendC::Reg::RegTensor<float>& Reg)
{
    AscendC::Reg::MaskReg pregAll32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg specialMask;
    AscendC::Reg::MaskReg negInfMask;
    AscendC::Reg::RegTensor<int32_t> negZero;
    AscendC::Reg::RegTensor<int32_t> maxExpFP32;
    AscendC::Reg::RegTensor<int32_t> exp0FP32;
    AscendC::Reg::RegTensor<int32_t> exp1FP32;

    AscendC::Reg::Duplicate(negZero, NEG_ZERO);
    AscendC::Reg::Compare<int32_t, CMPMODE::EQ>(negInfMask, (AscendC::Reg::RegTensor<int32_t>&)Reg, negZero, pregAll32);

    if constexpr (IsSame<T_Y, fp4x2_e1m2_t>::value) {
        AscendC::Reg::Muls(Reg, Reg, FOUR, pregAll32);
        AscendC::Reg::Compares<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        AscendC::Reg::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        AscendC::Reg::Muls(Reg, Reg, ONE_FOURTH, pregAll32);
    } else {
        AscendC::Reg::Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
        AscendC::Reg::And(exp0FP32, (AscendC::Reg::RegTensor<int32_t>&)Reg, maxExpFP32, pregAll32);
        AscendC::Reg::ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        AscendC::Reg::Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
        AscendC::Reg::Maxs(exp0FP32, exp0FP32, 0, pregAll32);
        AscendC::Reg::Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
        AscendC::Reg::Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
        AscendC::Reg::Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
        AscendC::Reg::ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

        AscendC::Reg::Mul(Reg, Reg, (AscendC::Reg::RegTensor<float>&)exp1FP32, pregAll32);
        AscendC::Reg::Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
        AscendC::Reg::ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        AscendC::Reg::Compares<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
        AscendC::Reg::Truncate<float, roundMode>(Reg, Reg, pregAll32);
        AscendC::Reg::Mul(Reg, Reg, (AscendC::Reg::RegTensor<float>&)exp0FP32, pregAll32);
    }

    AscendC::Reg::Compares<float, CMPMODE::EQ>(zeroMask, Reg, 0, pregAll32);
    AscendC::Reg::And(zeroMask, specialMask, zeroMask, pregAll32);
    AscendC::Reg::Or(zeroMask, negInfMask, zeroMask, pregAll32);
    AscendC::Reg::Select<int32_t>((AscendC::Reg::RegTensor<int32_t>&)Reg, negZero,
                                  (AscendC::Reg::RegTensor<int32_t>&)Reg, zeroMask);
}

} // namespace AddRmsNormDynamicMxQuant

// （LoadTensorForDtypeTIn/StoreTensorForDtypeTOut/ComputeFP4FromHalf）
#include "vf/add_rms_norm_dynamic_mx_quant_vf.h"

namespace AddRmsNormDynamicMxQuant {

// ===================== Split-R Common Free Functions =====================

// Fused: accumulate (x3+x1+x2)² to xFp32Tmp AND write x_out = x3+x1+x2 to GM in
// one VEC pass
template <typename T_X, bool HAS_X3>
__simd_vf__ inline void AddRmsNormDynMxQuantFoldBlockSquareVF(__ubuf__ T_X* x1FoldInUb, __ubuf__ T_X* x2FoldInUb,
                                                              __ubuf__ float* xFp32TmpBuf, __ubuf__ T_X* xOutInUb,
                                                              __ubuf__ T_X* x3FoldInUb, uint16_t tailLoops,
                                                              uint32_t sregTail)
{
    RegTensor<float> x1FoldReg, x2FoldReg, foldSquare, mainReg, sum, x3FoldReg;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < tailLoops; ++i) {
        pregLoop = UpdateMask<float>(sregTail);
        uint32_t offset = i * VL_F32;
        LoadTensorForDtypeTIn<T_X>(x1FoldInUb, x1FoldReg, pregLoop, offset);
        LoadTensorForDtypeTIn<T_X>(x2FoldInUb, x2FoldReg, pregLoop, offset);
        if constexpr (HAS_X3) {
            LoadTensorForDtypeTIn<T_X>(x3FoldInUb, x3FoldReg, pregLoop, offset);
            AscendC::MicroAPI::Add(x1FoldReg, x3FoldReg, x1FoldReg, pregLoop);
            AscendC::MicroAPI::Add(x1FoldReg, x2FoldReg, x1FoldReg, pregLoop);
        } else {
            AscendC::MicroAPI::Add(x1FoldReg, x1FoldReg, x2FoldReg, pregLoop);
        }
        StoreTensorForDtypeTOut<T_X>(xOutInUb, x1FoldReg, pregLoop, offset);
        AscendC::MicroAPI::Mul(foldSquare, x1FoldReg, x1FoldReg, pregLoop);
        AscendC::MicroAPI::LoadAlign(mainReg, xFp32TmpBuf + offset);
        AscendC::MicroAPI::Add(sum, mainReg, foldSquare, pregLoop);
        // Select preserves mainReg for inactive (tail) lanes: StoreAlign writes a
        // full VL_F32 vector, so inactive lanes must carry the existing buffer
        // value to avoid corruption.
        AscendC::MicroAPI::Select(sum, sum, mainReg, pregLoop);
        AscendC::MicroAPI::StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32TmpBuf + offset, sum, pregLoop);
    }
}
// Fused: compute (x3+x1+x2)² → xFp32Tmp AND write x_out = x3+x1+x2 to GM in one
// VEC pass
template <typename T_X, bool HAS_X3>
__simd_vf__ inline void AddRmsNormDynMxQuantMainBlockSquareVF(__ubuf__ T_X* x1InUb, __ubuf__ T_X* x2InUb,
                                                              __ubuf__ float* xFp32TmpBuf, __ubuf__ T_X* xOutInUb,
                                                              __ubuf__ T_X* x3InUb, uint16_t loops, uint32_t sreg)
{
    RegTensor<float> x1Reg, x2Reg, xSum, x3Reg;
    MaskReg pregLoop;
    for (uint16_t vi = 0; vi < loops; ++vi) {
        uint32_t offset = vi * VL_F32;
        pregLoop = UpdateMask<float>(sreg);
        LoadTensorForDtypeTIn<T_X>(x1InUb, x1Reg, pregLoop, offset);
        LoadTensorForDtypeTIn<T_X>(x2InUb, x2Reg, pregLoop, offset);
        if constexpr (HAS_X3) {
            LoadTensorForDtypeTIn<T_X>(x3InUb, x3Reg, pregLoop, offset);
            AscendC::MicroAPI::Add(xSum, x3Reg, x1Reg, pregLoop);
            AscendC::MicroAPI::Add(xSum, x2Reg, xSum, pregLoop);
        } else {
            AscendC::MicroAPI::Add(xSum, x1Reg, x2Reg, pregLoop);
        }
        StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
        AscendC::MicroAPI::Mul(xSum, xSum, xSum, pregLoop);
        AscendC::MicroAPI::StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32TmpBuf + offset, xSum, pregLoop);
    }
}
template <typename T_X>
__simd_vf__ inline void AddRmsNormDynMxQuantMaxExpCuBLASVF(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                                           uint16_t loopNum)
{
    AscendC::Reg::RegTensor<T_X> vdExp0;
    AscendC::Reg::RegTensor<T_X> vdExp1;
    AscendC::Reg::RegTensor<uint16_t> absMask16Bit;
    AscendC::Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg Mask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore u1;
    for (uint16_t i = 0; i < loopNum; i++) {
        AscendC::MicroAPI::LoadAlign<T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr,
                                                                                   VL_B16 * DIGIT_TWO);
        AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                               (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, absMask16Bit, Mask);
        AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1,
                               (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, absMask16Bit, Mask);
        AscendC::MicroAPI::Max(vdMaxExp, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                               (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, Mask);
        AscendC::MicroAPI::ReduceDataBlock<AscendC::MicroAPI::ReduceType::MAX>(vdMaxExp, vdMaxExp, Mask);
        AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            maxExpAddr, vdMaxExp, u1, ELEMENT_AFTER_REDUCE);
    }
    AscendC::Reg::StoreUnAlignPost(maxExpAddr, u1, 0);
}
template <typename T_X, typename T_Y>
__simd_vf__ inline void AddRmsNormDynMxQuantScaleCuBLASVF(__ubuf__ uint16_t* maxExpAddr,
                                                          __ubuf__ uint16_t* mxScaleLocalAddr,
                                                          __ubuf__ uint16_t* halfScaleLocalAddr,
                                                          uint16_t loopNumScale4NV, uint32_t dtypeMax)
{
    AscendC::Reg::RegTensor<uint16_t> max16;
    AscendC::Reg::RegTensor<uint32_t> max32;
    AscendC::Reg::RegTensor<uint32_t> exp32;
    AscendC::Reg::RegTensor<uint32_t> man32;
    AscendC::Reg::RegTensor<uint32_t> expAddOne32;
    AscendC::Reg::RegTensor<uint32_t> extractExp;
    AscendC::Reg::RegTensor<uint16_t> expOut;
    AscendC::Reg::RegTensor<uint32_t> halfScale;
    AscendC::Reg::RegTensor<uint16_t> recExpOut;
    AscendC::Reg::RegTensor<uint32_t> invMax;
    AscendC::Reg::Duplicate(invMax, dtypeMax);
    AscendC::Reg::RegTensor<uint32_t> manMaskFP32;
    AscendC::Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
    AscendC::Reg::RegTensor<uint32_t> expMask;
    AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_FP32);
    AscendC::Reg::RegTensor<uint32_t> zeroRegTensor32;
    AscendC::Reg::Duplicate(zeroRegTensor32, 0);
    AscendC::Reg::RegTensor<uint32_t> scaleBias;
    AscendC::Reg::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
    AscendC::Reg::RegTensor<uint32_t> nanRegTensor;
    AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
    AscendC::Reg::RegTensor<uint32_t> fp8NanRegTensor;
    AscendC::Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
    AscendC::Reg::MaskReg cmpResult;
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg p0;
    AscendC::Reg::MaskReg p1;
    AscendC::Reg::MaskReg p2;
    AscendC::Reg::MaskReg preMaskScale;
    AscendC::Reg::MaskReg maskHalf;
    // One iteration handles VL_F32 scales; DIST_PACK_B16 halves them on store.
    uint32_t scaleNumPerLoop = VL_F32;
    const uint32_t mxScaleStride = VL_F32 / static_cast<uint32_t>(DIGIT_TWO);
    preMaskScale = AscendC::Reg::CreateMask<uint32_t>();
    maskHalf = AscendC::Reg::UpdateMask<uint16_t>(scaleNumPerLoop);
    for (uint16_t i = 0; i < loopNumScale4NV; i++) {
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, VL_F32);
        AscendC::Reg::Cast<float, T_X, castTraitHalf2Float>((AscendC::Reg::RegTensor<float>&)max32,
                                                            (AscendC::Reg::RegTensor<T_X>&)max16, preMaskScale);
        AscendC::Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
        AscendC::Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);
        AscendC::Reg::Mul((AscendC::Reg::RegTensor<float>&)max32, (AscendC::Reg::RegTensor<float>&)max32,
                          (AscendC::Reg::RegTensor<float>&)invMax, preMaskScale);
        AscendC::Reg::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
        AscendC::Reg::And(man32, max32, manMaskFP32, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p0, exp32, CUBLAS_ZERO_FOR_ALL, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(p1, exp32, CUBLAS_EXP254, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p2, man32, CUBLAS_ZERO_FOR_ALL, preMaskScale);
        AscendC::Reg::And(p0, p0, p1, preMaskScale);
        AscendC::Reg::And(p0, p0, p2, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::EQ>(p1, exp32, CUBLAS_ZERO_FOR_ALL, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p2, man32, CUBLAS_HALF_FOR_MAN, preMaskScale);
        AscendC::Reg::And(p1, p1, p2, preMaskScale);
        AscendC::Reg::Or(p0, p0, p1, preMaskScale);
        AscendC::Reg::Adds(expAddOne32, exp32, 1, preMaskScale);
        AscendC::Reg::Select(extractExp, expAddOne32, exp32, p0);
        AscendC::Reg::Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
        AscendC::Reg::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(expOut, extractExp);
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<uint16_t>(i, mxScaleStride);
        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, expOut, arOff0,
                                                                                   maskHalf);

        AscendC::Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
        AscendC::Reg::Sub(halfScale, scaleBias, extractExp, preMaskScale);
        AscendC::Reg::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
        AscendC::Reg::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(recExpOut, halfScale);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<uint16_t>(i, VL_F32);
        AscendC::Reg::StoreAlign<uint16_t>(halfScaleLocalAddr, recExpOut, arOff1, maskHalf);
    }
}
template <typename T_Y>
__simd_vf__ inline void AddRmsNormDynMxQuantScaleOCPVF(__ubuf__ uint16_t* maxExpAddr,
                                                       __ubuf__ uint16_t* mxScaleLocalAddr,
                                                       __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
                                                       uint16_t loopNumScale, uint16_t emax)
{
    AscendC::Reg::RegTensor<uint16_t> expMask;
    AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg cmpResult;
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg preMaskScale;
    AscendC::Reg::RegTensor<uint16_t> maxExpValue;
    AscendC::Reg::Duplicate(maxExpValue, emax);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Duplicate(maxExpValue, static_cast<uint16_t>(BF16_ONE - emax));
#endif
    AscendC::Reg::RegTensor<uint16_t> sharedExp;
    AscendC::Reg::RegTensor<uint16_t> scaleValue;
    AscendC::Reg::RegTensor<uint16_t> scaleBias;
    AscendC::Reg::Duplicate(scaleBias, BF16_EXP_BIAS);
    AscendC::Reg::RegTensor<uint16_t> halfScale;
    AscendC::Reg::RegTensor<uint16_t> fp8NanRegTensor;
    AscendC::Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
    AscendC::Reg::RegTensor<uint16_t> zeroRegTensor;
    AscendC::Reg::Duplicate(zeroRegTensor, 0);
    AscendC::Reg::RegTensor<uint16_t> nanRegTensor;
    AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
    AscendC::Reg::MaskReg invalidDataMask;
    AscendC::Reg::MaskReg specialDataMask;
    AscendC::Reg::RegTensor<uint16_t> specialExpRegTensor;
    AscendC::Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
    for (uint16_t i = 0; i < loopNumScale; i++) {
        preMaskScale = AscendC::Reg::UpdateMask<uint16_t>(totalScaleInUB);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, maxExpAddr, VL_B16);
        AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        AddRmsNormDynMxQuantScaleExp960Callee(sharedExp, vdMaxExp, maxExpValue, scaleValue, preMaskScale);
#else
        AscendC::Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);
        AscendC::Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);
        AscendC::Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
        AscendC::Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
        AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
#endif
        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, scaleValue, VL_F32,
                                                                         preMaskScale);
        AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, sharedExp, zeroRegTensor, preMaskScale);
        AscendC::Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
        AscendC::Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
        AscendC::Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);
        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(halfScaleLocalAddr, halfScale,
                                                                                        VL_B16, preMaskScale);
    }
}
template <typename T_X, bool HAS_X3, bool WRITE_XOUT>
__simd_vf__ inline void AddRmsNormDynMxQuantXAddVF(__ubuf__ T_X* x1InUb, __ubuf__ T_X* x2InUb, __ubuf__ T_X* xOutInUb,
                                                   __ubuf__ float* xFp32Tmp, __ubuf__ T_X* x3InUb, uint16_t loopCount,
                                                   uint32_t sreg)
{
    RegTensor<float> x1, x2, xSum, x3;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * VL_F32;
        pregLoop = UpdateMask<float>(sreg);
        LoadTensorForDtypeTIn<T_X>(x1InUb, x1, pregLoop, offset);
        LoadTensorForDtypeTIn<T_X>(x2InUb, x2, pregLoop, offset);
        if constexpr (HAS_X3) {
            LoadTensorForDtypeTIn<T_X>(x3InUb, x3, pregLoop, offset);
            AscendC::MicroAPI::Add(xSum, x3, x1, pregLoop);
            AscendC::MicroAPI::Add(xSum, x2, xSum, pregLoop);
        } else {
            AscendC::MicroAPI::Add(xSum, x1, x2, pregLoop);
        }
        if constexpr (WRITE_XOUT) {
            StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
        }
        AscendC::MicroAPI::StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSum, pregLoop);
    }
}

// Fused: compute (x3+x1+x2)² → xFp32Tmp AND write x_out = x3+x1+x2 to GM in one
// VEC pass Addition order: (x3+x1)+x2 — x3 is the residual, added to x1 first,
// then x2.
template <typename T_X, bool HAS_X3>
__aicore__ inline void MainBlockSquareAndWriteXOutVF(LocalTensor<T_X>& x1Local, LocalTensor<T_X>& x2Local,
                                                     LocalTensor<float>& xFp32Tmp, LocalTensor<T_X>& xOutLocal,
                                                     uint32_t count, LocalTensor<T_X>* x3Local = nullptr)
{
    __ubuf__ T_X* x1InUb = (__ubuf__ T_X*)x1Local.GetPhyAddr();
    __ubuf__ T_X* x2InUb = (__ubuf__ T_X*)x2Local.GetPhyAddr();
    __ubuf__ float* xFp32TmpBuf = (__ubuf__ float*)xFp32Tmp.GetPhyAddr();
    __ubuf__ T_X* xOutInUb = (__ubuf__ T_X*)xOutLocal.GetPhyAddr();
    __ubuf__ T_X* x3InUb = nullptr;
    if constexpr (HAS_X3) {
        x3InUb = (__ubuf__ T_X*)x3Local->GetPhyAddr();
    }

    uint16_t loops = (count + VL_F32 - 1) / VL_F32;
    uint32_t sreg = count;
    asc_vf_call<AddRmsNormDynMxQuantMainBlockSquareVF<T_X, HAS_X3>>(x1InUb, x2InUb, xFp32TmpBuf, xOutInUb, x3InUb,
                                                                    loops, sreg);
}

// Fused: accumulate (x3+x1+x2)² to xFp32Tmp AND write x_out = x3+x1+x2 to GM in
// one VEC pass Addition order: (x3+x1)+x2 — must match golden's fp32
// accumulation order.
template <typename T_X, bool HAS_X3>
__aicore__ inline void FoldBlockSquareAddAndWriteXOutVF(LocalTensor<T_X>& x1FoldLocal, LocalTensor<T_X>& x2FoldLocal,
                                                        LocalTensor<float>& xFp32Tmp, LocalTensor<T_X>& xOutLocal,
                                                        uint32_t tailCount, LocalTensor<T_X>* x3Local = nullptr)
{
    __ubuf__ T_X* x1FoldInUb = (__ubuf__ T_X*)x1FoldLocal.GetPhyAddr();
    __ubuf__ T_X* x2FoldInUb = (__ubuf__ T_X*)x2FoldLocal.GetPhyAddr();
    __ubuf__ float* xFp32TmpBuf = (__ubuf__ float*)xFp32Tmp.GetPhyAddr();
    __ubuf__ T_X* xOutInUb = (__ubuf__ T_X*)xOutLocal.GetPhyAddr();
    __ubuf__ T_X* x3FoldInUb = nullptr;
    if constexpr (HAS_X3) {
        x3FoldInUb = (__ubuf__ T_X*)x3Local->GetPhyAddr();
    }
    uint16_t tailLoops = (tailCount + VL_F32 - 1) / VL_F32;
    uint32_t sregTail = tailCount;
    asc_vf_call<AddRmsNormDynMxQuantFoldBlockSquareVF<T_X, HAS_X3>>(x1FoldInUb, x2FoldInUb, xFp32TmpBuf, xOutInUb,
                                                                    x3FoldInUb, tailLoops, sregTail);
}

template <typename T_X, bool HAS_X3, bool WRITE_XOUT = true>
__aicore__ inline void CalculateXAdd(LocalTensor<T_X>& xLocal1, LocalTensor<T_X>& xLocal2, LocalTensor<T_X>& xOutLocal,
                                     LocalTensor<float>& xFp32Local, uint32_t count,
                                     LocalTensor<T_X>* x3Local = nullptr)
{
    __ubuf__ T_X* x1InUb = (__ubuf__ T_X*)xLocal1.GetPhyAddr();
    __ubuf__ T_X* x2InUb = (__ubuf__ T_X*)xLocal2.GetPhyAddr();
    __ubuf__ T_X* xOutInUb = nullptr;
    if constexpr (WRITE_XOUT) {
        xOutInUb = (__ubuf__ T_X*)xOutLocal.GetPhyAddr();
    }
    __ubuf__ float* xFp32Tmp = (__ubuf__ float*)xFp32Local.GetPhyAddr();
    __ubuf__ T_X* x3InUb = nullptr;
    if constexpr (HAS_X3) {
        x3InUb = (__ubuf__ T_X*)x3Local->GetPhyAddr();
    }

    uint32_t sreg = count;
    uint16_t loopCount = (sreg + VL_F32 - 1) / VL_F32;

    asc_vf_call<AddRmsNormDynMxQuantXAddVF<T_X, HAS_X3, WRITE_XOUT>>(x1InUb, x2InUb, xOutInUb, xFp32Tmp, x3InUb,
                                                                     loopCount, sreg);
}
template <typename T_X>
__aicore__ inline void MxQuantComputeMaxExpOCP(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint16_t loopNum)
{
    asc_vf_call<AddRmsNormDynMxQuantMaxExpOCPVF<T_X>>(srcAddr, maxExpAddr, loopNum);
}

template <typename T_Y>
__aicore__ inline void MxQuantComputeScaleOCP(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
                                              __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
                                              uint16_t loopNumScale)
{
    uint16_t emax;
    if constexpr (IsSame<T_Y, fp8_e4m3fn_t>::value) {
        emax = MX_FP8_E4M3_MAX_EXP;
    } else if constexpr (IsSame<T_Y, fp8_e5m2_t>::value) {
        emax = MX_FP8_E5M2_MAX_EXP;
    } else if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value) {
        emax = FP4_E2M1_BF16_MAX_EXP;
    } else {
        emax = FP4_E1M2_MAX_EXP;
    }
    asc_vf_call<AddRmsNormDynMxQuantScaleOCPVF<T_Y>>(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB,
                                                     loopNumScale, emax);
}

template <typename T_X>
__aicore__ inline void MxQuantComputeMaxExpcuBLAS(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                                  uint16_t loopNum)
{
    asc_vf_call<AddRmsNormDynMxQuantMaxExpCuBLASVF<T_X>>(srcAddr, maxExpAddr, loopNum);
}

template <typename T_X, typename T_Y>
__aicore__ inline void MxQuantComputeScalecuBLAS(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
                                                 __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
                                                 uint16_t loopNumScale4NV)
{
    uint32_t dtypeMax;
    if constexpr (IsSame<T_Y, fp8_e4m3fn_t>::value) {
        dtypeMax = MX_FP8_E4M3_MAX;
    } else {
        dtypeMax = MX_FP8_E5M2_MAX;
    }
    asc_vf_call<AddRmsNormDynMxQuantScaleCuBLASVF<T_X, T_Y>>(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr,
                                                             loopNumScale4NV, dtypeMax);
}

template <AscendC::RoundMode roundMode, typename T_X, typename T_Y>
__aicore__ inline void MxQuantComputeData(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                          __ubuf__ int8_t* outLocalAddr, uint16_t loopNum)
{
    asc_vf_call<AddRmsNormDynMxQuantDataVF<roundMode, T_X, T_Y>>(srcAddr, halfScaleLocalAddr, outLocalAddr, loopNum);
}

template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode, typename T_X, typename T_Y>
__aicore__ inline void MxQuantComputeDataFP4(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                             __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB, uint16_t loopNum)
{
    asc_vf_call<AddRmsNormDynMxQuantDataFP4VF<toBf16RoundMode, roundMode, T_X, T_Y>>(
        srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
}

} // namespace AddRmsNormDynamicMxQuant
#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H
