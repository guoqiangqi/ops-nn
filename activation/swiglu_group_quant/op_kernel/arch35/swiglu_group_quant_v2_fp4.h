/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_V2_FP4_H
#define OPS_NN_SWIGLU_GROUP_QUANT_V2_FP4_H

#include "swiglu_group_quant_base.h"

namespace SwigluGroupQuantV2Kernel {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr uint32_t kFp32MxExpMask = 0x7f800000U;
constexpr int32_t kFp32Bias = 127;
constexpr int32_t kFp32NegativeBias = -127;
constexpr int32_t kFp32NegativeOne = -1;
constexpr int32_t kFp32NegativeZero = static_cast<int32_t>(0x80000000U);
constexpr float kFp4ScaleFactor = 4.0f;
constexpr float kFp4InvScaleFactor = 0.25f;
constexpr uint16_t kFp32ValuesPerReg = 64;
constexpr uint16_t kFp32ValuesPerDoubleReg = 128;
constexpr uint16_t kBlocksPerReg = 8;
constexpr uint16_t kFp4ValuesPerStore = 64;

__simd_vf__ inline void ComputeMaxExpFp32Vf(__ubuf__ float* input, __ubuf__ uint16_t* maxExp,
                                             uint16_t loops)
{
    RegTensor<float> x0;
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<bfloat16_t> b0;
    RegTensor<bfloat16_t> b1;
    RegTensor<bfloat16_t> b2;
    RegTensor<bfloat16_t> b3;
    RegTensor<uint32_t> max01;
    RegTensor<uint32_t> max23;
    RegTensor<uint32_t> maxValue;
    RegTensor<uint32_t> expMask;
    RegTensor<uint16_t> packed;
    MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg allB16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
    UnalignRegForStore unaligned;
    static constexpr CastTrait fp32ToBf16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};
    static constexpr CastTrait bf16ToFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                              RoundMode::UNKNOWN};
    Duplicate(expMask, kFp32MxExpMask, all);
    for (uint16_t loop = 0; loop < loops; ++loop) {
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x0, x1, input, kFp32ValuesPerDoubleReg);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x2, x3, input, kFp32ValuesPerDoubleReg);
        // The V1 FP4 Golden derives the shared exponent from the BF16-rounded
        // amax even when a preceding FP32 row weight keeps U in FP32.
        Cast<bfloat16_t, float, fp32ToBf16>(b0, x0, all);
        Cast<bfloat16_t, float, fp32ToBf16>(b1, x1, all);
        Cast<bfloat16_t, float, fp32ToBf16>(b2, x2, all);
        Cast<bfloat16_t, float, fp32ToBf16>(b3, x3, all);
        Cast<float, bfloat16_t, bf16ToFp32>(x0, b0, allB16);
        Cast<float, bfloat16_t, bf16ToFp32>(x1, b1, allB16);
        Cast<float, bfloat16_t, bf16ToFp32>(x2, b2, allB16);
        Cast<float, bfloat16_t, bf16ToFp32>(x3, b3, allB16);
        DeInterleave(x0, x2, x0, x2);
        DeInterleave(x1, x3, x1, x3);
        And((RegTensor<uint32_t>&)x0, (RegTensor<uint32_t>&)x0, expMask, all);
        And((RegTensor<uint32_t>&)x1, (RegTensor<uint32_t>&)x1, expMask, all);
        And((RegTensor<uint32_t>&)x2, (RegTensor<uint32_t>&)x2, expMask, all);
        And((RegTensor<uint32_t>&)x3, (RegTensor<uint32_t>&)x3, expMask, all);
        Max(max01, (RegTensor<uint32_t>&)x0, (RegTensor<uint32_t>&)x1, all);
        Max(max23, (RegTensor<uint32_t>&)x2, (RegTensor<uint32_t>&)x3, all);
        Max(maxValue, max01, max23, all);
        ReduceDataBlock<ReduceType::MAX>(maxValue, maxValue, all);
        ShiftRights(maxValue, maxValue, static_cast<int16_t>(16), all);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(packed, maxValue);
        StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExp, packed, unaligned, kBlocksPerReg);
    }
    StoreUnAlignPost(maxExp, unaligned, 0);
}

template <typename U>
__simd_callee__ inline void NormalizeFp4Fp32(RegTensor<float>& value)
{
    MaskReg all = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg zeroMask;
    MaskReg negativeMask;
    MaskReg negativeZeroMask;
    RegTensor<int32_t> negativeZero;
    RegTensor<int32_t> positiveZero;
    RegTensor<int32_t> maxExp;
    RegTensor<int32_t> exp0;
    RegTensor<int32_t> exp1;
    Duplicate(negativeZero, kFp32NegativeZero, all);
    Duplicate(positiveZero, 0, all);
    Compare<int32_t, CMPMODE::EQ>(negativeZeroMask, (RegTensor<int32_t>&)value, negativeZero, all);
    if constexpr (IsSameType<U, fp4x2_e1m2_t>::value) {
        Muls(value, value, kFp4ScaleFactor, all);
        Compares<float, CMPMODE::LT>(negativeMask, value, 0.0f, all);
        Truncate<float, RoundMode::CAST_RINT>(value, value, all);
        Muls(value, value, kFp4InvScaleFactor, all);
    } else {
        Duplicate(maxExp, static_cast<int32_t>(kFp32MxExpMask), all);
        And(exp0, (RegTensor<int32_t>&)value, maxExp, all);
        ShiftRights(exp0, exp0, static_cast<int16_t>(23), all);
        Adds(exp0, exp0, kFp32NegativeBias, all);
        Maxs(exp0, exp0, 0, all);
        Adds(exp0, exp0, kFp32NegativeOne, all);
        Muls(exp1, exp0, kFp32NegativeOne, all);
        Adds(exp1, exp1, kFp32Bias, all);
        ShiftLefts(exp1, exp1, static_cast<int16_t>(23), all);
        Mul(value, value, (RegTensor<float>&)exp1, all);
        Adds(exp0, exp0, kFp32Bias, all);
        ShiftLefts(exp0, exp0, static_cast<int16_t>(23), all);
        Compares<float, CMPMODE::LT>(negativeMask, value, 0.0f, all);
        Truncate<float, RoundMode::CAST_RINT>(value, value, all);
        Mul(value, value, (RegTensor<float>&)exp0, all);
    }
    Compares<float, CMPMODE::EQ>(zeroMask, value, 0.0f, all);
    And(zeroMask, negativeMask, zeroMask, all);
    Or(zeroMask, negativeZeroMask, zeroMask, all);
    Select<int32_t>((RegTensor<int32_t>&)value, negativeZero, (RegTensor<int32_t>&)value, zeroMask);
    // Golden canonicalizes an input -0.0 to +0.0, while a genuinely negative
    // non-zero value that rounds down to zero retains its sign bit.
    Select<int32_t>((RegTensor<int32_t>&)value, positiveZero, (RegTensor<int32_t>&)value, negativeZeroMask);
}

template <typename U>
__simd_vf__ inline void QuantizeFp32Vf(__ubuf__ float* input, __ubuf__ uint16_t* reciprocal,
                                        __ubuf__ int8_t* output, uint16_t loops)
{
    RegTensor<uint16_t> reciprocalB16;
    RegTensor<float> reciprocalFp32;
    RegTensor<float> x0;
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<bfloat16_t> b0;
    RegTensor<bfloat16_t> b1;
    RegTensor<bfloat16_t> b2;
    RegTensor<bfloat16_t> b3;
    RegTensor<U> q0;
    RegTensor<U> q1;
    MaskReg allF32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg allB16 = CreateMask<half, MaskPattern::ALL>();
    static constexpr CastTrait b16ToFp32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                             RoundMode::UNKNOWN};
    static constexpr CastTrait fp32ToB16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                             RoundMode::CAST_TRUNC};
    static constexpr CastTrait b16ToFp4 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};
    for (uint16_t loop = 0; loop < loops; ++loop) {
        LoadAlign<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
            reciprocalB16, reciprocal, kBlocksPerReg);
        Cast<float, bfloat16_t, b16ToFp32>(reciprocalFp32, (RegTensor<bfloat16_t>&)reciprocalB16, allF32);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x0, x1, input, kFp32ValuesPerDoubleReg);
        LoadAlign<float, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
            x2, x3, input, kFp32ValuesPerDoubleReg);
        DeInterleave(x0, x2, x0, x2);
        DeInterleave(x1, x3, x1, x3);
        Mul(x0, x0, reciprocalFp32, allF32);
        Mul(x1, x1, reciprocalFp32, allF32);
        Mul(x2, x2, reciprocalFp32, allF32);
        Mul(x3, x3, reciprocalFp32, allF32);
        NormalizeFp4Fp32<U>(x0);
        NormalizeFp4Fp32<U>(x1);
        NormalizeFp4Fp32<U>(x2);
        NormalizeFp4Fp32<U>(x3);
        Cast<bfloat16_t, float, fp32ToB16>(b0, x0, allF32);
        Cast<bfloat16_t, float, fp32ToB16>(b1, x1, allF32);
        Cast<bfloat16_t, float, fp32ToB16>(b2, x2, allF32);
        Cast<bfloat16_t, float, fp32ToB16>(b3, x3, allF32);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b0, (RegTensor<uint32_t>&)b0);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b1, (RegTensor<uint32_t>&)b1);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b2, (RegTensor<uint32_t>&)b2);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>((RegTensor<uint16_t>&)b3, (RegTensor<uint32_t>&)b3);
        Interleave(b0, b2, b0, b2);
        Interleave(b1, b3, b1, b3);
        Interleave(b0, b1, b0, b1);
        Cast<U, bfloat16_t, b16ToFp4>(q0, b0, allB16);
        Cast<U, bfloat16_t, b16ToFp4>(q1, b1, allB16);
        StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            output, (RegTensor<int8_t>&)q0, kFp4ValuesPerStore, allB16);
        StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            output, (RegTensor<int8_t>&)q1, kFp4ValuesPerStore, allB16);
    }
}

template <typename U>
__aicore__ inline void QuantizeFp32(const LocalTensor<float>& input, const LocalTensor<uint16_t>& maxExp,
                                    const LocalTensor<uint16_t>& reciprocal, const LocalTensor<uint8_t>& scale,
                                    const LocalTensor<int8_t>& output, uint32_t totalElements, uint16_t fp4MaxExp)
{
    const uint32_t totalBlocks = totalElements / 32;
    const uint16_t vectorLoops = SwigluGroupQuant::CeilDiv(totalElements, static_cast<uint32_t>(256));
    const uint16_t scaleLoops = SwigluGroupQuant::CeilDiv(totalBlocks, static_cast<uint32_t>(128));
    AscendC::VF_CALL<ComputeMaxExpFp32Vf>((__ubuf__ float*)input.GetPhyAddr(),
                                          (__ubuf__ uint16_t*)maxExp.GetPhyAddr(), vectorLoops);
    AscendC::VF_CALL<SwigluGroupQuant::VFComputeScaleMXFP4Vf>(
        (__ubuf__ uint16_t*)maxExp.GetPhyAddr(), (__ubuf__ uint16_t*)scale.GetPhyAddr(),
        (__ubuf__ uint16_t*)reciprocal.GetPhyAddr(), totalBlocks, scaleLoops, fp4MaxExp);
    if constexpr (IsSameType<U, fp4x2_e2m1_t>::value) {
        AscendC::VF_CALL<QuantizeFp32Vf<fp4x2_e2m1_t>>(
            (__ubuf__ float*)input.GetPhyAddr(), (__ubuf__ uint16_t*)reciprocal.GetPhyAddr(),
            (__ubuf__ int8_t*)output.GetPhyAddr(), vectorLoops);
    } else {
        AscendC::VF_CALL<QuantizeFp32Vf<fp4x2_e1m2_t>>(
            (__ubuf__ float*)input.GetPhyAddr(), (__ubuf__ uint16_t*)reciprocal.GetPhyAddr(),
            (__ubuf__ int8_t*)output.GetPhyAddr(), vectorLoops);
    }
}
} // namespace SwigluGroupQuantV2Kernel

#endif
