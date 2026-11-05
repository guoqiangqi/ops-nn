/**
 * Copyright (c) 2026-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_MX_QUANT_NVFP4_COMPUTE_H
#define DYNAMIC_MX_QUANT_NVFP4_COMPUTE_H
#include "kernel_operator.h"
#include "dynamic_mx_quant_tilingdata.h"
namespace DynamicMxQuant {
using namespace AscendC;
namespace R = AscendC::Reg;

// Eight block16 reductions per full vector. The caller reserves one last
// vector (1..128 valid elements), so its masked operation is unconditional.
template <class T, uint16_t InfBits>
__aicore__ inline void Nvfp4Max(__ubuf__ T* x, __ubuf__ uint16_t* maxima, uint16_t fullLoops, uint32_t lastElements)
{
    __VEC_SCOPE__
    {
        R::RegTensor<T> src;
        R::RegTensor<uint16_t> bits, maxBits, absMask;
        R::Duplicate(absMask, uint16_t(0x7fff));
        R::UnalignRegForStore ureg;
        R::MaskReg finiteOrInf;
        auto inputMask = R::CreateMask<uint16_t, R::MaskPattern::ALL>();
        for (uint16_t i = 0; i < fullLoops; ++i) {
            R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(src, x, 128);
            R::And(bits, (R::RegTensor<uint16_t>&)src, absMask, inputMask);
            R::Compares<uint16_t, CMPMODE::LE>(finiteOrInf, bits, InfBits, inputMask);

            R::ReduceDataBlock<ReduceType::MAX>((R::RegTensor<int16_t>&)maxBits, (R::RegTensor<int16_t>&)bits,
                                                finiteOrInf);
            R::StoreUnAlign<uint16_t, R::PostLiteral::POST_MODE_UPDATE>(maxima, maxBits, ureg, 8);
        }
        const uint32_t lastBlocks = (lastElements + 15) / 16;
        inputMask = R::UpdateMask<uint16_t>(lastElements);
        R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(src, x, 128);
        R::And(bits, (R::RegTensor<uint16_t>&)src, absMask, inputMask);
        R::Compares<uint16_t, CMPMODE::LE>(finiteOrInf, bits, InfBits, inputMask);

        R::ReduceDataBlock<ReduceType::MAX>((R::RegTensor<int16_t>&)maxBits, (R::RegTensor<int16_t>&)bits, finiteOrInf);
        R::StoreUnAlign<uint16_t, R::PostLiteral::POST_MODE_UPDATE>(maxima, maxBits, ureg, lastBlocks);
        R::StoreUnAlignPost(maxima, ureg, 0);
    }
}

// An empty signed MAX group produces 0x8000, a -0 marker after the Cast.
// Each FP32 lane computes one block's scale and stores one FP32 reciprocal.
// Even/odd input streams share its E2B broadcast across one block16.
template <class T>
__aicore__ inline void Nvfp4Scale(__ubuf__ uint16_t* maxima, __ubuf__ uint8_t* scales, __ubuf__ float* reciprocal,
                                  uint16_t fullLoops, uint32_t lastBlocks, float low)
{
    __VEC_SCOPE__
    {
        static constexpr R::CastTrait up{R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                         RoundMode::UNKNOWN};
        static constexpr R::CastTrait down{R::RegLayout::ZERO, R::SatMode::SAT, R::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_RINT};
        R::RegTensor<T> source;
        R::RegTensor<float> amax, one, lower, used, scale, largest, back, inv;
        R::RegTensor<uint32_t> canonicalNan;
        R::RegTensor<fp8_e4m3fn_t> s8;
        R::Duplicate(one, 1.0f);
        R::Duplicate(lower, low);
        R::Duplicate(canonicalNan, uint32_t(0x7fc00000));
        R::Duplicate(largest, 448.0f);
        __ubuf__ T* maxPtr = (__ubuf__ T*)maxima;
        R::MaskReg nonZero, allNan;
        auto mask = R::CreateMask<float, R::MaskPattern::ALL>();
        auto storeMask = R::CreateMask<uint8_t, R::MaskPattern::ALL>();
        for (uint16_t i = 0; i < fullLoops; ++i) {
            R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_UNPACK_B16>(source, maxPtr, 64);
            R::Cast<float, T, up>(amax, source, mask);
            R::Compares<uint32_t, CMPMODE::NE>(nonZero, (R::RegTensor<uint32_t>&)amax, uint32_t(0), mask);
            R::Compares<uint32_t, CMPMODE::EQ>(allNan, (R::RegTensor<uint32_t>&)amax, uint32_t(0x80000000), mask);
            // NVFP4 multiplies by the FP32 reciprocal of six (0x3e2aaaab).
            // Apply the maxLowBound extension before the same multiplication.
            R::Max(used, amax, lower, mask);
            R::Muls(scale, used, 0x1.555556p-3f, nonZero);
            R::Min(scale, scale, largest, mask);
            R::Select(scale, (R::RegTensor<float>&)canonicalNan, scale, allNan);
            R::Cast<fp8_e4m3fn_t, float, down>(s8, scale, mask);
            R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
                scales, (R::RegTensor<uint8_t>&)s8, 64, storeMask);
            R::Cast<float, fp8_e4m3fn_t, up>(back, s8, mask);
            R::Div(inv, one, back, nonZero);
            R::StoreAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_NORM>(reciprocal, inv, 64, mask);
        }
        uint32_t bytesMask = ((lastBlocks + 1) / 2 * 2) * 4;
        mask = R::UpdateMask<float>(lastBlocks);
        storeMask = R::UpdateMask<uint8_t>(bytesMask);
        R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_UNPACK_B16>(source, maxPtr, 64);
        R::Cast<float, T, up>(amax, source, mask);
        R::Compares<uint32_t, CMPMODE::NE>(nonZero, (R::RegTensor<uint32_t>&)amax, uint32_t(0), mask);
        R::Compares<uint32_t, CMPMODE::EQ>(allNan, (R::RegTensor<uint32_t>&)amax, uint32_t(0x80000000), mask);
        // NVFP4 multiplies by the FP32 reciprocal of six (0x3e2aaaab).
        // Apply the maxLowBound extension before the same multiplication.
        R::Max(used, amax, lower, mask);
        R::Muls(scale, used, 0x1.555556p-3f, nonZero);
        R::Min(scale, scale, largest, mask);
        R::Select(scale, (R::RegTensor<float>&)canonicalNan, scale, allNan);
        R::Cast<fp8_e4m3fn_t, float, down>(s8, scale, mask);
        R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
            scales, (R::RegTensor<uint8_t>&)s8, 64, storeMask);
        R::Cast<float, fp8_e4m3fn_t, up>(back, s8, mask);
        R::Div(inv, one, back, nonZero);
        R::StoreAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_NORM>(reciprocal, inv, 64, mask);
    }
}

template <R::RegLayout Layout = R::RegLayout::ZERO>
__simd_callee__ inline void Nvfp4ToBf16(R::RegTensor<bfloat16_t>& intermediate, R::RegTensor<float>& value,
                                        R::RegTensor<float>& inv, R::MaskReg& mask)
{
    static constexpr R::CastTrait toBf16{Layout, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
    R::RegTensor<float> scaled;
    R::RegTensor<uint32_t> lowMask, stickyBit, discarded, prepared;
    R::MaskReg hasDiscarded;
    R::Duplicate(lowMask, uint32_t(0xffff));
    R::Duplicate(stickyBit, uint32_t(0x10000));
    R::Mul(scaled, value, inv, mask);
    // E2M1 values and midpoints have an even BF16 low bit. Preserve discarded
    // FP32 bits as an odd BF16 low bit to retain the side of every boundary.
    // The final E2M1 Cast still selects rint/round/floor; +/-0 and Inf are exact.
    R::And(discarded, (R::RegTensor<uint32_t>&)scaled, lowMask, mask);
    R::Compares<uint32_t, CMPMODE::NE>(hasDiscarded, discarded, uint32_t(0), mask);
    R::Or(prepared, (R::RegTensor<uint32_t>&)scaled, stickyBit, mask);
    R::Select(prepared, prepared, (R::RegTensor<uint32_t>&)scaled, hasDiscarded);
    R::Cast<bfloat16_t, float, toBf16>(intermediate, (R::RegTensor<float>&)prepared, mask);
}

// Load 128 source values once, then compute independent even/odd FP32 streams.
// Both streams use the same eight FP32 block reciprocals, each broadcast eight times.
template <class T, RoundMode Mode>
__aicore__ inline void Nvfp4Quantize(__ubuf__ T* x, __ubuf__ float* reciprocal, __ubuf__ uint8_t* packed,
                                     uint16_t fullLoops, uint32_t lastElements)
{
    __VEC_SCOPE__
    {
        static constexpr R::CastTrait even{R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                           RoundMode::UNKNOWN};
        static constexpr R::CastTrait odd{R::RegLayout::ONE, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                          RoundMode::UNKNOWN};
        static constexpr R::CastTrait toFp4{R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING, Mode};
        R::RegTensor<T> source;
        R::RegTensor<float> inv, valueEven, valueOdd;
        R::RegTensor<bfloat16_t> bfEven, bfOdd, six;
        R::Duplicate((R::RegTensor<uint16_t>&)six, uint16_t(0x40c0));
        R::MaskReg resultNan;
        R::RegTensor<fp4x2_e2m1_t> output;
        auto mask16 = R::CreateMask<uint16_t, R::MaskPattern::ALL>();
        auto mask32 = R::CreateMask<float, R::MaskPattern::ALL>();
        auto storeMask = R::CreateMask<uint8_t, R::MaskPattern::ALL>();
        for (uint16_t i = 0; i < fullLoops; ++i) {
            R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(source, x, 128);
            R::LoadAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_E2B_B32>(inv, reciprocal, 8);
            R::Cast<float, T, even>(valueEven, source, mask16);
            R::Cast<float, T, odd>(valueOdd, source, mask16);
            Nvfp4ToBf16<>(bfEven, valueEven, inv, mask32);
            Nvfp4ToBf16<R::RegLayout::ONE>(bfOdd, valueOdd, inv, mask32);
            R::Or((R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfOdd,
                  mask32);
            R::Compare<bfloat16_t, CMPMODE::NE>(resultNan, bfEven, bfEven, mask16);
            R::Select(bfEven, six, bfEven, resultNan);
            R::Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(output, bfEven, mask16);
            R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
                packed, (R::RegTensor<uint8_t>&)output, 64, storeMask);
        }
        uint32_t pairs = lastElements / 2;
        uint32_t bytesMask = lastElements * 2;
        mask16 = R::UpdateMask<uint16_t>(lastElements);
        mask32 = R::UpdateMask<float>(pairs);
        storeMask = R::UpdateMask<uint8_t>(bytesMask);
        R::LoadAlign<T, R::PostLiteral::POST_MODE_UPDATE>(source, x, 128);
        R::LoadAlign<float, R::PostLiteral::POST_MODE_UPDATE, R::LoadDist::DIST_E2B_B32>(inv, reciprocal, 8);
        R::Cast<float, T, even>(valueEven, source, mask16);
        R::Cast<float, T, odd>(valueOdd, source, mask16);
        Nvfp4ToBf16<>(bfEven, valueEven, inv, mask32);
        Nvfp4ToBf16<R::RegLayout::ONE>(bfOdd, valueOdd, inv, mask32);
        R::Or((R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfEven, (R::RegTensor<uint32_t>&)bfOdd, mask32);
        R::Compare<bfloat16_t, CMPMODE::NE>(resultNan, bfEven, bfEven, mask16);
        R::Select(bfEven, six, bfEven, resultNan);
        R::Cast<fp4x2_e2m1_t, bfloat16_t, toFp4>(output, bfEven, mask16);
        R::StoreAlign<uint8_t, R::PostLiteral::POST_MODE_UPDATE, R::StoreDist::DIST_PACK4_B32>(
            packed, (R::RegTensor<uint8_t>&)output, 64, storeMask);
    }
}

} // namespace DynamicMxQuant
#endif
