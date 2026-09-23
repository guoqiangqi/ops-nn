/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FWQM_VC_FAST_VF_H
#define FWQM_VC_FAST_VF_H
#include "kernel_operator.h"

// Native nontransposed-B NZ candidate, using public DATA_BLOCK_COPY (VSSTB).
// Fixed logical tile K=128,N=128; no masked tail in these two functions.
// in points to the N sub-tile first packed byte, qPitchBytes is its physical K-row stride.
// sp/op start at absolute groupBase and at this N sub-tile; pstride is in float elements.
// Precondition: G>0, groupBase<=start/G, all groups through (start+127)/G resident.
// out has 16512 half elements in [8,129,16]; the 129th K row is padding.
// scratch is retained only for interface compatibility and is unused.
// GM consumer strips each 32 B pad to produce [8,128,16] per N tile.
// Caller owns GM/UB movement, buffer lifetimes, and outer pipeline synchronization.
namespace FwqmVcFast {
using namespace AscendC;
namespace V = AscendC::Reg;
constexpr V::CastTrait F0{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait F1{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait H0{V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr V::CastTrait H1{V::RegLayout::ONE, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
__aicore__ inline void RunNTransposeSimple(__ubuf__ half* out, __ubuf__ half* scratch, __ubuf__ int8_t* in,
                                           __ubuf__ float* sp, __ubuf__ float* op, uint32_t pstride,
                                           uint32_t qPitchBytes, uint32_t G, uint32_t start, uint32_t groupBase,
                                           uint32_t repeats)
{
    (void)scratch;
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<uint8_t, V::MaskPattern::ALL>();
        V::RegTensor<int4x2_t> q;
        V::RegTensor<half> h, he, ho;
        V::RegTensor<float> fe, fo, se, so, oe, oo;
        for (uint16_t rep = 0; rep < static_cast<uint16_t>(repeats); rep++) {
            __ubuf__ int8_t* qCursor = in;
            __ubuf__ half* outCursor = out;
            __ubuf__ float* scaleCursor = sp + (start / G - groupBase) * pstride;
            __ubuf__ float* offsetCursor = op + (start / G - groupBase) * pstride;
            uint32_t groupLeft = G - start % G;
            uint16_t rowsLeft = 128;
            while (rowsLeft) {
                V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(se, so, scaleCursor);
                V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(oe, oo, offsetCursor);
                uint16_t segment = groupLeft < rowsLeft ? groupLeft : rowsLeft;
                rowsLeft -= segment;
                for (uint16_t row = 0; row < segment; row++) {
                    V::LoadAlign<int4x2_t, V::LoadDist::DIST_UNPACK4_B8>(q,
                                                                         reinterpret_cast<__ubuf__ int4x2_t*>(qCursor));
                    V::Cast<half, int4x2_t, F0>(h, q, all);
                    V::Cast<float, half, F0>(fe, h, all);
                    V::Cast<float, half, F1>(fo, h, all);
                    V::Add(fe, fe, oe, all);
                    V::Add(fo, fo, oo, all);
                    V::Mul(fe, fe, se, all);
                    V::Mul(fo, fo, so, all);
                    V::Cast<half, float, H0>(he, fe, all);
                    V::Cast<half, float, H1>(ho, fo, all);
                    V::Or(reinterpret_cast<V::RegTensor<uint16_t>&>(h), reinterpret_cast<V::RegTensor<uint16_t>&>(he),
                          reinterpret_cast<V::RegTensor<uint16_t>&>(ho), all);
                    V::StoreAlign<half, V::DataCopyMode::DATA_BLOCK_COPY>(outCursor, h, 129, all);
                    qCursor += qPitchBytes;
                    outCursor += 16;
                }
                scaleCursor += pstride;
                offsetCursor += pstride;
                groupLeft = G;
            }
        }
    }
}

__aicore__ inline void RunNTransposeUniform(__ubuf__ half* out, __ubuf__ half* scratch, __ubuf__ int8_t* in,
                                            __ubuf__ float* sp, __ubuf__ float* op, uint32_t pstride,
                                            uint32_t qPitchBytes, uint32_t G, uint32_t start, uint32_t groupBase,
                                            uint32_t repeats)
{
    (void)scratch;
    (void)pstride;
    (void)G;
    (void)start;
    (void)groupBase;
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<uint8_t, V::MaskPattern::ALL>();
        for (uint16_t rep = 0; rep < static_cast<uint16_t>(repeats); rep++) {
            __ubuf__ int8_t* qCursor = in;
            __ubuf__ half* outCursor = out;
            V::RegTensor<float> se, so, oe, oo;
            V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(se, so, sp);
            V::LoadAlign<float, V::LoadDist::DIST_DINTLV_B32>(oe, oo, op);
            V::RegTensor<half> he, ho;
            for (uint16_t wide = 0; wide < 32; wide++) {
                V::RegTensor<int4x2_t> q0, q1, q2, q3;
                V::RegTensor<half> h0, he0, ho0, h1, he1, ho1, h2, he2, ho2, h3, he3, ho3;
                V::RegTensor<float> fe0, fo0, fe1, fo1, fe2, fo2, fe3, fo3;
                V::LoadAlign<int4x2_t, V::LoadDist::DIST_UNPACK4_B8>(
                    q0, reinterpret_cast<__ubuf__ int4x2_t*>(qCursor + 0 * qPitchBytes));
                V::LoadAlign<int4x2_t, V::LoadDist::DIST_UNPACK4_B8>(
                    q1, reinterpret_cast<__ubuf__ int4x2_t*>(qCursor + 1 * qPitchBytes));
                V::LoadAlign<int4x2_t, V::LoadDist::DIST_UNPACK4_B8>(
                    q2, reinterpret_cast<__ubuf__ int4x2_t*>(qCursor + 2 * qPitchBytes));
                V::LoadAlign<int4x2_t, V::LoadDist::DIST_UNPACK4_B8>(
                    q3, reinterpret_cast<__ubuf__ int4x2_t*>(qCursor + 3 * qPitchBytes));
                V::Cast<half, int4x2_t, F0>(h0, q0, all);
                V::Cast<half, int4x2_t, F0>(h1, q1, all);
                V::Cast<half, int4x2_t, F0>(h2, q2, all);
                V::Cast<half, int4x2_t, F0>(h3, q3, all);
                V::Cast<float, half, F0>(fe0, h0, all);
                V::Cast<float, half, F1>(fo0, h0, all);
                V::Cast<float, half, F0>(fe1, h1, all);
                V::Cast<float, half, F1>(fo1, h1, all);
                V::Cast<float, half, F0>(fe2, h2, all);
                V::Cast<float, half, F1>(fo2, h2, all);
                V::Cast<float, half, F0>(fe3, h3, all);
                V::Cast<float, half, F1>(fo3, h3, all);
                V::Add(fe0, fe0, oe, all);
                V::Add(fo0, fo0, oo, all);
                V::Add(fe1, fe1, oe, all);
                V::Add(fo1, fo1, oo, all);
                V::Add(fe2, fe2, oe, all);
                V::Add(fo2, fo2, oo, all);
                V::Add(fe3, fe3, oe, all);
                V::Add(fo3, fo3, oo, all);
                V::Mul(fe0, fe0, se, all);
                V::Mul(fo0, fo0, so, all);
                V::Mul(fe1, fe1, se, all);
                V::Mul(fo1, fo1, so, all);
                V::Mul(fe2, fe2, se, all);
                V::Mul(fo2, fo2, so, all);
                V::Mul(fe3, fe3, se, all);
                V::Mul(fo3, fo3, so, all);
                V::Cast<half, float, H0>(he0, fe0, all);
                V::Cast<half, float, H1>(ho0, fo0, all);
                V::Cast<half, float, H0>(he1, fe1, all);
                V::Cast<half, float, H1>(ho1, fo1, all);
                V::Cast<half, float, H0>(he2, fe2, all);
                V::Cast<half, float, H1>(ho2, fo2, all);
                V::Cast<half, float, H0>(he3, fe3, all);
                V::Cast<half, float, H1>(ho3, fo3, all);
                V::Or(reinterpret_cast<V::RegTensor<uint16_t>&>(h0), reinterpret_cast<V::RegTensor<uint16_t>&>(he0),
                      reinterpret_cast<V::RegTensor<uint16_t>&>(ho0), all);
                V::Or(reinterpret_cast<V::RegTensor<uint16_t>&>(h1), reinterpret_cast<V::RegTensor<uint16_t>&>(he1),
                      reinterpret_cast<V::RegTensor<uint16_t>&>(ho1), all);
                V::Or(reinterpret_cast<V::RegTensor<uint16_t>&>(h2), reinterpret_cast<V::RegTensor<uint16_t>&>(he2),
                      reinterpret_cast<V::RegTensor<uint16_t>&>(ho2), all);
                V::Or(reinterpret_cast<V::RegTensor<uint16_t>&>(h3), reinterpret_cast<V::RegTensor<uint16_t>&>(he3),
                      reinterpret_cast<V::RegTensor<uint16_t>&>(ho3), all);
                V::StoreAlign<half, V::DataCopyMode::DATA_BLOCK_COPY>(outCursor + 0, h0, 129, all);
                V::StoreAlign<half, V::DataCopyMode::DATA_BLOCK_COPY>(outCursor + 16, h1, 129, all);
                V::StoreAlign<half, V::DataCopyMode::DATA_BLOCK_COPY>(outCursor + 32, h2, 129, all);
                V::StoreAlign<half, V::DataCopyMode::DATA_BLOCK_COPY>(outCursor + 48, h3, 129, all);
                qCursor += qPitchBytes * 4;
                outCursor += 64;
            }
        }
    }
}
} // namespace FwqmVcFast
#endif
