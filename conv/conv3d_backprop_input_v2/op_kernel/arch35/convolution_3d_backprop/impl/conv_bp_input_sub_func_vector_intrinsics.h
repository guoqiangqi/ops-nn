/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_input_sub_func_vector_intrinsics.h
 * \brief Vector instruction wrappers for interleave, gather and polyphase transforms
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_VECTOR_INTRINSICS_H
#define CONV3D_BP_INPUT_SUB_FUNC_VECTOR_INTRINSICS_H

#include "conv_bp_input_sub_func_utils.h"

namespace Convolution3DBackpropFunc {

template <class ReDstT>
__simd_vf__ inline void InterleaveKernelSplitNormal(__ubuf__ ReDstT* src0Ptr, __ubuf__ ReDstT* src1Ptr,
                                                    __ubuf__ ReDstT* dst0Ptr, __ubuf__ ReDstT* dst1Ptr, uint32_t vfLen,
                                                    uint32_t doubleVfLen, uint16_t repeatTimes)
{
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<ReDstT, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<ReDstT> src0;
    AscendC::Reg::RegTensor<ReDstT> src1;
    AscendC::Reg::RegTensor<ReDstT> dst0;
    AscendC::Reg::RegTensor<ReDstT> dst1;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        AscendC::Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        AscendC::Reg::LoadAlign(src1, src1Ptr + i * vfLen);
        // Interleave指令不支持hif8，需要伪装成uint8
        AscendC::Reg::Interleave(dst0, dst1, src0, src1);
        AscendC::Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        AscendC::Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

template <class ReDstT>
__simd_vf__ inline void InterleaveKernelSplit1x1(__ubuf__ ReDstT* src0Ptr, __ubuf__ ReDstT* dst0Ptr,
                                                 __ubuf__ ReDstT* dst1Ptr, uint32_t vfLen, uint32_t doubleVfLen,
                                                 uint16_t repeatTimes)
{
    AscendC::Reg::MaskReg preg = AscendC::Reg::CreateMask<ReDstT, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<ReDstT> src0;
    AscendC::Reg::RegTensor<ReDstT> src1;
    AscendC::Reg::RegTensor<ReDstT> dst0;
    AscendC::Reg::RegTensor<ReDstT> dst1;
    ReDstT scalarValue = 0;
    for (uint16_t i = 0; i < repeatTimes; i++) {
        AscendC::Reg::LoadAlign(src0, src0Ptr + i * vfLen);
        AscendC::Reg::Duplicate(src1, scalarValue);
        AscendC::Reg::Interleave(dst0, dst1, src0, src1);
        AscendC::Reg::StoreAlign(dst0Ptr + i * doubleVfLen, dst0, preg);
        AscendC::Reg::StoreAlign(dst1Ptr + i * doubleVfLen, dst1, preg);
    }
}

template <class IndexT>
__simd_vf__ inline void ExpandGatherIdxByStride(__ubuf__ IndexT* idxAddr, uint16_t repeatTimes, uint16_t numPerRepeat,
                                                uint16_t initialDstOffset, uint32_t mask, IndexT cinStride)
{
    AscendC::Reg::RegTensor<IndexT> idxReg;
    AscendC::Reg::LoadAlign<IndexT>(idxReg, idxAddr);
    AscendC::Reg::MaskReg maskReg = AscendC::Reg::UpdateMask<IndexT>(mask);

    uint16_t dstOffset = initialDstOffset;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        // cinG * hk * wk * [0, 1, ..., c0 - 1] + (i + 1) * hk * wk
        AscendC::Reg::Adds<IndexT, IndexT>(idxReg, idxReg, cinStride, maskReg);
        AscendC::Reg::StoreAlign<IndexT>(idxAddr + dstOffset, idxReg, maskReg);
        dstOffset += numPerRepeat;
    }
}

template <class SrcBT, class IndexT>
__simd_vf__ inline void GatherDn2Nz4Group(__ubuf__ IndexT* idxAddr, __ubuf__ SrcBT* srcAddr, __ubuf__ SrcBT* dstAddr,
                                          uint16_t cout1G, uint16_t hkWk, uint16_t cin1GIterMax,
                                          uint32_t srcCout1GStride, uint32_t srcCin1GStride, uint32_t dstCout1GStride,
                                          uint32_t dstKStride, uint32_t dstCin1GStride)
{
    AscendC::Reg::RegTensor<SrcBT> gatherReg;
    AscendC::Reg::RegTensor<IndexT> idxReg;
    AscendC::Reg::MaskReg maskReg = AscendC::Reg::CreateMask<SrcBT, AscendC::Reg::MaskPattern::ALL>();

    // copy index from ub to reg
    AscendC::Reg::LoadAlign<IndexT>(idxReg, idxAddr);

    for (uint16_t cout1GIdx = 0; cout1GIdx < cout1G; ++cout1GIdx) {
        for (uint16_t kIdx = 0; kIdx < hkWk; ++kIdx) {
            for (uint16_t cin1GIdx = 0; cin1GIdx < cin1GIterMax; ++cin1GIdx) {
                uint32_t srcOffset = cout1GIdx * srcCout1GStride + cin1GIdx * srcCin1GStride + kIdx;
                uint32_t dstOffset = cout1GIdx * dstCout1GStride + kIdx * dstKStride + cin1GIdx * dstCin1GStride;

                // gather data from ub to reg according to gather index
                AscendC::Reg::Gather<SrcBT, SrcBT, IndexT>(gatherReg, srcAddr + srcOffset, idxReg, maskReg);
                // copy gather output data from reg to ub
                AscendC::Reg::StoreAlign<SrcBT>(dstAddr + dstOffset, gatherReg, maskReg);
            }
        }
    }
}

template <class SrcBT, class IndexT>
__simd_vf__ inline void GatherDn2Nz4C04(__ubuf__ IndexT* idxAddr, __ubuf__ SrcBT* srcAddr, __ubuf__ SrcBT* dstAddr,
                                        __ubuf__ uint32_t* maskAddr, uint16_t k1, uint16_t n1IterMax,
                                        uint32_t srcN1Stride, uint32_t srcK1Stride, uint32_t dstN1Stride,
                                        uint32_t dstK1Stride)
{
    AscendC::Reg::RegTensor<SrcBT> gatherReg;
    AscendC::Reg::RegTensor<IndexT> idxReg;
    AscendC::Reg::MaskReg maskReg = AscendC::Reg::CreateMask<SrcBT, AscendC::Reg::MaskPattern::ALL>();
    // copy index from ub to reg
    AscendC::Reg::LoadAlign<IndexT>(idxReg, idxAddr);

    for (uint16_t k1Idx = k1; k1Idx > 1; --k1Idx) {
        for (uint16_t n1Idx = 0; n1Idx < n1IterMax; ++n1Idx) {
            uint32_t srcOffset = n1Idx * srcN1Stride + (k1Idx - 1) * srcK1Stride;
            uint32_t dstOffset = n1Idx * dstN1Stride + (k1 - k1Idx) * dstK1Stride;

            AscendC::Reg::Gather<SrcBT, SrcBT, IndexT>(gatherReg, srcAddr + srcOffset, idxReg, maskReg);
            AscendC::Reg::StoreAlign<SrcBT>(dstAddr + dstOffset, gatherReg, maskReg);
        }
    }

    AscendC::Reg::MaskReg tailMaskReg = AscendC::Reg::CreateMask<SrcBT, AscendC::Reg::MaskPattern::ALL>();
    // copy mask from ub to reg
    AscendC::Reg::LoadAlign<uint32_t>(tailMaskReg, maskAddr);
    for (uint16_t n1Idx = 0; n1Idx < n1IterMax; ++n1Idx) {
        uint32_t srcOffset = n1Idx * srcN1Stride;
        uint32_t dstOffset = n1Idx * dstN1Stride + (k1 - 1) * dstK1Stride;

        AscendC::Reg::Gather<SrcBT, SrcBT, IndexT>(gatherReg, srcAddr + srcOffset, idxReg, tailMaskReg);
        AscendC::Reg::StoreAlign<SrcBT>(dstAddr + dstOffset, gatherReg, maskReg);
    }
}

constexpr uint32_t POLYPHASE_INTRIN_C0 = 16U;
constexpr uint32_t POLYPHASE_INTRIN_VECTOR_BF16 = AscendC::VECTOR_REG_WIDTH / sizeof(bfloat16_t);
constexpr uint32_t POLYPHASE_INTRIN_VECTOR_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);

/**
 * raw ND=[N,Kcompact] -> B1 NZ=[Cout1,q,N1,C0,C0]。
 * raw 的 tap 按原核 r+s*t 递增存放；gather 使用 q-1-h，保证 B1 中 h
 * 对应原核 r+s*(q-1-h)，与 Load3D 递增窗口严格配对。
 */
__simd_vf__ inline void PolyphaseFilterDn2Nz(__ubuf__ uint16_t* index, __ubuf__ bfloat16_t* raw,
                                             __ubuf__ bfloat16_t* nz, uint16_t coutBlocks, uint16_t q,
                                             uint16_t kCompact)
{
    AscendC::Reg::RegTensor<uint16_t> indexReg;
    AscendC::Reg::RegTensor<bfloat16_t> valueReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<bfloat16_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::LoadAlign(indexReg, index);
    for (uint16_t coutBlock = 0; coutBlock < coutBlocks; ++coutBlock) {
        for (uint16_t h = 0; h < q; ++h) {
            const uint32_t srcBase = static_cast<uint32_t>(coutBlock) * POLYPHASE_INTRIN_C0 * q + (q - 1U - h);
            const uint32_t dstBase =
                (static_cast<uint32_t>(coutBlock) * q + h) * POLYPHASE_INTRIN_C0 * POLYPHASE_INTRIN_C0;
            AscendC::Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(valueReg, raw + srcBase, indexReg, fullMask);
            AscendC::Reg::StoreAlign(nz + dstBase, valueReg, fullMask);
            AscendC::Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(valueReg, raw + srcBase + 8U * kCompact,
                                                                  indexReg, fullMask);
            AscendC::Reg::StoreAlign(nz + dstBase + POLYPHASE_INTRIN_VECTOR_BF16, valueReg, fullMask);
        }
    }
}

/** s=3/4/5 的 phase-major -> 连续 W 变换。 */
template <uint32_t STRIDE>
__simd_vf__ inline void GatherPhaseMajorToW(__ubuf__ uint16_t* index, __ubuf__ bfloat16_t* src,
                                            __ubuf__ bfloat16_t* dst, uint16_t nAlign, uint16_t mAlign,
                                            uint16_t outputRowAlign)
{
    AscendC::Reg::RegTensor<uint16_t> indexReg;
    AscendC::Reg::RegTensor<bfloat16_t> valueReg;
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<bfloat16_t, AscendC::Reg::MaskPattern::ALL>();
    const uint16_t repeats = outputRowAlign / POLYPHASE_INTRIN_VECTOR_BF16;
    for (uint16_t n = 0; n < nAlign; ++n) {
        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            const uint32_t vectorOffset = static_cast<uint32_t>(repeat) * POLYPHASE_INTRIN_VECTOR_BF16;
            AscendC::Reg::LoadAlign(indexReg, index + vectorOffset);
            AscendC::Reg::Gather<bfloat16_t, bfloat16_t, uint16_t>(
                valueReg, src + static_cast<uint32_t>(n) * mAlign, indexReg, fullMask);
            AscendC::Reg::StoreAlign(dst + static_cast<uint32_t>(n) * outputRowAlign + vectorOffset, valueReg,
                                     fullMask);
        }
    }
}

constexpr AscendC::Reg::CastTrait POLYPHASE_INTRIN_CAST_FP32_TO_BF16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

/** bank 内完成 FP32 bias 广播相加与 BF16 转换。 */
__simd_vf__ inline void PolyphaseAddBiasCast(__ubuf__ float* source, __ubuf__ float* bias,
                                             __ubuf__ bfloat16_t* destination, uint16_t stride, uint16_t nCount,
                                             uint16_t nPitch, uint16_t mAlign)
{
    AscendC::Reg::RegTensor<float> sourceReg;
    AscendC::Reg::RegTensor<float> biasReg;
    AscendC::Reg::RegTensor<float> sumReg;
    AscendC::Reg::RegTensor<bfloat16_t> outputReg;
    for (uint16_t phase = 0U; phase < stride; ++phase) {
        for (uint16_t n = 0U; n < nCount; ++n) {
            uint32_t remaining = mAlign;
            const uint32_t row = (static_cast<uint32_t>(phase) * nPitch + n) * mAlign;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(biasReg, bias + n);
            for (uint32_t offset = 0U; offset < mAlign; offset += POLYPHASE_INTRIN_VECTOR_FP32) {
                AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::LoadAlign(sourceReg, source + row + offset);
                AscendC::Reg::Add(sumReg, sourceReg, biasReg, mask);
                AscendC::Reg::Cast<bfloat16_t, float, POLYPHASE_INTRIN_CAST_FP32_TO_BF16>(outputReg, sumReg, mask);
                AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                    destination + row + offset, outputReg, mask);
            }
        }
    }
}

__simd_vf__ inline void PolyphaseCastNoBias(__ubuf__ float* source, __ubuf__ bfloat16_t* destination, uint16_t stride,
                                            uint16_t nCount, uint16_t nPitch, uint16_t mAlign)
{
    AscendC::Reg::RegTensor<float> sourceReg;
    AscendC::Reg::RegTensor<bfloat16_t> outputReg;
    for (uint16_t phase = 0U; phase < stride; ++phase) {
        for (uint16_t n = 0U; n < nCount; ++n) {
            uint32_t remaining = mAlign;
            const uint32_t row = (static_cast<uint32_t>(phase) * nPitch + n) * mAlign;
            for (uint32_t offset = 0U; offset < mAlign; offset += POLYPHASE_INTRIN_VECTOR_FP32) {
                AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remaining);
                AscendC::Reg::LoadAlign(sourceReg, source + row + offset);
                AscendC::Reg::Cast<bfloat16_t, float, POLYPHASE_INTRIN_CAST_FP32_TO_BF16>(outputReg, sourceReg, mask);
                AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                    destination + row + offset, outputReg, mask);
            }
        }
    }
}

} // namespace Convolution3DBackpropFunc

#endif
