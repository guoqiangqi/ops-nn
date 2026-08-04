/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_sub_func_load_gm_to_l1b_util.h
 * \brief B1 loading shared utilities: size calc and SIMD gather
 */

#ifndef CONV3D_BP_SUB_FUNC_LOAD_GM_TO_L1B_UTIL_H
#define CONV3D_BP_SUB_FUNC_LOAD_GM_TO_L1B_UTIL_H

#include "conv_bp_math_util.h"
#include "../../../../inc/macro.h"

using AscendC::LocalTensor;

namespace Convolution3DBackpropFunc {

template <class Intf>
__aicore__ inline uint32_t CalcCurCinSizeB1(Intf* self, uint32_t curCinIdx)
{
    uint32_t curCinSize = self->ctx.tiling_->baseN;
    // consider tail
    uint32_t curCinRemain = self->ctx.singleShapeCin_ - curCinIdx;
    curCinSize = curCinSize < curCinRemain ? curCinSize : curCinRemain;
    return curCinSize;
}

template <class Intf, bool ksCoutFullLoad>
__aicore__ inline void CalcCoutIndexAndSizeB1(Intf* self, uint64_t kIdx, uint32_t& curCoutIdx, uint32_t& curCoutSize)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        if (ksCoutFullLoad) { // cout全载场景
            curCoutSize = self->ctx.tiling_->singleCoreCout;
            return;
        }
    }

    // 考虑到Preload的场景，L1的载入量要根据传入的KIdx确定，不能使用全局变量
    uint32_t kbL1Size = 0;
    if (unlikely(kIdx >= self->ctx.kIterStepKbTail)) {
        kbL1Size = (self->ctx.stepKbTail - 1) * self->ctx.tiling_->baseK + self->ctx.tailK_;
    } else {
        kbL1Size = self->ctx.curStepKb_ * self->ctx.tiling_->baseK;
    }

    if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
        curCoutIdx = kIdx * self->ctx.tiling_->baseK / self->ctx.splitHkWkList_[self->ctx.splitIndex_];
    } else {
        curCoutIdx = DivHkWk<Intf>(self, kIdx * self->ctx.tiling_->baseK);
    }
    curCoutSize = DivHkWk<Intf>(self, kbL1Size);

    uint32_t curCoutRemain = self->ctx.singleShapeCout_ - curCoutIdx;
    curCoutSize = curCoutSize < curCoutRemain ? curCoutSize : curCoutRemain;
    if (self->ctx.enableSplitK_) {
        curCoutIdx += self->ctx.curCoutStartIdx_;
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

} // namespace Convolution3DBackpropFunc

#endif
