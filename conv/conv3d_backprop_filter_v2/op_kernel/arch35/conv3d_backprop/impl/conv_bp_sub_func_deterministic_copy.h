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
 * \file conv_bp_sub_func_deterministic_copy.h
 * \brief
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_COPY_H
#define CONV3D_BP_FILTER_SUB_FUNC_DETERMINISTIC_COPY_H

namespace ConvolutionBackpropFunc {

template <class Intf>
static __aicore__ inline void DataCopyPadBaseNUndivided(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                        const uint32_t srcStride,
                                                        const CutDeterMinisticMNSize& cutMNSize)
{
    uint64_t srcSize = cutMNSize.curNSize * cutMNSize.curMSize;
    uint64_t wkCnt = ShiftCeilM0(self->ctx.tiling_->baseN, BLOCK_CUBE) < self->ctx.hwK_ ?
                         ShiftCeilM0(self->ctx.tiling_->baseN, BLOCK_CUBE) :
                         self->ctx.hwK_;
    LoopModeParams loopParams;
    DataCopyExtParams ub2GmParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = cutMNSize.curMSize;
    loopParams.loop1SrcStride = BLOCK_CUBE * srcStride * DST_DTYPE_BYTES;
    loopParams.loop1DstStride = self->ctx.tiling_->cin1G * self->ctx.dhwK_ * DST_DTYPE_BYTES;
    ub2GmParams.blockLen = DST_DTYPE_BYTES; // len:byte
    ub2GmParams.dstStride = (self->ctx.dhwK_ - 1) * DST_DTYPE_BYTES;
    for (uint64_t j = 0; j < srcStride; j++) {
        uint64_t totalHwk = wkCnt * self->ctx.curNIdx_ + j;
        uint64_t tailNSize = self->ctx.singleShapeCin_ - cutMNSize.usedNSize / self->ctx.hwK_ -
                             j / self->ctx.hwK_ * BLOCK_CUBE;
        ub2GmParams.blockCount = (tailNSize > BLOCK_CUBE) ? BLOCK_CUBE : tailNSize;
        uint64_t srcOffset = j * BLOCK_CUBE;
        uint64_t dstOffset = (static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM +
                              static_cast<uint64_t>(cutMNSize.usedMSize)) *
                                 self->ctx.dhwK_ * self->ctx.tiling_->cin1G +
                             (totalHwk / self->ctx.hwK_) * (self->ctx.dhwK_ * BLOCK_CUBE) + totalHwk % self->ctx.hwK_ +
                             static_cast<uint64_t>(cutMNSize.usedNSize) * self->ctx.tiling_->dk;
        SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
        DataCopyPad<typename Intf::DstT, PaddingMode::Compact>(output[dstOffset],
                                                               self->ctx.vecOutBuf_[srcSize + srcOffset], ub2GmParams);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }
}

template <class Intf>
static __aicore__ inline void DataCopyPadBaseNUndividedForNDHWC(Intf* self,
                                                                const GlobalTensor<typename Intf::DstT>& output,
                                                                const uint32_t srcStride,
                                                                const CutDeterMinisticMNSize& cutMNSize)
{
    uint64_t srcSize = cutMNSize.curNSize * cutMNSize.curMSize;
    uint64_t wkCnt = ShiftCeilM0(self->ctx.tiling_->baseN, BLOCK_CUBE) < self->ctx.hwK_ ?
                         ShiftCeilM0(self->ctx.tiling_->baseN, BLOCK_CUBE) :
                         self->ctx.hwK_;
    LoopModeParams loopParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = cutMNSize.curMSize;
    loopParams.loop1SrcStride = BLOCK_CUBE * srcStride * DST_DTYPE_BYTES;
    loopParams.loop1DstStride = self->ctx.tiling_->cin1G * self->ctx.dhwK_ * DST_DTYPE_BYTES;
    DataCopyExtParams ub2GmParams;
    ub2GmParams.blockLen = self->ctx.singleShapeCin_ * DST_DTYPE_BYTES;
    ub2GmParams.dstStride = (self->ctx.tiling_->cin1G - self->ctx.singleShapeCin_) * DST_DTYPE_BYTES;
    ub2GmParams.srcStride = (BLOCK_CUBE - self->ctx.singleShapeCin_) * DST_DTYPE_BYTES >> 5;
    ub2GmParams.blockCount = srcStride;
    uint64_t coutIdx = static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM +
                       static_cast<uint64_t>(cutMNSize.usedMSize);
    uint64_t dstOffset = coutIdx * self->ctx.hwK_ * self->ctx.tiling_->cin1G +
                         wkCnt * self->ctx.tiling_->cin1G * self->ctx.curNIdx_ +
                         static_cast<uint64_t>(cutMNSize.usedNSize) * self->ctx.tiling_->dk;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(output[dstOffset], self->ctx.vecOutBuf_[srcSize], ub2GmParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}

template <class Intf>
static __aicore__ inline void DataCopyPadDkEqOne(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                 const CutDeterMinisticMNSize& cutMNSize, const uint64_t baseCin)
{
    uint64_t srcSize = cutMNSize.curNSize * cutMNSize.curMSize;
    DataCopyExtParams ub2GmParams;
    uint64_t dstOffset = (static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM +
                          static_cast<uint64_t>(cutMNSize.usedMSize)) *
                             self->ctx.dhwK_ * self->ctx.tiling_->cin1G +
                         static_cast<uint64_t>(self->ctx.curNIdx_) * self->ctx.tiling_->baseN +
                         static_cast<uint64_t>(cutMNSize.usedNSize);
    if (cutMNSize.isNTail) {
        uint64_t tailNSize = (self->ctx.singleShapeCin_ * self->ctx.hwK_ - cutMNSize.usedNSize);
        ub2GmParams.srcStride = ((cutMNSize.curNSize - tailNSize) * DST_DTYPE_BYTES) >> ONE_BLK_SHIFT_SIZE;
        ub2GmParams.blockLen = tailNSize * DST_DTYPE_BYTES;
        ub2GmParams.dstStride = (self->ctx.tiling_->cin1G * self->ctx.hwK_ - tailNSize) * DST_DTYPE_BYTES;
    } else {
        ub2GmParams.srcStride = 0;
        ub2GmParams.blockLen = cutMNSize.curNSize * DST_DTYPE_BYTES;
        uint64_t shapeCin = self->ctx.singleShapeCin_ < baseCin ? self->ctx.singleShapeCin_ : baseCin;
        ub2GmParams.dstStride = (self->ctx.tiling_->cin1G - shapeCin) * self->ctx.hwK_ * DST_DTYPE_BYTES;
    }
    ub2GmParams.blockCount = cutMNSize.curMSize;
    DataCopyPad(output[dstOffset], self->ctx.vecOutBuf_[srcSize], ub2GmParams);
}

template <class Intf>
static __aicore__ inline void DataCopyPadDkEqOneForDHWCN(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                         const CutDeterMinisticMNSize& cutMNSize,
                                                         const uint64_t srcStride)
{
    uint64_t srcSize = cutMNSize.curNSize * cutMNSize.curMSize;
    uint64_t wkCnt = ShiftCeilM0(self->ctx.tiling_->baseN, BLOCK_CUBE) < self->ctx.hwK_ ?
                         ShiftCeilM0(self->ctx.tiling_->baseN, BLOCK_CUBE) :
                         self->ctx.hwK_;
    uint64_t dstOffset = (static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM +
                          static_cast<uint64_t>(cutMNSize.usedMSize)) +
                         static_cast<uint64_t>(self->ctx.curNIdx_) * wkCnt * self->ctx.tiling_->cin1G *
                             self->ctx.tiling_->cout +
                         static_cast<uint64_t>(cutMNSize.usedNSize) / srcStride * self->ctx.tiling_->cout;
    LoopModeParams loopParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = srcStride;
    uint64_t baseCin = CeilHkWk(cutMNSize.curNSize, srcStride); // Cin1*Cin0
    loopParams.loop1SrcStride = baseCin * cutMNSize.curMSize * DST_DTYPE_BYTES;
    loopParams.loop1DstStride = self->ctx.tiling_->cin1G * self->ctx.tiling_->cout * DST_DTYPE_BYTES;

    uint64_t shapeCin = self->ctx.singleShapeCin_ < baseCin ? self->ctx.singleShapeCin_ : baseCin;
    uint64_t tailNSize = cutMNSize.curMSize;
    DataCopyExtParams ub2GmParams;
    ub2GmParams.srcStride = 0;
    ub2GmParams.blockLen = tailNSize * DST_DTYPE_BYTES;
    ub2GmParams.dstStride = (self->ctx.tiling_->cout - tailNSize) * DST_DTYPE_BYTES;
    uint64_t tailN = shapeCin;
    if (cutMNSize.isNTail) {
        tailN = (self->ctx.singleShapeCin_ * srcStride - cutMNSize.usedNSize) / srcStride;
    }
    ub2GmParams.blockCount = tailN;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad<typename Intf::DstT, PaddingMode::Compact>(output[dstOffset], self->ctx.vecOutBuf_[srcSize],
                                                           ub2GmParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}

template <class Intf>
static __aicore__ inline void DataCopyPadDkEqOneForNDHWC(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                         const CutDeterMinisticMNSize& cutMNSize,
                                                         const uint64_t baseCin)
{
    uint64_t srcSize = cutMNSize.curNSize * cutMNSize.curMSize;
    DataCopyExtParams ub2GmParams;
    uint64_t dstOffset = (static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM +
                          static_cast<uint64_t>(cutMNSize.usedMSize)) *
                             self->ctx.hwK_ * self->ctx.tiling_->cin1G +
                         static_cast<uint64_t>(self->ctx.curNIdx_) * self->ctx.tiling_->baseN +
                         static_cast<uint64_t>(cutMNSize.usedNSize) / self->ctx.hwK_;
    uint64_t shapeCin = self->ctx.singleShapeCin_ < baseCin ? self->ctx.singleShapeCin_ : baseCin;
    uint64_t tailN = shapeCin;
    if (cutMNSize.isNTail) {
        tailN = (self->ctx.singleShapeCin_ * self->ctx.hwK_ - cutMNSize.usedNSize) / self->ctx.hwK_;
    }

    uint64_t tailNSize = tailN;
    ub2GmParams.srcStride = ((baseCin - tailNSize) * DST_DTYPE_BYTES) >> ONE_BLK_SHIFT_SIZE;
    ub2GmParams.blockLen = tailNSize * DST_DTYPE_BYTES;
    ub2GmParams.dstStride = (self->ctx.tiling_->cin1G - tailNSize) * DST_DTYPE_BYTES;
    ub2GmParams.blockCount = cutMNSize.curMSize * self->ctx.hwK_;
    DataCopyPad(output[dstOffset], self->ctx.vecOutBuf_[srcSize], ub2GmParams);
}

} // namespace ConvolutionBackpropFunc

#endif
