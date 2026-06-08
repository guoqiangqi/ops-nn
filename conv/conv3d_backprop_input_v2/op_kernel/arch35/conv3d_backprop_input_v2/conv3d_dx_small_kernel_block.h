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
 * \file conv3d_dx_small_kernel_block.h
 * \brief small-kernel specialization for D=1, group=1, NCDHW/NDHWC direct load.
 */
#ifndef CONV3D_BACKPROP_INPUT_SMALL_KERNEL_BLOCK_H
#define CONV3D_BACKPROP_INPUT_SMALL_KERNEL_BLOCK_H

#include "conv3d_backprop_input_v2.h"

namespace AscendC {

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
    typename biasType, int biasFormat, uint8_t b2Condition, typename scaleType = uint64_t, int scaleFormat = FORMAT_MAX>
class Conv3dDxSmallKernelBlock
    : public Conv3dDx<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType, biasFormat,
          b2Condition, TPL_NO_SPLIT_KERNEL, TPL_GROUP_MODE_ORIGIN, TPL_GM_TO_L1, false, scaleType, scaleFormat> {
public:
    __aicore__ inline Conv3dDxSmallKernelBlock() {};

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData, GM_ADDR bias = nullptr,
        GM_ADDR scale = nullptr)
    {
        InitTilingData(tilingData);

        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        this->filterGm_.SetGlobalBuffer((__gm__ filterType *)filter);
        this->dedyGm_.SetGlobalBuffer((__gm__ dedyType *)dedy);
        this->yGm_.SetGlobalBuffer((__gm__ yType *)y);
        if (unlikely(bias != nullptr)) {
            this->hasBias_ = true;
            this->biasGm_.SetGlobalBuffer((__gm__ biasType *)bias);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            this->scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
        }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102)
        this->InitMixCoreBuffer(workSpace);
#endif
        this->dedx_.Init(&(tilingData->conv3DDxTiling), this->hasBias_);
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        uint64_t blockIdx = GetAicBlockIdx();
        if (blockIdx >= usedCoreNum_) {
            this->dedx_.End();
            return;
        }

        uint64_t curCalRound = calRound_;
        if (blockIdx < tailCnt_) {
            ++curCalRound;
        }
        bool firstloadbias = false;
        for (uint64_t j = 0; j < curCalRound; ++j) {
            ProcessOneBlock(j * usedCoreNum_ + blockIdx, firstloadbias);
        }

        if ASCEND_IS_AIC_SCALAR {
            this->dedx_.FreeB1Tensor();
            if (unlikely(this->tiling_->isBiasFullLoad && this->hasBias_)) {
                this->dedx_.FreeBiasTensor();
            }
        }
        this->dedx_.End();
    }

protected:
    uint64_t mCnt_ = 1;
    uint64_t mCoreTail_ = 1;
    uint64_t totalCnt_ = 1;
    uint64_t usedCoreNum_ = 1;
    uint64_t calRound_ = 1;
    uint64_t tailCnt_ = 0;
    uint64_t singleShapeK_ = 1;
    uint64_t batchStrideA_ = 1;
    uint64_t batchStrideC_ = 1;
    uint64_t coutStrideA_ = 1;
    uint64_t cinStrideC_ = 1;

    __aicore__ inline void InitTilingData(const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData)
    {
        Conv3dDx<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType, biasFormat,
            b2Condition, TPL_NO_SPLIT_KERNEL, TPL_GROUP_MODE_ORIGIN, TPL_GM_TO_L1, false, scaleType,
            scaleFormat>::InitTilingData(tilingData);

        uint64_t m = static_cast<uint64_t>(this->tiling_->hi) * this->tiling_->wi;
        this->singleShapeM_ = this->tiling_->singleCoreM;
        this->singleShapeN_ = this->tiling_->cin;
        this->singleShapeDin_ = 1;
        singleShapeK_ = static_cast<uint64_t>(this->tiling_->cout) * this->tiling_->hk * this->tiling_->wk;

        mCnt_ = DivCeil(m, this->singleShapeM_);
        mCoreTail_ = m - (mCnt_ - 1) * this->singleShapeM_;
        totalCnt_ = static_cast<uint64_t>(this->tiling_->batch) * mCnt_;
        usedCoreNum_ = totalCnt_ < GetBlockNum() ? totalCnt_ : GetBlockNum();
        calRound_ = totalCnt_ / usedCoreNum_;
        tailCnt_ = totalCnt_ - calRound_ * usedCoreNum_;

        coutStrideA_ = static_cast<uint64_t>(this->tiling_->dout) * this->tiling_->ho * this->tiling_->wo;
        batchStrideA_ = coutStrideA_ * this->tiling_->cout;
        cinStrideC_ = static_cast<uint64_t>(this->tiling_->di) * this->tiling_->hi * this->tiling_->wi;
        batchStrideC_ = cinStrideC_ * this->tiling_->cin;
    }

    __aicore__ inline void ProcessOneBlock(uint64_t basicBlockIdx, bool &firstloadbias)
    {
        uint32_t batchIdx = static_cast<uint32_t>(basicBlockIdx / mCnt_);
        uint64_t mCoreIdx = basicBlockIdx - static_cast<uint64_t>(batchIdx) * mCnt_;
        uint64_t mCoreUse = (mCoreIdx == (mCnt_ - 1)) ? mCoreTail_ : this->singleShapeM_;

        uint64_t mStart = mCoreIdx * this->tiling_->singleCoreM;
        this->dedx_.SetBatchCoreIdx(batchIdx);
        this->dedx_.SetSingleShape(mCoreUse, singleShapeK_, this->singleShapeN_, 1);
        this->dedx_.SetStartIdx(0, mStart, 0, 0);

        int32_t curHoStartIdx = this->dedx_.ctx.curHoStartIdx_;
        if (curHoStartIdx >= static_cast<int32_t>((this->tiling_->ho - 1) * this->tiling_->strideH + 1)) {
            return;
        }

        uint32_t alignedHoStartIdx =
            curHoStartIdx < 0 ? 0 : ((curHoStartIdx + this->tiling_->strideH - 1) / this->tiling_->strideH);
        uint64_t offsetA = static_cast<uint64_t>(batchIdx) * batchStrideA_ +
                           static_cast<uint64_t>(alignedHoStartIdx) * this->tiling_->wo;
        uint64_t offsetC = static_cast<uint64_t>(batchIdx) * batchStrideC_ + mStart;

        this->dedx_.SetOutBackprop(this->dedyGm_[offsetA]);
        this->dedx_.SetWeight(this->filterGm_[0]);
        if (unlikely(this->hasBias_)) {
            this->offsetBias_ = 0;
            this->dedx_.SetBias(this->biasGm_[0]);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            this->dedx_.SetScale(this->scaleGm_[0]);
        }

        if (unlikely(this->hasBias_)) {
            this->CalcBiasFullLoadFlag();
            this->freeBiasFlag_ = this->fullLoadBiasFlag_ && firstloadbias;
            this->dedx_.IterateAll(this->yGm_[offsetC], 0, this->fullLoadBiasFlag_, this->freeBiasFlag_);
            if (this->fullLoadBiasFlag_) {
                firstloadbias = true;
            }
            this->fullLoadBiasFlag_ = false;
        } else {
            this->dedx_.IterateAll(this->yGm_[offsetC], 0, false, false);
        }
    }
};

template <int filterFormat, int dedyFormat, int yFormat>
__aicore__ inline constexpr bool IsConv3dDxSmallKernelFormat()
{
    return filterFormat == FORMAT_NDHWC && dedyFormat == FORMAT_NCDHW && yFormat == FORMAT_NCDHW;
}

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_BLOCK_H
