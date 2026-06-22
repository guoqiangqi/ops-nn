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
 * \file conv3d_dx_kernel_split_special_block.h
 * \brief Split-H only block scheduler for D=1, group=1, NCDHW I/O and NDHWC filter.
 */
#ifndef CONV3D_BACKPROP_INPUT_KERNEL_SPLIT_SPECIAL_BLOCK_H
#define CONV3D_BACKPROP_INPUT_KERNEL_SPLIT_SPECIAL_BLOCK_H

#include "conv3d_bp_input.h"
#include "basic_api/kernel_basic_intf.h"
#include "kernel_type.h"
#include "conv3d_dx_rowc_block.h"
#include "../../conv3d_backprop_input_v2_arch35_tiling_key.h"

namespace AscendC {

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
    typename biasType, int biasFormat, uint8_t b2Condition, uint8_t groupMode,
    uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scaleType = uint64_t,
    int scaleFormat = FORMAT_MAX>
class Conv3dDxKsSpecialBlock : public Conv3dDxOswBlock<filterType, filterFormat, dedyType, dedyFormat, yType,
    yFormat, biasType, biasFormat, b2Condition, TPL_SPLIT_KERNEL_H, groupMode, b1Condition, enableC04Flag, scaleType,
    scaleFormat> {
public:
    __aicore__ inline Conv3dDxKsSpecialBlock() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData, GM_ADDR bias = nullptr,
        GM_ADDR scale = nullptr)
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        InitTilingData(tilingData);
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
        this->dedx_.Init(&(tilingData->conv3DDxTiling), this->hasBias_);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102)
        this->dedx_.ctx.l0cOutGm_.SetGlobalBuffer((__gm__ float *)workSpace);
#endif
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= this->usedCoreNum_) {
            this->ProcessForUnUsedCore();
            return;
        }

        CalBasicBlock();
        this->dedx_.End();
    }

protected:
    int64_t kernelSplitStrideB_ = 0;
    uint64_t kSTailMCnt_ = 0;
    uint64_t kSM_ = 0;
    uint64_t kSTailM_ = 0;

    __aicore__ inline void InitTilingData(const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData* tilingData)
    {
        Conv3dDx<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType, biasFormat,
            b2Condition, TPL_SPLIT_KERNEL_H, groupMode, b1Condition, enableC04Flag, scaleType,
            scaleFormat>::InitTilingData(tilingData);
        this->dedx_.SetKernelSplitParams(tilingData->conv3DDxKSTiling.kSCoutFullLoad,
            tilingData->conv3DDxKSTiling.kSUseWorkSpace);
        this->singleShapeM_ = this->tiling_->singleCoreM;
        this->singleShapeK_ = static_cast<uint64_t>(this->tiling_->coutG) * this->tiling_->hk * this->tiling_->wk;
        this->singleShapeN_ = this->tiling_->singleCoreCin;
        this->singleShapeDin_ = 1;
        this->enableVecTrans_ = false;
        CalBasicBlockCnt();
        InitBasicBlockLoopDirect();
        this->InitBlockStride();
    }

    __aicore__ inline void CalBasicBlockCnt()
    {
        uint64_t kSCnt = static_cast<uint64_t>(this->tiling_->strideH);
        this->kSM_ = DivCeil(static_cast<uint64_t>(this->tiling_->hi), this->tiling_->strideH) * this->tiling_->wi;
        this->mCnt_ = DivCeil(this->kSM_, this->singleShapeM_);
        this->mCoreTail_ = this->kSM_ - (this->mCnt_ - 1) * this->singleShapeM_;

        uint64_t n = this->tiling_->cinG;
        this->nCnt_ = DivCeil(n, this->singleShapeN_);
        this->nCoreTail_ = n - (this->nCnt_ - 1) * this->singleShapeN_;

        this->dinCnt_ = 1;
        this->dinCoreTail_ = 1;
        uint64_t k = static_cast<uint64_t>(this->tiling_->cout) * this->tiling_->hk * this->tiling_->wk;
        this->coutGroupTail_ = k;
        this->totalCnt_ = kSCnt * static_cast<uint64_t>(this->tiling_->batch) * this->mCnt_ * this->nCnt_;

        uint64_t blockNum = GetBlockNum();
        this->usedCoreNum_ = this->totalCnt_ < blockNum ? this->totalCnt_ : blockNum;
        this->calRound_ = this->totalCnt_ / this->usedCoreNum_;
        this->tailCnt_ = this->totalCnt_ - this->calRound_ * this->usedCoreNum_;
    }

    __aicore__ inline void InitBasicBlockLoopDirect()
    {
        if (this->tiling_->hk / this->tiling_->strideH > 1 || this->mCnt_ > this->nCnt_) {
            this->loopDirect_ = LOOP_DMN;
        } else {
            this->loopDirect_ = LOOP_DNM;
        }
    }

    __aicore__ inline void CalBasicBlockIdx(uint64_t basicBlockIdx)
    {
        uint64_t mnCnt = this->mCnt_ * this->nCnt_;
        uint64_t batchMNCnt = static_cast<uint64_t>(this->tiling_->batch) * mnCnt;
        this->kSCoreIdx_ = basicBlockIdx / batchMNCnt;
        basicBlockIdx -= this->kSCoreIdx_ * batchMNCnt;
        this->batchCoreIdx_ = basicBlockIdx / mnCnt;
        basicBlockIdx -= this->batchCoreIdx_ * mnCnt;
        this->dCoreIdx_ = 0;

        if (this->loopDirect_ == LOOP_DMN) {
            this->mCoreIdx_ = basicBlockIdx / this->nCnt_;
            basicBlockIdx -= this->mCoreIdx_ * this->nCnt_;
            this->nCoreIdx_ = basicBlockIdx;
        } else {
            this->nCoreIdx_ = basicBlockIdx / this->mCnt_;
            basicBlockIdx -= this->nCoreIdx_ * this->mCnt_;
            this->mCoreIdx_ = basicBlockIdx;
        }
        this->groupCoreIdx_ = 0;
    }

    static __aicore__ inline int32_t CalcSubKernelBackPadUp(
        int32_t kernelSize, int32_t stride, int32_t backPad, int32_t idx)
    {
        int32_t subKernelSize = (kernelSize + stride - idx - 1) / stride;
        int32_t subKernelBackPadUpMax = subKernelSize - 1;
        int32_t missPointNum = 0;
        int32_t curIdx = kernelSize - idx - backPad - 1;
        if (curIdx > 0) {
            missPointNum = (curIdx - 1) / stride + 1;
        }
        return subKernelBackPadUpMax - missPointNum;
    }

    __aicore__ inline void InitKernelSplitStrideB()
    {
        kernelSplitStrideB_ = this->tiling_->wk * this->tiling_->cin;
    }

    __aicore__ inline void CalcBlockKSOffset(int32_t kernelIdx)
    {
        uint32_t alignedHoStartIdx = this->curHoStartIdx_ < 0 ? 0 : this->curHoStartIdx_;
        this->offsetB_ += static_cast<uint64_t>(this->kSCoreIdx_) * kernelSplitStrideB_;
        this->offsetC_ += static_cast<uint64_t>(kernelIdx) * this->tiling_->wi;
        this->offsetA_ += static_cast<uint64_t>(alignedHoStartIdx) * this->tiling_->wo;
    }

    __aicore__ inline void ReCalcMInfo(uint32_t kSTailIdx, uint32_t kernelIdx)
    {
        if (kSTailIdx != 0 && kernelIdx >= kSTailIdx) {
            this->kSTailMCnt_ = DivCeil(this->kSTailM_, this->singleShapeM_);
            this->mCoreTail_ = this->kSTailM_ - (this->kSTailMCnt_ - 1) * this->singleShapeM_;
        } else {
            this->mCoreTail_ = this->kSM_ - (this->mCnt_ - 1) * this->singleShapeM_;
        }
    }

    __aicore__ inline void SetIterateParams(uint64_t mCoreUse, uint32_t splitBaseHk, uint32_t baseHkIter,
        uint32_t splitTailHk, uint32_t kernelIdx)
    {
        uint64_t nCoreUse = (this->nCoreIdx_ == (this->nCnt_ - 1)) ? this->nCoreTail_ : this->singleShapeN_;
        uint32_t curSplitHk = this->kSCoreIdx_ < baseHkIter ? splitBaseHk : splitTailHk;
        int32_t curBackpropPadUp =
            CalcSubKernelBackPadUp(this->tiling_->hk, this->tiling_->strideH, this->tiling_->backpropPadUp,
                this->kSCoreIdx_);

        this->dedx_.SetSingleShapeParams(curSplitHk, curBackpropPadUp);
        this->dedx_.SetSingleShape(mCoreUse, this->singleShapeK_, nCoreUse, 1);
        this->dedx_.SetStartIdx(0, this->mCoreIdx_ * this->tiling_->singleCoreM,
            this->nCoreIdx_ * this->tiling_->singleCoreCin, 0);
        this->CalBasicBlockOffset();
        CalcBlockKSOffset(kernelIdx);
        this->dedx_.SetOutBackprop(this->dedyGm_[this->offsetA_]);
        this->dedx_.SetWeight(this->filterGm_[this->offsetB_]);

        if (unlikely(this->hasBias_)) {
            this->dedx_.SetBias(this->biasGm_[this->offsetBias_]);
        }

        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            this->dedx_.SetScale(this->scaleGm_[this->offsetScale_]);
        }
    }

    __aicore__ inline void CalBasicBlockCoreForSplitH(uint64_t blockIdx, uint64_t blockNum)
    {
        uint32_t splitBaseHk = DivCeil(this->tiling_->hk, this->tiling_->strideH);
        uint32_t splitTailHk = this->tiling_->hk / this->tiling_->strideH;
        uint32_t baseHkIter = splitTailHk == splitBaseHk ?
            this->tiling_->strideH : this->tiling_->hk - splitTailHk * this->tiling_->strideH;
        uint32_t kernelStartIdx = this->tiling_->padUp % this->tiling_->strideH;
        kernelStartIdx = kernelStartIdx == 0 ? 0 : this->tiling_->strideH - kernelStartIdx;
        uint32_t kSTailIdx = this->tiling_->hi - (this->tiling_->hi / this->tiling_->strideH) * this->tiling_->strideH;
        this->kSTailM_ = (static_cast<uint64_t>(this->tiling_->hi) / this->tiling_->strideH) * this->tiling_->wi;

        bool firstloadbias = false;
        for (uint64_t j = 0; j < this->calRound_; ++j) {
            CalBasicBlockIdx(j * blockNum + blockIdx);
            uint32_t kernelIdx = this->kSCoreIdx_ + kernelStartIdx;
            if (kernelIdx >= this->tiling_->strideH) {
                kernelIdx = kernelIdx - (kernelIdx / this->tiling_->strideH) * this->tiling_->strideH;
            }
            ReCalcMInfo(kSTailIdx, kernelIdx);

            uint64_t mCoreUse = 0;
            if (kSTailIdx != 0 && kernelIdx >= kSTailIdx) {
                if (this->mCoreIdx_ >= this->kSTailMCnt_) {
                    continue;
                }
                mCoreUse = (this->mCoreIdx_ == (this->kSTailMCnt_ - 1)) ? this->mCoreTail_ : this->singleShapeM_;
            } else {
                mCoreUse = (this->mCoreIdx_ == (this->mCnt_ - 1)) ? this->mCoreTail_ : this->singleShapeM_;
            }
            this->SetIterateParams(mCoreUse, splitBaseHk, baseHkIter, splitTailHk, kernelIdx);

            if (unlikely(this->hasBias_)) {
                this->IterateAllForBias(firstloadbias);
            } else {
                this->dedx_.IterateAll(this->yGm_[this->offsetC_], 0, false, false);
            }
        }
    }

    __aicore__ inline void CalBasicBlock()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        if (blockIdx < this->tailCnt_) {
            ++this->calRound_;
        }

        InitKernelSplitStrideB();
        CalBasicBlockCoreForSplitH(blockIdx, this->usedCoreNum_);

        if (unlikely(this->tiling_->isBiasFullLoad && this->hasBias_)) {
            this->dedx_.FreeBiasTensor();
        }
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_KERNEL_SPLIT_SPECIAL_BLOCK_H
