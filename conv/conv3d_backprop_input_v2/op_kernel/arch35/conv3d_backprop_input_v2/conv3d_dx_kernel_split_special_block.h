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
 * \brief Specialized kernel split block for D=1, group=1, NCDHW I/O, NDHWC filter,
 *        B matrix L1 full load scenario.
 *
 *        Compared to Conv3dDxKsBlock, this implementation removes:
 *        - Split HW mode branching (only Split H is supported)
 *        - D > 1 depth loop (D=1, dinCnt_=1, dinCoreTail_=1)
 *        - Group > 1 branching (group=1 only)
 *        - Vec transpose logic (NDHWC filter doesn't need it)
 *        - kSUseWorkSpace_ handling (never used)
 *        - kSCoutFullLoad_ handling (B is always full loaded, not cout full load)
 *        - Non-NCDHW output format branching in offset calculation
 *        - Non-NDHWC filter format branching in strideB init
 *        - Bias and scale handling (not supported in this path)
 *        - CrossCoreWaitVecTrans (no vec transpose pipeline sync needed)
 *
 *        These removals reduce scalar overhead on the critical path,
 *        improving kernel performance for the targeted scenario.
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
    typename biasType, int biasFormat,
    uint8_t b2Condition, uint8_t groupMode,
    uint8_t b1Condition = TPL_GM_TO_L1,
    bool enableC04Flag = false, typename scaleType = uint64_t, int scaleFormat = FORMAT_MAX>
class Conv3dDxKsSpecialBlock : public Conv3dDxOswBlock<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType, biasFormat,
    b2Condition, TPL_SPLIT_KERNEL_H, groupMode, b1Condition, enableC04Flag, scaleType, scaleFormat> {
public:
    __aicore__ inline Conv3dDxKsSpecialBlock() {};
    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData,
                                GM_ADDR bias = nullptr, GM_ADDR scale = nullptr)
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        // Initialize tiling data (overridden, simplified)
        InitTilingData(tilingData);

        // NDHWC filter: always read from original filter buffer, no vec transpose workspace
        this->filterGm_.SetGlobalBuffer((__gm__ filterType *)filter);
        this->dedyGm_.SetGlobalBuffer((__gm__ dedyType *)dedy);
        this->yGm_.SetGlobalBuffer((__gm__ yType *)y);

        // Bias and scale not supported in special kernel path
        this->dedx_.Init(&(tilingData->conv3DDxTiling), false);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102)
        this->dedx_.ctx.l0cOutGm_.SetGlobalBuffer((__gm__ float *)workSpace);
#endif
    }

    __aicore__ inline void Process() {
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

    /*!
     * \brief Initialize tiling data - simplified for special kernel.
     *
     * Removes:
     * - kSUseWorkSpace_ reading (always 0, no workspace for output rearrangement)
     * - kSCoutFullLoad reading (always 0, B matrix is full loaded instead)
     * - enableVecTrans_ reading (always false for NDHWC filter)
     * - SetKernelSplitParams call with workspace params (not needed)
     *
     * Preserves:
     * - Base tiling data initialization (shapes, strides, etc.)
     * - singleShapeM_/N_/K_/Din_ for block iteration
     * - Block count calculation and loop direction init
     */
    __aicore__ inline void InitTilingData(const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData* tilingData) {
        // Call base class InitTilingData to set tiling_ and params_
        Conv3dDx<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType, biasFormat,
            b2Condition, TPL_SPLIT_KERNEL_H, groupMode, b1Condition, enableC04Flag, scaleType, scaleFormat>::InitTilingData(tilingData);

        // Special kernel: no workspace, no cout full load, no vec transpose
        // SetKernelSplitParams with kSCoutFullLoad=0, kSUseWorkSpace=0
        this->dedx_.SetKernelSplitParams(0, 0);

        // singleShapeK_ = coutG * hk * wk (group=1, so coutG = cout)
        this->singleShapeM_ = this->tiling_->singleCoreM;
        this->singleShapeK_ = static_cast<uint64_t>(this->tiling_->coutG) * this->tiling_->hk * this->tiling_->wk;
        this->singleShapeN_ = this->tiling_->singleCoreCin;
        // D=1: singleShapeDin_ is always 1
        this->singleShapeDin_ = 1;

        CalBasicBlockCnt();
        InitBasicBlockLoopDirect();
        this->InitBlockStride();
    }

    /*!
     * \brief Calculate basic block counts - simplified for D=1, group=1.
     *
     * Compared to Conv3dDxKsBlock::CalBasicBlockCnt():
     * - Removes Split HW branching (only Split H: kSCnt = strideH, kSM_ = (hi/strideH) * wi)
     * - Removes D > 1 branching (dinCnt_ = di = 1, dinCoreTail_ = 1)
     * - group=1: no group dimension in totalCnt_
     * - Simplified totalCnt_ = strideH * batch * 1 * 1 * mCnt_ * nCnt_
     */
    __aicore__ inline void CalBasicBlockCnt() {
        // Split H only: kSCnt = strideH
        uint64_t kSCnt = static_cast<uint64_t>(this->tiling_->strideH);
        // kSM_ = ceil(hi / strideH) * wi (pixels per split-H sub-kernel)
        this->kSM_ = DivCeil(static_cast<uint64_t>(this->tiling_->hi), this->tiling_->strideH);
        this->kSM_ *= this->tiling_->wi;

        this->mCnt_ = DivCeil(this->kSM_, this->singleShapeM_);
        this->mCoreTail_ = this->kSM_ - (this->mCnt_ - 1) * this->singleShapeM_;

        uint64_t n = this->tiling_->cinG;
        this->nCnt_ = DivCeil(n, this->singleShapeN_);
        this->nCoreTail_ = n - (this->nCnt_ - 1) * this->singleShapeN_;

        // D=1: dinCnt_ = 1, dinCoreTail_ = 1
        this->dinCnt_ = 1;
        this->dinCoreTail_ = 1;

        // group=1: singleShapeK_ already covers full cout*hk*wk
        uint64_t k = static_cast<uint64_t>(this->tiling_->cout) * this->tiling_->hk * this->tiling_->wk;
        this->coutGroupTail_ = k;

        // totalCnt_ = kSCnt * batch * mCnt_ * nCnt_ (no group, no din dimensions)
        this->totalCnt_ = kSCnt * static_cast<uint64_t>(this->tiling_->batch) * this->mCnt_ * this->nCnt_;

        uint64_t blockNum = GetBlockNum();
        if (this->totalCnt_ < blockNum) {
            this->usedCoreNum_ = this->totalCnt_;
        } else {
            this->usedCoreNum_ = blockNum;
        }

        this->calRound_ = this->totalCnt_ / this->usedCoreNum_;
        this->tailCnt_ = this->totalCnt_ - this->calRound_ * this->usedCoreNum_;
    }

    /*!
     * \brief Initialize loop direction - simplified for D=1.
     *
     * Compared to Conv3dDxKsBlock::InitBasicBlockLoopDirect():
     * - Removes dk > 1 branch (D=1, dk is always 1)
     * - Split H always: hk/strideH > 1 or mCnt_ vs nCnt_ determines direction
     */
    __aicore__ inline void InitBasicBlockLoopDirect() {
        // D=1: dk=1, skip dk>1 branch
        // For split H: check if split sub-kernel height > 1
        if (this->tiling_->hk / this->tiling_->strideH > 1) {
            this->loopDirect_ = LOOP_DMN;
        } else if (this->mCnt_ > this->nCnt_) {
            this->loopDirect_ = LOOP_DMN;
        } else {
            this->loopDirect_ = LOOP_DNM;
        }
    }

    /*!
     * \brief Calculate basic block index - simplified for D=1, group=1.
     *
     * Compared to Conv3dDxKsBlock::CalBasicBlockIdx():
     * - Split H mode: extracts kSCoreIdx_ from blockIdx (kernel split H loop index)
     * - No group dimension extraction (group=1, groupCoreIdx_ always 0)
     * - D=1: dinCnt_=1, dCoreIdx_ always 0, no need to compute
     */
    __aicore__ inline void CalBasicBlockIdx(uint64_t basicBlockIdx) {
        uint64_t mnCnt = this->mCnt_ * this->nCnt_;

        // Split H: extract kSCoreIdx_ first (strideH loop index)
        uint64_t batchMNCnt = static_cast<uint64_t>(this->tiling_->batch) * mnCnt;
        this->kSCoreIdx_ = basicBlockIdx / batchMNCnt;
        basicBlockIdx -= this->kSCoreIdx_ * batchMNCnt;

        // Extract batch index
        this->batchCoreIdx_ = basicBlockIdx / mnCnt;
        basicBlockIdx -= this->batchCoreIdx_ * mnCnt;

        // D=1: dCoreIdx_ = 0, skip depth dimension extraction
        this->dCoreIdx_ = 0;

        // Extract M and N indices based on loop direction
        if (this->loopDirect_ == LOOP_DMN) {
            this->mCoreIdx_ = basicBlockIdx / this->nCnt_;
            basicBlockIdx -= this->mCoreIdx_ * this->nCnt_;
            this->nCoreIdx_ = basicBlockIdx;
        } else { // LOOP_DNM
            this->nCoreIdx_ = basicBlockIdx / this->mCnt_;
            basicBlockIdx -= this->nCoreIdx_ * this->mCnt_;
            this->mCoreIdx_ = basicBlockIdx;
        }

        // group=1: groupCoreIdx_ always 0
        this->groupCoreIdx_ = 0;
    }

    /*!
     * \brief Calculate sub-kernel back pad up for split H.
     *
     * This is identical to the general implementation but kept as a standalone
     * static method to avoid inheriting unnecessary code paths.
     */
    static __aicore__ inline int32_t CalcSubKernelBackPadUp(int32_t kernelSize, int32_t stride,
        int32_t backPad, int32_t idx)
    {
        int32_t subKernelSize = (kernelSize + stride - idx - 1) / stride;
        int32_t subKernelBackPadUpMax = subKernelSize - 1;
        int32_t missPointNum = 0;
        int32_t curIdx = kernelSize - idx - backPad - 1;
        if (curIdx > 0) {
            missPointNum = (curIdx - 1) / stride + 1;
        }
        int32_t subKernelBackPadUp = subKernelBackPadUpMax - missPointNum;
        return subKernelBackPadUp;
    }

    /*!
     * \brief Calculate block offsets for kernel split - simplified for NCDHW output, NDHWC filter.
     *
     * Compared to Conv3dDxKsBlock::CalcBlockKSOffset():
     * - Only NCDHW output format branch (yCubeFormat is always NCDHW)
     * - Removes NDHWC/non-NCDHW output branching
     */
    __aicore__ inline void CalcBlockKSOffset(int32_t kernelIdx)
    {
        uint32_t alignedHoStartIdx = this->curHoStartIdx_ < 0 ? 0 : this->curHoStartIdx_;

        // NDHWC filter: strideB = wk * cin (contiguous in cin dimension)
        this->offsetB_ += static_cast<uint64_t>(this->kSCoreIdx_) * kernelSplitStrideB_;

        // NCDHW output: offset by kernelIdx * wi for different sub-kernels
        this->offsetC_ += static_cast<uint64_t>(kernelIdx) * this->tiling_->wi;
        // NCDHW input (out_backprop): offset by alignedHoStartIdx * wo
        this->offsetA_ += static_cast<uint64_t>(alignedHoStartIdx) * this->tiling_->wo;
    }

    /*!
     * \brief Initialize kernel split stride for B matrix - simplified for NDHWC filter only.
     *
     * Compared to Conv3dDxKsBlock::InitKernelSplitStrideB():
     * - Removes vecTrans branch (always false for NDHWC filter)
     * - Removes NCDHW filter branch (always NDHWC in special kernel)
     * - Only NDHWC: strideB = wk * cin
     */
    __aicore__ inline void InitKernelSplitStrideB()
    {
        // NDHWC filter format: B matrix stride = wk * cin
        kernelSplitStrideB_ = this->tiling_->wk * this->tiling_->cin;
    }

    /*!
     * \brief Recalculate M info for tail handling - simplified.
     *
     * Same logic as Conv3dDxKsBlock::ReCalcMInfo() but without
     * unnecessary branching since D=1 and group=1 are guaranteed.
     */
    __aicore__ inline void ReCalcMInfo(uint32_t kSTailIdx, uint32_t kernelIdx)
    {
        if (kSTailIdx != 0 && kernelIdx >= kSTailIdx) {
            this->kSTailMCnt_ = DivCeil(this->kSTailM_, this->singleShapeM_);
            this->mCoreTail_ = this->kSTailM_ - (this->kSTailMCnt_ - 1) * this->singleShapeM_;
        } else {
            this->mCoreTail_ = this->kSM_ - (this->mCnt_ - 1) * this->singleShapeM_;
        }
    }

    /*!
     * \brief Set iteration parameters for one basic block - simplified.
     *
     * Compared to Conv3dDxKsBlock::SetIterateParams():
     * - D=1: dinCoreUse always 1, dCoreIdx_ always 0
     * - No bias handling (not supported in special path)
     * - No scale handling (not supported in special path)
     */
    __aicore__ inline void SetIterateParams(uint64_t mCoreUse, uint32_t splitBaseHk,
        uint32_t baseHkIter, uint32_t splitTailHk, uint32_t kernelIdx)
    {
        uint64_t nCoreUse = (this->nCoreIdx_ == (this->nCnt_ - 1)) ? this->nCoreTail_ : this->singleShapeN_;
        // D=1: dinCoreUse always 1
        uint32_t curSplitHk = this->kSCoreIdx_ < baseHkIter ? splitBaseHk : splitTailHk;
        int32_t curBackpropPadUp = CalcSubKernelBackPadUp(this->tiling_->hk, this->tiling_->strideH,
            this->tiling_->backpropPadUp, this->kSCoreIdx_);

        this->dedx_.SetSingleShapeParams(curSplitHk, curBackpropPadUp);
        this->dedx_.SetSingleShape(mCoreUse, this->singleShapeK_, nCoreUse, 1);
        this->dedx_.SetStartIdx(0, this->mCoreIdx_ * this->tiling_->singleCoreM,
            this->nCoreIdx_ * this->tiling_->singleCoreCin, 0);
        this->CalBasicBlockOffset();
        CalcBlockKSOffset(kernelIdx);
        this->dedx_.SetOutBackprop(this->dedyGm_[this->offsetA_]);
        this->dedx_.SetWeight(this->filterGm_[this->offsetB_]);
    }

    /*!
     * \brief Core computation loop for Split H - simplified for special kernel.
     *
     * Compared to Conv3dDxKsBlock::CalBasicBlockCoreForSplitH():
     * - Removes CrossCoreWaitVecTrans() call (no vec transpose sync needed)
     * - Removes bias handling (IterateAllForBias path)
     * - D=1, group=1: simplified parameter setup
     */
    __aicore__ inline void CalBasicBlockCoreForSplitH(uint64_t blockIdx, uint64_t blockNum)
    {
        uint32_t splitBaseHk = DivCeil(this->tiling_->hk, this->tiling_->strideH);
        uint32_t splitTailHk = this->tiling_->hk / this->tiling_->strideH;
        uint32_t baseHkIter = splitTailHk == splitBaseHk ?
            this->tiling_->strideH : this->tiling_->hk - splitTailHk * this->tiling_->strideH;
        uint32_t kernelStartIdx = this->tiling_->padUp % this->tiling_->strideH;
        kernelStartIdx = kernelStartIdx == 0 ? 0 : this->tiling_->strideH - kernelStartIdx;
        uint32_t kSTailIdx = this->tiling_->hi - (this->tiling_->hi / this->tiling_->strideH) * this->tiling_->strideH;
        uint64_t mCoreUse = 0;
        this->kSTailM_ = (static_cast<uint64_t>(this->tiling_->hi) / this->tiling_->strideH) * this->tiling_->wi;

        // No CrossCoreWaitVecTrans needed: no vec transpose in special kernel

        for (uint64_t j = 0; j < this->calRound_; ++j) {
            CalBasicBlockIdx(j * blockNum + blockIdx);
            uint32_t kernelIdx = this->kSCoreIdx_ + kernelStartIdx;
            if (kernelIdx >= this->tiling_->strideH) {
                kernelIdx = kernelIdx - (kernelIdx / this->tiling_->strideH) * this->tiling_->strideH;
            }
            ReCalcMInfo(kSTailIdx, kernelIdx);

            if (kSTailIdx != 0 && kernelIdx >= kSTailIdx) {
                if (this->mCoreIdx_ >= this->kSTailMCnt_) {
                    continue;   // skip when sub-kernel switch reduces mCnt
                }
                mCoreUse = (this->mCoreIdx_ == (this->kSTailMCnt_ - 1)) ? this->mCoreTail_ : this->singleShapeM_;
            } else {
                mCoreUse = (this->mCoreIdx_ == (this->mCnt_ - 1)) ? this->mCoreTail_ : this->singleShapeM_;
            }
            this->SetIterateParams(mCoreUse, splitBaseHk, baseHkIter, splitTailHk, kernelIdx);

            // No bias path: directly call IterateAll
            this->dedx_.IterateAll(this->yGm_[this->offsetC_], 0, false, false);
        }
    }

    /*!
     * \brief Main basic block dispatch - only Split H path.
     *
     * Compared to Conv3dDxKsBlock::CalBasicBlock():
     * - Removes Split HW / no-split branching (only Split H)
     * - Removes FreeB1Tensor call after non-split path
     * - Removes bias full load release (not supported)
     */
    __aicore__ inline void CalBasicBlock()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        if (blockIdx < this->tailCnt_) {
            ++this->calRound_;
        }

        uint64_t blockNum = this->usedCoreNum_;
        InitKernelSplitStrideB();
        CalBasicBlockCoreForSplitH(blockIdx, blockNum);
    }
};
}

#endif // CONV3D_BACKPROP_INPUT_KERNEL_SPLIT_SPECIAL_BLOCK_H

</ARG>