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
 * \file conv3d_dx_single_iter_block.h
 * \brief minimal kernel for single-iteration small cases (calRound=1, mCnt=1, nCnt=1, dinCnt=1)
 */
#ifndef CONV3D_DX_SINGLE_ITER_BLOCK_H
#define CONV3D_DX_SINGLE_ITER_BLOCK_H

#include "conv3d_dx_rowc_block.h"
#include "../../../inc/macro.h"

namespace AscendC {
template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
          typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
          uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scaleType = uint64_t,
          int scaleFormat = FORMAT_MAX>
class Conv3dDxSingleIterBlock
    : public Conv3dDxOswBlock<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType, biasFormat,
                              b2Condition, kernelSplitMode, groupMode, b1Condition, enableC04Flag, scaleType,
                              scaleFormat> {
public:
    __aicore__ inline Conv3dDxSingleIterBlock(){};

    __aicore__ inline void Process()
    {
        if (!enableC04Flag && !groupMode && !this->useUbAccumForSplitK_) {
            if ASCEND_IS_AIV_SHOULD_RETURN {
                return;
            }
        }

        if (this->useUbAccumForSplitK_ && GetSubBlockIdx() != 0) {
            return;
        }

        if (GetAicBlockIdx() >= this->usedCoreNum_) {
            this->ProcessForUnUsedCore();
            return;
        }

        CalSingleIterBlock();
        this->dedx_.End();
    }

private:
    __aicore__ inline void CalSingleIterBlock()
    {
        const auto* tiling = this->tiling_;
        uint64_t blockIdx = GetAicBlockIdx();

        this->CalBasicBlockIdx(blockIdx);

        this->dedx_.SetBatchCoreIdx(this->batchCoreIdx_);
        this->dedx_.SetSingleShape(this->mCoreTail_, this->singleShapeK_, this->nCoreTail_, this->dinCoreTail_);
        this->dedx_.SetStartIdx(0, this->mCoreIdx_ * tiling->singleCoreM, this->nCoreIdx_ * tiling->singleCoreCin, 0);
        this->CalBasicBlockOffset();
        this->dedx_.SetOutBackprop(this->dedyGm_[this->offsetA_]);
        this->dedx_.SetWeight(this->filterGm_[this->offsetB_]);

        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            this->dedx_.SetScale(this->scaleGm_[this->offsetScale_]);
        }

        if (unlikely(this->hasBias_)) {
            this->dedx_.SetBias(this->biasGm_[this->offsetBias_]);
        }
        this->dedx_.IterateAll(this->yGm_[this->offsetC_], 0, false, false);
    }
};
} // namespace AscendC

#endif // CONV3D_DX_SINGLE_ITER_BLOCK_H
