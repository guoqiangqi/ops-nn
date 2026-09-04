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
 * \file rms_norm_grad_EMPTY_DGAMMA.h
 * \brief RmsNorm EMPTY dgamma
 */

#ifndef RMS_NORM_GRAD_EMPTY_DGAMMA_H
#define RMS_NORM_GRAD_EMPTY_DGAMMA_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "utils/init_global_memory.h"

namespace RmsNormGrad {
using namespace AscendC;

class EmptyDgamma {
public:
    __aicore__ inline explicit EmptyDgamma(const RmsNormGradEmptyTilingData* tilingData) : tiling_(tilingData) {}
    __aicore__ inline void Init(__gm__ uint8_t* dgamma)
    {
        coreIdx_ = AscendC::GetBlockIdx();
        usedCoreNumDG_ = tiling_->usedCoreNumDG;
        if (coreIdx_ >= usedCoreNumDG_) {
            return;
        }
        colsPerCore_ = tiling_->colsPerCoreDG;
        uint64_t gmOffset = colsPerCore_ * coreIdx_;
        currentCols_ = coreIdx_ == usedCoreNumDG_ - 1 ? tiling_->colsLastCoreDG : colsPerCore_;
        dgammaGm_.SetGlobalBuffer((__gm__ float*)dgamma + gmOffset, currentCols_);
    }

    __aicore__ inline void Process()
    {
        if (coreIdx_ >= usedCoreNumDG_) {
            return;
        }

        if (currentCols_ == 0) {
            return;
        }
        // Each core owns a disjoint GM range. Fill avoids scalar DCache writeback races.
        Fill<float>(dgammaGm_, currentCols_, 0.0f);
    }

private:
    GlobalTensor<float> dgammaGm_;
    uint32_t coreIdx_;
    uint64_t colsPerCore_;
    uint64_t usedCoreNumDG_;
    uint64_t currentCols_;
    const RmsNormGradEmptyTilingData* tiling_;
};
} // namespace RmsNormGrad
#endif // RMS_NORM_GRAD_EMPTY_DGAMMA_H
