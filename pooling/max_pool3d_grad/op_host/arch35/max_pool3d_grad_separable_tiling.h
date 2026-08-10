/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL3D_GRAD_SEPARABLE_TILING_H
#define MAX_POOL3D_GRAD_SEPARABLE_TILING_H

#include "max_pool3d_grad_tiling.h"

namespace Pool3DGradNameSpace {
struct MaxPool3DGradSeparableTilingData {
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t dInDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t dOutDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
    int64_t kSizeD = 0;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t stridesD = 0;
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t padD = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t mid1Offset = 0;
    int64_t mid2Offset = 0;
    int64_t argmaxWOffset = 0;
    int64_t argmaxHOffset = 0;
    int64_t argmaxDOffset = 0;
    int64_t mid1GradOffset = 0;
    int64_t mid2GradOffset = 0;
    int64_t pass1UsedCoreNum = 0;
    int64_t pass2UsedCoreNum = 0;
    int64_t pass3UsedCoreNum = 0;
    int64_t pass1BlocksPerCore = 0;
    int64_t pass2BlocksPerCore = 0;
    int64_t pass3BlocksPerCore = 0;
};
} // namespace Pool3DGradNameSpace

namespace optiling {

class MaxPool3DGradSeparableTiling : public MaxPool3DGradTilingBase {
public:
    explicit MaxPool3DGradSeparableTiling(gert::TilingContext* context)
        : MaxPool3DGradTilingBase(context),
          sepTilingData_(context_->GetTilingData<MaxPool3DGradSeparableTilingData>())
    {}

    ~MaxPool3DGradSeparableTiling() override {}

private:
    MaxPool3DGradSeparableTilingData* sepTilingData_;
    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
};

} // namespace optiling

#endif // MAX_POOL3D_GRAD_SEPARABLE_TILING_H
