/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_grad_separable_tiling.h"
#include "op_common/op_host/util/platform_util.h"

namespace optiling {

static constexpr int64_t SEPARABLE_KSIZE_THRESHOLD = 64;

bool MaxPool3DGradSeparableTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    if (inputData.dDilation != 1 || inputData.hDilation != 1 || inputData.wDilation != 1) {
        return false;
    }
    if (inputData.dPad != 0 || inputData.hPad != 0 || inputData.wPad != 0) {
        return false;
    }
    int64_t ksizeProduct = inputData.dKernel * inputData.hKernel * inputData.wKernel;
    return ksizeProduct >= SEPARABLE_KSIZE_THRESHOLD;
}

ge::graphStatus MaxPool3DGradSeparableTiling::DoOpTiling()
{
    sepTilingData_->nDim = inputData.nX;
    sepTilingData_->cDim = inputData.cX;
    sepTilingData_->dInDim = inputData.dX;
    sepTilingData_->hInDim = inputData.hX;
    sepTilingData_->wInDim = inputData.wX;
    sepTilingData_->dOutDim = inputData.dGrad;
    sepTilingData_->hOutDim = inputData.hGrad;
    sepTilingData_->wOutDim = inputData.wGrad;
    sepTilingData_->kSizeD = inputData.dKernel;
    sepTilingData_->kSizeH = inputData.hKernel;
    sepTilingData_->kSizeW = inputData.wKernel;
    sepTilingData_->stridesD = inputData.dStride;
    sepTilingData_->stridesH = inputData.hStride;
    sepTilingData_->stridesW = inputData.wStride;
    sepTilingData_->padD = inputData.dPad;
    sepTilingData_->padH = inputData.hPad;
    sepTilingData_->padW = inputData.wPad;

    int64_t nDim = sepTilingData_->nDim;
    int64_t cDim = sepTilingData_->cDim;
    int64_t dInDim = sepTilingData_->dInDim;
    int64_t hInDim = sepTilingData_->hInDim;
    int64_t dOutDim = sepTilingData_->dOutDim;
    int64_t hOutDim = sepTilingData_->hOutDim;
    int64_t wOutDim = sepTilingData_->wOutDim;

    int64_t ncDim = nDim * cDim;
    int64_t pass1TotalBlocks = ncDim * dInDim * hInDim;
    int64_t pass2TotalBlocks = ncDim * dInDim * wOutDim;
    int64_t pass3TotalBlocks = ncDim * hOutDim * wOutDim;

    auto ceilDiv = [](int64_t a, int64_t b) { return (a + b - 1) / b; };

    sepTilingData_->pass1UsedCoreNum = std::min(pass1TotalBlocks, coreNum_);
    sepTilingData_->pass2UsedCoreNum = std::min(pass2TotalBlocks, coreNum_);
    sepTilingData_->pass3UsedCoreNum = std::min(pass3TotalBlocks, coreNum_);

    sepTilingData_->pass1BlocksPerCore = ceilDiv(pass1TotalBlocks, sepTilingData_->pass1UsedCoreNum);
    sepTilingData_->pass2BlocksPerCore = ceilDiv(pass2TotalBlocks, sepTilingData_->pass2UsedCoreNum);
    sepTilingData_->pass3BlocksPerCore = ceilDiv(pass3TotalBlocks, sepTilingData_->pass3UsedCoreNum);

    int64_t mid1Size = ncDim * dInDim * hInDim * wOutDim * sizeof(float);
    int64_t mid2Size = ncDim * dInDim * hOutDim * wOutDim * sizeof(float);
    int64_t argmaxWSize = ncDim * dInDim * hInDim * wOutDim * sizeof(int32_t);
    int64_t argmaxHSize = ncDim * dInDim * hOutDim * wOutDim * sizeof(int32_t);
    int64_t argmaxDSize = ncDim * dOutDim * hOutDim * wOutDim * sizeof(int32_t);
    int64_t mid1GradSize = ncDim * dInDim * hInDim * wOutDim * sizeof(float);

    sepTilingData_->mid1Offset = 0;
    sepTilingData_->mid2Offset = sepTilingData_->mid1Offset + mid1Size;
    sepTilingData_->argmaxWOffset = sepTilingData_->mid2Offset + mid2Size;
    sepTilingData_->argmaxHOffset = sepTilingData_->argmaxWOffset + argmaxWSize;
    sepTilingData_->argmaxDOffset = sepTilingData_->argmaxHOffset + argmaxHSize;
    sepTilingData_->mid1GradOffset = sepTilingData_->argmaxDOffset + argmaxDSize;
    sepTilingData_->mid2GradOffset = sepTilingData_->mid1GradOffset + mid1GradSize;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradSeparableTiling::GetWorkspaceSize()
{
    int64_t ncDim = sepTilingData_->nDim * sepTilingData_->cDim;
    int64_t mid1Size = ncDim * sepTilingData_->dInDim * sepTilingData_->hInDim * sepTilingData_->wOutDim * sizeof(float);
    int64_t mid2Size = ncDim * sepTilingData_->dInDim * sepTilingData_->hOutDim * sepTilingData_->wOutDim * sizeof(float);
    int64_t argmaxWSize = ncDim * sepTilingData_->dInDim * sepTilingData_->hInDim * sepTilingData_->wOutDim * sizeof(int32_t);
    int64_t argmaxHSize = ncDim * sepTilingData_->dInDim * sepTilingData_->hOutDim * sepTilingData_->wOutDim * sizeof(int32_t);
    int64_t argmaxDSize = ncDim * sepTilingData_->dOutDim * sepTilingData_->hOutDim * sepTilingData_->wOutDim * sizeof(int32_t);
    int64_t mid1GradSize = ncDim * sepTilingData_->dInDim * sepTilingData_->hInDim * sepTilingData_->wOutDim * sizeof(float);
    int64_t mid2GradSize = ncDim * sepTilingData_->dInDim * sepTilingData_->hOutDim * sepTilingData_->wOutDim * sizeof(float);

    int64_t totalUserWs = mid1Size + mid2Size + argmaxWSize + argmaxHSize + argmaxDSize + mid1GradSize + mid2GradSize;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(totalUserWs) + WS_SYS_SIZE;

    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPool3DGradSeparableTiling::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;
    uint32_t isCheckRange = 0;
    uint32_t useINT64Index = 1;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, useINT64Index);
}

ge::graphStatus MaxPool3DGradSeparableTiling::PostTiling()
{
    int64_t maxCoreNum = std::max({sepTilingData_->pass1UsedCoreNum,
                                   sepTilingData_->pass2UsedCoreNum,
                                   sepTilingData_->pass3UsedCoreNum});
    context_->SetBlockDim(maxCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradSeparableTiling, 3);

} // namespace optiling
