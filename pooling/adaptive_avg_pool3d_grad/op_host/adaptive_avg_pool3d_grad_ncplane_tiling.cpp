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
 * \file adaptive_avg_pool3d_grad_ncplane_tiling.cpp
 * \brief NcPlane tiling for NCDHW format with large NC and small gradDHW
 */
#include "adaptive_avg_pool3d_grad_ncplane_tiling.h"
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

static constexpr int64_t GRAD_DHW_THRESHOLD = 8;
static constexpr int64_t NC_THRESHOLD = 64;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t BLOCK_BYTES = 32;
static constexpr int64_t UB_RESERVED_SIZE = 2 * 1024;
static constexpr int64_t BUFFER_NUM = 2;
static constexpr int64_t WS_SYS_SIZE = 16 * 1024 * 1024;

bool AdaptiveAvgPool3dGradTilingNcPlane::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    int64_t gradDHW = inputData.dGrad * inputData.hGrad * inputData.wGrad;
    if (gradDHW > GRAD_DHW_THRESHOLD) {
        return false;
    }
    int64_t nc = inputData.nX * inputData.cX;
    if (nc < NC_THRESHOLD) {
        return false;
    }
    return true;
}

uint64_t AdaptiveAvgPool3dGradTilingNcPlane::GetTilingKey() const
{
    uint32_t idxDtype = TPL_INT32;
    return GET_TPL_TILING_KEY(TPL_NCPLANE_KERNEL, idxDtype, 0);
}

void AdaptiveAvgPool3dGradTilingNcPlane::DoUBTiling()
{
    int64_t inputBytes = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;

    totalNC_ = inputData.nX * inputData.cX;
    inPlaneSize_ = inputData.dX * inputData.hX * inputData.wX;
    outPlaneSize_ = inputData.dGrad * inputData.hGrad * inputData.wGrad;

    int64_t alignElems = BLOCK_BYTES / inputBytes;
    int64_t floatAlignElems = BLOCK_BYTES / FLOAT32_SIZE;

    int64_t availUb = ubSize_ - UB_RESERVED_SIZE;

    // UB layout per ncBatch:
    //   gradBuf:     ncBatchAligned * inputBytes        (one grad slice for current (od,oh,ow))
    //   outBuf:      ncBatchAligned * inPlaneSize * inputBytes (accumulated output)
    //   gradFloatBuf: ncBatchAligned * FLOAT32_SIZE      (fp16/bf16 only)
    //   outFloatBuf:  ncBatchAligned * inPlaneSize * FLOAT32_SIZE (fp16/bf16 only)
    int64_t perNcBytes;
    if (inputData.inputDtype == ge::DT_FLOAT) {
        perNcBytes = inputBytes + inPlaneSize_ * inputBytes;
    } else {
        perNcBytes = inputBytes + inPlaneSize_ * inputBytes +
                     FLOAT32_SIZE + inPlaneSize_ * FLOAT32_SIZE;
    }

    int64_t ncBatchRaw = availUb / perNcBytes;
    if (ncBatchRaw < 1) {
        ncBatchRaw = 1;
    }
    int64_t ncBatchAligned = (ncBatchRaw / alignElems) * alignElems;
    if (ncBatchAligned < alignElems) {
        ncBatchAligned = alignElems;
    }
    ncBatch_ = ncBatchRaw;
    ncBatchAligned_ = ncBatchAligned;

    ncPerCore_ = Ops::Base::CeilDiv(totalNC_, coreNum_);
    usedCoreNum_ = Ops::Base::CeilDiv(totalNC_, ncPerCore_);
    ncLastCore_ = totalNC_ - (usedCoreNum_ - 1) * ncPerCore_;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingNcPlane::DoOpTiling()
{
    DoUBTiling();

    AdaptiveAvgPool3dGradNcPlaneTilingDataV35* tilingData =
        context_->GetTilingData<AdaptiveAvgPool3dGradNcPlaneTilingDataV35>();
    tilingData->nDim = inputData.nX;
    tilingData->cDim = inputData.cX;
    tilingData->dIn = inputData.dX;
    tilingData->hIn = inputData.hX;
    tilingData->wIn = inputData.wX;
    tilingData->dOut = inputData.dGrad;
    tilingData->hOut = inputData.hGrad;
    tilingData->wOut = inputData.wGrad;
    tilingData->usedCoreNum = usedCoreNum_;
    tilingData->ncPerCore = ncPerCore_;
    tilingData->ncLastCore = ncLastCore_;
    tilingData->ncBatch = ncBatch_;
    tilingData->ncBatchAligned = ncBatchAligned_;
    tilingData->inPlaneSize = inPlaneSize_;
    tilingData->outPlaneSize = outPlaneSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingNcPlane::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingNcPlane::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(usedCoreNum_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingNcPlane::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingNcPlane, 25);
} // namespace optiling
