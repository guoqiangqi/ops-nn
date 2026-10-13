/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rms_norm_quant_v2_tiling.h"
#include "rms_norm_quant_v2_empty_shape.h"

namespace optiling {
namespace {
constexpr uint64_t FLOATS_PER_BLOCK = 8;
}

ge::graphStatus RmsNormQuantV2RegbaseTilingEmpty::GetShapeAttrsInfo()
{
    const auto* xShape = context_->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    if (!ops::rms_norm_quant::HasEmptyDim(xShape->GetStorageShape())) {
        return ge::GRAPH_PARAM_INVALID;
    }
    tilingData = {};
    return RmsNormQuantV2RegbaseTilingBase::GetShapeAttrsInfo();
}

bool RmsNormQuantV2RegbaseTilingEmpty::IsCapable() { return tilingParams.a == 0 || tilingParams.r == 0; }

ge::graphStatus RmsNormQuantV2RegbaseTilingEmpty::SetRstdStrides()
{
    const auto& shape = context_->GetOutputShape(RSTD_INDEX)->GetOriginShape();
    tilingData.rstdRank = shape.GetDimNum();
    const auto* stride = context_->GetOutputStride(RSTD_INDEX);
    // ACLNN can attach an empty stride descriptor to a contiguous output.
    if (stride != nullptr && stride->GetDimNum() == 0) {
        stride = nullptr;
    }
    OP_CHECK_IF(stride != nullptr && stride->GetDimNum() != shape.GetDimNum(),
                OP_LOGE(context_->GetNodeName(), "The rstd stride rank must match its shape rank."),
                return ge::GRAPH_FAILED);
    uint64_t contiguousStride = 1;
    for (size_t axis = shape.GetDimNum(); axis > 0; --axis) {
        const size_t index = axis - 1;
        const int64_t actualStride = stride == nullptr ? static_cast<int64_t>(contiguousStride) :
                                                         stride->GetStride(index);
        OP_CHECK_IF(actualStride < 0, OP_LOGE(context_->GetNodeName(), "The rstd stride must be non-negative."),
                    return ge::GRAPH_FAILED);
        tilingData.rstdShape[index] = shape.GetDim(index);
        tilingData.rstdStrides[index] = actualStride;
        if (shape.GetDim(index) > 1 && static_cast<uint64_t>(actualStride) != contiguousStride) {
            tilingData.nonContiguous = 1;
        }
        contiguousStride *= shape.GetDim(index);
    }
    // The launcher's output GM address already includes the view offset.
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormQuantV2RegbaseTilingEmpty::DoOpTiling()
{
    tilingData.rstdElements = tilingParams.rstdFlag == 0 ? 0 : tilingParams.a;
    tilingParams.usedCoreNum = 1;
    if (tilingData.rstdElements == 0) {
        return ge::GRAPH_SUCCESS;
    }
    const auto strideRet = SetRstdStrides();
    OP_CHECK_IF(strideRet != ge::GRAPH_SUCCESS, , return strideRet);
    if (tilingParams.needGetCompileInfo) {
        OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetPlatformInfo());
        auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        tilingParams.totalCoreNum = platform.GetCoreNumAiv();
    }
    OP_CHECK_IF(tilingParams.totalCoreNum <= 0,
                OP_LOGE(context_->GetNodeName(), "The AIV core count must be positive."), return ge::GRAPH_FAILED);
    const int64_t viewOffset = context_->GetOutputOffset(RSTD_INDEX);
    const bool unalignedView = context_->OutputIsView(RSTD_INDEX) && viewOffset >= 0 &&
                               viewOffset % static_cast<int64_t>(FLOATS_PER_BLOCK) != 0;
    if (tilingData.nonContiguous != 0 || unalignedView) {
        // A single writer also avoids cache-line sharing for arbitrary non-contiguous output views.
        tilingData.perCoreElements = tilingData.rstdElements;
    } else {
        const auto blocks = Ops::Base::CeilDiv(tilingData.rstdElements, FLOATS_PER_BLOCK);
        tilingData.perCoreElements = Ops::Base::CeilDiv(blocks, static_cast<uint64_t>(tilingParams.totalCoreNum)) *
                                     FLOATS_PER_BLOCK;
        tilingParams.usedCoreNum = Ops::Base::CeilDiv(tilingData.rstdElements, tilingData.perCoreElements);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormQuantV2RegbaseTilingEmpty::PostTiling()
{
    context_->SetBlockDim(tilingParams.usedCoreNum);
    auto* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    workspace[0] = 0;
    auto* rawData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawData);
    OP_CHECK_IF(rawData->GetCapacity() < sizeof(tilingData),
                OP_LOGE(context_->GetNodeName(), "The empty tiling data buffer is too small."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(memcpy_s(rawData->GetData(), rawData->GetCapacity(), &tilingData, sizeof(tilingData)) != 0,
                OP_LOGE(context_->GetNodeName(), "Failed to copy empty tiling data."), return ge::GRAPH_FAILED);
    rawData->SetDataSize(sizeof(tilingData));
    return ge::GRAPH_SUCCESS;
}

uint64_t RmsNormQuantV2RegbaseTilingEmpty::GetTilingKey() const
{
    return rms_norm_quant_v2::RmsNormQuantV2TilingKey()
        .SetComputeMode(rms_norm_quant_v2::ComputeMode::REDUCE_EMPTY)
        .GetTilingKey();
}

REGISTER_OPS_TILING_TEMPLATE(RmsNormQuantV2, RmsNormQuantV2RegbaseTilingEmpty, 50);
REGISTER_OPS_TILING_TEMPLATE(RmsNormQuantV3, RmsNormQuantV2RegbaseTilingEmpty, 50);
} // namespace optiling
