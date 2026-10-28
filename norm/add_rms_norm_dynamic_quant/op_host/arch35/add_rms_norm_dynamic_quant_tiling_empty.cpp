/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add_rms_norm_dynamic_quant_tiling_arch35.h"
#include <algorithm>

namespace optiling {
namespace {
uint32_t EmptyFillValue(ge::DataType dtype)
{
    // Repeated bit patterns permit byte-exact stores for every output dtype.
    switch (dtype) {
        case ge::DT_FLOAT:
            return 0x7fc00000U;
        case ge::DT_FLOAT16:
            return 0x7e007e00U;
        case ge::DT_BF16:
            return 0x7fc07fc0U;
        case ge::DT_FLOAT8_E4M3FN:
        case ge::DT_FLOAT8_E5M2:
            return 0x7f7f7f7fU;
        case ge::DT_HIFLOAT8:
            return 0x80808080U;
        default:
            return 0; // Integer quantized placeholders have no NaN encoding.
    }
}
} // namespace

ge::graphStatus AddRmsNormDynamicQuantEmptyTiling::SetInputParams()
{
    // Fixed kernel order: y1, y2, y3, y4, x, scale1, scale2. V1 has no y3/y4.
    const int32_t indices[ADD_RMS_DQ_EMPTY_OUTPUTS] = {Y1_INDEX,
                                                       Y2_INDEX,
                                                       isV2_ ? Y3_INDEX : -1,
                                                       isV2_ ? Y4_INDEX : -1,
                                                       isV2_ ? X_INDEX_V2 : X_INDEX,
                                                       isV2_ ? SCALE1_INDEX_V2 : SCALE1_INDEX,
                                                       isV2_ ? SCALE2_INDEX_V2 : SCALE2_INDEX};
    for (uint32_t i = 0; i < ADD_RMS_DQ_EMPTY_OUTPUTS; ++i) {
        if (indices[i] < 0) {
            continue;
        }
        const auto& shape = context_->GetOutputShape(indices[i])->GetStorageShape();
        auto& output = tilingData_.outputs[i];
        const int64_t elements = shape.GetShapeSize();
        OP_CHECK_IF(elements < 0 || shape.GetDimNum() > ADD_RMS_DQ_EMPTY_MAX_DIMS,
                    OP_LOGE(context_->GetNodeName(), "Invalid empty-template output shape."), return ge::GRAPH_FAILED);
        if (elements == 0) {
            continue;
        }
        const auto dtype = context_->GetOutputDesc(indices[i])->GetDataType();
        const bool packed = dtype == ge::DT_INT4;
        const int32_t elementBytes = packed ? 1 : ge::GetSizeByDataType(dtype);
        OP_CHECK_IF(elementBytes <= 0 || elementBytes > static_cast<int32_t>(sizeof(uint32_t)),
                    OP_LOGE(context_->GetNodeName(), "Unsupported empty-template output dtype."),
                    return ge::GRAPH_FAILED);
        output.elements = packed ? (static_cast<uint64_t>(elements) + 1) / 2 : elements;
        output.elementBytes = elementBytes;
        output.fillValue = EmptyFillValue(dtype);
        const auto* strides = context_->GetOutputStride(indices[i]);
        // ACLNN represents contiguous outputs with an empty stride descriptor.
        if (strides == nullptr || strides->GetDimNum() == 0 || packed) {
            continue;
        }
        OP_CHECK_IF(strides->GetDimNum() != shape.GetDimNum(),
                    OP_LOGE(context_->GetNodeName(), "Output shape and stride ranks must match."),
                    return ge::GRAPH_FAILED);
        uint64_t denseStride = 1;
        for (size_t d = shape.GetDimNum(); d > 0; --d) {
            const auto stride = strides->GetStride(d - 1);
            OP_CHECK_IF(stride < 0, OP_LOGE(context_->GetNodeName(), "Output strides must be nonnegative."),
                        return ge::GRAPH_FAILED);
            output.dims[d - 1] = shape.GetDim(d - 1);
            output.strides[d - 1] = stride;
            if (shape.GetDim(d - 1) > 1 && static_cast<uint64_t>(stride) != denseStride) {
                output.rank = shape.GetDimNum();
            }
            denseStride *= shape.GetDim(d - 1);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormDynamicQuantEmptyTiling::GetPlatformInfo()
{
    auto* platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    aivCoreNum_ = platform.GetCoreNumAiv();
    OP_CHECK_IF(aivCoreNum_ == 0, OP_LOGE(context_->GetNodeName(), "AIV core count is zero."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool AddRmsNormDynamicQuantEmptyTiling::IsCapable() { return true; }
ge::graphStatus AddRmsNormDynamicQuantEmptyTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }
ge::graphStatus AddRmsNormDynamicQuantEmptyTiling::GetWorkspaceSize()
{
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormDynamicQuantEmptyTiling::DoOpTiling()
{
    uint64_t tiles = 1;
    for (const auto& output : tilingData_.outputs) {
        if (output.elements != 0) {
            const uint64_t tileElements = ADD_RMS_DQ_EMPTY_TILE_BYTES / output.elementBytes;
            tiles = std::max(tiles, Ops::Base::CeilDiv(output.elements, tileElements));
        }
    }
    tilingData_.usedCoreNum = std::min(aivCoreNum_, tiles);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddRmsNormDynamicQuantEmptyTiling::PostTiling()
{
    context_->SetBlockDim(tilingData_.usedCoreNum);
    auto* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    workspace[0] = workspaceSize_;
    auto* raw = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, raw);
    OP_CHECK_IF(memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK,
                OP_LOGE(context_->GetNodeName(), "Failed to save empty tiling data."), return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData_));
    return ge::GRAPH_SUCCESS;
}

uint64_t AddRmsNormDynamicQuantEmptyTiling::GetTilingKey() const
{
    AddRmsNormDynamicQuantTilingKey key;
    key.SetComputeMode(ComputeMode::REDUCE_EMPTY, Y3Mode::NO_Y3, Y4Mode::NO_Y4);
    return key.GetTilingKey();
}
} // namespace optiling
