/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "conv2d_v2_tiling.h"

#include <cstdint>
#include <cstring>

#include "conv2d_v2_host_utils.h"
#include "register/op_impl_registry.h"

namespace optiling {
namespace {
constexpr uint32_t kBlockDim = 1U;
constexpr size_t kWorkspaceBytes = 32U;

bool ReadList4(
    const gert::RuntimeAttrs* attrs, size_t index, int64_t values[4])
{
    if (attrs == nullptr) {
        return false;
    }
    const auto* list = attrs->GetAttrPointer<gert::ContinuousVector>(index);
    if (list == nullptr || list->GetSize() != 4U || list->GetData() == nullptr) {
        return false;
    }
    const auto* data = static_cast<const int64_t*>(list->GetData());
    for (size_t item = 0U; item < 4U; ++item) {
        values[item] = data[item];
    }
    return true;
}

bool ParseGeometry(
    gert::TilingContext* context,
    conv2d_v2_host::Geometry& geometry)
{
    const auto* xStorage = context->GetInputShape(0);
    const auto* filterStorage = context->GetInputShape(1);
    const auto* xDesc = context->GetInputDesc(0);
    const auto* filterDesc = context->GetInputDesc(1);
    const auto* outputDesc = context->GetOutputDesc(0);
    const auto* attrs = context->GetAttrs();
    if (xStorage == nullptr || filterStorage == nullptr || xDesc == nullptr ||
        filterDesc == nullptr || outputDesc == nullptr || attrs == nullptr ||
        xDesc->GetDataType() != ge::DT_FLOAT16 ||
        filterDesc->GetDataType() != ge::DT_FLOAT16 ||
        outputDesc->GetDataType() != ge::DT_FLOAT16) {
        return false;
    }
    const auto& x = xStorage->GetOriginShape();
    const auto& filter = filterStorage->GetOriginShape();
    if (x.GetDimNum() != 4U || filter.GetDimNum() != 4U) {
        return false;
    }
    const ge::Format xFormat = xDesc->GetOriginFormat();
    const ge::Format filterFormat = filterDesc->GetOriginFormat();
    if (xFormat == ge::FORMAT_NCHW && filterFormat == ge::FORMAT_NCHW &&
        outputDesc->GetOriginFormat() == ge::FORMAT_NCHW) {
        geometry.nhwc = false;
        geometry.batch = static_cast<uint64_t>(x.GetDim(0));
        geometry.inChannels = static_cast<uint64_t>(x.GetDim(1));
        geometry.inputH = static_cast<uint64_t>(x.GetDim(2));
        geometry.inputW = static_cast<uint64_t>(x.GetDim(3));
        geometry.outChannels = static_cast<uint64_t>(filter.GetDim(0));
        geometry.kernelH = static_cast<uint64_t>(filter.GetDim(2));
        geometry.kernelW = static_cast<uint64_t>(filter.GetDim(3));
    } else if (xFormat == ge::FORMAT_NHWC &&
               filterFormat == ge::FORMAT_HWCN &&
               outputDesc->GetOriginFormat() == ge::FORMAT_NHWC) {
        geometry.nhwc = true;
        geometry.batch = static_cast<uint64_t>(x.GetDim(0));
        geometry.inputH = static_cast<uint64_t>(x.GetDim(1));
        geometry.inputW = static_cast<uint64_t>(x.GetDim(2));
        geometry.inChannels = static_cast<uint64_t>(x.GetDim(3));
        geometry.kernelH = static_cast<uint64_t>(filter.GetDim(0));
        geometry.kernelW = static_cast<uint64_t>(filter.GetDim(1));
        geometry.outChannels = static_cast<uint64_t>(filter.GetDim(3));
    } else {
        return false;
    }
    for (size_t index = 0U; index < 4U; ++index) {
        if (x.GetDim(index) <= 0 || filter.GetDim(index) <= 0) {
            return false;
        }
    }
    const uint64_t filterChannels = static_cast<uint64_t>(
        filter.GetDim(geometry.nhwc ? 2U : 1U));

    int64_t strides[4] = {};
    int64_t pads[4] = {};
    int64_t dilations[4] = {};
    if (!ReadList4(attrs, 0U, strides) || !ReadList4(attrs, 1U, pads) ||
        !ReadList4(attrs, 2U, dilations)) {
        return false;
    }
    const int64_t* groups = attrs->GetAttrPointer<int64_t>(3U);
    const char* dataFormat = attrs->GetAttrPointer<char>(4U);
    const int64_t* offsetX = attrs->GetAttrPointer<int64_t>(5U);
    const char* padMode = attrs->GetAttrPointer<char>(6U);
    const bool* enableHf32 = attrs->GetAttrPointer<bool>(7U);
    if (groups == nullptr || dataFormat == nullptr || offsetX == nullptr ||
        padMode == nullptr || enableHf32 == nullptr || *groups <= 0 ||
        *enableHf32 ||
        std::strcmp(dataFormat, geometry.nhwc ? "NHWC" : "NCHW") != 0) {
        return false;
    }
    const size_t hIndex = geometry.nhwc ? 1U : 2U;
    const size_t wIndex = geometry.nhwc ? 2U : 3U;
    const size_t cIndex = geometry.nhwc ? 3U : 1U;
    if (strides[0] != 1 || strides[cIndex] != 1 ||
        dilations[0] != 1 || dilations[cIndex] != 1 ||
        strides[hIndex] <= 0 || strides[wIndex] <= 0 ||
        dilations[hIndex] <= 0 || dilations[wIndex] <= 0) {
        return false;
    }
    geometry.strideH = static_cast<uint64_t>(strides[hIndex]);
    geometry.strideW = static_cast<uint64_t>(strides[wIndex]);
    geometry.dilationH = static_cast<uint64_t>(dilations[hIndex]);
    geometry.dilationW = static_cast<uint64_t>(dilations[wIndex]);
    geometry.groups = static_cast<uint64_t>(*groups);
    geometry.offsetX = *offsetX;
    if (filterChannels * geometry.groups != geometry.inChannels) {
        return false;
    }
    uint64_t resolvedPads[4] = {};
    if (!conv2d_v2_host::ResolvePads(
            geometry.inputH, geometry.inputW,
            geometry.kernelH, geometry.kernelW,
            geometry.strideH, geometry.strideW,
            geometry.dilationH, geometry.dilationW,
            pads, padMode, resolvedPads)) {
        return false;
    }
    geometry.padTop = resolvedPads[0];
    geometry.padBottom = resolvedPads[1];
    geometry.padLeft = resolvedPads[2];
    geometry.padRight = resolvedPads[3];

    const auto* biasStorage = context->GetOptionalInputShape(2);
    const auto* biasDesc = context->GetOptionalInputDesc(2);
    geometry.hasBias = biasStorage != nullptr || biasDesc != nullptr;
    if (geometry.hasBias) {
        if (biasStorage == nullptr || biasDesc == nullptr ||
            biasDesc->GetDataType() != ge::DT_FLOAT16) {
            return false;
        }
        const auto& bias = biasStorage->GetOriginShape();
        if (bias.GetDimNum() != 1U || bias.GetDim(0) <= 0 ||
            static_cast<uint64_t>(bias.GetDim(0)) != geometry.outChannels) {
            return false;
        }
    }
    const auto* offsetStorage = context->GetOptionalInputShape(3);
    const auto* offsetDesc = context->GetOptionalInputDesc(3);
    const bool hasOffset = offsetStorage != nullptr || offsetDesc != nullptr;
    if (hasOffset) {
        if (offsetStorage == nullptr || offsetDesc == nullptr ||
            offsetDesc->GetDataType() != ge::DT_INT8) {
            return false;
        }
        const auto& offset = offsetStorage->GetOriginShape();
        if (offset.GetDimNum() != 1U || offset.GetDim(0) != 1) {
            return false;
        }
    }
    return true;
}
}  // namespace

ge::graphStatus TilingConv2DV2Arch31(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    conv2d_v2_host::Geometry geometry;
    if (!ParseGeometry(context, geometry)) {
        return ge::GRAPH_FAILED;
    }
    conv2d_v2_tiling::Conv2DV2TilingDataPod plan{};
    if (!conv2d_v2_host::BuildPlan(geometry, plan)) {
        return ge::GRAPH_FAILED;
    }
    static_assert(sizeof(plan) == 88U, "Conv2DV2 host/device tiling ABI drift");
    auto* raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetData() == nullptr ||
        raw->GetCapacity() < sizeof(plan)) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &plan, sizeof(plan));
    raw->SetDataSize(sizeof(plan));
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = kWorkspaceBytes;
    context->SetBlockDim(kBlockDim);
    context->SetTilingKey(
        conv2d_v2_host::SelectTilingKey(geometry, plan));
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
