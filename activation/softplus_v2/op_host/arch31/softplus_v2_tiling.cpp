/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "softplus_v2_tiling.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t kTilingVersion = 1U;
constexpr uint32_t kDtypeFp16 = 0U;
constexpr uint32_t kDtypeFp32 = 1U;
constexpr uint32_t kOverflowGuard = 1U;
constexpr uint32_t kUnitBeta = 2U;
constexpr uint32_t kBlockDim = 1U;
constexpr size_t kWorkspaceBytes = 32U;
constexpr uint64_t kUbReserveBytes = 16U * 1024U;
constexpr uint32_t kTileAlignment = 64U;

float SafeInvBeta(float beta)
{
    return std::fabs(beta) <= std::numeric_limits<float>::epsilon()
        ? std::numeric_limits<float>::infinity()
        : 1.0f / beta;
}

bool ShapeElements(const gert::StorageShape* storage, uint64_t& elements)
{
    if (storage == nullptr) {
        return false;
    }
    const auto& shape = storage->GetStorageShape();
    if (shape.GetDimNum() > 8U) {
        return false;
    }
    elements = 1U;
    for (size_t i = 0U; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return false;
        }
        if (dim == 0) {
            elements = 0U;
            continue;
        }
        const uint64_t value = static_cast<uint64_t>(dim);
        if (elements > std::numeric_limits<uint64_t>::max() / value) {
            return false;
        }
        elements *= value;
    }
    return true;
}

uint32_t TileElements(uint64_t elements, uint32_t elementBytes, uint64_t ubBytes)
{
    if (elements == 0U || elementBytes == 0U || ubBytes <= kUbReserveBytes) {
        return elements == 0U ? 0U : kTileAlignment;
    }
    uint64_t maximum = (ubBytes - kUbReserveBytes) /
        (4U * static_cast<uint64_t>(elementBytes));
    maximum = (maximum / kTileAlignment) * kTileAlignment;
    if (maximum < kTileAlignment) {
        maximum = kTileAlignment;
    }
    uint64_t useful = elements < maximum ? elements : maximum;
    useful = ((useful + kTileAlignment - 1U) / kTileAlignment) * kTileAlignment;
    return static_cast<uint32_t>(useful < maximum ? useful : maximum);
}
}  // namespace

static ge::graphStatus TilingSoftplusV2(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* inputShape = context->GetInputShape(0);
    const auto* inputDesc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    auto* platformInfo = context->GetPlatformInfo();
    if (inputShape == nullptr || inputDesc == nullptr || attrs == nullptr ||
        platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t dtype = 0U;
    uint32_t elementBytes = 0U;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16) {
        dtype = kDtypeFp16;
        elementBytes = 2U;
    } else if (inputDesc->GetDataType() == ge::DT_FLOAT) {
        dtype = kDtypeFp32;
        elementBytes = 4U;
    } else {
        return ge::GRAPH_FAILED;
    }

    uint64_t totalLength = 0U;
    if (!ShapeElements(inputShape, totalLength)) {
        return ge::GRAPH_FAILED;
    }
    const float* betaAttr = attrs->GetAttrPointer<float>(0);
    const float* thresholdAttr = attrs->GetAttrPointer<float>(1);
    const float beta = betaAttr == nullptr ? 1.0f : *betaAttr;
    const float threshold = thresholdAttr == nullptr ? 20.0f : *thresholdAttr;

    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubBytes = 0U;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (ubBytes == 0U) {
        return ge::GRAPH_FAILED;
    }

    softplus_v2_tiling::SoftplusV2TilingDataPod plan{};
    plan.version = kTilingVersion;
    plan.dtype = dtype;
    plan.totalLength = totalLength;
    plan.tileLength = TileElements(totalLength, elementBytes, ubBytes);
    plan.flags = 0U;
    if (!std::isfinite(threshold) || threshold > 80.0f) {
        plan.flags |= kOverflowGuard;
    }
    if (beta == 1.0f) {
        plan.flags |= kUnitBeta;
    }
    plan.beta = beta;
    plan.threshold = threshold;
    plan.invBeta = SafeInvBeta(beta);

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
    context->SetTilingKey(0U);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseSoftplusV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftplusV2CompileInfo {};

IMPL_OP_OPTILING(SoftplusV2)
    .Tiling(TilingSoftplusV2)
    .TilingParse<SoftplusV2CompileInfo>(TilingParseSoftplusV2);
}  // namespace optiling
