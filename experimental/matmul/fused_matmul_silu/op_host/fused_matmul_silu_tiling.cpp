/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cstdint>
#include <cstring>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/fused_matmul_silu_tiling_data.h"

namespace optiling {
namespace {

constexpr uint64_t kSysWorkspaceSize = 16UL * 1024UL * 1024UL;
constexpr uint64_t kBaseM = 1UL;
constexpr uint64_t kBaseN = 1UL;
constexpr uint64_t kBlockK = 64UL;
constexpr uint64_t kMaxSupportedK = 4096UL;

struct CompileInfo {};

struct PlatformInfo {
    uint64_t aicNum = 1;
    uint64_t ubSize = 0;
    uint64_t l1Size = 0;
    uint64_t l0cSize = 0;
};

struct ShapeInfo {
    uint64_t m = 0;
    uint64_t n = 0;
    uint64_t k = 0;
};

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return divisor == 0 ? value : (value + divisor - 1) / divisor;
}

ge::graphStatus ReadPlatform(gert::TilingContext* context, PlatformInfo& info)
{
    auto* rawPlatform = context->GetPlatformInfo();
    if (rawPlatform == nullptr) {
        OP_LOGE(context->GetNodeName(), "platform info is null");
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(rawPlatform);
    info.aicNum = platform.GetCoreNumAic();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, info.ubSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, info.l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, info.l0cSize);
    if (info.aicNum == 0 || info.ubSize == 0 || info.l1Size == 0 || info.l0cSize == 0) {
        OP_LOGE(context->GetNodeName(), "invalid platform resource");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReadTensorInfo(gert::TilingContext* context,
    const gert::StorageShape*& xShape,
    const gert::StorageShape*& weightShape,
    const gert::StorageShape*& biasShape,
    const gert::CompileTimeTensorDesc*& xDesc,
    const gert::CompileTimeTensorDesc*& weightDesc,
    const gert::CompileTimeTensorDesc*& biasDesc,
    const gert::CompileTimeTensorDesc*& yDesc)
{
    xShape = context->GetInputShape(0);
    weightShape = context->GetInputShape(1);
    biasShape = context->GetInputShape(2);
    xDesc = context->GetInputDesc(0);
    weightDesc = context->GetInputDesc(1);
    biasDesc = context->GetInputDesc(2);
    yDesc = context->GetOutputDesc(0);
    if (xShape == nullptr || weightShape == nullptr || biasShape == nullptr ||
        xDesc == nullptr || weightDesc == nullptr || biasDesc == nullptr || yDesc == nullptr) {
        OP_LOGE(context->GetNodeName(), "shape or descriptor is null");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckTensorDesc(gert::TilingContext* context,
    const gert::CompileTimeTensorDesc* xDesc,
    const gert::CompileTimeTensorDesc* weightDesc,
    const gert::CompileTimeTensorDesc* biasDesc,
    const gert::CompileTimeTensorDesc* yDesc)
{
    auto xFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetStorageFormat()));
    auto wFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(weightDesc->GetStorageFormat()));
    auto bFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(biasDesc->GetStorageFormat()));
    auto yFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(yDesc->GetStorageFormat()));
    if (xFormat != ge::FORMAT_ND || wFormat != ge::FORMAT_ND ||
        bFormat != ge::FORMAT_ND || yFormat != ge::FORMAT_ND) {
        OP_LOGE(context->GetNodeName(), "FusedMatmulSilu only supports ND format");
        return ge::GRAPH_FAILED;
    }
    if (xDesc->GetDataType() != ge::DT_BF16 || weightDesc->GetDataType() != ge::DT_BF16 ||
        biasDesc->GetDataType() != ge::DT_BF16 || yDesc->GetDataType() != ge::DT_BF16) {
        OP_LOGE(context->GetNodeName(), "FusedMatmulSilu only supports BF16");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReadShape(gert::TilingContext* context, ShapeInfo& shape)
{
    const gert::StorageShape* xShape = nullptr;
    const gert::StorageShape* weightShape = nullptr;
    const gert::StorageShape* biasShape = nullptr;
    const gert::CompileTimeTensorDesc* xDesc = nullptr;
    const gert::CompileTimeTensorDesc* weightDesc = nullptr;
    const gert::CompileTimeTensorDesc* biasDesc = nullptr;
    const gert::CompileTimeTensorDesc* yDesc = nullptr;
    if (ReadTensorInfo(context, xShape, weightShape, biasShape, xDesc, weightDesc, biasDesc, yDesc) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckTensorDesc(context, xDesc, weightDesc, biasDesc, yDesc) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const auto& x = xShape->GetStorageShape();
    const auto& w = weightShape->GetStorageShape();
    const auto& b = biasShape->GetStorageShape();
    if (x.GetDimNum() != 2 || w.GetDimNum() != 2 || b.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "expected x/weight/bias ranks 2/2/1");
        return ge::GRAPH_FAILED;
    }

    shape.m = static_cast<uint64_t>(x.GetDim(0));
    shape.k = static_cast<uint64_t>(x.GetDim(1));
    shape.n = static_cast<uint64_t>(w.GetDim(0));
    uint64_t weightK = static_cast<uint64_t>(w.GetDim(1));
    uint64_t biasN = static_cast<uint64_t>(b.GetDim(0));
    if (shape.m == 0 || shape.n == 0 || shape.k == 0 || weightK != shape.k || biasN != shape.n) {
        OP_LOGE(context->GetNodeName(), "invalid or mismatched shape");
        return ge::GRAPH_FAILED;
    }
    if (shape.k % kBlockK != 0) {
        OP_LOGE(context->GetNodeName(), "FusedMatmulSilu simple kernel requires K aligned to 64");
        return ge::GRAPH_FAILED;
    }
    if (shape.k > kMaxSupportedK) {
        OP_LOGE(context->GetNodeName(), "FusedMatmulSilu simple kernel only supports K <= 4096");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void FillSplit(const ShapeInfo& shape, FusedMatmulSiluTilingData& tiling)
{
    uint64_t baseM = kBaseM;
    uint64_t baseN = kBaseN;

    uint64_t mBlocks = CeilDiv(shape.m, baseM);
    uint64_t nBlocks = CeilDiv(shape.n, baseN);
    uint64_t totalBlocks = std::max<uint64_t>(1, mBlocks * nBlocks);

    tiling.params.m = static_cast<uint32_t>(shape.m);
    tiling.params.n = static_cast<uint32_t>(shape.n);
    tiling.params.k = static_cast<uint32_t>(shape.k);
    tiling.params.baseM = static_cast<uint32_t>(baseM);
    tiling.params.baseN = static_cast<uint32_t>(baseN);
    tiling.params.mBlocks = static_cast<uint32_t>(mBlocks);
    tiling.params.nBlocks = static_cast<uint32_t>(nBlocks);
    tiling.params.totalBlocks = static_cast<uint32_t>(totalBlocks);
    tiling.params.activateTileElems = static_cast<uint32_t>(baseM * baseN);
    tiling.params.usedCoreNum = 1;
}

void SetWorkspace(gert::TilingContext* context, const FusedMatmulSiluTilingData& tiling)
{
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = kSysWorkspaceSize + platform.GetLibApiWorkSpaceSize();
    context->SetBlockDim(tiling.params.usedCoreNum);
    context->SetScheduleMode(1);
}

} // namespace

ge::graphStatus PrepareForFusedMatmulSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForFusedMatmulSilu(gert::TilingContext* context)
{
    if (context == nullptr || context->GetRawTilingData() == nullptr || context->GetWorkspaceSizes(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }

    PlatformInfo platform;
    ShapeInfo shape;
    if (ReadPlatform(context, platform) != ge::GRAPH_SUCCESS || ReadShape(context, shape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    FusedMatmulSiluTilingData tiling {};
    FillSplit(shape, tiling);

    auto* raw = context->GetRawTilingData();
    auto ret = memcpy_s(raw->GetData(), raw->GetCapacity(), &tiling, sizeof(FusedMatmulSiluTilingData));
    if (ret != EOK) {
        OP_LOGE(context->GetNodeName(), "copy tiling data failed");
        return ge::GRAPH_FAILED;
    }
    raw->SetDataSize(sizeof(FusedMatmulSiluTilingData));
    SetWorkspace(context, tiling);
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedMatmulSilu)
    .Tiling(TilingForFusedMatmulSilu)
    .TilingParse<CompileInfo>(PrepareForFusedMatmulSilu);

} // namespace optiling
