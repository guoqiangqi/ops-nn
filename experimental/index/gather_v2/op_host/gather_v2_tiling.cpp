/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../op_kernel/gather_v2_tiling_data.h"
#include "../op_kernel/gather_v2_tiling_key.h"
#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace optiling {
namespace {
constexpr uint32_t RESERVED_UB_SIZE = 8 * 1024;
constexpr uint32_t MIN_TILE_COUNT = 1;
constexpr uint32_t BLOCK_BYTES = 32;

struct GatherV2CompileInfo {
    int32_t coreNum = 0;
    uint64_t ubSize = 0;
};

uint32_t GetTypeBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_BOOL:
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_DOUBLE:
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8;
        default:
            return 4;
    }
}

uint64_t ShapeSize(const gert::Shape& shape)
{
    uint64_t size = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        size *= static_cast<uint64_t>(shape.GetDim(i));
    }
    return size;
}

uint64_t RangeShapeSize(const gert::Shape& shape, int64_t begin, int64_t end)
{
    uint64_t size = 1;
    for (int64_t i = begin; i < end; ++i) {
        size *= static_cast<uint64_t>(shape.GetDim(i));
    }
    return size;
}
} // namespace

static ge::graphStatus TilingPrepare4GatherV2(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<GatherV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(
        compileInfo->coreNum <= 0 || compileInfo->ubSize <= RESERVED_UB_SIZE,
        OP_LOGE(context, "invalid platform resource."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4GatherV2(gert::TilingContext* context)
{
    auto compileInfo = reinterpret_cast<const GatherV2CompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    const auto* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const auto* indicesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    const auto* xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const auto* indicesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);

    const gert::Shape& xStorageShape = xShape->GetStorageShape();
    const gert::Shape& indicesStorageShape = indicesShape->GetStorageShape();
    const int64_t xDimNum = xStorageShape.GetDimNum();
    OP_CHECK_IF(xDimNum <= 0, OP_LOGE(context, "x rank must be greater than 0."), return ge::GRAPH_FAILED);

    auto* tiling = context->GetTilingData<GatherV2TilingData>();
    const uint32_t xBytes = GetTypeBytes(xDesc->GetDataType());
    const uint32_t indexBytes = GetTypeBytes(indicesDesc->GetDataType());
    const uint64_t indicesCount = ShapeSize(indicesStorageShape);
    // axis is a scalar input tensor, not an attribute. This skeleton records a
    // conservative axis-0 tiling layout; production tiling should add const-axis
    // extraction and select the real layout before enabling computation.
    constexpr int64_t defaultAxis = 0;
    const uint64_t outerSize = 1;
    const uint64_t innerSize = RangeShapeSize(xStorageShape, defaultAxis + 1, xDimNum);
    const uint64_t totalCount = outerSize * indicesCount * innerSize;
    const uint32_t tileBytes = xBytes + indexBytes;
    uint32_t tileCount = static_cast<uint32_t>((compileInfo->ubSize - RESERVED_UB_SIZE) / tileBytes);
    tileCount = tileCount / BLOCK_BYTES * BLOCK_BYTES;
    if (tileCount < MIN_TILE_COUNT) {
        tileCount = MIN_TILE_COUNT;
    }

    uint32_t blockDim = static_cast<uint32_t>(
        totalCount < static_cast<uint64_t>(compileInfo->coreNum) ? totalCount : compileInfo->coreNum);
    if (blockDim == 0) {
        blockDim = 1;
    }
    const uint64_t perCore = (totalCount + blockDim - 1) / blockDim;
    const uint64_t lastCore = totalCount > perCore * (blockDim - 1) ? totalCount - perCore * (blockDim - 1) : 0;

    tiling->set_totalCount(totalCount);
    tiling->set_outerSize(outerSize);
    tiling->set_axisDim(static_cast<uint64_t>(xStorageShape.GetDim(defaultAxis)));
    tiling->set_innerSize(innerSize);
    tiling->set_indicesCount(indicesCount);
    tiling->set_perCoreCount(perCore);
    tiling->set_lastCoreCount(lastCore);
    tiling->set_tileCount(tileCount);
    tiling->set_xTypeBytes(xBytes);
    tiling->set_indexTypeBytes(indexBytes);
    tiling->set_axis(defaultAxis);
    tiling->set_batchDims(0);
    tiling->set_negativeIndexSupport(0);
    context->SetBlockDim(blockDim);
    context->SetTilingKey(
        indicesDesc->GetDataType() == ge::DT_INT64 ? GATHER_V2_TILING_KEY_INDEX_I64 : GATHER_V2_TILING_KEY_INDEX_I32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GatherV2).Tiling(Tiling4GatherV2).TilingParse<GatherV2CompileInfo>(TilingPrepare4GatherV2);
} // namespace optiling
