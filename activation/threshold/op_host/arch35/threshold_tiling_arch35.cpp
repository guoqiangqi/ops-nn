/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "../../op_kernel/threshold_v2_tiling_data.h"

namespace optiling {
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

struct ThresholdV2CompileInfo {
};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckShapeAndDtype(gert::TilingContext* context, int64_t& totalNum)
{
    auto selfShapeDesc = context->GetInputShape(0);
    auto thresholdShapeDesc = context->GetInputShape(1);
    auto valueShapeDesc = context->GetInputShape(2);
    auto outShapeDesc = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShapeDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, thresholdShapeDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueShapeDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShapeDesc);

    const auto& selfShape = selfShapeDesc->GetStorageShape();
    const auto& outShape = outShapeDesc->GetStorageShape();
    OP_CHECK_IF(selfShape != outShape, OP_LOGE(context, "self and out shape should be same"), return ge::GRAPH_FAILED);
    totalNum = selfShape.GetShapeSize();

    const auto& thresholdShape = thresholdShapeDesc->GetStorageShape();
    const auto& valueShape = valueShapeDesc->GetStorageShape();
    OP_CHECK_IF(
        thresholdShape.GetShapeSize() != 1, OP_LOGE(context, "threshold must be scalar(1 element)"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        valueShape.GetShapeSize() != 1, OP_LOGE(context, "value must be scalar(1 element)"), return ge::GRAPH_FAILED);

    const std::set<ge::DataType> supportedDtype = {
        ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16,
        ge::DT_INT64};
    auto selfDesc = context->GetInputDesc(0);
    auto thresholdDesc = context->GetInputDesc(1);
    auto valueDesc = context->GetInputDesc(2);
    auto outDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, thresholdDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, valueDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDesc);

    ge::DataType selfDtype = selfDesc->GetDataType();
    ge::DataType thresholdDtype = thresholdDesc->GetDataType();
    ge::DataType valueDtype = valueDesc->GetDataType();
    ge::DataType outDtype = outDesc->GetDataType();
    OP_CHECK_IF(supportedDtype.count(selfDtype) == 0, OP_LOGE(context, "unsupported self dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(supportedDtype.count(outDtype) == 0, OP_LOGE(context, "unsupported out dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        selfDtype != outDtype || selfDtype != thresholdDtype || selfDtype != valueDtype,
        OP_LOGE(context, "all input/output dtypes should be same"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ThresholdV2TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t totalNum = 0;
    OP_CHECK_IF(
        CheckShapeAndDtype(context, totalNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "CheckShapeAndDtype error"),
        return ge::GRAPH_FAILED);

    if (totalNum <= 0) {
        ThresholdV2TilingData* tiling = context->GetTilingData<ThresholdV2TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        memset_s(tiling, sizeof(ThresholdV2TilingData), 0, sizeof(ThresholdV2TilingData));
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(
        SetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ThresholdV2TilingData* tiling = context->GetTilingData<ThresholdV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ThresholdV2TilingData), 0, sizeof(ThresholdV2TilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return ge::GRAPH_FAILED);

    uint64_t inputBytes = static_cast<uint64_t>(typeLength);
    uint64_t inputLengthBytes = static_cast<uint64_t>(totalNum) * inputBytes;
    uint32_t ubDataNumber = 2U;
    uint64_t tmp = (ubSize / BLOCK_SIZE / BUFFER_NUM);
    uint32_t tileBlockNum = 1U;
    if (tmp > 0) {
        uint64_t tb = tmp / ubDataNumber;
        tileBlockNum = (tb == 0) ? 1U : static_cast<uint32_t>(tb);
    }
    uint32_t tileDataNum = static_cast<uint32_t>((static_cast<uint64_t>(tileBlockNum) * BLOCK_SIZE) / inputBytes);
    if (tileDataNum == 0U) {
        tileDataNum = 1U;
    }

    uint64_t blocksTotal = (inputLengthBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;
    uint64_t coreNum64 = static_cast<uint64_t>(coreNum);
    if (coreNum64 > blocksTotal) {
        coreNum64 = blocksTotal;
    }
    if (coreNum64 == 0ULL) {
        coreNum64 = 1ULL;
    }
    uint32_t finalCoreNum = static_cast<uint32_t>(coreNum64);

    uint64_t everyCoreInputBlockNum = blocksTotal / coreNum64;
    uint32_t tailBlockNum = static_cast<uint32_t>(blocksTotal % coreNum64);
    uint64_t smallCoreDataNumU = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint32_t smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNumU);
    uint32_t smallTileNum = static_cast<uint32_t>(everyCoreInputBlockNum / static_cast<uint64_t>(tileBlockNum));
    uint32_t finalSmallTileNum =
        ((everyCoreInputBlockNum % tileBlockNum) == 0) ? smallTileNum : (smallTileNum + 1);
    int64_t smallTailDataNumI =
        static_cast<int64_t>(smallCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(smallTileNum);
    uint32_t smallTailDataNum = (smallTailDataNumI <= 0) ? tileDataNum : static_cast<uint32_t>(smallTailDataNumI);

    uint64_t bigEveryCoreBlockNum = everyCoreInputBlockNum + 1ULL;
    uint64_t bigCoreDataNumU = bigEveryCoreBlockNum * BLOCK_SIZE / inputBytes;
    uint32_t bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNumU);
    uint32_t bigTileNum = static_cast<uint32_t>(bigEveryCoreBlockNum / static_cast<uint64_t>(tileBlockNum));
    uint32_t finalBigTileNum = ((bigEveryCoreBlockNum % tileBlockNum) == 0) ? bigTileNum : (bigTileNum + 1);
    int64_t bigTailDataNumI =
        static_cast<int64_t>(bigCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(bigTileNum);
    uint32_t bigTailDataNum = (bigTailDataNumI <= 0) ? tileDataNum : static_cast<uint32_t>(bigTailDataNumI);

    tiling->smallCoreDataNum = static_cast<int64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<int64_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<int64_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<int64_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<int64_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<int64_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<int64_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<int64_t>(tailBlockNum);

    context->SetBlockDim(finalCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForThresholdV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ThresholdV2)
    .Tiling(ThresholdV2TilingFunc)
    .TilingParse<ThresholdV2CompileInfo>(TilingParseForThresholdV2);
} // namespace optiling
