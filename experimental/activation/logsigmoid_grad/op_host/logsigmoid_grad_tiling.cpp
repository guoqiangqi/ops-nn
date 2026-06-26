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
#include <set>

#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/logsigmoid_grad_tiling_data.h"
#include "../op_kernel/logsigmoid_grad_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr int64_t CACHE_LINE_BYTE_LENGTH = 512;
constexpr int64_t FP32_BUFFER_COEFFICIENT = 37;
constexpr int64_t LOW_PRECISION_BUFFER_COEFFICIENT = 29;
constexpr int64_t COMPARE_ALIGN_BYTES = 256;
constexpr int64_t MAX_SAFE_TILE_ELEMENTS = 4096;

struct LogsigmoidGradCompileInfo {};

static const gert::Shape SCALAR_SHAPE = {1};

static const gert::Shape &EnsureNotScalar(const gert::Shape &shape)
{
    if (shape.GetDimNum() == 0) {
        return SCALAR_SHAPE;
    }
    return shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext *context, uint64_t &ubSize, int64_t &coreNum)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto *platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    platform_ascendc::PlatformAscendC platform(platformInfo);
    const auto aivCoreNum = platform.GetCoreNumAiv();
    coreNum = static_cast<int64_t>(aivCoreNum);
    OP_CHECK_IF(coreNum < 1, OP_LOGE(context, "invalid aiv core num"), return ge::GRAPH_FAILED);

    ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize < 1, OP_LOGE(context, "invalid ub size"), return ge::GRAPH_FAILED);
    // success
    return ge::GRAPH_SUCCESS;
}

// Get shape attrs info
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext *context, int64_t &totalLength,
                                         ge::DataType &dataType)
{
    auto *gradShape = context->GetInputShape(0);
    auto *selfShape = context->GetInputShape(1);
    auto *outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    const gert::Shape &gradStorageShape = EnsureNotScalar(gradShape->GetStorageShape());
    const gert::Shape &selfStorageShape = EnsureNotScalar(selfShape->GetStorageShape());
    const gert::Shape &outStorageShape = EnsureNotScalar(outShape->GetStorageShape());
    OP_CHECK_IF(gradStorageShape != selfStorageShape, OP_LOGE(context, "input shape mismatch"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gradStorageShape != outStorageShape, OP_LOGE(context, "output shape mismatch"),
                return ge::GRAPH_FAILED);

    auto *gradDesc = context->GetInputDesc(0);
    auto *selfDesc = context->GetInputDesc(1);
    auto *outDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDesc);

    dataType = gradDesc->GetDataType();
    OP_CHECK_IF(selfDesc->GetDataType() != dataType, OP_LOGE(context, "input dtype mismatch"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(outDesc->GetDataType() != dataType, OP_LOGE(context, "output dtype mismatch"),
                return ge::GRAPH_FAILED);

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0, OP_LOGE(context, "invalid dtype"), return ge::GRAPH_FAILED);

    totalLength = gradStorageShape.GetShapeSize();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext *context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static int64_t AlignDown(int64_t value, int64_t align)
{
    if (align == 0) {
        return value;
    }
    if (align < 0) {
        return value;
    }
    return (value / align) * align;
}

static ge::graphStatus ComputeBlockPartition(int64_t totalLength, int64_t coreNum, int64_t cacheLineElements,
                                             int64_t &formerNum, int64_t &formerLength, int64_t &tailLength,
                                             int64_t &usedCoreNum)
{
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    if (cacheLineElements == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t totalLengthCore = (totalLength + coreNum - 1) / coreNum;
    int64_t totalLengthCoreAlign =
        ((totalLengthCore + cacheLineElements - 1) / cacheLineElements) * cacheLineElements;
    if (totalLengthCoreAlign == 0) {
        return ge::GRAPH_FAILED;
    }
    usedCoreNum = (totalLength + totalLengthCoreAlign - 1) / totalLengthCoreAlign;
    formerNum = usedCoreNum - 1;
    formerLength = totalLengthCoreAlign;
    tailLength = totalLength - formerNum * formerLength;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeTileLength(int64_t dtypeId, int64_t dtypeSize, uint64_t ubSize,
                                         int64_t formerLength, int64_t &tileLength)
{
    int64_t bufferCoefficient = (dtypeId == 0) ? FP32_BUFFER_COEFFICIENT : LOW_PRECISION_BUFFER_COEFFICIENT;
    if (bufferCoefficient == 0) {
        return ge::GRAPH_FAILED;
    }
    if (dtypeSize == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t maxTileElements = static_cast<int64_t>(ubSize) / bufferCoefficient;
    int64_t alignElements = 32 / dtypeSize;
    if (alignElements == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t floatBytes = static_cast<int64_t>(sizeof(float));
    if (floatBytes == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t compareAlignElements = COMPARE_ALIGN_BYTES / floatBytes;
    if (compareAlignElements > alignElements) {
        alignElements = compareAlignElements;
    }
    tileLength = (maxTileElements / alignElements) * alignElements;
    if (tileLength == 0) {
        tileLength = alignElements;
    }
    if (tileLength > MAX_SAFE_TILE_ELEMENTS) {
        tileLength = MAX_SAFE_TILE_ELEMENTS;
    }
    int64_t blockTileLimit = AlignDown(formerLength, alignElements);
    if (blockTileLimit == 0) {
        blockTileLimit = alignElements;
    }
    if (blockTileLimit < tileLength) {
        tileLength = blockTileLimit;
    }
    return ge::GRAPH_SUCCESS;
}

static int64_t GetDtypeId(ge::DataType dataType)
{
    if (dataType == ge::DT_FLOAT) {
        return 0;
    }
    if (dataType == ge::DT_FLOAT16) {
        return 1;
    }
    return 2;
}

static ge::graphStatus FillTilingData(LogsigmoidGradTilingData *tiling, int64_t totalLength, ge::DataType dataType,
                                      uint64_t ubSize, int64_t coreNum, uint32_t &blockDim)
{
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    if (typeLength == 0) {
        return ge::GRAPH_FAILED;
    }

    int64_t dtypeSize = static_cast<int64_t>(typeLength);
    if (dtypeSize == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t cacheLineElements = CACHE_LINE_BYTE_LENGTH / dtypeSize;
    if (cacheLineElements == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t usedCoreNum = 0;
    int64_t formerNum = 0;
    int64_t formerLength = 0;
    int64_t tailLength = 0;
    if (ComputeBlockPartition(totalLength, coreNum, cacheLineElements, formerNum, formerLength, tailLength,
                              usedCoreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    int64_t dtypeId = GetDtypeId(dataType);
    int64_t tileLength = 0;
    if (ComputeTileLength(dtypeId, dtypeSize, ubSize, formerLength, tileLength) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    tiling->formerNum = formerNum;
    tiling->formerLength = formerLength;
    tiling->tailLength = tailLength;
    tiling->tileLength = tileLength;
    blockDim = static_cast<uint32_t>(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LogsigmoidGradTilingFunc(gert::TilingContext *context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalLength = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalLength, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    auto *tiling = context->GetTilingData<LogsigmoidGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(LogsigmoidGradTilingData), 0, sizeof(LogsigmoidGradTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint32_t blockDim = 1;
    OP_CHECK_IF(FillTilingData(tiling, totalLength, dataType, ubSize, coreNum, blockDim) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "FillTilingData error"), return ge::GRAPH_FAILED);

    context->SetBlockDim(blockDim);
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(LOGSIGMOID_GRAD_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogsigmoidGrad([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogsigmoidGrad)
    .Tiling(LogsigmoidGradTilingFunc)
    .TilingParse<LogsigmoidGradCompileInfo>(TilingParseForLogsigmoidGrad);
}  // namespace optiling
