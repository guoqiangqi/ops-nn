/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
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
#include "../op_kernel/heaviside_tiling_data.h"
#include "../op_kernel/heaviside_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr int64_t CACHE_LINE_BYTE_LENGTH = 512;
constexpr int64_t MIN_BYTES_PER_CORE = 16 * 1024;

struct HeavisideCompileInfo {};

static const gert::Shape SCALAR_SHAPE = {1};

static const gert::Shape& EnsureNotScalar(const gert::Shape& shape)
{
    return shape.GetDimNum() == 0 ? SCALAR_SHAPE : shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalLength, ge::DataType& dataType)
{
    auto* inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    totalLength = EnsureNotScalar(inputX->GetStorageShape()).GetShapeSize();

    auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                   ge::DT_INT8,  ge::DT_INT32,   ge::DT_INT64};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0, OP_LOGE(context, "invalid dtype"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

static int64_t GetBufferCoefficient(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT:
        case ge::DT_BF16:
            return 26; // three double-buffered tensors, three fp32 temporaries for BF16, and two masks
        case ge::DT_FLOAT16:
        case ge::DT_INT8:
            return 14; // three double-buffered tensors, fp16 temporaries where required, and two masks
        case ge::DT_INT32:
            return 24; // three double-buffered int32 queues
        case ge::DT_INT64:
            return 48; // three double-buffered int64 queues
        default:
            return 0;
    }
}

static void FillDefaultTiling(HeavisideTilingData* tiling, uint32_t dataType, gert::TilingContext* context)
{
    tiling->formerNum = 0;
    tiling->formerLength = 0;
    tiling->tailLength = 0;
    tiling->tileLength = 1;
    context->SetBlockDim(1);
    ASCENDC_TPL_SEL_PARAM(context, dataType);
}

static void FillNormalTiling(HeavisideTilingData* tiling, int64_t totalLength, uint64_t ubSize, int64_t coreNum,
                             ge::DataType dataType, uint32_t dataTypeKey, gert::TilingContext* context)
{
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return );

    const int64_t dtypeSize = static_cast<int64_t>(typeLength);
    const int64_t totalBytes = totalLength * dtypeSize;
    int64_t targetCoreNum = (totalBytes + MIN_BYTES_PER_CORE - 1) / MIN_BYTES_PER_CORE;
    targetCoreNum = std::max<int64_t>(1, targetCoreNum);
    targetCoreNum = std::min<int64_t>(targetCoreNum, coreNum);

    const int64_t cacheLineElements = std::max<int64_t>(1, CACHE_LINE_BYTE_LENGTH / dtypeSize);
    const int64_t totalLengthCore = (totalLength + targetCoreNum - 1) / targetCoreNum;
    const int64_t formerLength = ((totalLengthCore + cacheLineElements - 1) / cacheLineElements) * cacheLineElements;
    const int64_t usedCoreNum = std::max<int64_t>(1, (totalLength + formerLength - 1) / formerLength);

    const int64_t bufferCoefficient = GetBufferCoefficient(dataType);
    const int64_t alignElements = std::max<int64_t>(1, 32 / dtypeSize);
    int64_t tileLength = (static_cast<int64_t>(ubSize) / bufferCoefficient / alignElements) * alignElements;
    tileLength = std::max<int64_t>(tileLength, alignElements);

    tiling->formerNum = usedCoreNum - 1;
    tiling->formerLength = formerLength;
    tiling->tailLength = totalLength - tiling->formerNum * tiling->formerLength;
    tiling->tileLength = tileLength;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    ASCENDC_TPL_SEL_PARAM(context, dataTypeKey);
}

static ge::graphStatus HeavisideTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalLength = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalLength, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    auto* tiling = context->GetTilingData<HeavisideTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(HeavisideTilingData), 0, sizeof(HeavisideTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    const uint32_t dataTypeKey = static_cast<uint32_t>(dataType);
    if (totalLength <= 0) {
        FillDefaultTiling(tiling, dataTypeKey, context);
        return ge::GRAPH_SUCCESS;
    }
    FillNormalTiling(tiling, totalLength, ubSize, coreNum, dataType, dataTypeKey, context);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForHeaviside([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Heaviside).Tiling(HeavisideTilingFunc).TilingParse<HeavisideCompileInfo>(TilingParseForHeaviside);
} // namespace optiling
