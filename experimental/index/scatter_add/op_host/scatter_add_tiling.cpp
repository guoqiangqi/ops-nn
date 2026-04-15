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
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "experimental/index/scatter_add/op_kernel/scatter_add_tiling_data.h"
#include "experimental/index/scatter_add/op_kernel/scatter_add_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t DIMS_LIMIT = 8;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t ALIGN_SIZE = 32;
constexpr int64_t INDICES_DTYPE_SIZE = 4;

static const gert::Shape g_vec_1_shape = {1};

struct ScatterAddCompileInfo {};

inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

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

static int64_t GetDtypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:
            return 4;
        case ge::DT_FLOAT16:
            return 2;
        case ge::DT_INT32:
            return 4;
        default:
            return 4;
    }
}

static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, int64_t& indicesLength, int64_t& varLength, int64_t& dtypeSize,
    ge::DataType& dataType)
{
    auto varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    auto inputVarShape = EnsureNotScalar(varShape->GetStorageShape());

    auto indicesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    auto inputIndicesShape = EnsureNotScalar(indicesShape->GetStorageShape());

    varLength = inputVarShape.GetShapeSize();
    indicesLength = inputIndicesShape.GetShapeSize();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32};
    auto varDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    dataType = varDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "ScatterAdd: unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    auto indicesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    ge::DataType indicesDtype = indicesDesc->GetDataType();
    if (indicesDtype != ge::DT_INT32) {
        OP_LOGE(context, "ScatterAdd: indices dtype must be int32");
        return ge::GRAPH_FAILED;
    }

    dtypeSize = GetDtypeSize(dataType);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ScatterAddTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t indicesLength;
    int64_t varLength;
    int64_t dtypeSize;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, indicesLength, varLength, dtypeSize, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ScatterAddTilingData* tiling = context->GetTilingData<ScatterAddTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ScatterAddTilingData), 0, sizeof(ScatterAddTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->varLength = varLength;
    tiling->totalLength = indicesLength;
    tiling->dtypeSize = dtypeSize;
    tiling->indicesDtypeSize = INDICES_DTYPE_SIZE;

    int64_t blockLength = Ops::Base::CeilDiv(indicesLength, coreNum);
    tiling->blockLength = blockLength;
    int64_t usedCoreNum = Ops::Base::CeilDiv(indicesLength, blockLength);

    int64_t alignLength = ALIGN_SIZE / dtypeSize;
    int64_t ubCanUse = static_cast<int64_t>(ubSize);
    int64_t singleBufferSize = ubCanUse / BUFFER_NUM;
    int64_t elementsPerBuffer = (singleBufferSize / (dtypeSize + INDICES_DTYPE_SIZE));
    tiling->ubTileLength = Ops::Base::FloorAlign(elementsPerBuffer, alignLength);

    context->SetBlockDim(usedCoreNum);

    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SCATTER_ADD_TPL_SCH_MODE_0);
    } else if (dataType == ge::DT_INT32) {
        tilingKey = GET_TPL_TILING_KEY(SCATTER_ADD_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "ScatterAdd: unsupported dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForScatterAdd([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ScatterAdd).Tiling(ScatterAddTilingFunc).TilingParse<ScatterAddCompileInfo>(TilingParseForScatterAdd);
} // namespace optiling
