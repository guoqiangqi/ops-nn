/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file soft_shrink_tiling.cpp
 * \brief tiling implementation for soft_shrink operator
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/soft_shrink_tiling_data.h"
#include "../../op_kernel/arch35/soft_shrink_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr int64_t ALIGN_SIZE = 32;

struct SoftShrinkCompileInfo {};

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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
                                          int64_t& totalElements,
                                          ge::DataType& dataType,
                                          float& lambd)
{
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto storageShape = EnsureNotScalar(inputShape->GetStorageShape());
    totalElements = storageShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supportedDtype.count(dataType) == 0,
        OP_LOGE(context, "SoftShrink: unsupported dtype"), return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* lambdPtr = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, lambdPtr);
    lambd = *lambdPtr;
    OP_CHECK_IF(lambd < 0.0f,
        OP_LOGE(context, "SoftShrink: lambd must be >= 0, got %f", lambd),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftShrinkTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalElements;
    ge::DataType dataType;
    float lambd;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalElements, dataType, lambd) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    SoftShrinkTilingData* tiling = context->GetTilingData<SoftShrinkTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SoftShrinkTilingData), 0, sizeof(SoftShrinkTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->totalElements = totalElements;
    tiling->lambd = lambd;

    if (totalElements == 0) {
        tiling->needCoreNum = 1;
        tiling->perCoreElements = 0;
        tiling->lastCoreElements = 0;
        context->SetBlockDim(1);
        context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));
        uint64_t tilingKey = GET_TPL_TILING_KEY(SOFT_SHRINK_TPL_SCH_MODE_0);
        if (dataType == ge::DT_FLOAT) {
            tilingKey = GET_TPL_TILING_KEY(SOFT_SHRINK_TPL_SCH_MODE_0);
        } else if (dataType == ge::DT_FLOAT16) {
            tilingKey = GET_TPL_TILING_KEY(SOFT_SHRINK_TPL_SCH_MODE_1);
        } else if (dataType == ge::DT_BF16) {
            tilingKey = GET_TPL_TILING_KEY(SOFT_SHRINK_TPL_SCH_MODE_2);
        }
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    int64_t idealPerCore = Ops::Base::CeilDiv(totalElements, coreNum);
    int64_t perCoreElements = Ops::Base::CeilAlign(
        std::max(static_cast<int64_t>(1024), idealPerCore), ALIGN_SIZE);
    int64_t needCoreNum = Ops::Base::CeilDiv(totalElements, perCoreElements);

    if (needCoreNum > coreNum) {
        needCoreNum = coreNum;
        perCoreElements = Ops::Base::CeilAlign(
            Ops::Base::CeilDiv(totalElements, coreNum), ALIGN_SIZE);
    }

    int64_t lastCoreElements = totalElements - perCoreElements * (needCoreNum - 1);

    tiling->needCoreNum = static_cast<int32_t>(needCoreNum);
    tiling->perCoreElements = perCoreElements;
    tiling->lastCoreElements = lastCoreElements;

    context->SetBlockDim(needCoreNum);
    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));

    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SOFT_SHRINK_TPL_SCH_MODE_0);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFT_SHRINK_TPL_SCH_MODE_1);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFT_SHRINK_TPL_SCH_MODE_2);
    } else {
        OP_LOGE(context, "SoftShrink: unsupported dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftShrink([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftShrink).Tiling(SoftShrinkTilingFunc).TilingParse<SoftShrinkCompileInfo>(TilingParseForSoftShrink);

} // namespace optiling
