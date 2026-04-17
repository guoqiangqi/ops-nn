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
 * \file foreach_add_list_tiling.cpp
 * \brief Tiling implementation for ForeachAddList
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/foreach_add_list_tiling_data.h"
#include "../../op_kernel/arch35/foreach_add_list_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr uint32_t INPUT_IDX_0 = 0;
constexpr uint32_t INPUT_IDX_1 = 1;

struct ForeachAddListCompileInfo {};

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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, uint64_t& tensorNum, uint64_t& totalAllElements, ge::DataType& dataType)
{
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    
    auto input1InstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input1InstanceInfoPtr);
    auto input2InstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, input2InstanceInfoPtr);
    
    uint64_t tensorNum1 = input1InstanceInfoPtr->GetInstanceNum();
    uint64_t tensorNum2 = input2InstanceInfoPtr->GetInstanceNum();
    
    if (tensorNum1 != tensorNum2) {
        OP_LOGE(context, "TensorList数量不一�? %lu vs %lu", tensorNum1, tensorNum2);
        return ge::GRAPH_FAILED;
    }
    
    tensorNum = tensorNum1;
    totalAllElements = 0;
    
    for (uint64_t i = 0; i < tensorNum; i++) {
        auto inputShape = context->GetDynamicInputShape(INPUT_IDX_0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
        uint64_t tensorElements = inputShape->GetStorageShape().GetShapeSize();
        totalAllElements += tensorElements;
    }
    
    if (tensorNum > 0) {
        auto inputDesc = context->GetDynamicInputDesc(INPUT_IDX_0, 0);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
        dataType = inputDesc->GetDataType();
        
        const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32};
        if (supportedDtype.count(dataType) == 0) {
            OP_LOGE(context, "invalid dtype: %d", static_cast<int>(dataType));
            return ge::GRAPH_FAILED;
        }
    }
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachAddListTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    
    uint64_t tensorNum;
    uint64_t totalAllElements;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, tensorNum, totalAllElements, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    
    ForeachAddListTilingData* tiling = context->GetTilingData<ForeachAddListTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ForeachAddListTilingData), 0, sizeof(ForeachAddListTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);
    
    tiling->tensorNum = tensorNum;
    tiling->totalAllElements = totalAllElements;
    
    uint32_t needCoreNum = 1;
    if (totalAllElements >= 1024) {
        needCoreNum = static_cast<uint32_t>(std::min(totalAllElements / 1024, static_cast<uint64_t>(coreNum)));
    }
    context->SetBlockDim(needCoreNum);
    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));
    
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ADD_LIST_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ADD_LIST_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_INT32) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ADD_LIST_TPL_SCH_MODE_2);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForForeachAddList([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachAddList).Tiling(ForeachAddListTilingFunc).TilingParse<ForeachAddListCompileInfo>(TilingParseForForeachAddList);

} // namespace optiling
