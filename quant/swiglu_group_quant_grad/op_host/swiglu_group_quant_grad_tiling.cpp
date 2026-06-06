/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_quant_grad_tiling.cpp
 * \brief SwiGLU Group Dynamic Quant Backward tiling implementation
 */

#include "register/op_def_registry.h"
#include "swiglu_group_quant_grad_tiling_utils.h"

namespace optiling {

constexpr uint32_t BATCH_MODE = 1;

static ge::graphStatus Tiling4SwigluGroupQuantGrad(gert::TilingContext *context)
{
    OP_LOGD(context, "Tiling4SwigluGroupQuantGrad start.");
    context->SetScheduleMode(BATCH_MODE);
    
    SwigluGroupQuantGradCompileInfo compileInfo;
    SwigluGroupQuantGradTilingParam tilingParam;
    SwigluGroupQuantGradTilingData tilingData;
    OP_LOGD(context, "1.");
    if (GetCompileInfo(context, compileInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "2.");
    if (CheckOpParams(context, compileInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "3.");
    auto gradYShape = context->GetInputShape(INPUT_GRAD_Y_INDEX);
    auto xShape = context->GetInputShape(INPUT_X_INDEX);
    OP_LOGD(context, "3-1.");
    uint32_t totalTokens = GetTotalTokens(gradYShape, context);
    uint32_t dimH = static_cast<uint32_t>(gradYShape->GetStorageShape().GetDim(gradYShape->GetStorageShape().GetDimNum() - 1));
    uint32_t dim2H = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(xShape->GetStorageShape().GetDimNum() - 1));
    OP_LOGD(context, "3-2.");
    uint32_t truncValue = GetTruncValue(context, totalTokens);
    
    tilingData.set_coreNumAll(compileInfo.totalCore);
    tilingData.set_ubSize(compileInfo.ubSize);
    tilingData.set_totalTokens(totalTokens);
    tilingData.set_dim2H(dim2H);
    tilingData.set_dimH(dimH);
    tilingData.set_hasWeight(compileInfo.hasWeight);
    tilingData.set_hasYOrigin(compileInfo.hasYOrigin);
    tilingData.set_hasGroupIndex(compileInfo.hasGroupIndex);
    tilingData.set_hasClampLimit(compileInfo.clampLimit != 0.0f ? 1 : 0);
    tilingData.set_clampLimit(compileInfo.clampLimit);
    tilingData.set_truncValue(truncValue);
    OP_LOGD(context, "4.");
    auto groupIndexShape = context->GetOptionalInputShape(INPUT_GROUP_INDEX_INDEX);
    if (groupIndexShape != nullptr) {
        uint32_t groupNum = static_cast<uint32_t>(groupIndexShape->GetStorageShape().GetDim(0));
        tilingData.set_groupNum(groupNum);
    } else {
        tilingData.set_groupNum(0);
    }
    OP_LOGD(context, "5.");
    CalculateTilingParams(context, compileInfo, tilingParam, tilingData);
    OP_LOGD(context, "6.");
    // SetTilingData(tilingParam, tilingData);
    OP_LOGD(context, "7.");
    if (SetTilingDataToContext(context, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "8.");
    
    context->SetBlockDim(tilingData.get_usedCoreNum());
    
    size_t *workspaces = context->GetWorkspaceSizes(1);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    workspaces[0] = sysWorkspaceSize + tilingData.get_usedCoreNum() * BLOCK_SIZE;
    
    OP_LOGD(context, "Tiling4SwigluGroupQuantGrad end. usedCoreNum=%u, totalTokens=%u, truncValue=%u, tileH=%u, tileTokens=%u",
        tilingData.get_usedCoreNum(), totalTokens, truncValue, tilingData.get_tileH(), tilingData.get_tileTokens());
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4SwigluGroupQuantGrad(gert::TilingParseContext *context)
{
    OP_LOGD(context, "TilingPrepare4SwigluGroupQuantGrad start and end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SwigluGroupQuantGrad)
    .Tiling(Tiling4SwigluGroupQuantGrad)
    .TilingParse<CoreCompileInfo>(TilingPrepare4SwigluGroupQuantGrad);

} // namespace optiling