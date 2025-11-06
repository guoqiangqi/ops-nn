/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "experimental/activation/sigmoid_grad/op_kernel/sigmoid_grad_tiling_data.h"
#include "experimental/activation/sigmoid_grad/op_kernel/sigmoid_grad_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_DIM = 8;
const int64_t TILE_NUM = 8;
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
constexpr uint32_t INDEXZERO = 0;
constexpr uint32_t INDEXONE = 1;

struct SigmoidGradCompileInfo {
};

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取属性，shape信息
ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    // 获取输入shape信息
    auto gradOutput = context->GetInputShape(INDEXZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOutput);
    // 如果输入shape 是标量 转换为{1}，否则保持原 shape 不变
    auto gradOutputShape = Ops::NN::OpTiling::EnsureNotScalar(gradOutput->GetStorageShape());
    
    auto output = context->GetInputShape(INDEXONE);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    auto outputShape = Ops::NN::OpTiling::EnsureNotScalar(output->GetStorageShape());
    
    auto gradInput = context->GetOutputShape(INDEXZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradInput);
    auto gradInputShape = Ops::NN::OpTiling::EnsureNotScalar(gradInput->GetStorageShape());

    // 计算总元素数
    totalIdx = gradOutputShape.GetShapeSize();
    
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(INDEXZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
// {
//     size_t* currentWorkspace = context->GetWorkspaceSizes(1);
//     OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
//     currentWorkspace[0] = WS_SYS_SIZE;
//     return ge::GRAPH_SUCCESS;
// }

// tiling 分发入口
static ge::graphStatus SigmoidGradTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    
    // 2、获取shape、属性信息
    int64_t totalIdx;
    ge::DataType dataType;

    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), 
        return ge::GRAPH_FAILED);
    
    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    SigmoidGradTilingData* tiling = context->GetTilingData<SigmoidGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SigmoidGradTilingData), 0, sizeof(SigmoidGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), 
        return ge::GRAPH_FAILED);
    tiling->totalLength = totalIdx;
    tiling->tileNum = TILE_NUM;

    context->SetBlockDim(BLOCK_DIM);
    uint64_t tilingKey = 0;
    
    // 区分dtype走不同的tiling key分支
    // FP16/BF16需要在kernel中转换为FP32计算
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SIGMOID_GRAD_TPL_SCH_MODE_FP16);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SIGMOID_GRAD_TPL_SCH_MODE_FP32);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SIGMOID_GRAD_TPL_SCH_MODE_BF16);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSigmoidGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(SigmoidGrad).Tiling(SigmoidGradTilingFunc).TilingParse<SigmoidGradCompileInfo>(TilingParseForSigmoidGrad);

} // namespace optiling
