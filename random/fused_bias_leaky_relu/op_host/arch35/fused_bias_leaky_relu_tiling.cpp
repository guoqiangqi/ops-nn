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
 * \file fused_bias_leaky_relu_tiling.cpp
 * \brief fused_bias_leaky_relu tiling implementation
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/fused_bias_leaky_relu_tiling_data.h"
#include "../../op_kernel/arch35/fused_bias_leaky_relu_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;  // 128KB for SIMT
constexpr uint64_t MIN_PER_CORE_ELEMENTS = 1024;
constexpr uint64_t MAX_PER_CORE_ELEMENTS = 65536;
constexpr uint32_t ALIGN_SIZE = 32;  // warp大小

struct FusedBiasLeakyReluCompileInfo {};

// 获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum) {
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取输入shape和属性信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, 
                                         int64_t& totalElements, 
                                         ge::DataType& dataType,
                                         float& scale,
                                         float& negativeSlope) {
    // 获取输入x的shape
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    
    // 获取输入bias的shape（应该与x相同）
    auto inputBias = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputBias);
    auto inputShapeBias = EnsureNotScalar(inputBias->GetStorageShape());
    
    // 校验两个输入shape是否一致
    OP_CHECK_IF(inputShapeX.GetShapeSize() != inputShapeBias.GetShapeSize(),
                OP_LOGE(context, "Input x and bias shape size mismatch: %ld vs %ld",
                        inputShapeX.GetShapeSize(), inputShapeBias.GetShapeSize()),
                return ge::GRAPH_FAILED);
    
    totalElements = inputShapeX.GetShapeSize();
    
    // 获取数据类型
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype: %d", static_cast<int>(dataType));
        return ge::GRAPH_FAILED;
    }
    
    // 获取属性值
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    
    // scale属性（索引0）
    const float* scalePtr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, scalePtr);
    scale = *scalePtr;
    
    // negative_slope属性（索引1）
    const float* negativeSlopePtr = attrs->GetAttrPointer<float>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, negativeSlopePtr);
    negativeSlope = *negativeSlopePtr;
    
    return ge::GRAPH_SUCCESS;
}

// 设置Workspace大小
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context) {
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// Tiling分发入口
static ge::graphStatus FusedBiasLeakyReluTilingFunc(gert::TilingContext* context) {
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);
    
    // 2. 获取shape和属性信息
    int64_t totalElements;
    ge::DataType dataType;
    float scale;
    float negativeSlope;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalElements, dataType, scale, negativeSlope) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"),
                return ge::GRAPH_FAILED);
    
    // 3. 设置Workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);
    
    // 4. 计算Tiling参数
    FusedBiasLeakyReluTilingData* tiling = context->GetTilingData<FusedBiasLeakyReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(FusedBiasLeakyReluTilingData), 0, sizeof(FusedBiasLeakyReluTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"),
                return ge::GRAPH_FAILED);
    
    // 设置属性值
    tiling->scale = scale;
    tiling->negativeSlope = negativeSlope;
    tiling->totalElements = static_cast<uint64_t>(totalElements);
    
    // 计算单核处理元素数
    uint64_t minPerCore = std::max(MIN_PER_CORE_ELEMENTS, 
                                   static_cast<uint64_t>((totalElements + coreNum - 1) / coreNum));
    tiling->perCoreElements = std::min(MAX_PER_CORE_ELEMENTS, minPerCore);
    
    // 对齐到32的倍数（warp大小）
    tiling->perCoreElements = ((tiling->perCoreElements + ALIGN_SIZE - 1) / ALIGN_SIZE) * ALIGN_SIZE;
    
    // 计算核数
    tiling->needCoreNum = static_cast<uint32_t>((totalElements + tiling->perCoreElements - 1) / tiling->perCoreElements);
    tiling->needCoreNum = std::min(tiling->needCoreNum, static_cast<uint32_t>(coreNum));
    
    // 计算尾核元素数
    if (tiling->needCoreNum > 1) {
        tiling->lastCoreElements = totalElements - tiling->perCoreElements * (tiling->needCoreNum - 1);
    } else {
        tiling->lastCoreElements = totalElements;
    }
    
    // 设置核数和LocalMemorySize
    context->SetBlockDim(tiling->needCoreNum);
    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));
    
    // 设置TilingKey
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_0);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FUSED_BIAS_LEAKY_RELU_TPL_SCH_MODE_1);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    
    return ge::GRAPH_SUCCESS;
}

// TilingParse回调函数
static ge::graphStatus TilingParseForFusedBiasLeakyRelu([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口（完整三段式）
IMPL_OP_OPTILING(FusedBiasLeakyRelu)
    .Tiling(FusedBiasLeakyReluTilingFunc)
    .TilingParse<FusedBiasLeakyReluCompileInfo>(TilingParseForFusedBiasLeakyRelu);

} // namespace optiling