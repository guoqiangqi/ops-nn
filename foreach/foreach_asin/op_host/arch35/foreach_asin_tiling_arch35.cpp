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
 * \file foreach_asin_tiling.cpp
 * \brief tiling implementation for foreach_asin
 */

#include <vector>
#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "foreach/foreach_asin/op_kernel/arch35/foreach_asin_tiling_data.h"
#include "foreach/foreach_asin/op_kernel/arch35/foreach_asin_tiling_key.h"

using namespace AscendC;

namespace optiling {

constexpr int64_t DCACHE_SIZE = 128 * 1024;
constexpr int64_t ASCENDC_TOOLS_WORKSPACE = 16777216; // 16M
constexpr int64_t MIN_PER_CORE_ELEMENTS = 1024;
constexpr int32_t ALIGN_SIZE = 32;
constexpr size_t MAX_DIM_NUM = 8U;

struct ForeachAsinCompileInfo {
    int64_t coreNum;
    int64_t ubSize;
};

static bool IsSupportedInputDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

static ge::graphStatus ValidateForeachAsin(gert::TilingContext* context)
{
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto instanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, instanceInfoPtr);
    uint64_t tensorNum = instanceInfoPtr->GetInstanceNum();
    OP_CHECK_IF(
        tensorNum > static_cast<uint64_t>(FOREACH_ASIN_MAX_TENSOR_NUM),
        OP_LOGE(context, "x tensor-list size must not exceed %d, but got %lu", FOREACH_ASIN_MAX_TENSOR_NUM, tensorNum),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetComputeNodeOutputNum() != tensorNum,
                OP_LOGE(context, "input and output tensor lists must have the same size, but got x=%lu, y=%zu",
                        tensorNum, context->GetComputeNodeOutputNum()),
                return ge::GRAPH_FAILED);

    ge::DataType listDtype = ge::DT_UNDEFINED;
    int64_t totalElements = 0;
    for (uint64_t i = 0; i < tensorNum; i++) {
        auto inputDesc = context->GetDynamicInputDesc(0, i);
        auto inputShape = context->GetDynamicInputShape(0, i);
        OP_CHECK_IF(inputDesc == nullptr || inputShape == nullptr,
                    OP_LOGE(context, "x[%lu] descriptor or shape is null", i), return ge::GRAPH_FAILED);

        ge::DataType inputDtype = inputDesc->GetDataType();
        OP_CHECK_IF(!IsSupportedInputDtype(inputDtype),
                    OP_LOGE(context, "x[%lu] has an unsupported dtype: %s", i,
                            ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str()),
                    return ge::GRAPH_FAILED);
        if (listDtype == ge::DT_UNDEFINED) {
            listDtype = inputDtype;
        } else {
            OP_CHECK_IF(inputDtype != listDtype,
                        OP_LOGE(context,
                                "all tensors in the x tensor list must have the same dtype, but x[%lu] is %s while "
                                "x[0] is %s",
                                i, ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(),
                                ge::TypeUtils::DataTypeToSerialString(listDtype).c_str()),
                        return ge::GRAPH_FAILED);
        }

        const gert::Shape& inputStorageShape = inputShape->GetStorageShape();
        OP_CHECK_IF(inputStorageShape.GetDimNum() > MAX_DIM_NUM,
                    OP_LOGE(context, "x[%lu] supports at most %zu dimensions, but got %zu", i, MAX_DIM_NUM,
                            inputStorageShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
        int64_t dataCount = inputStorageShape.GetShapeSize();
        OP_CHECK_IF(dataCount < 0 || totalElements > std::numeric_limits<int64_t>::max() - dataCount,
                    OP_LOGE(context, "invalid or overflowing element count in the x tensor list at x[%lu]", i),
                    return ge::GRAPH_FAILED);
        totalElements += dataCount;

        auto outputDesc = context->GetOutputDesc(i);
        auto outputShape = context->GetOutputShape(i);
        OP_CHECK_IF(outputDesc == nullptr || outputShape == nullptr,
                    OP_LOGE(context, "y[%lu] descriptor or shape is null", i), return ge::GRAPH_FAILED);
        OP_CHECK_IF(outputDesc->GetDataType() != listDtype,
                    OP_LOGE(context, "y[%lu] dtype must be %s, same as x, but got %s", i,
                            ge::TypeUtils::DataTypeToSerialString(listDtype).c_str(),
                            ge::TypeUtils::DataTypeToSerialString(outputDesc->GetDataType()).c_str()),
                    return ge::GRAPH_FAILED);
        const gert::Shape& outputStorageShape = outputShape->GetStorageShape();
        OP_CHECK_IF(outputStorageShape.GetDimNum() > MAX_DIM_NUM,
                    OP_LOGE(context, "y[%lu] supports at most %zu dimensions, but got %zu", i, MAX_DIM_NUM,
                            outputStorageShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(outputStorageShape.GetShapeSize() < dataCount,
                    OP_LOGE(context, "y[%lu] must contain at least as many elements as x[%lu]", i, i),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfoFallback(gert::TilingContext* context, int64_t& coreNum, int64_t& ubSize)
{
    auto compileInfo = reinterpret_cast<const ForeachAsinCompileInfo*>(context->GetCompileInfo());
    if (compileInfo != nullptr && compileInfo->coreNum > 0 && compileInfo->ubSize > 0) {
        coreNum = compileInfo->coreNum;
        ubSize = compileInfo->ubSize;
        return ge::GRAPH_SUCCESS;
    }
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        uint64_t ub = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
        ubSize = static_cast<int64_t>(ub);
        if (coreNum > 0 && ubSize > 0) {
            return ge::GRAPH_SUCCESS;
        }
    }
    return ge::GRAPH_FAILED;
}

/**
 * @brief Tiling 主函数：计算切分参数并设置 tiling data
 */
static ge::graphStatus ForeachAsinTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    int64_t maxCoreNum = 0;
    int64_t ubSize = 0;
    OP_CHECK_IF(GetPlatformInfoFallback(context, maxCoreNum, ubSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to get platform info"), return ge::GRAPH_FAILED);
    OP_CHECK_IF((ubSize <= DCACHE_SIZE), OP_LOGE(context, "ub size less than DCache Size"), return ge::GRAPH_FAILED);
    int64_t ubSizeActual = ubSize - DCACHE_SIZE;

    // 2. 校验输入输出约束（列表数量 [0,256]、dtype 白名单与一致性、维度 ≤8、输出配对，拒绝路径映射文档 561002）
    OP_CHECK_IF(ValidateForeachAsin(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateForeachAsin failed"),
                return ge::GRAPH_FAILED);

    // 3. 获取输入 tensor 列表信息
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto instanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, instanceInfoPtr);
    uint64_t tensorNum = instanceInfoPtr->GetInstanceNum();

    // 空列表与 arch22 公共路径行为对齐：tiling 成功返回、不执行计算（kernel 按 totalElements=0 空转）
    if (tensorNum == 0) {
        ForeachAsinTilingData* emptyTilingData = context->GetTilingData<ForeachAsinTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, emptyTilingData);
        emptyTilingData->tensorNum = 0;
        emptyTilingData->tensorCumulativeOffset[0] = 0;
        emptyTilingData->totalElements = 0;
        emptyTilingData->perCoreElements = MIN_PER_CORE_ELEMENTS;
        emptyTilingData->needCoreNum = 1;
        context->SetTilingKey(GET_TPL_TILING_KEY(FOREACH_ASIN_TPL_DTYPE_FP32));
        context->SetBlockDim(emptyTilingData->needCoreNum);
        auto emptyWorkspaces = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, emptyWorkspaces);
        emptyWorkspaces[0] = ASCENDC_TOOLS_WORKSPACE;
        OP_LOGI(context, "ForeachAsin tiling: empty tensor list, skip computation.");
        return ge::GRAPH_SUCCESS;
    }

    // 4. 初始化 tiling data
    ForeachAsinTilingData* tilingData = context->GetTilingData<ForeachAsinTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->tensorNum = static_cast<int32_t>(tensorNum);
    tilingData->tensorCumulativeOffset[0] = 0;
    tilingData->totalElements = 0;

    // 5. 计算每个 tensor 的元素数和累计偏移量
    for (int32_t i = 0; i < tilingData->tensorNum; i++) {
        auto tensorShapePtr = context->GetDynamicInputShape(0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, tensorShapePtr);
        auto tensorShape = tensorShapePtr->GetStorageShape();
        int64_t numel = tensorShape.GetShapeSize();
        tilingData->totalElements += numel;
        tilingData->tensorCumulativeOffset[i + 1] = tilingData->totalElements;
    }

    // 6. 计算核切分参数
    if (tilingData->totalElements == 0) {
        tilingData->perCoreElements = MIN_PER_CORE_ELEMENTS;
        tilingData->needCoreNum = 1;
    } else {
        tilingData->perCoreElements = std::max(MIN_PER_CORE_ELEMENTS,
                                               (tilingData->totalElements + maxCoreNum - 1) / maxCoreNum);
        // 对齐到 32
        tilingData->perCoreElements = ((tilingData->perCoreElements + ALIGN_SIZE - 1) / ALIGN_SIZE) * ALIGN_SIZE;
        tilingData->needCoreNum = static_cast<int32_t>((tilingData->totalElements + tilingData->perCoreElements - 1) /
                                                       tilingData->perCoreElements);
    }

    // 7. 根据数据类型确定 tiling key（步骤 2 已校验列表内 dtype 一致且在白名单内）
    auto inputDesc = context->GetDynamicInputDesc(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto dtype = inputDesc->GetDataType();

    uint64_t tilingKey = 0;
    if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ASIN_TPL_DTYPE_FP32);
    } else if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ASIN_TPL_DTYPE_FP16);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_ASIN_TPL_DTYPE_BF16);
    } else {
        OP_LOGE(context, "Unsupported dtype: %d", static_cast<int>(dtype));
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    // 8. 设置核数和 workspace
    context->SetBlockDim(tilingData->needCoreNum);
    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = ASCENDC_TOOLS_WORKSPACE;

    // 9. 设置本地内存大小
    auto res = context->SetLocalMemorySize(ubSizeActual);
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(context, "SetLocalMemorySize ubSize = %ld failed.", ubSizeActual),
                return ge::GRAPH_FAILED);

    // 10. 打印 tiling 信息
    OP_LOGI(context,
            "ForeachAsin tiling: tensorNum=%d, totalElements=%ld, "
            "perCoreElements=%ld, needCoreNum=%d, tilingKey=%lu",
            tilingData->tensorNum, tilingData->totalElements, tilingData->perCoreElements, tilingData->needCoreNum,
            tilingKey);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief TilingParse 回调：获取平台信息
 */
static ge::graphStatus TilingParseForForeachAsin(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingParseForForeachAsin entering.");
    auto compileInfo = context->GetCompiledInfo<ForeachAsinCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNum <= 0), OP_LOGE(context, "Failed to get core num."), return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((compileInfo->ubSize <= 0), OP_LOGE(context, "Failed to get ub size."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachAsin)
    .Tiling(ForeachAsinTilingFunc)
    .TilingParse<ForeachAsinCompileInfo>(TilingParseForForeachAsin);

} // namespace optiling
