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
 * \file foreach_exp_tiling.cpp
 * \brief tiling implementation for foreach_exp (arch35 / Ascend950)
 */

#include <limits>
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/foreach_exp_tiling_data.h"
#include "../../op_kernel/arch35/foreach_exp_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t INPUT_IDX_0 = 0;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr int64_t MIN_PER_CORE = 1024;
constexpr int32_t MAX_TENSOR_NUM = 256;
constexpr size_t MAX_DIM_NUM = 8U;

struct ForeachExpCompileInfo {};

static bool IsSupportedInputDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16 || dtype == ge::DT_INT16 ||
           dtype == ge::DT_INT8 || dtype == ge::DT_UINT8;
}

// 整型输入(int16/int8/uint8)按 foreach_exp_def.cpp 索引配对提升 DT_FLOAT 输出，浮点输入输出同 dtype
static ge::DataType GetExpectedOutputDtype(ge::DataType inputDtype)
{
    if (inputDtype == ge::DT_INT16 || inputDtype == ge::DT_INT8 || inputDtype == ge::DT_UINT8) {
        return ge::DT_FLOAT;
    }
    return inputDtype;
}

static ge::graphStatus ValidateForeachExp(gert::TilingContext* context)
{
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto instanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, instanceInfoPtr);
    uint64_t tensorNum = instanceInfoPtr->GetInstanceNum();
    // 数量为 0 的空列表与 arch22 行为对齐：校验直接通过，由 TilingFunc 走空跑路径
    OP_CHECK_IF(tensorNum > MAX_TENSOR_NUM,
                OP_LOGE(context, "x tensor-list size must not exceed %u, but got %lu", MAX_TENSOR_NUM, tensorNum),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetComputeNodeOutputNum() != tensorNum,
                OP_LOGE(context, "input and output tensor lists must have the same size, but got x=%lu, y=%zu",
                        tensorNum, context->GetComputeNodeOutputNum()),
                return ge::GRAPH_FAILED);

    ge::DataType listDtype = ge::DT_UNDEFINED;
    int64_t totalElements = 0;
    for (uint64_t i = 0; i < tensorNum; i++) {
        auto inputDesc = context->GetDynamicInputDesc(INPUT_IDX_0, i);
        auto inputShape = context->GetDynamicInputShape(INPUT_IDX_0, i);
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
        ge::DataType expectedOutputDtype = GetExpectedOutputDtype(listDtype);
        OP_CHECK_IF(outputDesc->GetDataType() != expectedOutputDtype,
                    OP_LOGE(context, "y[%lu] dtype must be %s when x dtype is %s, but got %s", i,
                            ge::TypeUtils::DataTypeToSerialString(expectedOutputDtype).c_str(),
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

static ge::graphStatus ForeachExpTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachExp(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto idxInstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxInstanceInfoPtr);
    uint64_t tensorNum = idxInstanceInfoPtr->GetInstanceNum();

    // 空列表无实例 0 可读，dtype 留空由 tilingKey 分支按空跑处理
    ge::DataType dataType = ge::DT_UNDEFINED;
    if (tensorNum > 0) {
        auto inputDesc = context->GetDynamicInputDesc(INPUT_IDX_0, 0);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
        dataType = inputDesc->GetDataType();
    }

    ForeachExpTilingData* tiling = context->GetTilingData<ForeachExpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ForeachExpTilingData), 0, sizeof(ForeachExpTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->tensorCount = static_cast<int32_t>(tensorNum);
    int64_t totalElements = 0;

    for (uint64_t i = 0; i < tensorNum; i++) {
        auto shapePtr = context->GetDynamicInputShape(INPUT_IDX_0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
        auto storageShape = shapePtr->GetStorageShape();
        int64_t numel = storageShape.GetShapeSize();
        tiling->tensorElements[i] = numel;
        totalElements += numel;
    }
    tiling->totalElements = totalElements;

    if (totalElements == 0) {
        tiling->needCoreNum = 1;
        context->SetBlockDim(1);
    } else {
        int64_t needCoreNum = std::min(coreNum, Ops::Base::CeilDiv(totalElements, MIN_PER_CORE));
        tiling->needCoreNum = static_cast<int32_t>(needCoreNum);
        context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));

    uint64_t tilingKey = 0;
    if (tensorNum == 0) {
        // 空列表与 arch22 行为对齐：直接成功不执行计算，kernel 按 0 张量空跑
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_FLOAT);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_FLOAT);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_FLOAT16);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_BF16);
    } else if (dataType == ge::DT_INT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_INT16);
    } else if (dataType == ge::DT_INT8) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_INT8);
    } else if (dataType == ge::DT_UINT8) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_UINT8);
    } else {
        OP_LOGE(context, "unsupported dtype for foreach_exp");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForForeachExp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachExp).Tiling(ForeachExpTilingFunc).TilingParse<ForeachExpCompileInfo>(TilingParseForForeachExp);

} // namespace optiling
