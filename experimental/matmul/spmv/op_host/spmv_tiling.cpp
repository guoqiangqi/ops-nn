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
 * \file spmv_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "spmv/op_kernel/spmv_tiling_data.h"
#include "spmv/op_kernel/spmv_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t DIMS_LIMIT = 1;

constexpr uint32_t INDEXZERO = 0;
constexpr uint32_t INDEXONE = 1;
constexpr uint32_t INDEXTWO = 2;
constexpr uint32_t INDEXTHREE = 3;
constexpr int64_t BUFFER_NUM = 1;
constexpr int64_t TYPE_SIZE = 4;
static const gert::Shape g_vec_1_shape = {1};

struct SpmvCompileInfo {};

inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

// 获取平台信息如coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t& coreNum)
{
    // 获取coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取属性，shape信息
ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, int64_t& totalRowsNum, int64_t& totalColsNum, ge::DataType& dataType)
{
    // 获取输入shape信息
    auto inputRowPtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputRowPtr);
    // 如果输入shape 是标量 转换为{1}，否则保持原 shape 不变
    auto inputShapeRowPtr = EnsureNotScalar(inputRowPtr->GetStorageShape());
    auto inputColIdx = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputColIdx);
    auto inputShapeColIdx = EnsureNotScalar(inputColIdx->GetStorageShape());
    auto inputVals = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputVals);
    auto inputShapeVals = EnsureNotScalar(inputVals->GetStorageShape());
    auto inputX = context->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    // shape校验
    OP_CHECK_IF(
        inputShapeRowPtr.GetDimNum() != DIMS_LIMIT || inputShapeColIdx.GetDimNum() != DIMS_LIMIT ||
            inputShapeVals.GetDimNum() != DIMS_LIMIT || inputShapeX.GetDimNum() != DIMS_LIMIT ||
            outShapeY.GetDimNum() != DIMS_LIMIT,
        OP_LOGE(
            context,
            "SpMV: inputRowPtr, inputColIdx, inputeVals, inputX, outputY shape dim = %zu, %zu, %zu, %zu, %zu, should "
            "be equal 1",
            inputShapeRowPtr.GetDimNum(), inputShapeColIdx.GetDimNum(), inputShapeVals.GetDimNum(),
            inputShapeX.GetDimNum(), outShapeY.GetDimNum()),
        return ge::GRAPH_FAILED);

    // 获取shape dim值
    totalRowsNum = inputShapeRowPtr.GetShapeSize() - 1;
    totalColsNum = inputShapeX.GetShapeSize();
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_INT32};
    auto inputDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus SpmvTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    // 2、获取shape、属性信息
    int64_t totalRowsNum;
    int64_t totalColsNum;
    ge::DataType dataType;

    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalRowsNum, totalColsNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);
    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    SpmvTilingData* tiling = context->GetTilingData<SpmvTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SpmvTilingData), 0, sizeof(SpmvTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    // 优先做核切分，尽量用更多的核并行计算
    tiling->totalRowsNum = totalRowsNum;
    tiling->totalColsNum = totalColsNum;
    int64_t usedCoreNum = totalRowsNum < coreNum ? totalRowsNum : coreNum;

    context->SetBlockDim(usedCoreNum);
    uint64_t tilingKey = 0;
    // 区分dtype走不同得tiling key分支.
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_INT32) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSpmv([[maybe_unused]] gert::TilingParseContext* context)
{}

// tiling注册入口.
IMPL_OP_OPTILING(Spmv).Tiling(SpmvTilingFunc).TilingParse<SpmvCompileInfo>(TilingParseForSpmv);
} // namespace optiling
