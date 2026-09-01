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
 * \file sigmoid_cross_entropy_with_logits_grad_arch35_tiling.cpp
 * \brief
 */
#include "sigmoid_cross_entropy_with_logits_grad_arch35_tiling.h"
#include "register/op_def_registry.h"
#include "log/log.h"
#include "../../op_kernel/arch35/sigmoid_cross_entropy_with_logits_grad_tiling_data.h"
#include <algorithm>
#include <set>

using namespace ge;

namespace optiling {

static constexpr size_t IDX_PREDICT = 0;
static constexpr size_t IDX_TARGET = 1;
static constexpr size_t IDX_DOUT = 2;
static constexpr size_t WORKSPACE_NUM = 1;
static constexpr size_t MAX_DIM_NUM = 8;

struct SigmoidCrossEntropyGradInputInfo {
    gert::Shape predictShape;
    int64_t totalElements = 1;
    ge::DataType inputDtype = ge::DT_UNDEFINED;
};

static bool IsSigmoidCrossEntropyGradSupportedDtype(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
        case ge::DT_FLOAT:
        case ge::DT_BF16:
            return true;
        default:
            return false;
    }
}

static int64_t CalcShapeElements(const gert::Shape& shape)
{
    int64_t totalElements = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalElements *= shape.GetDim(i);
    }
    return totalElements;
}

static ge::graphStatus ReadPredictInfo(gert::TilingContext* context, SigmoidCrossEntropyGradInputInfo& info)
{
    auto nodeName = context->GetNodeName();
    auto predictShapePtr = context->GetInputShape(IDX_PREDICT);
    if (predictShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    info.predictShape = predictShapePtr->GetStorageShape();

    OP_CHECK_IF(info.predictShape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "predict dim num must be <= 8, got %zu", info.predictShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    info.totalElements = CalcShapeElements(info.predictShape);

    auto predictDesc = context->GetInputDesc(IDX_PREDICT);
    if (predictDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    info.inputDtype = predictDesc->GetDataType();
    OP_CHECK_IF(!IsSigmoidCrossEntropyGradSupportedDtype(info.inputDtype),
                OP_LOGE(nodeName, "predict only support FP16/FP32/BF16, got %d", static_cast<int32_t>(info.inputDtype)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckInputDtype(gert::TilingContext* context, size_t inputIdx, const char* inputName,
                                       ge::DataType expectDtype)
{
    auto nodeName = context->GetNodeName();
    auto desc = context->GetInputDesc(inputIdx);
    if (desc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType dtype = desc->GetDataType();
    OP_CHECK_IF(!IsSigmoidCrossEntropyGradSupportedDtype(dtype),
                OP_LOGE(nodeName, "%s only support FP16/FP32/BF16, got %d", inputName, static_cast<int32_t>(dtype)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(expectDtype != dtype,
                OP_LOGE(nodeName, "predict and %s dtype must be the same, predict=%d, %s=%d", inputName,
                        static_cast<int32_t>(expectDtype), inputName, static_cast<int32_t>(dtype)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckShapeRank(gert::TilingContext* context, const gert::Shape& shape, const char* inputName)
{
    auto nodeName = context->GetNodeName();
    OP_CHECK_IF(shape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "%s dim num must be <= 8, got %zu", inputName, shape.GetDimNum()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTargetAndDoutInfo(gert::TilingContext* context,
                                              const SigmoidCrossEntropyGradInputInfo& info)
{
    auto nodeName = context->GetNodeName();
    OP_CHECK_IF(CheckInputDtype(context, IDX_TARGET, "target", info.inputDtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(nodeName, "Check target dtype failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckInputDtype(context, IDX_DOUT, "dout", info.inputDtype) != ge::GRAPH_SUCCESS,
                OP_LOGE(nodeName, "Check dout dtype failed"), return ge::GRAPH_FAILED);
    auto targetShapePtr = context->GetInputShape(IDX_TARGET);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShapePtr);
    auto targetShape = targetShapePtr->GetStorageShape();
    OP_CHECK_IF(CheckShapeRank(context, targetShape, "target") != ge::GRAPH_SUCCESS,
                OP_LOGE(nodeName, "Check target shape rank failed"), return ge::GRAPH_FAILED);

    auto doutShapePtr = context->GetInputShape(IDX_DOUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, doutShapePtr);
    auto doutShape = doutShapePtr->GetStorageShape();
    OP_CHECK_IF(CheckShapeRank(context, doutShape, "dout") != ge::GRAPH_SUCCESS,
                OP_LOGE(nodeName, "Check dout shape rank failed"), return ge::GRAPH_FAILED);

    bool targetShapeEqual = (info.predictShape.GetDimNum() == targetShape.GetDimNum());
    for (size_t i = 0; i < info.predictShape.GetDimNum() && targetShapeEqual; ++i) {
        if (info.predictShape.GetDim(i) != targetShape.GetDim(i)) {
            targetShapeEqual = false;
        }
    }
    OP_CHECK_IF(!targetShapeEqual, OP_LOGE(nodeName, "target shape must be equal to predict shape"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(info.predictShape.GetShapeSize() != doutShape.GetShapeSize(),
                OP_LOGE(nodeName, "predict and dout shape size must be equal"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetSigmoidCrossEntropyGradTiling(gert::TilingContext* context, int64_t totalElements)
{
    SigmoidCrossEntropyWithLogitsGradTilingData*
        tilingData = context->GetTilingData<SigmoidCrossEntropyWithLogitsGradTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData->totalLength = static_cast<uint64_t>(totalElements);
    tilingData->tileNum = static_cast<uint32_t>(
        std::min(static_cast<int64_t>(256), std::max(static_cast<int64_t>(1), totalElements)));

    size_t* ws = context->GetWorkspaceSizes(WORKSPACE_NUM);
    if (ws != nullptr) {
        ws[0] = 0;
    }
    context->SetBlockDim(1);
    OP_LOGI(context->GetNodeName(), "[TilingData] totalLength=%lu, tileNum=%u", tilingData->totalLength,
            tilingData->tileNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForSigmoidCrossEntropyWithLogitsGrad(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, "Begin the tiling process for Arch35 architecture");
    if (nodeName != nullptr) {
        OP_LOGI(nodeName, "Enter SigmoidCrossEntropyWithLogitsGradTilingFunc");
    }
    SigmoidCrossEntropyGradInputInfo inputInfo;
    OP_CHECK_IF(ReadPredictInfo(context, inputInfo) != ge::GRAPH_SUCCESS, OP_LOGE(nodeName, "ReadPredictInfo failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckTargetAndDoutInfo(context, inputInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE(nodeName, "CheckTargetAndDoutInfo failed"), return ge::GRAPH_FAILED);
    return SetSigmoidCrossEntropyGradTiling(context, inputInfo.totalElements);
}

static ge::graphStatus ParseForSigmoidCrossEntropyWithLogitsGrad(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsGrad)
    .Tiling(TilingForSigmoidCrossEntropyWithLogitsGrad)
    .TilingParse<SigmoidCrossEntropyWithLogitsGradCompileInfo>(ParseForSigmoidCrossEntropyWithLogitsGrad);

} // namespace optiling
