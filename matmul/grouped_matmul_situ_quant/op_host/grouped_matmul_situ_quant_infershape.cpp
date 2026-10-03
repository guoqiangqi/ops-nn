/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant_infershape.cpp
 * \brief InferShape and InferDataType for GroupedMatmulSituQuant.
 */
#include <string>

#include "log/log.h"
#include "runtime/infer_datatype_context.h"

namespace {
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t WEIGHT_INDEX = 1;
constexpr uint32_t DEQ_SCALE_INDEX = 2;
constexpr uint32_t PER_TOKEN_SCALE_INDEX = 3;
constexpr uint32_t GROUP_LIST_INDEX = 4;

constexpr uint32_t Y_INDEX = 0;
constexpr uint32_t Y_SCALE_INDEX = 1;

constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t UNKNOWN_DIM_NUM = -2;
constexpr size_t GMSQ_MIN_X_RANK = 2;
constexpr size_t GMSQ_WEIGHT_RANK = 3;
constexpr const char* OP_NAME = "GroupedMatmulSituQuant";

const char* GetValidOpName(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return OP_NAME;
    }
    const char* nodeName = context->GetNodeName();
    if (nodeName != nullptr && nodeName[0] != '\0') {
        return nodeName;
    }
    return OP_NAME;
}
} // namespace

static ge::graphStatus InferShape4GroupedMatmulSituQuant(gert::InferShapeContext* context)
{
    const char* opName = GetValidOpName(context);
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, opName, "InferShapeContext is null!");

    const gert::StorageShape* xShape = context->GetInputShape(X_INDEX);
    const gert::StorageShape* wShape = context->GetInputShape(WEIGHT_INDEX);
    OP_LOGE_IF(xShape == nullptr || wShape == nullptr, ge::GRAPH_FAILED, opName, "Get input shape failed.");
    const ge::Shape& xOrigShape = xShape->GetOriginShape();
    const ge::Shape& wOrigShape = wShape->GetOriginShape();

    // Unknown rank support.
    if (xOrigShape.GetDimNum() == 0 || wOrigShape.GetDimNum() == 0 ||
        xOrigShape.GetDimNum() == static_cast<size_t>(UNKNOWN_DIM_NUM) ||
        wOrigShape.GetDimNum() == static_cast<size_t>(UNKNOWN_DIM_NUM)) {
        auto* yShape = context->GetOutputShape(Y_INDEX);
        auto* yScaleShape = context->GetOutputShape(Y_SCALE_INDEX);
        yShape->SetDimNum(1);
        yShape->SetDim(0, UNKNOWN_DIM);
        yScaleShape->SetDimNum(1);
        yScaleShape->SetDim(0, UNKNOWN_DIM);
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGE_IF(xOrigShape.GetDimNum() != GMSQ_MIN_X_RANK, ge::GRAPH_FAILED, opName,
               "x rank must be 2 (totalM, K), got %zu.", xOrigShape.GetDimNum());
    OP_LOGE_IF(wOrigShape.GetDimNum() != GMSQ_WEIGHT_RANK, ge::GRAPH_FAILED, opName,
               "weight rank must be 3 (E, K, N), got %zu.", wOrigShape.GetDimNum());

    const int64_t totalM = xOrigShape.GetDim(0);
    const int64_t k = xOrigShape.GetDim(1);
    const int64_t wK = wOrigShape.GetDim(1);
    const int64_t n = wOrigShape.GetDim(2);
    OP_LOGE_IF(k != wK, ge::GRAPH_FAILED, opName,
               "x dim1 (K=%lld) must equal weight dim1 (K=%lld).", static_cast<long long>(k),
               static_cast<long long>(wK));
    OP_LOGE_IF(n % 2 != 0, ge::GRAPH_FAILED, opName,
               "weight N (%lld) must be even for the Situ gate/up split.", static_cast<long long>(n));

    auto* yShape = context->GetOutputShape(Y_INDEX);
    yShape->SetDimNum(GMSQ_MIN_X_RANK);
    yShape->SetDim(0, totalM);
    yShape->SetDim(1, n / 2);

    auto* yScaleShape = context->GetOutputShape(Y_SCALE_INDEX);
    yScaleShape->SetDimNum(1);
    yScaleShape->SetDim(0, totalM);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4GroupedMatmulSituQuant(gert::InferDataTypeContext* context)
{
    const char* opName = OP_NAME;
    if (context == nullptr) {
        opName = context->GetNodeName() != nullptr ? context->GetNodeName() : OP_NAME;
    }
    OP_LOGE_IF(context == nullptr, ge::GRAPH_FAILED, OP_NAME, "InferDataTypeContext is null!");
    context->SetOutputDataType(Y_INDEX, ge::DT_INT8);
    context->SetOutputDataType(Y_SCALE_INDEX, ge::DT_FLOAT);
    OP_LOGD(opName, "End InferDataType4GroupedMatmulSituQuant");
    return ge::GRAPH_SUCCESS;
}

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(GroupedMatmulSituQuant)
    .InferShape(InferShape4GroupedMatmulSituQuant)
    .InferDataType(InferDataType4GroupedMatmulSituQuant);
}
