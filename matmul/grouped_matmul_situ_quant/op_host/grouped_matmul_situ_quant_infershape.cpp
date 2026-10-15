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
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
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
constexpr int64_t MX_QUANT_GROUP_PAIR = 64;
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
    OP_CHECK_IF(context == nullptr, OP_LOGE(OP_NAME, "InferShapeContext is null!"), return ge::GRAPH_FAILED);
    const char* opName = GetValidOpName(context);

    const gert::Tensor* xTensor = context->GetInputTensor(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xTensor);
    const gert::Tensor* wTensor = context->GetInputTensor(WEIGHT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, wTensor);
    const gert::Shape& xShape = xTensor->GetOriginShape();
    const gert::Shape& wShape = wTensor->GetOriginShape();

    // Unknown rank support.
    if (xShape.GetDimNum() == 0 || wShape.GetDimNum() == 0 ||
        xShape.GetDimNum() == static_cast<size_t>(UNKNOWN_DIM_NUM) ||
        wShape.GetDimNum() == static_cast<size_t>(UNKNOWN_DIM_NUM)) {
        auto* yShape = context->GetOutputShape(Y_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
        auto* yScaleShape = context->GetOutputShape(Y_SCALE_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, yScaleShape);
        yShape->SetDimNum(1);
        yShape->SetDim(0, UNKNOWN_DIM);
        yScaleShape->SetDimNum(3);
        yScaleShape->SetDim(0, UNKNOWN_DIM);
        yScaleShape->SetDim(1, UNKNOWN_DIM);
        yScaleShape->SetDim(2, 2);
        return ge::GRAPH_SUCCESS;
    }

    int64_t n = 0;
    int64_t wK = 0;
    if (wShape.GetDimNum() == GMSQ_WEIGHT_RANK) {
        wK = wShape.GetDim(1);
        n = wShape.GetDim(2);
    } else if (wShape.GetDimNum() == 5UL) {
        // MX component storage: (E, K/32, N/16, 16, 32).
        wK = wShape.GetDim(1) * 32L;
        n = wShape.GetDim(2) * 16L;
    } else {
        OP_LOGE(opName, "weight rank must be 3 or 5, got %zu.", wShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    int64_t totalM = 0;
    int64_t k = 0;
    if (xShape.GetDimNum() == GMSQ_MIN_X_RANK) {
        totalM = xShape.GetDim(0);
        k = xShape.GetDim(1);
    } else if (xShape.GetDimNum() == 1UL) {
        k = wK;
        totalM = (k > 0) ? (xShape.GetShapeSize() / k) : 0;
    } else {
        OP_LOGE(opName, "x rank must be 2 (totalM, K) or 1 (collapsed storage), got %zu.", 
                xShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(k != wK,
                OP_LOGE(opName, "x dim1 (K=%lld) must equal weight dim1 (K=%lld).", static_cast<long long>(k),
                        static_cast<long long>(wK)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(n % 2 != 0,
                OP_LOGE(opName, "weight N (%lld) must be even for the Situ gate/up split.",
                        static_cast<long long>(n)),
                return ge::GRAPH_FAILED);

    // Same contract as standalone SituMxQuant:
    // y=(totalM,H), y_scale=(totalM,ceil(H/64),2), H=N/2.
    auto* yShape = context->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    yShape->SetDimNum(GMSQ_MIN_X_RANK);
    yShape->SetDim(0, totalM);
    yShape->SetDim(1, n / 2);

    auto* yScaleShape = context->GetOutputShape(Y_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yScaleShape);
    const int64_t outputWidth = n / 2;
    yScaleShape->SetDimNum(3);
    yScaleShape->SetDim(0, totalM);
    yScaleShape->SetDim(1, (outputWidth + MX_QUANT_GROUP_PAIR - 1) / MX_QUANT_GROUP_PAIR);
    yScaleShape->SetDim(2, 2);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4GroupedMatmulSituQuant(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(OP_NAME, "InferDataTypeContext is null!"), return ge::GRAPH_FAILED);
    const char* nodeName = context->GetNodeName();
    const char* opName = (nodeName != nullptr && nodeName[0] != '\0') ? nodeName : OP_NAME;
    context->SetOutputDataType(Y_INDEX, ge::DT_FLOAT8_E4M3FN);
    context->SetOutputDataType(Y_SCALE_INDEX, ge::DT_FLOAT8_E8M0);
    OP_LOGD(opName, "End InferDataType4GroupedMatmulSituQuant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GroupedMatmulSituQuant)
    .InferShape(InferShape4GroupedMatmulSituQuant)
    .InferDataType(InferDataType4GroupedMatmulSituQuant);
} // namespace ops
