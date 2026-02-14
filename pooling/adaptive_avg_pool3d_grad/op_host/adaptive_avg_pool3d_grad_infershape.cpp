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
 * \file adaptive_avg_pool3d_grad_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
using namespace ge;

namespace {
constexpr size_t Y_GRAD_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t X_GRAD_INDEX = 0;
constexpr size_t X_DIMS = 5;
constexpr size_t INDEX_DATAFORMAT = 0;
constexpr size_t NCDHW_DIM_NUM = 5;
constexpr size_t CDHW_DIM_NUM = 4;

} // namespace

namespace ops {
static ge::graphStatus InferShape4AdaptiveAvgPool3dGrad(gert::InferShapeContext* context)
{
    // input 1, y_grad shape
    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: enter infershape");
    const gert::Shape* gradShape = context->GetInputShape(Y_GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    // input 2, x shape
    const gert::Shape* xShape = context->GetInputShape(X_INDEX);  // 1
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape); 

    // output shape
    gert::Shape* xGradShape = context->GetOutputShape(X_GRAD_INDEX);  // 1
    OP_CHECK_NULL_WITH_CONTEXT(context, xGradShape);

    // attributes ptr
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // check dataFormat
    const char* dataFormat = attrs->GetAttrPointer<char>(INDEX_DATAFORMAT);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataFormat);
    std::string dataFormatStr = dataFormat;
    OP_CHECK_IF(!(dataFormatStr == "NCDHW" || dataFormatStr == "NDHWC"),
            OP_LOGE(context->GetNodeName(), "ATTR dataFormat is %s ,expect [NDHWC] or [NCDHW].", dataFormatStr),
            return false);

    // get y_gard, x shapes
    size_t gradDimNum = gradShape->GetDimNum();
    size_t xDimNum = xShape->GetDimNum();

    // xDimNum should be 5 or 4
    OP_CHECK_IF(((xDimNum != NCDHW_DIM_NUM) || (gradDimNum != NCDHW_DIM_NUM)) &&
            ((xDimNum != CDHW_DIM_NUM) || (gradDimNum != CDHW_DIM_NUM)),
            OP_LOGE(context->GetNodeName(),
                    "Input dim num should equal = %lu or %lu, actual is xDim: %lu, gradDim: %lu",
                    NCDHW_DIM_NUM, CDHW_DIM_NUM, xDimNum, gradDimNum),
            return false);

    xGradShape->SetDimNum(xDimNum);

    // Input NCDim should be equal
    uint32_t cPosIdx = (dataFormatStr == "NDHWC") ? xDimNum - 1 : xDimNum - 4;
    uint64_t xNDim = (xDimNum == CDHW_DIM_NUM) ? 1 : xShape->GetDim(0);
    uint64_t gradNDim = (gradDimNum == CDHW_DIM_NUM) ? 1 : gradShape->GetDim(0);
    std::cout << "data format is " << dataFormatStr << std::endl;
    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: xDimNum(%lu), cPosIdx(%lu), gradNDim(%lu), xNDim(%lu)", xDimNum, cPosIdx, gradNDim, xNDim);

    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: ygrad(%lu,%lu,%lu,%lu,%lu), x(%lu,%lu,%lu,%lu,%lu)",  
        gradShape->GetDim(0),gradShape->GetDim(1),gradShape->GetDim(2),gradShape->GetDim(3),gradShape->GetDim(4),
        xShape->GetDim(0),xShape->GetDim(1),xShape->GetDim(2),xShape->GetDim(3),xShape->GetDim(4));
    uint64_t xCDim = xShape->GetDim(cPosIdx);
    uint64_t gradCDim = gradShape->GetDim(cPosIdx);
    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "NC: grad(%lu,%lu), x(%lu,%lu)", gradNDim, gradCDim, xNDim, xCDim);
    OP_CHECK_IF((xNDim != gradNDim) || (xCDim != gradCDim),
                OP_LOGE(context->GetNodeName(), "Input N,C dim check invalid, grad(%lu,%lu), x(%lu,%lu), not equal.",
                        gradNDim, gradCDim, xNDim, xCDim),
                return false);

    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: entering IsUnknownRank");
        Ops::Base::SetUnknownRank(*xGradShape);
        return ge::GRAPH_SUCCESS;
    }

    for (size_t i = 0; i < xDimNum; ++i) {
        OP_CHECK_IF(xShape->GetDim(i) == 0,
                    OP_LOGE(context->GetNodeName(), "Input x shape cannot be 0."), return false);
        xGradShape->SetDim(i, xShape->GetDim(i));
    }
    OP_LOGI("InferShape4AdaptiveAvgPool3dGrad", "wyh-debug: about to success");
    return GRAPH_SUCCESS;
}

static graphStatus InferDtype4AdaptiveAvgPool3dGrad(gert::InferDataTypeContext* context)
{   
    auto gradDataType = context->GetInputDataType(Y_GRAD_INDEX);
    auto xDataType = context->GetInputDataType(X_INDEX);
    // 校验 grad dtype 和 x
    OP_CHECK_IF(
        xDataType != gradDataType,
        OP_LOGE(context->GetNodeName(), "Data type invalid, x data type not equal grad data type."),
        return GRAPH_FAILED);
    OP_CHECK_IF(
        (xDataType != ge::DT_FLOAT) && (xDataType != ge::DT_FLOAT16) && (xDataType != ge::DT_BF16),
        OP_LOGE(context->GetNodeName(), "Data type invalid, x data type not fp32/fp16/bf16."),
        return ge::GRAPH_FAILED);
    
    context->SetOutputDataType(X_GRAD_INDEX, xDataType);
    OP_LOGI("InferDtype4AdaptiveAvgPool3dGrad", "wyh-debug:  data type checked");
    
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdaptiveAvgPool3dGrad)
    .InferShape(InferShape4AdaptiveAvgPool3dGrad)
    .InferDataType(InferDtype4AdaptiveAvgPool3dGrad);
} // namespace ops