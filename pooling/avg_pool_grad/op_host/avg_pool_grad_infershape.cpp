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
 * \file avg_pool_grad_infershape.cpp
 * \brief
 */

#include <string>
#include "error_util.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;

namespace ops {

static constexpr size_t IDX_ORIGIN_INPUT = 0;
static constexpr size_t IDX_GRAD_INPUT = 1;
static constexpr size_t IDX_OUTPUT = 0;
static constexpr size_t CHW_DIMS = 3;
static constexpr size_t NCHW_DIMS = 4;
static constexpr size_t ATTR_LIST_SHAPE_SIZE = 4;
static constexpr size_t ATTR_KERNEL_POS = 0;
static constexpr size_t ATTR_STRIDE_POS = 1;
static constexpr size_t ATTR_PADDING_POS = 2;
static constexpr size_t ATTR_FORMAT_POS = 3;
static constexpr size_t ONE = 1;
static constexpr int64_t UNKNOWN_DIM_VALUE = -1LL;

inline bool IsConstTensor(const gert::Tensor* inputTensor)
{
    if (inputTensor != nullptr) {
        if (inputTensor->GetAddr() == nullptr) {
            return inputTensor->GetShapeSize() == 0;
        }
        return true;
    }
    return false;
}

inline ge::graphStatus SetAllUnknownDim(const int64_t rank, gert::Shape* output_shape)
{
    OP_CHECK_IF(output_shape == nullptr, OP_LOGD("SetAllUnknownDim", "the output_shape is nullptr, return unsuccess"),
                return ge::GRAPH_FAILED);
    output_shape->SetDimNum(rank);
    for (int64_t i = 0; i < rank; ++i) {
        output_shape->SetDim(i, UNKNOWN_DIM_VALUE);
    }
    OP_LOGD("SetAllUnknownDim", "set all dim = -1, output = %s", Ops::Base::ToString(*output_shape).c_str());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckKernelAndStrides(const gert::InferShapeContext* context, const std::string& dataFormatStr)
{
    auto attrs = context->GetAttrs();
    if (dataFormatStr != "NCHW" && dataFormatStr != "NHWC") {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "data_format", dataFormatStr.c_str(), "NCHW or NHWC");
        return ge::GRAPH_FAILED;
    }
    auto checkAttr = [&](size_t attrPos, const char* attrName) -> ge::graphStatus {
        auto attr = attrs->GetAttrPointer<gert::ContinuousVector>(attrPos);
        OP_CHECK_IF(attr == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                        Ops::Base::GetOpInfo(context).c_str(), attrName,
                        "required input, descriptor, attribute or attribute data is missing"),
                    return ge::GRAPH_FAILED);

        const size_t attrSize = attr->GetSize();
        if (attrSize != 1 && attrSize != 2 && attrSize != ATTR_LIST_SHAPE_SIZE) {
            OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), attrName, std::to_string(attrSize).c_str(),
                                         "1, 2, or 4");
            return GRAPH_FAILED;
        }
        const auto* data = static_cast<const int64_t*>(attr->GetData());
        size_t hDim = 0;
        size_t wDim = attrSize == 1 ? 0 : 1;
        if (attrSize == ATTR_LIST_SHAPE_SIZE) {
            if (dataFormatStr == "NCHW") {
                hDim = 2;
                wDim = 3;
            } else if (dataFormatStr == "NHWC") {
                hDim = 1;
                wDim = 2;
            }
            if ((dataFormatStr == "NCHW" || dataFormatStr == "NHWC") && data[0] != ONE) {
                const std::string dimName = std::string(attrName) + "[0]";
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), dimName.c_str(), std::to_string(data[0]).c_str(),
                                          "1");
                return GRAPH_FAILED;
            }
            if (dataFormatStr == "NCHW" && data[1] != ONE) {
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), (std::string(attrName) + "[1]").c_str(),
                                          std::to_string(data[1]).c_str(), "1");
                return GRAPH_FAILED;
            }
            if (dataFormatStr == "NHWC" && data[3] != ONE) {
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), (std::string(attrName) + "[3]").c_str(),
                                          std::to_string(data[3]).c_str(), "1");
                return GRAPH_FAILED;
            }
        }
        if (data[hDim] <= 0 || data[wDim] <= 0) {
            const std::string dims = std::string(attrName) + " spatial dimensions";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context->GetNodeName(), dims.c_str(),
                ("[" + std::to_string(data[hDim]) + ", " + std::to_string(data[wDim]) + "]").c_str(),
                "must be greater than 0");
            return GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    };

    if (checkAttr(ATTR_KERNEL_POS, "ksize") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (checkAttr(ATTR_STRIDE_POS, "strides") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape4AvgPoolGrad(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "runtime2.0 AvgPoolGrad infershape running");

    auto gradDesc = context->GetInputDesc(IDX_GRAD_INPUT);
    OP_CHECK_IF(
        gradDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context).c_str(), "input_grad",
                                                 "required input, descriptor, attribute or attribute data is missing"),
        return ge::GRAPH_FAILED);
    auto gradOriFormat = gradDesc->GetOriginFormat();
    if (gradOriFormat != FORMAT_ND && gradOriFormat != FORMAT_NCHW && gradOriFormat != FORMAT_NHWC) {
        OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "input_grad", Ops::Base::ToString(gradOriFormat).c_str(),
                                   "ND, NCHW or NHWC");
        return GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context).c_str(), "attributes",
                                                 "required input, descriptor, attribute or attribute data is missing"),
        return ge::GRAPH_FAILED);

    const char* dataFormatPtr = attrs->GetAttrPointer<char>(ATTR_FORMAT_POS);
    OP_LOGE_IF(dataFormatPtr == nullptr, GRAPH_FAILED, context->GetNodeName(), "Get dataFormat failed.");
    std::string dataFormatStr(dataFormatPtr);

    auto padding = attrs->GetAttrPointer<char>(ATTR_PADDING_POS);
    OP_CHECK_IF(
        padding == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context).c_str(), "padding",
                                                 "required input, descriptor, attribute or attribute data is missing"),
        return ge::GRAPH_FAILED);
    if (strcmp(padding, "SAME") != 0 && strcmp(padding, "VALID") != 0) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "padding", padding, "SAME or VALID");
        return GRAPH_FAILED;
    }

    ge::graphStatus checkStatus = CheckKernelAndStrides(context, dataFormatStr);
    OP_CHECK_IF(checkStatus != ge::GRAPH_SUCCESS, OP_LOGD(context->GetNodeName(), "CheckKernelAndStrides failed"),
                return checkStatus);

    const gert::Tensor* inputShape0 = context->GetInputTensor(IDX_ORIGIN_INPUT);
    OP_CHECK_IF(
        inputShape0 == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context).c_str(), "orig_input_shape",
                                                 "required input, descriptor, attribute or attribute data is missing"),
        return ge::GRAPH_FAILED);
    size_t inputDimNum = static_cast<size_t>(inputShape0->GetOriginShape().GetShapeSize());
    const int32_t* shapeValue = inputShape0->GetData<int32_t>();
    if (inputDimNum != CHW_DIMS && inputDimNum != NCHW_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "orig_input_shape", std::to_string(inputDimNum).c_str(),
                                      "3 or 4");
        return GRAPH_FAILED;
    }
    const gert::Shape* inputShape1 = context->GetInputShape(IDX_ORIGIN_INPUT);
    OP_CHECK_IF(
        inputShape1 == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context).c_str(), "orig_input_shape",
                                                 "required input, descriptor, attribute or attribute data is missing"),
        return ge::GRAPH_FAILED);

    gert::Shape* OutShape = context->GetOutputShape(IDX_OUTPUT);
    OP_CHECK_IF(OutShape == nullptr,
                REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                                          (std::vector<const char*>{Ops::Base::GetOpInfo(context).c_str(),
                                                                    "OutShape is null; InferShape cannot continue"})),
                return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownShape(*inputShape1) || !IsConstTensor(inputShape0)) {
        SetAllUnknownDim(inputDimNum, OutShape);
        return ge::GRAPH_SUCCESS;
    }

    if (Ops::Base::IsUnknownRank(*inputShape1)) {
        Ops::Base::SetUnknownRank(*OutShape);
        return ge::GRAPH_SUCCESS;
    }

    OutShape->SetDimNum(inputDimNum);

    for (size_t idx = 0; idx < inputDimNum; ++idx) {
        OutShape->SetDim(idx, shapeValue[idx]);
    }

    OP_LOGD(context->GetNodeName(), "runtime2.0 end AvgPoolGrad infershape");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4AvgPoolGrad(gert::InferDataTypeContext* context)
{
        if (context == nullptr) {
            return ge::GRAPH_FAILED;
        }
        return context->SetOutputDataType(IDX_OUTPUT, context->GetInputDataType(IDX_GRAD_INPUT));
}

IMPL_OP_INFERSHAPE(AvgPoolGrad).InputsDataDependency({0}).InferShape(InferShape4AvgPoolGrad).InferDataType(InferDataType4AvgPoolGrad);
} // namespace ops
