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
 * \file repeat_interleave_infershape.cpp
 * \brief
 */
#include <limits>
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "repeat_interleave_default_axis.h"

using namespace gert;
using namespace ge;
namespace {
constexpr size_t ATTR_AXIS_IDX = 0;
constexpr size_t INPUT_X_ID = 0;
constexpr size_t INPUT_REPEATS_ID = 1;
constexpr size_t OUTPUT_Y_ID = 0;
} // namespace
namespace ops {
inline bool IsConstTensor(const gert::Tensor* input_tensor)
{
    if (input_tensor != nullptr) {
        if (input_tensor->GetAddr() == nullptr) {
            // empty tensor
            return input_tensor->GetShapeSize() == 0;
        }
        return true;
    }
    return false;
}

template <typename T>
static bool GetOutputAxisLen(const gert::Shape* xShape, const gert::Shape* repeatsShape,
                             const gert::Tensor* repeatsInput, const int64_t axisAttr, int64_t* outLen,
                             int64_t* badIndex, int64_t* badValue)
{
    int64_t repeatsSum = 0;
    if (repeatsShape->GetShapeSize() == 1) {
        int64_t repeatsVal = static_cast<int64_t>(repeatsInput->GetData<T>()[0]);
        if (repeatsVal < 0) {
            *badIndex = 0;
            *badValue = repeatsVal;
            return false;
        }
        int64_t dimLen = xShape->GetDim(axisAttr);
        if (dimLen > 0 && repeatsVal > std::numeric_limits<int64_t>::max() / dimLen) {
            *badIndex = -1;
            *badValue = repeatsVal;
            return false;
        }
        repeatsSum = dimLen * repeatsVal;
    } else {
        for (int64_t i = 0; i < repeatsShape->GetShapeSize(); i++) {
            int64_t repeatsVal = static_cast<int64_t>(repeatsInput->GetData<T>()[i]);
            if (repeatsVal < 0) {
                *badIndex = i;
                *badValue = repeatsVal;
                return false;
            }
            if (repeatsSum > std::numeric_limits<int64_t>::max() - repeatsVal) {
                *badIndex = -1;
                *badValue = repeatsVal;
                return false;
            }
            repeatsSum += repeatsVal;
        }
    }
    *outLen = repeatsSum;
    return true;
}

static graphStatus InferShape4RepeatInterleave(gert::InferShapeContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter RepeatInterleaveInferShape");

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_ID);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x"), return ge::GRAPH_FAILED);

    const gert::Shape* repeatsShape = context->GetInputShape(INPUT_REPEATS_ID);
    OP_CHECK_IF(repeatsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "repeats"),
                return ge::GRAPH_FAILED);

    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_ID);
    OP_CHECK_IF(yShape == nullptr, OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Missing y output shape"),
                return ge::GRAPH_FAILED);

    const auto repeatsInput = context->GetInputTensor(INPUT_REPEATS_ID);
    OP_CHECK_IF(repeatsInput == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "repeats"),
                return ge::GRAPH_FAILED);

    const RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Missing runtime attributes"),
                return ge::GRAPH_FAILED);

    const int64_t* axis = attrs->GetAttrPointer<int64_t>(ATTR_AXIS_IDX);
    OP_CHECK_IF(axis == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "axis"), return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "input shape is UnknownRank, set output shape to -2");
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    int64_t xDimNum = xShape->GetDimNum();
    int64_t axisAttr = *axis;
    const bool flatten = (*axis == optiling::REPEAT_INTERLEAVE_DEFAULT_AXIS);
    if (!flatten && (axisAttr < -xDimNum || axisAttr >= xDimNum)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "axis", std::to_string(axisAttr).c_str(),
            ("axis must be in [" + std::to_string(-xDimNum) + ", " + std::to_string(xDimNum) + ")").c_str());
        return ge::GRAPH_FAILED;
    }
    if (axisAttr < 0) {
        axisAttr = *axis + xDimNum;
    }

    *yShape = *xShape;

    // axis=1000 means no dim was specified: the API flattens x and returns a 1-D tensor.
    if (flatten) {
        if (xShape->GetShapeSize() == 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context->GetNodeName(), "x", std::to_string(xShape->GetShapeSize()).c_str(),
                "x must contain at least one element when axis is the default axis (1000)");
            return ge::GRAPH_FAILED;
        }
        yShape->SetDimNum(1);
    }

    const int64_t xShapeSize = xShape->GetShapeSize();
    const int64_t repeatsShapeSize = repeatsShape->GetShapeSize();
    if (flatten) {
        bool hasUnknownDim = false;
        for (int64_t i = 0; i < xShape->GetDimNum(); ++i) {
            if (xShape->GetDim(i) < 0) {
                hasUnknownDim = true;
                break;
            }
        }
        if (hasUnknownDim || repeatsShapeSize < 0) {
            yShape->SetDim(0, -1);
            return ge::GRAPH_SUCCESS;
        }
    }
    if (flatten && repeatsShapeSize != 1 && repeatsShapeSize != xShapeSize) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "repeats",
                                              std::to_string(repeatsShapeSize).c_str(),
                                              ("repeats length must be 1 or " + std::to_string(xShapeSize)).c_str());
        return ge::GRAPH_FAILED;
    }
    if (IsConstTensor(repeatsInput) && (!flatten ? xShape->GetDim(axisAttr) != -1 : true)) {
        ge::DataType repeatsDtype = repeatsInput->GetDataType();
        OP_LOGD(context->GetNodeName(), "InferShape4RepeatInterleave repeatsDtype is %s.",
                Ops::Base::ToString(repeatsDtype).c_str());
        switch (repeatsDtype) {
            case DT_INT32:
                OP_CHECK_IF(repeatsInput->GetData<int32_t>() == nullptr,
                            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Constant repeats has no data buffer"),
                            return ge::GRAPH_FAILED);
                {
                    int64_t outAxisLen = 0;
                    if (flatten && repeatsShape->GetShapeSize() == 1) {
                        int64_t repeatsVal = static_cast<int64_t>(repeatsInput->GetData<int32_t>()[0]);
                        if (repeatsVal < 0) {
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "repeats",
                                                                  std::to_string(repeatsVal).c_str(),
                                                                  "repeats must be non-negative");
                            return ge::GRAPH_FAILED;
                        }
                        if (xShape->GetShapeSize() > 0 &&
                            repeatsVal > std::numeric_limits<int64_t>::max() / xShape->GetShapeSize()) {
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                                context->GetNodeName(), "repeats",
                                (std::to_string(xShapeSize) + ", " + std::to_string(repeatsVal)).c_str(),
                                "flatten output length (x numel * repeats) must fit in int64_t");
                            return ge::GRAPH_FAILED;
                        }
                        outAxisLen = xShape->GetShapeSize() * repeatsVal;
                    } else {
                        int64_t badIndex = -1;
                        int64_t badValue = 0;
                        if (!GetOutputAxisLen<int32_t>(xShape, repeatsShape, repeatsInput, flatten ? 0 : axisAttr,
                                                       &outAxisLen, &badIndex, &badValue)) {
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                                context->GetNodeName(), "repeats",
                                (std::to_string(badIndex) + ", " + std::to_string(badValue)).c_str(),
                                "repeats must be non-negative and the output axis length must fit in "
                                "int64_t");
                            return ge::GRAPH_FAILED;
                        }
                    }
                    yShape->SetDim(flatten ? 0 : axisAttr, outAxisLen);
                }
                break;
            case DT_INT64:
                OP_CHECK_IF(repeatsInput->GetData<int64_t>() == nullptr,
                            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Constant repeats has no data buffer"),
                            return ge::GRAPH_FAILED);
                {
                    int64_t outAxisLen = 0;
                    if (flatten && repeatsShape->GetShapeSize() == 1) {
                        int64_t repeatsVal = repeatsInput->GetData<int64_t>()[0];
                        if (repeatsVal < 0) {
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "repeats",
                                                                  std::to_string(repeatsVal).c_str(),
                                                                  "repeats must be non-negative");
                            return ge::GRAPH_FAILED;
                        }
                        if (xShape->GetShapeSize() > 0 &&
                            repeatsVal > std::numeric_limits<int64_t>::max() / xShape->GetShapeSize()) {
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                                context->GetNodeName(), "repeats",
                                (std::to_string(xShapeSize) + ", " + std::to_string(repeatsVal)).c_str(),
                                "flatten output length (x numel * repeats) must fit in int64_t");
                            return ge::GRAPH_FAILED;
                        }
                        outAxisLen = xShape->GetShapeSize() * repeatsVal;
                    } else {
                        int64_t badIndex = -1;
                        int64_t badValue = 0;
                        if (!GetOutputAxisLen<int64_t>(xShape, repeatsShape, repeatsInput, flatten ? 0 : axisAttr,
                                                       &outAxisLen, &badIndex, &badValue)) {
                            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                                context->GetNodeName(), "repeats",
                                (std::to_string(badIndex) + ", " + std::to_string(badValue)).c_str(),
                                "repeats must be non-negative and the output axis length must fit in "
                                "int64_t");
                            return ge::GRAPH_FAILED;
                        }
                    }
                    yShape->SetDim(flatten ? 0 : axisAttr, outAxisLen);
                }
                break;
            default:
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "repeats", Ops::Base::ToString(repeatsDtype).c_str(),
                                          "int32_t or int64_t");
                return ge::GRAPH_FAILED;
        }
    } else {
        OP_LOGD(
            context->GetNodeName(),
            "If repeats is not a ConstTensor or the input axis dimension is unknown, infer an unknown output shape");
        if (flatten) {
            yShape->SetDim(0, -1);
            return ge::GRAPH_SUCCESS;
        }
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4RepeatInterleave(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_Y_ID, context->GetInputDataType(INPUT_X_ID));
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RepeatInterleave)
    .InferShape(InferShape4RepeatInterleave)
    .InputsDataDependency({INPUT_REPEATS_ID})
    .InferDataType(InferDataType4RepeatInterleave);
} // namespace ops
