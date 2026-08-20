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
 * \file max_pool_v3_grad_infershape.cpp
 * \brief Shape inference implementation for MaxPoolV3Grad.
 */

#include <cstddef>
#include <cstdint>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

namespace ops {

constexpr size_t ORIG_INPUT_INDEX = 0;
constexpr size_t ORIG_OUTPUT_INDEX = 1;
constexpr size_t GRAD_INDEX = 2;
constexpr size_t OUT_GRAD_INDEX = 0;

constexpr size_t ATTR_INDEX_KSIZE = 0;
constexpr size_t ATTR_INDEX_STRIDES = 1;
constexpr size_t ATTR_INDEX_PADDING_MODE = 2;
constexpr size_t ATTR_INDEX_PADS = 3;
constexpr size_t ATTR_INDEX_DATA_FORMAT = 4;
constexpr size_t ATTR_INDEX_GLOBAL_POOLING = 5;
constexpr size_t ATTR_INDEX_CEIL_MODE = 6;

constexpr size_t EXPECTED_RANK = 4;
constexpr size_t ATTR_LIST_SIZE = 4;

bool IsKnownDimension(int64_t dim) { return dim != ge::UNKNOWN_DIM; }

ge::graphStatus CheckFourDimensionalShape(gert::InferShapeContext* context, const gert::Shape& shape,
                                          const char* inputName)
{
    if (shape.GetDimNum() != EXPECTED_RANK) {
        OP_LOGE(context->GetNodeName(), "%s must be a 4D tensor, but rank is %zu.", inputName, shape.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    // -1 是合法 unknown dimension，-2 是 unknown rank（已由 IsUnknownRank 提前拦截），
    // 因此这里只拦截小于 -2 的非法维度。
    for (size_t i = 0; i < EXPECTED_RANK; ++i) {
        if (shape.GetDim(i) < ge::UNKNOWN_DIM_NUM) {
            OP_LOGE(context->GetNodeName(), "%s contains an invalid dimension at index %zu.", inputName, i);
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ValidateAttributes(gert::InferShapeContext* context, const gert::RuntimeAttrs* attrs)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto ksizeAttr = attrs->GetListInt(ATTR_INDEX_KSIZE);
    auto stridesAttr = attrs->GetListInt(ATTR_INDEX_STRIDES);
    auto padsAttr = attrs->GetListInt(ATTR_INDEX_PADS);

    OP_CHECK_NULL_WITH_CONTEXT(context, ksizeAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridesAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, padsAttr);

    if (ksizeAttr->GetSize() != ATTR_LIST_SIZE || stridesAttr->GetSize() != ATTR_LIST_SIZE ||
        padsAttr->GetSize() != ATTR_LIST_SIZE) {
        OP_LOGE(context->GetNodeName(), "ksize, strides and pads must contain four elements.");
        return ge::GRAPH_FAILED;
    }

    const int64_t* ksize = ksizeAttr->GetData();
    const int64_t* strides = stridesAttr->GetData();
    const int64_t* pads = padsAttr->GetData();

    OP_CHECK_NULL_WITH_CONTEXT(context, ksize);
    OP_CHECK_NULL_WITH_CONTEXT(context, strides);
    OP_CHECK_NULL_WITH_CONTEXT(context, pads);

    const char* paddingMode = attrs->GetAttrPointer<char>(ATTR_INDEX_PADDING_MODE);
    const char* dataFormat = attrs->GetAttrPointer<char>(ATTR_INDEX_DATA_FORMAT);
    const bool* globalPooling = attrs->GetAttrPointer<bool>(ATTR_INDEX_GLOBAL_POOLING);
    const bool* ceilMode = attrs->GetAttrPointer<bool>(ATTR_INDEX_CEIL_MODE);

    OP_CHECK_NULL_WITH_CONTEXT(context, paddingMode);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataFormat);
    OP_CHECK_NULL_WITH_CONTEXT(context, globalPooling);
    OP_CHECK_NULL_WITH_CONTEXT(context, ceilMode);

    const std::string paddingModeString(paddingMode);
    const std::string dataFormatString(dataFormat);

    if (dataFormatString != "NCHW" && dataFormatString != "NHWC") {
        OP_LOGE(context->GetNodeName(), "data_format must be NCHW or NHWC.");
        return ge::GRAPH_FAILED;
    }

    if (paddingModeString != "CALCULATED" && paddingModeString != "SAME" && paddingModeString != "VALID") {
        OP_LOGE(context->GetNodeName(), "padding_mode must be CALCULATED, SAME or VALID.");
        return ge::GRAPH_FAILED;
    }

    const size_t channelIndex = dataFormatString == "NCHW" ? 1 : 3, heightIndex = dataFormatString == "NCHW" ? 2 : 1,
                 widthIndex = dataFormatString == "NCHW" ? 3 : 2;

    if (strides[0] != 1 || strides[channelIndex] != 1) {
        OP_LOGE(context->GetNodeName(), "The N/C dimensions of strides must be 1.");
        return ge::GRAPH_FAILED;
    }

    if (strides[heightIndex] < 1 || strides[heightIndex] > 63 || strides[widthIndex] < 1 || strides[widthIndex] > 63) {
        OP_LOGE(context->GetNodeName(), "The H/W dimensions of strides must be in [1, 63].");
        return ge::GRAPH_FAILED;
    }

    if (!(*globalPooling)) {
        if (ksize[0] != 1 || ksize[channelIndex] != 1) {
            OP_LOGE(context->GetNodeName(), "The N/C dimensions of ksize must be 1.");
            return ge::GRAPH_FAILED;
        }

        if (ksize[heightIndex] < 1 || ksize[heightIndex] > 255 || ksize[widthIndex] < 1 || ksize[widthIndex] > 255) {
            OP_LOGE(context->GetNodeName(), "The H/W dimensions of ksize must be in [1, 255].");
            return ge::GRAPH_FAILED;
        }

        if (paddingModeString == "CALCULATED" && (pads[0] < 0 || pads[1] < 0 || pads[2] < 0 || pads[3] < 0)) {
            OP_LOGE(context->GetNodeName(), "pads must be nonnegative under CALCULATED mode.");
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeMaxPoolV3Grad(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "Begin InferShapeMaxPoolV3Grad.");

    const gert::Shape* origInputShape = context->GetInputShape(ORIG_INPUT_INDEX);
    const gert::Shape* origOutputShape = context->GetInputShape(ORIG_OUTPUT_INDEX);
    const gert::Shape* gradShape = context->GetInputShape(GRAD_INDEX);
    gert::Shape* outGradShape = context->GetOutputShape(OUT_GRAD_INDEX);

    OP_CHECK_NULL_WITH_CONTEXT(context, origInputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, origOutputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outGradShape);

    // UnknownRank 判断提前统一处理：任一输入为 unknown rank（-2）时，输出 unknown rank。
    if (Ops::Base::IsUnknownRank(*origInputShape) || Ops::Base::IsUnknownRank(*origOutputShape) ||
        Ops::Base::IsUnknownRank(*gradShape)) {
        Ops::Base::SetUnknownRank(*outGradShape);
        return ge::GRAPH_SUCCESS;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (ValidateAttributes(context, attrs) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // IsUnknownShape 判断提前，与动态 Shape 判断放在一起：
    // -1 是合法 unknown dimension，仅跳过对应维度的比较，不因此提前 return。
    const bool hasUnknownShape = Ops::Base::IsUnknownShape(*origInputShape) ||
                                 Ops::Base::IsUnknownShape(*origOutputShape) || Ops::Base::IsUnknownShape(*gradShape);

    if (CheckFourDimensionalShape(context, *origInputShape, "orig_input") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckFourDimensionalShape(context, *origOutputShape, "orig_output") != ge::GRAPH_SUCCESS ||
        CheckFourDimensionalShape(context, *gradShape, "grad") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // grad 与 orig_output 维度一致性比较（-1 合法 unknown dim，逐维跳过）。
    for (size_t i = 0; i < EXPECTED_RANK; ++i) {
        const int64_t origOutputDim = origOutputShape->GetDim(i), gradDim = gradShape->GetDim(i);

        if (IsKnownDimension(origOutputDim) && IsKnownDimension(gradDim) && origOutputDim != gradDim) {
            OP_LOGE(context->GetNodeName(), "grad shape must equal orig_output shape.");
            return ge::GRAPH_FAILED;
        }
    }

    const char* dataFormat = attrs->GetAttrPointer<char>(ATTR_INDEX_DATA_FORMAT);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataFormat);

    const std::string dataFormatString(dataFormat);
    const size_t channelIndex = dataFormatString == "NCHW" ? 1 : 3;
    const int64_t inputN = origInputShape->GetDim(0), outputN = origOutputShape->GetDim(0),
                  inputC = origInputShape->GetDim(channelIndex), outputC = origOutputShape->GetDim(channelIndex);
    if (IsKnownDimension(inputN) && IsKnownDimension(outputN) && inputN != outputN) {
        OP_LOGE(context->GetNodeName(), "orig_input and orig_output must have the same N dimension.");
        return ge::GRAPH_FAILED;
    }

    if (IsKnownDimension(inputC) && IsKnownDimension(outputC) && inputC != outputC) {
        OP_LOGE(context->GetNodeName(), "orig_input and orig_output must have the same C dimension.");
        return ge::GRAPH_FAILED;
    }

    if (hasUnknownShape) {
        OP_LOGD(context->GetNodeName(), "Dynamic shape detected, out_grad inherits orig_input shape.");
    }

    // 最终正常 Infer 统一放到函数最后：out_grad 继承 orig_input shape。
    outGradShape->SetDimNum(EXPECTED_RANK);
    for (size_t i = 0; i < EXPECTED_RANK; ++i) {
        outGradShape->SetDim(i, origInputShape->GetDim(i));
    }
    OP_LOGD(context->GetNodeName(), "End InferShapeMaxPoolV3Grad.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPoolV3Grad).InferShape(InferShapeMaxPoolV3Grad);

} // namespace ops
