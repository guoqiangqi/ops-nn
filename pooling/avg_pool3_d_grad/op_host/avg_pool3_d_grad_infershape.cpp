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
 * \file avg_pool3_d_grad.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include <algorithm>
#include <cstring>
#include <string>

namespace {
constexpr size_t IDX_0 = 0;
constexpr size_t IDX_1 = 1;
constexpr size_t kConv3dDimSizeLimit = 5;
constexpr int32_t UNKNOWN_SHAPE_DIM = -1;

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

constexpr int64_t UNKNOWN_DIM_VALUE_ = -1LL;

/*
 * @brief: check whether the output shape is unknown rank shape
 * @param [out] output_shape: the output shape ptr
 * @return bool
 */
inline bool IsUnknownShape(const gert::Shape* check_shape)
{
    for (size_t i = 0; i < check_shape->GetDimNum(); i++) {
        if (check_shape->GetDim(i) == UNKNOWN_DIM_VALUE_) {
            return true;
        }
    }
    return false;
}

using ge::GRAPH_FAILED;
using ge::graphStatus;
using gert::InferShapeContext;
} // namespace

namespace ops {

static graphStatus InferShapeForAvg(InferShapeContext* context, size_t const_tensor_idx, const char* const_tensor_name,
                                    size_t dim_num)
{
    OP_CHECK_IF(context == nullptr, CUBE_INNER_ERR_REPORT("", "Get %s failed.", "context"), return GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "Enter avgpool3dgrad shape infer.");
    const auto op_name = context->GetNodeName();
    auto y_shape = context->GetOutputShape(0);
    OP_CHECK_IF(y_shape == nullptr, CUBE_INNER_ERR_REPORT("", "Get %s failed.", "y shape"), return GRAPH_FAILED);

    auto const_tensor = context->GetInputTensor(const_tensor_idx);
    OP_CHECK_IF(const_tensor == nullptr, CUBE_INNER_ERR_REPORT(op_name, "get null %s tensor.", const_tensor_name),
                return GRAPH_FAILED);
    size_t const_tensor_dim_num = static_cast<size_t>(const_tensor->GetOriginShape().GetShapeSize());
    OP_CHECK_IF(const_tensor_dim_num != dim_num,
                CUBE_INNER_ERR_REPORT(op_name, "%s dim num %zu invalid.", const_tensor_name, const_tensor_dim_num),
                return GRAPH_FAILED);
    y_shape->SetDimNum(dim_num);

    size_t IDX = const_tensor_idx == IDX_0 ? IDX_1 : IDX_0;
    auto first_input_shape = context->GetInputShape(IDX);
    OP_CHECK_IF(first_input_shape == nullptr, CUBE_INNER_ERR_REPORT(op_name, "get null input tensor."),
                return GRAPH_FAILED);
    OP_LOGI(op_name, "AvgPool3DGrad infershape: grads input shape=%s.", Shape2String(*first_input_shape).c_str());
    if (IsUnknownShape(first_input_shape) || !IsConstTensor(const_tensor)) {
        for (size_t idx = 0; idx < const_tensor_dim_num; ++idx) {
            y_shape->SetDim(idx, UNKNOWN_SHAPE_DIM);
        }
        return ge::GRAPH_SUCCESS;
    }
    if (Ops::Base::IsUnknownRank(*first_input_shape)) {
        Ops::Base::SetUnknownRank(*y_shape);
        return ge::GRAPH_SUCCESS;
    }

    auto datatype = const_tensor->GetDataType();
    if (datatype == ge::DT_INT32) {
        auto tensor_data = const_tensor->GetData<int32_t>();
        std::string shape_values;
        for (size_t idx = 0; idx < const_tensor_dim_num; ++idx) {
            shape_values += std::to_string(tensor_data[idx]);
            shape_values += (idx + 1) < const_tensor_dim_num ? ", " : "";
        }
        OP_LOGI(op_name, "AvgPool3DGrad infershape: %s values=[%s] (int32).", const_tensor_name, shape_values.c_str());
        for (size_t idx = 0; idx < const_tensor_dim_num; ++idx) {
            y_shape->SetDim(idx, tensor_data[idx]);
        }
    } else if (datatype == ge::DT_INT64) {
        auto tensor_data = const_tensor->GetData<int64_t>();
        std::string shape_values;
        for (size_t idx = 0; idx < const_tensor_dim_num; ++idx) {
            shape_values += std::to_string(tensor_data[idx]);
            shape_values += (idx + 1) < const_tensor_dim_num ? ", " : "";
        }
        OP_LOGI(op_name, "AvgPool3DGrad infershape: %s values=[%s] (int64).", const_tensor_name, shape_values.c_str());
        for (size_t idx = 0; idx < const_tensor_dim_num; ++idx) {
            y_shape->SetDim(idx, tensor_data[idx]);
        }
    } else {
        CUBE_INNER_ERR_REPORT(op_name, "tensor %s not support dtype %s.", const_tensor_name,
                              ge::TypeUtils::DataTypeToAscendString(datatype).GetString());
        return GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "y_shape: %s.", Shape2String(*y_shape).c_str());
    OP_LOGD(context->GetNodeName(), "End avgpool3dgrad shape infer.");
    return ge::GRAPH_SUCCESS;
}

// ------------------- SAME/pads read-side alignment (family protocol) -------------------
// The built-in op_proto infershape (canndev) writes pads=[-1x6] as the placeholder for
// "padding=SAME + orig_input_shape const unresolved", and the arch35 tiling consumes it
// (ResolveUnsetPads). This new-style infershape cannot write attrs (InferShapeContext is
// read-only), so the SAME handling here is the read-side alignment only: mode determination
// (padding attr, else the pads dual-channel convention), invalid-mode check, and the derived
// TF-SAME pads diagnostic log (formula identical to GetPadsByPadding in the built-in package).
static graphStatus CheckAndLogSamePads(gert::InferShapeContext* context)
{
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    constexpr size_t kKsizeIdx = 0;
    constexpr size_t kStridesIdx = 1;
    constexpr size_t kPadsIdx = 2;
    constexpr size_t kDataFormatIdx = 6;
    constexpr size_t kPaddingPrivateIdx = 7;
    constexpr size_t kDimNum = 5;

    const auto pads = attrs->GetAttrPointer<gert::ContinuousVector>(kPadsIdx);
    if (pads == nullptr || (pads->GetSize() != 1 && pads->GetSize() != 3 && pads->GetSize() != 6)) {
        return ge::GRAPH_SUCCESS;
    }
    const auto padsData = static_cast<const int64_t*>(pads->GetData());

    // mode: padding attr first (mapped from TF by AutoMapping), else the pads dual-channel
    // convention (all-zero = VALID, any non-zero = SAME) as the built-in package defines.
    std::string mode;
    if (attrs->GetAttrNum() > kPaddingPrivateIdx) {
        const auto* padding = attrs->GetAttrPointer<char>(kPaddingPrivateIdx);
        if (padding != nullptr && *padding != '\0') {
            if (strcmp(padding, "SAME") != 0 && strcmp(padding, "VALID") != 0) {
                OP_LOGE(context->GetNodeName(), "AvgPool3DGrad padding only support SAME or VALID, but got %s.",
                        padding);
                return ge::GRAPH_FAILED;
            }
            mode = padding;
        }
    }
    if (mode.empty()) {
        bool allZero = true;
        for (size_t i = 0; i < pads->GetSize(); ++i) {
            allZero = allZero && (padsData[i] == 0);
        }
        mode = allZero ? "VALID" : "SAME";
    }
    if (mode != "SAME") {
        return ge::GRAPH_SUCCESS;
    }

    // orig dims: the resolved const values (already copied into the output shape).
    auto outShape = context->GetOutputShape(0);
    if (outShape == nullptr || outShape->GetDimNum() != kDimNum) {
        return ge::GRAPH_SUCCESS;
    }
    std::vector<int64_t> fmapShape(kDimNum, -1);
    bool dimsResolved = true;
    for (size_t i = 0; i < kDimNum; ++i) {
        fmapShape[i] = outShape->GetDim(i);
        dimsResolved = dimsResolved && (fmapShape[i] > 0);
    }
    if (!dimsResolved) {
        OP_LOGI(context->GetNodeName(),
                "AvgPool3DGrad orig dims unresolved under padding=SAME; the pads placeholder is expected "
                "to be resolved by tiling.");
        return ge::GRAPH_SUCCESS;
    }

    const auto ksize = attrs->GetAttrPointer<gert::ContinuousVector>(kKsizeIdx);
    const auto strides = attrs->GetAttrPointer<gert::ContinuousVector>(kStridesIdx);
    const auto* dataFormat = attrs->GetAttrPointer<char>(kDataFormatIdx);
    if (ksize == nullptr || strides == nullptr || dataFormat == nullptr ||
        (ksize->GetSize() != 3 && ksize->GetSize() != 5) ||
        (strides->GetSize() != 3 && strides->GetSize() != 5) ||
        (strcmp(dataFormat, "NDHWC") != 0 && strcmp(dataFormat, "NCDHW") != 0)) {
        return ge::GRAPH_SUCCESS;
    }
    const size_t dhwOffset = (ksize->GetSize() == 5) ? (strcmp(dataFormat, "NCDHW") == 0 ? 2 : 1) : 0;
    const auto ksizeData = static_cast<const int64_t*>(ksize->GetData());
    const auto stridesData = static_cast<const int64_t*>(strides->GetData());
    const size_t dimIdx[3] = {
        (strcmp(dataFormat, "NCDHW") == 0) ? 2 : 1, // D
        (strcmp(dataFormat, "NCDHW") == 0) ? 3 : 2, // H
        (strcmp(dataFormat, "NCDHW") == 0) ? 4 : 3, // W
    };

    int64_t derivedPads[6] = {0};
    for (size_t i = 0; i < 3; ++i) {
        const int64_t in = fmapShape[dimIdx[i]];
        const int64_t stride = std::max(stridesData[dhwOffset + i], static_cast<int64_t>(1));
        const int64_t kernel = ksizeData[dhwOffset + i];
        const int64_t tails = in % stride;
        const int64_t padTotal = std::max((tails > 0 ? kernel - tails : kernel - stride),
                                          static_cast<int64_t>(0));
        derivedPads[i * 2] = padTotal / 2;                // front/top/left
        derivedPads[i * 2 + 1] = padTotal - padTotal / 2; // back/bottom/right
    }
    OP_LOGI(context->GetNodeName(),
            "AvgPool3DGrad padding=SAME with resolved orig dims [%ld, %ld, %ld, %ld, %ld]: TF-SAME pads derived "
            "as [front=%ld, back=%ld, top=%ld, bottom=%ld, left=%ld, right=%ld] (infershape is read-only; the "
            "pads attr is owned by the built-in op_proto infershape and resolved by tiling).",
            fmapShape[0], fmapShape[1], fmapShape[2], fmapShape[3], fmapShape[4], derivedPads[0], derivedPads[1],
            derivedPads[2], derivedPads[3], derivedPads[4], derivedPads[5]);
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferShapeForAvgPool3DGrad(InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Enter avgpool3dgrad shape infer.");
    auto attrs = context->GetAttrs();
    constexpr size_t kPaddingAttrIdx = 7;
    if (attrs != nullptr && attrs->GetAttrNum() > kPaddingAttrIdx) {
        const auto* padding = attrs->GetAttrPointer<char>(kPaddingAttrIdx);
        OP_LOGI(context->GetNodeName(), "AvgPool3DGrad infershape: private attr 'padding'(idx %zu) = '%s'.",
                kPaddingAttrIdx, padding != nullptr ? padding : "<null>");
    } else {
        OP_LOGI(context->GetNodeName(), "AvgPool3DGrad infershape: private attr 'padding'(idx %zu) absent (attr num=%zu).",
                kPaddingAttrIdx, attrs != nullptr ? attrs->GetAttrNum() : 0);
    }
    auto status = InferShapeForAvg(context, 0, "orig_input_shape", kConv3dDimSizeLimit);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    return CheckAndLogSamePads(context);
}

IMPL_OP_INFERSHAPE(AvgPool3DGrad)
    .InferShape(InferShapeForAvgPool3DGrad)
    .InputsDataDependency({0})
    .PrivateAttr("padding", "");
} // namespace ops
