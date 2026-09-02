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
 * \file lp_norm_reduce_infershape.cpp
 * \brief
 */

#include <algorithm>
#include <set>
#include <string>
#include <vector>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

namespace ops {
namespace {
constexpr size_t INDEX_AXES = 1;
constexpr size_t INDEX_KEEPDIM = 2;
constexpr size_t MAX_RANK = 8;

ge::graphStatus NormalizeAxes(const gert::InferShapeContext* context, const gert::TypedContinuousVector<int64_t>* axes,
                              size_t rank, std::vector<int64_t>& normalizedAxes)
{
    if (axes->GetSize() == 0UL) {
        for (size_t i = 0UL; i < rank; i++) {
            normalizedAxes.push_back(static_cast<int64_t>(i));
        }
        return ge::GRAPH_SUCCESS;
    }

    std::set<int64_t> axisSet;
    for (size_t i = 0UL; i < axes->GetSize(); i++) {
        const int64_t axis = axes->GetData()[i];
        OP_CHECK_IF(axis < -static_cast<int64_t>(rank) || axis >= static_cast<int64_t>(rank),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "axes", std::to_string(axis).c_str(),
                                                          "Each value of axes must be in [-rank(x), rank(x))"),
                    return ge::GRAPH_FAILED);
        const int64_t normalizedAxis = (axis < 0) ? (axis + static_cast<int64_t>(rank)) : axis;
        if (axisSet.insert(normalizedAxis).second) {
            normalizedAxes.push_back(normalizedAxis);
        }
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus InferShape4LpNormReduce(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("LpNormReduce", "InferShapeContext is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "InferShape4LpNormReduce starts.");
    const auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto axes = attrs->GetAttrPointer<gert::TypedContinuousVector<int64_t>>(INDEX_AXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, axes);
    const bool* keepdim = attrs->GetAttrPointer<bool>(INDEX_KEEPDIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, keepdim);

    // 动态 rank(-2): 归约轴无法确定, 输出同样标记为 unknown rank
    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "Input x has an unknown rank; setting the output rank to unknown.");
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    const size_t dimSize = xShape->GetDimNum();
    OP_CHECK_IF(dimSize > MAX_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(dimSize).c_str(),
                                                         "The rank of x must be in [0, 8]"),
                return ge::GRAPH_FAILED);
    for (size_t i = 0UL; i < dimSize; i++) {
        const int64_t dim = xShape->GetDim(i);
        OP_CHECK_IF(
            dim < ge::UNKNOWN_DIM,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(dim).c_str(),
                                                     "Each dimension of x must be non-negative or UNKNOWN_DIM(-1)"),
            return ge::GRAPH_FAILED);
    }
    std::vector<int64_t> newAxes;
    if (NormalizeAxes(context, axes, dimSize, newAxes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> yVec;
    for (size_t i = 0UL; i < dimSize; i++) {
        if (std::find(newAxes.begin(), newAxes.end(), static_cast<int64_t>(i)) != newAxes.end()) {
            if (*keepdim) {
                yVec.push_back(1);
            }
        } else {
            yVec.push_back(xShape->GetDim(i));
        }
    }

    // 全轴归约且 keepdim=false 时 yVec 为空, 输出为 rank-0 标量
    yShape->SetDimNum(yVec.size());
    for (size_t i = 0UL; i < yVec.size(); i++) {
        yShape->SetDim(i, yVec[i]);
    }

    OP_LOGD(context->GetNodeName(), "InferShape4LpNormReduce ends.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4LpNormReduce(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("LpNormReduce", "InferDataTypeContext is nullptr"),
                return ge::GRAPH_FAILED);
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}

IMPL_OP_INFERSHAPE(LpNormReduce).InferShape(InferShape4LpNormReduce).InferDataType(InferDataType4LpNormReduce);
} // namespace ops
