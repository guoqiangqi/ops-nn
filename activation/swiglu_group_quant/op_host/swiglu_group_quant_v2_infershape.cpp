/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <limits>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "swiglu_group_quant_v2_contract.h"

namespace ops {
namespace v2 = swiglu_group_quant_v2;
namespace {
bool CheckedMul(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 || (rhs != 0 && lhs > std::numeric_limits<int64_t>::max() / rhs)) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

void SetEmpty(gert::Shape& shape)
{
    shape.SetDimNum(0);
    shape.AppendDim(0);
}

void SetYShape(gert::Shape& shape, int64_t keep, int64_t h)
{
    shape.SetDimNum(0);
    shape.AppendDim(keep);
    shape.AppendDim(h);
}

void SetScale1Shape(gert::Shape& shape, int64_t keep, int64_t h)
{
    shape.SetDimNum(0);
    shape.AppendDim(keep);
    shape.AppendDim(h < 0 ? v2::kUnknownDim : (h + 63) / 64);
    shape.AppendDim(v2::kScalePair);
}
} // namespace

ge::graphStatus InferShape4SwigluGroupQuantV2(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(v2::X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    gert::Shape* y1 = context->GetOutputShape(v2::Y1);
    gert::Shape* scale1 = context->GetOutputShape(v2::MX_SCALE1);
    gert::Shape* y2 = context->GetOutputShape(v2::Y2);
    gert::Shape* scale2 = context->GetOutputShape(v2::MX_SCALE2);
    gert::Shape* origin = context->GetOutputShape(v2::Y_ORIGIN);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale1);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale2);
    OP_CHECK_NULL_WITH_CONTEXT(context, origin);

    const int64_t* modeAttr = attrs->GetAttrPointer<int64_t>(v2::QUANT_MODE);
    const int64_t mode = modeAttr == nullptr ? v2::kDualAxisMode : *modeAttr;
    OP_CHECK_IF(mode != v2::kSingleAxisMode && mode != v2::kDualAxisMode,
                OP_LOGE(context->GetNodeName(), "quant_mode must be 1 or 4, got %ld", mode), return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*xShape)) {
        Ops::Base::SetUnknownRank(*y1);
        Ops::Base::SetUnknownRank(*scale1);
        if (mode == v2::kDualAxisMode) {
            Ops::Base::SetUnknownRank(*y2);
            Ops::Base::SetUnknownRank(*scale2);
        } else {
            SetEmpty(*y2);
            SetEmpty(*scale2);
        }
        SetEmpty(*origin);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t rank = static_cast<int64_t>(xShape->GetDimNum());
    OP_CHECK_IF(rank < 1, OP_LOGE(context->GetNodeName(), "x rank must be at least one"), return ge::GRAPH_FAILED);
    const int64_t* dimAttr = attrs->GetAttrPointer<int64_t>(v2::DIM);
    const int64_t dim = dimAttr == nullptr ? -1 : *dimAttr;
    OP_CHECK_IF(dim < -rank || dim >= rank,
                OP_LOGE(context->GetNodeName(), "dim %ld is out of range for rank %ld", dim, rank),
                return ge::GRAPH_FAILED);
    const int64_t normalizedDim = dim < 0 ? dim + rank : dim;

    int64_t t = 1;
    int64_t flattenedSplit = 1;
    bool unknownT = false;
    bool unknownH = false;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t extent = xShape->GetDim(i);
        if (extent == v2::kUnknownDim) {
            if (i < normalizedDim) {
                unknownT = true;
            } else {
                unknownH = true;
            }
            continue;
        }
        OP_CHECK_IF(extent <= 0, OP_LOGE(context->GetNodeName(), "x dimensions must be positive"),
                    return ge::GRAPH_FAILED);
        int64_t next = 0;
        const bool ok = i < normalizedDim ? CheckedMul(t, extent, next) : CheckedMul(flattenedSplit, extent, next);
        OP_CHECK_IF(!ok, OP_LOGE(context->GetNodeName(), "canonical shape exceeds int64"), return ge::GRAPH_FAILED);
        if (i < normalizedDim) {
            t = next;
        } else {
            flattenedSplit = next;
        }
    }
    const int64_t cut = xShape->GetDim(normalizedDim);
    OP_CHECK_IF(cut != v2::kUnknownDim && (cut & 1) != 0,
                OP_LOGE(context->GetNodeName(), "x split dimension must be even"), return ge::GRAPH_FAILED);
    const int64_t h = unknownH ? v2::kUnknownDim : flattenedSplit / 2;

    const gert::Shape* groupShape = context->GetOptionalInputShape(v2::GROUP_INDEX);
    int64_t groups = 1;
    int64_t keep = unknownT ? v2::kUnknownDim : t;
    if (groupShape != nullptr) {
        OP_CHECK_IF(groupShape->GetDimNum() != 1,
                    OP_LOGE(context->GetNodeName(), "group_index must be one-dimensional"), return ge::GRAPH_FAILED);
        groups = groupShape->GetDim(0);
        OP_CHECK_IF(groups == 0 || groups < v2::kUnknownDim,
                    OP_LOGE(context->GetNodeName(), "group_index must be non-empty"), return ge::GRAPH_FAILED);
        keep = v2::kUnknownDim;
    }

    SetYShape(*y1, keep, h);
    SetScale1Shape(*scale1, keep, h);
    if (mode == v2::kSingleAxisMode) {
        SetEmpty(*y2);
        SetEmpty(*scale2);
    } else {
        SetYShape(*y2, keep, h);
        scale2->SetDimNum(0);
        scale2->AppendDim(keep < 0 || groups < 0 ? v2::kUnknownDim : keep / 64 + groups);
        scale2->AppendDim(h);
        scale2->AppendDim(v2::kScalePair);
    }
    SetEmpty(*origin);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtype4SwigluGroupQuantV2(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(v2::Y1, ge::DT_FLOAT8_E4M3FN);
    context->SetOutputDataType(v2::MX_SCALE1, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(v2::Y2, ge::DT_FLOAT8_E4M3FN);
    context->SetOutputDataType(v2::MX_SCALE2, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(v2::Y_ORIGIN, context->GetInputDataType(v2::X));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluGroupQuantV2)
    .InferShape(InferShape4SwigluGroupQuantV2)
    .InferDataType(InferDtype4SwigluGroupQuantV2);
} // namespace ops
