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
 * \file wts_arq_infershape.cpp
 * \brief WtsARQ shape/dtype inference.
 *
 * Rules (spec.yaml shape_constraints):
 *   - rank(w_min) == rank(w_max) == rank(w), rank <= 8
 *   - shape(w_min) == shape(w_max)
 *   - each dim of w_min/w_max is 1 or equals the w dim (restricted broadcast)
 *   - y.shape = w.shape, y.dtype = w.dtype
 *   - total elements of w <= 2^31 (SHAPE_SIZE_LIMIT, checked for static shapes)
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "graph/utils/type_utils.h"

#include <sstream>
#include <string>

using namespace ge;

namespace ops {

static constexpr size_t INPUT_W_IDX = 0;
static constexpr size_t INPUT_W_MIN_IDX = 1;
static constexpr size_t INPUT_W_MAX_IDX = 2;
static constexpr size_t OUTPUT_Y_IDX = 0;
static constexpr int64_t UNKNOWN_RANK_DIM_VALUE = -2;
static constexpr int64_t MAX_SUPPORTED_RANK = 8;
static constexpr int64_t SHAPE_SIZE_LIMIT = 1LL << 31;

static bool IsUnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKNOWN_RANK_DIM_VALUE;
}

static bool HasUnknownDim(const gert::Shape& shape)
{
    if (IsUnknownRank(shape)) {
        return true;
    }
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

static std::string ShapeToString(const gert::Shape& shape)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (i != 0) {
            oss << ",";
        }
        oss << shape.GetDim(i);
    }
    oss << "]";
    return oss.str();
}

static ge::graphStatus InferShapeForWtsARQ(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to infer shape for WtsARQ.");
    const gert::Shape* wShape = context->GetInputShape(INPUT_W_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    const gert::Shape* wMinShape = context->GetInputShape(INPUT_W_MIN_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, wMinShape);
    const gert::Shape* wMaxShape = context->GetInputShape(INPUT_W_MAX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, wMaxShape);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    if (IsUnknownRank(*wShape) || IsUnknownRank(*wMinShape) || IsUnknownRank(*wMaxShape)) {
        *yShape = *wShape;
        return ge::GRAPH_SUCCESS;
    }

    const size_t wRank = wShape->GetDimNum();
    const size_t wMinRank = wMinShape->GetDimNum();
    const size_t wMaxRank = wMaxShape->GetDimNum();
    if (wRank > static_cast<size_t>(MAX_SUPPORTED_RANK)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "w", std::to_string(wRank).c_str(),
                                                 "The rank of w must be <= 8");
        return ge::GRAPH_FAILED;
    }
    if (wRank != wMinRank || wRank != wMaxRank) {
        const std::string ranks =
            std::to_string(wRank) + ", " + std::to_string(wMinRank) + ", " + std::to_string(wMaxRank);
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "w, w_min, w_max", ranks.c_str(),
                                                  "The rank of w_min and w_max must be same as w");
        return ge::GRAPH_FAILED;
    }

    const bool hasDynamicShape = HasUnknownDim(*wShape) || HasUnknownDim(*wMinShape) || HasUnknownDim(*wMaxShape);
    if (!hasDynamicShape) {
        if (*wMinShape != *wMaxShape) {
            const std::string shapeStr = ShapeToString(*wMinShape) + ", " + ShapeToString(*wMaxShape);
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "w_min, w_max", shapeStr.c_str(),
                                                   "The shape of w_min must be same as w_max");
            return ge::GRAPH_FAILED;
        }
        for (size_t i = 0; i < wRank; ++i) {
            const int64_t minDim = wMinShape->GetDim(i);
            const int64_t wDim = wShape->GetDim(i);
            if (minDim != wDim && minDim != 1) {
                const std::string shapeStr = ShapeToString(*wShape) + ", " + ShapeToString(*wMinShape);
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "w, w_min", shapeStr.c_str(),
                    "Each dim of w_min and w_max must be the same as w or equal to 1");
                return ge::GRAPH_FAILED;
            }
        }
        // SHAPE_SIZE_LIMIT check for fully static shape
        int64_t wElems = 1;
        for (size_t i = 0; i < wRank; ++i) {
            const int64_t dim = wShape->GetDim(i);
            if (dim == 0) {
                wElems = 0;
                break;
            }
            if (wElems > SHAPE_SIZE_LIMIT / dim) {
                wElems = SHAPE_SIZE_LIMIT + 1;
                break;
            }
            wElems *= dim;
        }
        if (wElems > SHAPE_SIZE_LIMIT) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "w", std::to_string(wElems).c_str(),
                                                      "The shape size of w must be smaller than or equal to 2^31");
            return ge::GRAPH_FAILED;
        }
    }

    *yShape = *wShape;
    OP_LOGD(context->GetNodeName(), "End to infer shape for WtsARQ.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForWtsARQ(gert::InferDataTypeContext* context)
{
    const ge::DataType wDtype = context->GetInputDataType(INPUT_W_IDX);
    const ge::DataType wMinDtype = context->GetInputDataType(INPUT_W_MIN_IDX);
    const ge::DataType wMaxDtype = context->GetInputDataType(INPUT_W_MAX_IDX);

    if (wDtype != ge::DT_FLOAT16 && wDtype != ge::DT_FLOAT) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype);
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "w", dtypeStr.c_str(), "DT_FLOAT16, DT_FLOAT");
        return ge::GRAPH_FAILED;
    }
    if (wDtype != wMinDtype) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype) + ", " +
                                     ge::TypeUtils::DataTypeToSerialString(wMinDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "w, w_min", dtypeStr.c_str(),
                                               "The type of w_min must be same as w");
        return ge::GRAPH_FAILED;
    }
    if (wDtype != wMaxDtype) {
        const std::string dtypeStr = ge::TypeUtils::DataTypeToSerialString(wDtype) + ", " +
                                     ge::TypeUtils::DataTypeToSerialString(wMaxDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "w, w_max", dtypeStr.c_str(),
                                               "The type of w_max must be same as w");
        return ge::GRAPH_FAILED;
    }

    context->SetOutputDataType(OUTPUT_Y_IDX, wDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(WtsARQ).InferShape(InferShapeForWtsARQ).InferDataType(InferDataTypeForWtsARQ);
} // namespace ops
