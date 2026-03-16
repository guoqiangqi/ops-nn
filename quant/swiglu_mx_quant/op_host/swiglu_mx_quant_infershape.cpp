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
 * \file SwigluMxQuant_infershape.cpp
 * \brief SwigluMxQuant InferShape: y shape = x with activate_dim halved;
 *        mxscale shape = act_shape with axis_idx dim compressed by ceil(x/32),
 *        last dim = (last_dim+1)//2, then append dim [2].
 */

#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "util/math_util.h"

using namespace ge;

namespace ops {

// Attribute position indices (must match _def.cpp declaration order)
constexpr size_t INDEX_ATTR_ACTIVATE_DIM = 1;
constexpr size_t INDEX_ATTR_AXIS = 7;
constexpr size_t INDEX_INPUT_GROUP_INDEX = 1;

constexpr int64_t UNKNOWN_DIM_VALUE = -1;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t ALIGN_NUM = 2;
constexpr size_t MAX_DIM_NUM = 7;

static inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

ge::graphStatus InferShapeForSwigluMxQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeForSwigluMxQuant");

    // Get input x shape
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    gert::Shape* scaleShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);

    size_t rank = xShape->GetDimNum();
    OP_CHECK_IF(
        rank < 1 || rank > MAX_DIM_NUM,
        OP_LOGE(context->GetNodeName(), "Input x rank[%lu] should be in [1, 7].", rank),
        return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "x shape is UnknownRank, set y, mxscale shape to (-2, )");
        Ops::Base::SetUnknownRank(*yShape);
        Ops::Base::SetUnknownRank(*scaleShape);
        return ge::GRAPH_SUCCESS;
    }

    // Read attributes
    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);

    // activate_dim (position 1): -1 or -2
    const int32_t* activateDimPtr = attrsPtr->GetAttrPointer<int32_t>(INDEX_ATTR_ACTIVATE_DIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, activateDimPtr);
    int32_t activateDim = *activateDimPtr;
    size_t actDimIdx = (activateDim >= 0) ? static_cast<size_t>(activateDim)
                                          : static_cast<size_t>(activateDim + static_cast<int32_t>(rank));

    // axis (position 7): -1 or -2
    const int32_t* axisPtr = attrsPtr->GetAttrPointer<int32_t>(INDEX_ATTR_AXIS);
    OP_CHECK_NULL_WITH_CONTEXT(context, axisPtr);
    int32_t axis = *axisPtr;

    // --- Compute y shape ---
    // y shape = x shape with activate_dim dimension halved
    *yShape = *xShape;
    int64_t actDimSize = xShape->GetDim(actDimIdx);
    if (actDimSize != UNKNOWN_DIM_VALUE) {
        OP_CHECK_IF(
            actDimSize % 2 != 0,
            OP_LOGE(context->GetNodeName(),
                    "activate_dim[%lu] size must be even, got %ld.", actDimIdx, actDimSize),
            return ge::GRAPH_FAILED);
        yShape->SetDim(actDimIdx, actDimSize / 2);
    }

    // --- Compute mxscale shape ---
    // act_shape = y shape (SwiGLU output shape, activate_dim already halved)
    // Step 1: mxscale.shape = act_shape, then mxscale.shape[axis_idx] = ceil(act_shape[axis_idx] / 32)
    // Step 2: mxscale.shape[-1] = (mxscale.shape[-1] + 1) // 2
    // Step 3: mxscale.shape.AppendDim(2)

    size_t axisIdx = (axis >= 0) ? static_cast<size_t>(axis)
                                 : static_cast<size_t>(axis + static_cast<int32_t>(rank));
    // Note: if activate_dim == -2 and axis uses the same rank, rank of act_shape == rank of x
    // (only the dim size changes, not the number of dims). So axisIdx computed from x rank is correct.

    *scaleShape = *yShape;

    // Check for optional group_index input (returns nullptr when not provided)
    const gert::Shape* groupIdxShape = context->GetInputShape(INDEX_INPUT_GROUP_INDEX);
    int64_t groupIdxDim0 = 0;
    bool hasGroupIndex = (groupIdxShape != nullptr && groupIdxShape->GetDimNum() == 1);
    if (hasGroupIndex) {
        groupIdxDim0 = groupIdxShape->GetDim(0);
    }

    int64_t axisDimSize = scaleShape->GetDim(axisIdx);
    if (axisDimSize != UNKNOWN_DIM_VALUE) {
        // Step 1: compress axis dim by block size
        int64_t compressedAxisDim = CeilDiv(axisDimSize, BLOCK_SIZE);
        scaleShape->SetDim(axisIdx, compressedAxisDim);
    }

    // When group_index is present, each group boundary adds extra scale rows
    // because each group computes MX shared exponents independently.
    // The preAxis dimension (dim before axis) gains groupIdxDim0 extra scale blocks.
    // Reference: grouped_dynamic_mx_quant_infershape.cpp formula:
    //   scaleShape[0] = x.shape[0] / (blockSize * 2) + groupSize
    // For SwigluMxQuant with tail-axis (axis=last), the preAxisSize dimension is at axisIdx-relative position.
    // We apply the adjustment to the preAxis dimensions product.
    if (hasGroupIndex && groupIdxDim0 > 0) {
        // For tail-axis case: the axis dim in scaleShape is already compressed.
        // The extra group boundary scales affect the axis dim.
        // Following grouped_dynamic_mx_quant pattern: add groupIdxDim0 to the compressed axis dim.
        int64_t currentAxisDim = scaleShape->GetDim(axisIdx);
        if (currentAxisDim != UNKNOWN_DIM_VALUE) {
            scaleShape->SetDim(axisIdx, currentAxisDim + groupIdxDim0);
        }
    }

    // Step 2: last dim compact packing
    size_t lastDimIdx = scaleShape->GetDimNum() - 1;
    int64_t lastDimSize = scaleShape->GetDim(lastDimIdx);
    if (lastDimSize != UNKNOWN_DIM_VALUE) {
        int64_t packedLastDim = (lastDimSize + 1) / ALIGN_NUM;
        scaleShape->SetDim(lastDimIdx, packedLastDim);
    }

    // Step 3: append trailing dimension [2]
    scaleShape->AppendDim(ALIGN_NUM);

    OP_LOGD(context->GetNodeName(), "End InferShapeForSwigluMxQuant");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForSwigluMxQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferDataTypeForSwigluMxQuant");
    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);

    // dst_type attribute at position 8
    const int32_t* dstTypePtr = attrsPtr->GetAttrPointer<int32_t>(8);
    OP_CHECK_NULL_WITH_CONTEXT(context, dstTypePtr);

    ge::DataType outDtype = static_cast<ge::DataType>(*dstTypePtr);
    static const std::initializer_list<ge::DataType> supportedDtypes = {
        ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
    OP_CHECK_IF(
        std::find(supportedDtypes.begin(), supportedDtypes.end(), outDtype) == supportedDtypes.end(),
        OP_LOGE(context->GetNodeName(),
                "dst_type is illegal, only supports 40(FLOAT4_E2M1), 41(FLOAT4_E1M2), "
                "36(FLOAT8_E4M3FN) or 35(FLOAT8_E5M2), but got %d.",
                *dstTypePtr),
        return ge::GRAPH_FAILED);

    context->SetOutputDataType(0, outDtype);
    context->SetOutputDataType(1, ge::DT_FLOAT8_E8M0);

    OP_LOGD(context->GetNodeName(), "End InferDataTypeForSwigluMxQuant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluMxQuant)
    .InferShape(InferShapeForSwigluMxQuant)
    .InferDataType(InferDataTypeForSwigluMxQuant);
}  // namespace ops
