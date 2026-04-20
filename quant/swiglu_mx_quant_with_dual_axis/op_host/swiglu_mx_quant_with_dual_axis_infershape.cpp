/* *
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file swiglu_mx_quant_with_dual_axis_infershape.cpp
 * \brief SwigluMxQuantWithDualAxis custom InferShape and InferDataType
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/math_util.h"
#include "util/shape_util.h"
#include "graph/utils/type_utils.h"

using namespace ge;
namespace ops {
constexpr size_t INDEX_ATTR_DST_TYPE = 0;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t UNKNOWN_DIM_VALUE = -1;
constexpr int64_t CONST_2 = 2;
constexpr int64_t CONST_3 = 3;
constexpr int64_t UNKNOWN_DIM_RANK = -2;
constexpr int64_t INDEX_INPUT_X = 0;
constexpr int64_t INDEX_INPUT_GROUP_INDEX = 1;
constexpr int64_t INDEX_OUTPUT_Y1 = 0;
constexpr int64_t INDEX_OUTPUT_MX_SCALE1 = 1;
constexpr int64_t INDEX_OUTPUT_Y2 = 2;
constexpr int64_t INDEX_OUTPUT_MX_SCALE2 = 3;

static const std::initializer_list<ge::DataType> Y_SUPPORT_DTYPE_SET = { ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2,
    ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2 };

static graphStatus InferShapeForSwigluMxQuantWithDualAxis(gert::InferShapeContext *context, const gert::Shape *xShape,
    gert::Shape *y1Shape, gert::Shape *y2Shape, gert::Shape *mxScale1Shape, gert::Shape *mxScale2Shape)
{
    // x must be 2D: [M, 2N]
    OP_CHECK_IF(xShape->GetDimNum() != 2,
        OP_LOGE(context->GetNodeName(), "Input x rank[%lu] should be 2.", xShape->GetDimNum()),
        return ge::GRAPH_FAILED);

    int64_t dimM = xShape->GetDim(0);  // M
    int64_t dim2N = xShape->GetDim(1); // 2N

    // Compute N = 2N / 2
    int64_t dimN = UNKNOWN_DIM_VALUE;
    if (dim2N != UNKNOWN_DIM_VALUE) {
        OP_CHECK_IF(dim2N % 2 != 0, OP_LOGE(context->GetNodeName(), "Input x dim[1]=%ld must be even (2N).", dim2N),
            return ge::GRAPH_FAILED);
        dimN = dim2N / CONST_2;
    }

    // y1: [M, N]
    y1Shape->SetDimNum(CONST_2);
    y1Shape->SetDim(0, dimM);
    y1Shape->SetDim(1, dimN);

    // y2: [M, N]
    y2Shape->SetDimNum(CONST_2);
    y2Shape->SetDim(0, dimM);
    y2Shape->SetDim(1, dimN);

    // mx_scale1: [M, ceil(N/64)]
    int64_t scaleN = UNKNOWN_DIM_VALUE;
    if (dimN != UNKNOWN_DIM_VALUE) {
        scaleN = Ops::Base::CeilDiv(dimN, BLOCK_SIZE * CONST_2);
    }
    mxScale1Shape->SetDimNum(CONST_3);
    mxScale1Shape->SetDim(0, dimM);
    mxScale1Shape->SetDim(1, scaleN);
    mxScale1Shape->SetDim(2, CONST_2);

    // mx_scale2: [floor(M/64) + numGroups, N, 2]
    // Each group independently produces scale2 rows; group boundaries may cause partial
    // 64-row blocks, so we add 2*numGroups as an upper-bound padding.
    const gert::Shape *groupIndexShape = context->GetOptionalInputShape(INDEX_INPUT_GROUP_INDEX);
    int64_t numGroups = UNKNOWN_DIM_VALUE;
    bool isGroup = false;
    if (groupIndexShape != nullptr) {
        isGroup = true;
        OP_CHECK_IF(groupIndexShape->GetDimNum() != 1,
            OP_LOGE(context->GetNodeName(), "the rank of group_index must be 1, but is %d",
            groupIndexShape->GetDimNum()),
            return ge::GRAPH_FAILED);
        numGroups = groupIndexShape->GetDim(0);
    }
    int64_t scaleM = UNKNOWN_DIM_VALUE;
    if (isGroup && dimM != UNKNOWN_DIM_VALUE && (numGroups != UNKNOWN_DIM_VALUE && numGroups != UNKNOWN_DIM_RANK)) {
        scaleM = (dimM / (BLOCK_SIZE * CONST_2)) + numGroups;
    }
    if ((!isGroup) && (dimM != UNKNOWN_DIM_VALUE)) {
        scaleM = Ops::Base::CeilDiv(dimM, BLOCK_SIZE * CONST_2);
    }
    mxScale2Shape->SetDimNum(CONST_3);
    mxScale2Shape->SetDim(0, scaleM);
    mxScale2Shape->SetDim(1, dimN);
    mxScale2Shape->SetDim(2, CONST_2);
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferShapeForSwigluMxQuantWithDualAxis(gert::InferShapeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForSwigluMxQuantWithDualAxis");

    const gert::Shape *xShape = context->GetInputShape(INDEX_INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape *y1Shape = context->GetOutputShape(INDEX_OUTPUT_Y1);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);

    gert::Shape *mxScale1Shape = context->GetOutputShape(INDEX_OUTPUT_MX_SCALE1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxScale1Shape);

    gert::Shape *y2Shape = context->GetOutputShape(INDEX_OUTPUT_Y2);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);

    gert::Shape *mxScale2Shape = context->GetOutputShape(INDEX_OUTPUT_MX_SCALE2);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxScale2Shape);

    // Handle unknown rank
    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "x shape is UnknownRank, set all output shapes to (-2, )");
        Ops::Base::SetUnknownRank(*y1Shape);
        Ops::Base::SetUnknownRank(*mxScale1Shape);
        Ops::Base::SetUnknownRank(*y2Shape);
        Ops::Base::SetUnknownRank(*mxScale2Shape);
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(ComputeOutShape(context, xShape, y1Shape, y2Shape, mxScale1Shape, mxScale2Shape) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "ComputeOutShape failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSwigluMxQuantWithDualAxis(gert::InferDataTypeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForSwigluMxQuantWithDualAxis");

    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);

    const int64_t *dstDtype = attrsPtr->GetAttrPointer<int64_t>(INDEX_ATTR_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, dstDtype);
    ge::DataType outDtype = static_cast<ge::DataType>(*dstDtype);
    OP_CHECK_IF(std::find(Y_SUPPORT_DTYPE_SET.begin(), Y_SUPPORT_DTYPE_SET.end(), outDtype) ==
        Y_SUPPORT_DTYPE_SET.end(),
        OP_LOGE(context->GetNodeName(),
        "dst_type is illegal, only supports 40(FLOAT4_E2M1), 41(FLOAT4_E1M2), "
        "36(FLOAT8_E4M3FN) or 35(FLOAT8_E5M2). but got %d(%s) please check.",
        *dstDtype, ge::TypeUtils::DataTypeToAscendString(outDtype).GetString()),
        return ge::GRAPH_FAILED);

    context->SetOutputDataType(INDEX_OUTPUT_Y1, outDtype);
    context->SetOutputDataType(INDEX_OUTPUT_MX_SCALE1, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(INDEX_OUTPUT_Y2, outDtype);
    context->SetOutputDataType(INDEX_OUTPUT_MX_SCALE2, ge::DT_FLOAT8_E8M0);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForSwigluMxQuantWithDualAxis");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluMxQuantWithDualAxis)
    .InferShape(InferShapeForSwigluMxQuantWithDualAxis)
    .InferDataType(InferDataTypeForSwigluMxQuantWithDualAxis);
} // namespace ops
