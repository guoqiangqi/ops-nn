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
 * \file rms_norm_s_dynamic_mx_quant_infershape.cpp
 * \brief RmsNormSDynamicMxQuant InferShape
 *   y.shape = x.shape (stored as mxfp8, byte count = numElements)
 *   mxscale.shape = x.shape[:-2] + [ceil(ceil(headNum * headDim / 32) / 2), 2]
 *     - last two dims are (nMxBlockHalf, 2)，保证 mxscale 在 mx-block 维度上 2 对齐
 *     - rank = input rank (原来是 rank-1，现在末尾多一维固定 2)
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"

using namespace ge;

namespace ops {

constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t OUTPUT_SCALE_INDEX = 1;
constexpr size_t ATTR_DST_DTYPE_INDEX = 3;
constexpr size_t INPUT_MAX_DIM_NUM = 7;

static ge::graphStatus InferShapeForRmsNormSDynamicMxQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin InferShape for RmsNormSDynamicMxQuant");

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    size_t dimNum = xShape->GetDimNum();
    OP_CHECK_IF(
        dimNum < 2 || dimNum > INPUT_MAX_DIM_NUM,
        OP_LOGE(context, "Input x rank[%lu] should be in [2, 7].", dimNum),
        return ge::GRAPH_FAILED);

    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    gert::Shape* mxScaleShape = context->GetOutputShape(OUTPUT_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxScaleShape);

    // y.shape = x.shape
    *yShape = *xShape;

    // mxscale.shape = x.shape[:-2] + [ceil(ceil(headNum * headDim / 32) / 2), 2]
    // 末尾固定一维 2，保证 mx-block 维度按 2 对齐（pair 存储）
    int64_t headNum = xShape->GetDim(dimNum - 2);
    int64_t headDim = xShape->GetDim(dimNum - 1);

    mxScaleShape->SetDimNum(0);
    for (size_t i = 0; i < dimNum - 2; i++) {
        mxScaleShape->AppendDim(xShape->GetDim(i));
    }

    if (headNum < 0 || headDim < 0) {
        mxScaleShape->AppendDim(-1);  // unknown (pair count)
    } else {
        int64_t nMxBlock = Ops::Base::CeilDiv(headNum * headDim, MX_BLOCK_SIZE);
        int64_t nMxBlockHalf = (nMxBlock + 1) / 2;  // ceil(n/2)
        mxScaleShape->AppendDim(nMxBlockHalf);
    }
    // 末尾固定 2（即使 unknown 也是 2）
    mxScaleShape->AppendDim(2);

    OP_LOGD(context, "End InferShape for RmsNormSDynamicMxQuant");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForRmsNormSDynamicMxQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin InferDataType for RmsNormSDynamicMxQuant");

    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);

    const int64_t* dstDtype = attrsPtr->GetAttrPointer<int64_t>(ATTR_DST_DTYPE_INDEX);
    ge::DataType outDtype = (dstDtype != nullptr) ? static_cast<ge::DataType>(*dstDtype) : ge::DT_FLOAT8_E4M3FN;

    context->SetOutputDataType(OUTPUT_Y_INDEX, outDtype);
    context->SetOutputDataType(OUTPUT_SCALE_INDEX, ge::DT_FLOAT8_E8M0);

    OP_LOGD(context, "End InferDataType for RmsNormSDynamicMxQuant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormSDynamicMxQuant)
    .InferShape(InferShapeForRmsNormSDynamicMxQuant)
    .InferDataType(InferDataTypeForRmsNormSDynamicMxQuant);
} // namespace ops
