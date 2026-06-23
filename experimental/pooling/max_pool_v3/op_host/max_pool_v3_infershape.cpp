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
 * \file max_pool_v3_infer.cpp
 * \brief max_pool_v3 shape and data type inference
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t UNKNOWN_DIM_VALUE = -1LL;
static constexpr int64_t UNKNOWN_RANK_DIM_VALUE = -2LL;
static constexpr size_t INDEX_KSIZE = 0;
static constexpr size_t INDEX_STRIDES = 1;
static constexpr size_t INDEX_PADS = 2;
static constexpr size_t INDEX_CEIL_MODE = 3;
static constexpr size_t SHAPE_4D_SIZE = 4;
static constexpr size_t PAD_TOP = 0;
static constexpr size_t PAD_BOTTOM = 1;
static constexpr size_t PAD_LEFT = 2;
static constexpr size_t PAD_RIGHT = 3;

// Integer division rounding to -Infinity
static inline int64_t DivRtn(int64_t x, int64_t y)
{
    int64_t q = x / y;
    int64_t r = x % y;
    if ((r != 0) && ((r < 0) != (y < 0))) {
        --q;
    }
    return q;
}

// Calculate output dimension for one spatial axis
// output = floor((dim_size + pad_before + pad_after - ksize + (ceil_mode ? stride - 1 : 0)) / stride) + 1
static inline int64_t CalculateUpdateDim(
    int64_t ksize, int64_t padL, int64_t padR, int64_t stride, bool ceil_mode, int64_t& dim_size)
{
    if (dim_size == UNKNOWN_DIM_VALUE) {
        return UNKNOWN_DIM_VALUE;
    }
    int64_t outputSize = DivRtn(dim_size + padL + padR - ksize + (ceil_mode ? stride - 1 : 0), stride) + 1;
    if (ceil_mode) {
        // Clamp: if the last pooling window starts beyond the input + padL, reduce output size
        if ((outputSize - 1) * stride >= dim_size + padL) {
            --outputSize;
        }
    }
    return outputSize;
}

static ge::graphStatus InferShapeMaxPoolV3(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeMaxPoolV3");
    const char* opName = "MaxPoolV3";

    auto inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    auto outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    // Handle unknown rank or insufficient dims
    if (inShape->GetDimNum() < SHAPE_4D_SIZE) {
        outShape->SetDimNum(SHAPE_4D_SIZE);
        for (size_t i = 0; i < SHAPE_4D_SIZE; i++) {
            outShape->SetDim(i, UNKNOWN_DIM_VALUE);
        }
        OP_LOGD(context->GetNodeName(), "End InferShapeMaxPoolV3: unknown rank");
        return GRAPH_SUCCESS;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // Get ksize (required)
    auto ksize = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_KSIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksize);
    if (ksize->GetSize() != SHAPE_4D_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName, "Length of ksize", std::to_string(ksize->GetSize()).c_str(), "4");
        return GRAPH_FAILED;
    }
    auto ksizeData = static_cast<const int64_t*>(ksize->GetData());

    // Get strides (required)
    auto strides = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_STRIDES);
    OP_CHECK_NULL_WITH_CONTEXT(context, strides);
    if (strides->GetSize() != SHAPE_4D_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName, "Length of strides", std::to_string(strides->GetSize()).c_str(), "4");
        return GRAPH_FAILED;
    }
    auto stridesData = static_cast<const int64_t*>(strides->GetData());

    // Get pads (optional, default {0,0,0,0})
    auto pads = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_PADS);
    OP_CHECK_NULL_WITH_CONTEXT(context, pads);
    if (pads->GetSize() != SHAPE_4D_SIZE) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName, "Length of pads", std::to_string(pads->GetSize()).c_str(), "4");
        return GRAPH_FAILED;
    }
    auto padsData = static_cast<const int64_t*>(pads->GetData());

    // Get ceil_mode (optional, default false)
    auto ceilMode = attrs->GetAttrPointer<bool>(INDEX_CEIL_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, ceilMode);

    // Copy input shape as base
    *outShape = *inShape;

    // NCHW format: h_dim=2, w_dim=3 for 4D input
    size_t hDim = 2;
    size_t wDim = 3;

    if (stridesData[hDim] <= 0 || stridesData[wDim] <= 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "strides[h,w]",
            (std::to_string(stridesData[hDim]) + ", " + std::to_string(stridesData[wDim])).c_str(),
            "strides must be greater than 0");
        return GRAPH_FAILED;
    }

    // Update H dimension
    int64_t dimSize = inShape->GetDim(hDim);
    dimSize = CalculateUpdateDim(ksizeData[hDim], padsData[PAD_TOP], padsData[PAD_BOTTOM],
                                  stridesData[hDim], *ceilMode, dimSize);
    outShape->SetDim(hDim, dimSize);

    // Update W dimension
    dimSize = inShape->GetDim(wDim);
    dimSize = CalculateUpdateDim(ksizeData[wDim], padsData[PAD_LEFT], padsData[PAD_RIGHT],
                                  stridesData[wDim], *ceilMode, dimSize);
    outShape->SetDim(wDim, dimSize);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeMaxPoolV3");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDtypeMaxPoolV3(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "MaxPoolV3 InferDtype enter");
    auto inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    OP_LOGD(context->GetNodeName(), "MaxPoolV3 InferDtype end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPoolV3).InferShape(InferShapeMaxPoolV3).InferDataType(InferDtypeMaxPoolV3);
} // namespace ops
