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
 * \file rms_norm_quant_v2_infershape.cpp
 * \brief
 */
#include <utility>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

static constexpr int INPUT_X_IDX = 0;
static constexpr int INPUT_GAMMA_IDX = 1;
static constexpr int INPUT_BETA_IDX = 6;
static constexpr int OUTPUT_Y1_IDX = 0;
static constexpr int OUTPUT_Y2_IDX = 1;
static constexpr int ATTR_INDEX_OF_DST_TYPE = 2;

using namespace ge;

namespace ops {
static ge::graphStatus CheckInt4LastDim(gert::InferShapeContext* context)
{
    auto* attrs = context->GetAttrs();
    const int32_t* dstType = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
    if (dstType == nullptr || static_cast<ge::DataType>(*dstType) != ge::DT_INT4) {
        return ge::GRAPH_SUCCESS;
    }
    const std::pair<int, const char*> inputInfo[] = {
        {INPUT_X_IDX, "x"}, {INPUT_GAMMA_IDX, "gamma"}, {INPUT_BETA_IDX, "beta"}};
    for (const auto& item : inputInfo) {
        const gert::Shape* shape = item.first == INPUT_BETA_IDX ? context->GetOptionalInputShape(item.first) :
                                                                  context->GetInputShape(item.first);
        if (shape == nullptr || Ops::Base::IsUnknownRank(*shape)) {
            continue;
        }
        // scalar 在 tiling 中会被 EnsureNotScalar 归一成 {1}，逻辑末维为 1，同样不满足 INT4 两元素一字节的打包要求
        int64_t lastDim = shape->GetDimNum() == 0 ? 1 : shape->GetDim(shape->GetDimNum() - 1);
        if (lastDim >= 0 && lastDim % 2 != 0) {
            OP_LOGE(context, "The last dimension of %s must be even when dst_type is int4, but got %ld.", item.second,
                    lastDim);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4RmsNormQuantV2(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4RmsNormQuantV2");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    if (CheckInt4LastDim(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // get output shapes
    gert::Shape* y1Shape = context->GetOutputShape(OUTPUT_Y1_IDX);
    gert::Shape* y2Shape = context->GetOutputShape(OUTPUT_Y2_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);
    *y1Shape = *xShape;
    *y2Shape = *xShape;

    OP_LOGD(context, "End to do InferShape4RmsNormQuantV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormQuantV2).InferShape(InferShape4RmsNormQuantV2);
} // namespace ops
