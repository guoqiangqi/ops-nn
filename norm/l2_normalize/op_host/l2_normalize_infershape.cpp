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
 * \file l2_normalize_infershape.cpp
 * \brief L2Normalize infershape: y has the shape of x (one-in-one-out pass-through, matching the
 *        ascend910b baseline). This copy does not itself advertise public dynamic-rank support.
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
static constexpr size_t INPUT_X_IDX = 0;
static constexpr size_t OUTPUT_Y_IDX = 0;

static ge::graphStatus InferShape4L2Normalize(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "Begin to do InferShape4L2Normalize.");
    const gert::Shape* xShape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    *yShape = *xShape;
    OP_LOGD(context, "End to do InferShape4L2Normalize.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(L2Normalize).InferShape(InferShape4L2Normalize);
} // namespace ops
