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
 * \file fast_hadamard_dynamic_quant_infershape.cpp
 * \brief
*/
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t X_IDX = 0;
static constexpr int64_t Y_IDX = 0;
static constexpr int64_t SCALES_IDX = 1;

static ge::graphStatus InferShapeFastHadamardDynamicQuant(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    const gert::Shape* xShape = context->GetInputShape(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* scalesShape = context->GetOutputShape(SCALES_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, scalesShape);

    size_t dimNum = xShape->GetDimNum();
    OP_CHECK_IF(dimNum == 0, OP_LOGE(context, "x rank is 0"), return ge::GRAPH_FAILED);

    // y: packed int4 (two values per int8 byte): same rank, last dim halved.
    *yShape = *xShape;
    int64_t fullN = xShape->GetDim(dimNum - 1);
    yShape->SetDim(dimNum - 1, fullN / 2);

    // row_scales: one fp32 per row = numel(x) / fullN.
    int64_t batch = 1;
    for (size_t i = 0; i + 1 < dimNum; ++i) {
        batch *= xShape->GetDim(i);
    }
    scalesShape->SetDimNum(1);
    scalesShape->SetDim(0, batch);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FastHadamardDynamicQuant).InferShape(InferShapeFastHadamardDynamicQuant);
} // namespace ops
