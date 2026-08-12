/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file nonzero_v1_infershape.cpp
 * \brief NonZero shape inference — output shape [num_nonzero, ndim] is dynamic
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeNonzeroV1(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeNonzeroV1");

    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // Output: [-1, ndim] — first dim is data-dependent (num_nonzero)
    int64_t ndim = static_cast<int64_t>(xShape->GetDimNum());
    yShape->SetDimNum(2);
    yShape->SetDim(0, -1);
    yShape->SetDim(1, ndim);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeNonzeroV1");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(NonzeroV1).InferShape(InferShapeNonzeroV1);
} // namespace ops
