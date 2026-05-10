/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */

/*!
 * \file foreach_expm1_infershape.cpp
 * \brief Infershape and dtype inference for ForeachExpm1
 */

#include "log/log.h"
#include "error_util.h"
#include "register/op_impl_registry.h"
#include "runtime/infer_shape_context.h"
#include "runtime/storage_shape.h"
#include "../../foreach_utils/op_host/common_dtype.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ForeachExpm1(gert::InferShapeContext* context)
{
    uint32_t outputNum = context->GetComputeNodeOutputNum();
    const auto inputInfo = context->GetIrInputInstanceInfo(0);
    if (inputInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (inputInfo->GetInstanceNum() != outputNum) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < inputInfo->GetInstanceNum(); i++) {
        auto xShape = context->GetDynamicInputShape(0, i);
        auto yShape = context->GetOutputShape(i);
        if ((xShape == nullptr) || (yShape == nullptr)) {
            return ge::GRAPH_FAILED;
        }
        *yShape = *xShape;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ForeachExpm1(gert::InferDataTypeContext* context)
{
    uint32_t outputNum = context->GetComputeNodeOutputNum();
    const auto inputInfo = context->GetIrInputInstanceInfo(0);
    if (inputInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (inputInfo->GetInstanceNum() != outputNum) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < inputInfo->GetInstanceNum(); i++) {
        auto xDtype = context->GetDynamicInputDataType(0, i);
        context->SetOutputDataType(i, xDtype);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ForeachExpm1)
    .InferShape(InferShape4ForeachExpm1)
    .InferDataType(InferDataType4ForeachExpm1);

} // namespace ops