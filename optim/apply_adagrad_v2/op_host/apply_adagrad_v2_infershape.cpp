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
 * \file apply_adagrad_v2_infershape.cpp
 * \brief ApplyAdagradV2 infershape.
 */

#include "util/shape_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ApplyAdagradV2(gert::InferShapeContext* context)
{
    constexpr size_t inputVarIdx = 0;
    constexpr size_t outputVarIdx = 0;
    auto inShape = context->GetInputShape(inputVarIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    auto outShape = context->GetOutputShape(outputVarIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *inShape;

    OP_LOGI(context->GetNodeName(), "[InferShape] output0 shape=%s",
            Ops::Base::ToString(*outShape).c_str());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdagradV2).InferShape(InferShape4ApplyAdagradV2);

} // namespace ops
