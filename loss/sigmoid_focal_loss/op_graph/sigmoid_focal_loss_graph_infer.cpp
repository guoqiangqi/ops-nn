/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferDataTypeForSigmoidFocalLoss(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType pred = context->GetInputDataType(0);
    const ge::DataType target = context->GetInputDataType(1);
    const ge::DataType weight = context->GetInputDataType(2);
    if ((pred != ge::DT_FLOAT16 && pred != ge::DT_FLOAT) || target != ge::DT_INT32 ||
        (weight != ge::DT_UNDEFINED && weight != pred)) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, pred);
}

IMPL_OP(SigmoidFocalLoss).InferDataType(InferDataTypeForSigmoidFocalLoss);
} // namespace ops
