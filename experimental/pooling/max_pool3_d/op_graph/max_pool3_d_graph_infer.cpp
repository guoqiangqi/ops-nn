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
#include "log/log.h"

namespace ops {
using namespace ge;

constexpr int64_t INDEX_ZERO = 0;
constexpr const char* OP_NAME = "MaxPool3D";

static ge::graphStatus InferDataTypeMaxPool3D(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "InferDataType context is nullptr.");
        return GRAPH_FAILED;
    }
    const ge::DataType xDtype = context->GetInputDataType(INDEX_ZERO);
    context->SetOutputDataType(INDEX_ZERO, xDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP(MaxPool3D).InferDataType(InferDataTypeMaxPool3D);

} // namespace ops
