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
 * \file rms_norm_graph_infer.cpp
 * \brief RmsNorm graph data type inference implementation.
 */

#include <cstddef>

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t INPUT_X_INDEX = 0U;
constexpr size_t OUTPUT_Y_INDEX = 0U;
constexpr size_t OUTPUT_RSTD_INDEX = 1U;
} // namespace

static ge::graphStatus InferDataType4RmsNorm(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4RmsNorm");
    if (context->SetOutputDataType(OUTPUT_Y_INDEX, context->GetInputDataType(INPUT_X_INDEX)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set the data type of output y.");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(OUTPUT_RSTD_INDEX, ge::DT_FLOAT) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "Failed to set the data type of output rstd.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4RmsNorm");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(RmsNorm).InferDataType(InferDataType4RmsNorm);
} // namespace ops
