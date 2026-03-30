/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file histogram_v2_graph_infer.cpp
 * \brief histogram_v2 operater graph infer resource
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {

static ge::graphStatus HistogramV2InferDataTypeFunc(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do HistogramV2InferDataTypeFunc");

    auto inputDtype = context->GetInputDataType(0);
    OP_LOGD(context, "x dtype: %s", Ops::Base::ToString(inputDtype).c_str());

    // Default to int32 output; only ascend950 with is_out_dtype_int32=false and fp16/fp32 input uses float32 output.
    // The graph infer cannot query the target SoC, so we respect the attr value directly.
    // If is_out_dtype_int32 is false and input is fp16/fp32, output is float32; otherwise int32.
    auto attrs = context->GetAttrs();
    bool isOutInt32 = true;
    if (attrs != nullptr) {
        const bool* ptr = attrs->GetAttrPointer<bool>(1); // index 1: is_out_dtype_int32
        if (ptr != nullptr) {
            isOutInt32 = *ptr;
        }
    }

    ge::DataType outDtype = ge::DT_INT32;
    if (!isOutInt32 && (inputDtype == ge::DT_FLOAT || inputDtype == ge::DT_FLOAT16)) {
        outDtype = ge::DT_FLOAT;
    }

    OP_LOGD(context, "befer set y dtype: %s", Ops::Base::ToString(context->GetOutputDataType(0)).c_str());
    context->SetOutputDataType(0, outDtype);
    OP_LOGD(context, "after set y dtype: %s", Ops::Base::ToString(context->GetOutputDataType(0)).c_str());
    OP_LOGD(context, "End to do HistogramV2InferDataTypeFunc end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(HistogramV2).InferDataType(HistogramV2InferDataTypeFunc);

}; // namespace ops