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
 * \file quant_batch_matmul_v4_graph_infer.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferDataTypeQuantBatchMatmulV4(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeQuantBatchMatmulV4");
    if (context == nullptr || context->GetAttrs() == nullptr) {
        OP_LOGE("QuantBatchMatmulV4", "[InferDataType] context or attrs is null.");
        return ge::GRAPH_FAILED;
    }
    const int64_t* dtype_num = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    if (dtype_num == nullptr) {
        OP_LOGE("QuantBatchMatmulV4", "[InferDataType] dtype attr is null.");
        return ge::GRAPH_FAILED;
    }
    ge::DataType out_dtype = static_cast<ge::DataType>(*dtype_num);
    if (out_dtype != ge::DT_FLOAT16 && out_dtype != ge::DT_BF16) {
        OP_LOGE("QuantBatchMatmulV4", "[InferDataType] dtype attr value not in supported set.");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, out_dtype) != ge::GRAPH_SUCCESS) {
        OP_LOGE("QuantBatchMatmulV4", "[InferDataType] set output dtype failed.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeQuantBatchMatmulV4");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QuantBatchMatmulV4).InferDataType(InferDataTypeQuantBatchMatmulV4);
} // namespace ops
