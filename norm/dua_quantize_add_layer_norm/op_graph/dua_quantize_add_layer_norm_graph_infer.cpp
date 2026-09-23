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
 * \file dua_quantize_add_layer_norm_graph_infer.cpp
 * \brief Graph-level data type inference for DuaQuantizeAddLayerNorm
 */
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

// 输入序：x1(0) x2(1) gamma(2) beta(3) bias(4) scales1(5) scales2(6) zero_points1(7) zero_points2(8)
// 输出序：y1(0) y2(1) x(2)
static ge::graphStatus InferDataTypeForDuaQuantizeAddLayerNorm(gert::InferDataTypeContext* context)
{
    const ge::DataType x1DataType = context->GetInputDataType(0);
    // y1/y2 固定 INT8（dtype 属性当前未生效）；x 随 x1
    context->SetOutputDataType(0, ge::DT_INT8);      // y1
    context->SetOutputDataType(1, ge::DT_INT8);      // y2
    context->SetOutputDataType(2, x1DataType);       // x
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(DuaQuantizeAddLayerNorm).InferDataType(InferDataTypeForDuaQuantizeAddLayerNorm);

} // namespace ops
