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
 * \file in_training_reduce_grad_graph_infer.cpp
 * \brief INTrainingReduceGrad 算子图层数据类型推导
 *
 * 对齐 spec.yaml dtype_rule（pd_x.dtype = dy.dtype）+ 异常类 dtype 校验：
 *   1. dy ∈ {fp16, fp32}；2. x == dy；3. variance/mean/res_gamma/res_beta/gamma 均为 fp32
 */

#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

// ---------------------------------------------------------------------------
// InferDataTypeForINTrainingReduceGrad(context) — data type inference callback
//
// 校验失败返回 GRAPH_FAILED（不推导输出 dtype），任一校验点与 tiling 侧
// ValidateDtype 保持一致：
//   1. dy dtype 白名单 {float16, float32}
//   2. x dtype 与 dy 一致
//   3. variance/mean/res_gamma/res_beta/gamma 必须全部 float32
//   4. pd_x.dtype = dy.dtype（spec outputs.pd_x.dtype_rule，无 promotion）
//
// ---------------------------------------------------------------------------
static ge::graphStatus InferDataTypeForINTrainingReduceGrad(gert::InferDataTypeContext* context)
{
    const ge::DataType dyDtype = context->GetInputDataType(0);
    if (dyDtype != ge::DT_FLOAT16 && dyDtype != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDataType(1) != dyDtype) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 2U; i < 7U; ++i) {
        if (context->GetInputDataType(i) != ge::DT_FLOAT) {
            return ge::GRAPH_FAILED;
        }
    }
    if (context->SetOutputDataType(0, dyDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(INTrainingReduceGrad).InferDataType(InferDataTypeForINTrainingReduceGrad);
} // namespace ops
