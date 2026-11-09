/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {

static ge::graphStatus InferShape4FusedMulApplyMomentum(gert::InferShapeContext* context)
{
    auto in_var_shape = context->GetInputShape(0);
    auto in_accum_shape = context->GetInputShape(1);
    auto out_var_shape = context->GetOutputShape(0);
    auto out_accum_shape = context->GetOutputShape(1);
    if (in_var_shape == nullptr || in_accum_shape == nullptr || out_var_shape == nullptr ||
        out_accum_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *out_var_shape = *in_var_shape;
    *out_accum_shape = *in_accum_shape;
    OP_LOGI(context->GetNodeName(), "[InferShape] out_var shape=%s, out_accum shape=%s",
            Ops::Base::ToString(*out_var_shape).c_str(), Ops::Base::ToString(*out_accum_shape).c_str());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedMulApplyKerasMomentum).InferShape(InferShape4FusedMulApplyMomentum);

} // namespace ops
