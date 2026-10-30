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
#include "op_common/op_host/infershape_elewise_util.h"

namespace ops {

static ge::graphStatus InferShape4Sigmoid(gert::InferShapeContext* context)
{
    return Ops::Base::InferShape4Elewise(context);
}

static gert::OpImplRegisterV2 sigmoid_v2_infershape_reg = gert::OpImplRegisterV2("Sigmoid").InferShape(
    InferShape4Sigmoid);
// was: IMPL_OP_INFERSHAPE(Sigmoid).InferShape(InferShape4Sigmoid); — static避免与sigmoid目录注册符号撞名(multiple
// definition)
} // namespace ops
