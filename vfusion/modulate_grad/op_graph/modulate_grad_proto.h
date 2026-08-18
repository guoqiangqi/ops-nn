/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not make this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MODULATE_GRAD_PROTO_H_
#define MODULATE_GRAD_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(ModulateGrad)
    .INPUT(grad_Output, ge::TensorType::ALL())
    .INPUT(Input, ge::TensorType::ALL())
    .OPTIONAL_INPUT(Scale, ge::TensorType::ALL())
    .OPTIONAL_INPUT(Shift, ge::TensorType::ALL())
    .OUTPUT(grad_input, ge::TensorType::ALL())
    .OUTPUT(grad_scale, ge::TensorType::ALL())
    .OUTPUT(grad_shift, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(ModulateGrad);

}

#endif
