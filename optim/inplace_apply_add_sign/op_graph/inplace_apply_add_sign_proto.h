/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_apply_add_sign_proto.h
 * \brief inplace_apply_add_sign proto head file
 */
#ifndef INPLACE_APPLY_ADD_SIGN_PROTO_H
#define INPLACE_APPLY_ADD_SIGN_PROTO_H

// operator_reg.h: provides REG_OP, TensorType, INPUT, OUTPUT, ATTR, OP_END_FACTORY_REG.
#include "graph/operator_reg.h"

namespace ge {

// REG_OP registers a GE IR node type named "InplaceApplyAddSign".
//   .INPUT(<name>, TensorType({...})): named input with supported dtypes.
//   .OUTPUT(<name>, TensorType({...})): named output with supported dtypes.
//   .ATTR(<name>, Bool, <default>): boolean attribute with default value.
//   .OP_END_FACTORY_REG(<name>): completes factory registration.
REG_OP(InplaceApplyAddSign)
    .INPUT(var, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(m, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(lr, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(alpha, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(sign_decay, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(beta, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(grad, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(var, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(m, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(InplaceApplyAddSign)
}

#endif
