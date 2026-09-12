/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gemm_syrk_proto.h
 * \brief GemmSyrk IR definition: C = alpha * (A @ A^T) + beta * C, in-place on C.
 */

#ifndef OPS_GEMM_SYRK_PROTO_H
#define OPS_GEMM_SYRK_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
REG_OP(GemmSyrk)
    .INPUT(a, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(c, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(c, TensorType({DT_FLOAT16, DT_BF16}))
    .ATTR(alpha, Float, 1.0)
    .ATTR(beta, Float, 1.0)
    .ATTR(transpose_x, Bool, false)
    .ATTR(fill_mode, String, "full")
    .OP_END_FACTORY_REG(GemmSyrk)
} // namespace ge

#endif // OPS_GEMM_SYRK_PROTO_H
