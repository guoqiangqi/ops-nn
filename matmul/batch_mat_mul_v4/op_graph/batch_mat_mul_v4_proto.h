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
 * \file batch_mat_mul_v4_proto.h
 * \brief
 */
#ifndef OPS_MATMUL_BATCH_MAT_MUL_V4_PROTO_H_
#define OPS_MATMUL_BATCH_MAT_MUL_V4_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Multiplies matrix "x1" by matrix "x2", producing "x1 @ x2".
 *
 * @par Attributes:
 * @li adj_x1: If true, transposes the last two dimensions of x1.
 * @li adj_x2: If true, transposes the last two dimensions of x2.
 * @li offset_x: An optional integer for quantized BatchMatMulV4.
 * @li opImplMode: Execution mode. BatchMatMulV4 supports 0x1 (default),
 * 0x4 (high precision), and 0x40 (HF32).
 */
REG_OP(BatchMatMulV4)
    .INPUT(x1, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(x2, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(offset_w, TensorType({DT_INT8, DT_INT4}))
    .ATTR(adj_x1, Bool, false)
    .ATTR(adj_x2, Bool, false)
    .ATTR(offset_x, Int, 0)
    .ATTR(opImplMode, Int, 0x1)
    .OP_END_FACTORY_REG(BatchMatMulV4)
} // namespace ge

#endif // OPS_MATMUL_BATCH_MAT_MUL_V4_PROTO_H_
