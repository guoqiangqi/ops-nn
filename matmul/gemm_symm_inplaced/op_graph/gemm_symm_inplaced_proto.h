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
 * \file gemm_symm_inplaced_proto.h
 * \brief GemmSymmInplaced IR definition: C = alpha * (A_sym @ B) + beta * C, in-place on C.
 */

#ifndef OPS_GEMM_SYMM_INPLACED_PROTO_H
#define OPS_GEMM_SYMM_INPLACED_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Computes the symmetric-matrix multiply (cublas symm semantics):
 * "C = alpha * (a_sym @ b) + beta * C" with side = "left", producing the
 * dense result in-place on "c". Only the fill_mode triangle of "a" is read;
 * the mirrored triangle may hold arbitrary data (e.g. the untouched region
 * of a fill_mode "up"/"low" GemmSyrk output). \n
 * @par Inputs:
 * Three inputs, including:
 * @li a: The symmetric matrix tensor. Must be one of the following types:
 * float16, bfloat16. The format supports ND. The shape is (m, m) or
 * (..., m, m) with 2 to 6 dims, where the leading "..." axes are batch axes.
 * Only the fill_mode triangle (incl. the diagonal) carries valid data.
 * @li b: The dense matrix tensor. Must be the same type as "a". The format
 * supports ND. The shape is (m, n) or (..., m, n) with the same batch axes
 * as "a".
 * @li c: The in-place input and output (GE aliases the same-name
 * input/output to one device buffer). Must be the same type as "a". The
 * shape is (m, n) or (..., m, n), matching "b".
 *
 * @par Attributes:
 * Five attributes, including:
 * @li alpha: An optional float. Scale factor of the "a_sym @ b" term. Default to be 1.0.
 * @li beta: An optional float. Scale factor of the in-place "c" term. Default to be 1.0.
 * @li side: An optional string. Position of the symmetric matrix: "left"
 * computes "alpha * (a @ b) + beta * c". "right" is reserved and returns an
 * error. Default to be "left".
 * @li fill_mode: An optional string. The triangle of "a" that holds the
 * valid data: "up" (upper, incl. the diagonal) or "low" (lower, incl. the
 * diagonal). Default to be "up".
 * @li op_impl_mode: An optional integer for GemmSymmInplaced.
 * 0x1: default 0x2: high_performance 0x4: high_precision 0x8: super_performance
 * 0x10: support_of_bound_index 0x20: enable_float_32_execution 0x40: enable_hi_float_32_execution. \n
 *
 * @par Outputs:
 * One output, including:
 * c: The in-place dense result, identical to the input "c" tensor.
 * Must be one of the following types: float16, bfloat16. The format supports ND.
 * The shape is (m, n) or (..., m, n). \n
 * Special execution paths: when the reduction axis m of "a" is 0 or alpha is 0,
 * "a_sym @ b" is a zero matrix and the op degrades to the element-wise
 * "C = beta * C"; when n or the product of the batch axes is 0, the op returns
 * directly without launching the kernel.
 */
REG_OP(GemmSymmInplaced)
    .INPUT(a, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(b, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(c, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(c, TensorType({DT_FLOAT16, DT_BF16}))
    .ATTR(alpha, Float, 1.0)
    .ATTR(beta, Float, 1.0)
    .ATTR(side, String, "left")
    .ATTR(fill_mode, String, "up")
    .ATTR(transpose_x1, Bool, false)
    .ATTR(transpose_x2, Bool, false)
    .ATTR(op_impl_mode, Int, 0x1)
    .OP_END_FACTORY_REG(GemmSymmInplaced)
} // namespace ge

#endif // OPS_GEMM_SYMM_INPLACED_PROTO_H
