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
 * \file lp_norm_reduce_v2_proto.h
 * \brief LpNormReduceV2 proto header file
 */
#ifndef OPS_NORM_LP_NORM_REDUCE_V2_PROTO_H_
#define OPS_NORM_LP_NORM_REDUCE_V2_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief
 * Computes the reduction stage of the Lp norm, that is, the sum of |x| ^ p
 * over the axes specified by "axes". The value of "p" selects the reduction:
 * 0 counts the non-zero elements, the positive and negative infinity
 * encodings take the maximum and minimum of |x| respectively, and other
 * finite orders (including negative and non-integer orders) compute the
 * power sum. This operator does not take the 1/p-th root and does not add
 * "epsilon"; chain it with LpNormUpdateV2 to obtain the complete Lp norm.
 *
 * @par Inputs
 * x: A required ND tensor of dtype float16, bfloat16, or float32, with a
 * rank in the range [0, 8].
 *
 * @par Attributes
 * @li p: An optional float specifying the order of the norm. Defaults to 2.0.
 * A float attribute cannot carry infinity reliably, so 2147483647.0 encodes
 * positive infinity (max |x|) and -2147483648.0 encodes negative infinity
 * (min |x|); 0 counts the non-zero elements; other finite values, including
 * negative and non-integer orders, compute the sum of |x| ^ p.
 * @li axes: An optional ListInt specifying the dimensions to reduce. Defaults
 * to {}. An empty list means all axes are reduced; values must be in
 * [-rank(x), rank(x)); a negative axis is folded by adding rank(x); duplicate
 * axes are deduplicated by first occurrence.
 * @li keepdim: An optional bool specifying whether the reduced dimensions are
 * retained. If true, they are retained with size one; if false, they are
 * removed. Defaults to false.
 * @li epsilon: Reserved. It is not used in the reduction stage and is kept
 * for signature alignment with the LpNormUpdateV2 family. Defaults to 1e-12.
 *
 * @par Outputs
 * y: A tensor of the same dtype as "x", in ND format. The shape is derived
 * from the shape of "x" together with "axes" and "keepdim"; when all axes
 * are reduced with "keepdim" set to false, the output is a zero-dimensional
 * scalar.
 *
 * @attention Constraints
 * @li This operator outputs only the reduction result. To obtain the complete
 * Lp norm, chain it with the LpNormUpdateV2 operator.
 * @li A reduction axis of zero length is rejected, because max and min have
 * no unit element. A zero-length non-reduction axis is supported and
 * produces an empty output.
 * @li For float16 and bfloat16 inputs, the absolute value, the power, and the
 * accumulation are performed in float32, and the result is converted back to
 * the input dtype.
 * @li Ascend 950PR&950DT products: arbitrary axis sets are supported,
 * including non-contiguous axes (for example, {0, 2}), within the rank limit.
 *
 * @par Third-party framework compatibility
 * Compatible with the PyTorch operator LpNormReduce.
 */
#ifndef OPS_PROTO_DEF_LPNORMREDUCEV2
#define OPS_PROTO_DEF_LPNORMREDUCEV2
REG_OP(LpNormReduceV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Float, 2.0)
    .ATTR(axes, ListInt, {})
    .ATTR(keepdim, Bool, false)
    .ATTR(epsilon, Float, 1e-12f)
    .OP_END_FACTORY_REG(LpNormReduceV2)
#endif // OPS_PROTO_DEF_LPNORMREDUCEV2
} // namespace ge

#endif // OPS_NORM_LP_NORM_REDUCE_V2_PROTO_H_
