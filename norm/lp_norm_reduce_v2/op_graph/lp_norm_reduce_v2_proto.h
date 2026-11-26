/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details on how to use this file. You should have received a copy of the License
 * along with this program. If not, refer to the CANN Open Software License Agreement Version 2.0 for more details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file lp_norm_reduce_v2_proto.h
 * \brief LpNormReduceV2 GE IR 原型定义（graph mode）。仓级合并原型
 *        common/inc/op_graph/op_nn_proto_extend.h 亦含同名 REG_OP，
 *        二者由 OPS_PROTO_DEF_LPNORMREDUCEV2 宏互斥（先包含者优先）。
 */

#ifndef OPS_NORM_LP_NORM_REDUCE_V2_PROTO_H_
#define OPS_NORM_LP_NORM_REDUCE_V2_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Computes the reduction stage of the Lp norm: takes the absolute value of "x"
 * elementwise and reduces the power sum of |x| ^ p along the "axes". The final 1/p-th
 * power is not taken by this operator. A complete Lp norm is obtained by concatenating
 * this operator with LpNormUpdateV2. The attribute "p" supports positive infinity,
 * negative infinity, zero, one and any finite float value, which is the key difference
 * from LpNormReduce.

 * @par Inputs:
 * x: A ND tensor of dtype float16, bfloat16, float32. The rank of "x" ranges from 0 to 8
 * and the total number of elements must not exceed 2 ^ 31 - 1.
 *
 * @par Attributes:
 * @li p: An optional float32, indicates the order of the norm. Supports positive infinity,
 * negative infinity and any finite float value. NaN is not supported. Default is 2.0.
 * @li axes: ListInt, an optional attribute, indicates dimensions over which to compute the
 * norm. Default is {}, meaning all axes will be computed.
 * @li keepdim: An optional bool. If set to true, the reduced dimensions are retained in the
 * result as dimensions with size one. Default is false.
 * @li epsilon: An optional float, reserved parameter, not used in this operator. It is
 * consumed by LpNormUpdateV2. Default is 1e-12.
 *
 * @par Outputs:
 * y: A ND tensor with the same dtype as "x". The shape of "y" depends on "axes" and
 * "keepdim". When "axes" is empty and "keepdim" is false, "y" is a 0-dimensional scalar.
 *
 * @attention Constraints:
 * @li This operator is only supported on Ascend 950PR&950DT products.
 * @li NaN values in "x" are not filtered. A NaN element propagates to the reduction
 * result (counted as a non-zero element when "p" is 0).
 * @li When "p" is an integer in [2, 15], the intermediate power |x| ^ p may exceed the
 * float32 maximum and become infinity. No saturation protection is performed.
 * @li When "p" is negative and the reduction domain contains zero elements, the reduction
 * result is infinity.
 * @li When the reduction domain is empty, the output is 0 for finite "p". A zero-length
 * dimension on a non-reduced axis produces an empty output tensor.
 *
 * @par Third-party framework compatibility
 * @li Compatible with the reduction stage of the PyTorch operator torch.linalg.vector_norm
 * (the final 1/p-th power is not taken).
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
