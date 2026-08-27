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
 * \file apply_came_part3_proto.h
 * \brief ApplyCamePart3 graph prototype.
 */
#ifndef OPS_NN_APPLY_CAME_PART3_PROTO_H_
#define OPS_NN_APPLY_CAME_PART3_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Computes the third stage of the CAME optimizer.
 *
 * @par Inputs:
 * @li u: A rank-2 float32 tensor with shape [N, M].
 * @li m: A rank-2 tensor with shape [N, M], supporting float16, float32, or bfloat16.
 * @li eps: A float32 tensor with shape [1].
 * @li beta1: A float32 tensor with shape [1].
 * @li clip_threshold: A float32 tensor with shape [1].
 * @li sum_square_u: A float32 tensor with shape [1].
 * @li global_shape: An optional int64 tensor with shape [2], containing [N, M] used by clipping.
 *
 * @par Attributes:
 * @li use_first_moment: A Bool. If true, writes the updated first moment to m. Defaults to false.
 *
 * @par Outputs:
 * @li m: A tensor with the same shape and dtype as input m. When use_first_moment is false, it equals input m.
 * @li sum_u_r: A float32 tensor with shape [N].
 * @li sum_u_c: A float32 tensor with shape [M].
 * @li sum_u_rc: A float32 tensor with shape [1].
 */
#ifndef OPS_PROTO_DEF_APPLYCAMEPART3
#define OPS_PROTO_DEF_APPLYCAMEPART3
REG_OP(ApplyCamePart3)
    .INPUT(u, TensorType({DT_FLOAT}))
    .INPUT(m, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(eps, TensorType({DT_FLOAT}))
    .INPUT(beta1, TensorType({DT_FLOAT}))
    .INPUT(clip_threshold, TensorType({DT_FLOAT}))
    .INPUT(sum_square_u, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(global_shape, TensorType({DT_INT64}))
    .OUTPUT(m, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(sum_u_r, TensorType({DT_FLOAT}))
    .OUTPUT(sum_u_c, TensorType({DT_FLOAT}))
    .OUTPUT(sum_u_rc, TensorType({DT_FLOAT}))
    .ATTR(use_first_moment, Bool, false)
    .OP_END_FACTORY_REG(ApplyCamePart3)
#endif // OPS_PROTO_DEF_APPLYCAMEPART3
} // namespace ge

#endif // OPS_NN_APPLY_CAME_PART3_PROTO_H_
