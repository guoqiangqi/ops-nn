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
 * \brief LpNormReduceV2 图模式算子原型定义（GEIR）
 *
 * 原型声明与本仓公共扩展头 common/inc/op_graph/op_nn_proto_extend.h 的
 * REG_OP(LpNormReduceV2) 同签名（canndev 历史交付）。按算子目录优先原则，
 * scripts/util/merge_proto.py 合并原型时先收集本文件、再跳过公共头中的
 * 同名定义（`if op_name in ops: continue`），因此图模式原型由本算子目录
 * 独立承载；宏保护用于与 canndev math_ops.h 同名副本双仓共存时去重
 * （V1 lp_norm_reduce_proto.h 同款机制）。
 */
#ifndef OPS_NORM_LP_NORM_REDUCE_V2_PROTO_H_
#define OPS_NORM_LP_NORM_REDUCE_V2_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Computes LpNormReduceV2（Lp 范数两步计算的归约段）.
 *
 * @par Inputs:
 * x: A ND tensor of type float16, bfloat16, float32.
 *
 * @par Attributes:
 * @li p: An optional float, "inf"/-2147483648.0 or 2147483647.0 encoding, default value is 2.0.
 * p == 0 counts non-zero elements; p == inf encoding takes max|x|; p == -inf encoding takes min|x|.
 * @li axes: ListInt, an optional attribute, indicates dimensions over which the norm is computed.
 * Default is {}, meaning all axes will be computed. Negative axis folds by +rank(x).
 * @li keepdim: An optional bool. If set to true, the reduced dimensions are retained in the
 * result as dimensions with size one. Default is false.
 * @li epsilon: An optional float. Not used in the reduce stage (kept for LpNormUpdateV2 family
 * signature alignment). Default is 1e-12.
 *
 * @par Outputs:
 * y: A ND tensor has the same dtype as "x". The shape of "y" is depending on "axes" and "keepdim".
 *
 * @par Third-party framework compatibility
 * Compatible with the Pytorch operator LpNormReduce.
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
