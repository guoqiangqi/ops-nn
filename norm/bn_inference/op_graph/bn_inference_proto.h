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
 * \file bn_inference_proto.h
 * \brief BNInference graph prototype.
 */
#ifndef OPS_NORM_BN_INFERENCE_PROTO_H_
#define OPS_NORM_BN_INFERENCE_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Performs inference batch normalization on a 4-D or 5-D tensor.
 *
 * @par Inputs:
 * @li x: A 4-D NCHW/NHWC/ND tensor or a 5-D NCDHW/NDHWC/ND tensor. NCHW/NCDHW use channel axis 1,
 *     and NHWC/NDHWC use the last axis. For ND storage, the corresponding public origin format selects
 *     the same channel axis, while an ND origin uses axis 1.
 * @li mean: A one-dimensional tensor of length C. It is the original mean for nonzero mode, or pre-folded alpha for
 *     mode 0.
 * @li variance: A one-dimensional tensor of length C. It is the original variance for nonzero mode, or pre-folded
 *     beta for mode 0.
 * @li momentum: A rank-0 tensor with shape [], or a rank-1 tensor with shape [1]/[C]. When scale and offset are both
 *     absent in nonzero mode, only its first flattened element is used by the canndev-compatible folded expression.
 *     Otherwise its value does not affect y.
 * @li scale: Optional one-dimensional tensor of length C. Scale-only is an Ascend 950 standard BatchNorm extension;
 *     when scale and offset are both present, the canndev-compatible folded expression is used.
 * @li offset: Optional one-dimensional tensor of length C. Offset-only is an Ascend 950 standard BatchNorm extension
 *     for nonzero mode. Mode 0 requires scale when offset is present.
 *
 * @par Attributes:
 * @li mode: Mode 0 evaluates the pre-folded expression (x + mean) * variance, followed by optional scale and offset.
 *     Every nonzero integer retains the complete BNInference behavior. Mode 0 reuses this REG_OP and does not register
 *     or provide graph-ABI compatibility for a BNInferenceD node.
 *
 * @par Outputs:
 * @li y: A tensor with the same shape, data type, and format as x.
 */
#ifndef OPS_PROTO_DEF_BNINFERENCE
#define OPS_PROTO_DEF_BNINFERENCE
// clang-format off
REG_OP(BNInference)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(mean, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(variance, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(momentum, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(scale, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(offset, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(epsilon, Float,1e-5f)
    .ATTR(use_global_stats, Bool,true)
    .ATTR(mode, Int,1)
    .OP_END_FACTORY_REG(BNInference)
// clang-format on
#endif // OPS_PROTO_DEF_BNINFERENCE
} // namespace ge

#endif // OPS_NORM_BN_INFERENCE_PROTO_H_
