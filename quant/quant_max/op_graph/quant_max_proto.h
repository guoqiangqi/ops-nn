/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_QUANT_MAX_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_QUANT_MAX_OPS_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Quantizes the input tensor x with the given scale and calculates the
*        absolute maximum value (amax) of x.
*
*        Computes: y = Cast(x * scale, dst_type, round_mode)
*                  amax = max(|x|)
*
* @par Inputs:
* @li x: A required tensor of type FLOAT, FLOAT16 or BFLOAT16, specifying the input tensor
*        to be quantized. The format must be ND. Shape supports 1D to 8D.
*        Empty tensor is supported. \n
* @li scale: A required 1D tensor of type FLOAT with shape [1], specifying the
*            quantization scaling factor. Empty tensor is NOT supported. \n
*
* @par Attributes:
* @li dst_type: A required int64, specifying the output quantized data type.
*               Valid values: 34 (HIFLOAT8), 35 (FLOAT8_E5M2), 36 (FLOAT8_E4M3FN). \n
* @li round_mode: A required string, specifying the rounding mode for the cast operation.
*                 Valid values depend on dst_type:
*                 - For FLOAT8_E5M2 (35) or FLOAT8_E4M3FN (36): only "Rint" is supported.
*                 - For HIFLOAT8 (34): "Round" or "Hybrid" is supported. \n
*
* @par Outputs:
* @li y: A required tensor of type HIFLOAT8, FLOAT8_E5M2 or FLOAT8_E4M3FN,
*        specifying the quantized output. The format must be ND.
*        Shape is the same as input "x". Data type is determined by dst_type. \n
* @li amax: A required 1D tensor of type FLOAT, FLOAT16 or BFLOAT16 with shape [1],
*           specifying the absolute maximum value of input "x".
*           Data type must be the same as input "x". \n
*
* @par Constraints:
* @li The product support: Ascend 950PR/Ascend 950DT only.
* @li x dimension must be in range [1, 8].
* @li scale shape must be [1], scale does not support empty tensor.
* @li amax shape must be [1], amax dtype must be the same as x dtype.
* @li y shape must be the same as x shape, y dtype must match dst_type.
* @li dst_type must be one of {34, 35, 36}.
* @li round_mode must match dst_type:
*     - dst_type=35 or 36: round_mode must be "Rint"
*     - dst_type=34: round_mode must be "Round" or "Hybrid"
* @li x, scale support non-contiguous tensors.
* @li y supports non-contiguous tensors.
* @li amax does not support non-contiguous tensor.
* @li This operator provides deterministic computation. \n
*
* @par Third-party framework compatibility
* It is a custom operator on Ascend NPU. It has no corresponding operator in Caffe.
*/
REG_OP(QuantMax)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(scale, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .OUTPUT(amax, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .REQUIRED_ATTR(dst_type, Int, DT_FLOAT8_E5M2)
    .REQUIRED_ATTR(round_mode, String, "rint")
    .OP_END_FACTORY_REG(QuantMax)

} // namespace ge

#endif // OPS_BUILT_IN_OP_PROTO_INC_QUANT_MAX_OPS_H_
