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
 * \file fake_mx_quant_proto.h
 * \brief
 */
#ifndef QUANT_FAKE_MX_QUANT_PROTO_H_
#define QUANT_FAKE_MX_QUANT_PROTO_H_
#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Antiquantization after Dynamic MX quantization enables the simulation of quantization errors.
* @par Inputs:
* @li x: A tensor of type Float16 or Bfloat16. Shape must be 2-dimensional or 3-dimensional.

* @par Attributes:
* @li round_mode: An Optional String. Quantization rounding mode. Valid values:
*   - "rint": Supported for FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E5M2/FLOAT8_E4M3FN
*   - "floor": Supported for FLOAT4_E2M1/FLOAT4_E1M2 only
*   - "round": Supported for FLOAT4_E2M1/FLOAT4_E1M2 only
*   Defaults to "rint".
* @li quant_data_type: An Optional Int. Target data type enum value:
*   - 35: FLOAT8_E5M2
*   - 36: FLOAT8_E4M3FN
*   - 40: FLOAT4_E2M1
*   - 41: FLOAT4_E1M2
*   Defaults to 40 (FLOAT4_E2M1).
* @li scale_alg: An Optional Int. The algorithm for the scale in quantization.
*   Support MxFP4/MxFP8(OCP , count 0) or MxFP8(nvidia-cuBLAS , count 1) or MxFP4(Dynamic Dtype Range , count 2).
*   Defaults to 0.
* @li dst_max_value: An Optional Float. Max_dtype takes the maximum value of the quant_data_type, or the provided value.
*   Only support in FP4_E2M1 mode, with a valid range of 6 to 12.
*   Defaults to 0.

* @par Outputs:
* @li y: Antiquantized output tensor. Antiquantized tensor with same shape and data type as input x.
*/
REG_OP(FakeMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16}))
    .ATTR(round_mode, String, "rint")
    .ATTR(quant_data_type, Int, DT_FLOAT4_E2M1)
    .ATTR(scale_alg, Int, 0)
    .ATTR(dst_max_value, Float, 0.0)
    .OP_END_FACTORY_REG(FakeMxQuant)
} // namespace ge

#endif // QUANT_FAKE_MX_QUANT_PROTO_H_