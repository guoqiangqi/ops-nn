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
 * \file fused_patch_mlp_proto.h
 * \brief
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_FUSED_PATCH_MLP_H_
#define OPS_BUILT_IN_OP_PROTO_INC_FUSED_PATCH_MLP_H_

#include "graph/operator_reg.h"

namespace ge {
/**
    * @brief FusedPatchMlp fuses the multi-layer MLP (Linear + GELU repeated, no activation on the last layer)
    * of TimeSeriesEmbedding into a single operator. Each patch row of x is projected through num_layers
    * Linear layers to hidden_size, applying GELU between layers. \n

    * @par Inputs:
    * @li x: A tensor of type float16/float32/bf16, shape support 2D ~ 8D. The last dimension is patch_size
    * and all leading dimensions are flattened into the patch-row count. The format must be ND.
    * @li weights: A 1D tensor of type float16/float32/bf16 holding all layers' weights flattened
    * (transposed, row-major), format ND.
    * @li biases: A 1D tensor of type float16/float32/bf16(bf16 only when x is bf16) holding all layers'
    * biases flattened, shape [num_layers * hidden_size], format ND. When x is BF16, biases must be FLOAT.

    * @par Attributes:
    * num_layers: A required int. The number of Linear layers in the MLP.

    * @par Outputs:
    * y: A tensor of type float16/float32/bf16, same leading dimensions as "x" with the last dimension
    * replaced by hidden_size, format ND. \n
    */
REG_OP(FusedPatchMlp)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(weights, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(biases, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16})) // bf16 时实际运行时需为 FLOAT
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .REQUIRED_ATTR(num_layers, Int)
    .OP_END_FACTORY_REG(FusedPatchMlp)
} // namespace ge
#endif // OPS_BUILT_IN_OP_PROTO_INC_FUSED_PATCH_MLP_H_
