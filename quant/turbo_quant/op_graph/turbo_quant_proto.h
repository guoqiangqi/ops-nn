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
 * \file turbo_quant_proto.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_TURBO_QUANT_H_
#define OPS_BUILT_IN_OP_PROTO_INC_TURBO_QUANT_H_
#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Quantizes an MLA KV latent into TurboQuant 4-bit indices and scales.
 *
 * Each token is L2-normalized, every element is mapped to the nearest of 16 sorted centroids, and the
 * resulting nibbles are packed two per byte in dim order. The fp16 L2 norm is returned as scale so the
 * read side can reconstruct the original magnitude.
 *
 * @par Inputs:
 * Two inputs:
 * @li latent: A 2D tensor of type float32 with shape [numTokens, headDim]. Float16 and bfloat16 inputs
 *              are not supported. The rotation into the quantization basis (signed Hadamard) is expected
 *              to have been applied already; the tensor must NOT be normalized. Only headDim = 512 is
 *              supported.
 * @li centroids: A tensor of type float32 holding exactly 16 elements, sorted in ascending order.
 *
 * @par Outputs:
 * Two outputs:
 * @li y: A 2D tensor of type uint8 with shape [numTokens, headDim / 2]. Packed nibbles, low nibble first.
 * @li scale: A 1D tensor of type float16 with shape [numTokens], holding the L2 norm of each input token.
 *
 * @par Third-party framework compatibility:
 * Custom operator with no direct mapping in Caffe/ONNX/TensorFlow/PyTorch.
 */
REG_OP(TurboQuant)
    .INPUT(latent, TensorType({DT_FLOAT}))
    .INPUT(centroids, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_UINT8}))
    .OUTPUT(scale, TensorType({DT_FLOAT16}))
    .OP_END_FACTORY_REG(TurboQuant)
} // namespace ge

#endif // OPS_BUILT_IN_OP_PROTO_INC_TURBO_QUANT_H_
