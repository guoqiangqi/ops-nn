/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_OP_PROTO_INC_EXPAND_INTO_JAGGED_PERMUTE_H_
#define OPS_OP_PROTO_INC_EXPAND_INTO_JAGGED_PERMUTE_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
// Interface reference: canndev commit 56e9e4f1a01055d188739d9e2614b168f2078190,
// ops/fusedop/expand_into_jagged_permute/op_host/expand_into_jagged_permute_def.cpp.
// That version defines the interface through OpDef, without a standalone REG_OP header.
/**
 * @brief Expands table-level permutation indices into element-level indices.
 *
 * @par Inputs:
 * @li permute: A 1D int32 tensor of table-level permutation indices.
 * @li input_offsets: A 1D int32 tensor of source offsets, with permute length + 1 elements.
 * @li output_offsets: A 1D int32 tensor of strictly increasing destination offsets,
 *     with permute length + 1 elements. The last offset equals output_size.
 *
 * @par Attributes:
 * output_size: A required integer specifying the number of output elements.
 *
 * @par Outputs:
 * output_permute: A 1D int32 tensor of length output_size. For each segment i,
 *     output_permute[output_offsets[i] + j] = input_offsets[permute[i]] + j,
 *     where 0 <= j < output_offsets[i + 1] - output_offsets[i].
 */
REG_OP(ExpandIntoJaggedPermute)
    .INPUT(permute, TensorType({DT_INT32}))
    .INPUT(input_offsets, TensorType({DT_INT32}))
    .INPUT(output_offsets, TensorType({DT_INT32}))
    .OUTPUT(output_permute, TensorType({DT_INT32}))
    .REQUIRED_ATTR(output_size, Int)
    .OP_END_FACTORY_REG(ExpandIntoJaggedPermute)
} // namespace ge

#endif // OPS_OP_PROTO_INC_EXPAND_INTO_JAGGED_PERMUTE_H_
