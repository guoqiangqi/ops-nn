/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_OP_PROTO_INC_UNION_SPARSE_GEN_H_
#define OPS_OP_PROTO_INC_UNION_SPARSE_GEN_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
REG_OP(UnionSparseGen)
    .INPUT(sparse_idx, TensorType({DT_INT32}))
    .INPUT(sparse_count, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(cu_sqlen_q, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(cu_sqlen_kv, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seq_used_q, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seq_used_kv, TensorType({DT_INT32}))
    .OUTPUT(union_sparse_idx, TensorType({DT_INT32}))
    .OUTPUT(union_sparse_count, TensorType({DT_INT32}))
    .OUTPUT(exact_mask, TensorType({DT_INT32}))
    .ATTR(block_x, Int, 1)
    .ATTR(block_y, Int, 128)
    .ATTR(union_size, Int, 8)
    .ATTR(mask_type, Int, 1)
    .REQUIRED_ATTR(max_union_sparse_count, Int)
    .REQUIRED_ATTR(totalq_union_num, Int)
    .REQUIRED_ATTR(max_logical_blocks, Int)
    .ATTR(max_q_seqlen, Int, -1)
    .ATTR(max_kv_seqlen, Int, -1)
    .ATTR(layout_sparse_pattern, Int, 4)
    .ATTR(is_input_idx_sorted, Bool, true)
    .ATTR(residual_block_mode, Int, 0)
    .OP_END_FACTORY_REG(UnionSparseGen)
} // namespace ge

#endif
