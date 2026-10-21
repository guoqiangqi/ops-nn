/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef OPS_OP_PROTO_INC_UNION_SPARSE_META_H_
#define OPS_OP_PROTO_INC_UNION_SPARSE_META_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
REG_OP(UnionSparseMeta)
    .INPUT(sparse_idx, TensorType({DT_INT32}))
    .INPUT(sparse_count, TensorType({DT_INT32}))
    .INPUT(cu_sqlen_q, TensorType({DT_INT32}))
    .INPUT(cu_sqlen_kv, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seq_used_q, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(seq_used_kv, TensorType({DT_INT32}))
    .OUTPUT(union_sparse_idx, TensorType({DT_INT32}))
    .OUTPUT(union_sparse_count, TensorType({DT_INT32}))
    .OUTPUT(exact_mask, TensorType({DT_INT32}))
    .ATTR(block_x, Int, 1)
    .ATTR(block_y, Int, 8)
    .ATTR(union_size, Int, 8)
    .ATTR(is_causal, Bool, true)
    .REQUIRED_ATTR(max_union_sparse_count, Int)
    .REQUIRED_ATTR(num_q_union_groups, Int)
    .REQUIRED_ATTR(max_logical_blocks, Int)
    .OP_END_FACTORY_REG(UnionSparseMeta)
} // namespace ge

#endif
