/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_hash_table_evict_proto.h
 * \brief
 */

#ifndef EMBEDDING_HASH_TABLE_EVICT_PROTO_H_
#define EMBEDDING_HASH_TABLE_EVICT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Evict keys from embedding hash table.
*
* @par Inputs:
* @li table_handle: A Tensor, dtype is DT_INT64. Table handle address.
* @li keys: A Tensor, dtype is DT_INT64. Keys to evict.
* @li sampled_values: An optional Tensor, dtype is DT_FLOAT. Sampled values to fill.
*
* @par Attributes:
* @li table_cap: A required Int. Table capacity.
* @li embedding_dim: A required Int. Embedding dimension.
* @li init_mode: An optional String. "random" or "constant". Defaults to "random".
* @li const_val: An optional Float. Constant value when init_mode is "constant". Defaults to 0.
*
* @attention Constraints:
* Only support keys dtype int64 and sampled_values dtype float32 when provided.
*/
REG_OP(EmbeddingHashTableEvict)
    .INPUT(table_handle, TensorType({DT_INT64}))
    .INPUT(keys, TensorType({DT_INT64}))
    .OPTIONAL_INPUT(sampled_values, TensorType({DT_FLOAT}))
    .REQUIRED_ATTR(table_cap, Int)
    .REQUIRED_ATTR(embedding_dim, Int)
    .ATTR(init_mode, String, "random")
    .ATTR(const_val, Float, 0.0)
    .OP_END_FACTORY_REG(EmbeddingHashTableEvict)

} // namespace ge
#endif // EMBEDDING_HASH_TABLE_EVICT_PROTO_H_
