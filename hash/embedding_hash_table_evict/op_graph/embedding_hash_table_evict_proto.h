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
*@brief Evict keys and reinitialize embedding values in NPU hashtable.
*
*@par Inputs:
* @li table_handle: A 1-D tensor of DT_INT64, which contains tables' starting addrs.
* @li keys: A 1-D tensor of DT_INT64, which represents keys to be evicted.
* @li sampled_values: A 1-D tensor of DT_FLOAT, used for reinitializing embeddings of evicted keys. \n
*
*@par Attributes:
* @li table_cap: A required int attr, which indicates the capacity of table.
* @li embedding_dim: A required int attr, which indicates dimension of embedding value.
* @li init_mode: An optional string attr. which indicates reinitializing modes. Mode "random"
      or "constant" are available, defaults to "constant".
* @li const_val: An optional float attr, which indicates the constant value in initialization. \n
*/
REG_OP(EmbeddingHashTableEvict)
    .INPUT(table_handle, TensorType({DT_INT64}))
    .INPUT(keys, TensorType({DT_INT64}))
    .OPTIONAL_INPUT(sampled_values, TensorType({DT_FLOAT}))
    .REQUIRED_ATTR(table_cap, Int)
    .REQUIRED_ATTR(embedding_dim, Int)
    .ATTR(init_mode, String, "constant")
    .ATTR(const_val, Float, 0.0)
    .OP_END_FACTORY_REG(EmbeddingHashTableEvict)

} // namespace ge
#endif // EMBEDDING_HASH_TABLE_EVICT_PROTO_H_
