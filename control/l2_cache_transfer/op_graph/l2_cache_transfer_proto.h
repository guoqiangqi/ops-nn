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
 * \file l2_cache_transfer_proto.h
 * \brief L2CacheTransfer 算子图原型定义（arch35 - Ascend950）
 */

#ifndef OPS_OP_PROTO_INC_L2_CACHE_TRANSFER_OPS_H_
#define OPS_OP_PROTO_INC_L2_CACHE_TRANSFER_OPS_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
* @brief Performs L2 cache data movement for a batch of GM addresses. For each
* entry i, moves min(len[i], max) uint64 elements between the GM address
* addr[i] and L2 cache, controlled by the action attribute.

* @par Inputs:
 * addr: A required uint64 tensor. Each element is a GM address to transfer.
 * len: A required uint64 tensor. Each element is the number of uint64
 * elements to transfer at the corresponding address. Must have the same
 * number of elements as addr.

 * @par Attributes:
 * action: A required int. 0 pins the data in L2 (read from GM with L2 cache
 * hint PERSISTENT); 1 releases it (also a read from GM, but with L2 cache hint
 * LAST). Note that action 1 is NOT a write back to GM: UB content is not
 * preserved across kernel launches, so writing it back would silently corrupt
 * the target buffer. See TransferOneEntry() in op_kernel/l2_cache_transfer.h.
 * max: A required int. Upper bound of the transfer length per entry; when
 * len[i] > max the length is truncated to max.


* @par Outputs:
* None.

* @par Restrictions:
* Warning: addr holds raw device GM addresses; the caller must guarantee they
* are valid and properly aligned. Supported on Ascend 950PR&950DT series.
*/
REG_OP(L2CacheTransfer)
    .INPUT(addr, TensorType({DT_UINT64}))
    .INPUT(len, TensorType({DT_UINT64}))
    .REQUIRED_ATTR(action, Int)
    .REQUIRED_ATTR(max, Int)
    .OP_END_FACTORY_REG(L2CacheTransfer)
} // namespace ge

#endif // OPS_OP_PROTO_INC_L2_CACHE_TRANSFER_OPS_H_
