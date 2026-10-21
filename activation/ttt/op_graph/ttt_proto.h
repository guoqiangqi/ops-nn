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
 * \file ttt_proto.h
 * \brief Ttt 算子图原型定义（arch35 - Ascend950）
 */

#ifndef OPS_OP_PROTO_INC_TTT_OPS_H_
#define OPS_OP_PROTO_INC_TTT_OPS_H_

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
 * action: A required int. 0 means GM -> L2 (prefetch, L2 cache hint
 * PERSISTENT); 1 means L2 -> GM (write back, L2 cache hint LAST).
 * max: A required int. Upper bound of the transfer length per entry; when
 * len[i] > max the length is truncated to max.

* @par Outputs:
* None.

* @par Restrictions:
* Warning: addr holds raw device GM addresses; the caller must guarantee they
* are valid and properly aligned. Supported on Ascend 950PR&950DT series.
*/
REG_OP(Ttt)
    .INPUT(addr, TensorType({DT_UINT64}))
    .INPUT(len, TensorType({DT_UINT64}))
    .REQUIRED_ATTR(action, Int)
    .REQUIRED_ATTR(max, Int)
    .OP_END_FACTORY_REG(Ttt)
} // namespace ge

#endif // OPS_OP_PROTO_INC_TTT_OPS_H_
