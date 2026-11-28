/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_INDEX_INPLACE_SORTED_SEGMENT_SUM_PROTO_H
#define OPS_NN_INDEX_INPLACE_SORTED_SEGMENT_SUM_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Accumulate value[b, i, :] into var[b, sorted_indices[i], :] on Ascend 950.
 * The output shares storage with var. Inputs are ND. var and value have shapes
 * [B, I, C] and [B, N, C]. sorted_indices has shape [N] and holds
 * nondecreasing values in [0, I).
 */
REG_OP(InplaceSortedSegmentSum)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(value, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(sorted_indices, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OP_END_FACTORY_REG(InplaceSortedSegmentSum)
} // namespace ge

#endif
