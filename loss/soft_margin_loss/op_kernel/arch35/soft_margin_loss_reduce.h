/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_OPS_SOFT_MARGIN_LOSS_REDUCE_H
#define CANN_OPS_SOFT_MARGIN_LOSS_REDUCE_H

#include "atvoss/reduce/reduce_operator.h"

namespace SoftMarginLoss {
using namespace AscendC;
using namespace Ops::Base;

/**
 * The previous implementation added a custom pairwise sum pre-pass that merged
 * adjacent elements in place over the whole reduce row. That assumed the full
 * row fit in one UB working set and used 16-bit loop counters; for large rows
 * it faulted with "VEC to access UB is not aligned" (e.g. 7,422,575 elements).
 * Keep the name used by the DAG but delegate to the framework's tiled reduce,
 * which owns the UB partition, padding and tail handling.
 */
template <typename T>
class PairwiseReduceSumOp : public Vec::ReduceSumOp<T> {
public:
    __aicore__ inline PairwiseReduceSumOp() {}
};

} // namespace SoftMarginLoss

#endif // CANN_OPS_SOFT_MARGIN_LOSS_REDUCE_H
