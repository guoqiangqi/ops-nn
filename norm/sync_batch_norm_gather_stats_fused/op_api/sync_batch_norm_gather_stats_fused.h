/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file sync_batch_norm_gather_stats_fused.h
 * @brief L0 interface for SyncBatchNormGatherStatsFused
 */

#ifndef OP_API_INC_LEVEL0_SYNC_BATCH_NORM_GATHER_STATS_FUSED_H
#define OP_API_INC_LEVEL0_SYNC_BATCH_NORM_GATHER_STATS_FUSED_H

#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"

namespace l0op {

/**
 * @brief 融合接口，完成SyncBatchNorm统计量全流程计算
 * 
 * 内部流程（单kernel）：
 *   1. Cast预处理（FP16→FP32，如需要）
 *   2. ReduceSum(count) → countSum
 *   3. ReduceMeanWithCount(mean, count, countSum) → meanAll
 *   4. SyncBatchNormGatherStats(invstd, count) → invstdAll, varSum
 *   5. SyncBNTrainingUpdate(runningMean, meanAll) → runningMeanOut
 *   6. Update runningVar
 *   7. Cast输出（FP32→FP16，如需要）
 *   8. Squeeze输出（内置处理）
 * 
 * @param mean       各卡均值 (N, C)，已Contiguous
 * @param invstd     各卡invstd (N, C)，已Contiguous
 * @param counts     各卡count (N)，已Contiguous
 * @param runningMean 运行均值 (C)，可选
 * @param runningVar  运行方差 (C)
 * @param momentum    动量参数
 * @param eps         epsilon参数
 * @param meanAllDst  输出目标：全局均值 (C)
 * @param invstdAllDst 输出目标：全局invstd (C)
 * @param executor    执行器
 * 
 * @return {meanAllOutput, invstdOutput, runningVarOutput}
 */
const std::array<const aclTensor*, 3> SyncBatchNormGatherStatsFused(
    const aclTensor* mean,
    const aclTensor* invstd,
    const aclTensor* counts,
    const aclTensor* runningMean,
    const aclTensor* runningVar,
    float momentum,
    float eps,
    aclTensor* meanAllDst,
    aclTensor* invstdAllDst,
    aclOpExecutor* executor);

}  // namespace l0op

#endif