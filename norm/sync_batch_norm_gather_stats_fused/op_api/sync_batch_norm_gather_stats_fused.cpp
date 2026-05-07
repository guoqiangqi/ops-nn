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
 * @file sync_batch_norm_gather_stats_fused.cpp
 * @brief L0 interface implementation for SyncBatchNormGatherStatsFused
 */

#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "sync_batch_norm_gather_stats_fused.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SyncBatchNormGatherStatsFused);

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
    aclOpExecutor* executor)
{
    L0_DFX(SyncBatchNormGatherStatsFused, mean, invstd, counts, runningMean, runningVar, momentum, eps);
    
    std::array<const aclTensor*, 3> nulls = {nullptr, nullptr, nullptr};
    
    int64_t nLength = mean->GetViewShape()[0];
    int64_t cLength = mean->GetViewShape()[1];
    op::DataType dtype = mean->GetDataType();
    bool isFP16 = (dtype == op::DataType::DT_FLOAT16);
    
    auto meanAllOut = executor->AllocTensor(op::Shape({1, cLength}), dtype);
    CHECK_RET(meanAllOut != nullptr, nulls);
    
    auto invstdAllOut = executor->AllocTensor(op::Shape({1, cLength}), dtype);
    CHECK_RET(invstdAllOut != nullptr, nulls);
    
    auto runningVarOut = executor->AllocTensor(op::Shape({1, cLength}), runningVar->GetDataType());
    CHECK_RET(runningVarOut != nullptr, nulls);
    
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        SyncBatchNormGatherStatsFused,
        OP_INPUT(mean, invstd, counts, runningMean, runningVar),
        OP_OUTPUT(meanAllOut, invstdAllOut, runningVarOut),
        OP_ATTR(momentum, eps));
    
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, 
                "SyncBatchNormGatherStatsFused kernel launch failed.");
        return nulls;
    }
    
    return {meanAllOut, invstdAllOut, runningVarOut};
}

}  // namespace l0op