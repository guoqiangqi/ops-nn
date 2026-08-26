/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fallback_opapi_stub.h"

extern "C" {

aclnnStatus aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* antiquantScale,
    const aclTensor* antiquantOffsetOptional, const aclTensor* quantScaleOptional, const aclTensor* quantOffsetOptional,
    const aclTensor* biasOptional, int antiquantGroupSize, const aclTensor* y, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    return fallback_opapi_stub::RecordWorkspaceCall(
        "aclnnWeightQuantBatchMatmulV2",
        {{"x", x}, {"weight", weight}, {"antiquantScale", antiquantScale},
         {"antiquantOffset", antiquantOffsetOptional}, {"quantScale", quantScaleOptional},
         {"quantOffset", quantOffsetOptional}, {"bias", biasOptional}, {"y", y}},
        {{"antiquantGroupSize", antiquantGroupSize}}, {}, workspaceSize, executor);
}

aclnnStatus aclnnWeightQuantBatchMatmulV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    return fallback_opapi_stub::RecordExecute(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnWeightQuantBatchMatmulV3GetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* antiquantScale,
    const aclTensor* antiquantOffsetOptional, const aclTensor* quantScaleOptional, const aclTensor* quantOffsetOptional,
    const aclTensor* biasOptional, int antiquantGroupSize, int innerPrecise, const aclTensor* y,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return fallback_opapi_stub::RecordWorkspaceCall(
        "aclnnWeightQuantBatchMatmulV3",
        {{"x", x}, {"weight", weight}, {"antiquantScale", antiquantScale},
         {"antiquantOffset", antiquantOffsetOptional}, {"quantScale", quantScaleOptional},
         {"quantOffset", quantOffsetOptional}, {"bias", biasOptional}, {"y", y}},
        {{"antiquantGroupSize", antiquantGroupSize}, {"innerPrecise", innerPrecise}}, {}, workspaceSize, executor);
}

aclnnStatus aclnnWeightQuantBatchMatmulV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    return fallback_opapi_stub::RecordExecute(workspace, workspaceSize, executor, stream);
}

} // extern "C"
