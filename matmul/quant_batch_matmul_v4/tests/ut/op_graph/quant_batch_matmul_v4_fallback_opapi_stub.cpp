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

aclnnStatus aclnnQuantMatmulV5GetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale, const aclTensor* x2Scale,
    const aclTensor* yScale, const aclTensor* x1Offset, const aclTensor* x2Offset, const aclTensor* yOffset,
    const aclTensor* bias, bool transposeX1, bool transposeX2, int64_t groupSize, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    return fallback_opapi_stub::RecordWorkspaceCall(
        "aclnnQuantMatmulV5",
        {{"x1", x1}, {"x2", x2}, {"x1Scale", x1Scale}, {"x2Scale", x2Scale}, {"yScale", yScale},
         {"x1Offset", x1Offset}, {"x2Offset", x2Offset}, {"yOffset", yOffset}, {"bias", bias}, {"out", out}},
        {{"groupSize", groupSize}}, {{"transposeX1", transposeX1}, {"transposeX2", transposeX2}}, workspaceSize,
        executor);
}

aclnnStatus aclnnQuantMatmulV5(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return fallback_opapi_stub::RecordExecute(workspace, workspaceSize, executor, stream);
}

} // extern "C"
