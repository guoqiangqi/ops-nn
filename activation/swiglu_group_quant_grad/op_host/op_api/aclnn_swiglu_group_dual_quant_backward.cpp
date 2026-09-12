/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 */

#include "aclnn_swiglu_group_dual_quant_backward.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnSwigluGroupQuantGradGetWorkspaceSize(
    const aclTensor* gradY,
    const aclTensor* x,
    const aclTensor* weightOptional,
    const aclTensor* yOriginOptional,
    const aclTensor* groupIndexOptional,
    double clampLimit,
    int64_t dim,
    double alpha,
    double bias,
    bool interleaved,
    int64_t quantMode,
    int64_t dstType,
    int64_t blockSize,
    const aclTensor* gradXOut,
    const aclTensor* gradWeightOutOptional,
    const aclTensor* y1Out,
    const aclTensor* mxscale1Out,
    const aclTensor* y2Out,
    const aclTensor* mxscale2Out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnSwigluGroupQuantGrad(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

aclnnStatus aclnnSwigluGroupDualQuantBackwardGetWorkspaceSize(
    const aclTensor* gradY,
    const aclTensor* x,
    const aclTensor* weightOptional,
    const aclTensor* yOriginOptional,
    const aclTensor* groupIndexOptional,
    double clampLimit,
    int64_t dim,
    double alpha,
    double bias,
    bool interleaved,
    int64_t quantMode,
    int64_t dstType,
    int64_t blockSize,
    const aclTensor* gradXOut,
    const aclTensor* gradWeightOutOptional,
    const aclTensor* y1Out,
    const aclTensor* mxscale1Out,
    const aclTensor* y2Out,
    const aclTensor* mxscale2Out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    return aclnnSwigluGroupQuantGradGetWorkspaceSize(
        gradY, x, weightOptional, yOriginOptional, groupIndexOptional, clampLimit, dim, alpha, bias,
        interleaved, quantMode, dstType, blockSize, gradXOut, gradWeightOutOptional, y1Out, mxscale1Out,
        y2Out, mxscale2Out, workspaceSize, executor);
}

aclnnStatus aclnnSwigluGroupDualQuantBackward(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return aclnnSwigluGroupQuantGrad(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
