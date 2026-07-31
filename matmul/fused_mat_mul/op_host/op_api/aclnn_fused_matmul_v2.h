/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef OPS_MATMUL_FUSED_MAT_MUL_ACLNN_FUSED_MATMUL_V2_H_
#define OPS_MATMUL_FUSED_MAT_MUL_ACLNN_FUSED_MATMUL_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnFusedMatmulV2GetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x3,
    const aclScalar* alphaOptional, const aclScalar* betaOptional, const char* fusedOpType, int8_t cubeMathType,
    const aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnFusedMatmulV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OPS_MATMUL_FUSED_MAT_MUL_ACLNN_FUSED_MATMUL_V2_H_
