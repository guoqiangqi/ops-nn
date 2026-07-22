/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Minimal example description for aclnnFusedMatmulGelu.
 *
 * Math:
 *   y = gelu(x @ weight^T + bias)
 *
 * Inputs:
 *   x      : [M, K]
 *   weight : [N, K]
 *   bias   : [N], optional
 *   y      : [M, N]
 *
 * approximate:
 *   1: tanh approximate mode
 */

#include "aclnn_fused_matmul_gelu.h"

int main()
{
    return 0;
}
