/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Minimal example description for aclnnFusedDenseGelu.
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
 *   0: erf mode
 *   1: tanh approximate mode
 */

#include "aclnn_fused_dense_gelu.h"

int main()
{
    return 0;
}
