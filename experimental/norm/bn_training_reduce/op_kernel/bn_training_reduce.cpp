/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bn_training_reduce.h"

__global__ __aicore__ void bn_training_reduce(GM_ADDR x,
                                              GM_ADDR sum,
                                              GM_ADDR squareSum,
                                              GM_ADDR workspace,
                                              GM_ADDR tiling)
{
    (void)workspace;

    REGISTER_TILING_DEFAULT(BnTrainingReduceTilingData);
    GET_TILING_DATA_WITH_STRUCT(BnTrainingReduceTilingData, tilingData, tiling);

    const uint32_t blockIdx = GetBlockIdx();

    if (tilingData.dtype_id == BNTR_DTYPE_FP16) {
        NsBnTrainingReduce::KernelBnTrainingReduce<half> op;
        op.Init(x, sum, squareSum, blockIdx, &tilingData);
        op.Process();
        return;
    }

    if (tilingData.dtype_id == BNTR_DTYPE_BF16) {
        NsBnTrainingReduce::KernelBnTrainingReduce<bfloat16_t> op;
        op.Init(x, sum, squareSum, blockIdx, &tilingData);
        op.Process();
        return;
    }

    NsBnTrainingReduce::KernelBnTrainingReduce<float> op;
    op.Init(x, sum, squareSum, blockIdx, &tilingData);
    op.Process();
}