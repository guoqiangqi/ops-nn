/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file nonzero_v1.cpp
 * \brief NonZero kernel entry points — fp32 and int32 variants.
 * fp16/bf16 are cast to fp32 on host side before kernel launch.
 */
#include "nonzero_v1.h"

extern "C" __global__ __aicore__ void nonzero_v1_fp32(
    GM_ADDR x, GM_ADDR workspace, GM_ADDR output,
    int64_t totalRows, int64_t cols, int64_t rowsPerCore,
    int64_t tileRows, int64_t colsAlign, int64_t rowStride)
{
    KernelNonzero<float> op;
    op.Init(x, workspace, output, totalRows, cols, rowsPerCore, tileRows, colsAlign, rowStride);
    op.Process();
}

extern "C" __global__ __aicore__ void nonzero_v1_int32(
    GM_ADDR x, GM_ADDR workspace, GM_ADDR output,
    int64_t totalRows, int64_t cols, int64_t rowsPerCore,
    int64_t tileRows, int64_t colsAlign, int64_t rowStride)
{
    KernelNonzero<int32_t> op;
    op.Init(x, workspace, output, totalRows, cols, rowsPerCore, tileRows, colsAlign, rowStride);
    op.Process();
}
