/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_QUANT_BATCH_MATMUL_INPLACE_ADD_UTILS_H
#define TEST_QUANT_BATCH_MATMUL_INPLACE_ADD_UTILS_H

#include <cstdint>
#include <cstring>

#include "gtest/gtest.h"
#include "quant_batch_matmul_inplace_add_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

namespace {
constexpr uint32_t BASIC_QUANT_MODE_PERTENSOR = 1U;
constexpr uint32_t BASIC_QUANT_MODE_MX_PERGROUP = 8U;

struct QbmmiaKernelCase {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t blockDim;
    bool isMx;
};

inline void FillQbmmiaTiling(QMMIA::QuantBatchMatmulInplaceAddTilingData &tilingData, const QbmmiaKernelCase &param)
{
    tilingData.params.batchA = 1;
    tilingData.params.batchB = 1;
    tilingData.params.batchC = 1;
    tilingData.params.batchA1 = 1;
    tilingData.params.batchA2 = 1;
    tilingData.params.batchA3 = 1;
    tilingData.params.batchA4 = 1;
    tilingData.params.batchB1 = 1;
    tilingData.params.batchB2 = 1;
    tilingData.params.batchB3 = 1;
    tilingData.params.batchB4 = 1;
    tilingData.params.batchC1 = 1;
    tilingData.params.batchC2 = 1;
    tilingData.params.batchC3 = 1;
    tilingData.params.batchC4 = 1;
    tilingData.params.x1QuantMode = param.isMx ? BASIC_QUANT_MODE_MX_PERGROUP : BASIC_QUANT_MODE_PERTENSOR;
    tilingData.params.x2QuantMode = param.isMx ? BASIC_QUANT_MODE_MX_PERGROUP : BASIC_QUANT_MODE_PERTENSOR;
    tilingData.params.groupSizeK = param.isMx ? 32 : 0;

    tilingData.matmulTiling.m = param.m;
    tilingData.matmulTiling.n = param.n;
    tilingData.matmulTiling.k = param.k;
    tilingData.matmulTiling.baseM = param.baseM;
    tilingData.matmulTiling.baseN = param.baseN;
    tilingData.matmulTiling.baseK = param.baseK;
    tilingData.matmulTiling.scaleKL1 = param.baseK;
    tilingData.matmulTiling.stepKa = 1;
    tilingData.matmulTiling.stepKb = 1;
    tilingData.matmulTiling.scaleFactorA = 1;
    tilingData.matmulTiling.scaleFactorB = 1;
    tilingData.matmulTiling.nBufferNum = 2;
    tilingData.matmulTiling.isBias = 0;
    tilingData.matmulTiling.dbL0C = 1;

    tilingData.adaptiveSlidingWin.mTailTile = 0;
    tilingData.adaptiveSlidingWin.nTailTile = 0;
    tilingData.adaptiveSlidingWin.mBaseTailSplitCnt = 1;
    tilingData.adaptiveSlidingWin.nBaseTailSplitCnt = 1;
    tilingData.adaptiveSlidingWin.mTailMain = 0;
    tilingData.adaptiveSlidingWin.nTailMain = 0;
}

inline size_t GetMxScaleSize(uint32_t outerSize, uint32_t k)
{
    constexpr uint32_t mxfpBaseK = 64;
    constexpr uint32_t mxfpScaleLastDim = 2;
    return ((k + mxfpBaseK - 1) / mxfpBaseK) * outerSize * mxfpScaleLastDim * sizeof(uint8_t);
}

template <typename KernelFunc>
void RunQbmmiaKernelCase(const QbmmiaKernelCase &param, KernelFunc kernelFunc)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    size_t x1Size = static_cast<size_t>(param.m) * param.k * sizeof(DTYPE_X1);
    size_t x2Size = static_cast<size_t>(param.k) * param.n * sizeof(DTYPE_X2);
    size_t x1ScaleSize = param.isMx ? GetMxScaleSize(param.m, param.k) : sizeof(float);
    size_t x2ScaleSize = param.isMx ? GetMxScaleSize(param.n, param.k) : sizeof(float);
    size_t ySize = static_cast<size_t>(param.m) * param.n * sizeof(DTYPE_Y);
    size_t workspaceSize = 32UL * 1024UL * 1024UL;
    size_t tilingSize = sizeof(QMMIA::QuantBatchMatmulInplaceAddTilingData);

    uint8_t *x1 = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x1Size));
    uint8_t *x2 = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x2Size));
    uint8_t *x2Scale = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x2ScaleSize));
    uint8_t *yIn = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(ySize));
    uint8_t *x1Scale = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x1ScaleSize));
    uint8_t *y = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(ySize));
    uint8_t *workspace = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(workspaceSize));
    uint8_t *tiling = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(tilingSize));

    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    ASSERT_NE(x2Scale, nullptr);
    ASSERT_NE(yIn, nullptr);
    ASSERT_NE(x1Scale, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    std::memset(x1, 0, x1Size);
    std::memset(x2, 0, x2Size);
    std::memset(x2Scale, param.isMx ? 0 : 0x3F, x2ScaleSize);
    std::memset(yIn, 0, ySize);
    std::memset(x1Scale, param.isMx ? 0 : 0x3F, x1ScaleSize);
    std::memset(y, 0, ySize);
    std::memset(workspace, 0, workspaceSize);
    std::memset(tiling, 0, tilingSize);
    if (!param.isMx) {
        *reinterpret_cast<float *>(x1Scale) = 1.0F;
        *reinterpret_cast<float *>(x2Scale) = 1.0F;
    }

    auto *tilingData = reinterpret_cast<QMMIA::QuantBatchMatmulInplaceAddTilingData *>(tiling);
    FillQbmmiaTiling(*tilingData, param);

    ICPU_RUN_KF(kernelFunc, param.blockDim, x1, x2, x2Scale, yIn, x1Scale, y, workspace, tiling);

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(x2Scale);
    AscendC::GmFree(yIn);
    AscendC::GmFree(x1Scale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

#endif
