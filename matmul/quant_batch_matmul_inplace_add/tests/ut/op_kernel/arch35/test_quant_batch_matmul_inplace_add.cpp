/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quant_batch_matmul_inplace_add.cpp
 * \brief Kernel UT for HiFloat8 cube path, aligned with quant_matmul_reduce_sum style.
 */

#include <cstring>
#include <iostream>
#include <string>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "../quant_batch_matmul_inplace_add_tiling_def.h"
#include "arch35/quant_batch_matmul_inplace_add_tiling_key.h"
#include "arch35/quant_batch_matmul_inplace_add.cpp"
#endif

using namespace std;

class quant_batch_matmul_inplace_add_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "quant_batch_matmul_inplace_add_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "quant_batch_matmul_inplace_add_test TearDown" << endl;
    }
};

TEST_F(quant_batch_matmul_inplace_add_test, hif8_basic_api_a_trans_b_no_trans)
{
#ifdef __CCE_KT_TEST__
    constexpr size_t m = 32;
    constexpr size_t k = 64;
    constexpr size_t n = 32;

    AscendC::SetKernelMode(KernelMode::MIX_MODE);

    const size_t x1Size = m * k * sizeof(DTYPE_X1);
    const size_t x2Size = k * n * sizeof(DTYPE_X2);
    const size_t ySize = m * n * sizeof(DTYPE_Y);
    const size_t x1ScaleSize = sizeof(float);
    const size_t x2ScaleSize = sizeof(float);
    constexpr size_t workspaceSize = 16UL * 1024UL * 1024UL;
    const size_t tilingSize = sizeof(QMMIA::QuantBatchMatmulInplaceAddTilingData);

    uint8_t *x1 = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x1Size));
    uint8_t *x2 = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x2Size));
    uint8_t *x2Scale = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x2ScaleSize));
    uint8_t *yIn = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(ySize));
    uint8_t *x1Scale = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(x1ScaleSize));
    uint8_t *y = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(ySize));
    uint8_t *workspace = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(workspaceSize));
    uint8_t *tiling = reinterpret_cast<uint8_t *>(AscendC::GmAlloc(tilingSize));

    memset(x1, 0, x1Size);
    memset(x2, 0, x2Size);
    memset(yIn, 0, ySize);
    memset(y, 0, ySize);
    memset(workspace, 0, workspaceSize);
    memset(tiling, 0, tilingSize);
    *reinterpret_cast<float *>(x1Scale) = 1.0F;
    *reinterpret_cast<float *>(x2Scale) = 1.0F;

    auto *tilingData = reinterpret_cast<QMMIA::QuantBatchMatmulInplaceAddTilingData *>(tiling);
    tilingData->params.x1QuantMode = 1U;
    tilingData->params.x2QuantMode = 1U;
    tilingData->params.groupSizeK = 0U;
    tilingData->matmulTiling.m = static_cast<uint32_t>(m);
    tilingData->matmulTiling.n = static_cast<uint32_t>(n);
    tilingData->matmulTiling.k = static_cast<uint32_t>(k);
    tilingData->matmulTiling.baseM = 32U;
    tilingData->matmulTiling.baseN = 32U;
    tilingData->matmulTiling.baseK = 64U;
    tilingData->matmulTiling.scaleKL1 = 64U;
    tilingData->matmulTiling.stepKa = 1U;
    tilingData->matmulTiling.stepKb = 1U;
    tilingData->matmulTiling.scaleFactorA = 1U;
    tilingData->matmulTiling.scaleFactorB = 1U;
    tilingData->matmulTiling.nBufferNum = 2U;
    tilingData->matmulTiling.isBias = 0U;
    tilingData->matmulTiling.dbL0C = 1U;
    tilingData->adaptiveSlidingWin.mTailTile = static_cast<uint32_t>(m);
    tilingData->adaptiveSlidingWin.nTailTile = static_cast<uint32_t>(n);
    tilingData->adaptiveSlidingWin.mBaseTailSplitCnt = 1U;
    tilingData->adaptiveSlidingWin.nBaseTailSplitCnt = 1U;
    tilingData->adaptiveSlidingWin.mTailMain = static_cast<uint32_t>(m);
    tilingData->adaptiveSlidingWin.nTailMain = static_cast<uint32_t>(n);

    constexpr uint32_t numBlocks = 1U;
    auto kernelFunc = quant_batch_matmul_inplace_add<1, 0, TPL_CUBE_FIXPIPE_DEFAULT_LOAD_WITH_MMAPI>;
    ICPU_RUN_KF(kernelFunc, numBlocks, x1, x2, x2Scale, yIn, x1Scale, y, workspace, tiling);

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(x2Scale);
    AscendC::GmFree(yIn);
    AscendC::GmFree(x1Scale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
#endif
}
