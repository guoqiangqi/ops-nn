/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include <iostream>
#include <string>
#include "data_utils.h"
#include "string.h"
#include "tikicpulib.h"
#include "quant_batch_matmul_v4_tiling_def.h"
#endif

#include <cstdint>

using namespace std;
// using namespace AscendC;

extern "C" __global__ __aicore__ void quant_batch_matmul_v4(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR antiquantScale,
                                                            GM_ADDR quantScale, GM_ADDR x1_offset, GM_ADDR antiquantOffset, GM_ADDR quantOffset,
                                                            GM_ADDR x2_table, GM_ADDR y,GM_ADDR workspace, GM_ADDR tiling);

class TestQuantBatchMatmulV4 : public testing::Test {};

TEST_F(TestQuantBatchMatmulV4, matmul_x2_inc_6)
{
    // A8W4, bf16
    size_t m = 608;
    size_t n = 704;
    size_t k = 1024;
    size_t xSize = m * k * sizeof(uint8_t);
    size_t weightSize = n * k * sizeof(uint8_t) / 2;
    size_t antiquantSize = (n * k * sizeof(uint16_t)) / 32;
    size_t quantSize = n * sizeof(uint64_t);
    size_t ySize = m * n * sizeof(uint16_t);
    size_t tilingSize = sizeof(QuantBatchMatmulV4TilingData);
    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(weightSize);
    uint8_t *quantScale = (uint8_t *)AscendC::GmAlloc(quantSize);
    uint8_t *antiquantScale = (uint8_t *)AscendC::GmAlloc(antiquantSize);
    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(100 * 1024 * 1024 * 4);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);

    QuantBatchMatmulV4TilingData* tilingData = reinterpret_cast<QuantBatchMatmulV4TilingData*>(tiling);
    tilingData->vecBlockDimN = 0;
    tilingData->vecBlockDimK = 0;
    tilingData->cubeBlockDimN = 1;
    tilingData->cubeBlockDimM = 1;
    tilingData->cubeBlockDimK = 0;
    tilingData->kPadSize = 0;
    tilingData->nPadSize = 0;
    tilingData->haveBatchA = 0;
    tilingData->haveBatchB = 0;
    tilingData->vecCoreParallel = 0;
    tilingData->reserve1 = 0;
    tilingData->reserve2 = 0;
    tilingData->vecSingleKGroupNum = 0;
    tilingData->vecSingleKTailGroupNum = 0;
    tilingData->AL1Pingpong = 1;
    tilingData->BL1Pingpong = 1;
    tilingData->vecSingleK = 0;
    tilingData->vecSingleN = 0;
    tilingData->vec2SingleM = 0;
    tilingData->vecSingleKTail = 0;
    tilingData->vecSingleNTail = 0;
    tilingData->wInQueueSize = 0;
    tilingData->offsetInQueueSize = 0;
    tilingData->scaleInQueueSize = 0;
    tilingData->wOutQueueSize = 0;
    tilingData->antiQuantTmpBufferSize = 0;
    tilingData->vecCubeNRatio = 0;
    tilingData->vecCubeTailNRatio = 0;
    tilingData->vecCubeKRatio = 0;
    tilingData->vecCubeTailKRatio = 0;
    tilingData->cubeTailM = 0;
    tilingData->cubeTailN = 0;
    tilingData->cubeSingleNLoop = 0;
    tilingData->cubeSingleNTailLoop = 0;
    tilingData->repeatAxisMax = 0;
    tilingData->vecSingleKLoop = 0;
    tilingData->vecSingleNLoop = 0;
    tilingData->vecSingleKTailLoop = 0;
    tilingData->vecSingleNTailLoop = 0;
    tilingData->vec2SingleMLoop = 0;
    tilingData->kAlign = 1024;
    tilingData->nAlign = 704;
    tilingData->kSize = 1024;
    tilingData->nSize = 704;
    tilingData->groupSize = 32;
    tilingData->mSize = 608;
    tilingData->blockBatch = 0;
    tilingData->shapeBatch = 0;
    tilingData->mAubSize = 0;
    tilingData->kAubSize = 0;
    tilingData->nBubSize = 64;
    tilingData->kBubSize = 512;
    tilingData->mCubSize = 0;
    tilingData->nCubSize = 0;
    tilingData->mAL1Size = 32;
    tilingData->kAL1Size = 512;
    tilingData->nBL1Size = 64;
    tilingData->kBL1Size = 512;
    TCubeTiling mmTilingData;
    mmTilingData.usedCoreNum = 0;
    mmTilingData.M = 608;
    mmTilingData.N = 704;
    mmTilingData.Ka = 1024;
    mmTilingData.Kb = 1024;
    mmTilingData.singleCoreM = 32;
    mmTilingData.singleCoreN = 64;
    mmTilingData.singleCoreK = 512;
    mmTilingData.baseM = 32;
    mmTilingData.baseN = 64;
    mmTilingData.baseK = 512;
    mmTilingData.depthA1 = 1;
    mmTilingData.depthB1 = 1;
    mmTilingData.stepM = 1;
    mmTilingData.stepN = 1;
    mmTilingData.isBias = 0;
    mmTilingData.transLength = 0;
    mmTilingData.iterateOrder = 1;
    mmTilingData.shareMode = 0;
    mmTilingData.shareL1Size = 0;
    mmTilingData.shareL0CSize = 0;
    mmTilingData.shareUbSize = 0;
    mmTilingData.batchM = 0;
    mmTilingData.batchN = 0;
    mmTilingData.singleBatchM = 0;
    mmTilingData.singleBatchN = 0;
    mmTilingData.stepKa = 1;
    mmTilingData.stepKb = 1;
    mmTilingData.depthAL1CacheUB = 0;
    mmTilingData.depthBL1CacheUB = 0;
    mmTilingData.dbL0A = 2;
    mmTilingData.dbL0B = 2;
    mmTilingData.dbL0C = 1;
    mmTilingData.ALayoutInfoB = 0;
    mmTilingData.ALayoutInfoS = 0;
    mmTilingData.ALayoutInfoN = 0;
    mmTilingData.ALayoutInfoG = 0;
    mmTilingData.ALayoutInfoD = 0;
    mmTilingData.BLayoutInfoB = 0;
    mmTilingData.BLayoutInfoS = 0;
    mmTilingData.BLayoutInfoN = 0;
    mmTilingData.BLayoutInfoG = 0;
    mmTilingData.BLayoutInfoD = 0;
    mmTilingData.CLayoutInfoB = 0;
    mmTilingData.CLayoutInfoS1 = 0;
    mmTilingData.CLayoutInfoN = 0;
    mmTilingData.CLayoutInfoG = 0;
    mmTilingData.CLayoutInfoS2 = 0;
    mmTilingData.BatchNum = 0;
    mmTilingData.mxTypePara = 0;
    tilingData->matmulTiling = mmTilingData;

    system(
        "cp -r ../../../../matmul/quant_batch_matmul_v4/tests/ut/op_kernel/quant_batch_matmul_v4_data ./");
    system("chmod -R 755 ./quant_batch_matmul_v4_data/");
    system("cd ./quant_batch_matmul_v4_data/ && rm -rf ./*bin");
    system("cd ./quant_batch_matmul_v4_data/ && python3 gen_data.py 608 1024 704 32 3");

    char *path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/quant_batch_matmul_v4_data/x.bin", xSize, x, xSize);
    ReadFile(path + "/quant_batch_matmul_v4_data/weight.bin", weightSize, weight, weightSize);
    ReadFile(path + "/quant_batch_matmul_v4_data/antiquant_scale.bin", antiquantSize, antiquantScale,
             antiquantSize);
    ReadFile(path + "/quant_batch_matmul_v4_data/quant_scale.bin", quantSize, quantScale,
             quantSize);

    ICPU_SET_TILING_KEY(310);
    ICPU_RUN_KF(quant_batch_matmul_v4, 1, x, weight, nullptr, nullptr, antiquantScale, quantScale, nullptr, nullptr, nullptr, nullptr,
                y, workspace, tiling);
    AscendC::GmFree(x);
    AscendC::GmFree(weight);
    AscendC::GmFree(antiquantScale);
    AscendC::GmFree(quantScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}

TEST_F(TestQuantBatchMatmulV4, mx_random_0001)
{
    size_t m = 608;
    size_t n = 704;
    size_t k = 1024;
    size_t xSize = m * k * sizeof(uint8_t);
    size_t weightSize = n * k * sizeof(uint8_t) / 2;
    size_t biasSize = n * sizeof(uint8_t) / 2;
    size_t x1ScaleSize = m * k * sizeof(uint8_t) / 2;
    size_t antiquantSize = (n * k * sizeof(uint16_t)) / 32;
    size_t ySize = m * n * sizeof(uint16_t);
    size_t tilingSize = sizeof(QuantBatchMatmulV4TilingData);
    uint8_t *x = (uint8_t *)AscendC::GmAlloc(xSize);
    uint8_t *weight = (uint8_t *)AscendC::GmAlloc(weightSize);
    uint8_t *bias = (uint8_t *)AscendC::GmAlloc(biasSize);
    uint8_t *x1Scale = (uint8_t *)AscendC::GmAlloc(x1ScaleSize);
    uint8_t *antiquantScale = (uint8_t *)AscendC::GmAlloc(antiquantSize);
    uint8_t *y = (uint8_t *)AscendC::GmAlloc(ySize);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(100 * 1024 * 1024 * 4);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);

    QuantBatchMatmulV4TilingData* tilingData = reinterpret_cast<QuantBatchMatmulV4TilingData*>(tiling);
    tilingData->vecBlockDimN = 0;
    tilingData->vecBlockDimK = 0;
    tilingData->cubeBlockDimN = 1;
    tilingData->cubeBlockDimM = 1;
    tilingData->cubeBlockDimK = 0;
    tilingData->kPadSize = 0;
    tilingData->nPadSize = 0;
    tilingData->haveBatchA = 0;
    tilingData->haveBatchB = 0;
    tilingData->vecCoreParallel = 0;
    tilingData->reserve1 = 0;
    tilingData->reserve2 = 0;
    tilingData->vecSingleKGroupNum = 0;
    tilingData->vecSingleKTailGroupNum = 0;
    tilingData->AL1Pingpong = 1;
    tilingData->BL1Pingpong = 1;
    tilingData->vecSingleK = 0;
    tilingData->vecSingleN = 0;
    tilingData->vec2SingleM = 0;
    tilingData->vecSingleKTail = 0;
    tilingData->vecSingleNTail = 0;
    tilingData->wInQueueSize = 0;
    tilingData->offsetInQueueSize = 0;
    tilingData->scaleInQueueSize = 0;
    tilingData->wOutQueueSize = 0;
    tilingData->antiQuantTmpBufferSize = 0;
    tilingData->vecCubeNRatio = 0;
    tilingData->vecCubeTailNRatio = 0;
    tilingData->vecCubeKRatio = 0;
    tilingData->vecCubeTailKRatio = 0;
    tilingData->cubeTailM = 0;
    tilingData->cubeTailN = 0;
    tilingData->cubeSingleNLoop = 0;
    tilingData->cubeSingleNTailLoop = 0;
    tilingData->repeatAxisMax = 0;
    tilingData->vecSingleKLoop = 0;
    tilingData->vecSingleNLoop = 0;
    tilingData->vecSingleKTailLoop = 0;
    tilingData->vecSingleNTailLoop = 0;
    tilingData->vec2SingleMLoop = 0;
    tilingData->kAlign = 1024;
    tilingData->nAlign = 704;
    tilingData->kSize = 1024;
    tilingData->nSize = 704;
    tilingData->groupSize = 32;
    tilingData->mSize = 608;
    tilingData->blockBatch = 0;
    tilingData->shapeBatch = 0;
    tilingData->mAubSize = 0;
    tilingData->kAubSize = 0;
    tilingData->nBubSize = 64;
    tilingData->kBubSize = 512;
    tilingData->mCubSize = 0;
    tilingData->nCubSize = 0;
    tilingData->mAL1Size = 32;
    tilingData->kAL1Size = 512;
    tilingData->nBL1Size = 64;
    tilingData->kBL1Size = 512;
    TCubeTiling mmTilingData;
    mmTilingData.usedCoreNum = 0;
    mmTilingData.M = 608;
    mmTilingData.N = 704;
    mmTilingData.Ka = 1024;
    mmTilingData.Kb = 1024;
    mmTilingData.singleCoreM = 32;
    mmTilingData.singleCoreN = 64;
    mmTilingData.singleCoreK = 512;
    mmTilingData.baseM = 32;
    mmTilingData.baseN = 64;
    mmTilingData.baseK = 512;
    mmTilingData.depthA1 = 1;
    mmTilingData.depthB1 = 1;
    mmTilingData.stepM = 1;
    mmTilingData.stepN = 1;
    mmTilingData.isBias = 0;
    mmTilingData.transLength = 0;
    mmTilingData.iterateOrder = 1;
    mmTilingData.shareMode = 0;
    mmTilingData.shareL1Size = 0;
    mmTilingData.shareL0CSize = 0;
    mmTilingData.shareUbSize = 0;
    mmTilingData.batchM = 0;
    mmTilingData.batchN = 0;
    mmTilingData.singleBatchM = 0;
    mmTilingData.singleBatchN = 0;
    mmTilingData.stepKa = 1;
    mmTilingData.stepKb = 1;
    mmTilingData.depthAL1CacheUB = 0;
    mmTilingData.depthBL1CacheUB = 0;
    mmTilingData.dbL0A = 2;
    mmTilingData.dbL0B = 2;
    mmTilingData.dbL0C = 1;
    mmTilingData.ALayoutInfoB = 0;
    mmTilingData.ALayoutInfoS = 0;
    mmTilingData.ALayoutInfoN = 0;
    mmTilingData.ALayoutInfoG = 0;
    mmTilingData.ALayoutInfoD = 0;
    mmTilingData.BLayoutInfoB = 0;
    mmTilingData.BLayoutInfoS = 0;
    mmTilingData.BLayoutInfoN = 0;
    mmTilingData.BLayoutInfoG = 0;
    mmTilingData.BLayoutInfoD = 0;
    mmTilingData.CLayoutInfoB = 0;
    mmTilingData.CLayoutInfoS1 = 0;
    mmTilingData.CLayoutInfoN = 0;
    mmTilingData.CLayoutInfoG = 0;
    mmTilingData.CLayoutInfoS2 = 0;
    mmTilingData.BatchNum = 0;
    mmTilingData.mxTypePara = 0;
    tilingData->matmulTiling = mmTilingData;

    system(
        "cp -r ../../../../matmul/quant_batch_matmul_v4/tests/ut/op_kernel/quant_batch_matmul_v4_data ./");
    system("chmod -R 755 ./quant_batch_matmul_v4_data/");
    system("cd ./quant_batch_matmul_v4_data/ && rm -rf ./*bin");
    system("cd ./quant_batch_matmul_v4_data/ && python3 gen_data.py 608 1024 704 32 4");

    char *path_ = get_current_dir_name();
    string path(path_);
    ReadFile(path + "/quant_batch_matmul_v4_data/x1.bin", xSize, x, xSize);
    ReadFile(path + "/quant_batch_matmul_v4_data/x2.bin", weightSize, weight, weightSize);
    ReadFile(path + "/quant_batch_matmul_v4_data/bias.bin", biasSize, bias, biasSize);
    ReadFile(path + "/quant_batch_matmul_v4_data/x1_scale.bin", x1ScaleSize, x1Scale, x1ScaleSize);
    ReadFile(path + "/quant_batch_matmul_v4_data/x2_scale.bin", antiquantSize, antiquantScale,
             antiquantSize);

    ICPU_SET_TILING_KEY(410);
    ICPU_RUN_KF(quant_batch_matmul_v4, 1, x, weight, bias, x1Scale, antiquantScale, nullptr, nullptr, nullptr, nullptr, nullptr,
                y, workspace, tiling);
    AscendC::GmFree(x);
    AscendC::GmFree(weight);
    AscendC::GmFree(bias);
    AscendC::GmFree(x1Scale);
    AscendC::GmFree(antiquantScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}