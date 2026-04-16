/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include <cstdint>
#define CCE_AICORE 220
#include "rotate_quant.cpp"

using namespace std;

constexpr int32_t TEST_INT_8 = 2;

class rotate_quant_test : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        cout << "rotate_quant_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "rotate_quant_test TearDown" << endl;
    }
};

TEST_F(rotate_quant_test, test_case_bf16_int8)
{
    int32_t M = 4;
    int32_t N = 64;
    int32_t K = 64;
    int32_t numBlocks = 1;

    // In 1C2V mode, two AIV cores write interleaved results, so output buffers
    // need to be sized for aivCoreNum (2) × the logical size.
    int32_t aivCoreNum = 2;
    size_t xSize = static_cast<size_t>(M) * K * sizeof(uint16_t);
    size_t rotSize = static_cast<size_t>(K) * N * sizeof(uint16_t);
    size_t ySize = static_cast<size_t>(aivCoreNum) * M * N * sizeof(int8_t);
    size_t scaleSize = static_cast<size_t>(aivCoreNum) * M * sizeof(float);
    size_t workspaceSize = static_cast<size_t>(M) * N * sizeof(float);
    size_t tilingDataSize = sizeof(RotateQuantOpt::RotateQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* rot = (uint8_t*)AscendC::GmAlloc(rotSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memset_s(x, xSize, 0, xSize);
    memset_s(rot, rotSize, 0, rotSize);
    memset_s(y, ySize, 0, ySize);
    memset_s(scale, scaleSize, 0, scaleSize);
    memset_s(workSpace, workspaceSize, 0, workspaceSize);

    auto* tilingData = reinterpret_cast<RotateQuantOpt::RotateQuantTilingData*>(tiling);
    memset_s(tilingData, tilingDataSize, 0, tilingDataSize);

    tilingData->M = M;
    tilingData->N = N;
    tilingData->K = K;
    tilingData->loopM = 1;
    tilingData->dstType = TEST_INT_8;
    tilingData->stepLoop = 1;
    tilingData->numBlocks = numBlocks;
    tilingData->aicCoreNum = 1;
    tilingData->aivCoreNum = aivCoreNum;
    tilingData->multiRowNumHeadCore = static_cast<uint32_t>(M);
    tilingData->headCoreNum = 1;
    tilingData->rowPerHeadCore = static_cast<uint32_t>(M);
    tilingData->rowPerCubeHeadCore = static_cast<uint32_t>(M);
    tilingData->rowPerCubeTailCore = static_cast<uint32_t>(M);
    tilingData->rowPerVectorTailCore = static_cast<uint32_t>(M);
    tilingData->rowPerVectorLastCore = static_cast<uint32_t>(M);
    tilingData->lastUbRows = static_cast<uint32_t>(M);
    tilingData->ubSize = 196608;

    // Initialize matmulTiling (TCubeTiling)
    int32_t rowsPerCore = tilingData->stepLoop * aivCoreNum * tilingData->multiRowNumHeadCore;
    int32_t matmulM = rowsPerCore * numBlocks;
    tilingData->matmulTiling.usedCoreNum = 1;
    tilingData->matmulTiling.M = matmulM;
    tilingData->matmulTiling.N = K;
    tilingData->matmulTiling.Ka = K;
    tilingData->matmulTiling.Kb = K;
    tilingData->matmulTiling.singleCoreM = matmulM;
    tilingData->matmulTiling.singleCoreN = K;
    tilingData->matmulTiling.singleCoreK = K;
    tilingData->matmulTiling.baseM = 128;
    tilingData->matmulTiling.baseN = 256;
    tilingData->matmulTiling.baseK = 64;
    tilingData->matmulTiling.depthA1 = 8;
    tilingData->matmulTiling.depthB1 = 4;
    tilingData->matmulTiling.stepKa = 4;
    tilingData->matmulTiling.stepKb = 2;
    tilingData->matmulTiling.stepM = 1;
    tilingData->matmulTiling.stepN = 1;
    tilingData->matmulTiling.iterateOrder = 1;
    tilingData->matmulTiling.shareMode = 0;
    tilingData->matmulTiling.isBias = 0;
    tilingData->matmulTiling.transLength = 0;
    tilingData->matmulTiling.dbL0A = 2;
    tilingData->matmulTiling.dbL0B = 2;
    tilingData->matmulTiling.dbL0C = 1;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(rotate_quant, 2, x, rot, y, scale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(rot);
    AscendC::GmFree(y);
    AscendC::GmFree(scale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}

TEST_F(rotate_quant_test, test_case_fp16_int8)
{
    int32_t M = 4;
    int32_t N = 64;
    int32_t K = 64;
    int32_t numBlocks = 1;
    int32_t aivCoreNum = 2;

    size_t xSize = static_cast<size_t>(M) * K * sizeof(uint16_t);
    size_t rotSize = static_cast<size_t>(K) * N * sizeof(uint16_t);
    size_t ySize = static_cast<size_t>(aivCoreNum) * M * N * sizeof(int8_t);
    size_t scaleSize = static_cast<size_t>(aivCoreNum) * M * sizeof(float);
    size_t workspaceSize = static_cast<size_t>(M) * N * sizeof(float);
    size_t tilingDataSize = sizeof(RotateQuantOpt::RotateQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* rot = (uint8_t*)AscendC::GmAlloc(rotSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* scale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workSpace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memset_s(x, xSize, 0, xSize);
    memset_s(rot, rotSize, 0, rotSize);
    memset_s(y, ySize, 0, ySize);
    memset_s(scale, scaleSize, 0, scaleSize);
    memset_s(workSpace, workspaceSize, 0, workspaceSize);

    auto* tilingData = reinterpret_cast<RotateQuantOpt::RotateQuantTilingData*>(tiling);
    memset_s(tilingData, tilingDataSize, 0, tilingDataSize);

    tilingData->M = M;
    tilingData->N = N;
    tilingData->K = K;
    tilingData->loopM = 1;
    tilingData->dstType = TEST_INT_8;
    tilingData->stepLoop = 1;
    tilingData->numBlocks = numBlocks;
    tilingData->aicCoreNum = 1;
    tilingData->aivCoreNum = aivCoreNum;
    tilingData->multiRowNumHeadCore = static_cast<uint32_t>(M);
    tilingData->headCoreNum = 1;
    tilingData->rowPerHeadCore = static_cast<uint32_t>(M);
    tilingData->rowPerCubeHeadCore = static_cast<uint32_t>(M);
    tilingData->rowPerCubeTailCore = static_cast<uint32_t>(M);
    tilingData->rowPerVectorTailCore = static_cast<uint32_t>(M);
    tilingData->rowPerVectorLastCore = static_cast<uint32_t>(M);
    tilingData->lastUbRows = static_cast<uint32_t>(M);
    tilingData->ubSize = 196608;

    // Initialize matmulTiling (TCubeTiling)
    int32_t rowsPerCore2 = tilingData->stepLoop * aivCoreNum * tilingData->multiRowNumHeadCore;
    int32_t matmulM2 = rowsPerCore2 * numBlocks;
    tilingData->matmulTiling.usedCoreNum = 1;
    tilingData->matmulTiling.M = matmulM2;
    tilingData->matmulTiling.N = K;
    tilingData->matmulTiling.Ka = K;
    tilingData->matmulTiling.Kb = K;
    tilingData->matmulTiling.singleCoreM = matmulM2;
    tilingData->matmulTiling.singleCoreN = K;
    tilingData->matmulTiling.singleCoreK = K;
    tilingData->matmulTiling.baseM = 128;
    tilingData->matmulTiling.baseN = 256;
    tilingData->matmulTiling.baseK = 64;
    tilingData->matmulTiling.depthA1 = 8;
    tilingData->matmulTiling.depthB1 = 4;
    tilingData->matmulTiling.stepKa = 4;
    tilingData->matmulTiling.stepKb = 2;
    tilingData->matmulTiling.stepM = 1;
    tilingData->matmulTiling.stepN = 1;
    tilingData->matmulTiling.iterateOrder = 1;
    tilingData->matmulTiling.shareMode = 0;
    tilingData->matmulTiling.isBias = 0;
    tilingData->matmulTiling.transLength = 0;
    tilingData->matmulTiling.dbL0A = 2;
    tilingData->matmulTiling.dbL0B = 2;
    tilingData->matmulTiling.dbL0C = 1;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(rotate_quant, 2, x, rot, y, scale, workSpace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(rot);
    AscendC::GmFree(y);
    AscendC::GmFree(scale);
    AscendC::GmFree(workSpace);
    AscendC::GmFree(tiling);
}
