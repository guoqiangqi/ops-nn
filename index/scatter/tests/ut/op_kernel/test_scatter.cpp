/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <array>
#include <vector>
#include <iostream>
#include <string>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "scatter_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void scatter(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class scatter_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_kernel_test TearDown\n" << endl; }

    // One-core SIMT test: uses ScatterSimt<float, int32_t, uint32_t>
    static void RunOneCoreSimtTest(int tilingKey)
    {
        const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
        const int kCoreNum = 48;

        const int64_t inputDim0 = 2;
        const int64_t inputDim1 = 3;
        const int64_t inputDim2 = 4;
        const int64_t inputDim3 = 5;
        const int64_t updatesDim0 = 2;
        const int64_t updatesDim1 = 3;
        const int64_t updatesDim2 = 1;
        const int64_t updatesDim3 = 5;
        const int32_t indicesDim = 1;
        const int32_t axis = -2;

        const int64_t inputCount = inputDim0 * inputDim1 * inputDim2 * inputDim3;
        const int64_t updatesCount = updatesDim0 * updatesDim1 * updatesDim2 * updatesDim3;
        const int64_t indicesCount = updatesDim0 * indicesDim;

        const size_t varSize = inputCount * sizeof(float);
        const size_t indicesSize = indicesCount * sizeof(int32_t);
        const size_t updatesSize = updatesCount * sizeof(float);

        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterTilingData));
        uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(varSize);
        uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
        uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
        uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(varSize);

        memset(xGM, 0, varSize);
        memset(indicesGM, 0, indicesSize);
        memset(updatesGM, 0, updatesSize);
        memset(yGM, 0, varSize);

        ScatterTilingData* tilingData = reinterpret_cast<ScatterTilingData*>(tiling);
        memset(tilingData, 0, sizeof(ScatterTilingData));
        tilingData->tilingKey = tilingKey;
        tilingData->ubSize = 196608;
        tilingData->aivCoreNum = 1;
        tilingData->tailCoreNum = 0;
        tilingData->blockFactor = updatesCount;
        tilingData->axis = axis;
        tilingData->indicesDim = indicesDim;
        tilingData->inputDim0 = inputDim0;
        tilingData->inputDim1 = inputDim1;
        tilingData->inputDim2 = inputDim2;
        tilingData->inputDim3 = inputDim3;
        tilingData->updatesDim0 = updatesDim0;
        tilingData->updatesDim1 = updatesDim1;
        tilingData->updatesDim2 = updatesDim2;
        tilingData->updatesDim3 = updatesDim3;
        tilingData->dtypeSize = sizeof(float);
        tilingData->simtUsedCore = 1;
        tilingData->simtPerCoreNum = updatesCount;
        tilingData->simtTailCoreNum = 0;
        tilingData->simtThreadNum = 1024;

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(scatter, kCoreNum, xGM, indicesGM, updatesGM, yGM, workspace, tiling);

        AscendC::GmFree(yGM);
        AscendC::GmFree(updatesGM);
        AscendC::GmFree(indicesGM);
        AscendC::GmFree(xGM);
        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
    }

    // Regular SIMT test: uses Scatter<float, int32_t, uint32_t>
    static void RunSimtTest(int tilingKey, int64_t aivCoreNum, int64_t blockFactor)
    {
        const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
        const int kCoreNum = 48;

        const int64_t inputDim0 = 2;
        const int64_t inputDim1 = 3;
        const int64_t inputDim2 = 4;
        const int64_t inputDim3 = 5;
        const int64_t updatesDim0 = 2;
        const int64_t updatesDim1 = 3;
        const int64_t updatesDim2 = 1;
        const int64_t updatesDim3 = 5;
        const int32_t indicesDim = 1;
        const int32_t axis = -2;

        const int64_t inputCount = inputDim0 * inputDim1 * inputDim2 * inputDim3;
        const int64_t updatesCount = updatesDim0 * updatesDim1 * updatesDim2 * updatesDim3;
        const int64_t indicesCount = updatesDim0 * indicesDim;

        const size_t varSize = inputCount * sizeof(float);
        const size_t indicesSize = indicesCount * sizeof(int32_t);
        const size_t updatesSize = updatesCount * sizeof(float);

        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterTilingData));
        uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(varSize);
        uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
        uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
        uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(varSize);

        memset(xGM, 0, varSize);
        memset(indicesGM, 0, indicesSize);
        memset(updatesGM, 0, updatesSize);
        memset(yGM, 0, varSize);

        ScatterTilingData* tilingData = reinterpret_cast<ScatterTilingData*>(tiling);
        memset(tilingData, 0, sizeof(ScatterTilingData));
        tilingData->tilingKey = tilingKey;
        tilingData->ubSize = 196608;
        tilingData->aivCoreNum = aivCoreNum;
        tilingData->tailCoreNum = 0;
        tilingData->blockFactor = blockFactor;
        tilingData->axis = axis;
        tilingData->indicesDim = indicesDim;
        tilingData->inputDim0 = inputDim0;
        tilingData->inputDim1 = inputDim1;
        tilingData->inputDim2 = inputDim2;
        tilingData->inputDim3 = inputDim3;
        tilingData->updatesDim0 = updatesDim0;
        tilingData->updatesDim1 = updatesDim1;
        tilingData->updatesDim2 = updatesDim2;
        tilingData->updatesDim3 = updatesDim3;
        tilingData->dtypeSize = sizeof(float);

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(scatter, kCoreNum, xGM, indicesGM, updatesGM, yGM, workspace, tiling);

        AscendC::GmFree(yGM);
        AscendC::GmFree(updatesGM);
        AscendC::GmFree(indicesGM);
        AscendC::GmFree(xGM);
        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
    }

    // SIMD test: uses ScatterSimd
    static void RunSimdTest(int tilingKey)
    {
        const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
        const int kCoreNum = 48;

        const int64_t inputDim0 = 1;
        const int64_t inputDim1 = 1;
        const int64_t inputDim2 = 4096;
        const int64_t inputDim3 = 256;
        const int64_t updatesDim0 = 1;
        const int64_t updatesDim1 = 1;
        const int64_t updatesDim2 = 1;
        const int64_t updatesDim3 = 256;
        const int32_t indicesDim = 1;
        const int32_t axis = -2;

        const int64_t inputCount = inputDim0 * inputDim1 * inputDim2 * inputDim3;
        const int64_t updatesCount = updatesDim0 * updatesDim1 * updatesDim2 * updatesDim3;
        const int64_t indicesCount = updatesDim0 * indicesDim;

        const size_t varSize = inputCount * sizeof(float);
        const size_t indicesSize = indicesCount * sizeof(int32_t);
        const size_t updatesSize = updatesCount * sizeof(float);

        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterTilingData));
        uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(varSize);
        uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
        uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
        uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(varSize);

        memset(xGM, 0, varSize);
        memset(indicesGM, 0, indicesSize);
        memset(updatesGM, 0, updatesSize);
        memset(yGM, 0, varSize);

        ScatterTilingData* tilingData = reinterpret_cast<ScatterTilingData*>(tiling);
        memset(tilingData, 0, sizeof(ScatterTilingData));
        tilingData->tilingKey = tilingKey;
        tilingData->ubSize = 196608;
        tilingData->aivCoreNum = kCoreNum;
        tilingData->tailCoreNum = 0;
        tilingData->blockFactor = 1;
        tilingData->axis = axis;
        tilingData->indicesDim = indicesDim;
        tilingData->inputDim0 = inputDim0;
        tilingData->inputDim1 = inputDim1;
        tilingData->inputDim2 = inputDim2;
        tilingData->inputDim3 = inputDim3;
        tilingData->updatesDim0 = updatesDim0;
        tilingData->updatesDim1 = updatesDim1;
        tilingData->updatesDim2 = updatesDim2;
        tilingData->updatesDim3 = updatesDim3;
        tilingData->dtypeSize = sizeof(float);
        tilingData->normBlockColNum = 256;
        tilingData->indicesUbFactor = 256;
        tilingData->updatesColUbFactor = 256;
        tilingData->indicesLoop = 1;
        tilingData->indicesTailLoopNum = 0;
        tilingData->updatesNormBlockColLoop = 1;
        tilingData->updatesTailBlockColLoop = 0;
        tilingData->updatesNormBlockTailLoopSize = 256;
        tilingData->updatesTailBlockTailLoopSize = 0;

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(scatter, kCoreNum, xGM, indicesGM, updatesGM, yGM, workspace, tiling);

        AscendC::GmFree(yGM);
        AscendC::GmFree(updatesGM);
        AscendC::GmFree(indicesGM);
        AscendC::GmFree(xGM);
        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
    }
};

// One-core SIMT, int32 indices, float data, tiling key = 304
TEST_F(scatter_kernel_test, scatter_kernel_test_onecore_int32_float)
{
    RunOneCoreSimtTest(304);
}

// Regular SIMT, int32 indices, float data, single core, tiling key = 4
TEST_F(scatter_kernel_test, scatter_kernel_test_simt_int32_float)
{
    RunSimtTest(4, 1, 30);
}

// SIMD path, tiling key = 100
TEST_F(scatter_kernel_test, scatter_kernel_test_simd)
{
    RunSimdTest(100);
}