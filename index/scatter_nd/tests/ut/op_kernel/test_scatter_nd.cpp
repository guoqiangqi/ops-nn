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
#include "scatter_nd_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void scatter_nd(
    GM_ADDR indices, GM_ADDR x, GM_ADDR shape, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class scatter_nd_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_nd_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_nd_kernel_test TearDown\n" << endl; }
};

// INT_FLOAT_INT32_TILING_KEY = 103: indices=int32, var=float, addr=uint32
TEST_F(scatter_nd_kernel_test, scatter_nd_int32_float_uint32)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 4;
    const uint64_t varShape1 = 8;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * 3 * sizeof(int32_t);
    const uint64_t shapeSize = 2 * sizeof(int64_t);
    const uint64_t ySize = varSize;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterNdTilingData));
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* shapeGM = (uint8_t*)AscendC::GmAlloc(shapeSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(indicesGM, 0, indicesSize);
    memset(xGM, 0, varSize);
    memset(shapeGM, 0, shapeSize);
    memset(yGM, 0, ySize);

    ScatterNdTilingData* tilingData = reinterpret_cast<ScatterNdTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterNdTilingData));
    tilingData->clrBlockNum = 1;
    tilingData->clrBlockTilingSize = varSize;
    tilingData->blockNum = 1;
    tilingData->rankSize = 2;
    tilingData->blockTilingSize = varSize;
    tilingData->ubTilingSize = 256;
    tilingData->sliceSize = varSize;
    tilingData->outPutShape[0] = varShape0;
    tilingData->outPutShape[1] = varShape1;
    tilingData->strideList[0] = varShape1;
    tilingData->strideList[1] = 1;
    tilingData->ubSize = 196608;
    tilingData->rowsInUb = 1;
    tilingData->perCoreHandleCol = varShape1;
    tilingData->perCoreHandleIndices = 2;
    tilingData->perCoreHandleOutputRows = varShape0;
    tilingData->logicCoreNum = 1;
    tilingData->indicesUbFactor = 2;
    tilingData->indicesLoopSize = 1;
    tilingData->updatesUbFactor = varShape1;
    tilingData->updatesLoopSize = 1;
    tilingData->preAxis = 1;
    tilingData->afterAxis = varShape1;
    tilingData->outputSize = varSize;
    tilingData->isDeterminTemplate = 0;

    ICPU_SET_TILING_KEY(103);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd, kCoreNum, indicesGM, xGM, shapeGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(shapeGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// INT_FLOAT_INT64_TILING_KEY = 123: indices=int32, var=float, addr=uint64
TEST_F(scatter_nd_kernel_test, scatter_nd_int32_float_uint64)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 4;
    const uint64_t varShape1 = 8;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * 3 * sizeof(int32_t);
    const uint64_t shapeSize = 2 * sizeof(int64_t);
    const uint64_t ySize = varSize;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterNdTilingData));
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* shapeGM = (uint8_t*)AscendC::GmAlloc(shapeSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(indicesGM, 0, indicesSize);
    memset(xGM, 0, varSize);
    memset(shapeGM, 0, shapeSize);
    memset(yGM, 0, ySize);

    ScatterNdTilingData* tilingData = reinterpret_cast<ScatterNdTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterNdTilingData));
    tilingData->clrBlockNum = 1;
    tilingData->clrBlockTilingSize = varSize;
    tilingData->blockNum = 1;
    tilingData->rankSize = 2;
    tilingData->blockTilingSize = varSize;
    tilingData->ubTilingSize = 256;
    tilingData->sliceSize = varSize;
    tilingData->outPutShape[0] = varShape0;
    tilingData->outPutShape[1] = varShape1;
    tilingData->strideList[0] = varShape1;
    tilingData->strideList[1] = 1;
    tilingData->ubSize = 196608;
    tilingData->rowsInUb = 1;
    tilingData->perCoreHandleCol = varShape1;
    tilingData->perCoreHandleIndices = 2;
    tilingData->perCoreHandleOutputRows = varShape0;
    tilingData->logicCoreNum = 1;
    tilingData->indicesUbFactor = 2;
    tilingData->indicesLoopSize = 1;
    tilingData->updatesUbFactor = varShape1;
    tilingData->updatesLoopSize = 1;
    tilingData->preAxis = 1;
    tilingData->afterAxis = varShape1;
    tilingData->outputSize = varSize;
    tilingData->isDeterminTemplate = 0;

    ICPU_SET_TILING_KEY(123);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd, kCoreNum, indicesGM, xGM, shapeGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(shapeGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}