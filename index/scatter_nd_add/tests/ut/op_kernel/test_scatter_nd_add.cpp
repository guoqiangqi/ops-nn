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
#include "scatter_nd_add_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void scatter_nd_add(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class scatter_nd_add_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_nd_add_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_nd_add_kernel_test TearDown\n" << endl; }
};

// FP32 not exceed uint32: TILING_KEY_FP32_NOT_EXCEED_UINT32 = 100
TEST_F(scatter_nd_add_kernel_test, scatter_nd_add_fp32_not_exceed_uint32)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 4;
    const uint64_t varShape1 = 8;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * 3 * sizeof(int32_t);
    const uint64_t updatesSize = 2 * sizeof(float);
    const uint64_t ySize = varSize;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterNdAdd::ScatterNdAddRegBaseTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(yGM, 0, ySize);

    ScatterNdAdd::ScatterNdAddRegBaseTilingData* tilingData =
        reinterpret_cast<ScatterNdAdd::ScatterNdAddRegBaseTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterNdAdd::ScatterNdAddRegBaseTilingData));
    tilingData->blockNum = 1;
    tilingData->rankSize = 2;
    tilingData->blockTilingSize = varSize;
    tilingData->ubTilingSize = 256;
    tilingData->sliceSize = varSize;
    tilingData->outPutShape[0] = varShape0;
    tilingData->outPutShape[1] = varShape1;
    tilingData->strideList[0] = varShape1;
    tilingData->strideList[1] = 1;
    tilingData->indiceCastMode = 0;
    tilingData->varInAxis = varShape0;
    tilingData->indexRankSize = 2;
    tilingData->afterAxis = varShape1;
    tilingData->updateLoopSize = 1;
    tilingData->updateTailNum = 0;
    tilingData->indicesLoopSize = 1;
    tilingData->indiceTailNum = 0;
    tilingData->usedCoreNumBefore = 1;
    tilingData->usedCoreNumAfter = 1;
    tilingData->indicesFactor = 2;
    tilingData->afterAxisFactor = varShape1;
    tilingData->eachCoreAfterAxisCount = varShape1;
    tilingData->eachCoreIndexCount = 2;
    tilingData->eachCoreVarCount = varShape0 * varShape1;
    tilingData->isDeterminstic = 0;
    tilingData->isSimdNonDeterminstic = 0;
    tilingData->isSort = 0;

    ICPU_SET_TILING_KEY(100);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_add, kCoreNum, xGM, indicesGM, updatesGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// FP16 not exceed uint32: TILING_KEY_FP16_NOT_EXCEED_UINT32 = 101
TEST_F(scatter_nd_add_kernel_test, scatter_nd_add_fp16_not_exceed_uint32)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 4;
    const uint64_t varShape1 = 8;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * 3 * sizeof(int32_t);
    const uint64_t updatesSize = 2 * sizeof(float);
    const uint64_t ySize = varSize;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterNdAdd::ScatterNdAddRegBaseTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(yGM, 0, ySize);

    ScatterNdAdd::ScatterNdAddRegBaseTilingData* tilingData =
        reinterpret_cast<ScatterNdAdd::ScatterNdAddRegBaseTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterNdAdd::ScatterNdAddRegBaseTilingData));
    tilingData->blockNum = 1;
    tilingData->rankSize = 2;
    tilingData->blockTilingSize = varSize;
    tilingData->ubTilingSize = 256;
    tilingData->sliceSize = varSize;
    tilingData->outPutShape[0] = varShape0;
    tilingData->outPutShape[1] = varShape1;
    tilingData->strideList[0] = varShape1;
    tilingData->strideList[1] = 1;
    tilingData->indiceCastMode = 0;
    tilingData->varInAxis = varShape0;
    tilingData->indexRankSize = 2;
    tilingData->afterAxis = varShape1;
    tilingData->updateLoopSize = 1;
    tilingData->updateTailNum = 0;
    tilingData->indicesLoopSize = 1;
    tilingData->indiceTailNum = 0;
    tilingData->usedCoreNumBefore = 1;
    tilingData->usedCoreNumAfter = 1;
    tilingData->indicesFactor = 2;
    tilingData->afterAxisFactor = varShape1;
    tilingData->eachCoreAfterAxisCount = varShape1;
    tilingData->eachCoreIndexCount = 2;
    tilingData->eachCoreVarCount = varShape0 * varShape1;
    tilingData->isDeterminstic = 0;
    tilingData->isSimdNonDeterminstic = 0;
    tilingData->isSort = 0;

    ICPU_SET_TILING_KEY(101);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_add, kCoreNum, xGM, indicesGM, updatesGM, yGM, workspace, tiling);

    AscendC::GmFree(yGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}