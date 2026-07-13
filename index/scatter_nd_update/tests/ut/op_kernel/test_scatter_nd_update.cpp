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
#include "scatter_nd_update_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void scatter_nd_update(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR varRef, GM_ADDR workspace, GM_ADDR tiling);

class scatter_nd_update_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "scatter_nd_update_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "scatter_nd_update_kernel_test TearDown\n" << endl; }
};

// NOT_EXCEED_INT32 path: TILING_KEY_NOT_EXCEED_INT32 = 100
TEST_F(scatter_nd_update_kernel_test, scatter_nd_update_not_exceed_int32)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 2;
    const uint64_t varShape1 = 3;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * 1 * sizeof(int32_t);
    const uint64_t updatesSize = 2 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterNdUpdateRegBaseTilingData));
    uint8_t* varGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* varRefGM = (uint8_t*)AscendC::GmAlloc(varSize);

    memset(varGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(varRefGM, 0, varSize);

    ScatterNdUpdateRegBaseTilingData* tilingData =
        reinterpret_cast<ScatterNdUpdateRegBaseTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterNdUpdateRegBaseTilingData));
    tilingData->blockNum = 1;
    tilingData->rankSize = 2;
    tilingData->blockTilingSize = 1;
    tilingData->tailBlockTilingSize = 0;
    tilingData->ubTilingSize = 1;
    tilingData->sliceSize = 1;
    tilingData->outPutShape[0] = varShape0;
    tilingData->outPutShape[1] = varShape1;
    tilingData->outputStorageShapeSize = varShape0 * varShape1;
    tilingData->varInAxis = varShape1;
    tilingData->varStorageInAxis = varShape1;
    tilingData->indexRankSize = 2;
    tilingData->afterAxis = varShape1;
    tilingData->updateLoopSize = 1;
    tilingData->updateTailNum = 0;
    tilingData->indicesLoopSize = 1;
    tilingData->indiceTailNum = 0;
    tilingData->usedCoreNumBefore = 1;
    tilingData->usedCoreNumAfter = 1;
    tilingData->indicesFactor = 1;
    tilingData->afterAxisFactor = 1;
    tilingData->eachCoreAfterAxisCount = varShape1;
    tilingData->tailCoreAfterAxisCount = 0;
    tilingData->isMask = 0;
    tilingData->isDeterminstic = 0;
    tilingData->isDeterminSimt = 0;
    tilingData->IsContiguous = 1;
    tilingData->isSimdNonDeterminstic = 1;

    ICPU_SET_TILING_KEY(100);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, kCoreNum, varGM, indicesGM, updatesGM, varRefGM, workspace, tiling);

    AscendC::GmFree(varRefGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(varGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// EXCEED_INT32 path: TILING_KEY_EXCEED_INT32 = 200
TEST_F(scatter_nd_update_kernel_test, scatter_nd_update_exceed_int32)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t varShape0 = 2;
    const uint64_t varShape1 = 3;
    const uint64_t varSize = varShape0 * varShape1 * sizeof(float);
    const uint64_t indicesSize = 2 * 1 * sizeof(int64_t);
    const uint64_t updatesSize = 2 * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ScatterNdUpdateRegBaseTilingData));
    uint8_t* varGM = (uint8_t*)AscendC::GmAlloc(varSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* updatesGM = (uint8_t*)AscendC::GmAlloc(updatesSize);
    uint8_t* varRefGM = (uint8_t*)AscendC::GmAlloc(varSize);

    memset(varGM, 0, varSize);
    memset(indicesGM, 0, indicesSize);
    memset(updatesGM, 0, updatesSize);
    memset(varRefGM, 0, varSize);

    ScatterNdUpdateRegBaseTilingData* tilingData =
        reinterpret_cast<ScatterNdUpdateRegBaseTilingData*>(tiling);
    memset(tilingData, 0, sizeof(ScatterNdUpdateRegBaseTilingData));
    tilingData->blockNum = 1;
    tilingData->rankSize = 2;
    tilingData->blockTilingSize = 1;
    tilingData->tailBlockTilingSize = 0;
    tilingData->ubTilingSize = 1;
    tilingData->sliceSize = 1;
    tilingData->outPutShape[0] = varShape0;
    tilingData->outPutShape[1] = varShape1;
    tilingData->outputStorageShapeSize = varShape0 * varShape1;
    tilingData->varInAxis = varShape1;
    tilingData->varStorageInAxis = varShape1;
    tilingData->indexRankSize = 2;
    tilingData->afterAxis = varShape1;
    tilingData->updateLoopSize = 1;
    tilingData->updateTailNum = 0;
    tilingData->indicesLoopSize = 1;
    tilingData->indiceTailNum = 0;
    tilingData->usedCoreNumBefore = 1;
    tilingData->usedCoreNumAfter = 1;
    tilingData->indicesFactor = 1;
    tilingData->afterAxisFactor = 1;
    tilingData->eachCoreAfterAxisCount = varShape1;
    tilingData->tailCoreAfterAxisCount = 0;
    tilingData->isMask = 0;
    tilingData->isDeterminstic = 0;
    tilingData->isDeterminSimt = 0;
    tilingData->IsContiguous = 1;
    tilingData->isSimdNonDeterminstic = 1;

    ICPU_SET_TILING_KEY(200);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(scatter_nd_update, kCoreNum, varGM, indicesGM, updatesGM, varRefGM, workspace, tiling);

    AscendC::GmFree(varRefGM);
    AscendC::GmFree(updatesGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(varGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}