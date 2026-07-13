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
#endif

using namespace std;

class UniqueConsecutiveTilingData {
public:
    int64_t totalSize;
    int64_t useCoreNums;
    int64_t tileLengthPerCore;
    int64_t tileLengthTailCore;
    int64_t adjUbTileLength;
    int64_t valueQueueSize;
    int64_t countQueueSize;
    int64_t idxQueueSize;
    int64_t collectingCntBufSize;
    int64_t offsetCntBufSize;
    int64_t prevIdxBufSize;
    int64_t shapeBufSize;
};

extern "C" __global__ __aicore__ void unique_consecutive(
    GM_ADDR x, GM_ADDR y, GM_ADDR idx, GM_ADDR count, GM_ADDR shape_out, GM_ADDR workspace, GM_ADDR tiling);

class unique_consecutive_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "unique_consecutive_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "unique_consecutive_kernel_test TearDown\n" << endl; }
};

// Single core with count, TILING_KEY=11
TEST_F(unique_consecutive_kernel_test, unique_consecutive_single_core)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const int64_t totalSize = 8;
    const int64_t xSize = totalSize * sizeof(float);
    const int64_t ySize = totalSize * sizeof(float);
    const int64_t idxSize = totalSize * sizeof(int32_t);
    const int64_t countSize = totalSize * sizeof(int32_t);
    const int64_t shapeOutSize = 3 * 2 * sizeof(int64_t);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UniqueConsecutiveTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* idxGM = (uint8_t*)AscendC::GmAlloc(idxSize);
    uint8_t* countGM = (uint8_t*)AscendC::GmAlloc(countSize);
    uint8_t* shapeOutGM = (uint8_t*)AscendC::GmAlloc(shapeOutSize);

    memset(xGM, 0, xSize);
    memset(yGM, 0, ySize);
    memset(idxGM, 0, idxSize);
    memset(countGM, 0, countSize);
    memset(shapeOutGM, 0, shapeOutSize);

    UniqueConsecutiveTilingData* tilingData = reinterpret_cast<UniqueConsecutiveTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UniqueConsecutiveTilingData));
    tilingData->totalSize = totalSize;
    tilingData->useCoreNums = 1;
    tilingData->tileLengthPerCore = totalSize;
    tilingData->tileLengthTailCore = 0;
    tilingData->adjUbTileLength = totalSize;
    tilingData->valueQueueSize = totalSize;
    tilingData->countQueueSize = totalSize;
    tilingData->idxQueueSize = totalSize;
    tilingData->collectingCntBufSize = totalSize;
    tilingData->offsetCntBufSize = totalSize;
    tilingData->prevIdxBufSize = totalSize;
    tilingData->shapeBufSize = 3 * 2;

    ICPU_SET_TILING_KEY(11);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unique_consecutive, kCoreNum, xGM, yGM, idxGM, countGM, shapeOutGM, workspace, tiling);

    AscendC::GmFree(shapeOutGM);
    AscendC::GmFree(countGM);
    AscendC::GmFree(idxGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Multi-core with count, TILING_KEY=21
TEST_F(unique_consecutive_kernel_test, unique_consecutive_multi_core)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const int64_t totalSize = 1024;
    const int64_t tileLengthPerCore = 128;
    const int64_t useCoreNums = 8;
    const int64_t xSize = totalSize * sizeof(float);
    const int64_t ySize = totalSize * sizeof(float);
    const int64_t idxSize = totalSize * sizeof(int32_t);
    const int64_t countSize = totalSize * sizeof(int32_t);
    const int64_t shapeOutSize = 3 * 2 * sizeof(int64_t);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UniqueConsecutiveTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* idxGM = (uint8_t*)AscendC::GmAlloc(idxSize);
    uint8_t* countGM = (uint8_t*)AscendC::GmAlloc(countSize);
    uint8_t* shapeOutGM = (uint8_t*)AscendC::GmAlloc(shapeOutSize);

    memset(xGM, 0, xSize);
    memset(yGM, 0, ySize);
    memset(idxGM, 0, idxSize);
    memset(countGM, 0, countSize);
    memset(shapeOutGM, 0, shapeOutSize);

    UniqueConsecutiveTilingData* tilingData = reinterpret_cast<UniqueConsecutiveTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UniqueConsecutiveTilingData));
    tilingData->totalSize = totalSize;
    tilingData->useCoreNums = useCoreNums;
    tilingData->tileLengthPerCore = tileLengthPerCore;
    tilingData->tileLengthTailCore = 0;
    tilingData->adjUbTileLength = tileLengthPerCore;
    tilingData->valueQueueSize = tileLengthPerCore;
    tilingData->countQueueSize = tileLengthPerCore;
    tilingData->idxQueueSize = tileLengthPerCore;
    tilingData->collectingCntBufSize = tileLengthPerCore;
    tilingData->offsetCntBufSize = tileLengthPerCore;
    tilingData->prevIdxBufSize = tileLengthPerCore;
    tilingData->shapeBufSize = 3 * 2;

    ICPU_SET_TILING_KEY(21);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unique_consecutive, kCoreNum, xGM, yGM, idxGM, countGM, shapeOutGM, workspace, tiling);

    AscendC::GmFree(shapeOutGM);
    AscendC::GmFree(countGM);
    AscendC::GmFree(idxGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}