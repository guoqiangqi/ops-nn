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

struct SegmentSumSimtTilingData {
    uint64_t outerDim;
    uint64_t innerDim;
    uint64_t initNumPerCore;
    uint64_t initNumTailCore;
    uint32_t isDeterministic;
    uint32_t maxSegIdsInUb;
    int32_t loopTimes;
    int32_t loopTimesTailCore;
    uint32_t segIdsPerLoop;
    uint32_t segIdsPerLoopTailCore;
    uint32_t segIdsTailLoop;
    uint32_t segIdsTailLoopTailCore;
};

struct SegmentSumSimdTilingData {
    int64_t needCoreNum;
    int64_t innerDim;
    int64_t xBufferSize;
    int64_t segmentIdBufferSize;
    int64_t yBufferSize;
    int64_t usedCoreNumForClear;
    int64_t normalCoreClearNum;
    int64_t tailCoreClearNum;
    int64_t blockNumInRow;
    int64_t blockNumInCol;
    int64_t normalCoreInnerNum;
    int64_t normalCoreOutterNum;
    int64_t normalCoreRowUbLoop;
    int64_t normalCoreNormalLoopOutters;
    int64_t normalCoreTailLoopOutters;
    int64_t tailCoreRowUbLoop;
    int64_t tailCoreNormalLoopOutters;
    int64_t tailCoreTailLoopOutters;
    int64_t normalCoreColUbLoop;
    int64_t normalCoreNormalLoopInners;
    int64_t normalCoreTailLoopInners;
    int64_t tailCoreColUbLoop;
    int64_t tailCoreNormalLoopInners;
    int64_t tailCoreTailLoopInners;
    int64_t usedCoreNumForMultAdd;
    int64_t normalCoreMultAddInners;
    int64_t normalCoreMultAddInnerLoop;
    int64_t normalCoreMultAddNormalLoopInners;
    int64_t normalCoreMultAddTailLoopInners;
    int64_t tailCoreMultAddInnerLoop;
    int64_t tailCoreMultAddNormalLoopInners;
    int64_t tailCoreMultAddTailLoopInners;
    int64_t multAddXBufferSize;
    int64_t multAddIdsBufferSize;
    int64_t multAddYBufferSize;
};

extern "C" __global__ __aicore__ void segment_sum(
    GM_ADDR x, GM_ADDR segment_ids, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class segment_sum_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "segment_sum_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "segment_sum_kernel_test TearDown\n" << endl; }
};

// SIMT path: TILING_KEY=1000
TEST_F(segment_sum_kernel_test, segment_sum_simt)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 4;
    const uint64_t innerDim = 3;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t ySize = outerDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SegmentSumSimtTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(yGM, 0, ySize);

    SegmentSumSimtTilingData* tilingData = reinterpret_cast<SegmentSumSimtTilingData*>(tiling);
    memset(tilingData, 0, sizeof(SegmentSumSimtTilingData));
    tilingData->outerDim = outerDim;
    tilingData->innerDim = innerDim;
    tilingData->initNumPerCore = outerDim;
    tilingData->initNumTailCore = 0;
    tilingData->isDeterministic = 0;
    tilingData->maxSegIdsInUb = 1;
    tilingData->loopTimes = 1;
    tilingData->loopTimesTailCore = 0;
    tilingData->segIdsPerLoop = outerDim;
    tilingData->segIdsPerLoopTailCore = 0;
    tilingData->segIdsTailLoop = 0;
    tilingData->segIdsTailLoopTailCore = 0;

    ICPU_SET_TILING_KEY(1000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(segment_sum, kCoreNum, xGM, segmentIdsGM, yGM, workspace, tiling);

    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD path: TILING_KEY=2000
TEST_F(segment_sum_kernel_test, segment_sum_simd)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 8;
    const uint64_t innerDim = 16;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t ySize = outerDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SegmentSumSimdTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(yGM, 0, ySize);

    SegmentSumSimdTilingData* tilingData = reinterpret_cast<SegmentSumSimdTilingData*>(tiling);
    memset(tilingData, 0, sizeof(SegmentSumSimdTilingData));
    tilingData->needCoreNum = 1;
    tilingData->innerDim = innerDim;
    tilingData->xBufferSize = outerDim * innerDim;
    tilingData->segmentIdBufferSize = outerDim;
    tilingData->yBufferSize = outerDim * innerDim;
    tilingData->usedCoreNumForClear = 1;
    tilingData->normalCoreClearNum = outerDim * innerDim;
    tilingData->blockNumInRow = 1;
    tilingData->blockNumInCol = 1;
    tilingData->normalCoreInnerNum = innerDim;
    tilingData->normalCoreOutterNum = outerDim;
    tilingData->normalCoreRowUbLoop = 1;
    tilingData->normalCoreNormalLoopOutters = outerDim;
    tilingData->normalCoreColUbLoop = 1;
    tilingData->normalCoreNormalLoopInners = innerDim;

    ICPU_SET_TILING_KEY(2000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(segment_sum, kCoreNum, xGM, segmentIdsGM, yGM, workspace, tiling);

    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}