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

#include "unsorted_segment_min_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void unsorted_segment_min(
    GM_ADDR x, GM_ADDR segment_ids, GM_ADDR num_segments, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

class unsorted_segment_min_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "unsorted_segment_min_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "unsorted_segment_min_kernel_test TearDown\n" << endl; }
};

// SIMT path: TILING_KEY=1000
TEST_F(unsorted_segment_min_kernel_test, unsorted_segment_min_simt)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 4;
    const uint64_t innerDim = 3;
    const uint64_t outputOuterDim = 2;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t numSegmentsSize = sizeof(int32_t);
    const uint64_t ySize = outputOuterDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UnsortedSegmentSimtTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* numSegmentsGM = (uint8_t*)AscendC::GmAlloc(numSegmentsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(numSegmentsGM, 0, numSegmentsSize);
    memset(yGM, 0, ySize);

    UnsortedSegmentSimtTilingData* tilingData = reinterpret_cast<UnsortedSegmentSimtTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UnsortedSegmentSimtTilingData));
    tilingData->inputOuterDim = outerDim;
    tilingData->outputOuterDim = outputOuterDim;
    tilingData->innerDim = innerDim;
    tilingData->maxThread = 1024;

    ICPU_SET_TILING_KEY(1000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unsorted_segment_min, kCoreNum, xGM, segmentIdsGM, numSegmentsGM, yGM, workspace, tiling);

    AscendC::GmFree(numSegmentsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Out Full Load path: TILING_KEY=4000
TEST_F(unsorted_segment_min_kernel_test, unsorted_segment_min_fullload)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 64;
    const uint64_t innerDim = 4;
    const uint64_t outputOuterDim = 8;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t numSegmentsSize = sizeof(int32_t);
    const uint64_t ySize = outputOuterDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UnsortedSegmentOutFlTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* numSegmentsGM = (uint8_t*)AscendC::GmAlloc(numSegmentsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(numSegmentsGM, 0, numSegmentsSize);
    memset(yGM, 0, ySize);

    UnsortedSegmentOutFlTilingData* tilingData = reinterpret_cast<UnsortedSegmentOutFlTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UnsortedSegmentOutFlTilingData));
    tilingData->inputOuterDim = outerDim;
    tilingData->outputOuterDim = outputOuterDim;
    tilingData->innerDim = innerDim;
    tilingData->maxIndexNum = 1024;
    tilingData->oneCoreUbLoopTimes = 1;
    tilingData->rowNumUb = 16;

    ICPU_SET_TILING_KEY(4000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unsorted_segment_min, kCoreNum, xGM, segmentIdsGM, numSegmentsGM, yGM, workspace, tiling);

    AscendC::GmFree(numSegmentsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Sort SIMT path: TILING_KEY=4100
TEST_F(unsorted_segment_min_kernel_test, unsorted_segment_min_sort_simt)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 100;
    const uint64_t innerDim = 2;
    const uint64_t outputOuterDim = 5;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t numSegmentsSize = sizeof(int32_t);
    const uint64_t ySize = outputOuterDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UnsortedSegmentSortSimtTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* numSegmentsGM = (uint8_t*)AscendC::GmAlloc(numSegmentsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(numSegmentsGM, 0, numSegmentsSize);
    memset(yGM, 0, ySize);

    UnsortedSegmentSortSimtTilingData* tilingData = reinterpret_cast<UnsortedSegmentSortSimtTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UnsortedSegmentSortSimtTilingData));
    tilingData->inputOuterDim = outerDim;
    tilingData->outputOuterDim = outputOuterDim;
    tilingData->innerDim = innerDim;
    tilingData->maxIndexNum = 1024;
    tilingData->oneCoreUbLoopTimes = 1;
    tilingData->tailCoreUbLoopTimes = 0;
    tilingData->maxThread = 1024;
    tilingData->usedCoreNum = 1;
    tilingData->sortTmpSize = 4096;
    tilingData->tailIndexNum = 0;

    ICPU_SET_TILING_KEY(4100);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unsorted_segment_min, kCoreNum, xGM, segmentIdsGM, numSegmentsGM, yGM, workspace, tiling);

    AscendC::GmFree(numSegmentsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD Split Col path: TILING_KEY=5000
TEST_F(unsorted_segment_min_kernel_test, unsorted_segment_min_simd_split_col)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 8;
    const uint64_t innerDim = 16384;
    const uint64_t outputOuterDim = 4;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t numSegmentsSize = sizeof(int32_t);
    const uint64_t ySize = outputOuterDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UnsortedSegmentSimdSplitColTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* numSegmentsGM = (uint8_t*)AscendC::GmAlloc(numSegmentsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(numSegmentsGM, 0, numSegmentsSize);
    memset(yGM, 0, ySize);

    UnsortedSegmentSimdSplitColTilingData* tilingData =
        reinterpret_cast<UnsortedSegmentSimdSplitColTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UnsortedSegmentSimdSplitColTilingData));
    tilingData->inputOuterDim = outerDim;
    tilingData->outputOuterDim = outputOuterDim;
    tilingData->innerDim = innerDim;
    tilingData->normBlockData = 512;
    tilingData->tailBlockData = 0;
    tilingData->baseS = 1;
    tilingData->baseA = 1;

    ICPU_SET_TILING_KEY(5000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unsorted_segment_min, kCoreNum, xGM, segmentIdsGM, numSegmentsGM, yGM, workspace, tiling);

    AscendC::GmFree(numSegmentsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD Non Sort path: TILING_KEY=6000
TEST_F(unsorted_segment_min_kernel_test, unsorted_segment_min_simd_non_sort)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 8;
    const uint64_t innerDim = 256;
    const uint64_t outputOuterDim = 4;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t numSegmentsSize = sizeof(int32_t);
    const uint64_t ySize = outputOuterDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UnsortedSegmentSimdNonSortTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* numSegmentsGM = (uint8_t*)AscendC::GmAlloc(numSegmentsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(numSegmentsGM, 0, numSegmentsSize);
    memset(yGM, 0, ySize);

    UnsortedSegmentSimdNonSortTilingData* tilingData =
        reinterpret_cast<UnsortedSegmentSimdNonSortTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UnsortedSegmentSimdNonSortTilingData));
    tilingData->inputOuterDim = outerDim;
    tilingData->outputOuterDim = outputOuterDim;
    tilingData->innerDim = innerDim;
    tilingData->sTileNum = 2;
    tilingData->aTileNum = 8;
    tilingData->normBlockS = 4;
    tilingData->tailBlockS = 0;
    tilingData->normBlockA = 32;
    tilingData->tailBlockA = 0;
    tilingData->baseS = 1;
    tilingData->baseA = 1;
    tilingData->usedCoreNum = 16;

    ICPU_SET_TILING_KEY(6000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unsorted_segment_min, kCoreNum, xGM, segmentIdsGM, numSegmentsGM, yGM, workspace, tiling);

    AscendC::GmFree(numSegmentsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD Dyn Sort path: TILING_KEY=7000
TEST_F(unsorted_segment_min_kernel_test, unsorted_segment_min_simd_dyn_sort)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const uint64_t outerDim = 16;
    const uint64_t innerDim = 128;
    const uint64_t outputOuterDim = 8;
    const uint64_t xSize = outerDim * innerDim * sizeof(float);
    const uint64_t segmentIdsSize = outerDim * sizeof(int32_t);
    const uint64_t numSegmentsSize = sizeof(int32_t);
    const uint64_t ySize = outputOuterDim * innerDim * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(UnsortedSegmentSimdDynSortTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* numSegmentsGM = (uint8_t*)AscendC::GmAlloc(numSegmentsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(numSegmentsGM, 0, numSegmentsSize);
    memset(yGM, 0, ySize);

    UnsortedSegmentSimdDynSortTilingData* tilingData =
        reinterpret_cast<UnsortedSegmentSimdDynSortTilingData*>(tiling);
    memset(tilingData, 0, sizeof(UnsortedSegmentSimdDynSortTilingData));
    tilingData->outputOuterDim = outputOuterDim;
    tilingData->innerDim = innerDim;
    tilingData->sTileNum = 4;
    tilingData->aTileNum = 4;
    tilingData->normBlockS = 4;
    tilingData->tailBlockS = 0;
    tilingData->normBlockA = 32;
    tilingData->tailBlockA = 0;
    tilingData->baseS = 1;
    tilingData->baseA = 1;
    tilingData->sortBaseS = 1;
    tilingData->sortBaseA = 1;
    tilingData->sortSharedBufSize = 4096;
    tilingData->idCastMode = 0;

    ICPU_SET_TILING_KEY(7000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(unsorted_segment_min, kCoreNum, xGM, segmentIdsGM, numSegmentsGM, yGM, workspace, tiling);

    AscendC::GmFree(numSegmentsGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}