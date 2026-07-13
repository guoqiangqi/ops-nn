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

class SparseSegmentMeanSimtTilingData {
public:
    int64_t needCoreNum;
    int64_t innerSize;
    int64_t gatherSize;
    int64_t segmentNum;
    int64_t outterSize;
    int64_t threadNumX;
    int64_t threadNumY;
    int64_t perCoreSegmentNum;
    int64_t resSegmentNum;
    int64_t normalCoreSegmentNum;
    int64_t secondToLastCoreSegmentNum;
    int64_t lastCoreSegmentNum;
    int64_t specialBlockTiling;
};

class SparseSegmentMeanSimdTilingData {
public:
    int64_t tilingkey;
    int64_t usedCoreNum;
    int64_t innerSize;
    int64_t gatherSize;
    int64_t xBufferSize;
    int64_t yBufferSize;
    int64_t sharedTmpBufferSize;
    int64_t normalCoreInnerNum;
    int64_t tailCoreInnerNum;
    int64_t innerOuter;
    int64_t normalCoreIndicesNum;
    int64_t tailCoreIndicesNum;
    int64_t indicesOuter;
    int64_t perCoreInnerElements;
    int64_t tailCoreInnerElements;
    int64_t normalCoreProcessNumForClear;
    int64_t tailCoreProcessNumForClear;
    int64_t usedCoreNumForClear;
    int64_t inBufferSize;
    int64_t outBufferSize;
    int64_t usedCoreNumForMulCore;
    int64_t workspaceBufferSize;
};

extern "C" __global__ __aicore__ void sparse_segment_mean(
    GM_ADDR x, GM_ADDR indices, GM_ADDR segment_ids, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class sparse_segment_mean_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "sparse_segment_mean_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "sparse_segment_mean_kernel_test TearDown\n" << endl; }
};

// SIMD path: TILING_KEY=100
TEST_F(sparse_segment_mean_kernel_test, sparse_segment_mean_simd)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const int64_t innerSize = 3;
    const int64_t gatherSize = 3;
    const int64_t xSize = 4 * innerSize * sizeof(float);
    const int64_t indicesSize = gatherSize * sizeof(int32_t);
    const int64_t segmentIdsSize = gatherSize * sizeof(int32_t);
    const int64_t ySize = 4 * innerSize * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SparseSegmentMeanSimdTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(indicesGM, 0, indicesSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(yGM, 0, ySize);

    SparseSegmentMeanSimdTilingData* tilingData = reinterpret_cast<SparseSegmentMeanSimdTilingData*>(tiling);
    memset(tilingData, 0, sizeof(SparseSegmentMeanSimdTilingData));
    tilingData->tilingkey = 100;
    tilingData->usedCoreNum = 1;
    tilingData->innerSize = innerSize;
    tilingData->gatherSize = gatherSize;
    tilingData->xBufferSize = 4 * innerSize;
    tilingData->yBufferSize = 4 * innerSize;
    tilingData->sharedTmpBufferSize = 0;
    tilingData->normalCoreInnerNum = innerSize;
    tilingData->normalCoreIndicesNum = gatherSize;
    tilingData->perCoreInnerElements = 4 * innerSize;
    tilingData->normalCoreProcessNumForClear = 4 * innerSize;
    tilingData->usedCoreNumForClear = 1;

    ICPU_SET_TILING_KEY(100);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sparse_segment_mean, kCoreNum, xGM, indicesGM, segmentIdsGM, yGM, workspace, tiling);

    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMT path: TILING_KEY=200
TEST_F(sparse_segment_mean_kernel_test, sparse_segment_mean_simt)
{
    const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
    const int kCoreNum = 48;

    const int64_t innerSize = 3;
    const int64_t outterSize = 4;
    const int64_t gatherSize = 3;
    const int64_t segmentNum = 2;
    const int64_t xSize = outterSize * innerSize * sizeof(float);
    const int64_t indicesSize = gatherSize * sizeof(int32_t);
    const int64_t segmentIdsSize = gatherSize * sizeof(int32_t);
    const int64_t ySize = segmentNum * innerSize * sizeof(float);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SparseSegmentMeanSimtTilingData));
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* segmentIdsGM = (uint8_t*)AscendC::GmAlloc(segmentIdsSize);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(ySize);

    memset(xGM, 0, xSize);
    memset(indicesGM, 0, indicesSize);
    memset(segmentIdsGM, 0, segmentIdsSize);
    memset(yGM, 0, ySize);

    SparseSegmentMeanSimtTilingData* tilingData = reinterpret_cast<SparseSegmentMeanSimtTilingData*>(tiling);
    memset(tilingData, 0, sizeof(SparseSegmentMeanSimtTilingData));
    tilingData->needCoreNum = 1;
    tilingData->innerSize = innerSize;
    tilingData->gatherSize = gatherSize;
    tilingData->segmentNum = segmentNum;
    tilingData->outterSize = outterSize;
    tilingData->threadNumX = 1;
    tilingData->threadNumY = 1;
    tilingData->perCoreSegmentNum = segmentNum;
    tilingData->normalCoreSegmentNum = segmentNum;

    ICPU_SET_TILING_KEY(200);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sparse_segment_mean, kCoreNum, xGM, indicesGM, segmentIdsGM, yGM, workspace, tiling);

    AscendC::GmFree(segmentIdsGM);
    AscendC::GmFree(indicesGM);
    AscendC::GmFree(yGM);
    AscendC::GmFree(xGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}