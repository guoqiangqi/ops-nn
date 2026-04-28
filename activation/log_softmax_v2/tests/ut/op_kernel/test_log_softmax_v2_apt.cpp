/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_log_softmax_v2_apt.cpp
 * \brief op_kernel UT for log_softmax_v2
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "log_softmax_v2_tiling_def.h"

extern "C" __global__ __aicore__ void log_softmax_v2(
    GM_ADDR logits, GM_ADDR logsoftmax, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

#define TILINGKEY_AR_SMALL_R 500
#define TILINGKEY_AR 1000
#define TILINGKEY_AR_RECOMPUTE 2000
#define TILINGKEY_ARA 10000
#define TILINGKEY_ARA_RECOMPUTE 20000

class log_softmax_v2_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "log_softmax_v2_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "log_softmax_v2_test TearDown\n" << endl;
    }
};

TEST_F(log_softmax_v2_test, test_case_ar_small_r_fp32)
{
    int64_t totalA0Len = 8;
    int64_t totalRLen = 10;
    int64_t totalTiles = 1;
    int64_t tilesPerCore = 1;
    int64_t tileA0Len = 8;
    int64_t tileA0Tail = 8;
    int64_t rTileBase = 8;
    int64_t rAligned = 16;

    size_t xByteSize = totalA0Len * totalRLen * sizeof(DTYPE_LOGITS);
    size_t yByteSize = totalA0Len * rAligned * sizeof(DTYPE_LOGSOFTMAX);
    size_t tilingDataSize = sizeof(SoftmaxV2ArSmallRTilingData);
    uint32_t blockDim = 1;

    uint8_t* logits = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* logsoftmax = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxV2ArSmallRTilingData* tilingData = reinterpret_cast<SoftmaxV2ArSmallRTilingData*>(tiling);

    tilingData->set_totalA0Len(totalA0Len);
    tilingData->set_totalRLen(totalRLen);
    tilingData->set_totalTiles(totalTiles);
    tilingData->set_tilesPerCore(tilesPerCore);
    tilingData->set_tileA0Len(tileA0Len);
    tilingData->set_tileA0Tail(tileA0Tail);
    tilingData->set_rTileBase(rTileBase);
    tilingData->set_rAligned(rAligned);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_AR_SMALL_R);

    ICPU_RUN_KF(log_softmax_v2, blockDim, logits, logsoftmax, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(logits);
    AscendC::GmFree(logsoftmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(log_softmax_v2_test, test_case_ar_small_r_fp32_multi_tiles)
{
    int64_t totalA0Len = 16;
    int64_t totalRLen = 8;
    int64_t totalTiles = 2;
    int64_t tilesPerCore = 2;
    int64_t tileA0Len = 8;
    int64_t tileA0Tail = 8;
    int64_t rTileBase = 8;
    int64_t rAligned = 8;

    size_t xByteSize = totalA0Len * totalRLen * sizeof(DTYPE_LOGITS);
    size_t yByteSize = totalA0Len * rAligned * sizeof(DTYPE_LOGSOFTMAX);
    size_t tilingDataSize = sizeof(SoftmaxV2ArSmallRTilingData);
    uint32_t blockDim = 1;

    uint8_t* logits = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* logsoftmax = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxV2ArSmallRTilingData* tilingData = reinterpret_cast<SoftmaxV2ArSmallRTilingData*>(tiling);

    tilingData->set_totalA0Len(totalA0Len);
    tilingData->set_totalRLen(totalRLen);
    tilingData->set_totalTiles(totalTiles);
    tilingData->set_tilesPerCore(tilesPerCore);
    tilingData->set_tileA0Len(tileA0Len);
    tilingData->set_tileA0Tail(tileA0Tail);
    tilingData->set_rTileBase(rTileBase);
    tilingData->set_rAligned(rAligned);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_AR_SMALL_R);

    ICPU_RUN_KF(log_softmax_v2, blockDim, logits, logsoftmax, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(logits);
    AscendC::GmFree(logsoftmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(log_softmax_v2_test, test_case_ar_full_load_fp32)
{
    int64_t a = 4;
    int64_t r = 128;
    int64_t rAligned = 128;
    int64_t ubFactor = 4;
    int64_t aBlockFactor = 4;
    int64_t rLoopCount = 16;

    size_t xByteSize = a * r * sizeof(DTYPE_LOGITS);
    size_t yByteSize = a * rAligned * sizeof(DTYPE_LOGSOFTMAX);
    size_t tilingDataSize = sizeof(SoftmaxV2ARTilingData);
    uint32_t blockDim = 1;

    uint8_t* logits = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* logsoftmax = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxV2ARTilingData* tilingData = reinterpret_cast<SoftmaxV2ARTilingData*>(tiling);

    tilingData->set_a(a);
    tilingData->set_r(r);
    tilingData->set_rAligned(rAligned);
    tilingData->set_ubFactor(ubFactor);
    tilingData->set_aBlockFactor(aBlockFactor);
    tilingData->set_rLoopCount(rLoopCount);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_AR);

    ICPU_RUN_KF(log_softmax_v2, blockDim, logits, logsoftmax, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(logits);
    AscendC::GmFree(logsoftmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(log_softmax_v2_test, test_case_ar_recompute_fp32)
{
    int64_t a = 2;
    int64_t r = 256;
    int64_t ubFactor = 64;
    int64_t ubFactorTail = 64;
    int64_t aBlockFactor = 2;
    int64_t aLoopCountCeil = 4;
    int64_t basicBlockLoop = 2;
    int64_t mainFoldCount = 2;

    size_t xByteSize = a * r * sizeof(DTYPE_LOGITS);
    size_t yByteSize = a * r * sizeof(DTYPE_LOGSOFTMAX);
    size_t tilingDataSize = sizeof(SoftmaxV2ArRecomputeTilingData);
    uint32_t blockDim = 1;

    uint8_t* logits = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* logsoftmax = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxV2ArRecomputeTilingData* tilingData = reinterpret_cast<SoftmaxV2ArRecomputeTilingData*>(tiling);

    tilingData->set_a(a);
    tilingData->set_r(r);
    tilingData->set_ubFactor(ubFactor);
    tilingData->set_ubFactorTail(ubFactorTail);
    tilingData->set_aBlockFactor(aBlockFactor);
    tilingData->set_aLoopCountCeil(aLoopCountCeil);
    tilingData->set_basicBlockLoop(basicBlockLoop);
    tilingData->set_mainFoldCount(mainFoldCount);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_AR_RECOMPUTE);

    ICPU_RUN_KF(log_softmax_v2, blockDim, logits, logsoftmax, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(logits);
    AscendC::GmFree(logsoftmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(log_softmax_v2_test, test_case_ara_full_load_fp32)
{
    int64_t totalA1Len = 2;
    int64_t totalRLen = 64;
    int64_t totalA0Len = 2;
    int64_t totalTiles = 4;
    int64_t tilesPerCore = 4;
    int64_t usedCoreNums = 1;
    int64_t a1Outer = 2;
    int64_t tileA1Len = 1;
    int64_t tileA1Tail = 1;
    int64_t a0Outer = 2;
    int64_t tileA0Len = 1;
    int64_t tileA0Tail = 1;

    size_t xByteSize = totalA1Len * totalRLen * totalA0Len * sizeof(DTYPE_LOGITS);
    size_t yByteSize = totalA1Len * totalRLen * totalA0Len * sizeof(DTYPE_LOGSOFTMAX);
    size_t tilingDataSize = sizeof(SoftmaxV2ARATilingData);
    uint32_t blockDim = 1;

    uint8_t* logits = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* logsoftmax = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxV2ARATilingData* tilingData = reinterpret_cast<SoftmaxV2ARATilingData*>(tiling);

    tilingData->set_totalA1Len(totalA1Len);
    tilingData->set_totalRLen(totalRLen);
    tilingData->set_totalA0Len(totalA0Len);
    tilingData->set_totalTiles(totalTiles);
    tilingData->set_tilesPerCore(tilesPerCore);
    tilingData->set_usedCoreNums(usedCoreNums);
    tilingData->set_a1Outer(a1Outer);
    tilingData->set_tileA1Len(tileA1Len);
    tilingData->set_tileA1Tail(tileA1Tail);
    tilingData->set_a0Outer(a0Outer);
    tilingData->set_tileA0Len(tileA0Len);
    tilingData->set_tileA0Tail(tileA0Tail);
    tilingData->set_binaryAddK(0);
    tilingData->set_binaryAddLast(0);
    tilingData->set_binaryAddInnerLoop(1);
    tilingData->set_remainderLoopCount(0);
    tilingData->set_quotientLoopCount(1);
    tilingData->set_remainderTailCount(0);
    tilingData->set_remainderOffset(0);
    tilingData->set_baseLineOffset(0);
    tilingData->set_validNumInXUb(64);
    tilingData->set_quotientTailOffset(0);
    tilingData->set_remainderTailOffset(0);
    tilingData->set_remainderTailOffset0(0);
    tilingData->set_remainderTailOffset1(0);
    tilingData->set_remainderTailOffset2(0);
    tilingData->set_remainderTailOffset3(0);
    tilingData->set_remainderTailOffset4(0);
    tilingData->set_remainderTailOffset5(0);
    tilingData->set_remainderTailOffset6(0);
    tilingData->set_remainderTailOffset7(0);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_ARA);

    ICPU_RUN_KF(log_softmax_v2, blockDim, logits, logsoftmax, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(logits);
    AscendC::GmFree(logsoftmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(log_softmax_v2_test, test_case_ara_recompute_fp32)
{
    int64_t totalRLen = 64;
    int64_t totalA0Len = 4;
    int64_t totalTiles = 4;
    int64_t tilesPerCore = 4;
    int64_t usedCoreNums = 1;
    int64_t tileA0Outer = 4;
    int64_t tileA0Len = 1;
    int64_t tileA0Tail = 1;
    int64_t binAddRFactor = 64;
    int64_t binAddRLoop = 1;
    int64_t binAddRTotalLoop = 1;
    int64_t binAddRTail = 0;
    int64_t binAddBasicBlockLoop = 1;
    int64_t binAddMainFoldCount = 0;
    int64_t binAddCacheBufferCount = 1;
    int64_t binAddResultCacheID = 0;

    size_t xByteSize = totalRLen * totalA0Len * sizeof(DTYPE_LOGITS);
    size_t yByteSize = totalRLen * totalA0Len * sizeof(DTYPE_LOGSOFTMAX);
    size_t tilingDataSize = sizeof(SoftmaxV2ARARecomputeTilingData);
    uint32_t blockDim = 1;

    uint8_t* logits = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* logsoftmax = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxV2ARARecomputeTilingData* tilingData = reinterpret_cast<SoftmaxV2ARARecomputeTilingData*>(tiling);

    tilingData->set_totalRLen(totalRLen);
    tilingData->set_totalA0Len(totalA0Len);
    tilingData->set_totalTiles(totalTiles);
    tilingData->set_tilesPerCore(tilesPerCore);
    tilingData->set_usedCoreNums(usedCoreNums);
    tilingData->set_tileA0Outer(tileA0Outer);
    tilingData->set_tileA0Len(tileA0Len);
    tilingData->set_tileA0Tail(tileA0Tail);
    tilingData->set_binAddRFactor(binAddRFactor);
    tilingData->set_binAddRLoop(binAddRLoop);
    tilingData->set_binAddRTotalLoop(binAddRTotalLoop);
    tilingData->set_binAddRTail(binAddRTail);
    tilingData->set_binAddBasicBlockLoop(binAddBasicBlockLoop);
    tilingData->set_binAddMainFoldCount(binAddMainFoldCount);
    tilingData->set_binAddCacheBufferCount(binAddCacheBufferCount);
    tilingData->set_binAddResultCacheID(binAddResultCacheID);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_ARA_RECOMPUTE);

    ICPU_RUN_KF(log_softmax_v2, blockDim, logits, logsoftmax, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(logits);
    AscendC::GmFree(logsoftmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}