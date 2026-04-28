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
 * \file test_softmax_grad_apt.cpp
 * \brief op_kernel UT for softmax_grad
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "softmax_grad_tiling_def.h"

extern "C" __global__ __aicore__ void softmax_grad(
    GM_ADDR softmax, GM_ADDR grad_softmax, GM_ADDR grad_x, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

#define TILINGKEY_AR_SMALL_R 500
#define TILINGKEY_AR 1000
#define TILINGKEY_AR_RECOMPUTE 2000
#define TILINGKEY_ARA 10000
#define TILINGKEY_ARA_RECOMPUTE 20000

class softmax_grad_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "softmax_grad_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "softmax_grad_test TearDown\n" << endl;
    }
};

TEST_F(softmax_grad_test, test_case_ar_small_r_fp32)
{
    int64_t totalA0Len = 8;
    int64_t totalRLen = 10;
    int64_t tileA0Outer = 1;
    int64_t totalTiles = 1;
    int64_t tilesPerCore = 1;
    int64_t tileA0Len = 8;
    int64_t tileA0Tail = 8;
    int64_t rTileBase = 8;
    int64_t rAligned = 16;

    size_t softmaxByteSize = totalA0Len * totalRLen * sizeof(DTYPE_SOFTMAX);
    size_t gradSoftmaxByteSize = totalA0Len * totalRLen * sizeof(DTYPE_GRAD_SOFTMAX);
    size_t gradXByteSize = totalA0Len * rAligned * sizeof(DTYPE_GRAD_X);
    size_t tilingDataSize = sizeof(SoftmaxGradARSmallRTilingData);
    uint32_t blockDim = 1;

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(gradSoftmaxByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxGradARSmallRTilingData* tilingData = reinterpret_cast<SoftmaxGradARSmallRTilingData*>(tiling);

    tilingData->set_totalA0Len(totalA0Len);
    tilingData->set_totalRLen(totalRLen);
    tilingData->set_tileA0Outer(tileA0Outer);
    tilingData->set_totalTiles(totalTiles);
    tilingData->set_tilesPerCore(tilesPerCore);
    tilingData->set_tileA0Len(tileA0Len);
    tilingData->set_tileA0Tail(tileA0Tail);
    tilingData->set_rTileBase(rTileBase);
    tilingData->set_rAligned(rAligned);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_AR_SMALL_R);

    ICPU_RUN_KF(softmax_grad, blockDim, softmax, grad_softmax, grad_x, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(softmax_grad_test, test_case_ar_full_load_fp32)
{
    int64_t a = 4;
    int64_t r = 128;
    int64_t rAligned = 128;
    int64_t ubFactor = 4;
    int64_t aBlockFactor = 4;
    int64_t rLoopCount = 16;

    size_t softmaxByteSize = a * r * sizeof(DTYPE_SOFTMAX);
    size_t gradSoftmaxByteSize = a * r * sizeof(DTYPE_GRAD_SOFTMAX);
    size_t gradXByteSize = a * rAligned * sizeof(DTYPE_GRAD_X);
    size_t tilingDataSize = sizeof(SoftmaxGradARTilingData);
    uint32_t blockDim = 1;

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(gradSoftmaxByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxGradARTilingData* tilingData = reinterpret_cast<SoftmaxGradARTilingData*>(tiling);

    tilingData->set_a(a);
    tilingData->set_r(r);
    tilingData->set_rAligned(rAligned);
    tilingData->set_ubFactor(ubFactor);
    tilingData->set_aBlockFactor(aBlockFactor);
    tilingData->set_rLoopCount(rLoopCount);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_AR);

    ICPU_RUN_KF(softmax_grad, blockDim, softmax, grad_softmax, grad_x, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(softmax_grad_test, test_case_ar_recompute_fp32)
{
    int64_t a = 2;
    int64_t r = 256;
    int64_t ubFactor = 64;
    int64_t ubFactorTail = 64;
    int64_t aBlockFactor = 2;
    int64_t aLoopCountCeil = 4;
    int64_t basicBlockLoop = 2;
    int64_t mainFoldCount = 2;

    size_t softmaxByteSize = a * r * sizeof(DTYPE_SOFTMAX);
    size_t gradSoftmaxByteSize = a * r * sizeof(DTYPE_GRAD_SOFTMAX);
    size_t gradXByteSize = a * r * sizeof(DTYPE_GRAD_X);
    size_t tilingDataSize = sizeof(SoftmaxGradARRecomputeTilingData);
    uint32_t blockDim = 1;

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(gradSoftmaxByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxGradARRecomputeTilingData* tilingData = reinterpret_cast<SoftmaxGradARRecomputeTilingData*>(tiling);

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

    ICPU_RUN_KF(softmax_grad, blockDim, softmax, grad_softmax, grad_x, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(softmax_grad_test, test_case_ara_full_load_fp32)
{
    int64_t totalRLen = 64;
    int64_t totalA0Len = 2;
    int64_t totalTiles = 4;
    int64_t tilesPerCore = 4;
    int64_t tileA0Outer = 2;
    int64_t tileA0Len = 1;
    int64_t tileA0Tail = 1;
    int64_t a1Outer = 2;
    int64_t a1Inner = 1;
    int64_t a1Tail = 1;

    size_t softmaxByteSize = totalRLen * totalA0Len * sizeof(DTYPE_SOFTMAX);
    size_t gradSoftmaxByteSize = totalRLen * totalA0Len * sizeof(DTYPE_GRAD_SOFTMAX);
    size_t gradXByteSize = totalRLen * totalA0Len * sizeof(DTYPE_GRAD_X);
    size_t tilingDataSize = sizeof(SoftmaxGradARATilingData);
    uint32_t blockDim = 1;

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(gradSoftmaxByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxGradARATilingData* tilingData = reinterpret_cast<SoftmaxGradARATilingData*>(tiling);

    tilingData->set_totalRLen(totalRLen);
    tilingData->set_totalA0Len(totalA0Len);
    tilingData->set_totalTiles(totalTiles);
    tilingData->set_tilesPerCore(tilesPerCore);
    tilingData->set_tileA0Outer(tileA0Outer);
    tilingData->set_tileA0Len(tileA0Len);
    tilingData->set_tileA0Tail(tileA0Tail);
    tilingData->set_a1Outer(a1Outer);
    tilingData->set_a1Inner(a1Inner);
    tilingData->set_a1Tail(a1Tail);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(TILINGKEY_ARA);

    ICPU_RUN_KF(softmax_grad, blockDim, softmax, grad_softmax, grad_x, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(softmax_grad_test, test_case_ara_recompute_fp32)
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

    size_t softmaxByteSize = totalRLen * totalA0Len * sizeof(DTYPE_SOFTMAX);
    size_t gradSoftmaxByteSize = totalRLen * totalA0Len * sizeof(DTYPE_GRAD_SOFTMAX);
    size_t gradXByteSize = totalRLen * totalA0Len * sizeof(DTYPE_GRAD_X);
    size_t tilingDataSize = sizeof(SoftmaxGradARARecomputeTilingData);
    uint32_t blockDim = 1;

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(softmaxByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(gradSoftmaxByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(gradXByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    SoftmaxGradARARecomputeTilingData* tilingData = reinterpret_cast<SoftmaxGradARARecomputeTilingData*>(tiling);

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

    ICPU_RUN_KF(softmax_grad, blockDim, softmax, grad_softmax, grad_x, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}