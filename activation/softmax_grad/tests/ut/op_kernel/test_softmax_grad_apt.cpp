/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_softmax_grad.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <sstream>
#include <string>
#include "gtest/gtest.h"
#include "softmax_grad_tiling_def.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "register/op_def_registry.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void softmax_grad(GM_ADDR softmax, GM_ADDR grad_softmax, GM_ADDR grad_x, GM_ADDR workspace, GM_ADDR tiling);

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

static inline int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for(auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

static void ExcuteTestCase(const std::vector<int64_t> &xShape, const std::string &dtype,
                    int64_t tilingKey, uint32_t blockNum, uint8_t *tiling)
{
    uint32_t typeSize = 4;
    uint32_t realBlockNum = (blockNum + 1) / 2;
    size_t xFileSize = GetShapeSize(xShape) * typeSize;

    size_t workspaceFileSize = 16*1024*1024;

    uint8_t *softmax = (uint8_t *)AscendC::GmAlloc((xFileSize + 31)/32*32);
    uint8_t *grad_softmax = (uint8_t *)AscendC::GmAlloc((xFileSize + 31)/32*32);
    uint8_t *grad_x = (uint8_t *)AscendC::GmAlloc((xFileSize + 31)/32*32);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceFileSize);

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(softmax_grad, realBlockNum, softmax, grad_softmax, grad_x, workspace, tiling);

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(softmax_grad_test, test_ar_small_r_float32)
{
    std::vector<int64_t> xShape = {32, 128};
    std::string dtype = "float";
    uint64_t tilingKey = 500;
    uint32_t blockNum = 1;
    size_t tilingSize = sizeof(SoftmaxGradARSmallRTilingData);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);
    SoftmaxGradARSmallRTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARSmallRTilingData*>(tiling);

    tilingDatafromBin->totalA0Len = 32;
    tilingDatafromBin->totalRLen = 128;
    tilingDatafromBin->tileA0Outer = 32;
    tilingDatafromBin->totalTiles = 1;
    tilingDatafromBin->tilesPerCore = 1;
    tilingDatafromBin->tileA0Len = 32;
    tilingDatafromBin->tileA0Tail = 0;
    tilingDatafromBin->rTileBase = 128;
    tilingDatafromBin->rAligned = 128;
    ExcuteTestCase(xShape, dtype, tilingKey, blockNum, (uint8_t *)tilingDatafromBin);
}

TEST_F(softmax_grad_test, test_ar_float32)
{
    std::vector<int64_t> xShape = {4, 1024};
    std::string dtype = "float";
    uint64_t tilingKey = 1000;
    uint32_t blockNum = 1;
    size_t tilingSize = sizeof(SoftmaxGradARTilingData);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);
    SoftmaxGradARTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARTilingData*>(tiling);

    tilingDatafromBin->a = 4;
    tilingDatafromBin->r = 1024;
    tilingDatafromBin->rAligned = 1024;
    tilingDatafromBin->ubFactor = 4;
    tilingDatafromBin->aBlockFactor = 4;
    tilingDatafromBin->rLoopCount = 8;
    ExcuteTestCase(xShape, dtype, tilingKey, blockNum, (uint8_t *)tilingDatafromBin);
}

TEST_F(softmax_grad_test, test_ar_recompute_float32)
{
    std::vector<int64_t> xShape = {8, 2048};
    std::string dtype = "float";
    uint64_t tilingKey = 2000;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(SoftmaxGradARRecomputeTilingData);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);
    SoftmaxGradARRecomputeTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARRecomputeTilingData*>(tiling);

    tilingDatafromBin->a = 8;
    tilingDatafromBin->r = 2048;
    tilingDatafromBin->ubFactor = 512;
    tilingDatafromBin->ubFactorTail = 0;
    tilingDatafromBin->aBlockFactor = 4;
    tilingDatafromBin->aLoopCountCeil = 4;
    tilingDatafromBin->basicBlockLoop = 2;
    tilingDatafromBin->mainFoldCount = 1;
    ExcuteTestCase(xShape, dtype, tilingKey, blockNum, (uint8_t *)tilingDatafromBin);
}

TEST_F(softmax_grad_test, test_ara_float32)
{
    std::vector<int64_t> xShape = {16, 32, 128};
    std::string dtype = "float";
    uint64_t tilingKey = 10000;
    uint32_t blockNum = 2;
    size_t tilingSize = sizeof(SoftmaxGradARATilingData);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);
    SoftmaxGradARATilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARATilingData*>(tiling);

    tilingDatafromBin->totalRLen = 128;
    tilingDatafromBin->totalA0Len = 32;
    tilingDatafromBin->totalTiles = 2;
    tilingDatafromBin->tilesPerCore = 1;
    tilingDatafromBin->tileA0Outer = 32;
    tilingDatafromBin->tileA0Len = 16;
    tilingDatafromBin->tileA0Tail = 0;
    tilingDatafromBin->a1Outer = 16;
    tilingDatafromBin->a1Inner = 8;
    tilingDatafromBin->a1Tail = 0;
    ExcuteTestCase(xShape, dtype, tilingKey, blockNum, (uint8_t *)tilingDatafromBin);
}

TEST_F(softmax_grad_test, test_ara_recompute_float32)
{
    std::vector<int64_t> xShape = {32, 64, 256};
    std::string dtype = "float";
    uint64_t tilingKey = 20000;
    uint32_t blockNum = 4;
    size_t tilingSize = sizeof(SoftmaxGradARARecomputeTilingData);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);
    SoftmaxGradARARecomputeTilingData* tilingDatafromBin = reinterpret_cast<SoftmaxGradARARecomputeTilingData*>(tiling);

    tilingDatafromBin->totalRLen = 256;
    tilingDatafromBin->totalA0Len = 64;
    tilingDatafromBin->totalTiles = 4;
    tilingDatafromBin->tilesPerCore = 1;
    tilingDatafromBin->usedCoreNums = 4;
    tilingDatafromBin->tileA0Outer = 64;
    tilingDatafromBin->tileA0Len = 16;
    tilingDatafromBin->tileA0Tail = 0;
    tilingDatafromBin->binAddRFactor = 256;
    tilingDatafromBin->binAddRLoop = 1;
    tilingDatafromBin->binAddRTotalLoop = 1;
    tilingDatafromBin->binAddRTail = 0;
    tilingDatafromBin->binAddBasicBlockLoop = 1;
    tilingDatafromBin->binAddMainFoldCount = 0;
    tilingDatafromBin->binAddCacheBufferCount = 1;
    tilingDatafromBin->binAddResultCacheID = 0;
    ExcuteTestCase(xShape, dtype, tilingKey, blockNum, (uint8_t *)tilingDatafromBin);
}