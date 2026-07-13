/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gather_v2.cpp
 * \brief
 */

#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "gather_v2_tiling_def.h"

using namespace std;

extern "C" __global__ __aicore__ void gather_v2(
    GM_ADDR x, GM_ADDR indices, GM_ADDR axis, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class gather_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "gather_v2_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "gather_v2_test TearDown\n" << endl; }
};

// SIMD_TILING_KEY = 1000000099
// x: FP16, axis=1, 2D input
TEST_F(gather_v2_test, test_simd_tiling)
{
    int64_t xShape[2] = {1000, 1000};
    int64_t indicesNum = 1039;
    int64_t gatherDimSize = xShape[0];
    int64_t gatherSize = xShape[1];
    int64_t axis = 1;
    int64_t batchSize = 1;
    int64_t outerSize = 1;
    int64_t innerSize = 1;
    int64_t needCoreNum = 40;

    size_t xSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t axisSize = sizeof(int64_t);
    size_t ySize = indicesNum * gatherSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherV2TilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = axis;

    GatherV2TilingData tilingData = {};
    tilingData.needCoreNum = needCoreNum;
    tilingData.threadNum = 2048;
    tilingData.batchSize = batchSize;
    tilingData.outerSize = outerSize;
    tilingData.gatherDimSize = xShape[0];
    tilingData.gatherSize = xShape[1];
    tilingData.innerSize = innerSize;
    tilingData.xSize = xSize;
    tilingData.indicesSize = indicesSize;
    tilingData.ySize = ySize;
    tilingData.perCoreElements = indicesNum / needCoreNum;
    tilingData.lastCoreElements = indicesNum - tilingData.perCoreElements * (needCoreNum - 1);
    tilingData.negativeIndexSupport = 0;
    tilingData.supportOutOfBoundIndex = 0;
    tilingData.maxElement = xShape[0] - 1;
    tilingData.indiceUbSize = 16384;
    tilingData.dtypeSize = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1000000099);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD_LAST_GATHER_B16_TILING_KEY = 1100000002
// x: FP16, last dim gather, axis=-1
TEST_F(gather_v2_test, test_simd_last_gather_b16)
{
    int64_t xShape[2] = {1000, 1000};
    int64_t indicesNum = 1039;
    int64_t gatherDimSize = xShape[1];
    int64_t gatherSize = 1;
    int64_t axis = -1;
    int64_t needCoreNum = 40;
    int64_t blockFactor = 2;
    int64_t gFactor = 1;

    size_t xSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t axisSize = sizeof(int64_t);
    size_t ySize = indicesNum * gatherSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherV2LastTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = axis;

    GatherV2LastTilingData tilingData = {};
    tilingData.needCoreNum = (int16_t)needCoreNum;
    tilingData.indicesNum = (int16_t)indicesNum;
    tilingData.splitIndices = (int16_t)(indicesNum / needCoreNum);
    tilingData.inputNum = (int16_t)xShape[0];
    tilingData.splitMode = 0;
    tilingData.coreInCols = (int16_t)needCoreNum;
    tilingData.inputUbSize = 65536;
    tilingData.outUbSize = 65536;
    tilingData.indiceUbSize = 16384;
    tilingData.indiceCastUbSize = 16384;
    tilingData.ubCols = 32;
    tilingData.ubRows = 32;
    tilingData.gatherDimSize = (int32_t)gatherDimSize;
    tilingData.gatherSize = gatherSize;
    tilingData.blockFactor = blockFactor;
    tilingData.tailBlockFactor = 0;
    tilingData.gFactor = gFactor;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1100000002);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD_GA_ALL_LOAD_TILING_KEY = 3000
// GaAllLoad path, x: FP16, indices at last dim
TEST_F(gather_v2_test, test_simd_ga_all_load)
{
    int64_t xShape[3] = {64, 6, 49};
    int64_t indicesOuter = 10 * 33 * 24;
    int64_t gSize = 49;
    int64_t aSize = 6;
    int64_t axis = 1;
    int64_t usedCoreNum = 1;

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t indicesSize = indicesOuter * sizeof(int32_t);
    size_t axisSize = sizeof(int64_t);
    size_t ySize = indicesOuter * aSize * gSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherV2GaAllLoadTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = axis;

    GatherV2GaAllLoadTilingData tilingData = {};
    tilingData.gSize = gSize;
    tilingData.aSize = aSize;
    tilingData.aSizeAligned = ((aSize + 15) / 16) * 16;
    tilingData.indicesSize = indicesOuter;
    tilingData.usedCoreNum = usedCoreNum;
    tilingData.indicesOuter = indicesOuter;
    tilingData.normalCoreIndicesNum = indicesOuter;
    tilingData.tailCoreIndicesNum = 0;
    tilingData.pOuter = xShape[0];
    tilingData.normalCoreGaNum = indicesOuter;
    tilingData.tailCoreGaNum = 0;
    tilingData.xBufferSize = xSize;
    tilingData.indicesBufferSize = indicesSize;
    tilingData.yBufferSize = ySize;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(3000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMT_TWO_DIM_B16_INDEX_SIZE_32_TILING_KEY = 2000000002
// x: FP16, axis=0, 2D input, INT32 indices
TEST_F(gather_v2_test, test_simt_two_dim_b16)
{
    int64_t xShape[2] = {1000, 1000};
    int64_t indicesNum = 1039;
    int64_t gatherDimSize = xShape[0];
    int64_t innerSize = xShape[1];
    int64_t axis = 0;
    int64_t needCoreNum = 40;

    size_t xSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t axisSize = sizeof(int64_t);
    size_t ySize = indicesNum * innerSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherV2TilingDataSimtTwoDim);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = axis;

    GatherV2TilingDataSimtTwoDim tilingData = {};
    tilingData.needCoreNum = (int16_t)needCoreNum;
    tilingData.negativeIndexSupport = 0;
    tilingData.threadNum = 2048;
    tilingData.gatherDimSize = gatherDimSize;
    tilingData.innerSize = innerSize;
    tilingData.perCoreElements = indicesNum / needCoreNum;
    tilingData.lastCoreElements = indicesNum - tilingData.perCoreElements * (needCoreNum - 1);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(2000000002);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// TILING_KEY_X_B16_INDEX_SIZE_32 = 10000000000000000010
// x: FP16, axis=0, 2D input, INT32 indices
TEST_F(gather_v2_test, test_tiling_x_b16_index_size_32)
{
    int64_t xShape[2] = {1000, 1000};
    int64_t indicesNum = 1039;
    int64_t gatherDimSize = xShape[0];
    int64_t gatherSize = xShape[1];
    int64_t axis = 0;
    int64_t innerSize = 1;
    int64_t needCoreNum = 40;

    size_t xSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t axisSize = sizeof(int64_t);
    size_t ySize = indicesNum * gatherSize * sizeof(uint16_t);
    size_t tilingSize = sizeof(GatherV2TilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = axis;

    GatherV2TilingData tilingData = {};
    tilingData.needCoreNum = needCoreNum;
    tilingData.threadNum = 2048;
    tilingData.batchSize = 1;
    tilingData.outerSize = 1;
    tilingData.gatherDimSize = xShape[0];
    tilingData.gatherSize = xShape[1];
    tilingData.innerSize = innerSize;
    tilingData.xSize = xSize;
    tilingData.indicesSize = indicesSize;
    tilingData.ySize = ySize;
    tilingData.perCoreElements = indicesNum / needCoreNum;
    tilingData.lastCoreElements = indicesNum - tilingData.perCoreElements * (needCoreNum - 1);
    tilingData.negativeIndexSupport = 0;
    tilingData.supportOutOfBoundIndex = 0;
    tilingData.maxElement = xShape[0] - 1;
    tilingData.indiceUbSize = 16384;
    tilingData.dtypeSize = 2;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(10000000000000000010UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// TILING_KEY_X_B32_INDEX_SIZE_2D = 10000000000000000022
// x: FP32, axis=0, 2D indices, GatherV2FullLoad path
TEST_F(gather_v2_test, test_tiling_x_b32_index_size_2d)
{
    int64_t xShape[2] = {1000, 1000};
    int64_t indicesNum = 1039;
    int64_t gatherDimSize = xShape[0];
    int64_t gatherSize = xShape[1];
    int64_t axis = 0;
    int64_t innerSize = 1;
    int64_t needCoreNum = 40;

    size_t xSize = xShape[0] * xShape[1] * sizeof(float);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t axisSize = sizeof(int64_t);
    size_t ySize = indicesNum * gatherSize * sizeof(float);
    size_t tilingSize = sizeof(GatherV2TilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = axis;

    GatherV2TilingData tilingData = {};
    tilingData.needCoreNum = needCoreNum;
    tilingData.threadNum = 2048;
    tilingData.batchSize = 1;
    tilingData.outerSize = 1;
    tilingData.gatherDimSize = xShape[0];
    tilingData.gatherSize = xShape[1];
    tilingData.innerSize = innerSize;
    tilingData.xSize = xSize;
    tilingData.indicesSize = indicesSize;
    tilingData.ySize = ySize;
    tilingData.perCoreElements = indicesNum / needCoreNum;
    tilingData.lastCoreElements = indicesNum - tilingData.perCoreElements * (needCoreNum - 1);
    tilingData.negativeIndexSupport = 0;
    tilingData.supportOutOfBoundIndex = 0;
    tilingData.maxElement = xShape[0] - 1;
    tilingData.indiceUbSize = 16384;
    tilingData.dtypeSize = 4;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(10000000000000000022UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// TILING_KEY_EMPTY = 3000000000
// Empty input path
TEST_F(gather_v2_test, test_empty)
{
    int64_t needCoreNum = 1;
    int64_t perCoreElements = 0;
    int64_t lastCoreElements = 0;

    size_t xSize = 0;
    size_t indicesSize = 0;
    size_t axisSize = sizeof(int64_t);
    size_t ySize = 0;
    size_t tilingSize = sizeof(GatherV2TilingDataEmptyInput);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(1);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(1);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(1);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = 0;

    GatherV2TilingDataEmptyInput tilingData = {};
    tilingData.needCoreNum = needCoreNum;
    tilingData.perCoreElements = perCoreElements;
    tilingData.lastCoreElements = lastCoreElements;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(3000000000UL);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD_LAST_GATHER_B32_SUPPORT_NEG_INDICE_TILING_KEY = 1100000104
// x: FP32, last dim gather, negative index support, axis=-1
TEST_F(gather_v2_test, test_simd_last_gather_b32_support_neg)
{
    int64_t xShape[2] = {1000, 1000};
    int64_t indicesNum = 1039;
    int64_t gatherDimSize = xShape[1];
    int64_t gatherSize = 1;
    int64_t axis = -1;
    int64_t needCoreNum = 40;
    int64_t blockFactor = 4;
    int64_t gFactor = 1;

    size_t xSize = xShape[0] * xShape[1] * sizeof(float);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t axisSize = sizeof(int64_t);
    size_t ySize = indicesNum * gatherSize * sizeof(float);
    size_t tilingSize = sizeof(GatherV2LastTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    int64_t* axisBuf = (int64_t*)AscendC::GmAlloc(axisSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    *axisBuf = axis;

    GatherV2LastTilingData tilingData = {};
    tilingData.needCoreNum = (int16_t)needCoreNum;
    tilingData.indicesNum = (int16_t)indicesNum;
    tilingData.splitIndices = (int16_t)(indicesNum / needCoreNum);
    tilingData.inputNum = (int16_t)xShape[0];
    tilingData.splitMode = 0;
    tilingData.coreInCols = (int16_t)needCoreNum;
    tilingData.inputUbSize = 65536;
    tilingData.outUbSize = 65536;
    tilingData.indiceUbSize = 16384;
    tilingData.indiceCastUbSize = 16384;
    tilingData.ubCols = 32;
    tilingData.ubRows = 32;
    tilingData.gatherDimSize = (int32_t)gatherDimSize;
    tilingData.gatherSize = gatherSize;
    tilingData.blockFactor = blockFactor;
    tilingData.tailBlockFactor = 0;
    tilingData.gFactor = gFactor;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(1100000104);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(gather_v2, 1, x, indices, axisBuf, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(axisBuf);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}