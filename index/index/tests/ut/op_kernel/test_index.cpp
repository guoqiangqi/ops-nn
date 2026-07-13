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
 * \file test_index.cpp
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
#include "index_tiling_def.h"
#include "../../../op_kernel/arch35/index_tiling_key.h"

using namespace std;
using namespace Index;

extern "C" __global__ __aicore__ void index(
    GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
    GM_ADDR indices, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

class index_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "index_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "index_test TearDown\n" << endl; }
};

// SIMT path: X_DTYPE=B16, FULL_LOAD_TYPE=NOT_FULL_LOAD, IS_PERF=0, IS_SIMD=0, IS_NOCON=0, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP16 shape [4,3], indices: INT32 shape [2,2], indexed_sizes: INT64 shape [2]
TEST_F(index_test, test_simt_b16)
{
    int64_t xShape[2] = {4, 3};
    int64_t indicesShape[2] = {2, 2};
    int64_t outputShape[2] = {2, 2};
    int64_t indexedSizesBuf[2] = {4, 3};
    int64_t indexedStridesBuf[2] = {3, 1};

    size_t xSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 2 * sizeof(int64_t);
    size_t indexedStridesSize = 2 * sizeof(int64_t);
    size_t outputSize = outputShape[0] * outputShape[1] * sizeof(uint16_t);
    size_t tilingSize = sizeof(IndexSimtTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* indexedSizes = (uint8_t*)AscendC::GmAlloc(indexedSizesSize);
    uint8_t* indexedStrides = (uint8_t*)AscendC::GmAlloc(indexedStridesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    memcpy(indexedSizes, indexedSizesBuf, indexedSizesSize);
    memcpy(indexedStrides, indexedStridesBuf, indexedStridesSize);

    IndexSimtTilingData tilingData = {};
    tilingData.inputLength = xShape[0] * xShape[1];
    tilingData.outputLength = outputShape[0] * outputShape[1];
    tilingData.indexSize = indicesShape[1];
    tilingData.inputDimNum = 2;
    tilingData.indexedDimNum = 2;
    tilingData.indexedSizesNum = 2;
    tilingData.accumulateMode = 0;
    tilingData.inputShape[0] = xShape[0];
    tilingData.inputShape[1] = xShape[1];
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_TPL_B16, INDEX_NOT_FULL_LOAD, 0, 0, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index, 1, x, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Perf SIMT path: X_DTYPE=B32, FULL_LOAD_TYPE=NOT_FULL_LOAD, IS_PERF=1, IS_SIMD=0, IS_NOCON=0, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP32 shape [1000,1000], indices: INT32 shape [1039], indexed_sizes: INT64 shape [2]
TEST_F(index_test, test_perf_simt_b32)
{
    int64_t xShape[2] = {1000, 1000};
    int64_t indicesNum = 1039;
    int64_t outputNum = indicesNum;
    int64_t indexedSizesBuf[2] = {1000, 1000};
    int64_t indexedStridesBuf[2] = {1000, 1};

    size_t xSize = xShape[0] * xShape[1] * sizeof(float);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t indexedSizesSize = 2 * sizeof(int64_t);
    size_t indexedStridesSize = 2 * sizeof(int64_t);
    size_t outputSize = outputNum * sizeof(float);
    size_t tilingSize = sizeof(IndexPerfSimtTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* indexedSizes = (uint8_t*)AscendC::GmAlloc(indexedSizesSize);
    uint8_t* indexedStrides = (uint8_t*)AscendC::GmAlloc(indexedStridesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    memcpy(indexedSizes, indexedSizesBuf, indexedSizesSize);
    memcpy(indexedStrides, indexedStridesBuf, indexedStridesSize);

    IndexPerfSimtTilingData tilingData = {};
    tilingData.outputLength = outputNum;
    tilingData.inputShape0 = xShape[0];
    tilingData.inputShape1 = xShape[1];
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_TPL_B32, INDEX_NOT_FULL_LOAD, 1, 0, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index, 1, x, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD path: X_DTYPE=0, FULL_LOAD_TYPE=NOT_FULL_LOAD, IS_PERF=0, IS_SIMD=1, IS_NOCON=0, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP16 shape [2,3,4], indices: INT32 shape [2,2], indexed_sizes: INT64 shape [3]
TEST_F(index_test, test_simd)
{
    int64_t xShape[3] = {2, 3, 4};
    int64_t indicesShape[2] = {2, 2};
    int64_t outputShape[2] = {2, 2};
    int64_t indexedSizesBuf[3] = {2, 3, 4};
    int64_t indexedStridesBuf[3] = {12, 4, 1};

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 3 * sizeof(int64_t);
    size_t indexedStridesSize = 3 * sizeof(int64_t);
    size_t outputSize = outputShape[0] * outputShape[1] * sizeof(uint16_t);
    size_t tilingSize = sizeof(IndexSimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* indexedSizes = (uint8_t*)AscendC::GmAlloc(indexedSizesSize);
    uint8_t* indexedStrides = (uint8_t*)AscendC::GmAlloc(indexedStridesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    memcpy(indexedSizes, indexedSizesBuf, indexedSizesSize);
    memcpy(indexedStrides, indexedStridesBuf, indexedStridesSize);

    IndexSimdTilingData tilingData = {};
    tilingData.indexedDimNum = 2;
    tilingData.mergeInputShape[0] = xShape[0];
    tilingData.mergeInputShape[1] = xShape[1];
    tilingData.mergeInputShape[2] = xShape[2];
    tilingData.mergeInputIndexed[0] = 0;
    tilingData.mergeInputIndexed[1] = 1;
    tilingData.mergeInputShapeDim = 3;
    tilingData.mergeOutputShape[0] = outputShape[0];
    tilingData.mergeOutputShape[1] = outputShape[1];
    tilingData.mergeOutToInput[0] = 0;
    tilingData.mergeOutToInput[1] = 1;
    tilingData.indicesToInput[0] = 0;
    tilingData.indicesToInput[1] = 1;
    tilingData.mergeOutputShapeDim = 2;
    tilingData.needCoreNum = 1;
    tilingData.perCoreElements = outputShape[0] * outputShape[1];
    tilingData.lastCoreElements = 0;
    tilingData.maxElement = xShape[0] * xShape[1] * xShape[2] - 1;
    tilingData.indiceUbSize = 16384;
    tilingData.inputDtypeSize = 2;
    tilingData.indexSize = indicesShape[1];
    tilingData.isZeroOneZero = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_TPL_NONE, INDEX_NOT_FULL_LOAD, 0, 1, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index, 1, x, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Full Load 1D path: X_DTYPE=B16, FULL_LOAD_TYPE=FULL_LOAD_1D, IS_PERF=0, IS_SIMD=0, IS_NOCON=0, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP16 shape [1000], indices: INT32 shape [500], indexed_sizes: INT64 shape [1]
TEST_F(index_test, test_full_load_1d_b16)
{
    int64_t xShape[1] = {1000};
    int64_t indicesNum = 500;
    int64_t outputNum = indicesNum;
    int64_t indexedSizesBuf[1] = {1000};
    int64_t indexedStridesBuf[1] = {1};

    size_t xSize = xShape[0] * sizeof(uint16_t);
    size_t indicesSize = indicesNum * sizeof(int32_t);
    size_t indexedSizesSize = 1 * sizeof(int64_t);
    size_t indexedStridesSize = 1 * sizeof(int64_t);
    size_t outputSize = outputNum * sizeof(uint16_t);
    size_t tilingSize = sizeof(IndexFullLoadTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* indexedSizes = (uint8_t*)AscendC::GmAlloc(indexedSizesSize);
    uint8_t* indexedStrides = (uint8_t*)AscendC::GmAlloc(indexedStridesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    memcpy(indexedSizes, indexedSizesBuf, indexedSizesSize);
    memcpy(indexedStrides, indexedStridesBuf, indexedStridesSize);

    IndexFullLoadTilingData tilingData = {};
    tilingData.inputStride[0] = 1;
    tilingData.inputShape[0] = (uint32_t)xShape[0];
    tilingData.indicesNum = (uint32_t)indicesNum;
    tilingData.usedCoreNum = 1;
    tilingData.eachCoreSize = indicesNum;
    tilingData.normalCoreLoop = 1;
    tilingData.normalCoreTail = 0;
    tilingData.tailCoreLoop = 0;
    tilingData.tailCoreTail = 0;
    tilingData.lastDimSize = xShape[0];
    tilingData.inputQueSize = xSize;
    tilingData.indicesQueSize = indicesSize;
    tilingData.outputQueSize = outputSize;
    tilingData.ubIndices = 16384;
    tilingData.inputShapeSize = xShape[0];
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_TPL_B16, INDEX_FULL_LOAD_1D, 0, 0, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index, 1, x, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Non-Continuous path: X_DTYPE=B16, FULL_LOAD_TYPE=NOT_FULL_LOAD, IS_PERF=0, IS_SIMD=0, IS_NOCON=1, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP16 shape [2,3], indices: INT32 shape [2,2], indexed_sizes: INT64 shape [2]
TEST_F(index_test, test_non_continuous_b16)
{
    int64_t xShape[2] = {2, 3};
    int64_t indicesShape[2] = {2, 2};
    int64_t outputShape[2] = {2, 2};
    int64_t indexedSizesBuf[2] = {2, 3};
    int64_t indexedStridesBuf[2] = {3, 1};

    size_t xSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 2 * sizeof(int64_t);
    size_t indexedStridesSize = 2 * sizeof(int64_t);
    size_t outputSize = outputShape[0] * outputShape[1] * sizeof(uint16_t);
    size_t tilingSize = sizeof(IndexNonContinuousTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* indexedSizes = (uint8_t*)AscendC::GmAlloc(indexedSizesSize);
    uint8_t* indexedStrides = (uint8_t*)AscendC::GmAlloc(indexedStridesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    memcpy(indexedSizes, indexedSizesBuf, indexedSizesSize);
    memcpy(indexedStrides, indexedStridesBuf, indexedStridesSize);

    IndexNonContinuousTilingData tilingData = {};
    tilingData.inputLength = xShape[0] * xShape[1];
    tilingData.outputLength = outputShape[0] * outputShape[1];
    tilingData.indexSize = indicesShape[1];
    tilingData.inputDimNum = 2;
    tilingData.indexedDimNum = 2;
    tilingData.indexedSizesNum = 2;
    tilingData.accumulateMode = 0;
    tilingData.valueDimNum = 0;
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.indexShape[0] = indicesShape[0];
    tilingData.indexShape[1] = indicesShape[1];
    tilingData.xStride[0] = 3;
    tilingData.xStride[1] = 1;
    tilingData.indexStride1[0] = indicesShape[1];
    tilingData.indexStride1[1] = 1;
    tilingData.yStride[0] = outputShape[1];
    tilingData.yStride[1] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_TPL_B16, INDEX_NOT_FULL_LOAD, 0, 0, 1, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index, 1, x, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}