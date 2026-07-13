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
 * \file test_index_put_v2.cpp
 * \brief
 */

#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include <cstring>
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include "index_put_v2_tiling_def.h"
#include "../../../op_kernel/arch35/index_put_v2_tiling_key.h"

using namespace std;
using namespace IndexPutV2;

extern "C" __global__ __aicore__ void index_put_v2(
    GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes,
    GM_ADDR indexedStrides, GM_ADDR indices, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling);

class index_put_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "index_put_v2_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "index_put_v2_test TearDown\n" << endl; }
};

// SIMT path, assign mode: X_DTYPE=B32, FULL_LOAD_TYPE=0, IS_PERF=0, IS_SIMD=0, IS_NOCON=0, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP32 shape [4,3], value: FP32 shape [2,2], indices: INT32 shape [2,2]
TEST_F(index_put_v2_test, test_simt_assign_b32)
{
    int64_t xShape[2] = {4, 3};
    int64_t indicesShape[2] = {2, 2};
    int64_t indexedSizesBuf[2] = {4, 3};
    int64_t indexedStridesBuf[2] = {3, 1};

    size_t xSize = xShape[0] * xShape[1] * sizeof(float);
    size_t valueSize = indicesShape[0] * indicesShape[1] * sizeof(float);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 2 * sizeof(int64_t);
    size_t indexedStridesSize = 2 * sizeof(int64_t);
    size_t outputSize = xShape[0] * xShape[1] * sizeof(float);
    size_t tilingSize = sizeof(IndexSimtTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(valueSize);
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
    tilingData.outputLength = xShape[0] * xShape[1];
    tilingData.indexSize = indicesShape[1];
    tilingData.inputDimNum = 2;
    tilingData.indexedDimNum = 2;
    tilingData.indexedSizesNum = 2;
    tilingData.accumulateMode = 0;
    tilingData.inputShape[0] = xShape[0];
    tilingData.inputShape[1] = xShape[1];
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_PUT_V2_TPL_B32, 0, 0, 0, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_v2, 1, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(value);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMT path, accumulate mode: X_DTYPE=B32, FULL_LOAD_TYPE=0, IS_PERF=0, IS_SIMD=0, IS_NOCON=0, IS_ACCUMULATE=1, IS_OVERLENGTH=0
// x: FP32 shape [4,3], value: FP32 shape [2,2], indices: INT32 shape [2,2]
TEST_F(index_put_v2_test, test_simt_accumulate_b32)
{
    int64_t xShape[2] = {4, 3};
    int64_t indicesShape[2] = {2, 2};
    int64_t indexedSizesBuf[2] = {4, 3};
    int64_t indexedStridesBuf[2] = {3, 1};

    size_t xSize = xShape[0] * xShape[1] * sizeof(float);
    size_t valueSize = indicesShape[0] * indicesShape[1] * sizeof(float);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 2 * sizeof(int64_t);
    size_t indexedStridesSize = 2 * sizeof(int64_t);
    size_t outputSize = xShape[0] * xShape[1] * sizeof(float);
    size_t tilingSize = sizeof(IndexSimtTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(valueSize);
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
    tilingData.outputLength = xShape[0] * xShape[1];
    tilingData.indexSize = indicesShape[1];
    tilingData.inputDimNum = 2;
    tilingData.indexedDimNum = 2;
    tilingData.indexedSizesNum = 2;
    tilingData.accumulateMode = 1;
    tilingData.inputShape[0] = xShape[0];
    tilingData.inputShape[1] = xShape[1];
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_PUT_V2_TPL_B32, 0, 0, 0, 0, 1, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_v2, 1, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(value);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// NonContiguous path, assign mode: X_DTYPE=B16, FULL_LOAD_TYPE=0, IS_PERF=0, IS_SIMD=0, IS_NOCON=1, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP16 shape [2,3], value: FP16 shape [2,2], indices: INT32 shape [2,2]
TEST_F(index_put_v2_test, test_non_continuous_assign_b16)
{
    int64_t xShape[2] = {2, 3};
    int64_t indicesShape[2] = {2, 2};
    int64_t indexedSizesBuf[2] = {2, 3};
    int64_t indexedStridesBuf[2] = {3, 1};

    size_t xSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t valueSize = indicesShape[0] * indicesShape[1] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 2 * sizeof(int64_t);
    size_t indexedStridesSize = 2 * sizeof(int64_t);
    size_t outputSize = xShape[0] * xShape[1] * sizeof(uint16_t);
    size_t tilingSize = sizeof(IndexNonContinuousTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(valueSize);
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
    tilingData.outputLength = xShape[0] * xShape[1];
    tilingData.indexSize = indicesShape[1];
    tilingData.inputDimNum = 2;
    tilingData.indexedDimNum = 2;
    tilingData.indexedSizesNum = 2;
    tilingData.accumulateMode = 0;
    tilingData.valueDimNum = 2;
    tilingData.xShape[0] = xShape[0];
    tilingData.xShape[1] = xShape[1];
    tilingData.indexShape[0] = indicesShape[0];
    tilingData.indexShape[1] = indicesShape[1];
    tilingData.valueShape[0] = indicesShape[0];
    tilingData.valueShape[1] = indicesShape[1];
    tilingData.xStride[0] = xShape[1];
    tilingData.xStride[1] = 1;
    tilingData.valueStride[0] = indicesShape[1];
    tilingData.valueStride[1] = 1;
    tilingData.yStride[0] = xShape[1];
    tilingData.yStride[1] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_PUT_V2_TPL_B16, 0, 0, 0, 1, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_v2, 1, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(value);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD path, assign mode: X_DTYPE=B16, FULL_LOAD_TYPE=0, IS_PERF=0, IS_SIMD=1, IS_NOCON=0, IS_ACCUMULATE=0, IS_OVERLENGTH=0
// x: FP16 shape [2,3,4], value: FP16 shape [2,2,4], indices: INT32 shape [2,2]
TEST_F(index_put_v2_test, test_simd_assign_b16)
{
    int64_t xShape[3] = {2, 3, 4};
    int64_t indicesShape[2] = {2, 2};
    int64_t valueShape[3] = {2, 2, 4};
    int64_t indexedSizesBuf[3] = {2, 3, 4};
    int64_t indexedStridesBuf[3] = {12, 4, 1};

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t valueSize = valueShape[0] * valueShape[1] * valueShape[2] * sizeof(uint16_t);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 3 * sizeof(int64_t);
    size_t indexedStridesSize = 3 * sizeof(int64_t);
    size_t outputSize = xShape[0] * xShape[1] * xShape[2] * sizeof(uint16_t);
    size_t tilingSize = sizeof(IndexPutV2SimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(valueSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* indexedSizes = (uint8_t*)AscendC::GmAlloc(indexedSizesSize);
    uint8_t* indexedStrides = (uint8_t*)AscendC::GmAlloc(indexedStridesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    memcpy(indexedSizes, indexedSizesBuf, indexedSizesSize);
    memcpy(indexedStrides, indexedStridesBuf, indexedStridesSize);

    IndexPutV2SimdTilingData tilingData = {};
    tilingData.inputLength = xShape[0] * xShape[1] * xShape[2];
    tilingData.valueLength = valueShape[0] * valueShape[1] * valueShape[2];
    tilingData.inputDimNum = 3;
    tilingData.indexedSizesNum = 3;
    tilingData.indexedDimNum = 2;
    tilingData.nonIndexedDimNum = 1;
    tilingData.accumulateMode = 0;
    tilingData.indexedLength = indicesShape[0] * indicesShape[1];
    tilingData.nonIndexedLength = xShape[2];
    tilingData.normalCoreRowsNum = indicesShape[0];
    tilingData.normalCoreColsNum = indicesShape[1];
    tilingData.tailCoreRowsNum = 0;
    tilingData.tailCoreColsNum = 0;
    tilingData.blockNumInRow = 1;
    tilingData.blockNumInCol = 1;
    tilingData.rowsFactor = indicesShape[0];
    tilingData.colsFactor = indicesShape[1];
    tilingData.coreNum = 1;
    tilingData.inputShapes[0] = xShape[0];
    tilingData.inputShapes[1] = xShape[1];
    tilingData.inputShapes[2] = xShape[2];
    tilingData.indexedStrides[0] = 12;
    tilingData.indexedStrides[1] = 4;
    tilingData.indexedStrides[2] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_PUT_V2_TPL_B16, 0, 0, 1, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_v2, 1, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(value);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD path, accumulate mode: X_DTYPE=B32, FULL_LOAD_TYPE=0, IS_PERF=0, IS_SIMD=1, IS_NOCON=0, IS_ACCUMULATE=1, IS_OVERLENGTH=0
// x: FP32 shape [2,3,4], value: FP32 shape [2,2,4], indices: INT32 shape [2,2]
TEST_F(index_put_v2_test, test_simd_accumulate_b32)
{
    int64_t xShape[3] = {2, 3, 4};
    int64_t indicesShape[2] = {2, 2};
    int64_t valueShape[3] = {2, 2, 4};
    int64_t indexedSizesBuf[3] = {2, 3, 4};
    int64_t indexedStridesBuf[3] = {12, 4, 1};

    size_t xSize = xShape[0] * xShape[1] * xShape[2] * sizeof(float);
    size_t valueSize = valueShape[0] * valueShape[1] * valueShape[2] * sizeof(float);
    size_t indicesSize = indicesShape[0] * indicesShape[1] * sizeof(int32_t);
    size_t indexedSizesSize = 3 * sizeof(int64_t);
    size_t indexedStridesSize = 3 * sizeof(int64_t);
    size_t outputSize = xShape[0] * xShape[1] * xShape[2] * sizeof(float);
    size_t tilingSize = sizeof(IndexPutV2SimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(valueSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesSize);
    uint8_t* indexedSizes = (uint8_t*)AscendC::GmAlloc(indexedSizesSize);
    uint8_t* indexedStrides = (uint8_t*)AscendC::GmAlloc(indexedStridesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);
    memcpy(indexedSizes, indexedSizesBuf, indexedSizesSize);
    memcpy(indexedStrides, indexedStridesBuf, indexedStridesSize);

    IndexPutV2SimdTilingData tilingData = {};
    tilingData.inputLength = xShape[0] * xShape[1] * xShape[2];
    tilingData.valueLength = valueShape[0] * valueShape[1] * valueShape[2];
    tilingData.inputDimNum = 3;
    tilingData.indexedSizesNum = 3;
    tilingData.indexedDimNum = 2;
    tilingData.nonIndexedDimNum = 1;
    tilingData.accumulateMode = 1;
    tilingData.indexedLength = indicesShape[0] * indicesShape[1];
    tilingData.nonIndexedLength = xShape[2];
    tilingData.normalCoreRowsNum = indicesShape[0];
    tilingData.normalCoreColsNum = indicesShape[1];
    tilingData.tailCoreRowsNum = 0;
    tilingData.tailCoreColsNum = 0;
    tilingData.blockNumInRow = 1;
    tilingData.blockNumInCol = 1;
    tilingData.rowsFactor = indicesShape[0];
    tilingData.colsFactor = indicesShape[1];
    tilingData.coreNum = 1;
    tilingData.inputShapes[0] = xShape[0];
    tilingData.inputShapes[1] = xShape[1];
    tilingData.inputShapes[2] = xShape[2];
    tilingData.indexedStrides[0] = 12;
    tilingData.indexedStrides[1] = 4;
    tilingData.indexedStrides[2] = 1;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(INDEX_PUT_V2_TPL_B32, 0, 0, 1, 0, 1, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_v2, 1, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(value);
    AscendC::GmFree(indices);
    AscendC::GmFree(indexedSizes);
    AscendC::GmFree(indexedStrides);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}