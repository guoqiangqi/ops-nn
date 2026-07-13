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
 * \file test_index_put_with_sort_v2.cpp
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
#include "index_put_with_sort_v2_tiling_def.h"
#include "../../../op_kernel/arch35/index_put_with_sort_v2_struct.h"

using namespace std;

extern "C" __global__ __aicore__ void index_put_with_sort_v2(
    GM_ADDR self, GM_ADDR linearIndex, GM_ADDR posIdx,
    GM_ADDR values, GM_ADDR output, GM_ADDR workSpace, GM_ADDR tiling);

class index_put_with_sort_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "index_put_with_sort_v2_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "index_put_with_sort_v2_test TearDown\n" << endl; }
};

// Non-SIMD path, accumulate mode: ACCUMULATE=1, ALL_INDEXED=0, INDEXED_BLOCK_MODE=0, IS_CAST=0, IS_SIMD=0
// self: FP32 shape [4,3], linearIndex: INT32 shape [2], posIdx: INT32 shape [2], values: FP32 shape [2,3]
TEST_F(index_put_with_sort_v2_test, test_non_simd_accumulate_b32)
{
    int64_t selfShape[2] = {4, 3};
    int64_t indicesNum = 2;
    int64_t valueShape[2] = {2, 3};

    size_t selfSize = selfShape[0] * selfShape[1] * sizeof(float);
    size_t linearIndexSize = indicesNum * sizeof(int32_t);
    size_t posIdxSize = indicesNum * sizeof(int32_t);
    size_t valuesSize = valueShape[0] * valueShape[1] * sizeof(float);
    size_t outputSize = selfShape[0] * selfShape[1] * sizeof(float);
    size_t tilingSize = sizeof(IndexPutWithSortV2TilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(selfSize);
    uint8_t* linearIndex = (uint8_t*)AscendC::GmAlloc(linearIndexSize);
    uint8_t* posIdx = (uint8_t*)AscendC::GmAlloc(posIdxSize);
    uint8_t* values = (uint8_t*)AscendC::GmAlloc(valuesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    IndexPutWithSortV2TilingData tilingData = {};
    tilingData.nonIndexedDimNum = 1;
    tilingData.indexedDimSize = indicesNum;
    tilingData.nonIndexedDimSize = selfShape[1];
    tilingData.indexedThreadNum = indicesNum;
    tilingData.nonIndexedThreadNum = selfShape[1];
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(1, 0, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_with_sort_v2, 1, self, linearIndex, posIdx, values, output, workspace, tiling);

    AscendC::GmFree(self);
    AscendC::GmFree(linearIndex);
    AscendC::GmFree(posIdx);
    AscendC::GmFree(values);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// Non-SIMD path, assign mode: ACCUMULATE=0, ALL_INDEXED=0, INDEXED_BLOCK_MODE=0, IS_CAST=0, IS_SIMD=0
// self: FP16 shape [3,4], linearIndex: INT32 shape [3], posIdx: INT32 shape [3], values: FP16 shape [3,4]
TEST_F(index_put_with_sort_v2_test, test_non_simd_assign_b16)
{
    int64_t selfShape[2] = {3, 4};
    int64_t indicesNum = 3;
    int64_t valueShape[2] = {3, 4};

    size_t selfSize = selfShape[0] * selfShape[1] * sizeof(uint16_t);
    size_t linearIndexSize = indicesNum * sizeof(int32_t);
    size_t posIdxSize = indicesNum * sizeof(int32_t);
    size_t valuesSize = valueShape[0] * valueShape[1] * sizeof(uint16_t);
    size_t outputSize = selfShape[0] * selfShape[1] * sizeof(uint16_t);
    size_t tilingSize = sizeof(IndexPutWithSortV2TilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(selfSize);
    uint8_t* linearIndex = (uint8_t*)AscendC::GmAlloc(linearIndexSize);
    uint8_t* posIdx = (uint8_t*)AscendC::GmAlloc(posIdxSize);
    uint8_t* values = (uint8_t*)AscendC::GmAlloc(valuesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    IndexPutWithSortV2TilingData tilingData = {};
    tilingData.nonIndexedDimNum = 1;
    tilingData.indexedDimSize = indicesNum;
    tilingData.nonIndexedDimSize = selfShape[1];
    tilingData.indexedThreadNum = indicesNum;
    tilingData.nonIndexedThreadNum = selfShape[1];
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(0, 0, 0, 0, 0));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_with_sort_v2, 1, self, linearIndex, posIdx, values, output, workspace, tiling);

    AscendC::GmFree(self);
    AscendC::GmFree(linearIndex);
    AscendC::GmFree(posIdx);
    AscendC::GmFree(values);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD path, assign mode: ACCUMULATE=0, ALL_INDEXED=0, INDEXED_BLOCK_MODE=0, IS_CAST=0, IS_SIMD=1
// self: FP32 shape [4,3], linearIndex: INT32 shape [2], posIdx: INT32 shape [2], values: FP32 shape [2,3]
TEST_F(index_put_with_sort_v2_test, test_simd_assign_b32)
{
    int64_t selfShape[2] = {4, 3};
    int64_t indicesNum = 2;
    int64_t valueShape[2] = {2, 3};

    size_t selfSize = selfShape[0] * selfShape[1] * sizeof(float);
    size_t linearIndexSize = indicesNum * sizeof(int32_t);
    size_t posIdxSize = indicesNum * sizeof(int32_t);
    size_t valuesSize = valueShape[0] * valueShape[1] * sizeof(float);
    size_t outputSize = selfShape[0] * selfShape[1] * sizeof(float);
    size_t tilingSize = sizeof(IndexPutWithSortV2SimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(selfSize);
    uint8_t* linearIndex = (uint8_t*)AscendC::GmAlloc(linearIndexSize);
    uint8_t* posIdx = (uint8_t*)AscendC::GmAlloc(posIdxSize);
    uint8_t* values = (uint8_t*)AscendC::GmAlloc(valuesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    IndexPutWithSortV2SimdTilingData tilingData = {};
    tilingData.nonIndexedDimNum = 1;
    tilingData.indexedDimSize = indicesNum;
    tilingData.nonIndexedDimSize = selfShape[1];
    tilingData.indicesFactor = 256;
    tilingData.ubFactor = 256;
    tilingData.rowBlockFactor = 1;
    tilingData.rowUseCoreNum = 1;
    tilingData.rowTailBlockFactor = 0;
    tilingData.colBlockFactor = 1;
    tilingData.colUseCoreNum = 1;
    tilingData.colTailBlockFactor = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(0, 0, 0, 0, 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_with_sort_v2, 1, self, linearIndex, posIdx, values, output, workspace, tiling);

    AscendC::GmFree(self);
    AscendC::GmFree(linearIndex);
    AscendC::GmFree(posIdx);
    AscendC::GmFree(values);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// SIMD path, accumulate mode: ACCUMULATE=1, ALL_INDEXED=0, INDEXED_BLOCK_MODE=0, IS_CAST=0, IS_SIMD=1
// self: FP32 shape [4,3], linearIndex: INT32 shape [2], posIdx: INT32 shape [2], values: FP32 shape [2,3]
TEST_F(index_put_with_sort_v2_test, test_simd_accumulate_b32)
{
    int64_t selfShape[2] = {4, 3};
    int64_t indicesNum = 2;
    int64_t valueShape[2] = {2, 3};

    size_t selfSize = selfShape[0] * selfShape[1] * sizeof(float);
    size_t linearIndexSize = indicesNum * sizeof(int32_t);
    size_t posIdxSize = indicesNum * sizeof(int32_t);
    size_t valuesSize = valueShape[0] * valueShape[1] * sizeof(float);
    size_t outputSize = selfShape[0] * selfShape[1] * sizeof(float);
    size_t tilingSize = sizeof(IndexPutWithSortV2SimdTilingData);
    size_t workSpaceSize = 16 * 1024 * 1024;

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(selfSize);
    uint8_t* linearIndex = (uint8_t*)AscendC::GmAlloc(linearIndexSize);
    uint8_t* posIdx = (uint8_t*)AscendC::GmAlloc(posIdxSize);
    uint8_t* values = (uint8_t*)AscendC::GmAlloc(valuesSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workSpaceSize);

    memset(workspace, 0, workSpaceSize);

    IndexPutWithSortV2SimdTilingData tilingData = {};
    tilingData.nonIndexedDimNum = 1;
    tilingData.indexedDimSize = indicesNum;
    tilingData.nonIndexedDimSize = selfShape[1];
    tilingData.indicesFactor = 256;
    tilingData.ubFactor = 256;
    tilingData.rowBlockFactor = 1;
    tilingData.rowUseCoreNum = 1;
    tilingData.rowTailBlockFactor = 0;
    tilingData.colBlockFactor = 1;
    tilingData.colUseCoreNum = 1;
    tilingData.colTailBlockFactor = 0;
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(1, 0, 0, 0, 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(index_put_with_sort_v2, 1, self, linearIndex, posIdx, values, output, workspace, tiling);

    AscendC::GmFree(self);
    AscendC::GmFree(linearIndex);
    AscendC::GmFree(posIdx);
    AscendC::GmFree(values);
    AscendC::GmFree(output);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}