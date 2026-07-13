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
 * \file test_repeat_interleave.cpp
 * \brief kernel UT for repeat_interleave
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
#include "../../../op_host/arch35/repeat_interleave_tiling_normal.h"

using namespace std;

#define BATCH_TILING_REPEAT_SCALAR 101
#define BATCH_TILING_REPEAT_TENSOR 102
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32 201
#define BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64 202

extern "C" __global__ __aicore__ void repeat_interleave(
    GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class repeat_interleave_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "repeat_interleave_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "repeat_interleave_test TearDown\n" << endl; }
};

// Scalar repeat: x shape [2, 3, 4] FP16, repeats=2, axis=0, tiling key 101
TEST_F(repeat_interleave_test, test_scalar_repeat_int32)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t repeatsEleNums = 1; // scalar
    int64_t repeatsVal = 2;
    int64_t yEleNums = xEleNums * repeatsVal; // 48

    size_t xByteSize = xEleNums * sizeof(uint16_t); // FP16
    size_t repeatsByteSize = repeatsEleNums * sizeof(int32_t);
    size_t yByteSize = yEleNums * sizeof(uint16_t);
    size_t tilingSize = sizeof(RepeatInterleaveTilingKernelDataNorm);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* repeats = (uint8_t*)AscendC::GmAlloc(repeatsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    // mergedDims: n=2, repeats=1, cp=12 (MergDimForScalar with axis=0)
    int64_t mergedDims[3] = {2, 1, 12};

    RepeatInterleaveTilingKernelDataNorm tilingData = {};
    tilingData.set_totalCoreNum(64);
    tilingData.set_usedCoreNum(1);
    tilingData.set_eachCoreBatchCount(2);
    tilingData.set_tailCoreBatchCount(2);
    tilingData.set_isSplitCP(0);
    tilingData.set_normalCP(0);
    tilingData.set_tailCP(0);
    tilingData.set_cpSlice(0);
    tilingData.set_ubFactor(10560);
    tilingData.set_repeatsCount(2);
    tilingData.set_totalRepeatSum(4);
    tilingData.set_mergedDims(mergedDims);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(BATCH_TILING_REPEAT_SCALAR);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(repeat_interleave, numBlocks, x, repeats, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(repeats);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Tensor repeat: x shape [2, 3, 4] FP16, repeats [2, 3, 2] INT32, axis=1, tiling key 102
TEST_F(repeat_interleave_test, test_tensor_repeat_int32)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t repeatsEleNums = 3;
    int64_t yEleNums = xEleNums * 2; // 48 (approx, based on repeats)

    size_t xByteSize = xEleNums * sizeof(uint16_t); // FP16
    size_t repeatsByteSize = repeatsEleNums * sizeof(int32_t);
    size_t yByteSize = yEleNums * sizeof(uint16_t);
    size_t tilingSize = sizeof(RepeatInterleaveTilingKernelDataNorm);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* repeats = (uint8_t*)AscendC::GmAlloc(repeatsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    // mergedDims: n=2, repeats=3, cp=4 (MergDimForTensor with axis=1)
    int64_t mergedDims[3] = {2, 3, 4};

    // totalRepeatSum = 2+3+2 = 7
    int64_t totalRepeatSum = 7;

    RepeatInterleaveTilingKernelDataNorm tilingData = {};
    tilingData.set_totalCoreNum(64);
    tilingData.set_usedCoreNum(1);
    tilingData.set_eachCoreBatchCount(2);
    tilingData.set_tailCoreBatchCount(2);
    tilingData.set_isSplitCP(0);
    tilingData.set_normalCP(0);
    tilingData.set_tailCP(0);
    tilingData.set_cpSlice(0);
    tilingData.set_ubFactor(10560);
    tilingData.set_repeatsCount(-1);
    tilingData.set_totalRepeatSum(totalRepeatSum);
    tilingData.set_mergedDims(mergedDims);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(BATCH_TILING_REPEAT_TENSOR);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(repeat_interleave, numBlocks, x, repeats, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(repeats);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Split repeats shape int32: larger batch, tiling key 201, uses RepeatInterleaveTilingKernelDataSmall
TEST_F(repeat_interleave_test, test_split_repeats_int32)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t repeatsEleNums = 3;
    int64_t yEleNums = xEleNums * 2; // 48

    size_t xByteSize = xEleNums * sizeof(uint16_t); // FP16
    size_t repeatsByteSize = repeatsEleNums * sizeof(int32_t);
    size_t yByteSize = yEleNums * sizeof(uint16_t);
    size_t tilingSize = sizeof(RepeatInterleaveTilingKernelDataSmall);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* repeats = (uint8_t*)AscendC::GmAlloc(repeatsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    // mergedDims for split repeats: n=2, repeats=3, cp=4
    int64_t mergedDims[3] = {2, 3, 4};

    RepeatInterleaveTilingKernelDataSmall tilingData = {};
    tilingData.set_totalCoreNum(64);
    tilingData.set_usedCoreNum(1);
    tilingData.set_eachCoreBatchCount(2);
    tilingData.set_tailCoreBatchCount(2);
    tilingData.set_normalRepeatsCount(3);
    tilingData.set_tailRepeatsCount(3);
    tilingData.set_repeatsSlice(1);
    tilingData.set_ubFactor(10240);
    tilingData.set_totalRepeatSum(7);
    tilingData.set_averageRepeatTime(2);
    tilingData.set_mergedDims(mergedDims);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(BATCH_TILING_SPLIT_REPEATS_SHAPE_INT32);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(repeat_interleave, numBlocks, x, repeats, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(repeats);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Split repeats shape int64: int64 repeats, tiling key 202
TEST_F(repeat_interleave_test, test_split_repeats_int64)
{
    int64_t xDim0 = 2;
    int64_t xDim1 = 3;
    int64_t xDim2 = 4;
    int64_t xEleNums = xDim0 * xDim1 * xDim2; // 24
    int64_t repeatsEleNums = 3;
    int64_t yEleNums = xEleNums * 2; // 48

    size_t xByteSize = xEleNums * sizeof(uint16_t); // FP16
    size_t repeatsByteSize = repeatsEleNums * sizeof(int64_t);
    size_t yByteSize = yEleNums * sizeof(uint16_t);
    size_t tilingSize = sizeof(RepeatInterleaveTilingKernelDataSmall);
    size_t sysWorkSpaceSize = 16 * 1024 * 1024 + 64 * 128;
    uint32_t numBlocks = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* repeats = (uint8_t*)AscendC::GmAlloc(repeatsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkSpaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(workspace, 0, sysWorkSpaceSize);
    memset(y, 0, yByteSize);

    // mergedDims for split repeats: n=2, repeats=3, cp=4
    int64_t mergedDims[3] = {2, 3, 4};

    RepeatInterleaveTilingKernelDataSmall tilingData = {};
    tilingData.set_totalCoreNum(64);
    tilingData.set_usedCoreNum(1);
    tilingData.set_eachCoreBatchCount(2);
    tilingData.set_tailCoreBatchCount(2);
    tilingData.set_normalRepeatsCount(3);
    tilingData.set_tailRepeatsCount(3);
    tilingData.set_repeatsSlice(1);
    tilingData.set_ubFactor(10240);
    tilingData.set_totalRepeatSum(7);
    tilingData.set_averageRepeatTime(2);
    tilingData.set_mergedDims(mergedDims);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    ICPU_SET_TILING_KEY(BATCH_TILING_SPLIT_REPEATS_SHAPE_INT64);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(repeat_interleave, numBlocks, x, repeats, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(repeats);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}