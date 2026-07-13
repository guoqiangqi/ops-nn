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
#include "reverse_v2_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void reverse_v2(
    GM_ADDR x, GM_ADDR axis, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class reverse_v2_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "reverse_v2_kernel_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "reverse_v2_kernel_test TearDown\n" << endl; }

    static void RunSimt2dTest(int tilingKey, bool isReverse)
    {
        const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
        const int kCoreNum = 48;
        const int64_t dim0 = 3;
        const int64_t dim1 = 5;
        const int64_t inputSize = dim0 * dim1;
        const size_t dataSize = inputSize * sizeof(float);

        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ReverseV2TilingData));
        uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(dataSize);
        uint8_t* axisGM = (uint8_t*)AscendC::GmAlloc(sizeof(int64_t));
        uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(dataSize);

        memset(xGM, 0, dataSize);
        memset(axisGM, 0, sizeof(int64_t));
        memset(yGM, 0, dataSize);

        ReverseV2TilingData* tilingData = reinterpret_cast<ReverseV2TilingData*>(tiling);
        memset(tilingData, 0, sizeof(ReverseV2TilingData));
        tilingData->param0 = dim1;
        tilingData->dim0 = dim0;
        tilingData->dim1 = dim1;
        tilingData->inputSize = inputSize;
        tilingData->blockFactor = inputSize;
        tilingData->blockTail = 0;
        tilingData->dtypeSize = sizeof(float);
        tilingData->dimNum = 2;
        tilingData->dim0Reversed = isReverse ? 1 : 0;
        tilingData->usedCoreNum = 1;

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(reverse_v2, kCoreNum, xGM, axisGM, yGM, workspace, tiling);

        AscendC::GmFree(yGM);
        AscendC::GmFree(axisGM);
        AscendC::GmFree(xGM);
        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
    }

    static void RunTensorMoveTest(int tilingKey, size_t elemSize)
    {
        const size_t kSysWorkspaceSize = 16 * 1024 * 1024 + 4096;
        const int kCoreNum = 48;
        const int64_t dim0 = 1;
        const int64_t dim1 = 5;
        const int64_t inputSize = dim0 * dim1;
        const size_t dataSize = inputSize * elemSize;

        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kSysWorkspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(TensorMoveTilingData));
        uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(dataSize);
        uint8_t* axisGM = (uint8_t*)AscendC::GmAlloc(sizeof(int64_t));
        uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(dataSize);

        memset(xGM, 0, dataSize);
        memset(axisGM, 0, sizeof(int64_t));
        memset(yGM, 0, dataSize);

        TensorMoveTilingData* tilingData = reinterpret_cast<TensorMoveTilingData*>(tiling);
        memset(tilingData, 0, sizeof(TensorMoveTilingData));
        tilingData->totalCoreNum = kCoreNum;
        tilingData->usedCoreNum = 1;
        tilingData->blockFactor = inputSize;
        tilingData->tailBlockFactor = 0;
        tilingData->ubFactor = inputSize;
        tilingData->tailBlockTailUbFactor = 0;
        tilingData->tilingKey = tilingKey;

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(reverse_v2, kCoreNum, xGM, axisGM, yGM, workspace, tiling);

        AscendC::GmFree(yGM);
        AscendC::GmFree(axisGM);
        AscendC::GmFree(xGM);
        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
    }
};

// SIMT 2D, dim0 reversed, float, tiling key = 2101
TEST_F(reverse_v2_kernel_test, reverse_v2_kernel_test_key_2101)
{
    RunSimt2dTest(2101, true);
}

// SIMT 2D, dim0 not reversed, float, tiling key = 2011
TEST_F(reverse_v2_kernel_test, reverse_v2_kernel_test_key_2011)
{
    RunSimt2dTest(2011, false);
}

// TensorMove INT8, tiling key = 1000
TEST_F(reverse_v2_kernel_test, reverse_v2_kernel_test_key_1000)
{
    RunTensorMoveTest(1000, sizeof(int8_t));
}

// TensorMove FLOAT (4 bytes), tiling key = 4000
TEST_F(reverse_v2_kernel_test, reverse_v2_kernel_test_key_4000)
{
    RunTensorMoveTest(4000, sizeof(float));
}