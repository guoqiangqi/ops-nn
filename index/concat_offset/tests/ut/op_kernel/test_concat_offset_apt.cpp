/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <iostream>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/arch35/concat_offset_struct.h"

using namespace std;

constexpr int64_t CONCAT_OFFSET_SIMT_TILING_KEY = 1000;

template <typename T>
__global__ __aicore__ void concat_offset(GM_ADDR concat_dim, GM_ADDR x, GM_ADDR y,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConcatOffsetTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(CONCAT_OFFSET_SIMT_TILING_KEY)) {
        AscendC::InitSocState();
        ConcatOffsetTilingData* td = &tilingData;

        int32_t perTensorShapeSize = static_cast<int32_t>(td->perTensorShapeSize);
        int32_t concatDim = static_cast<int32_t>(td->concatDim);
        int32_t needCalNum = static_cast<int32_t>(td->needCalNum);

        __gm__ uint64_t* xDataAddr = reinterpret_cast<__gm__ uint64_t*>(x);
        uint64_t xDataPtrOffset = *xDataAddr;
        __gm__ uint64_t* xDataPtr = xDataAddr + (xDataPtrOffset >> 3);

        __gm__ uint64_t* yDataAddr = reinterpret_cast<__gm__ uint64_t*>(y);
        uint64_t yDataPtrOffset = *yDataAddr;
        __gm__ uint64_t* yDataPtr = yDataAddr + (yDataPtrOffset >> 3);

        for (int32_t idx = 0; idx < needCalNum; idx++) {
            int32_t tensorIdx = idx / perTensorShapeSize;
            int32_t dimIdx = idx % perTensorShapeSize;

            T value = 0;
            if (dimIdx == concatDim) {
                for (int32_t i = 0; i < tensorIdx; i++) {
                    value += reinterpret_cast<__gm__ T*>(*(xDataPtr + i))[concatDim];
                }
            }
            reinterpret_cast<__gm__ T*>(*(yDataPtr + tensorIdx))[dimIdx] = value;
        }
    }
}

class ConcatOffsetKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ConcatOffsetKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "ConcatOffsetKernelTest TearDown" << endl; }
};

static void FillTilingData(ConcatOffsetTilingData* td,
                           int64_t threadNum, int64_t concatDim,
                           int64_t perTensorShapeSize, int64_t needCalNum)
{
    memset(td, 0, sizeof(ConcatOffsetTilingData));
    td->threadNum = threadNum;
    td->concatDim = concatDim;
    td->perTensorShapeSize = perTensorShapeSize;
    td->needCalNum = needCalNum;
}

static void BuildTensorList(uint8_t* listBuf, int32_t numTensors,
                            uint8_t** tensorDataAddrs)
{
    uint64_t* header = reinterpret_cast<uint64_t*>(listBuf);
    header[0] = sizeof(uint64_t);
    for (int32_t i = 0; i < numTensors; i++) {
        header[1 + i] = reinterpret_cast<uint64_t>(tensorDataAddrs[i]);
    }
}

TEST_F(ConcatOffsetKernelTest, int32_3tensors_dim0_shapesize4)
{
    int64_t N = 3;
    int64_t perTensorShapeSize = 4;
    int64_t concatDim = 0;
    int64_t needCalNum = N * perTensorShapeSize;
    int64_t threadNum = 2048;

    size_t elemSize = sizeof(int32_t);
    size_t perTensorBytes = perTensorShapeSize * elemSize;
    size_t concatDimBytes = 1 * elemSize;
    size_t listHeaderBytes = sizeof(uint64_t) * (1 + N);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(ConcatOffsetTilingData);

    uint8_t* concat_dim = (uint8_t*)AscendC::GmAlloc(concatDimBytes);
    uint8_t* xListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* yListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    std::vector<uint8_t*> xTensors(N);
    std::vector<uint8_t*> yTensors(N);
    for (int64_t i = 0; i < N; i++) {
        xTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
        yTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
    }

    auto* concatDimData = reinterpret_cast<int32_t*>(concat_dim);
    concatDimData[0] = 0;

    int32_t xValues0[] = {2, 3, 4, 5};
    int32_t xValues1[] = {2, 3, 4, 5};
    int32_t xValues2[] = {2, 3, 4, 5};
    memcpy(reinterpret_cast<int32_t*>(xTensors[0]), xValues0, perTensorBytes);
    memcpy(reinterpret_cast<int32_t*>(xTensors[1]), xValues1, perTensorBytes);
    memcpy(reinterpret_cast<int32_t*>(xTensors[2]), xValues2, perTensorBytes);

    for (int64_t i = 0; i < N; i++) {
        memset(yTensors[i], 0, perTensorBytes);
    }

    BuildTensorList(xListBuf, N, xTensors.data());
    BuildTensorList(yListBuf, N, yTensors.data());

    auto* td = reinterpret_cast<ConcatOffsetTilingData*>(tiling);
    FillTilingData(td, threadNum, concatDim, perTensorShapeSize, needCalNum);

    uint64_t tilingKey = CONCAT_OFFSET_SIMT_TILING_KEY;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR concat_dim, GM_ADDR x, GM_ADDR y,
                       GM_ADDR workspace, GM_ADDR tiling) {
        ::concat_offset<int32_t>(concat_dim, x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, concat_dim, xListBuf, yListBuf, workspace, tiling);

    auto* y0 = reinterpret_cast<int32_t*>(yTensors[0]);
    auto* y1 = reinterpret_cast<int32_t*>(yTensors[1]);
    auto* y2 = reinterpret_cast<int32_t*>(yTensors[2]);

    int32_t expectedY0[] = {0, 0, 0, 0};
    int32_t expectedY1[] = {2, 0, 0, 0};
    int32_t expectedY2[] = {4, 0, 0, 0};
    for (int64_t i = 0; i < perTensorShapeSize; i++) {
        EXPECT_EQ(y0[i], expectedY0[i]) << "y0 mismatch at index " << i;
        EXPECT_EQ(y1[i], expectedY1[i]) << "y1 mismatch at index " << i;
        EXPECT_EQ(y2[i], expectedY2[i]) << "y2 mismatch at index " << i;
    }

    AscendC::GmFree((void*)concat_dim);
    AscendC::GmFree((void*)xListBuf);
    AscendC::GmFree((void*)yListBuf);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    for (int64_t i = 0; i < N; i++) {
        AscendC::GmFree((void*)xTensors[i]);
        AscendC::GmFree((void*)yTensors[i]);
    }
}

TEST_F(ConcatOffsetKernelTest, int32_2tensors_dim1_shapesize3)
{
    int64_t N = 2;
    int64_t perTensorShapeSize = 3;
    int64_t concatDim = 1;
    int64_t needCalNum = N * perTensorShapeSize;
    int64_t threadNum = 2048;

    size_t elemSize = sizeof(int32_t);
    size_t perTensorBytes = perTensorShapeSize * elemSize;
    size_t concatDimBytes = 1 * elemSize;
    size_t listHeaderBytes = sizeof(uint64_t) * (1 + N);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(ConcatOffsetTilingData);

    uint8_t* concat_dim = (uint8_t*)AscendC::GmAlloc(concatDimBytes);
    uint8_t* xListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* yListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    std::vector<uint8_t*> xTensors(N);
    std::vector<uint8_t*> yTensors(N);
    for (int64_t i = 0; i < N; i++) {
        xTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
        yTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
    }

    auto* concatDimData = reinterpret_cast<int32_t*>(concat_dim);
    concatDimData[0] = 1;

    int32_t xValues0[] = {5, 3, 7};
    int32_t xValues1[] = {5, 3, 7};
    memcpy(reinterpret_cast<int32_t*>(xTensors[0]), xValues0, perTensorBytes);
    memcpy(reinterpret_cast<int32_t*>(xTensors[1]), xValues1, perTensorBytes);

    for (int64_t i = 0; i < N; i++) {
        memset(yTensors[i], 0, perTensorBytes);
    }

    BuildTensorList(xListBuf, N, xTensors.data());
    BuildTensorList(yListBuf, N, yTensors.data());

    auto* td = reinterpret_cast<ConcatOffsetTilingData*>(tiling);
    FillTilingData(td, threadNum, concatDim, perTensorShapeSize, needCalNum);

    uint64_t tilingKey = CONCAT_OFFSET_SIMT_TILING_KEY;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR concat_dim, GM_ADDR x, GM_ADDR y,
                       GM_ADDR workspace, GM_ADDR tiling) {
        ::concat_offset<int32_t>(concat_dim, x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, concat_dim, xListBuf, yListBuf, workspace, tiling);

    auto* y0 = reinterpret_cast<int32_t*>(yTensors[0]);
    auto* y1 = reinterpret_cast<int32_t*>(yTensors[1]);

    int32_t expectedY0[] = {0, 0, 0};
    int32_t expectedY1[] = {0, 3, 0};
    for (int64_t i = 0; i < perTensorShapeSize; i++) {
        EXPECT_EQ(y0[i], expectedY0[i]) << "y0 mismatch at index " << i;
        EXPECT_EQ(y1[i], expectedY1[i]) << "y1 mismatch at index " << i;
    }

    AscendC::GmFree((void*)concat_dim);
    AscendC::GmFree((void*)xListBuf);
    AscendC::GmFree((void*)yListBuf);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    for (int64_t i = 0; i < N; i++) {
        AscendC::GmFree((void*)xTensors[i]);
        AscendC::GmFree((void*)yTensors[i]);
    }
}

TEST_F(ConcatOffsetKernelTest, int32_4tensors_dim2_shapesize8)
{
    int64_t N = 4;
    int64_t perTensorShapeSize = 8;
    int64_t concatDim = 2;
    int64_t needCalNum = N * perTensorShapeSize;
    int64_t threadNum = 2048;

    size_t elemSize = sizeof(int32_t);
    size_t perTensorBytes = perTensorShapeSize * elemSize;
    size_t concatDimBytes = 1 * elemSize;
    size_t listHeaderBytes = sizeof(uint64_t) * (1 + N);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(ConcatOffsetTilingData);

    uint8_t* concat_dim = (uint8_t*)AscendC::GmAlloc(concatDimBytes);
    uint8_t* xListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* yListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    std::vector<uint8_t*> xTensors(N);
    std::vector<uint8_t*> yTensors(N);
    for (int64_t i = 0; i < N; i++) {
        xTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
        yTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
    }

    auto* concatDimData = reinterpret_cast<int32_t*>(concat_dim);
    concatDimData[0] = 2;

    int32_t xValues[] = {1, 2, 10, 4, 5, 6, 7, 8};
    for (int64_t i = 0; i < N; i++) {
        memcpy(reinterpret_cast<int32_t*>(xTensors[i]), xValues, perTensorBytes);
    }

    for (int64_t i = 0; i < N; i++) {
        memset(yTensors[i], 0, perTensorBytes);
    }

    BuildTensorList(xListBuf, N, xTensors.data());
    BuildTensorList(yListBuf, N, yTensors.data());

    auto* td = reinterpret_cast<ConcatOffsetTilingData*>(tiling);
    FillTilingData(td, threadNum, concatDim, perTensorShapeSize, needCalNum);

    uint64_t tilingKey = CONCAT_OFFSET_SIMT_TILING_KEY;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR concat_dim, GM_ADDR x, GM_ADDR y,
                       GM_ADDR workspace, GM_ADDR tiling) {
        ::concat_offset<int32_t>(concat_dim, x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, concat_dim, xListBuf, yListBuf, workspace, tiling);

    auto* y0 = reinterpret_cast<int32_t*>(yTensors[0]);
    auto* y1 = reinterpret_cast<int32_t*>(yTensors[1]);
    auto* y2 = reinterpret_cast<int32_t*>(yTensors[2]);
    auto* y3 = reinterpret_cast<int32_t*>(yTensors[3]);

    int32_t expectedY0[] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t expectedY1[] = {0, 0, 10, 0, 0, 0, 0, 0};
    int32_t expectedY2[] = {0, 0, 20, 0, 0, 0, 0, 0};
    int32_t expectedY3[] = {0, 0, 30, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < perTensorShapeSize; i++) {
        EXPECT_EQ(y0[i], expectedY0[i]) << "y0 mismatch at index " << i;
        EXPECT_EQ(y1[i], expectedY1[i]) << "y1 mismatch at index " << i;
        EXPECT_EQ(y2[i], expectedY2[i]) << "y2 mismatch at index " << i;
        EXPECT_EQ(y3[i], expectedY3[i]) << "y3 mismatch at index " << i;
    }

    AscendC::GmFree((void*)concat_dim);
    AscendC::GmFree((void*)xListBuf);
    AscendC::GmFree((void*)yListBuf);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    for (int64_t i = 0; i < N; i++) {
        AscendC::GmFree((void*)xTensors[i]);
        AscendC::GmFree((void*)yTensors[i]);
    }
}

TEST_F(ConcatOffsetKernelTest, int32_2tensors_dim0_shapesize1)
{
    int64_t N = 2;
    int64_t perTensorShapeSize = 1;
    int64_t concatDim = 0;
    int64_t needCalNum = N * perTensorShapeSize;
    int64_t threadNum = 2048;

    size_t elemSize = sizeof(int32_t);
    size_t perTensorBytes = perTensorShapeSize * elemSize;
    size_t concatDimBytes = 1 * elemSize;
    size_t listHeaderBytes = sizeof(uint64_t) * (1 + N);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(ConcatOffsetTilingData);

    uint8_t* concat_dim = (uint8_t*)AscendC::GmAlloc(concatDimBytes);
    uint8_t* xListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* yListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    std::vector<uint8_t*> xTensors(N);
    std::vector<uint8_t*> yTensors(N);
    for (int64_t i = 0; i < N; i++) {
        xTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
        yTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
    }

    auto* concatDimData = reinterpret_cast<int32_t*>(concat_dim);
    concatDimData[0] = 0;

    int32_t xValues0[] = {7};
    int32_t xValues1[] = {7};
    memcpy(reinterpret_cast<int32_t*>(xTensors[0]), xValues0, perTensorBytes);
    memcpy(reinterpret_cast<int32_t*>(xTensors[1]), xValues1, perTensorBytes);

    for (int64_t i = 0; i < N; i++) {
        memset(yTensors[i], 0, perTensorBytes);
    }

    BuildTensorList(xListBuf, N, xTensors.data());
    BuildTensorList(yListBuf, N, yTensors.data());

    auto* td = reinterpret_cast<ConcatOffsetTilingData*>(tiling);
    FillTilingData(td, threadNum, concatDim, perTensorShapeSize, needCalNum);

    uint64_t tilingKey = CONCAT_OFFSET_SIMT_TILING_KEY;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR concat_dim, GM_ADDR x, GM_ADDR y,
                       GM_ADDR workspace, GM_ADDR tiling) {
        ::concat_offset<int32_t>(concat_dim, x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, concat_dim, xListBuf, yListBuf, workspace, tiling);

    auto* y0 = reinterpret_cast<int32_t*>(yTensors[0]);
    auto* y1 = reinterpret_cast<int32_t*>(yTensors[1]);

    int32_t expectedY0[] = {0};
    int32_t expectedY1[] = {7};
    for (int64_t i = 0; i < perTensorShapeSize; i++) {
        EXPECT_EQ(y0[i], expectedY0[i]) << "y0 mismatch at index " << i;
        EXPECT_EQ(y1[i], expectedY1[i]) << "y1 mismatch at index " << i;
    }

    AscendC::GmFree((void*)concat_dim);
    AscendC::GmFree((void*)xListBuf);
    AscendC::GmFree((void*)yListBuf);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    for (int64_t i = 0; i < N; i++) {
        AscendC::GmFree((void*)xTensors[i]);
        AscendC::GmFree((void*)yTensors[i]);
    }
}

TEST_F(ConcatOffsetKernelTest, int32_negative_concat_dim)
{
    int64_t N = 3;
    int64_t perTensorShapeSize = 4;
    int64_t concatDim = 3;
    int64_t needCalNum = N * perTensorShapeSize;
    int64_t threadNum = 2048;

    size_t elemSize = sizeof(int32_t);
    size_t perTensorBytes = perTensorShapeSize * elemSize;
    size_t concatDimBytes = 1 * elemSize;
    size_t listHeaderBytes = sizeof(uint64_t) * (1 + N);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(ConcatOffsetTilingData);

    uint8_t* concat_dim = (uint8_t*)AscendC::GmAlloc(concatDimBytes);
    uint8_t* xListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* yListBuf = (uint8_t*)AscendC::GmAlloc(listHeaderBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    std::vector<uint8_t*> xTensors(N);
    std::vector<uint8_t*> yTensors(N);
    for (int64_t i = 0; i < N; i++) {
        xTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
        yTensors[i] = (uint8_t*)AscendC::GmAlloc(perTensorBytes);
    }

    auto* concatDimData = reinterpret_cast<int32_t*>(concat_dim);
    concatDimData[0] = -1;

    int32_t xValues[] = {1, 2, 3, 6};
    for (int64_t i = 0; i < N; i++) {
        memcpy(reinterpret_cast<int32_t*>(xTensors[i]), xValues, perTensorBytes);
    }

    for (int64_t i = 0; i < N; i++) {
        memset(yTensors[i], 0, perTensorBytes);
    }

    BuildTensorList(xListBuf, N, xTensors.data());
    BuildTensorList(yListBuf, N, yTensors.data());

    auto* td = reinterpret_cast<ConcatOffsetTilingData*>(tiling);
    FillTilingData(td, threadNum, concatDim, perTensorShapeSize, needCalNum);

    uint64_t tilingKey = CONCAT_OFFSET_SIMT_TILING_KEY;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR concat_dim, GM_ADDR x, GM_ADDR y,
                       GM_ADDR workspace, GM_ADDR tiling) {
        ::concat_offset<int32_t>(concat_dim, x, y, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, concat_dim, xListBuf, yListBuf, workspace, tiling);

    auto* y0 = reinterpret_cast<int32_t*>(yTensors[0]);
    auto* y1 = reinterpret_cast<int32_t*>(yTensors[1]);
    auto* y2 = reinterpret_cast<int32_t*>(yTensors[2]);

    int32_t expectedY0[] = {0, 0, 0, 0};
    int32_t expectedY1[] = {0, 0, 0, 6};
    int32_t expectedY2[] = {0, 0, 0, 12};
    for (int64_t i = 0; i < perTensorShapeSize; i++) {
        EXPECT_EQ(y0[i], expectedY0[i]) << "y0 mismatch at index " << i;
        EXPECT_EQ(y1[i], expectedY1[i]) << "y1 mismatch at index " << i;
        EXPECT_EQ(y2[i], expectedY2[i]) << "y2 mismatch at index " << i;
    }

    AscendC::GmFree((void*)concat_dim);
    AscendC::GmFree((void*)xListBuf);
    AscendC::GmFree((void*)yListBuf);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    for (int64_t i = 0; i < N; i++) {
        AscendC::GmFree((void*)xTensors[i]);
        AscendC::GmFree((void*)yTensors[i]);
    }
}
