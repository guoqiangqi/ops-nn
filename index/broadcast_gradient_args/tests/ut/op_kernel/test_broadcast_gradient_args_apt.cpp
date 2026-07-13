/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <iostream>
#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/arch35/broadcast_gradient_args_perf.h"
#include "../../../op_kernel/arch35/broadcast_gradient_args_scalar.h"

using namespace std;

constexpr int64_t PERF_TEMPLATE_TILING_KEY = 0;
constexpr int64_t SCALAR_TEMPLATE_TILING_KEY = 1;

template <typename T>
__global__ __aicore__ void broadcast_gradient_args(GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
    GM_ADDR out_shape, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(PERF_TEMPLATE_TILING_KEY)) {
        AscendC::InitSocState();
        BroadcastGradientArgs::BroadcastGradientArgsPerf<T> op;
        op.Init(x1, x2, y1, y2, out_shape, &tilingData);
        op.Process();
        return;
    } else if (TILING_KEY_IS(SCALAR_TEMPLATE_TILING_KEY)) {
        AscendC::InitSocState();
        BroadcastGradientArgs::BroadcastGradientArgsScalar<T> op;
        op.Init(x1, x2, y1, y2, out_shape, &tilingData);
        op.Process();
        return;
    }
}

class BroadcastGradientArgsKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "BroadcastGradientArgsKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "BroadcastGradientArgsKernelTest TearDown" << endl; }
};

static void FillTilingData(BroadcastGradientArgsTilingData* td,
                           int64_t x1Len, int64_t x2Len, int64_t maxRank, int64_t ubMaxRank)
{
    memset(td, 0, sizeof(BroadcastGradientArgsTilingData));
    td->x1Len = x1Len;
    td->x2Len = x2Len;
    td->maxRank = maxRank;
    td->ubMaxRank = ubMaxRank;
}

TEST_F(BroadcastGradientArgsKernelTest, int32_full_load_equal_shapes)
{
    int64_t x1Len = 8;
    int64_t x2Len = 8;
    int64_t maxRank = 8;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int32_t*>(x1);
    auto* x2Data = reinterpret_cast<int32_t*>(x2);
    int32_t x1Values[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t x2Values[] = {1, 2, 1, 4, 1, 6, 1, 8};
    memcpy(x1Data, x1Values, x1Len * elemSize);
    memcpy(x2Data, x2Values, x2Len * elemSize);
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* y1Out = reinterpret_cast<int32_t*>(y1);
    auto* y2Out = reinterpret_cast<int32_t*>(y2);
    int64_t y1Count = 1;
    int32_t expectedY1[] = {0};
    for (int64_t i = 0; i < y1Count; i++) {
        EXPECT_EQ(y1Out[i], expectedY1[i]) << "y1 mismatch at index " << i;
    }

    int64_t y2Count = 4;
    int32_t expectedY2[] = {2, 4, 6, 8};
    for (int64_t i = 0; i < y2Count; i++) {
        EXPECT_EQ(y2Out[i], expectedY2[i]) << "y2 mismatch at index " << i;
    }

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int64_full_load_equal_shapes)
{
    int64_t x1Len = 8;
    int64_t x2Len = 8;
    int64_t maxRank = 8;
    int64_t ubMaxRank = 6096;

    size_t elemSize = sizeof(int64_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int64_t*>(x1);
    auto* x2Data = reinterpret_cast<int64_t*>(x2);
    int64_t x1Values[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int64_t x2Values[] = {1, 2, 1, 4, 1, 6, 1, 8};
    memcpy(x1Data, x1Values, x1Len * elemSize);
    memcpy(x2Data, x2Values, x2Len * elemSize);
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int64_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* y1Out = reinterpret_cast<int64_t*>(y1);
    auto* y2Out = reinterpret_cast<int64_t*>(y2);
    int64_t y1Count = 1;
    int64_t expectedY1[] = {0};
    for (int64_t i = 0; i < y1Count; i++) {
        EXPECT_EQ(y1Out[i], expectedY1[i]) << "y1 mismatch at index " << i;
    }

    int64_t y2Count = 4;
    int64_t expectedY2[] = {2, 4, 6, 8};
    for (int64_t i = 0; i < y2Count; i++) {
        EXPECT_EQ(y2Out[i], expectedY2[i]) << "y2 mismatch at index " << i;
    }

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int32_full_load_all_equal)
{
    int64_t x1Len = 8;
    int64_t x2Len = 8;
    int64_t maxRank = 8;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int32_t*>(x1);
    auto* x2Data = reinterpret_cast<int32_t*>(x2);
    int32_t sameValues[] = {1, 2, 1, 4, 1, 6, 1, 8};
    memcpy(x1Data, sameValues, x1Len * elemSize);
    memcpy(x2Data, sameValues, x2Len * elemSize);
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* outShapeData = reinterpret_cast<uint64_t*>(outShape);
    EXPECT_EQ(outShapeData[1], 0);
    EXPECT_EQ(outShapeData[10], 0);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int32_full_load_x1_shorter)
{
    int64_t x1Len = 3;
    int64_t x2Len = 8;
    int64_t maxRank = 8;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int32_t*>(x1);
    auto* x2Data = reinterpret_cast<int32_t*>(x2);
    int32_t x1Values[] = {2, 3, 4};
    int32_t x2Values[] = {1, 2, 1, 4, 1, 6, 1, 8};
    memcpy(x1Data, x1Values, x1Len * elemSize);
    memcpy(x2Data, x2Values, x2Len * elemSize);
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* y1Out = reinterpret_cast<int32_t*>(y1);
    auto* y2Out = reinterpret_cast<int32_t*>(y2);
    int64_t y1Count = 1;
    int32_t expectedY1[] = {0};
    for (int64_t i = 0; i < y1Count; i++) {
        EXPECT_EQ(y1Out[i], expectedY1[i]) << "y1 mismatch at index " << i;
    }

    int64_t y2Count = 4;
    int32_t expectedY2[] = {2, 4, 6, 8};
    for (int64_t i = 0; i < y2Count; i++) {
        EXPECT_EQ(y2Out[i], expectedY2[i]) << "y2 mismatch at index " << i;
    }

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int32_full_load_x2_shorter)
{
    int64_t x1Len = 8;
    int64_t x2Len = 3;
    int64_t maxRank = 8;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int32_t*>(x1);
    auto* x2Data = reinterpret_cast<int32_t*>(x2);
    int32_t x1Values[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t x2Values[] = {2, 3, 4};
    memcpy(x1Data, x1Values, x1Len * elemSize);
    memcpy(x2Data, x2Values, x2Len * elemSize);
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* y1Out = reinterpret_cast<int32_t*>(y1);
    auto* y2Out = reinterpret_cast<int32_t*>(y2);
    int64_t y1Count = 1;
    int32_t expectedY1[] = {0};
    for (int64_t i = 0; i < y1Count; i++) {
        EXPECT_EQ(y1Out[i], expectedY1[i]) << "y1 mismatch at index " << i;
    }

    int64_t y2Count = 5;
    int32_t expectedY2[] = {0, 2, 4, 6, 8};
    for (int64_t i = 0; i < y2Count; i++) {
        EXPECT_EQ(y2Out[i], expectedY2[i]) << "y2 mismatch at index " << i;
    }

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int32_full_load_zero_len)
{
    int64_t x1Len = 0;
    int64_t x2Len = 0;
    int64_t maxRank = 0;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = (x1Len > 0 ? x1Len : 1) * elemSize;
    size_t x2Bytes = (x2Len > 0 ? x2Len : 1) * elemSize;
    size_t y1Bytes = (maxRank > 0 ? maxRank : 1) * elemSize;
    size_t y2Bytes = (maxRank > 0 ? maxRank : 1) * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    memset(x1, 0, x1Bytes);
    memset(x2, 0, x2Bytes);
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* outShapeData = reinterpret_cast<uint64_t*>(outShape);
    EXPECT_EQ(outShapeData[1], 0);
    EXPECT_EQ(outShapeData[10], 0);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int32_scalar_load_equal_shapes)
{
    int64_t x1Len = 88888;
    int64_t x2Len = 88888;
    int64_t maxRank = 88888;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int32_t*>(x1);
    auto* x2Data = reinterpret_cast<int32_t*>(x2);
    for (int64_t i = 0; i < x1Len; i++) {
        x1Data[i] = static_cast<int32_t>((i % 8) + 1);
    }
    for (int64_t i = 0; i < x2Len; i++) {
        if (i % 2 == 0) {
            x2Data[i] = 1;
        } else {
            x2Data[i] = static_cast<int32_t>((i % 8) + 1);
        }
    }
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 1;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* outShapeData = reinterpret_cast<uint64_t*>(outShape);
    EXPECT_GT(outShapeData[1], 0);
    EXPECT_GT(outShapeData[10], 0);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int64_scalar_load_equal_shapes)
{
    int64_t x1Len = 88888;
    int64_t x2Len = 88888;
    int64_t maxRank = 88888;
    int64_t ubMaxRank = 6096;

    size_t elemSize = sizeof(int64_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int64_t*>(x1);
    auto* x2Data = reinterpret_cast<int64_t*>(x2);
    for (int64_t i = 0; i < x1Len; i++) {
        x1Data[i] = static_cast<int64_t>((i % 8) + 1);
    }
    for (int64_t i = 0; i < x2Len; i++) {
        if (i % 2 == 0) {
            x2Data[i] = 1;
        } else {
            x2Data[i] = static_cast<int64_t>((i % 8) + 1);
        }
    }
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 1;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int64_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* outShapeData = reinterpret_cast<uint64_t*>(outShape);
    EXPECT_GT(outShapeData[1], 0);
    EXPECT_GT(outShapeData[10], 0);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int32_scalar_load_x1_shorter)
{
    int64_t x1Len = 8;
    int64_t x2Len = 88888;
    int64_t maxRank = 88888;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = x1Len * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x1Data = reinterpret_cast<int32_t*>(x1);
    auto* x2Data = reinterpret_cast<int32_t*>(x2);
    int32_t x1Values[] = {2, 3, 4, 5, 6, 7, 8, 9};
    memcpy(x1Data, x1Values, x1Len * elemSize);
    for (int64_t i = 0; i < x2Len; i++) {
        if (i % 2 == 0) {
            x2Data[i] = 1;
        } else {
            x2Data[i] = static_cast<int32_t>((i % 8) + 2);
        }
    }
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 1;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* outShapeData = reinterpret_cast<uint64_t*>(outShape);
    EXPECT_GT(outShapeData[1], 0);
    EXPECT_GT(outShapeData[10], 0);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(BroadcastGradientArgsKernelTest, int32_scalar_load_x1_zero)
{
    int64_t x1Len = 0;
    int64_t x2Len = 88888;
    int64_t maxRank = 88888;
    int64_t ubMaxRank = 12208;

    size_t elemSize = sizeof(int32_t);
    size_t x1Bytes = (x1Len > 0 ? x1Len : 1) * elemSize;
    size_t x2Bytes = x2Len * elemSize;
    size_t y1Bytes = maxRank * elemSize;
    size_t y2Bytes = maxRank * elemSize;
    size_t outShapeBytes = 18 * sizeof(uint64_t);
    size_t workspaceSize = 16 * 1024 * 1024;
    size_t tilingSize = sizeof(BroadcastGradientArgsTilingData);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes);
    uint8_t* y1 = (uint8_t*)AscendC::GmAlloc(y1Bytes);
    uint8_t* y2 = (uint8_t*)AscendC::GmAlloc(y2Bytes);
    uint8_t* outShape = (uint8_t*)AscendC::GmAlloc(outShapeBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    auto* x2Data = reinterpret_cast<int32_t*>(x2);
    for (int64_t i = 0; i < x2Len; i++) {
        x2Data[i] = static_cast<int32_t>((i % 8) + 1);
    }
    memset(x1, 0, x1Bytes);
    memset(y1, 0, y1Bytes);
    memset(y2, 0, y2Bytes);
    memset(outShape, 0, outShapeBytes);

    auto* td = reinterpret_cast<BroadcastGradientArgsTilingData*>(tiling);
    FillTilingData(td, x1Len, x2Len, maxRank, ubMaxRank);

    uint64_t tilingKey = 1;
    uint32_t blockDim = 1;
    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto KernelFn = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y1, GM_ADDR y2,
                       GM_ADDR outShape, GM_ADDR workspace, GM_ADDR tiling) {
        ::broadcast_gradient_args<int32_t>(x1, x2, y1, y2, outShape, workspace, tiling);
    };
    ICPU_RUN_KF(KernelFn, blockDim, x1, x2, y1, y2, outShape, workspace, tiling);

    auto* outShapeData = reinterpret_cast<uint64_t*>(outShape);
    EXPECT_GT(outShapeData[1], 0);
    EXPECT_GT(outShapeData[10], 0);

    AscendC::GmFree((void*)x1);
    AscendC::GmFree((void*)x2);
    AscendC::GmFree((void*)y1);
    AscendC::GmFree((void*)y2);
    AscendC::GmFree((void*)outShape);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}
