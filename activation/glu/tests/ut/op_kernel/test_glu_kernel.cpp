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
 * \file test_glu_kernel.cpp
 * \brief Kernel-side UT for GLU operator using Kernel direct launch
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "kernel_operator.h"

// Include kernel implementation headers
#include "glu_tiling.h"
#include "glu_single_shape.h"
#include "glu_small_shape.h"
#include "glu_big_shape.h"

namespace {

constexpr int32_t BLOCK_SIZE = 16;  // 32 bytes / sizeof(float16) = 16

// Helper function: Sigmoid
template <typename T>
T Sigmoid(T x) {
    return static_cast<T>(1.0 / (1.0 + std::exp(-static_cast<float>(x))));
}

// Helper function: GLU computation (CPU golden)
template <typename T>
void GluCpuGolden(const T* x, T* y, int64_t ny, int64_t splitSize) {
    for (int64_t i = 0; i < ny; ++i) {
        T a = x[i];
        T b = x[i + ny];
        y[i] = a * Sigmoid(b);
    }
}

// Helper function: Compare results
template <typename T>
bool CompareResults(const T* actual, const T* expected, int64_t count, float rtol = 1e-3, float atol = 1e-4) {
    for (int64_t i = 0; i < count; ++i) {
        float diff = std::abs(static_cast<float>(actual[i]) - static_cast<float>(expected[i]));
        float threshold = atol + rtol * std::abs(static_cast<float>(expected[i]));
        if (diff > threshold) {
            std::cerr << "Mismatch at index " << i << ": actual=" << static_cast<float>(actual[i])
                      << ", expected=" << static_cast<float>(expected[i]) << ", diff=" << diff << std::endl;
            return false;
        }
    }
    return true;
}

// Kernel registration using REGIST_KERNEL
extern "C" __global__ __aicore__ void glu_kernel_ut(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace Glu;

    if (workspace == nullptr) {
        return;
    }

    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);

    // Dispatch based on TilingKey
    if (tilingData.tilingKey == 1) {
        GluSingleShape<half> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    } else if (tilingData.tilingKey == 2) {
        GluSmallShape<half> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    } else if (tilingData.tilingKey == 3) {
        GluBigShape<half> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    }
}

class GluKernelTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Initialize ACL
        ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
        ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
        ASSERT_EQ(aclrtCreateStream(&stream_), ACL_SUCCESS);
    }

    void TearDown() override {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
        }
        aclrtResetDevice(0);
        aclFinalize();
    }

    aclrtStream stream_ = nullptr;
};

// Test 1: SingleShape (TilingKey=1) - Basic functionality with float16
TEST_F(GluKernelTest, SingleShape_Float16_BasicShape) {
    constexpr int64_t ny = 128;
    constexpr int64_t splitSize = 128;
    constexpr int64_t totalInputSize = ny * 2;
    constexpr int64_t totalOutputSize = ny;

    // Allocate host memory
    std::vector<aclFloat16> h_x(totalInputSize);
    std::vector<aclFloat16> h_y(totalOutputSize);
    std::vector<aclFloat16> h_y_golden(totalOutputSize);

    // Initialize input data
    for (int64_t i = 0; i < totalInputSize; ++i) {
        h_x[i] = aclFloatToFloat16(static_cast<float>(i % 10) * 0.1f);
    }

    // Compute golden result
    GluCpuGolden(h_x.data(), h_y_golden.data(), ny, splitSize);

    // Allocate device memory
    void *d_x, *d_y, *d_workspace, *d_tiling;
    ASSERT_EQ(aclrtMalloc(&d_x, totalInputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_y, totalOutputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_workspace, 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_tiling, sizeof(GluTilingData), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // Copy input to device
    ASSERT_EQ(aclrtMemcpy(d_x, totalInputSize * sizeof(aclFloat16), h_x.data(),
                          totalInputSize * sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Prepare tiling data
    GluTilingData tilingData;
    tilingData.group = 1;
    tilingData.loopNum = 1;
    tilingData.tailLoopNum = 0;
    tilingData.nLastTailGroup = 0;
    tilingData.lastTailGroup = 0;
    tilingData.splitSize = splitSize;
    tilingData.realCoreNum = 1;
    tilingData.numPerCore = 1;
    tilingData.blockSize = BLOCK_SIZE;
    tilingData.tilingKey = 1;  // SingleShape
    tilingData.ny = ny;

    ASSERT_EQ(aclrtMemcpy(d_tiling, sizeof(GluTilingData), &tilingData,
                          sizeof(GluTilingData), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Launch kernel using <<< >>> syntax
    glu_kernel_ut<<<1, nullptr, stream_>>>(d_x, d_y, d_workspace, d_tiling);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

    // Copy result back
    ASSERT_EQ(aclrtMemcpy(h_y.data(), totalOutputSize * sizeof(aclFloat16), d_y,
                          totalOutputSize * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

    // Verify results
    EXPECT_TRUE(CompareResults(h_y.data(), h_y_golden.data(), totalOutputSize));

    // Cleanup
    aclrtFree(d_x);
    aclrtFree(d_y);
    aclrtFree(d_workspace);
    aclrtFree(d_tiling);
}

// Test 2: SmallShape (TilingKey=2) - Medium shape with float16
TEST_F(GluKernelTest, SmallShape_Float16_MediumShape) {
    constexpr int64_t ny = 512;
    constexpr int64_t splitSize = 256;
    constexpr int64_t group = 2;
    constexpr int64_t totalInputSize = ny * 2;
    constexpr int64_t totalOutputSize = ny;

    // Allocate host memory
    std::vector<aclFloat16> h_x(totalInputSize);
    std::vector<aclFloat16> h_y(totalOutputSize);
    std::vector<aclFloat16> h_y_golden(totalOutputSize);

    // Initialize input data
    for (int64_t i = 0; i < totalInputSize; ++i) {
        h_x[i] = aclFloatToFloat16(static_cast<float>(i % 20) * 0.05f - 0.5f);
    }

    // Compute golden result
    GluCpuGolden(h_x.data(), h_y_golden.data(), ny, splitSize);

    // Allocate device memory
    void *d_x, *d_y, *d_workspace, *d_tiling;
    ASSERT_EQ(aclrtMalloc(&d_x, totalInputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_y, totalOutputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_workspace, 2 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_tiling, sizeof(GluTilingData), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // Copy input to device
    ASSERT_EQ(aclrtMemcpy(d_x, totalInputSize * sizeof(aclFloat16), h_x.data(),
                          totalInputSize * sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Prepare tiling data
    GluTilingData tilingData;
    tilingData.group = group;
    tilingData.loopNum = 1;
    tilingData.tailLoopNum = 0;
    tilingData.nLastTailGroup = 0;
    tilingData.lastTailGroup = 0;
    tilingData.splitSize = splitSize;
    tilingData.realCoreNum = 1;
    tilingData.numPerCore = 1;
    tilingData.blockSize = BLOCK_SIZE;
    tilingData.tilingKey = 2;  // SmallShape
    tilingData.ny = ny;

    ASSERT_EQ(aclrtMemcpy(d_tiling, sizeof(GluTilingData), &tilingData,
                          sizeof(GluTilingData), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Launch kernel
    glu_kernel_ut<<<1, nullptr, stream_>>>(d_x, d_y, d_workspace, d_tiling);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

    // Copy result back
    ASSERT_EQ(aclrtMemcpy(h_y.data(), totalOutputSize * sizeof(aclFloat16), d_y,
                          totalOutputSize * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

    // Verify results
    EXPECT_TRUE(CompareResults(h_y.data(), h_y_golden.data(), totalOutputSize));

    // Cleanup
    aclrtFree(d_x);
    aclrtFree(d_y);
    aclrtFree(d_workspace);
    aclrtFree(d_tiling);
}

// Test 3: BigShape (TilingKey=3) - Large shape with float16
TEST_F(GluKernelTest, BigShape_Float16_LargeShape) {
    constexpr int64_t ny = 2048;
    constexpr int64_t splitSize = 1024;
    constexpr int64_t group = 2;
    constexpr int64_t totalInputSize = ny * 2;
    constexpr int64_t totalOutputSize = ny;

    // Allocate host memory
    std::vector<aclFloat16> h_x(totalInputSize);
    std::vector<aclFloat16> h_y(totalOutputSize);
    std::vector<aclFloat16> h_y_golden(totalOutputSize);

    // Initialize input data
    for (int64_t i = 0; i < totalInputSize; ++i) {
        h_x[i] = aclFloatToFloat16(static_cast<float>(i % 30) * 0.03f);
    }

    // Compute golden result
    GluCpuGolden(h_x.data(), h_y_golden.data(), ny, splitSize);

    // Allocate device memory
    void *d_x, *d_y, *d_workspace, *d_tiling;
    ASSERT_EQ(aclrtMalloc(&d_x, totalInputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_y, totalOutputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_workspace, 4 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_tiling, sizeof(GluTilingData), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // Copy input to device
    ASSERT_EQ(aclrtMemcpy(d_x, totalInputSize * sizeof(aclFloat16), h_x.data(),
                          totalInputSize * sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Prepare tiling data
    GluTilingData tilingData;
    tilingData.group = group;
    tilingData.loopNum = 2;
    tilingData.tailLoopNum = 0;
    tilingData.nLastTailGroup = 0;
    tilingData.lastTailGroup = 0;
    tilingData.splitSize = splitSize;
    tilingData.realCoreNum = 2;
    tilingData.numPerCore = 1;
    tilingData.blockSize = BLOCK_SIZE;
    tilingData.tilingKey = 3;  // BigShape
    tilingData.ny = ny;

    ASSERT_EQ(aclrtMemcpy(d_tiling, sizeof(GluTilingData), &tilingData,
                          sizeof(GluTilingData), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Launch kernel
    glu_kernel_ut<<<2, nullptr, stream_>>>(d_x, d_y, d_workspace, d_tiling);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

    // Copy result back
    ASSERT_EQ(aclrtMemcpy(h_y.data(), totalOutputSize * sizeof(aclFloat16), d_y,
                          totalOutputSize * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

    // Verify results
    EXPECT_TRUE(CompareResults(h_y.data(), h_y_golden.data(), totalOutputSize));

    // Cleanup
    aclrtFree(d_x);
    aclrtFree(d_y);
    aclrtFree(d_workspace);
    aclrtFree(d_tiling);
}

// Test 4: Boundary test - Small shape (edge case)
TEST_F(GluKernelTest, Boundary_SmallShape_EdgeCase) {
    constexpr int64_t ny = 32;
    constexpr int64_t splitSize = 32;
    constexpr int64_t totalInputSize = ny * 2;
    constexpr int64_t totalOutputSize = ny;

    // Allocate host memory
    std::vector<aclFloat16> h_x(totalInputSize);
    std::vector<aclFloat16> h_y(totalOutputSize);
    std::vector<aclFloat16> h_y_golden(totalOutputSize);

    // Initialize input data with edge values
    for (int64_t i = 0; i < totalInputSize; ++i) {
        h_x[i] = aclFloatToFloat16((i % 2 == 0) ? 0.0f : 1.0f);
    }

    // Compute golden result
    GluCpuGolden(h_x.data(), h_y_golden.data(), ny, splitSize);

    // Allocate device memory
    void *d_x, *d_y, *d_workspace, *d_tiling;
    ASSERT_EQ(aclrtMalloc(&d_x, totalInputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_y, totalOutputSize * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_workspace, 512 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMalloc(&d_tiling, sizeof(GluTilingData), ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);

    // Copy input to device
    ASSERT_EQ(aclrtMemcpy(d_x, totalInputSize * sizeof(aclFloat16), h_x.data(),
                          totalInputSize * sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Prepare tiling data
    GluTilingData tilingData;
    tilingData.group = 1;
    tilingData.loopNum = 1;
    tilingData.tailLoopNum = 0;
    tilingData.nLastTailGroup = 0;
    tilingData.lastTailGroup = 0;
    tilingData.splitSize = splitSize;
    tilingData.realCoreNum = 1;
    tilingData.numPerCore = 1;
    tilingData.blockSize = BLOCK_SIZE;
    tilingData.tilingKey = 1;  // SingleShape
    tilingData.ny = ny;

    ASSERT_EQ(aclrtMemcpy(d_tiling, sizeof(GluTilingData), &tilingData,
                          sizeof(GluTilingData), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

    // Launch kernel
    glu_kernel_ut<<<1, nullptr, stream_>>>(d_x, d_y, d_workspace, d_tiling);
    ASSERT_EQ(aclrtSynchronizeStream(stream_), ACL_SUCCESS);

    // Copy result back
    ASSERT_EQ(aclrtMemcpy(h_y.data(), totalOutputSize * sizeof(aclFloat16), d_y,
                          totalOutputSize * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

    // Verify results
    EXPECT_TRUE(CompareResults(h_y.data(), h_y_golden.data(), totalOutputSize));

    // Cleanup
    aclrtFree(d_x);
    aclrtFree(d_y);
    aclrtFree(d_workspace);
    aclrtFree(d_tiling);
}

}  // namespace

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
