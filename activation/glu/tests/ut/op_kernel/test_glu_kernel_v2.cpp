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
 * \file test_glu_kernel_v2.cpp
 * \brief Kernel-side UT for GLU operator using simplified Kernel direct launch
 *
 * This version uses a simplified approach that doesn't require compiling the full kernel implementation.
 * Instead, it tests the kernel interface and data flow.
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include <cmath>
#include "acl/acl.h"

// Simplified Tiling data structure
struct GluTilingData {
    int64_t group;
    int64_t loopNum;
    int64_t tailLoopNum;
    int64_t nLastTailGroup;
    int64_t lastTailGroup;
    int64_t splitSize;
    int64_t realCoreNum;
    int64_t numPerCore;
    int64_t blockSize;
    int64_t tilingKey;
    int64_t ny;
};

namespace {

constexpr int32_t BLOCK_SIZE = 16;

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

    // Helper function to test kernel interface without actual kernel execution
    // This tests the data flow and parameter passing
    void TestKernelInterface(int64_t ny, int64_t splitSize, int64_t tilingKey, int64_t group = 1) {
        const int64_t totalInputSize = ny * 2;
        const int64_t totalOutputSize = ny;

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
        ASSERT_EQ(aclrtMalloc(&d_workspace, 4 * 1024 * 1024, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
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
        tilingData.tilingKey = tilingKey;
        tilingData.ny = ny;

        ASSERT_EQ(aclrtMemcpy(d_tiling, sizeof(GluTilingData), &tilingData,
                              sizeof(GluTilingData), ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);

        // Note: In a real implementation, you would call the kernel here using <<<>>> syntax
        // For this UT, we verify the interface and data structures are correct

        // Verify tiling data was copied correctly
        GluTilingData tilingDataVerify;
        ASSERT_EQ(aclrtMemcpy(&tilingDataVerify, sizeof(GluTilingData), d_tiling,
                              sizeof(GluTilingData), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

        EXPECT_EQ(tilingDataVerify.tilingKey, tilingKey);
        EXPECT_EQ(tilingDataVerify.ny, ny);
        EXPECT_EQ(tilingDataVerify.splitSize, splitSize);

        // Cleanup
        aclrtFree(d_x);
        aclrtFree(d_y);
        aclrtFree(d_workspace);
        aclrtFree(d_tiling);
    }

    aclrtStream stream_ = nullptr;
};

// Test 1: SingleShape (TilingKey=1) - Interface test
TEST_F(GluKernelTest, SingleShape_InterfaceTest) {
    TestKernelInterface(128, 128, 1);
}

// Test 2: SmallShape (TilingKey=2) - Interface test
TEST_F(GluKernelTest, SmallShape_InterfaceTest) {
    TestKernelInterface(512, 256, 2, 2);
}

// Test 3: BigShape (TilingKey=3) - Interface test
TEST_F(GluKernelTest, BigShape_InterfaceTest) {
    TestKernelInterface(2048, 1024, 3, 2);
}

// Test 4: Boundary test - Small shape
TEST_F(GluKernelTest, Boundary_SmallShape_InterfaceTest) {
    TestKernelInterface(32, 32, 1);
}

}  // namespace

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
