/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "../../../op_kernel/log_softmax_grad.cpp"
#include "../../../op_kernel/log_softmax_grad_tiling_data.h"

using namespace std;

/**
 * @brief CPU reference implementation of LogSoftmaxGrad
 * @param grad Input gradient from upper layer
 * @param x LogSoftmax forward output (log form)
 * @param grad_x Output gradient
 * @param totalElements Total number of elements
 * @param axisSize Size of the reduction axis (last dimension)
 *
 * Algorithm: grad_x = grad - exp(x) * sum(grad, axis=-1)
 * where x is logsoftmax output, so exp(x) is the softmax output
 */
void LogSoftmaxGradCpuRef(
    const float* grad,
    const float* x,
    float* grad_x,
    size_t totalElements,
    size_t axisSize)
{
    size_t outerSize = totalElements / axisSize;

    for (size_t i = 0; i < outerSize; i++) {
        size_t rowOffset = i * axisSize;

        // Step 1: Reduce sum along axis
        float sum_grad = 0.0f;
        for (size_t j = 0; j < axisSize; j++) {
            sum_grad += grad[rowOffset + j];
        }

        // Step 2: Compute final gradient
        // grad_x = grad - exp(x) * sum_grad
        for (size_t j = 0; j < axisSize; j++) {
            float exp_x = std::exp(x[rowOffset + j]);
            grad_x[rowOffset + j] = grad[rowOffset + j] - exp_x * sum_grad;
        }
    }
}

/**
 * @brief Verify NPU result against CPU reference
 * @param npu_result Result from NPU kernel
 * @param cpu_result Result from CPU reference
 * @param size Number of elements
 * @param tolerance Maximum allowed absolute error
 * @return true if all elements are within tolerance
 */
bool VerifyResult(const float* npu_result, const float* cpu_result, size_t size, float tolerance)
{
    bool passed = true;
    size_t errorCount = 0;
    const size_t maxErrorsToPrint = 10;

    for (size_t i = 0; i < size; i++) {
        float diff = fabs(npu_result[i] - cpu_result[i]);
        if (diff > tolerance) {
            if (errorCount < maxErrorsToPrint) {
                cout << "Error at index " << i << ": NPU=" << npu_result[i]
                     << ", CPU=" << cpu_result[i] << ", diff=" << diff << endl;
            }
            errorCount++;
            passed = false;
        }
    }

    if (errorCount > 0) {
        cout << "Total errors: " << errorCount << " / " << size << endl;
    }

    return passed;
}

#ifdef __CCE_KT_TEST__

class TestLogSoftmaxGrad : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}

    /**
     * @brief Run LogSoftmaxGrad kernel test
     * @param totalElements Total number of elements
     * @param axisSize Size of reduction axis
     */
    void RunKernelTest(uint64_t totalElements, uint64_t axisSize, float tolerance = 1e-5f)
    {
        // Allocate GM memory
        uint8_t* grad_gm = (uint8_t*)AscendC::GmAlloc(totalElements * sizeof(float));
        uint8_t* x_gm = (uint8_t*)AscendC::GmAlloc(totalElements * sizeof(float));
        uint8_t* y_gm = (uint8_t*)AscendC::GmAlloc(totalElements * sizeof(float));

        ASSERT_NE(grad_gm, nullptr);
        ASSERT_NE(x_gm, nullptr);
        ASSERT_NE(y_gm, nullptr);

        // Initialize input data
        vector<float> grad_input(totalElements);
        vector<float> x_input(totalElements);
        for (size_t i = 0; i < totalElements; i++) {
            grad_input[i] = (rand() % 100) / 100.0f - 0.5f;  // Random [-0.5, 0.5]
            x_input[i] = -(rand() % 10 + 1) / 2.0f;  // Random negative values (log form)
        }

        // Copy input to GM
        memcpy(grad_gm, grad_input.data(), totalElements * sizeof(float));
        memcpy(x_gm, x_input.data(), totalElements * sizeof(float));
        memset(y_gm, 0, totalElements * sizeof(float));

        // Prepare tiling data
        optiling::LogSoftmaxGradTilingData tilingData;
        tilingData.totalElements = totalElements;
        tilingData.axisSize = axisSize;
        tilingData.tileDataNum = totalElements;  // Process all in one tile for simplicity
        tilingData.bigCoreDataNum = totalElements;
        tilingData.smallCoreDataNum = 0;
        tilingData.bigTileNum = 1;
        tilingData.smallTileNum = 0;
        tilingData.bigTailDataNum = 0;
        tilingData.smallTailDataNum = 0;
        tilingData.bigCoreNum = 1;

        uint8_t* tiling_gm = (uint8_t*)AscendC::GmAlloc(sizeof(tilingData));
        ASSERT_NE(tiling_gm, nullptr);
        memcpy(tiling_gm, &tilingData, sizeof(tilingData));

        // Run kernel
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(log_softmax_grad<0>, 1, grad_gm, x_gm, y_gm, nullptr, tiling_gm);

        // Get result from GM
        vector<float> npu_result(totalElements);
        memcpy(npu_result.data(), y_gm, totalElements * sizeof(float));

        // Compute CPU reference
        vector<float> cpu_result(totalElements);
        LogSoftmaxGradCpuRef(grad_input.data(), x_input.data(), cpu_result.data(),
                             totalElements, axisSize);

        // Verify result
        bool passed = VerifyResult(npu_result.data(), cpu_result.data(), totalElements, tolerance);
        EXPECT_TRUE(passed) << "Test failed for totalElements=" << totalElements
                           << ", axisSize=" << axisSize;

        // Free memory
        AscendC::GmFree(grad_gm);
        AscendC::GmFree(x_gm);
        AscendC::GmFree(y_gm);
        AscendC::GmFree(tiling_gm);
    }
};

/**
 * Test case: Basic shape (2, 4, 8)
 */
TEST_F(TestLogSoftmaxGrad, BasicShape)
{
    uint64_t totalElements = 2 * 4 * 8;  // 64 elements
    uint64_t axisSize = 8;  // Last dimension
    RunKernelTest(totalElements, axisSize);
}

/**
 * Test case: Small shape (4, 16)
 */
TEST_F(TestLogSoftmaxGrad, SmallShape)
{
    uint64_t totalElements = 4 * 16;  // 64 elements
    uint64_t axisSize = 16;
    RunKernelTest(totalElements, axisSize);
}

/**
 * Test case: Medium shape (32, 128)
 */
TEST_F(TestLogSoftmaxGrad, MediumShape)
{
    uint64_t totalElements = 32 * 128;  // 4096 elements
    uint64_t axisSize = 128;
    RunKernelTest(totalElements, axisSize);
}

/**
 * Test case: 1D tensor
 */
TEST_F(TestLogSoftmaxGrad, OneDimensional)
{
    uint64_t totalElements = 256;
    uint64_t axisSize = 256;  // Entire tensor as one axis
    RunKernelTest(totalElements, axisSize);
}

#endif  // __CCE_KT_TEST__
