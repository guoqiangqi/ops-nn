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

#include "../../../op_kernel/softmax_grad.cpp"
#include "../../../op_kernel/softmax_grad_tiling_data.h"

using namespace std;

/**
 * @brief CPU reference implementation of SoftmaxGrad
 * @param grad_softmax Input gradient from upper layer
 * @param softmax Forward softmax output
 * @param grad_x Output gradient
 * @param totalElements Total number of elements
 * @param axisSize Size of the reduction axis (last dimension)
 *
 * Algorithm: grad_x = grad_softmax * softmax - sum(grad_softmax * softmax, axis=-1) * softmax
 */
void SoftmaxGradCpuRef(
    const float* grad_softmax,
    const float* softmax,
    float* grad_x,
    size_t totalElements,
    size_t axisSize)
{
    size_t outerSize = totalElements / axisSize;

    for (size_t i = 0; i < outerSize; i++) {
        size_t rowOffset = i * axisSize;

        // Step 1: Compute element-wise product
        vector<float> mul(axisSize);
        for (size_t j = 0; j < axisSize; j++) {
            mul[j] = grad_softmax[rowOffset + j] * softmax[rowOffset + j];
        }

        // Step 2: Reduce sum along axis
        float sum = 0.0f;
        for (size_t j = 0; j < axisSize; j++) {
            sum += mul[j];
        }

        // Step 3 & 4 & 5: Compute final gradient
        // grad_x = grad_softmax * softmax - sum * softmax
        for (size_t j = 0; j < axisSize; j++) {
            grad_x[rowOffset + j] = mul[j] - sum * softmax[rowOffset + j];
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

/**
 * @brief Initialize test data with simple pattern for debugging
 */
void InitTestData(float* grad_softmax, float* softmax, size_t totalElements, size_t axisSize)
{
    size_t outerSize = totalElements / axisSize;

    for (size_t i = 0; i < outerSize; i++) {
        float rowSum = 0.0f;

        // Initialize softmax values (should sum to 1.0 per row)
        for (size_t j = 0; j < axisSize; j++) {
            softmax[i * axisSize + j] = 1.0f / static_cast<float>(axisSize);
            rowSum += softmax[i * axisSize + j];
        }

        // Normalize to ensure sum = 1.0 (softmax property)
        for (size_t j = 0; j < axisSize; j++) {
            softmax[i * axisSize + j] /= rowSum;
        }

        // Initialize grad_softmax with simple pattern
        for (size_t j = 0; j < axisSize; j++) {
            grad_softmax[i * axisSize + j] = static_cast<float>(j % 3) + 1.0f;
        }
    }
}

//==============================================================================
// Test Cases
//==============================================================================

class SoftmaxGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SoftmaxGradTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "SoftmaxGradTest TearDown" << endl;
    }
};

/**
 * @brief Basic test case: float32, shape [4, 8], axis=-1
 */
TEST_F(SoftmaxGradTest, Float32_Basic_4x8)
{
    // Test configuration
    const size_t outerSize = 4;
    const size_t axisSize = 8;
    const size_t totalElements = outerSize * axisSize;  // 32 elements
    const uint32_t blockDim = 1;  // Single core for simplicity
    const float tolerance = 1e-4f;  // float32 precision

    // Allocate GM memory
    size_t dataByteSize = totalElements * sizeof(float);
    size_t tilingByteSize = sizeof(SoftmaxGradTilingData);

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);  // 1MB workspace
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingByteSize);

    ASSERT_NE(softmax, nullptr);
    ASSERT_NE(grad_softmax, nullptr);
    ASSERT_NE(grad_x, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    // Initialize input data
    float* softmax_host = new float[totalElements];
    float* grad_softmax_host = new float[totalElements];
    float* grad_x_npu = new float[totalElements];
    float* grad_x_cpu = new float[totalElements];

    InitTestData(grad_softmax_host, softmax_host, totalElements, axisSize);

    // Copy input data to GM
    memcpy(softmax, softmax_host, dataByteSize);
    memcpy(grad_softmax, grad_softmax_host, dataByteSize);

    // Setup tiling data
    SoftmaxGradTilingData* tilingData = reinterpret_cast<SoftmaxGradTilingData*>(tiling);
    tilingData->totalElements = totalElements;
    tilingData->tileDataNum = 4096;  // Large enough to process all in one tile
    tilingData->smallCoreDataNum = totalElements;
    tilingData->bigCoreDataNum = totalElements;

    // Calculate tiling parameters correctly
    if (totalElements <= 4096) {
        // All data fits in one tile, use tail processing
        tilingData->smallTileNum = 0;
        tilingData->bigTileNum = 0;
        tilingData->smallTailDataNum = totalElements;
        tilingData->bigTailDataNum = totalElements;
    } else {
        // Need multiple tiles
        tilingData->smallTileNum = totalElements / 4096;
        tilingData->bigTileNum = totalElements / 4096;
        tilingData->smallTailDataNum = totalElements % 4096;
        tilingData->bigTailDataNum = totalElements % 4096;
    }

    tilingData->tailBlockNum = 0;
    tilingData->axis = -1;
    tilingData->axisSize = axisSize;

    // Calculate Sum API temporary buffer size (32-byte aligned)
    uint64_t sumTmpSize = (axisSize * sizeof(float) + 31) / 32 * 32;
    tilingData->sumTmpBufferSize = sumTmpSize;

    // Define kernel wrapper
    auto KernelSoftmaxGrad = [](GM_ADDR softmax, GM_ADDR grad_softmax, GM_ADDR grad_x,
                                 GM_ADDR workspace, GM_ADDR tiling) {
        ::softmax_grad<0>(softmax, grad_softmax, grad_x, workspace, tiling);
    };

    // Run kernel on NPU
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelSoftmaxGrad, blockDim, softmax, grad_softmax, grad_x,
                workspace, (uint8_t*)tilingData);

    // Copy result from GM
    memcpy(grad_x_npu, grad_x, dataByteSize);

    // Compute CPU reference
    SoftmaxGradCpuRef(grad_softmax_host, softmax_host, grad_x_cpu, totalElements, axisSize);

    // Verify result
    bool passed = VerifyResult(grad_x_npu, grad_x_cpu, totalElements, tolerance);
    EXPECT_TRUE(passed) << "NPU result does not match CPU reference within tolerance " << tolerance;

    // Print sample results for debugging
    cout << "Sample results (first row):" << endl;
    cout << "softmax:      ";
    for (size_t i = 0; i < axisSize; i++) {
        cout << softmax_host[i] << " ";
    }
    cout << endl;

    cout << "grad_softmax: ";
    for (size_t i = 0; i < axisSize; i++) {
        cout << grad_softmax_host[i] << " ";
    }
    cout << endl;

    cout << "grad_x (CPU): ";
    for (size_t i = 0; i < axisSize; i++) {
        cout << grad_x_cpu[i] << " ";
    }
    cout << endl;

    cout << "grad_x (NPU): ";
    for (size_t i = 0; i < axisSize; i++) {
        cout << grad_x_npu[i] << " ";
    }
    cout << endl;

    // Cleanup
    delete[] softmax_host;
    delete[] grad_softmax_host;
    delete[] grad_x_npu;
    delete[] grad_x_cpu;

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

/**
 * @brief Test case: float32, larger shape [64, 64], axis=-1
 */
TEST_F(SoftmaxGradTest, Float32_Medium_64x64)
{
    const size_t outerSize = 64;
    const size_t axisSize = 64;
    const size_t totalElements = outerSize * axisSize;  // 4096 elements
    const uint32_t blockDim = 1;
    const float tolerance = 1e-4f;

    size_t dataByteSize = totalElements * sizeof(float);
    size_t tilingByteSize = sizeof(SoftmaxGradTilingData);

    uint8_t* softmax = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* grad_softmax = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* grad_x = (uint8_t*)AscendC::GmAlloc(dataByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingByteSize);

    float* softmax_host = new float[totalElements];
    float* grad_softmax_host = new float[totalElements];
    float* grad_x_npu = new float[totalElements];
    float* grad_x_cpu = new float[totalElements];

    InitTestData(grad_softmax_host, softmax_host, totalElements, axisSize);

    memcpy(softmax, softmax_host, dataByteSize);
    memcpy(grad_softmax, grad_softmax_host, dataByteSize);

    SoftmaxGradTilingData* tilingData = reinterpret_cast<SoftmaxGradTilingData*>(tiling);
    tilingData->totalElements = totalElements;
    tilingData->tileDataNum = 4096;
    tilingData->smallCoreDataNum = totalElements;
    tilingData->bigCoreDataNum = totalElements;

    // Calculate tiling parameters correctly
    if (totalElements <= 4096) {
        // All data fits in one tile, use tail processing
        tilingData->smallTileNum = 0;
        tilingData->bigTileNum = 0;
        tilingData->smallTailDataNum = totalElements;
        tilingData->bigTailDataNum = totalElements;
    } else {
        // Need multiple tiles
        tilingData->smallTileNum = totalElements / 4096;
        tilingData->bigTileNum = totalElements / 4096;
        tilingData->smallTailDataNum = totalElements % 4096;
        tilingData->bigTailDataNum = totalElements % 4096;
    }

    tilingData->tailBlockNum = 0;
    tilingData->axis = -1;
    tilingData->axisSize = axisSize;

    // Calculate Sum API temporary buffer size (32-byte aligned)
    uint64_t sumTmpSize = (axisSize * sizeof(float) + 31) / 32 * 32;
    tilingData->sumTmpBufferSize = sumTmpSize;

    auto KernelSoftmaxGrad = [](GM_ADDR softmax, GM_ADDR grad_softmax, GM_ADDR grad_x,
                                 GM_ADDR workspace, GM_ADDR tiling) {
        ::softmax_grad<0>(softmax, grad_softmax, grad_x, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelSoftmaxGrad, blockDim, softmax, grad_softmax, grad_x,
                workspace, (uint8_t*)tilingData);

    memcpy(grad_x_npu, grad_x, dataByteSize);

    SoftmaxGradCpuRef(grad_softmax_host, softmax_host, grad_x_cpu, totalElements, axisSize);

    bool passed = VerifyResult(grad_x_npu, grad_x_cpu, totalElements, tolerance);
    EXPECT_TRUE(passed) << "NPU result does not match CPU reference for 64x64 shape";

    delete[] softmax_host;
    delete[] grad_softmax_host;
    delete[] grad_x_npu;
    delete[] grad_x_cpu;

    AscendC::GmFree(softmax);
    AscendC::GmFree(grad_softmax);
    AscendC::GmFree(grad_x);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
