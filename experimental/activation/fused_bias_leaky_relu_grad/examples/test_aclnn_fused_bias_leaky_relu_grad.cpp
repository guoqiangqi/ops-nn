/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * @file test_aclnn_fused_bias_leaky_relu_grad.cpp
 * @brief ACLNN invocation example for FusedBiasLeakyReluGrad operator
 *
 * Demonstrates the two-phase aclnn calling pattern:
 *   1. aclnnFusedBiasLeakyReluGradGetWorkspaceSize
 *   2. aclnnFusedBiasLeakyReluGrad
 *
 * Computes: x_grad = scale * y_grad * (features > 0 ? 1 : negative_slope)
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "aclnn/aclnn_base.h"
#include "aclnn/acl_meta.h"
#include "acl/acl_rt.h"
#include "aclnn_fused_bias_leaky_relu_grad.h"

#define CHECK_ACL(expr)                                                                                 \
    do {                                                                                                \
        auto __ret = (expr);                                                                            \
        int32_t __code = static_cast<int32_t>(__ret);                                                   \
        if (__code != 0) {                                                                              \
            fprintf(stderr, "[ERROR] %s failed at %s:%d, ret=%d\n", #expr, __FILE__, __LINE__, __code); \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)

static float referenceCompute(float yGrad, float features, float negativeSlope, float scale)
{
    float mult = (features > 0.0f) ? 1.0f : negativeSlope;
    return scale * yGrad * mult;
}

int32_t main(int32_t argc, char** argv)
{
    (void)argc;
    (void)argv;
    printf("=== FusedBiasLeakyReluGrad aclnn invocation example ===\n");

    const int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    CHECK_ACL(aclnnInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2D shape exercises both branches (positive features in first half,
    // negative in second half).
    const std::vector<int64_t> shape = {4, 256};
    const int64_t elementCount = shape[0] * shape[1];
    const size_t bufferSize = elementCount * sizeof(float);

    const double negativeSlope = 0.2;
    const double scale = 1.4142135623730951;  // sqrt(2)

    void* yGradDeviceMem = nullptr;
    void* featuresDeviceMem = nullptr;
    void* xGradDeviceMem = nullptr;
    CHECK_ACL(aclrtMalloc(&yGradDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&featuresDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&xGradDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));

    aclTensor* yGradTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
                                              ACL_FORMAT_ND, shape.data(), shape.size(), yGradDeviceMem);
    aclTensor* featuresTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
                                                 ACL_FORMAT_ND, shape.data(), shape.size(), featuresDeviceMem);
    aclTensor* xGradTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
                                              ACL_FORMAT_ND, shape.data(), shape.size(), xGradDeviceMem);

    std::vector<float> yGradHostData(elementCount);
    std::vector<float> featuresHostData(elementCount);
    std::vector<float> goldenData(elementCount);
    for (int64_t i = 0; i < elementCount; i++) {
        yGradHostData[i] = 0.5f + 0.001f * static_cast<float>(i);
        // First half positive, second half negative -> exercises both branches.
        featuresHostData[i] =
            (i < elementCount / 2)
                ? (0.1f + 0.01f * static_cast<float>(i))
                : (-0.1f - 0.01f * static_cast<float>(i - elementCount / 2));
        goldenData[i] = referenceCompute(yGradHostData[i], featuresHostData[i],
                                          static_cast<float>(negativeSlope),
                                          static_cast<float>(scale));
    }

    CHECK_ACL(aclrtMemcpy(yGradDeviceMem, bufferSize, yGradHostData.data(), bufferSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(featuresDeviceMem, bufferSize, featuresHostData.data(), bufferSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACL(aclnnFusedBiasLeakyReluGradGetWorkspaceSize(
        yGradTensor, featuresTensor, negativeSlope, scale, xGradTensor,
        &workspaceSize, &executor));

    void* workspaceDeviceMem = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspaceDeviceMem, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    CHECK_ACL(aclnnFusedBiasLeakyReluGrad(workspaceDeviceMem, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<float> xGradHostData(elementCount);
    CHECK_ACL(aclrtMemcpy(xGradHostData.data(), bufferSize, xGradDeviceMem, bufferSize,
                          ACL_MEMCPY_DEVICE_TO_HOST));

    printf("Sample preview (first 5 from each half):\n");
    for (int64_t i = 0; i < 5; i++) {
        printf("  pos[%ld]: y=%.4f f=%.4f -> got=%.4f golden=%.4f\n",
               (long)i, yGradHostData[i], featuresHostData[i],
               xGradHostData[i], goldenData[i]);
    }
    for (int64_t k = 0; k < 5; k++) {
        int64_t i = elementCount / 2 + k;
        printf("  neg[%ld]: y=%.4f f=%.4f -> got=%.4f golden=%.4f\n",
               (long)i, yGradHostData[i], featuresHostData[i],
               xGradHostData[i], goldenData[i]);
    }

    const float rtol = 1e-5f;
    const float atol = 1e-5f;
    int64_t mismatchCount = 0;
    float maxAbsErr = 0.0f;
    for (int64_t i = 0; i < elementCount; i++) {
        float diff = std::fabs(xGradHostData[i] - goldenData[i]);
        if (diff > maxAbsErr) {
            maxAbsErr = diff;
        }
        float threshold = atol + rtol * std::fabs(goldenData[i]);
        if (diff > threshold) {
            if (mismatchCount < 5) {
                printf("[MISMATCH] index=%ld got=%.6f golden=%.6f diff=%.6e\n",
                       (long)i, xGradHostData[i], goldenData[i], diff);
            }
            mismatchCount++;
        }
    }
    printf("\nmax_abs_err = %.6e, mismatches = %ld / %ld\n",
           maxAbsErr, (long)mismatchCount, (long)elementCount);
    printf("test %s\n", (mismatchCount == 0) ? "pass" : "failed");

    aclDestroyTensor(yGradTensor);
    aclDestroyTensor(featuresTensor);
    aclDestroyTensor(xGradTensor);
    CHECK_ACL(aclrtFree(yGradDeviceMem));
    CHECK_ACL(aclrtFree(featuresDeviceMem));
    CHECK_ACL(aclrtFree(xGradDeviceMem));
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtFree(workspaceDeviceMem));
    }
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclnnFinalize());

    return (mismatchCount == 0) ? 0 : 1;
}
