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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl_rt.h"
#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_wts_arq.h"

#define CHECK_ACL(expr)                                                                                 \
    do {                                                                                                \
        auto __ret = (expr);                                                                            \
        int32_t __code = static_cast<int32_t>(__ret);                                                   \
        if (__code != 0) {                                                                              \
            fprintf(stderr, "[ERROR] %s failed at %s:%d, ret=%d\n", #expr, __FILE__, __LINE__, __code); \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)

static float WtsARQReference(float w, float wMin, float wMax)
{
    constexpr float qmaxLow = 128.0f;
    constexpr float qmaxHigh = 127.0f;
    constexpr float eps = 1.1920929e-07f;
    wMin = std::min(wMin, 0.0f);
    wMax = std::max(wMax, 0.0f);
    float scale = std::max(std::fabs(wMin) / qmaxLow, wMax / qmaxHigh);
    scale = std::max(scale, eps);
    float y = std::nearbyint(w * (1.0f / scale));
    y = std::min(std::max(y, -qmaxLow), qmaxHigh);
    return y * scale;
}

int32_t main(int32_t argc, char** argv)
{
    (void)argc;
    (void)argv;
    printf("=== WtsARQ aclnn invocation example ===\n");

    const int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    CHECK_ACL(aclnnInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    CHECK_ACL(aclrtCreateStream(&stream));

    const std::vector<int64_t> shape = {4, 256};
    const int64_t elementCount = shape[0] * shape[1];
    const size_t bufferSize = static_cast<size_t>(elementCount) * sizeof(float);

    std::vector<float> wHostData(elementCount);
    for (int64_t i = 0; i < elementCount; ++i) {
        wHostData[i] = -1.0f + 2.0f * static_cast<float>(i) / static_cast<float>(elementCount - 1);
    }
    const float wMinValue = *std::min_element(wHostData.begin(), wHostData.end());
    const float wMaxValue = *std::max_element(wHostData.begin(), wHostData.end());
    std::vector<float> wMinHostData(elementCount, wMinValue);
    std::vector<float> wMaxHostData(elementCount, wMaxValue);
    std::vector<float> goldenData(elementCount);
    for (int64_t i = 0; i < elementCount; ++i) {
        goldenData[i] = WtsARQReference(wHostData[i], wMinHostData[i], wMaxHostData[i]);
    }

    void* wDeviceMem = nullptr;
    void* wMinDeviceMem = nullptr;
    void* wMaxDeviceMem = nullptr;
    void* yDeviceMem = nullptr;
    CHECK_ACL(aclrtMalloc(&wDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&wMinDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&wMaxDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));

    aclTensor* wTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
        ACL_FORMAT_ND, shape.data(), shape.size(), wDeviceMem);
    aclTensor* wMinTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
        ACL_FORMAT_ND, shape.data(), shape.size(), wMinDeviceMem);
    aclTensor* wMaxTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
        ACL_FORMAT_ND, shape.data(), shape.size(), wMaxDeviceMem);
    aclTensor* yTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, nullptr, 0,
        ACL_FORMAT_ND, shape.data(), shape.size(), yDeviceMem);

    CHECK_ACL(aclrtMemcpy(wDeviceMem, bufferSize, wHostData.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(wMinDeviceMem, bufferSize, wMinHostData.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(wMaxDeviceMem, bufferSize, wMaxHostData.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const int64_t numBits = 8;
    const bool offsetFlag = false;
    CHECK_ACL(aclnnWtsARQGetWorkspaceSize(wTensor, wMinTensor, wMaxTensor, numBits, offsetFlag,
        yTensor, &workspaceSize, &executor));

    void* workspaceDeviceMem = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspaceDeviceMem, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    CHECK_ACL(aclnnWtsARQ(workspaceDeviceMem, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<float> yHostData(elementCount);
    CHECK_ACL(aclrtMemcpy(yHostData.data(), bufferSize, yDeviceMem, bufferSize, ACL_MEMCPY_DEVICE_TO_HOST));

    const float atol = 1e-5f;
    const float rtol = 1e-5f;
    bool pass = true;
    float maxDiff = 0.0f;
    for (int64_t i = 0; i < elementCount; ++i) {
        const float diff = std::fabs(yHostData[i] - goldenData[i]);
        maxDiff = std::max(maxDiff, diff);
        const float threshold = atol + rtol * std::fabs(goldenData[i]);
        if (diff > threshold) {
            printf("[MISMATCH] index=%ld, y=%.9f, golden=%.9f, diff=%.6e\n",
                static_cast<long>(i), yHostData[i], goldenData[i], diff);
            pass = false;
            break;
        }
    }
    printf("max_abs_diff=%.6e\n", maxDiff);
    printf("test %s\n", pass ? "pass" : "failed");

    aclDestroyTensor(wTensor);
    aclDestroyTensor(wMinTensor);
    aclDestroyTensor(wMaxTensor);
    aclDestroyTensor(yTensor);
    CHECK_ACL(aclrtFree(wDeviceMem));
    CHECK_ACL(aclrtFree(wMinDeviceMem));
    CHECK_ACL(aclrtFree(wMaxDeviceMem));
    CHECK_ACL(aclrtFree(yDeviceMem));
    if (workspaceDeviceMem != nullptr) {
        CHECK_ACL(aclrtFree(workspaceDeviceMem));
    }
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclnnFinalize());
    return pass ? 0 : 1;
}
