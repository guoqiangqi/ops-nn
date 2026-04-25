/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <numeric>
#include <random>
#include <algorithm>
#include <cmath>
#include <string>
#include "acl/acl.h"
#include "aclnn_soft_shrink.h"

constexpr uint32_t PRINT_LENGTH = 10;

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

// Golden function: SoftShrink
// if x > lambd: x - lambd; if x < -lambd: x + lambd; else: 0
float SoftShrinkGolden(float val, float lambd)
{
    if (std::isnan(val)) return val;
    if (val > lambd) return val - lambd;
    if (val < -lambd) return val + lambd;
    return 0.0f;
}

static std::vector<float> MakeArange(int64_t n, float start, float step)
{
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++) {
        v[i] = start + i * step;
    }
    return v;
}

static std::vector<float> MakeUniform(int64_t n, float lo, float hi, unsigned seed)
{
    std::vector<float> v(n);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (int64_t i = 0; i < n; i++) {
        v[i] = dist(gen);
    }
    return v;
}

struct TestCase {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> input;
    float lambd;
};

static std::vector<TestCase> BuildTestCases()
{
    std::vector<TestCase> cases;

    // Basic test
    cases.push_back({"basic_2x4", {2, 4},
        MakeArange(8, -2.0f, 0.5f), 0.5f});

    // Default lambd
    cases.push_back({"default_lambd_3x3", {3, 3},
        MakeArange(9, -3.0f, 0.75f), 0.5f});

    // Large lambd
    cases.push_back({"large_lambd_2x8", {2, 8},
        MakeArange(16, -5.0f, 0.625f), 2.0f});

    // Zero lambd (identity)
    cases.push_back({"zero_lambd_4x4", {4, 4},
        MakeArange(16, -4.0f, 0.5f), 0.0f});

    // Negative values
    cases.push_back({"neg_values_3x3", {3, 3},
        MakeArange(9, -10.0f, 2.5f), 0.5f});

    // Values around threshold
    cases.push_back({"around_threshold_1x8", {1, 8},
        {-1.0f, -0.6f, -0.5f, -0.4f, 0.4f, 0.5f, 0.6f, 1.0f}, 0.5f});

    // Random data
    cases.push_back({"random_32x4x4x4", {32, 4, 4, 4},
        MakeUniform(2048, -5.0f, 5.0f, 42), 0.5f});

    // Large random
    cases.push_back({"large_random_64x64", {64, 64},
        MakeUniform(4096, -10.0f, 10.0f, 123), 1.0f});

    // 1D shape
    cases.push_back({"1d_256", {256},
        MakeUniform(256, -3.0f, 3.0f, 7), 0.5f});

    // Small shape
    cases.push_back({"small_1x1", {1, 1},
        {0.0f}, 0.5f});

    // Large values
    cases.push_back({"large_vals_2x2", {2, 2},
        {100.0f, 50.0f, -50.0f, -100.0f}, 0.5f});

    // Very small lambd
    cases.push_back({"tiny_lambd_2x4", {2, 4},
        MakeArange(8, -3.0f, 0.857f), 0.1f});

    // 4D shape
    cases.push_back({"4d_1x3x32x32", {1, 3, 32, 32},
        MakeUniform(3072, -2.0f, 2.0f, 999), 0.5f});

    // Zero input
    cases.push_back({"all_zeros_2x4", {2, 4},
        std::vector<float>(8, 0.0f), 0.5f});

    return cases;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    auto testCases = BuildTestCases();
    int passCount = 0;
    int failCount = 0;

    LOG_PRINT("\n==================== SoftShrink Simulation Test ====================\n");
    LOG_PRINT("Total test cases: %zu\n\n", testCases.size());

    for (size_t caseIdx = 0; caseIdx < testCases.size(); caseIdx++) {
        auto& tc = testCases[caseIdx];
        int64_t totalElements = GetShapeSize(tc.shape);
        LOG_PRINT("[CASE %zu] %s  shape={", caseIdx + 1, tc.name.c_str());
        for (size_t d = 0; d < tc.shape.size(); d++) {
            LOG_PRINT("%s%ld", (d > 0 ? "," : ""), tc.shape[d]);
        }
        LOG_PRINT("}  lambd=%.4f  elements=%ld\n", tc.lambd, totalElements);

        // Prepare input tensor
        aclTensor* inputTensor = nullptr;
        void* inputDeviceAddr = nullptr;
        std::vector<float> inputData = tc.input;
        if ((int64_t)inputData.size() < totalElements) {
            inputData.resize(totalElements, 0.0f);
        }
        ret = CreateAclTensor(inputData, tc.shape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &inputTensor);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  CreateAclTensor input failed\n"); continue);

        // Prepare output tensor
        aclTensor* outputTensor = nullptr;
        void* outputDeviceAddr = nullptr;
        std::vector<float> outputData(totalElements, 0.0f);
        ret = CreateAclTensor(outputData, tc.shape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &outputTensor);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  CreateAclTensor output failed\n"); continue);

        // Call aclnnSoftShrink
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor;
        ret = aclnnSoftShrinkGetWorkspaceSize(inputTensor, static_cast<double>(tc.lambd), outputTensor, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnSoftShrinkGetWorkspaceSize failed. ERROR: %d\n", ret);
            aclDestroyTensor(inputTensor);
            aclDestroyTensor(outputTensor);
            aclrtFree(inputDeviceAddr);
            aclrtFree(outputDeviceAddr);
            continue;
        }

        void* workspaceAddr = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  allocate workspace failed\n"); continue);
        }

        ret = aclnnSoftShrink(workspaceAddr, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnSoftShrink failed. ERROR: %d\n", ret);
            if (workspaceAddr) aclrtFree(workspaceAddr);
            aclDestroyTensor(inputTensor);
            aclDestroyTensor(outputTensor);
            aclrtFree(inputDeviceAddr);
            aclrtFree(outputDeviceAddr);
            continue;
        }

        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  aclrtSynchronizeStream failed. ERROR: %d\n", ret); continue);

        // Copy result back
        std::vector<float> resultData(totalElements, 0.0f);
        ret = aclrtMemcpy(resultData.data(), totalElements * sizeof(float), outputDeviceAddr,
                           totalElements * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  aclrtMemcpy D2H failed\n"); continue);

        // Golden comparison
        float maxAbsErr = 0.0f;
        float maxRelErr = 0.0f;
        double sumSqErr = 0.0;
        int64_t mismatches = 0;
        constexpr float TOLERANCE = 1e-3f;

        for (int64_t i = 0; i < totalElements; i++) {
            float golden = SoftShrinkGolden(inputData[i], tc.lambd);
            float diff = std::fabs(resultData[i] - golden);
            float rel = (std::fabs(golden) > 1e-6f) ? diff / std::fabs(golden) : diff;
            maxAbsErr = std::max(maxAbsErr, diff);
            maxRelErr = std::max(maxRelErr, rel);
            sumSqErr += static_cast<double>(diff) * diff;
            if (diff > TOLERANCE && rel > TOLERANCE) {
                mismatches++;
                if (mismatches <= 3) {
                    LOG_PRINT("    MISMATCH [%ld]: input=%.6f  golden=%.6f  actual=%.6f  abs_err=%.6e\n",
                              i, inputData[i], golden, resultData[i], diff);
                }
            }
        }
        double rmse = std::sqrt(sumSqErr / totalElements);
        const char* status = (mismatches == 0) ? "PASS" : "FAIL";
        LOG_PRINT("  [%s] maxAbsErr=%.6e  maxRelErr=%.6e  rmse=%.6e  mismatches=%ld/%ld\n",
                  status, maxAbsErr, maxRelErr, rmse, mismatches, totalElements);

        if (mismatches == 0) {
            passCount++;
        } else {
            failCount++;
        }

        // Cleanup
        if (workspaceAddr) aclrtFree(workspaceAddr);
        aclDestroyTensor(inputTensor);
        aclDestroyTensor(outputTensor);
        aclrtFree(inputDeviceAddr);
        aclrtFree(outputDeviceAddr);
    }

    LOG_PRINT("\n==================== Summary ====================\n");
    LOG_PRINT("Total: %zu  PASS: %d  FAIL: %d\n", testCases.size(), passCount, failCount);
    LOG_PRINT("=================================================\n");

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (failCount == 0) ? 0 : 1;
}
