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
#include <cmath>
#include <limits>
#include "acl/acl.h"
#include "aclnn_scatter_add.h"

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

class ScatterAddTest {
public:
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

    int Destroy(int32_t deviceId, aclrtStream stream)
    {
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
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
            shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(),
            shape.size(), *deviceAddr);
        return 0;
    }

    template <typename T>
    int PrintResult(const std::vector<int64_t>& shape, void* deviceAddr, const std::string& dtypeName)
    {
        auto size = GetShapeSize(shape);
        std::vector<T> resultData(size, 0);
        auto ret = aclrtMemcpy(
            resultData.data(), resultData.size() * sizeof(resultData[0]), deviceAddr, size * sizeof(resultData[0]),
            ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(
            ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

        LOG_PRINT("[%s] Result (first %ld elements):\n", dtypeName.c_str(), std::min(size, (int64_t)20));
        for (int64_t i = 0; i < std::min(size, (int64_t)20); i++) {
            if constexpr (std::is_integral<T>::value) {
                LOG_PRINT("  [%ld] = %d\n", i, static_cast<int>(resultData[i]));
            } else {
                LOG_PRINT("  [%ld] = %.6f\n", i, static_cast<float>(resultData[i]));
            }
        }
        return 0;
    }

    void FreeTensor(aclTensor* tensor, void* deviceAddr)
    {
        if (tensor != nullptr) {
            aclDestroyTensor(tensor);
        }
        if (deviceAddr != nullptr) {
            aclrtFree(deviceAddr);
        }
    }

    template <typename T>
    bool VerifyResult(const std::vector<T>& expected, const std::vector<T>& actual, float tolerance = 1e-5)
    {
        if (expected.size() != actual.size()) {
            LOG_PRINT("Size mismatch: expected %zu, got %zu\n", expected.size(), actual.size());
            return false;
        }
        for (size_t i = 0; i < expected.size(); i++) {
            if constexpr (std::is_floating_point<T>::value) {
                if (std::abs(static_cast<float>(expected[i]) - static_cast<float>(actual[i])) > tolerance) {
                    LOG_PRINT(
                        "Mismatch at [%zu]: expected %.6f, got %.6f\n", i, static_cast<float>(expected[i]),
                        static_cast<float>(actual[i]));
                    return false;
                }
            } else {
                if (expected[i] != actual[i]) {
                    LOG_PRINT(
                        "Mismatch at [%zu]: expected %d, got %d\n", i, static_cast<int>(expected[i]),
                        static_cast<int>(actual[i]));
                    return false;
                }
            }
        }
        return true;
    }
};

int TestFloat32Basic(ScatterAddTest& test, aclrtStream stream)
{
    LOG_PRINT("\n========== Test Float32 Basic ==========\n");

    const int64_t varSize = 10;
    const int64_t indicesSize = 5;

    aclTensor* varTensor = nullptr;
    void* varDeviceAddr = nullptr;
    std::vector<int64_t> varShape = {varSize};
    std::vector<float> varHostData(varSize, 1.0f);
    auto ret = test.CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &varTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indicesTensor = nullptr;
    void* indicesDeviceAddr = nullptr;
    std::vector<int64_t> indicesShape = {indicesSize};
    std::vector<int32_t> indicesHostData = {0, 2, 4, 6, 8};
    ret =
        test.CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT32, &indicesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* updatesTensor = nullptr;
    void* updatesDeviceAddr = nullptr;
    std::vector<int64_t> updatesShape = {indicesSize};
    std::vector<float> updatesHostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    ret =
        test.CreateAclTensor(updatesHostData, updatesShape, &updatesDeviceAddr, aclDataType::ACL_FLOAT, &updatesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* varOutTensor = nullptr;
    void* varOutDeviceAddr = nullptr;
    std::vector<float> varOutHostData(varSize, 0.0f);
    ret = test.CreateAclTensor(varOutHostData, varShape, &varOutDeviceAddr, aclDataType::ACL_FLOAT, &varOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnScatterAddGetWorkspaceSize(
        varTensor, indicesTensor, updatesTensor, varOutTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAddGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnScatterAdd(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAdd failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<float> expected = {2.0f, 1.0f, 3.0f, 1.0f, 5.0f, 1.0f, 7.0f, 1.0f, 9.0f, 1.0f};
    std::vector<float> actual(varSize);
    aclrtMemcpy(
        actual.data(), actual.size() * sizeof(float), varOutDeviceAddr, varSize * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);

    bool passed = test.VerifyResult(expected, actual);
    LOG_PRINT("Test %s\n", passed ? "PASSED" : "FAILED");

    if (workspaceSize > 0)
        aclrtFree(workspaceAddr);
    test.FreeTensor(varTensor, varDeviceAddr);
    test.FreeTensor(indicesTensor, indicesDeviceAddr);
    test.FreeTensor(updatesTensor, updatesDeviceAddr);
    test.FreeTensor(varOutTensor, varOutDeviceAddr);

    return passed ? 0 : 1;
}

int TestInt32Basic(ScatterAddTest& test, aclrtStream stream)
{
    LOG_PRINT("\n========== Test Int32 Basic ==========\n");

    const int64_t varSize = 10;
    const int64_t indicesSize = 5;

    aclTensor* varTensor = nullptr;
    void* varDeviceAddr = nullptr;
    std::vector<int64_t> varShape = {varSize};
    std::vector<int32_t> varHostData(varSize, 10);
    auto ret = test.CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_INT32, &varTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indicesTensor = nullptr;
    void* indicesDeviceAddr = nullptr;
    std::vector<int64_t> indicesShape = {indicesSize};
    std::vector<int32_t> indicesHostData = {1, 3, 5, 7, 9};
    ret =
        test.CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT32, &indicesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* updatesTensor = nullptr;
    void* updatesDeviceAddr = nullptr;
    std::vector<int64_t> updatesShape = {indicesSize};
    std::vector<int32_t> updatesHostData = {100, 200, 300, 400, 500};
    ret =
        test.CreateAclTensor(updatesHostData, updatesShape, &updatesDeviceAddr, aclDataType::ACL_INT32, &updatesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* varOutTensor = nullptr;
    void* varOutDeviceAddr = nullptr;
    std::vector<int32_t> varOutHostData(varSize, 0);
    ret = test.CreateAclTensor(varOutHostData, varShape, &varOutDeviceAddr, aclDataType::ACL_INT32, &varOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnScatterAddGetWorkspaceSize(
        varTensor, indicesTensor, updatesTensor, varOutTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAddGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnScatterAdd(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAdd failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<int32_t> expected = {10, 110, 10, 210, 10, 310, 10, 410, 10, 510};
    std::vector<int32_t> actual(varSize);
    aclrtMemcpy(
        actual.data(), actual.size() * sizeof(int32_t), varOutDeviceAddr, varSize * sizeof(int32_t),
        ACL_MEMCPY_DEVICE_TO_HOST);

    bool passed = test.VerifyResult(expected, actual);
    LOG_PRINT("Test %s\n", passed ? "PASSED" : "FAILED");

    if (workspaceSize > 0)
        aclrtFree(workspaceAddr);
    test.FreeTensor(varTensor, varDeviceAddr);
    test.FreeTensor(indicesTensor, indicesDeviceAddr);
    test.FreeTensor(updatesTensor, updatesDeviceAddr);
    test.FreeTensor(varOutTensor, varOutDeviceAddr);

    return passed ? 0 : 1;
}

int TestFloat32MultiDim(ScatterAddTest& test, aclrtStream stream)
{
    LOG_PRINT("\n========== Test Float32 Multi-Dim (2D) ==========\n");

    const int64_t rows = 4;
    const int64_t cols = 5;
    const int64_t varSize = rows * cols;
    const int64_t updatesSize = 3;

    aclTensor* varTensor = nullptr;
    void* varDeviceAddr = nullptr;
    std::vector<int64_t> varShape = {rows, cols};
    std::vector<float> varHostData(varSize, 1.0f);
    auto ret = test.CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &varTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indicesTensor = nullptr;
    void* indicesDeviceAddr = nullptr;
    std::vector<int64_t> indicesShape = {updatesSize};
    std::vector<int32_t> indicesHostData = {0, 5, 10};
    ret =
        test.CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT32, &indicesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* updatesTensor = nullptr;
    void* updatesDeviceAddr = nullptr;
    std::vector<int64_t> updatesShape = {updatesSize};
    std::vector<float> updatesHostData = {10.0f, 20.0f, 30.0f};
    ret =
        test.CreateAclTensor(updatesHostData, updatesShape, &updatesDeviceAddr, aclDataType::ACL_FLOAT, &updatesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* varOutTensor = nullptr;
    void* varOutDeviceAddr = nullptr;
    std::vector<float> varOutHostData(varSize, 0.0f);
    ret = test.CreateAclTensor(varOutHostData, varShape, &varOutDeviceAddr, aclDataType::ACL_FLOAT, &varOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnScatterAddGetWorkspaceSize(
        varTensor, indicesTensor, updatesTensor, varOutTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAddGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnScatterAdd(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAdd failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    test.PrintResult<float>(varShape, varOutDeviceAddr, "float32");

    std::vector<float> expected(varSize, 1.0f);
    expected[0] = 11.0f;  // index 0 -> row 0, col 0
    expected[5] = 21.0f;  // index 5 -> row 1, col 0
    expected[10] = 31.0f; // index 10 -> row 2, col 0

    std::vector<float> actual(varSize);
    aclrtMemcpy(
        actual.data(), actual.size() * sizeof(float), varOutDeviceAddr, varSize * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);

    bool passed = test.VerifyResult(expected, actual);
    LOG_PRINT("Test %s\n", passed ? "PASSED" : "FAILED");

    if (workspaceSize > 0)
        aclrtFree(workspaceAddr);
    test.FreeTensor(varTensor, varDeviceAddr);
    test.FreeTensor(indicesTensor, indicesDeviceAddr);
    test.FreeTensor(updatesTensor, updatesDeviceAddr);
    test.FreeTensor(varOutTensor, varOutDeviceAddr);

    return passed ? 0 : 1;
}

int TestFloat32DuplicateIndices(ScatterAddTest& test, aclrtStream stream)
{
    LOG_PRINT("\n========== Test Float32 Duplicate Indices ==========\n");

    const int64_t varSize = 5;
    const int64_t indicesSize = 5;

    aclTensor* varTensor = nullptr;
    void* varDeviceAddr = nullptr;
    std::vector<int64_t> varShape = {varSize};
    std::vector<float> varHostData(varSize, 0.0f);
    auto ret = test.CreateAclTensor(varHostData, varShape, &varDeviceAddr, aclDataType::ACL_FLOAT, &varTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* indicesTensor = nullptr;
    void* indicesDeviceAddr = nullptr;
    std::vector<int64_t> indicesShape = {indicesSize};
    std::vector<int32_t> indicesHostData = {0, 1, 1, 2, 2}; // duplicate indices
    ret =
        test.CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT32, &indicesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* updatesTensor = nullptr;
    void* updatesDeviceAddr = nullptr;
    std::vector<int64_t> updatesShape = {indicesSize};
    std::vector<float> updatesHostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    ret =
        test.CreateAclTensor(updatesHostData, updatesShape, &updatesDeviceAddr, aclDataType::ACL_FLOAT, &updatesTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* varOutTensor = nullptr;
    void* varOutDeviceAddr = nullptr;
    std::vector<float> varOutHostData(varSize, 0.0f);
    ret = test.CreateAclTensor(varOutHostData, varShape, &varOutDeviceAddr, aclDataType::ACL_FLOAT, &varOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnScatterAddGetWorkspaceSize(
        varTensor, indicesTensor, updatesTensor, varOutTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAddGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnScatterAdd(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAdd failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    test.PrintResult<float>(varShape, varOutDeviceAddr, "float32");

    std::vector<float> expected = {1.0f, 5.0f, 9.0f, 0.0f, 0.0f}; // index 1 gets 2+3=5, index 2 gets 4+5=9
    std::vector<float> actual(varSize);
    aclrtMemcpy(
        actual.data(), actual.size() * sizeof(float), varOutDeviceAddr, varSize * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);

    bool passed = test.VerifyResult(expected, actual);
    LOG_PRINT("Test %s\n", passed ? "PASSED" : "FAILED");

    if (workspaceSize > 0)
        aclrtFree(workspaceAddr);
    test.FreeTensor(varTensor, varDeviceAddr);
    test.FreeTensor(indicesTensor, indicesDeviceAddr);
    test.FreeTensor(updatesTensor, updatesDeviceAddr);
    test.FreeTensor(varOutTensor, varOutDeviceAddr);

    return passed ? 0 : 1;
}

int main(int argc, char** argv)
{
    ScatterAddTest test;
    int32_t deviceId = 0;
    aclrtStream stream;

    auto ret = test.Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int failedTests = 0;
    failedTests += TestFloat32Basic(test, stream);
    failedTests += TestInt32Basic(test, stream);
    failedTests += TestFloat32MultiDim(test, stream);
    failedTests += TestFloat32DuplicateIndices(test, stream);

    test.Destroy(deviceId, stream);

    LOG_PRINT("\n========== Test Summary ==========\n");
    LOG_PRINT("Total failed tests: %d\n", failedTests);
    LOG_PRINT("================================\n");

    return failedTests > 0 ? 1 : 0;
}
