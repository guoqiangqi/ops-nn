/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "acl/acl.h"
#include "aclnnop/aclnn_poisson_nll_loss.h"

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

void PrintResult(const std::vector<int64_t>& shape, void** deviceAddr, const std::string& name)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), *deviceAddr, size * sizeof(float),
                           ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy %s from device to host failed. ERROR: %d\n", name.c_str(), ret);
              return);

    LOG_PRINT("%s result (first 10 elements):\n", name.c_str());
    for (int64_t i = 0; i < std::min(size, (int64_t)10); i++) {
        LOG_PRINT("  [%ld]: %f\n", i, resultData[i]);
    }
    if (size == 1) {
        LOG_PRINT("%s final result: %f\n", name.c_str(), resultData[0]);
    }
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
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

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. Initialize ACL
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("=== Testing PoissonNllLoss ===\n");

    // 2. Prepare input data
    std::vector<int64_t> inputShape = {2, 3};
    std::vector<float> inputHostData = {1.0f, 2.0f, 3.0f, 0.5f, 1.5f, 2.5f};

    std::vector<int64_t> targetShape = {2, 3};
    std::vector<float> targetHostData = {1.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f};

    // 3. Create input tensors
    aclTensor* input = nullptr;
    void* inputDeviceAddr = nullptr;
    ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* target = nullptr;
    void* targetDeviceAddr = nullptr;
    ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT, &target);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 4. Create output tensor (scalar for mean reduction)
    aclTensor* output = nullptr;
    void* outputDeviceAddr = nullptr;
    std::vector<int64_t> outputShape = {1};
    std::vector<float> outputHostData = {0.0f};
    ret = CreateAclTensor(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_FLOAT, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 5. Set attributes (reduction is a string: "none" / "sum" / "mean")
    bool logInput = true;
    bool full = false;
    double eps = 1e-8;
    char reduction[] = "mean";

    // 6. Call aclnnPoissonNllLoss first stage
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnPoissonNllLossGetWorkspaceSize(input, target, logInput, full, eps, reduction, output, &workspaceSize,
                                              &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnPoissonNllLossGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 7. Allocate workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 8. Call aclnnPoissonNllLoss second stage
    ret = aclnnPoissonNllLoss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnPoissonNllLoss failed. ERROR: %d\n", ret); return ret);

    // 9. Synchronize
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 10. Print result and check against golden (log_input=true, full=false, mean)
    PrintResult(outputShape, &outputDeviceAddr, "PoissonNllLoss");

    std::vector<float> got(1, 0);
    ret = aclrtMemcpy(got.data(), sizeof(float), outputDeviceAddr, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
    const float expected = 5.50096321f; // golden.py: mean, log_input=true
    const float tol = 1e-3f;
    if (std::fabs(got[0] - expected) <= tol) {
        LOG_PRINT("PRECISION CHECK PASS: got %f, expected %f\n", got[0], expected);
    } else {
        LOG_PRINT("PRECISION CHECK FAIL: got %f, expected %f (tol %f)\n", got[0], expected, tol);
        return -1;
    }

    LOG_PRINT("\n=== Test completed successfully ===\n");

    // 11. Cleanup
    aclDestroyTensor(input);
    aclDestroyTensor(target);
    aclDestroyTensor(output);

    aclrtFree(inputDeviceAddr);
    aclrtFree(targetDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
