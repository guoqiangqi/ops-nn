/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "acl/acl.h"
#include "aclnn_huber_loss.h"

namespace {
int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

aclError CreateFloatTensor(const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                           aclTensor** tensor)
{
    const int64_t elementCount = GetShapeSize(shape);
    if (elementCount < 0 || static_cast<size_t>(elementCount) != hostData.size()) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const size_t bytes = hostData.size() * sizeof(float);
    aclError ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    ret = aclrtMemcpy(*deviceAddr, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ACL_ERROR_FAILURE;
    }
    return ACL_SUCCESS;
}

std::vector<float> ComputeGolden(const std::vector<float>& input, const std::vector<float>& target, float delta)
{
    std::vector<float> golden(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        const float error = input[i] - target[i];
        const float absError = std::fabs(error);
        golden[i] = absError <= delta ? 0.5f * error * error : delta * (absError - 0.5f * delta);
    }
    return golden;
}

void PrintVector(const char* label, const std::vector<float>& values)
{
    std::printf("%s: [", label);
    for (size_t i = 0; i < values.size(); ++i) {
        std::printf(i + 1 == values.size() ? "%.6f" : "%.6f, ", values[i]);
    }
    std::printf("]\n");
}
} // namespace

int main()
{
    constexpr float delta = 1.0f;
    constexpr float tolerance = 1e-5f;
    const std::vector<int64_t> shape = {7};
    const std::vector<float> inputHost = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f};
    const std::vector<float> targetHost(inputHost.size(), 0.0f);
    const std::vector<float> golden = ComputeGolden(inputHost, targetHost, delta);

    int32_t deviceId = 0;
    if (const char* value = std::getenv("ASCEND_DEVICE_ID")) {
        deviceId = std::atoi(value);
    }
    aclrtStream stream = nullptr;
    aclTensor* input = nullptr;
    aclTensor* target = nullptr;
    aclTensor* output = nullptr;
    void* inputDevice = nullptr;
    void* targetDevice = nullptr;
    void* outputDevice = nullptr;
    void* workspace = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclError finalRet = ACL_SUCCESS;
    bool initialized = false;
    bool deviceSet = false;

    auto cleanup = [&]() {
        if (input != nullptr)
            aclDestroyTensor(input);
        if (target != nullptr)
            aclDestroyTensor(target);
        if (output != nullptr)
            aclDestroyTensor(output);
        if (workspace != nullptr)
            aclrtFree(workspace);
        if (inputDevice != nullptr)
            aclrtFree(inputDevice);
        if (targetDevice != nullptr)
            aclrtFree(targetDevice);
        if (outputDevice != nullptr)
            aclrtFree(outputDevice);
        if (stream != nullptr)
            aclrtDestroyStream(stream);
        if (deviceSet)
            aclrtResetDevice(deviceId);
        if (initialized)
            aclFinalize();
        return finalRet;
    };

    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::printf("aclInit failed. ERROR: %d\n", ret);
        finalRet = ret;
        return cleanup();
    }
    initialized = true;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::printf("aclrtSetDevice failed. ERROR: %d\n", ret);
        finalRet = ret;
        return cleanup();
    }
    deviceSet = true;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        std::printf("aclrtCreateStream failed. ERROR: %d\n", ret);
        finalRet = ret;
        return cleanup();
    }
    ret = CreateFloatTensor(inputHost, shape, &inputDevice, &input);
    if (ret == ACL_SUCCESS)
        ret = CreateFloatTensor(targetHost, shape, &targetDevice, &target);
    if (ret != ACL_SUCCESS) {
        std::printf("CreateFloatTensor failed. ERROR: %d\n", ret);
        finalRet = ret;
        return cleanup();
    }

    for (int64_t reduction = 0; reduction <= 2; ++reduction) {
        // reduction=0 输出与输入同 shape；reduction=1/2 输出 0 维标量。
        const std::vector<int64_t> resultShape = reduction == 0 ? shape : std::vector<int64_t>{};
        const size_t resultCount = static_cast<size_t>(GetShapeSize(resultShape));
        std::vector<float> resultHost(resultCount, 0.0f);
        ret = CreateFloatTensor(resultHost, resultShape, &outputDevice, &output);
        if (ret != ACL_SUCCESS) {
            std::printf("CreateFloatTensor failed. ERROR: %d\n", ret);
            finalRet = ret;
            return cleanup();
        }

        ret = aclnnHuberLossGetWorkspaceSize(input, target, delta, reduction, output, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            std::printf("aclnnHuberLossGetWorkspaceSize failed. ERROR: %d\n", ret);
            finalRet = ret;
            return cleanup();
        }
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                std::printf("aclrtMalloc workspace failed. ERROR: %d\n", ret);
                finalRet = ret;
                return cleanup();
            }
        }
        ret = aclnnHuberLoss(workspace, workspaceSize, executor, stream);
        if (ret == ACL_SUCCESS)
            ret = aclrtSynchronizeStream(stream);
        if (ret == ACL_SUCCESS) {
            ret = aclrtMemcpy(resultHost.data(), resultHost.size() * sizeof(float), outputDevice,
                              resultHost.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        }
        if (ret != ACL_SUCCESS) {
            std::printf("HuberLoss execution failed. ERROR: %d\n", ret);
            finalRet = ret;
            return cleanup();
        }

        float maxError = 0.0f;
        double expected = 0.0;
        if (reduction == 0) {
            for (size_t i = 0; i < resultHost.size(); ++i) {
                maxError = std::max(maxError, std::fabs(resultHost[i] - golden[i]));
            }
        } else {
            for (float v : golden) {
                expected += static_cast<double>(v);
            }
            if (reduction == 1) {
                expected /= static_cast<double>(golden.size());
            }
            maxError = std::fabs(static_cast<double>(resultHost[0]) - expected);
        }
        PrintVector("输入 input", inputHost);
        PrintVector("输入 target", targetHost);
        std::printf("delta: %.4f, reduction: %ld\n", delta, reduction);
        if (reduction == 0) {
            PrintVector("Golden loss", golden);
            PrintVector("NPU loss", resultHost);
        } else {
            std::printf("Golden result: %.6f\nNPU result: %.6f\n", expected, resultHost[0]);
        }
        std::printf("最大误差（loss）: %.6f\n", maxError);
        const bool passed = maxError <= tolerance;
        std::printf("验证结果: %s\n", passed ? "PASS" : "FAIL");
        std::printf("------------------------------------------------------------\n");
        if (!passed)
            finalRet = ACL_ERROR_FAILURE;

        aclDestroyTensor(output);
        output = nullptr;
        aclrtFree(outputDevice);
        outputDevice = nullptr;
        if (workspace != nullptr) {
            aclrtFree(workspace);
            workspace = nullptr;
            workspaceSize = 0;
        }
    }
    return cleanup();
}
