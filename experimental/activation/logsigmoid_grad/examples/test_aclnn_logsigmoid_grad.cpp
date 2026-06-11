/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_log_sigmoid_backward.h"

namespace {

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

std::vector<int64_t> MakeStrides(const std::vector<int64_t> &shape)
{
    if (shape.empty()) {
        return {};
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    return strides;
}

float Reference(float gradOutput, float self)
{
    float t = std::exp(-std::fabs(self));
    float s = (self < 0.0f) ? 1.0f : t;
    return gradOutput * s / (1.0f + t);
}

aclError CreateAclTensor(const std::vector<int64_t> &shape, aclDataType dtype, void *deviceAddr, aclTensor **tensor)
{
    std::vector<int64_t> strides = MakeStrides(shape);
    const int64_t *shapePtr = shape.empty() ? nullptr : shape.data();
    const int64_t *stridesPtr = strides.empty() ? nullptr : strides.data();
    *tensor = aclCreateTensor(shapePtr, shape.size(), dtype, stridesPtr, 0, ACL_FORMAT_ND, shapePtr, shape.size(),
                              deviceAddr);
    return *tensor == nullptr ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

int32_t GetDeviceId()
{
    const char *deviceEnv = std::getenv("ACL_DEVICE_ID");
    if (deviceEnv == nullptr || std::strlen(deviceEnv) == 0) {
        return 0;
    }
    return std::atoi(deviceEnv);
}

bool Validate(const std::vector<float> &actual, const std::vector<float> &expected)
{
    for (size_t i = 0; i < actual.size(); ++i) {
        float diff = std::fabs(actual[i] - expected[i]);
        if (diff > 1e-4f) {
            std::printf("mismatch at %zu: actual=%f expected=%f\n", i, actual[i], expected[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main()
{
    aclError ret = ACL_SUCCESS;
    const int32_t deviceId = GetDeviceId();
    bool aclInitialized = false;
    bool deviceSet = false;
    int exitCode = 0;
    aclrtStream stream = nullptr;
    aclOpExecutor *executor = nullptr;
    uint64_t workspaceSize = 0;
    void *workspace = nullptr;
    void *gradOutputDev = nullptr;
    void *selfDev = nullptr;
    void *bufferDev = nullptr;
    void *gradInputDev = nullptr;
    aclTensor *gradOutputTensor = nullptr;
    aclTensor *selfTensor = nullptr;
    aclTensor *bufferTensor = nullptr;
    aclTensor *gradInputTensor = nullptr;
    size_t bytes = 0;

    std::vector<int64_t> shape = {2, 3};
    std::vector<float> gradOutputHost = {1.0f, -1.0f, 0.5f, 2.0f, -0.3f, 1.2f};
    std::vector<float> selfHost = {-2.0f, -0.5f, 0.0f, 0.5f, 2.0f, 4.0f};
    std::vector<float> bufferHost(shape.size() == 0 ? 1 : static_cast<size_t>(GetShapeSize(shape)), 0.0f);
    std::vector<float> gradInputHost(bufferHost.size(), 0.0f);
    std::vector<float> expected(bufferHost.size(), 0.0f);
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = Reference(gradOutputHost[i], selfHost[i]);
    }

    ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        return ret;
    }
    aclInitialized = true;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        exitCode = ret;
        goto CLEANUP;
    }
    deviceSet = true;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        exitCode = ret;
        goto CLEANUP;
    }

    bytes = gradOutputHost.size() * sizeof(float);
    ret = aclrtMalloc(&gradOutputDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = aclrtMalloc(&selfDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = aclrtMalloc(&bufferDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = aclrtMalloc(&gradInputDev, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }

    ret = aclrtMemcpy(gradOutputDev, bytes, gradOutputHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = aclrtMemcpy(selfDev, bytes, selfHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = aclrtMemcpy(bufferDev, bytes, bufferHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = aclrtMemcpy(gradInputDev, bytes, gradInputHost.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }

    ret = CreateAclTensor(shape, ACL_FLOAT, gradOutputDev, &gradOutputTensor);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = CreateAclTensor(shape, ACL_FLOAT, selfDev, &selfTensor);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = CreateAclTensor(shape, ACL_FLOAT, bufferDev, &bufferTensor);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }
    ret = CreateAclTensor(shape, ACL_FLOAT, gradInputDev, &gradInputTensor);
    if (ret != ACL_SUCCESS) { exitCode = ret; goto CLEANUP; }

    ret = aclnnLogSigmoidBackwardGetWorkspaceSize(gradOutputTensor, selfTensor, bufferTensor, gradInputTensor,
                                                  &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        exitCode = ret;
        goto CLEANUP;
    }
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            exitCode = ret;
            goto CLEANUP;
        }
    }
    ret = aclnnLogSigmoidBackward(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        exitCode = ret;
        goto CLEANUP;
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        exitCode = ret;
        goto CLEANUP;
    }
    ret = aclrtMemcpy(gradInputHost.data(), bytes, gradInputDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        exitCode = ret;
        goto CLEANUP;
    }
    if (!Validate(gradInputHost, expected)) {
        exitCode = 1;
    }

CLEANUP:
    if (gradOutputTensor != nullptr) { aclDestroyTensor(gradOutputTensor); }
    if (selfTensor != nullptr) { aclDestroyTensor(selfTensor); }
    if (bufferTensor != nullptr) { aclDestroyTensor(bufferTensor); }
    if (gradInputTensor != nullptr) { aclDestroyTensor(gradInputTensor); }
    if (workspace != nullptr) { aclrtFree(workspace); }
    if (gradOutputDev != nullptr) { aclrtFree(gradOutputDev); }
    if (selfDev != nullptr) { aclrtFree(selfDev); }
    if (bufferDev != nullptr) { aclrtFree(bufferDev); }
    if (gradInputDev != nullptr) { aclrtFree(gradInputDev); }
    if (stream != nullptr) { aclrtDestroyStream(stream); }
    if (deviceSet) { aclrtResetDevice(deviceId); }
    if (aclInitialized) { aclFinalize(); }
    return exitCode;
}
