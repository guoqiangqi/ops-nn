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
#include <string>
#include <cerrno>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <iomanip>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_fast_gelu_backward.h"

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
    // 固定写法，资源初始化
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
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

bool ParseFiniteFloat(const char* text, float& value)
{
    char* end = nullptr;
    errno = 0;
    value = std::strtof(text, &end);
    return end != text && *end == '\0' && errno != ERANGE && std::isfinite(value);
}

int main(int argc, char** argv)
{
    const std::string modeName = argc > 1 ? argv[1] : "";
    const bool finiteBatch = modeName == "finite" || modeName == "finite-tail" || modeName == "finite-block";
    const int64_t elementCount = modeName == "finite-tail" ? 65 : (modeName == "finite-block" ? 257 : 9);
    float inputX = 0.0f;
    float inputDy = argc > 1 ? 1.0f : 0.0f;
    if (argc > 3) {
        LOG_PRINT("Usage: sample [finite|finite-tail|finite-block|max|negmax|x] [dy]\n");
        return 1;
    }
    if (modeName == "max") {
        inputX = std::numeric_limits<float>::max();
    } else if (modeName == "negmax") {
        inputX = -std::numeric_limits<float>::max();
    } else if (argc > 1 && !finiteBatch && !ParseFiniteFloat(argv[1], inputX)) {
        LOG_PRINT("Invalid finite x: %s\n", argv[1]);
        return 1;
    }
    if (argc > 2 && !ParseFiniteFloat(argv[2], inputDy)) {
        LOG_PRINT("Invalid finite dy: %s\n", argv[2]);
        return 1;
    }
    bool numericPass = true;
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> gradOutputShape = finiteBatch ? std::vector<int64_t>{elementCount} :
                                                         std::vector<int64_t>{3, 3};
    std::vector<int64_t> selfShape = gradOutputShape;
    std::vector<int64_t> gradInputShape = gradOutputShape;
    void* gradOutputDeviceAddr = nullptr;
    aclTensor* gradOutput = nullptr;
    void* selfDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    void* gradInputDeviceAddr = nullptr;
    aclTensor* gradInput = nullptr;
    std::vector<float> gradOutputHostData(elementCount, inputDy);
    std::vector<float> selfHostData(elementCount, inputX);
    std::vector<float> gradInputHostData(elementCount, 0);
    if (finiteBatch) {
        const float maxValue = std::numeric_limits<float>::max();
        const float inputs[] = {maxValue, -maxValue, 2e38f, -2e38f, 1.99e38f, -1.99e38f, 0.0f, 1.0f, -1.0f};
        const float gradients[] = {0.0f, 1.0f, -2.0f, 0.5f};
        for (int64_t i = 0; i < elementCount; ++i) {
            selfHostData[i] = inputs[i % 9];
            gradOutputHostData[i] = gradients[i % 4];
        }
    }
    // 创建gradOutput、self和gradInput aclTensor
    ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT,
                          &gradOutput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInputHostData, gradInputShape, &gradInputDeviceAddr, aclDataType::ACL_FLOAT, &gradInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnFastGeluBackward第一段接口
    ret = aclnnFastGeluBackwardGetWorkspaceSize(gradOutput, self, gradInput, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFastGeluBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnFastGeluBackward第二段接口
    ret = aclnnFastGeluBackward(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFastGeluBackward failed. ERROR: %d\n", ret); return ret);
    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(gradInputShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), gradInputDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        const float storedX = selfHostData[i];
        const float storedDy = gradOutputHostData[i];
        const long double scaled = 1.702L * static_cast<long double>(storedX);
        const long double smallExp = std::exp(-std::fabs(scaled));
        const long double sigmoid = storedX >= 0.0f ? 1.0L / (1.0L + smallExp) : smallExp / (1.0L + smallExp);
        const long double expected = static_cast<long double>(storedDy) * sigmoid * (1.0L + scaled * (1.0L - sigmoid));
        const long double error = std::fabs(static_cast<long double>(resultData[i]) - expected);
        const bool pass = std::isfinite(resultData[i]) && error <= 1e-6L + 1e-5L * std::fabs(expected);
        numericPass = numericPass && pass;
        std::cout << std::setprecision(12) << "index=" << i << " x=" << storedX << " dy=" << storedDy
                  << " actual=" << resultData[i] << " expected=" << expected << " pass=" << pass << std::endl;
    }

    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(gradOutput);
    aclDestroyTensor(self);
    aclDestroyTensor(gradInput);

    // 7. 释放device资源，需要根据具体API的接口定义修改
    aclrtFree(gradOutputDeviceAddr);
    aclrtFree(selfDeviceAddr);
    aclrtFree(gradInputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return numericPass ? 0 : 2;
}
