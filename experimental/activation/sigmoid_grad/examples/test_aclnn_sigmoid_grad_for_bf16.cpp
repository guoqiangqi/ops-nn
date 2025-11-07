/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include <unistd.h>
#include <cstring> // for memcpy
#include "acl/acl.h"
#include "aclnnop/aclnn_sigmoid_grad.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

// bfloat16: 高16位直接截断 float32
inline aclBFloat16 FloatToBFloat16(float val) {
    aclBFloat16 bf16;
    uint32_t* p = reinterpret_cast<uint32_t*>(&val);
    bf16 = static_cast<aclBFloat16>((*p) >> 16);
    return bf16;
}

// bfloat16 -> float32: 低位补零
inline float BFloat16ToFloat(aclBFloat16 bf16) {
    uint32_t tmp = static_cast<uint32_t>(bf16) << 16;
    float f;
    std::memcpy(&f, &tmp, sizeof(f));
    return f;
}

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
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
                    aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> gradOutputShape = {2, 2};
    std::vector<int64_t> outputShape = {2, 2};
    std::vector<int64_t> gradInputShape = {2, 2};

    void* gradOutputDeviceAddr = nullptr;
    void* outputDeviceAddr = nullptr;
    void* gradInputDeviceAddr = nullptr;
    aclTensor* gradOutput = nullptr;
    aclTensor* output = nullptr;
    aclTensor* gradInput = nullptr;

    // 原始 float32 数据
    std::vector<float> gradOutputHostData_f32 = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> outputHostData_f32 = {0.5f, 0.7f, 0.8f, 0.9f};

    // 转为 bfloat16
    std::vector<aclBFloat16> gradOutputHostData;
    std::vector<aclBFloat16> outputHostData;
    for (float f : gradOutputHostData_f32) {
        gradOutputHostData.push_back(FloatToBFloat16(f));
    }
    for (float f : outputHostData_f32) {
        outputHostData.push_back(FloatToBFloat16(f));
    }

    std::vector<aclBFloat16> gradInputHostData(4, 0);

    // 创建张量（bfloat16）
    ret = CreateAclTensor<aclBFloat16>(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_BF16, &gradOutput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<aclBFloat16>(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_BF16, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<aclBFloat16>(gradInputHostData, gradInputShape, &gradInputDeviceAddr, aclDataType::ACL_BF16, &gradInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnSigmoidGradGetWorkspaceSize(gradOutput, output, gradInput, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnSigmoidGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSigmoidGrad failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 拷贝结果回 host
    auto size = GetShapeSize(gradInputShape);
    std::vector<aclBFloat16> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), size * sizeof(aclBFloat16), gradInputDeviceAddr,
                      size * sizeof(aclBFloat16), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    // 打印结果（转为 float）
    for (int64_t i = 0; i < size; i++) {
        float f = BFloat16ToFloat(resultData[i]);
        LOG_PRINT("result[%ld] is: %f\n", i, f);
    }

    // 释放资源
    aclDestroyTensor(gradOutput);
    aclDestroyTensor(output);
    aclDestroyTensor(gradInput);

    aclrtFree(gradOutputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    aclrtFree(gradInputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}