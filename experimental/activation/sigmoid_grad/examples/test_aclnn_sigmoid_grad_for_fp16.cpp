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
#include <cmath> // for std::ldexp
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

// 简易 float32 -> float16 转换（仅用于测试）
inline aclFloat16 FloatToFloat16(float val) {
    union { float f; uint32_t u; } u = {val};
    uint32_t bits = u.u;
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exponent = ((bits >> 23) & 0xff) - 127;
    uint32_t mantissa = bits & 0x7fffff;

    if (exponent < -24) {
        return static_cast<aclFloat16>(sign);
    } else if (exponent < -14) {
        mantissa |= 0x800000;
        mantissa >>= (-14 - exponent);
        return static_cast<aclFloat16>(sign | (mantissa >> 13));
    } else if (exponent > 15) {
        return static_cast<aclFloat16>(sign | 0x7c00);
    } else {
        return static_cast<aclFloat16>(sign | ((exponent + 15) << 10) | (mantissa >> 13));
    }
}

// 简易 float16 -> float32 转换（用于打印）
inline float Float16ToFloat(aclFloat16 h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mantissa = h & 0x3ff;
    if (exp == 0 && mantissa == 0) return sign ? -0.0f : 0.0f;
    if (exp == 31) return sign ? -INFINITY : INFINITY;
    float f_mantissa = static_cast<float>(mantissa) / 1024.0f;
    float f_val = (exp == 0 ? std::ldexp(f_mantissa, -14) : std::ldexp(1.0f + f_mantissa, exp - 15));
    return sign ? -f_val : f_val;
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
    std::vector<float> gradOutputHostData_f32 = {1.0, 1.0, 1.0, 1.0};
    std::vector<float> outputHostData_f32 = {0.5, 0.7, 0.8, 0.9};

    // 转为 float16
    std::vector<aclFloat16> gradOutputHostData;
    std::vector<aclFloat16> outputHostData;
    for (float f : gradOutputHostData_f32) {
        gradOutputHostData.push_back(FloatToFloat16(f));
    }
    for (float f : outputHostData_f32) {
        outputHostData.push_back(FloatToFloat16(f));
    }

    std::vector<aclFloat16> gradInputHostData(4, 0);

    // 创建张量（float16）
    ret = CreateAclTensor<aclFloat16>(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT16, &gradOutput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<aclFloat16>(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_FLOAT16, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor<aclFloat16>(gradInputHostData, gradInputShape, &gradInputDeviceAddr, aclDataType::ACL_FLOAT16, &gradInput);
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
    std::vector<aclFloat16> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), size * sizeof(aclFloat16), gradInputDeviceAddr,
                      size * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    // 打印结果（转为 float）
    for (int64_t i = 0; i < size; i++) {
        float f = Float16ToFloat(resultData[i]);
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