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
#include "acl/acl.h"
#include "aclnnop/aclnn_quant_max.h"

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

// 计算连续 tensor 的 strides (row-major)
std::vector<int64_t> ComputeContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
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

// 创建输入 tensor（有数据）
template <typename T>
int CreateInputTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 手动计算 strides 确保连续
    auto strides = ComputeContiguousStrides(shape);

    // storageShape 与 viewShape 一致，offset 为 0，确保 tensor 被识别为连续
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed for dataType %d\n", static_cast<int>(dataType)); return -1);
    return 0;
}

// 创建输出 tensor（预分配内存，无需拷贝数据）
template <typename T>
int CreateOutputTensor(
    const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 手动计算 strides 确保连续
    auto strides = ComputeContiguousStrides(shape);

    // storageShape 与 viewShape 一致，offset 为 0，确保 tensor 被识别为连续
    // 不拷贝数据，仅预分配内存
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed for dataType %d\n", static_cast<int>(dataType)); return -1);
    return 0;
}

void PrintResult(
    const std::vector<int64_t>& xShape, void* yDeviceAddr, void* amaxDeviceAddr, const std::vector<float>& xHostData,
    float scaleValue)
{
    auto size = GetShapeSize(xShape);

    // y 为 FP8 类型（1字节），拷贝原始字节
    std::vector<uint8_t> yResultData(size, 0);
    auto ret = aclrtMemcpy(
        yResultData.data(), yResultData.size() * sizeof(uint8_t), yDeviceAddr, size * sizeof(uint8_t),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y result from device to host failed. ERROR: %d\n", ret); return);

    // amax 为 float 类型，shape [1]
    std::vector<float> amaxResultData(1, 0);
    ret = aclrtMemcpy(
        amaxResultData.data(), amaxResultData.size() * sizeof(float), amaxDeviceAddr, 1 * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy amax result from device to host failed. ERROR: %d\n", ret); return);

    // 打印前 10 个元素的输入值和量化后的原始字节
    int64_t printCount = std::min(size, static_cast<int64_t>(10));
    for (int64_t i = 0; i < printCount; i++) {
        LOG_PRINT("x[%ld] = %f, y[%ld] (raw FP8 byte) = 0x%02x\n", i, xHostData[i], i, yResultData[i]);
    }
    if (size > printCount) {
        LOG_PRINT("... (%ld more elements)\n", size - printCount);
    }

    // 在 host 侧计算期望的 amax 用于验证
    float expectedAmax = 0.0f;
    for (int64_t i = 0; i < size; i++) {
        float absVal = std::fabs(xHostData[i]);
        if (absVal > expectedAmax) {
            expectedAmax = absVal;
        }
    }

    LOG_PRINT("\namax result = %f (expected = %f)\n", amaxResultData[0], expectedAmax);
    LOG_PRINT("scale = %f\n", scaleValue);
}

int main()
{
    // 1. 初始化 ACL 环境
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入数据
    // 输入 x: shape [4, 8], dtype FLOAT
    std::vector<int64_t> xShape = {4, 8};
    int64_t totalSize = GetShapeSize(xShape);
    std::vector<float> xHostData(totalSize);
    for (int64_t i = 0; i < totalSize; i++) {
        xHostData[i] = static_cast<float>(i - totalSize / 2) * 0.1f; // [-1.6, -1.5, ..., 1.5]
    }

    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    ret = CreateInputTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 输入 scale: shape [1], dtype FLOAT, 值为 1.0
    std::vector<int64_t> scaleShape = {1};
    float scaleValue = 1.0f;
    std::vector<float> scaleHostData = {scaleValue};

    aclTensor* scale = nullptr;
    void* scaleDeviceAddr = nullptr;
    ret = CreateInputTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 构造输出 tensor（预分配内存，确保连续）
    // 输出 y: shape 与 x 相同 [4, 8], dtype ACL_FLOAT8_E5M2
    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    // FP8 类型每个元素 1 字节，用 uint8_t 作为模板参数
    ret = CreateOutputTensor<uint8_t>(xShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E5M2, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 输出 amax: shape [1], dtype FLOAT
    aclTensor* amax = nullptr;
    void* amaxDeviceAddr = nullptr;
    ret = CreateOutputTensor<float>(scaleShape, &amaxDeviceAddr, aclDataType::ACL_FLOAT, &amax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 4. 设置算子属性
    // dstType: 34=HIFLOAT8, 35=FLOAT8_E5M2, 36=FLOAT8_E4M3FN
    // roundMode 约束: dstType 为 35 或 36 时必须为 "rint"；dstType 为 34 时必须为 "round" 或 "hybrid"
    int64_t dstType = 35;  // FLOAT8_E5M2
    char roundMode[] = "rint";

    // 5. 调用 aclnnQuantMaxGetWorkspaceSize 获取 workspace 大小和执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnQuantMaxGetWorkspaceSize(x, scale, roundMode, dstType, y, amax, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMaxGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 6. 根据 workspaceSize 申请 device 内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 7. 调用 aclnnQuantMax 执行计算
    ret = aclnnQuantMax(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMax failed. ERROR: %d\n", ret); return ret);

    // 8. 同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 9. 打印并验证结果
    PrintResult(xShape, yDeviceAddr, amaxDeviceAddr, xHostData, scaleValue);

    // 10. 释放 aclTensor
    aclDestroyTensor(x);
    aclDestroyTensor(scale);
    aclDestroyTensor(y);
    aclDestroyTensor(amax);

    // 11. 释放 device 资源
    aclrtFree(xDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(amaxDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    // 12. ACL 去初始化
    aclFinalize();

    return 0;
}