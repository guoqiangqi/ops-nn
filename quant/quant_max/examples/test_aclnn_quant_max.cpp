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

int CreateAclTensorFloat16(
    const std::vector<aclFloat16>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    return CreateAclTensor(hostData, shape, deviceAddr, dataType, tensor);
}

// 打印 float16 数据
void PrintFloat16Result(const std::vector<int64_t>& shape, void* deviceAddr, const std::string& name)
{
    auto size = GetShapeSize(shape);
    std::vector<aclFloat16> resultData(size, 0);
    auto ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(aclFloat16), deviceAddr, size * sizeof(aclFloat16),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy %s from device to host failed. ERROR: %d\n", name.c_str(), ret); return);
    LOG_PRINT("%s (float16):\n", name.c_str());
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  [%ld] %f\n", i, aclFloat16ToFloat(resultData[i]));
    }
}

// 打印 float8 数据
void PrintFloat8Result(const std::vector<int64_t>& shape, void* deviceAddr, const std::string& name)
{
    auto size = GetShapeSize(shape);
    std::vector<uint8_t> resultData(size, 0);
    auto ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(uint8_t), deviceAddr, size * sizeof(uint8_t),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy %s from device to host failed. ERROR: %d\n", name.c_str(), ret); return);
    LOG_PRINT("%s (uint8 / FLOAT8_E4M3FN raw bytes):\n", name.c_str());
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  [%ld] 0x%02x\n", i, resultData[i]);
    }
}

int main()
{
    // 1. 初始化 device/stream
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // ==================== 配置参数 ====================
    // x: FP16 shape [2, 4]
    std::vector<int64_t> xShape = {2, 4};
    std::vector<int64_t> yShape = xShape;
    std::vector<int64_t> scaleShape = {1};
    std::vector<int64_t> amaxShape = {1};

    // dstType: 36 = FLOAT8_E4M3FN, 35 = FLOAT8_E5M2, 34 = HIFLOAT8
    int64_t dstType = 36;
    // roundMode: 对于 FLOAT8_E4M3FN (36) 只支持 "rint"
    char roundMode[] = "rint";

    // 输入数据: FP16
    std::vector<float> xFloatValues = {0.5, -1.25, 3.0, -0.75, 2.5, -4.0, 0.125, -0.0625};
    std::vector<aclFloat16> xHostData;
    for (auto v : xFloatValues) {
        xHostData.push_back(aclFloatToFloat16(v));
    }

    // scale: FLOAT, shape [1], 量化缩放因子
    std::vector<float> scaleHostData = {1.0};

    // y: FLOAT8_E4M3FN output, 预分配
    std::vector<uint8_t> yHostData(GetShapeSize(yShape), 0);

    // amax: FP16, shape [1], 记录最大值
    std::vector<aclFloat16> amaxHostData = {aclFloatToFloat16(0.0)};

    // ==================== 创建 Tensor ====================
    void* xDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* amaxDeviceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* scale = nullptr;
    aclTensor* y = nullptr;
    aclTensor* amax = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(amaxHostData, amaxShape, &amaxDeviceAddr, aclDataType::ACL_FLOAT16, &amax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    LOG_PRINT("=== Tensor created ===\n");

    // ==================== 调用算子 ====================
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    ret = aclnnQuantMaxGetWorkspaceSize(x, scale, roundMode, dstType, y, amax, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMaxGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnQuantMax(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMax failed. ERROR: %d\n", ret); return ret);

    // 4. 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("=== aclnnQuantMax succeeded ===\n");

    // ==================== 打印结果 ====================
    PrintFloat16Result(xShape, xDeviceAddr, "x (input)");
    PrintFloat8Result(yShape, yDeviceAddr, "y (FLOAT8_E4M3FN)");
    PrintFloat16Result(amaxShape, amaxDeviceAddr, "amax (max abs value)");

    // ==================== 清理资源 ====================
    aclDestroyTensor(x);
    aclDestroyTensor(scale);
    aclDestroyTensor(y);
    aclDestroyTensor(amax);

    aclrtFree(xDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(amaxDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
