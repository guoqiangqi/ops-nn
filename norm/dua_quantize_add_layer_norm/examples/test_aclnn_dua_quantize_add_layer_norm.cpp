/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_dua_quantize_add_layer_norm.cpp
 * \brief aclnn calling example for DuaQuantizeAddLayerNorm
 */
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_dua_quantize_add_layer_norm.h"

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId); aclFinalize(); return ret);
    return 0;
}

// 统一释放出口用：nullptr 安全的销毁/释放，避免错误路径上重复释放或空指针调用。
void DestroyTensor(aclTensor*& tensor)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
        tensor = nullptr;
    }
}

void FreeDeviceAddr(void** deviceAddr)
{
    if (*deviceAddr != nullptr) {
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
    }
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上；失败时须回收上面刚申请的 device 内存
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        FreeDeviceAddr(deviceAddr);
        return ret;
    }

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        FreeDeviceAddr(deviceAddr);
        return -1;
    }
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    int ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }

    // 2. 构造输入与输出
    // 归一化维度为最后一维，长度 8；x1/x2/y1/y2/x 的 shape 均为 {4, 1, 8}
    std::vector<int64_t> x1Shape = {4, 1, 8};
    std::vector<int64_t> x2Shape = {4, 1, 8};
    std::vector<int64_t> gammaShape = {8};
    std::vector<int64_t> betaShape = {8};
    std::vector<int64_t> biasShape = {8};
    std::vector<int64_t> scales1Shape = {8};
    std::vector<int64_t> scales2Shape = {8};
    std::vector<int64_t> zeroPoints1Shape = {8};
    std::vector<int64_t> zeroPoints2Shape = {8};
    std::vector<int64_t> y1Shape = {4, 1, 8};
    std::vector<int64_t> y2Shape = {4, 1, 8};
    std::vector<int64_t> xShape = {4, 1, 8};

    int64_t x1ShapeSize = GetShapeSize(x1Shape);
    int64_t x2ShapeSize = GetShapeSize(x2Shape);
    int64_t gammaShapeSize = GetShapeSize(gammaShape);
    int64_t betaShapeSize = GetShapeSize(betaShape);
    int64_t biasShapeSize = GetShapeSize(biasShape);
    int64_t scales1ShapeSize = GetShapeSize(scales1Shape);
    int64_t scales2ShapeSize = GetShapeSize(scales2Shape);
    int64_t zeroPoints1ShapeSize = GetShapeSize(zeroPoints1Shape);
    int64_t zeroPoints2ShapeSize = GetShapeSize(zeroPoints2Shape);
    int64_t y1ShapeSize = GetShapeSize(y1Shape);

    std::vector<float> x1HostData(x1ShapeSize, 1.0f);
    std::vector<float> x2HostData(x2ShapeSize, 1.0f);
    std::vector<float> gammaHostData(gammaShapeSize, 1.0f);
    std::vector<float> betaHostData(betaShapeSize, 0.0f);
    std::vector<float> biasHostData(biasShapeSize, 0.0f);
    std::vector<float> scales1HostData(scales1ShapeSize, 1.0f);
    std::vector<float> scales2HostData(scales2ShapeSize, 1.0f);
    std::vector<float> zeroPoints1HostData(zeroPoints1ShapeSize, 0.0f);
    std::vector<float> zeroPoints2HostData(zeroPoints2ShapeSize, 0.0f);
    std::vector<int8_t> y1HostData(y1ShapeSize, 0);
    std::vector<int8_t> y2HostData(GetShapeSize(y2Shape), 0);
    std::vector<float> xHostData(GetShapeSize(xShape), 0.0f);

    // 以下变量全部在首个 goto 之前声明：cleanup 标签与它们同作用域，
    // 否则 goto 会跨越带初始化的声明（C++ 不允许）。
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* betaDeviceAddr = nullptr;
    void* biasDeviceAddr = nullptr;
    void* scales1DeviceAddr = nullptr;
    void* scales2DeviceAddr = nullptr;
    void* zeroPoints1DeviceAddr = nullptr;
    void* zeroPoints2DeviceAddr = nullptr;
    void* y1DeviceAddr = nullptr;
    void* y2DeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;

    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* beta = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* scales1 = nullptr;
    aclTensor* scales2 = nullptr;
    aclTensor* zeroPoints1 = nullptr;
    aclTensor* zeroPoints2 = nullptr;
    aclTensor* y1 = nullptr;
    aclTensor* y2 = nullptr;
    aclTensor* x = nullptr;

    int64_t dtype = 1;         // 量化输出类型标识
    int64_t axis = -65535;     // -65535 表示乘法模式
    double epsilon = 1e-5;
    bool additionalOutput = true;
    uint64_t workspaceSize = 0;
    void* workspaceAddr = nullptr;
    aclOpExecutor* executor = nullptr;
    int64_t y1ResultSize = 0;
    std::vector<int8_t> y1ResultData;

    ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT, &x1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor x1 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT, &x2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor x2 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor gamma failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(betaHostData, betaShape, &betaDeviceAddr, aclDataType::ACL_FLOAT, &beta);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor beta failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(biasHostData, biasShape, &biasDeviceAddr, aclDataType::ACL_FLOAT, &bias);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor bias failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(scales1HostData, scales1Shape, &scales1DeviceAddr, aclDataType::ACL_FLOAT, &scales1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor scales1 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(scales2HostData, scales2Shape, &scales2DeviceAddr, aclDataType::ACL_FLOAT, &scales2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor scales2 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(zeroPoints1HostData, zeroPoints1Shape, &zeroPoints1DeviceAddr, aclDataType::ACL_FLOAT,
                          &zeroPoints1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor zeroPoints1 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(zeroPoints2HostData, zeroPoints2Shape, &zeroPoints2DeviceAddr, aclDataType::ACL_FLOAT,
                          &zeroPoints2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor zeroPoints2 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(y1HostData, y1Shape, &y1DeviceAddr, aclDataType::ACL_INT8, &y1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor y1 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(y2HostData, y2Shape, &y2DeviceAddr, aclDataType::ACL_INT8, &y2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor y2 failed. ERROR: %d\n", ret); goto cleanup);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor x failed. ERROR: %d\n", ret); goto cleanup);

    // 3. 调用aclnnDuaQuantizeAddLayerNormGetWorkspaceSize接口
    ret = aclnnDuaQuantizeAddLayerNormGetWorkspaceSize(
        x1, x2, gamma, beta, bias, scales1, scales2, zeroPoints1, zeroPoints2, dtype, axis, epsilon,
        additionalOutput, y1, y2, x, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDuaQuantizeAddLayerNormGetWorkspaceSize failed. ERROR: %d\n", ret);
              goto cleanup);

    // 4. 根据workspaceSize申请device侧内存
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
    }

    // 5. 调用aclnnDuaQuantizeAddLayerNorm接口
    ret = aclnnDuaQuantizeAddLayerNorm(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDuaQuantizeAddLayerNorm failed. ERROR: %d\n", ret); goto cleanup);

    // 6. 同步等待并打印结果
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);

    y1ResultSize = GetShapeSize(y1Shape);
    y1ResultData.assign(static_cast<size_t>(y1ResultSize), 0);
    ret = aclrtMemcpy(y1ResultData.data(), y1ResultData.size() * sizeof(y1ResultData[0]), y1DeviceAddr,
                      static_cast<size_t>(y1ResultSize) * sizeof(y1ResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
    for (int64_t i = 0; i < y1ResultSize; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, y1ResultData[i]);
    }

    ret = 0;

cleanup:
    // 7. 释放资源（正常与异常路径共用；nullptr 安全）
    DestroyTensor(x1);
    DestroyTensor(x2);
    DestroyTensor(gamma);
    DestroyTensor(beta);
    DestroyTensor(bias);
    DestroyTensor(scales1);
    DestroyTensor(scales2);
    DestroyTensor(zeroPoints1);
    DestroyTensor(zeroPoints2);
    DestroyTensor(y1);
    DestroyTensor(y2);
    DestroyTensor(x);
    FreeDeviceAddr(&x1DeviceAddr);
    FreeDeviceAddr(&x2DeviceAddr);
    FreeDeviceAddr(&gammaDeviceAddr);
    FreeDeviceAddr(&betaDeviceAddr);
    FreeDeviceAddr(&biasDeviceAddr);
    FreeDeviceAddr(&scales1DeviceAddr);
    FreeDeviceAddr(&scales2DeviceAddr);
    FreeDeviceAddr(&zeroPoints1DeviceAddr);
    FreeDeviceAddr(&zeroPoints2DeviceAddr);
    FreeDeviceAddr(&y1DeviceAddr);
    FreeDeviceAddr(&y2DeviceAddr);
    FreeDeviceAddr(&xDeviceAddr);
    FreeDeviceAddr(&workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
