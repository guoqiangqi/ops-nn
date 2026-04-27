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

// Specialization for FLOAT8_E4M3FN which uses 1-byte elements
template <>
int CreateAclTensor<uint8_t>(
    const std::vector<uint8_t>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(uint8_t);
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

int main()
{
    // 1. device/stream init
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Init acl success.\n");

    // ============================================================
    // 2. Test Case: quant_max with FLOAT8_E4M3FN (dstType=36)
    //    x: float32, shape [4, 4]
    //    scale: float32, shape [1], value = 1.0
    //    dstType: 36 (FLOAT8_E4M3FN), roundMode: "rint"
    //    y: FLOAT8_E4M3FN, shape [4, 4]
    //    amax: float32, shape [1]
    // ============================================================
    LOG_PRINT("----- Test Case 1: quant_max FLOAT8_E4M3FN -----\n");

    std::vector<int64_t> xShape = {4, 4};
    std::vector<int64_t> scaleShape = {1};
    std::vector<int64_t> amaxShape = {1};

    // x 的值选择可以覆盖多种情况
    std::vector<float> xHostData = {1.0f, -2.0f, 3.0f, -4.0f,  5.0f,    -6.0f,  7.0f,    -8.0f,
                                    0.5f, -0.5f, 0.0f, 448.0f, -448.0f, 0.125f, -0.125f, 2.5f};

    // scale = 1.0
    std::vector<float> scaleHostData = {1.0f};

    // 输出 y 初始化为 0
    std::vector<uint8_t> yHostData(GetShapeSize(xShape), 0);

    // amax 初始化为 0
    std::vector<float> amaxHostData = {0.0f};

    void* xDeviceAddr = nullptr;
    void* scaleDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* amaxDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    aclTensor* scaleTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclTensor* amaxTensor = nullptr;

    // Create input x tensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create scale tensor (float, shape [1])
    ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scaleTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create output y tensor (FLOAT8_E4M3FN, same shape as x)
    ret = CreateAclTensor(yHostData, xShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create output amax tensor (float, shape [1])
    ret = CreateAclTensor(amaxHostData, amaxShape, &amaxDeviceAddr, aclDataType::ACL_FLOAT, &amaxTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call quant_max API
    int64_t dstType = 36; // FLOAT8_E4M3FN
    char roundMode[] = "rint";
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // First stage: get workspace size
    ret = aclnnQuantMaxGetWorkspaceSize(
        xTensor, scaleTensor, roundMode, dstType, yTensor, amaxTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMaxGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("aclnnQuantMaxGetWorkspaceSize success, workspaceSize: %lu\n", workspaceSize);

    // Allocate workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Second stage: execute
    ret = aclnnQuantMax(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMax failed. ERROR: %d\n", ret); return ret);

    // 4. Synchronize stream
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("aclnnQuantMax execution success.\n");

    // 5. Get results
    // Copy y (FLOAT8_E4M3FN) back to host
    auto ySize = GetShapeSize(xShape);
    std::vector<uint8_t> yOutData(ySize, 0);
    ret = aclrtMemcpy(
        yOutData.data(), ySize * sizeof(uint8_t), yDeviceAddr, ySize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", ret); return ret);

    // Copy amax back to host
    std::vector<float> amaxOutData(1, 0);
    ret = aclrtMemcpy(amaxOutData.data(), sizeof(float), amaxDeviceAddr, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy amax from device to host failed. ERROR: %d\n", ret); return ret);

    // Print results
    LOG_PRINT("--- Input x (float32) ---\n");
    for (int64_t i = 0; i < 4; i++) {
        for (int64_t j = 0; j < 4; j++) {
            LOG_PRINT("%8.3f ", xHostData[i * 4 + j]);
        }
        LOG_PRINT("\n");
    }

    LOG_PRINT("--- Output y (FLOAT8_E4M3FN hex values) ---\n");
    for (int64_t i = 0; i < 4; i++) {
        for (int64_t j = 0; j < 4; j++) {
            LOG_PRINT("0x%02x ", yOutData[i * 4 + j]);
        }
        LOG_PRINT("\n");
    }

    LOG_PRINT("--- Output amax ---\n");
    LOG_PRINT("amax = %f\n", amaxOutData[0]);

    // ============================================================
    // 6. Test Case 2: quant_max with FLOAT8_E5M2 (dstType=35)
    // ============================================================
    LOG_PRINT("\n----- Test Case 2: quant_max FLOAT8_E5M2 -----\n");

    // Reuse x data, create new y for FLOAT8_E5M2
    std::vector<uint8_t> y2HostData(GetShapeSize(xShape), 0);
    std::vector<float> amax2HostData = {0.0f};

    void* y2DeviceAddr = nullptr;
    void* amax2DeviceAddr = nullptr;
    aclTensor* y2Tensor = nullptr;
    aclTensor* amax2Tensor = nullptr;

    ret = CreateAclTensor(y2HostData, xShape, &y2DeviceAddr, aclDataType::ACL_FLOAT8_E5M2, &y2Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(amax2HostData, amaxShape, &amax2DeviceAddr, aclDataType::ACL_FLOAT, &amax2Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int64_t dstType2 = 35; // FLOAT8_E5M2
    char roundMode2[] = "rint";
    aclOpExecutor* executor2 = nullptr;
    uint64_t workspaceSize2 = 0;

    ret = aclnnQuantMaxGetWorkspaceSize(
        xTensor, scaleTensor, roundMode2, dstType2, y2Tensor, amax2Tensor, &workspaceSize2, &executor2);
    CHECK_RET(
        ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMaxGetWorkspaceSize (FLOAT8_E5M2) failed. ERROR: %d\n", ret);
        return ret);
    LOG_PRINT("aclnnQuantMaxGetWorkspaceSize (FLOAT8_E5M2) success, workspaceSize: %lu\n", workspaceSize2);

    void* workspaceAddr2 = nullptr;
    if (workspaceSize2 > 0) {
        ret = aclrtMalloc(&workspaceAddr2, workspaceSize2, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace2 failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnQuantMax(workspaceAddr2, workspaceSize2, executor2, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMax (FLOAT8_E5M2) failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("aclnnQuantMax (FLOAT8_E5M2) execution success.\n");

    std::vector<uint8_t> y2OutData(GetShapeSize(xShape), 0);
    ret = aclrtMemcpy(
        y2OutData.data(), ySize * sizeof(uint8_t), y2DeviceAddr, ySize * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y2 from device to host failed. ERROR: %d\n", ret); return ret);

    std::vector<float> amax2OutData(1, 0);
    ret = aclrtMemcpy(amax2OutData.data(), sizeof(float), amax2DeviceAddr, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy amax2 from device to host failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("--- Output y2 (FLOAT8_E5M2 hex values) ---\n");
    for (int64_t i = 0; i < 4; i++) {
        for (int64_t j = 0; j < 4; j++) {
            LOG_PRINT("0x%02x ", y2OutData[i * 4 + j]);
        }
        LOG_PRINT("\n");
    }

    LOG_PRINT("--- Output amax2 ---\n");
    LOG_PRINT("amax2 = %f\n", amax2OutData[0]);

    // 7. Release resources
    aclDestroyTensor(xTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(amaxTensor);
    aclDestroyTensor(y2Tensor);
    aclDestroyTensor(amax2Tensor);

    aclrtFree(xDeviceAddr);
    aclrtFree(scaleDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(amaxDeviceAddr);
    aclrtFree(y2DeviceAddr);
    aclrtFree(amax2DeviceAddr);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    if (workspaceSize2 > 0) {
        aclrtFree(workspaceAddr2);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("All test cases passed!\n");
    return 0;
}