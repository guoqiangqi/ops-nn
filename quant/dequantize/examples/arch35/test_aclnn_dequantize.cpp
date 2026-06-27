/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_dequantize.h"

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
    if (shape.empty()) return 1;
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(const std::vector<int64_t>& shape, void** deviceAddr,
                    const std::vector<int8_t>& xHostData,
                    const std::vector<float>& minRangeData,
                    const std::vector<float>& maxRangeData,
                    int64_t mode)
{
    if (deviceAddr == nullptr || *deviceAddr == nullptr) {
        LOG_PRINT("PrintOutResult: null deviceAddr\n");
        return;
    }
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]),
        *deviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return);

    const char* modeNames[] = {"MIN_COMBINED", "MIN_FIRST", "SCALED"};
    LOG_PRINT("=== Dequantize Result (mode=%s) ===\n", modeNames[mode]);
    int64_t printCount = (size > 8) ? 8 : size;
    for (int64_t i = 0; i < printCount; i++) {
        LOG_PRINT("  x[%ld]=%d, min=%.4f, max=%.4f -> y[%ld]=%.6f\n",
                  i, static_cast<int>(xHostData[i]),
                  minRangeData[0], maxRangeData[0],
                  i, resultData[i]);
    }
    if (size > 8) {
        LOG_PRINT("  ... (%ld elements total)\n", size);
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
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape,
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int RunDequantize(aclrtStream stream, int64_t mode)
{
    int ret = 0;

    std::vector<int64_t> xShape = {4, 8};
    int64_t xSize = GetShapeSize(xShape);
    std::vector<int8_t> xHostData(xSize);
    for (int64_t i = 0; i < xSize; i++) {
        xHostData[i] = static_cast<int8_t>((i % 256) - 128);
    }

    std::vector<int64_t> rangeShape = {1};
    std::vector<float> minRangeData = {-1.0f};
    std::vector<float> maxRangeData = {1.0f};

    std::vector<int64_t> yShape = xShape;
    int64_t ySize = GetShapeSize(yShape);
    std::vector<float> yHostData(ySize, 0.0f);

    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_INT8, &x);
    CHECK_RET(ret == 0, return ret);

    aclTensor* minRange = nullptr;
    void* minRangeDeviceAddr = nullptr;
    ret = CreateAclTensor(minRangeData, rangeShape, &minRangeDeviceAddr, aclDataType::ACL_FLOAT, &minRange);
    CHECK_RET(ret == 0, return ret);

    aclTensor* maxRange = nullptr;
    void* maxRangeDeviceAddr = nullptr;
    ret = CreateAclTensor(maxRangeData, rangeShape, &maxRangeDeviceAddr, aclDataType::ACL_FLOAT, &maxRange);
    CHECK_RET(ret == 0, return ret);

    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
    CHECK_RET(ret == 0, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto aclRet = aclnnDequantizeGetWorkspaceSize(x, minRange, maxRange, mode, y, &workspaceSize, &executor);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", aclRet); return aclRet);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclRet = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", aclRet); return aclRet);
    }

    aclRet = aclnnDequantize(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclnnDequantize failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    PrintOutResult(yShape, &yDeviceAddr, xHostData, minRangeData, maxRangeData, mode);

    aclDestroyTensor(x);
    aclDestroyTensor(minRange);
    aclDestroyTensor(maxRange);
    aclDestroyTensor(y);

    aclrtFree(xDeviceAddr);
    aclrtFree(minRangeDeviceAddr);
    aclrtFree(maxRangeDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n--- Test MIN_COMBINED (mode=0) ---\n");
    ret = RunDequantize(stream, 0);
    CHECK_RET(ret == 0, LOG_PRINT("MIN_COMBINED failed\n"); goto cleanup);

    LOG_PRINT("\n--- Test MIN_FIRST (mode=1) ---\n");
    ret = RunDequantize(stream, 1);
    CHECK_RET(ret == 0, LOG_PRINT("MIN_FIRST failed\n"); goto cleanup);

    LOG_PRINT("\n--- Test SCALED (mode=2) ---\n");
    ret = RunDequantize(stream, 2);
    CHECK_RET(ret == 0, LOG_PRINT("SCALED failed\n"); goto cleanup);

    LOG_PRINT("\nAll dequantize examples passed.\n");

cleanup:
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
