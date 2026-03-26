/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnn_relu_v3.h"

#define CHECK_RET(cond, return_expr)      \
    do {                                  \
        if (!(cond)) {                    \
            return_expr;                  \
        }                                 \
    } while (0)

#define LOG_PRINT(message, ...)           \
    do {                                  \
        printf(message, ##__VA_ARGS__);   \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

int InitAcl(int32_t deviceId, aclrtStream *stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

int CreateAclTensor(
    const void *hostData, size_t dataBytes, const std::vector<int64_t> &shape, aclDataType dataType, aclFormat format,
    void **deviceAddr, aclTensor **tensor)
{
    auto ret = aclrtMalloc(deviceAddr, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, dataBytes, hostData, dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, format, shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    return ACL_SUCCESS;
}

void PrintTensorFloat(const std::vector<int64_t> &shape, void *deviceAddr)
{
    int64_t count = GetShapeSize(shape);
    std::vector<float> hostOut(static_cast<size_t>(count), 0.0f);
    auto ret = aclrtMemcpy(
        hostOut.data(), hostOut.size() * sizeof(float), deviceAddr, hostOut.size() * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y D2H failed. ERROR: %d\n", ret); return);

    int64_t printN = count < 16 ? count : 16;
    for (int64_t i = 0; i < printN; ++i) {
        LOG_PRINT("y[%ld] = %f\n", i, hostOut[static_cast<size_t>(i)]);
    }
}

void PrintMaskBytes(size_t bytes, void *deviceAddr)
{
    std::vector<uint8_t> hostMask(bytes, 0);
    auto ret = aclrtMemcpy(hostMask.data(), bytes, deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mask D2H failed. ERROR: %d\n", ret); return);

    size_t printN = bytes < static_cast<size_t>(16) ? bytes : static_cast<size_t>(16);
    for (size_t i = 0; i < printN; ++i) {
        LOG_PRINT("mask_byte[%zu] = 0x%02x\n", i, static_cast<unsigned int>(hostMask[i]));
    }
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = InitAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("InitAcl failed. ERROR: %d\n", ret); return ret);

    // relu_v3 infer-shape requires last dim divisible by 8.
    // NC1HWC0 path is safer with 5D shape and C0=16.
    std::vector<int64_t> xShape = {1, 1, 1, 1, 16};
    int64_t elemCount = GetShapeSize(xShape);

    std::vector<float> xHost{
        -1.0f, 2.0f, -3.0f, 4.0f, 5.0f, -6.0f, 7.0f, -8.0f,
        9.0f, -10.0f, 11.0f, -12.0f, 13.0f, -14.0f, 15.0f, -16.0f};
    std::vector<float> yHost(static_cast<size_t>(elemCount), 0.0f);
    size_t maskBytes = static_cast<size_t>((elemCount + 7) / 8);
    std::vector<uint8_t> maskHost(maskBytes, 0);

    aclTensor *x = nullptr;
    aclTensor *yOut = nullptr;
    aclTensor *maskOut = nullptr;
    void *xDeviceAddr = nullptr;
    void *yDeviceAddr = nullptr;
    void *maskDeviceAddr = nullptr;

    ret = CreateAclTensor(
        xHost.data(), xHost.size() * sizeof(float), xShape, ACL_FLOAT, ACL_FORMAT_NC1HWC0, &xDeviceAddr, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(
        yHost.data(), yHost.size() * sizeof(float), xShape, ACL_FLOAT, ACL_FORMAT_NC1HWC0, &yDeviceAddr, &yOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maskHost.data(), maskBytes, xShape, ACL_UINT1, ACL_FORMAT_ND, &maskDeviceAddr, &maskOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    ret = aclnnReluV3GetWorkspaceSize(x, yOut, maskOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReluV3GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnReluV3(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReluV3 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    PrintTensorFloat(xShape, yDeviceAddr);
    PrintMaskBytes(maskBytes, maskDeviceAddr);

    aclDestroyTensor(x);
    aclDestroyTensor(yOut);
    aclDestroyTensor(maskOut);

    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(maskDeviceAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}