/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_scatter_add_bwd.h"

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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. Initialize the device and stream.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Create input and output tensors.
    //    y_grad: (D=2, H=2), x: (N=2, H=2), s: (N=2,), indices: (N=2,)
    //    x_grad: (N=2, H=2), s_grad: (N=2,)
    std::vector<int64_t> yGradShape = {2, 2};
    std::vector<int64_t> xShape = {2, 2};
    std::vector<int64_t> sShape = {2};
    std::vector<int64_t> indicesShape = {2};
    std::vector<int64_t> xGradShape = {2, 2};
    std::vector<int64_t> sGradShape = {2};

    void* yGradDeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* sDeviceAddr = nullptr;
    void* indicesDeviceAddr = nullptr;
    void* xGradDeviceAddr = nullptr;
    void* sGradDeviceAddr = nullptr;
    aclTensor* yGrad = nullptr;
    aclTensor* x = nullptr;
    aclTensor* s = nullptr;
    aclTensor* indices = nullptr;
    aclTensor* xGrad = nullptr;
    aclTensor* sGrad = nullptr;

    // BF16 bit patterns: y_grad = [[1, 2], [3, 4]], x = [[5, 6], [7, 8]],
    // s = [1, 1], indices = [1, 0].
    std::vector<uint16_t> yGradHostData = {0x3f80, 0x4000, 0x4040, 0x4080};
    std::vector<uint16_t> xHostData = {0x40a0, 0x40c0, 0x40e0, 0x4100};
    std::vector<uint16_t> sHostData = {0x3f80, 0x3f80};
    std::vector<int32_t> indicesHostData = {1, 0};
    std::vector<uint16_t> xGradHostData(4, 0);
    std::vector<uint16_t> sGradHostData(2, 0);

    ret = CreateAclTensor(yGradHostData, yGradShape, &yGradDeviceAddr, ACL_BF16, &yGrad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sHostData, sShape, &sDeviceAddr, ACL_BF16, &s);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indicesHostData, indicesShape, &indicesDeviceAddr, ACL_INT32, &indices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(xGradHostData, xGradShape, &xGradDeviceAddr, ACL_BF16, &xGrad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sGradHostData, sGradShape, &sGradDeviceAddr, ACL_BF16, &sGrad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the two-stage API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnScatterAddBwdGetWorkspaceSize(yGrad, x, s, indices, xGrad, sGrad, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAddBwdGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnScatterAddBwd(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnScatterAddBwd failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 4. Copy the results back and print.
    auto xGradSize = GetShapeSize(xGradShape);
    std::vector<uint16_t> xGradResult(xGradSize, 0);
    ret = aclrtMemcpy(xGradResult.data(), xGradResult.size() * sizeof(xGradResult[0]), xGradDeviceAddr,
                      xGradSize * sizeof(xGradResult[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy x_grad failed. ERROR: %d\n", ret); return ret);

    auto sGradSize = GetShapeSize(sGradShape);
    std::vector<uint16_t> sGradResult(sGradSize, 0);
    ret = aclrtMemcpy(sGradResult.data(), sGradResult.size() * sizeof(sGradResult[0]), sGradDeviceAddr,
                      sGradSize * sizeof(sGradResult[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy s_grad failed. ERROR: %d\n", ret); return ret);

    for (int64_t i = 0; i < xGradSize; i++) {
        LOG_PRINT("x_grad[%ld] BF16 bits: 0x%04x\n", i, static_cast<unsigned int>(xGradResult[i]));
    }
    for (int64_t i = 0; i < sGradSize; i++) {
        LOG_PRINT("s_grad[%ld] BF16 bits: 0x%04x\n", i, static_cast<unsigned int>(sGradResult[i]));
    }

    // 5. Release resources.
    aclDestroyTensor(yGrad);
    aclDestroyTensor(x);
    aclDestroyTensor(s);
    aclDestroyTensor(indices);
    aclDestroyTensor(xGrad);
    aclDestroyTensor(sGrad);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtFree(yGradDeviceAddr);
    aclrtFree(xDeviceAddr);
    aclrtFree(sDeviceAddr);
    aclrtFree(indicesDeviceAddr);
    aclrtFree(xGradDeviceAddr);
    aclrtFree(sGradDeviceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
