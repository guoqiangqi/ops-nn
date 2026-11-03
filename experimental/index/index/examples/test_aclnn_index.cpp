/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
// aclnn two-phase API; declared manually so the example compiles standalone
// without depending on the autogen include paths
extern "C" aclnnStatus aclnnIndexGetWorkspaceSize(const aclTensor* self, const aclTensorList* indices, aclTensor* out,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor);
extern "C" aclnnStatus aclnnIndex(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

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

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr, const std::vector<float>& inputHostData)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("index result[%ld] is: %f\n", i, resultData[i]);
    }
}

int main(int argc, char** argv)
{
    // x = [10, 20, 30, 40], indices = [[1, 3]] -> y = [20, 40]
    std::vector<int64_t> selfShape = {4};
    std::vector<int64_t> indicesShape = {2};
    std::vector<int64_t> outShape = {2};
    void* selfDeviceAddr = nullptr;
    void* indicesDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* indices = nullptr;
    aclTensor* out = nullptr;
    aclTensorList* indicesList = nullptr;
    std::vector<float> selfHostData = {10, 20, 30, 40};
    std::vector<int64_t> indicesHostData = {1, 3};
    std::vector<float> outHostData = {0, 0};

    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    aclrtCreateStream(nullptr);

    auto ret = aclrtMalloc(&selfDeviceAddr, selfHostData.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(selfDeviceAddr, selfHostData.size() * sizeof(float), selfHostData.data(),
                      selfHostData.size() * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy self from host to device failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&indicesDeviceAddr, indicesHostData.size() * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(indicesDeviceAddr, indicesHostData.size() * sizeof(int64_t), indicesHostData.data(),
                      indicesHostData.size() * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy indices from host to device failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&outDeviceAddr, outHostData.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> selfStrides = {1};
    std::vector<int64_t> indicesStrides = {1};
    std::vector<int64_t> outStrides = {1};
    self = aclCreateTensor(selfShape.data(), selfShape.size(), ACL_FLOAT, selfStrides.data(), 0, ACL_FORMAT_ND,
                           selfShape.data(), selfShape.size(), selfDeviceAddr);
    indices = aclCreateTensor(indicesShape.data(), indicesShape.size(), ACL_INT64, indicesStrides.data(), 0,
                              ACL_FORMAT_ND, indicesShape.data(), indicesShape.size(), indicesDeviceAddr);
    out = aclCreateTensor(outShape.data(), outShape.size(), ACL_FLOAT, outStrides.data(), 0, ACL_FORMAT_ND,
                          outShape.data(), outShape.size(), outDeviceAddr);
    indicesList = aclCreateTensorList(&indices, 1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnIndexGetWorkspaceSize(self, indicesList, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnIndex(workspaceAddr, workspaceSize, executor, nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndex failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    PrintOutResult(outShape, &outDeviceAddr, outHostData);

    aclDestroyTensorList(indicesList);
    aclDestroyTensor(self);
    aclDestroyTensor(out);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtFree(selfDeviceAddr);
    aclrtFree(indicesDeviceAddr);
    aclrtFree(outDeviceAddr);
    aclrtDestroyStream(nullptr);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
