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
 * \file test_aclnn_index_put_experimental.cpp
 * \brief
 */
#include <iostream>
#include <vector>
#include <cstdint>
#include "acl/acl.h"
#include "aclnnop/aclnn_index_put_experimental.h"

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
    // 1. Initialize device and stream.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Create input and output tensors: self[8], indices[3], values[3]
    constexpr int64_t dataSize = 8;
    std::vector<int64_t> selfShape = {dataSize};
    std::vector<int64_t> indicesShape = {3};
    std::vector<int64_t> valuesShape = {3};
    void* selfDeviceAddr = nullptr;
    void* indicesDeviceAddr = nullptr;
    void* valuesDeviceAddr = nullptr;

    std::vector<float> selfData = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f};
    std::vector<int64_t> indicesData = {0, 3, 7};
    std::vector<float> valuesData = {10.0f, 20.0f, 30.0f};

    aclTensor* self = nullptr;
    aclTensor* indices = nullptr;
    aclTensor* values = nullptr;
    ret = CreateAclTensor(selfData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indicesData, indicesShape, &indicesDeviceAddr, aclDataType::ACL_INT64, &indices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(valuesData, valuesShape, &valuesDeviceAddr, aclDataType::ACL_FLOAT, &values);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensorList* indicesList = aclCreateTensorList(&indices, 1);
    CHECK_RET(indicesList != nullptr, return 1);

    // 3. Call aclnnIndexPutExperimental two-phase API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    LOG_PRINT("[STEP] before aclnnIndexPutExperimentalGetWorkspaceSize\n");
    ret = aclnnIndexPutExperimentalGetWorkspaceSize(self, indicesList, values, false, false, &workspaceSize, &executor);
    LOG_PRINT("[STEP] after GetWorkspaceSize, ret=%d, workspaceSize=%llu, executor=%p\n", ret,
              (unsigned long long)workspaceSize, (void*)executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexPutExperimentalGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        LOG_PRINT("[STEP] after aclrtMalloc workspace, ret=%d, addr=%p\n", ret, workspaceAddr);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return ret);
    }
    LOG_PRINT("[STEP] before aclnnIndexPutExperimental\n");
    ret = aclnnIndexPutExperimental(workspaceAddr, workspaceSize, executor, stream);
    LOG_PRINT("[STEP] after aclnnIndexPutExperimental, ret=%d\n", ret);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnIndexPutExperimental failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[STEP] before aclrtSynchronizeStream\n");
    ret = aclrtSynchronizeStream(stream);
    LOG_PRINT("[STEP] after aclrtSynchronizeStream, ret=%d\n", ret);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 4. Check output: self[0]=10, self[3]=20, self[7]=30
    std::vector<float> outData(dataSize, 0.0f);
    ret = aclrtMemcpy(outData.data(), dataSize * sizeof(float), selfDeviceAddr, dataSize * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    for (int64_t i = 0; i < dataSize; i++) {
        LOG_PRINT("self[%ld] = %f\n", i, outData[i]);
    }
    CHECK_RET(outData[0] == 10.0f && outData[3] == 20.0f && outData[7] == 30.0f,
              LOG_PRINT("IndexPut example output mismatch!\n");
              return 1);
    LOG_PRINT("IndexPut example passed.\n");

    // 5. Destroy resources.
    // 注意：indices 已由 indicesList 接管所有权，aclDestroyTensorList 释放 indicesList
    // 时已连带释放 indices，此处不能再单独 aclDestroyTensor(indices)，否则会 double free。
    aclDestroyTensorList(indicesList);
    aclDestroyTensor(self);
    aclDestroyTensor(values);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtFree(selfDeviceAddr);
    aclrtFree(indicesDeviceAddr);
    aclrtFree(valuesDeviceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
