/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_scatter_add.h"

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

struct ScatterAddCase {
    std::string name;
    int64_t dim;
    std::vector<int64_t> selfShape;
    std::vector<int64_t> indexShape;
    std::vector<int64_t> srcShape;
    std::vector<float> selfData;
    std::vector<int32_t> indexData;
    std::vector<float> srcData;
    std::vector<float> expectData;
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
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
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, aclDataType dataType,
                    void** deviceAddr, aclTensor** tensor)
{
    auto size = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    return ACL_SUCCESS;
}

void CleanupTensor(aclTensor* tensor, void* deviceAddr)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
    if (deviceAddr != nullptr) {
        aclrtFree(deviceAddr);
    }
}

int RunCase(const ScatterAddCase& testCase, aclrtStream stream)
{
    void* selfDeviceAddr = nullptr;
    void* indexDeviceAddr = nullptr;
    void* srcDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* index = nullptr;
    aclTensor* src = nullptr;
    aclTensor* out = nullptr;

    std::vector<float> outData(static_cast<size_t>(GetShapeSize(testCase.selfShape)), 0.0F);
    auto ret = CreateAclTensor(testCase.selfData, testCase.selfShape, ACL_FLOAT, &selfDeviceAddr, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(testCase.indexData, testCase.indexShape, ACL_INT32, &indexDeviceAddr, &index);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(testCase.srcData, testCase.srcShape, ACL_FLOAT, &srcDeviceAddr, &src);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outData, testCase.selfShape, ACL_FLOAT, &outDeviceAddr, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnScatterAddGetWorkspaceSize(self, testCase.dim, index, src, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("%s aclnnScatterAddGetWorkspaceSize failed. ERROR: %d\n", testCase.name.c_str(), ret);
              return ret);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("%s allocate workspace failed. ERROR: %d\n", testCase.name.c_str(), ret);
                  return ret);
    }

    ret = aclnnScatterAdd(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("%s aclnnScatterAdd failed. ERROR: %d\n", testCase.name.c_str(), ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("%s aclrtSynchronizeStream failed. ERROR: %d\n", testCase.name.c_str(), ret); return ret);

    std::vector<float> resultData(static_cast<size_t>(GetShapeSize(testCase.selfShape)), 0.0F);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), outDeviceAddr,
                      resultData.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("%s copy result from device to host failed. ERROR: %d\n", testCase.name.c_str(), ret);
              return ret);

    for (size_t i = 0; i < resultData.size(); ++i) {
        CHECK_RET(std::fabs(resultData[i] - testCase.expectData[i]) <= 1e-5F,
                  LOG_PRINT("%s mismatch at %zu, expect: %f, got: %f\n", testCase.name.c_str(), i,
                            testCase.expectData[i], resultData[i]);
                  return ACL_ERROR_FAILURE);
    }
    LOG_PRINT("%s success, output elements: %zu\n", testCase.name.c_str(), resultData.size());

    CleanupTensor(self, selfDeviceAddr);
    CleanupTensor(index, indexDeviceAddr);
    CleanupTensor(src, srcDeviceAddr);
    CleanupTensor(out, outDeviceAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    return ACL_SUCCESS;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<ScatterAddCase> testCases = {
        {"dim0_nd_slice", 0, {4, 2}, {4}, {4, 2},
         {1.0F, 1.0F, 2.0F, 2.0F, 3.0F, 3.0F, 4.0F, 4.0F},
         {1, 1, 3, 0},
         {0.5F, 1.5F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F},
         {7.0F, 8.0F, 4.5F, 6.5F, 3.0F, 3.0F, 8.0F, 9.0F}},
        {"dim1_2d", 1, {2, 4}, {2, 3}, {2, 3},
         {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F},
         {0, 2, 1, 3, 1, 1},
         {10.0F, 20.0F, 30.0F, 40.0F, 50.0F, 60.0F},
         {11.0F, 32.0F, 23.0F, 4.0F, 5.0F, 116.0F, 7.0F, 48.0F}},
        {"negative_dim", -1, {2, 4}, {2, 3}, {2, 3},
         {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F},
         {0, 2, 1, 3, 1, 1},
         {10.0F, 20.0F, 30.0F, 40.0F, 50.0F, 60.0F},
         {11.0F, 32.0F, 23.0F, 4.0F, 5.0F, 116.0F, 7.0F, 48.0F}},
        {"dim1_3d", 1, {2, 3, 2}, {2, 2, 2}, {2, 2, 2},
         {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F},
         {0, 2, 1, 1, 2, 0, 1, 2},
         {10.0F, 20.0F, 30.0F, 40.0F, 50.0F, 60.0F, 70.0F, 80.0F},
         {11.0F, 2.0F, 33.0F, 44.0F, 5.0F, 26.0F, 7.0F, 68.0F, 79.0F, 10.0F, 61.0F, 92.0F}},
    };

    for (const auto& testCase : testCases) {
        ret = RunCase(testCase, stream);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    LOG_PRINT("Run test_aclnn_scatter_add success.\n");
    return ACL_SUCCESS;
}
