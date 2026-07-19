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
#include "aclnn_non_zero_with_value.h"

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
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出。输入 x [row, col] float32，含已知零/非零。
    const int64_t row = 4;
    const int64_t col = 4;
    const int64_t numel = row * col;
    std::vector<int64_t> xShape = {row, col};
    // clang-format off
    std::vector<float> xHostData = {
        0, 1, 0, 2,
        3, 0, 0, 0,
        0, 0, 5, 0,
        6, 0, 7, 8};
    // clang-format on
    // 输出按最坏情况(全非零)静态申请: value [numel], index [2*numel], count [1]
    std::vector<int64_t> valueShape = {numel};
    std::vector<int64_t> indexShape = {2 * numel};
    std::vector<int64_t> countShape = {1};
    std::vector<float> valueHostData(numel, 0);
    std::vector<int32_t> indexHostData(2 * numel, 0);
    std::vector<int32_t> countHostData(1, 0);

    void* xDeviceAddr = nullptr;
    void* valueDeviceAddr = nullptr;
    void* indexDeviceAddr = nullptr;
    void* countDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* value = nullptr;
    aclTensor* index = nullptr;
    aclTensor* count = nullptr;

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(valueHostData, valueShape, &valueDeviceAddr, aclDataType::ACL_FLOAT, &value);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indexHostData, indexShape, &indexDeviceAddr, aclDataType::ACL_INT32, &index);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(countHostData, countShape, &countDeviceAddr, aclDataType::ACL_INT32, &count);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 属性: transpose=true(坐标主序), dtype=3(DT_INT32)
    bool transpose = true;
    int64_t dtype = 3;

    // 3. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnNonZeroWithValueGetWorkspaceSize(x, transpose, dtype, value, index, count, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNonZeroWithValueGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnNonZeroWithValue(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNonZeroWithValue failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 将device侧结果拷回host。先取 count，只有前 count 个 value/index 有效，尾部为 padding。
    std::vector<int32_t> countResult(1, 0);
    ret = aclrtMemcpy(countResult.data(), countResult.size() * sizeof(int32_t), countDeviceAddr, sizeof(int32_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy count failed. ERROR: %d\n", ret); return ret);
    int32_t n = countResult[0];
    LOG_PRINT("count = %d\n", n);

    std::vector<float> valueResult(numel, 0);
    ret = aclrtMemcpy(valueResult.data(), valueResult.size() * sizeof(float), valueDeviceAddr, numel * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy value failed. ERROR: %d\n", ret); return ret);

    std::vector<int32_t> indexResult(2 * numel, 0);
    ret = aclrtMemcpy(indexResult.data(), indexResult.size() * sizeof(int32_t), indexDeviceAddr,
                      2 * numel * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy index failed. ERROR: %d\n", ret); return ret);

    // index 坐标主序 [2, numel]: row 平面 [0:numel], col 平面 [numel:2*numel]。只打印有效前缀。
    LOG_PRINT("value[0:%d] =", n);
    for (int32_t i = 0; i < n; i++) {
        LOG_PRINT(" %g", valueResult[i]);
    }
    LOG_PRINT("\nindex row[0:%d]  =", n);
    for (int32_t i = 0; i < n; i++) {
        LOG_PRINT(" %d", indexResult[i]);
    }
    LOG_PRINT("\nindex col[0:%d]  =", n);
    for (int32_t i = 0; i < n; i++) {
        LOG_PRINT(" %d", indexResult[numel + i]);
    }
    LOG_PRINT("\n");

    // 6. 释放aclTensor
    aclDestroyTensor(x);
    aclDestroyTensor(value);
    aclDestroyTensor(index);
    aclDestroyTensor(count);

    // 7. 释放device资源
    aclrtFree(xDeviceAddr);
    aclrtFree(valueDeviceAddr);
    aclrtFree(indexDeviceAddr);
    aclrtFree(countDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
