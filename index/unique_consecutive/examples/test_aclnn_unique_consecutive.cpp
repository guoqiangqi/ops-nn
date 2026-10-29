/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_unique_consecutive.h"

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
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); (void)aclFinalize();
              return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
              (void)aclrtResetDevice(deviceId); (void)aclFinalize(); return ret);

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
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        (void)aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed.\n");
        (void)aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return 1;
    }
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化, 参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 声明全部资源与数据，失败路径统一经RELEASE出口释放
    int32_t runResult = 0;
    aclTensor* self = nullptr;
    aclTensor* valueOut = nullptr;
    aclTensor* inverseOut = nullptr;
    aclTensor* countsOut = nullptr;
    void* selfDeviceAddr = nullptr;
    void* valueDeviceAddr = nullptr;
    void* inverseDeviceAddr = nullptr;
    void* countsDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // 展平模式：dim=1000 表示不指定维度，将输入展平后去重，输出缓冲按 self 展平后的元素总数分配
    std::vector<int64_t> selfShape = {4, 2};
    std::vector<int64_t> valueShape = {8};
    std::vector<int64_t> inverseShape = {8};
    std::vector<int64_t> countsShape = {8};
    std::vector<float> selfHostData = {0, 1, 1, 3, 3, 1, 1, 3};
    std::vector<float> valueHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int64_t> inverseHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<int64_t> countsHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    auto size = GetShapeSize(valueShape);
    std::vector<float> resultData(size, 0);
    bool returnInverse = false;
    bool returnCounts = false;
    int64_t dim = 1000;

    // 3. 构造输入与输出，需要根据API的接口自定义构造
    // 创建self aclTensor
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create self aclTensor failed. ERROR: %d\n", ret); runResult = ret;
              goto RELEASE);
    // 创建valueOut aclTensor
    ret = CreateAclTensor(valueHostData, valueShape, &valueDeviceAddr, aclDataType::ACL_FLOAT, &valueOut);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create valueOut aclTensor failed. ERROR: %d\n", ret); runResult = ret;
              goto RELEASE);
    // 创建inverseOut aclTensor
    ret = CreateAclTensor(inverseHostData, inverseShape, &inverseDeviceAddr, aclDataType::ACL_INT64, &inverseOut);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create inverseOut aclTensor failed. ERROR: %d\n", ret); runResult = ret;
              goto RELEASE);
    // 创建countsOut aclTensor
    ret = CreateAclTensor(countsHostData, countsShape, &countsDeviceAddr, aclDataType::ACL_INT64, &countsOut);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create countsOut aclTensor failed. ERROR: %d\n", ret); runResult = ret;
              goto RELEASE);

    // 4. 调用CANN算子库API
    // 调用aclnnUniqueConsecutive第一段接口
    ret = aclnnUniqueConsecutiveGetWorkspaceSize(self, returnInverse, returnCounts, dim, valueOut, inverseOut,
                                                 countsOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUniqueConsecutiveGetWorkspaceSize failed. ERROR: %d\n", ret);
              runResult = ret; goto RELEASE);
    // 根据第一段接口计算出的workspaceSize申请device内存
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); runResult = ret;
                  goto RELEASE);
    }
    // 调用aclnnUniqueConsecutive第二段接口
    ret = aclnnUniqueConsecutive(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUniqueConsecutive failed. ERROR: %d\n", ret); runResult = ret;
              goto RELEASE);
    // 5. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); runResult = ret;
              goto RELEASE);
    // 6. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), valueDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
              runResult = ret; goto RELEASE);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

RELEASE:
    // 7. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    if (self != nullptr) {
        aclDestroyTensor(self);
    }
    if (valueOut != nullptr) {
        aclDestroyTensor(valueOut);
    }
    if (inverseOut != nullptr) {
        aclDestroyTensor(inverseOut);
    }
    if (countsOut != nullptr) {
        aclDestroyTensor(countsOut);
    }

    // 8. 释放device资源，需要根据具体API的接口定义修改
    if (selfDeviceAddr != nullptr) {
        aclrtFree(selfDeviceAddr);
    }
    if (valueDeviceAddr != nullptr) {
        aclrtFree(valueDeviceAddr);
    }
    if (inverseDeviceAddr != nullptr) {
        aclrtFree(inverseDeviceAddr);
    }
    if (countsDeviceAddr != nullptr) {
        aclrtFree(countsDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    return runResult;
}
