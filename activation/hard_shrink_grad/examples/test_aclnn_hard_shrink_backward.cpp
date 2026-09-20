/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "aclnnop/aclnn_hardshrink_backward.h"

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

class AclResourceGuard {
public:
    explicit AclResourceGuard(int32_t id) : deviceId(id) {}
    AclResourceGuard(const AclResourceGuard&) = delete;
    AclResourceGuard& operator=(const AclResourceGuard&) = delete;
    ~AclResourceGuard() { Cleanup(); }

    aclError Cleanup()
    {
        if (cleanupAttempted_) {
            return cleanupStatus_;
        }
        cleanupAttempted_ = true;
        aclError status = ACL_SUCCESS;
        Release(gradOutput, aclDestroyTensor, "gradOutput tensor", status);
        Release(self, aclDestroyTensor, "self tensor", status);
        Release(gradInput, aclDestroyTensor, "gradInput tensor", status);
        Release(lambda, aclDestroyScalar, "lambda scalar", status);
        ReleaseMemory(gradOutputDeviceAddr, "gradOutput memory", status);
        ReleaseMemory(selfDeviceAddr, "self memory", status);
        ReleaseMemory(gradInputDeviceAddr, "gradInput memory", status);
        ReleaseMemory(workspaceAddr, "workspace memory", status);
        if (stream != nullptr) {
            const aclError ret = aclrtDestroyStream(stream);
            Record(ret, "stream", status);
            if (ret == ACL_SUCCESS) {
                stream = nullptr;
            }
        }
        if (deviceSet) {
            const aclError ret = aclrtResetDevice(deviceId);
            Record(ret, "device", status);
            if (ret == ACL_SUCCESS) {
                deviceSet = false;
            }
        }
        if (aclInitialized) {
            const aclError ret = aclFinalize();
            Record(ret, "ACL runtime", status);
            if (ret == ACL_SUCCESS) {
                aclInitialized = false;
            }
        }
        cleanupStatus_ = status;
        return cleanupStatus_;
    }

    int32_t deviceId;
    bool aclInitialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    void* gradOutputDeviceAddr = nullptr;
    void* selfDeviceAddr = nullptr;
    void* gradInputDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    aclTensor* gradOutput = nullptr;
    aclTensor* self = nullptr;
    aclTensor* gradInput = nullptr;
    aclScalar* lambda = nullptr;

private:
    bool cleanupAttempted_ = false;
    aclError cleanupStatus_ = ACL_SUCCESS;

    static void Record(aclError ret, const char* resource, aclError& status)
    {
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("Failed to release %s. ERROR: %d\n", resource, ret);
            if (status == ACL_SUCCESS) {
                status = ret;
            }
        }
    }

    template <typename T, typename Destroy>
    static void Release(T*& resource, Destroy destroy, const char* name, aclError& status)
    {
        if (resource != nullptr) {
            const aclError ret = destroy(resource);
            Record(ret, name, status);
            if (ret == ACL_SUCCESS) {
                resource = nullptr;
            }
        }
    }

    static void ReleaseMemory(void*& address, const char* name, aclError& status)
    {
        if (address != nullptr) {
            const aclError ret = aclrtFree(address);
            Record(ret, name, status);
            if (ret == ACL_SUCCESS) {
                address = nullptr;
            }
        }
    }
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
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
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_INTERNAL_ERROR);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    AclResourceGuard resources(deviceId);
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    resources.aclInitialized = true;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    resources.deviceSet = true;
    ret = aclrtCreateStream(&resources.stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> gradOutputShape = {2, 2};
    std::vector<int64_t> selfShape = {2, 2};
    std::vector<int64_t> gradInputShape = {2, 2};
    std::vector<float> gradOutputHostData = {0, 0, 1, 1};
    std::vector<float> selfHostData = {1, 2, 3, 4};
    std::vector<float> gradInputHostData(4, 0);
    float lambdaValue = 2.0f;
    // 创建gradOutput aclTensor
    ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &resources.gradOutputDeviceAddr,
                          aclDataType::ACL_FLOAT, &resources.gradOutput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建self aclTensor
    ret = CreateAclTensor(selfHostData, selfShape, &resources.selfDeviceAddr, aclDataType::ACL_FLOAT, &resources.self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建gradInput aclTensor
    ret = CreateAclTensor(gradInputHostData, gradInputShape, &resources.gradInputDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.gradInput);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建lambda aclScalar
    resources.lambda = aclCreateScalar(&lambdaValue, aclDataType::ACL_FLOAT);
    CHECK_RET(resources.lambda != nullptr, LOG_PRINT("aclCreateScalar failed.\n"); return ACL_ERROR_INTERNAL_ERROR);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnHardshrinkBackward第一段接口
    ret = aclnnHardshrinkBackwardGetWorkspaceSize(resources.gradOutput, resources.self, resources.lambda,
                                                   resources.gradInput, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardshrinkBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&resources.workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // 调用aclnnHardshrinkBackward第二段接口
    ret = aclnnHardshrinkBackward(resources.workspaceAddr, workspaceSize, executor, resources.stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardshrinkBackward failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(resources.stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(gradInputShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), resources.gradInputDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    return resources.Cleanup();
}
