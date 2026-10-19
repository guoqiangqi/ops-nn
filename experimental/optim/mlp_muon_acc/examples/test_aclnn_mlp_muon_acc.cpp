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
 * @file test_aclnn_mlp_muon_acc.cpp
 * @brief MlpMuonAcc 算子 aclnn 调用示例
 *
 * 功能：Muon 优化器加速度状态融合更新，迭代维护加速度状态 s 并更新参数 param。
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_mlp_muon_acc.h"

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
    // 1. device/stream 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出（Standard 模式，全 fp32）
    std::vector<int64_t> shape = {2, 2};
    int64_t shapeSize = GetShapeSize(shape);
    double betaAccel = 0.9;
    double alphaAccel = 0.1;
    double adjustedLr = 0.01;
    double wdFactor = 0.99;
    double adaptiveScale = 0.0;
    int64_t useLiteOptimizer = 0;

    void* paramDeviceAddr = nullptr;
    void* updateDeviceAddr = nullptr;
    void* expUpdateDiffDeviceAddr = nullptr;
    void* paramOutDeviceAddr = nullptr;
    aclTensor* param = nullptr;
    aclTensor* update = nullptr;
    aclTensor* expUpdateDiff = nullptr;
    aclTensor* paramOut = nullptr;

    std::vector<float> paramHostData = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> updateHostData = {0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<float> expUpdateDiffHostData(shapeSize, 0.0f);
    std::vector<float> paramOutHostData(shapeSize, 0.0f);

    ret = CreateAclTensor(paramHostData, shape, &paramDeviceAddr, aclDataType::ACL_FLOAT, &param);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(updateHostData, shape, &updateDeviceAddr, aclDataType::ACL_FLOAT, &update);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expUpdateDiffHostData, shape, &expUpdateDiffDeviceAddr, aclDataType::ACL_FLOAT,
                          &expUpdateDiff);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(paramOutHostData, shape, &paramOutDeviceAddr, aclDataType::ACL_FLOAT, &paramOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用 aclnnMlpMuonAcc 两段式接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnMlpMuonAccGetWorkspaceSize(param, update, expUpdateDiff, betaAccel, alphaAccel, adjustedLr, wdFactor,
                                          adaptiveScale, useLiteOptimizer, paramOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnMlpMuonAcc(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMlpMuonAcc failed. ERROR: %d\n", ret); return ret);

    // 4. 同步等待任务结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出结果
    std::vector<float> paramOutResult(shapeSize, 0);
    ret = aclrtMemcpy(paramOutResult.data(), paramOutResult.size() * sizeof(paramOutResult[0]), paramOutDeviceAddr,
                      shapeSize * sizeof(paramOutResult[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < shapeSize; i++) {
        LOG_PRINT("param_out[%ld] is: %f\n", i, paramOutResult[i]);
    }

    // 6. 释放资源
    aclDestroyTensor(param);
    aclDestroyTensor(update);
    aclDestroyTensor(expUpdateDiff);
    aclDestroyTensor(paramOut);
    aclrtFree(paramDeviceAddr);
    aclrtFree(updateDeviceAddr);
    aclrtFree(expUpdateDiffDeviceAddr);
    aclrtFree(paramOutDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
