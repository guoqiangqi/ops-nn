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
 * @file test_aclnn_mlp_chunk_sum_exp.cpp
 * @brief MlpChunkSumExp 算子 aclnn 调用示例
 *
 * 功能：分块 logits 的局部 sum(exp(logits - logits_max)) 及中间结果输出：
 *       submax = logits - logits_max；exp_logits = exp(submax)；local_sum_exp = sum_vocab(exp_logits)。
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_mlp_chunk_sum_exp.h"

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

    // 2. 构造输入与输出：logits [2, 128], logits_max [2]
    int64_t bs = 2;
    int64_t vocabSize = 128;
    int64_t splitNum = 2;
    std::vector<int64_t> logitsShape = {bs, vocabSize};
    std::vector<int64_t> logitsMaxShape = {bs};
    std::vector<int64_t> localSumExpShape = {bs};
    std::vector<int64_t> logitsSubmaxShape = {bs, vocabSize};
    std::vector<int64_t> expLogitsShape = {bs, vocabSize};

    void* logitsDeviceAddr = nullptr;
    void* logitsMaxDeviceAddr = nullptr;
    void* localSumExpDeviceAddr = nullptr;
    void* logitsSubmaxDeviceAddr = nullptr;
    void* expLogitsDeviceAddr = nullptr;
    aclTensor* logits = nullptr;
    aclTensor* logitsMax = nullptr;
    aclTensor* localSumExp = nullptr;
    aclTensor* logitsSubmax = nullptr;
    aclTensor* expLogits = nullptr;

    std::vector<float> logitsHostData(GetShapeSize(logitsShape), 0.5f);
    std::vector<float> logitsMaxHostData(GetShapeSize(logitsMaxShape), 1.0f);
    std::vector<float> localSumExpHostData(GetShapeSize(localSumExpShape), 0.0f);
    std::vector<float> logitsSubmaxHostData(GetShapeSize(logitsSubmaxShape), 0.0f);
    std::vector<float> expLogitsHostData(GetShapeSize(expLogitsShape), 0.0f);

    ret = CreateAclTensor(logitsHostData, logitsShape, &logitsDeviceAddr, aclDataType::ACL_FLOAT, &logits);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(logitsMaxHostData, logitsMaxShape, &logitsMaxDeviceAddr, aclDataType::ACL_FLOAT, &logitsMax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(localSumExpHostData, localSumExpShape, &localSumExpDeviceAddr, aclDataType::ACL_FLOAT,
                          &localSumExp);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(logitsSubmaxHostData, logitsSubmaxShape, &logitsSubmaxDeviceAddr, aclDataType::ACL_FLOAT,
                          &logitsSubmax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expLogitsHostData, expLogitsShape, &expLogitsDeviceAddr, aclDataType::ACL_FLOAT, &expLogits);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用 aclnnMlpChunkSumExp 两段式接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnMlpChunkSumExpGetWorkspaceSize(logits, logitsMax, bs, vocabSize, splitNum, localSumExp, logitsSubmax,
                                              expLogits, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnMlpChunkSumExp(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMlpChunkSumExp failed. ERROR: %d\n", ret); return ret);

    // 4. 同步等待任务结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出结果
    auto localSumExpSize = GetShapeSize(localSumExpShape);
    std::vector<float> resultData(localSumExpSize, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), localSumExpDeviceAddr,
                      localSumExpSize * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < localSumExpSize; i++) {
        LOG_PRINT("local_sum_exp[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. 释放资源
    aclDestroyTensor(logits);
    aclDestroyTensor(logitsMax);
    aclDestroyTensor(localSumExp);
    aclDestroyTensor(logitsSubmax);
    aclDestroyTensor(expLogits);
    aclrtFree(logitsDeviceAddr);
    aclrtFree(logitsMaxDeviceAddr);
    aclrtFree(localSumExpDeviceAddr);
    aclrtFree(logitsSubmaxDeviceAddr);
    aclrtFree(expLogitsDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
