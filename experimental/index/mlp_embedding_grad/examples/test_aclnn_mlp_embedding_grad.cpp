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
 * @file test_aclnn_mlp_embedding_grad.cpp
 * @brief MlpEmbeddingGrad 算子 aclnn 调用示例
 *
 * 功能：Embedding 前向的稀疏词表反向，按已排序索引将 gradIn 累加回 gradOut：
 *       gradOut[sortedIndex[j]] += gradIn[indice[j]]。
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_mlp_embedding_grad.h"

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

    // 2. 构造输入与输出
    int64_t m = 3;
    int64_t d = 2;
    int64_t numWeights = 4;
    int64_t optZero = 0;
    std::vector<int64_t> indexShape = {m};
    std::vector<int64_t> gradInShape = {m, d};
    std::vector<int64_t> gradOutShape = {numWeights, d};

    void* sortedIndexDeviceAddr = nullptr;
    void* indiceDeviceAddr = nullptr;
    void* gradInDeviceAddr = nullptr;
    void* gradOutDeviceAddr = nullptr;
    aclTensor* sortedIndex = nullptr;
    aclTensor* indice = nullptr;
    aclTensor* gradIn = nullptr;
    aclTensor* gradOut = nullptr;

    std::vector<int32_t> sortedIndexHostData = {0, 0, 2};
    std::vector<int32_t> indiceHostData = {0, 1, 2};
    std::vector<aclFloat16> gradInHostData = {aclFloatToFloat16(1.0f), aclFloatToFloat16(2.0f),
                                              aclFloatToFloat16(3.0f), aclFloatToFloat16(4.0f),
                                              aclFloatToFloat16(5.0f), aclFloatToFloat16(6.0f)};
    std::vector<aclFloat16> gradOutHostData(GetShapeSize(gradOutShape), aclFloatToFloat16(0.0f));

    ret = CreateAclTensor(sortedIndexHostData, indexShape, &sortedIndexDeviceAddr, aclDataType::ACL_INT32,
                          &sortedIndex);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(indiceHostData, indexShape, &indiceDeviceAddr, aclDataType::ACL_INT32, &indice);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradInHostData, gradInShape, &gradInDeviceAddr, aclDataType::ACL_FLOAT16, &gradIn);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradOutHostData, gradOutShape, &gradOutDeviceAddr, aclDataType::ACL_FLOAT16, &gradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用 aclnnMlpEmbeddingGrad 两段式接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnMlpEmbeddingGradGetWorkspaceSize(sortedIndex, indice, gradIn, numWeights, optZero, gradOut,
                                                &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclnnMlpEmbeddingGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMlpEmbeddingGrad failed. ERROR: %d\n", ret); return ret);

    // 4. 同步等待任务结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出结果
    auto gradOutSize = GetShapeSize(gradOutShape);
    std::vector<aclFloat16> resultData(gradOutSize);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), gradOutDeviceAddr,
                      gradOutSize * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < gradOutSize; i++) {
        LOG_PRINT("gradOut[%ld] is: %f\n", i, aclFloat16ToFloat(resultData[i]));
    }

    // 6. 释放资源
    aclDestroyTensor(sortedIndex);
    aclDestroyTensor(indice);
    aclDestroyTensor(gradIn);
    aclDestroyTensor(gradOut);
    aclrtFree(sortedIndexDeviceAddr);
    aclrtFree(indiceDeviceAddr);
    aclrtFree(gradInDeviceAddr);
    aclrtFree(gradOutDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
