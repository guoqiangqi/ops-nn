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
#include <cmath>
#include <algorithm>
#include "acl/acl.h"
#include "aclnnop/aclnn_apply_top_k_top_p.h"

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
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 单TopP场景：batch > 核数, topk=None, topp>=0.9, 尾轴>10000
    const int64_t batchSize = 32;
    const int64_t vocabSize = 10240;
    const float pValue = 0.95f;

    std::vector<int64_t> logitsShape = {batchSize, vocabSize};
    std::vector<int64_t> pShape = {batchSize};
    std::vector<int64_t> outShape = {batchSize, vocabSize};

    // 构造logits：每个batch用不同的偏移产生差异化的概率分布
    std::vector<float> logitsHostData(batchSize * vocabSize);
    for (int64_t b = 0; b < batchSize; b++) {
        for (int64_t v = 0; v < vocabSize; v++) {
            logitsHostData[b * vocabSize + v] = static_cast<float>(v + b) * 0.01f;
        }
    }

    // 构造p：每个batch的top-p阈值
    std::vector<float> pHostData(batchSize, pValue);

    std::vector<float> outHostData(batchSize * vocabSize, 0);

    void* logitsDeviceAddr = nullptr;
    void* pDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* logits = nullptr;
    aclTensor* p = nullptr;
    aclTensor* out = nullptr;

    ret = CreateAclTensor(logitsHostData, logitsShape, &logitsDeviceAddr, aclDataType::ACL_FLOAT, &logits);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(pHostData, pShape, &pDeviceAddr, aclDataType::ACL_FLOAT, &p);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 单TopP：k传nullptr
    ret = aclnnApplyTopKTopPGetWorkspaceSize(logits, p, nullptr, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyTopKTopPGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnApplyTopKTopP(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyTopKTopP failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 将结果拷回host并统计非-inf的个数
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                      size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    int32_t negInfCount = 0;
    int32_t nonNegInfCount = 0;
    for (int64_t i = 0; i < size; i++) {
        if (std::isinf(resultData[i]) && resultData[i] < 0) {
            negInfCount++;
        } else {
            nonNegInfCount++;
        }
    }
    LOG_PRINT("batchSize=%ld, vocabSize=%ld, p=%f\n", batchSize, vocabSize, pValue);
    LOG_PRINT("total=%ld, non-inf count=%d, -inf count=%d\n", size, nonNegInfCount, negInfCount);

    // 打印前几个batch中非-inf的元素
    for (int64_t b = 0; b < std::min(batchSize, (int64_t)2); b++) {
        LOG_PRINT("batch %ld non-inf values: ", b);
        int32_t cnt = 0;
        for (int64_t v = 0; v < vocabSize && cnt < 10; v++) {
            float val = resultData[b * vocabSize + v];
            if (!(std::isinf(val) && val < 0)) {
                LOG_PRINT("%.4f ", val);
                cnt++;
            }
        }
        LOG_PRINT("\n");
    }

    aclDestroyTensor(logits);
    aclDestroyTensor(p);
    aclDestroyTensor(out);

    aclrtFree(logitsDeviceAddr);
    aclrtFree(pDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
