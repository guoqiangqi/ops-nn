/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_ctc_loss_v3_grad.cpp
 * \brief
 */

#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_ctc_loss_backward.h"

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
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_BAD_ALLOC);
    return ACL_SUCCESS;
}

std::vector<float> BuildLogProbsData(int64_t size)
{
    std::vector<float> hostData(size);
    for (int64_t i = 0; i < size; i++) {
        hostData[i] = -1.0f - static_cast<float>(i % 5) * 0.2f;
    }
    return hostData;
}

std::vector<float> BuildLogAlphaData(const std::vector<int64_t>& shape, const std::vector<int64_t>& targetLengths)
{
    const float negInfinity = -99999.0f;
    std::vector<float> hostData(GetShapeSize(shape), negInfinity);
    int64_t batchSize = shape[0];
    int64_t timeSize = shape[1];
    int64_t alphaSize = shape[2];
    for (int64_t batch = 0; batch < batchSize; batch++) {
        int64_t effectiveAlphaSize = 2 * targetLengths[batch] + 1;
        for (int64_t time = 0; time < timeSize; time++) {
            for (int64_t alpha = 0; alpha < effectiveAlphaSize && alpha < alphaSize; alpha++) {
                int64_t offset = (batch * timeSize + time) * alphaSize + alpha;
                hostData[offset] = -1.0f - 0.1f * static_cast<float>(batch + time + alpha);
            }
        }
    }
    return hostData;
}

int RunCtcLossBackward(aclTensor* gradOut, aclTensor* logProbs, aclTensor* targets, aclIntArray* inputLengths,
                       aclIntArray* targetLengths, aclTensor* negLogLikelihood, aclTensor* logAlpha, aclTensor* grad,
                       void* gradDeviceAddr, const std::vector<int64_t>& gradShape, aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnCtcLossBackwardGetWorkspaceSize(gradOut, logProbs, targets, inputLengths, targetLengths,
                                                    negLogLikelihood, logAlpha, 0, false, grad, &workspaceSize,
                                                    &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCtcLossBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate ctc loss backward workspace failed. ERROR: %d\n", ret);
                  return ret);
    }

    ret = aclnnCtcLossBackward(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCtcLossBackward failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtSynchronizeStream after aclnnCtcLossBackward failed. ERROR: %d\n", ret);
              return ret);

    auto size = GetShapeSize(gradShape);
    std::vector<float> resultData(size, 0.0f);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), gradDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy grad from device to host failed. ERROR: %d\n", ret); return ret);

    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("grad result[%ld] is: %f\n", i, resultData[i]);
    }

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

    std::vector<int64_t> gradOutShape = {4};
    std::vector<int64_t> logProbsShape = {12, 4, 5};
    std::vector<int64_t> targetsShape = {4, 7};
    std::vector<int64_t> negLogLikelihoodShape = {4};
    std::vector<int64_t> logAlphaShape = {4, 12, 11};
    std::vector<int64_t> gradShape = {12, 4, 5};
    std::vector<int64_t> inputLengthsData = {10, 10, 10, 10};
    std::vector<int64_t> targetLengthsData = {2, 3, 1, 5};

    void* gradOutDeviceAddr = nullptr;
    void* logProbsDeviceAddr = nullptr;
    void* targetsDeviceAddr = nullptr;
    void* negLogLikelihoodDeviceAddr = nullptr;
    void* logAlphaDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    aclTensor* gradOut = nullptr;
    aclTensor* logProbs = nullptr;
    aclTensor* targets = nullptr;
    aclTensor* negLogLikelihood = nullptr;
    aclTensor* logAlpha = nullptr;
    aclTensor* grad = nullptr;
    aclIntArray* inputLengths = nullptr;
    aclIntArray* targetLengths = nullptr;

    std::vector<float> gradOutHostData = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> logProbsHostData = BuildLogProbsData(GetShapeSize(logProbsShape));
    std::vector<int64_t> targetsHostData = {1, 2, 1, 1, 2, 4, 1, 2, 2, 2, 2, 2, 2, 3,
                                            4, 2, 1, 4, 3, 1, 4, 4, 1, 4, 2, 2, 2, 3};
    std::vector<float> negLogLikelihoodHostData = {10.0f, 11.0f, 12.0f, 13.0f};
    std::vector<float> logAlphaHostData = BuildLogAlphaData(logAlphaShape, targetLengthsData);
    std::vector<float> gradHostData(GetShapeSize(gradShape), 0.0f);

    ret = CreateAclTensor(gradOutHostData, gradOutShape, &gradOutDeviceAddr, aclDataType::ACL_FLOAT, &gradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(logProbsHostData, logProbsShape, &logProbsDeviceAddr, aclDataType::ACL_FLOAT, &logProbs);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(targetsHostData, targetsShape, &targetsDeviceAddr, aclDataType::ACL_INT64, &targets);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(negLogLikelihoodHostData, negLogLikelihoodShape, &negLogLikelihoodDeviceAddr,
                          aclDataType::ACL_FLOAT, &negLogLikelihood);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(logAlphaHostData, logAlphaShape, &logAlphaDeviceAddr, aclDataType::ACL_FLOAT, &logAlpha);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradHostData, gradShape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    const int DATA_SIZE = 4;
    inputLengths = aclCreateIntArray(inputLengthsData.data(), DATA_SIZE);
    CHECK_RET(inputLengths != nullptr, return ACL_ERROR_BAD_ALLOC);
    targetLengths = aclCreateIntArray(targetLengthsData.data(), DATA_SIZE);
    CHECK_RET(targetLengths != nullptr, return ACL_ERROR_BAD_ALLOC);

    ret = RunCtcLossBackward(gradOut, logProbs, targets, inputLengths, targetLengths, negLogLikelihood, logAlpha, grad,
                             gradDeviceAddr, gradShape, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclDestroyTensor(gradOut);
    aclDestroyTensor(logProbs);
    aclDestroyTensor(targets);
    aclDestroyTensor(negLogLikelihood);
    aclDestroyTensor(logAlpha);
    aclDestroyTensor(grad);
    aclDestroyIntArray(inputLengths);
    aclDestroyIntArray(targetLengths);

    aclrtFree(gradOutDeviceAddr);
    aclrtFree(logProbsDeviceAddr);
    aclrtFree(targetsDeviceAddr);
    aclrtFree(negLogLikelihoodDeviceAddr);
    aclrtFree(logAlphaDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ACL_SUCCESS;
}
