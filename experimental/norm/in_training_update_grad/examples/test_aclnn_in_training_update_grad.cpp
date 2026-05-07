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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file test_aclnn_in_training_update_grad.cpp
 * \brief Two-stage aclnn API smoke test for INTrainingUpdateGrad on Ascend910B.
 *
 * Validates the fp32 path on a small (N, C, H, W) = (2, 4, 4, 4) shape, prints
 * res_gamma / res_beta and compares against a CPU reference for the first
 * (n, c) row.
 */

#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_in_training_update_grad.h"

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

constexpr float EPS = 1e-6f;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t s = 1;
    for (auto v : shape) { s *= v; }
    return s;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D failed: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    constexpr int64_t N = 2;
    constexpr int64_t C = 4;
    constexpr int64_t H = 4;
    constexpr int64_t W = 4;
    const std::vector<int64_t> dyShape = {N, C, H, W};
    const std::vector<int64_t> reduceShape = {N, C, 1, 1};

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int64_t dyNum = GetShapeSize(dyShape);
    int64_t redNum = GetShapeSize(reduceShape);

    std::vector<float> dyHost(dyNum);
    std::vector<float> xHost(dyNum);
    std::vector<float> varHost(redNum);
    std::vector<float> meanHost(redNum);
    for (int64_t i = 0; i < dyNum; ++i) {
        dyHost[i] = 0.01f * static_cast<float>(i % 17) - 0.07f;
        xHost[i]  = 0.05f * static_cast<float>(i % 11) + 1.5f;
    }
    for (int64_t i = 0; i < redNum; ++i) {
        meanHost[i] = 1.7f;
        varHost[i]  = 0.5f + 0.1f * static_cast<float>(i);
    }
    std::vector<float> rgHost(redNum, 0.0f);
    std::vector<float> rbHost(redNum, 0.0f);

    void* dyDev = nullptr;  void* xDev = nullptr;
    void* varDev = nullptr; void* meanDev = nullptr;
    void* rgDev = nullptr;  void* rbDev = nullptr;
    aclTensor* dyT = nullptr;   aclTensor* xT = nullptr;
    aclTensor* varT = nullptr;  aclTensor* meanT = nullptr;
    aclTensor* rgT = nullptr;   aclTensor* rbT = nullptr;

    CreateAclTensor(dyHost,   dyShape,    &dyDev,   aclDataType::ACL_FLOAT, &dyT);
    CreateAclTensor(xHost,    dyShape,    &xDev,    aclDataType::ACL_FLOAT, &xT);
    CreateAclTensor(varHost,  reduceShape, &varDev,  aclDataType::ACL_FLOAT, &varT);
    CreateAclTensor(meanHost, reduceShape, &meanDev, aclDataType::ACL_FLOAT, &meanT);
    CreateAclTensor(rgHost,   reduceShape, &rgDev,   aclDataType::ACL_FLOAT, &rgT);
    CreateAclTensor(rbHost,   reduceShape, &rbDev,   aclDataType::ACL_FLOAT, &rbT);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnInTrainingUpdateGradGetWorkspaceSize(
        dyT, xT, varT, meanT, rgT, rbT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnInTrainingUpdateGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Launch failed: %d\n", ret); return ret);
    aclrtSynchronizeStream(stream);

    aclrtMemcpy(rgHost.data(), redNum * sizeof(float), rgDev, redNum * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(rbHost.data(), redNum * sizeof(float), rbDev, redNum * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);

    LOG_PRINT("res_gamma:");
    for (int64_t i = 0; i < redNum; ++i) { LOG_PRINT(" %.6f", rgHost[i]); }
    LOG_PRINT("\nres_beta:");
    for (int64_t i = 0; i < redNum; ++i) { LOG_PRINT(" %.6f", rbHost[i]); }
    LOG_PRINT("\n");

    // CPU golden for row 0 (n=0, c=0).
    int64_t hw = H * W;
    float invStd = 1.0f / std::sqrt(varHost[0] + EPS);
    float refRg = 0.0f;
    float refRb = 0.0f;
    for (int64_t i = 0; i < hw; ++i) {
        float xn = (xHost[i] - meanHost[0]) * invStd;
        refRg += dyHost[i] * xn;
        refRb += dyHost[i];
    }
    float diffRg = std::abs(rgHost[0] - refRg);
    float diffRb = std::abs(rbHost[0] - refRb);
    LOG_PRINT("row0 ref res_gamma=%.6f res_beta=%.6f diff_rg=%.3e diff_rb=%.3e\n",
              refRg, refRb, diffRg, diffRb);

    aclDestroyTensor(dyT); aclDestroyTensor(xT);
    aclDestroyTensor(varT); aclDestroyTensor(meanT);
    aclDestroyTensor(rgT); aclDestroyTensor(rbT);
    aclrtFree(dyDev); aclrtFree(xDev);
    aclrtFree(varDev); aclrtFree(meanDev);
    aclrtFree(rgDev); aclrtFree(rbDev);
    if (workspaceAddr != nullptr) { aclrtFree(workspaceAddr); }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return (diffRg < 1e-3f && diffRb < 1e-3f) ? 0 : 1;
}
