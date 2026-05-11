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
 * technically reviewed for functional accuracy and security.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnn_in_training_update_grad_gamma_beta.h"

#define CHECK_RET(cond, return_expr)     do {                                     if (!(cond)) {                           return_expr;                     }                                } while (0)

#define LOG_PRINT(message, ...)                  do {                                             std::printf(message, ##__VA_ARGS__);     std::fflush(stdout);                     } while (0)

namespace {
constexpr int64_t INPUT_N = 7;
constexpr int64_t INPUT_C = 67;
constexpr int64_t INPUT_H = 1;
constexpr int64_t INPUT_W = 1;
constexpr float TOLERANCE = 1e-5f;
constexpr size_t MAX_MISMATCH_PRINT = 8U;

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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
    aclDataType dataType, aclTensor** tensor)
{
    const auto size = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
        shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    return ACL_SUCCESS;
}

void GenerateInputs(std::vector<float>& resGamma, std::vector<float>& resBeta)
{
    resGamma.resize(INPUT_N * INPUT_C);
    resBeta.resize(INPUT_N * INPUT_C);
    for (int64_t n = 0; n < INPUT_N; ++n) {
        for (int64_t c = 0; c < INPUT_C; ++c) {
            const int64_t idx = n * INPUT_C + c;
            resGamma[idx] = static_cast<float>((idx % 17) - 8) * 0.125f + static_cast<float>(n) * 0.01f;
            resBeta[idx] = static_cast<float>((idx % 23) - 11) * 0.0625f - static_cast<float>(c) * 0.001f;
        }
    }
}

void ComputeGolden(const std::vector<float>& resGamma, const std::vector<float>& resBeta,
    std::vector<float>& pdGamma, std::vector<float>& pdBeta)
{
    pdGamma.assign(INPUT_C, 0.0f);
    pdBeta.assign(INPUT_C, 0.0f);
    for (int64_t n = 0; n < INPUT_N; ++n) {
        for (int64_t c = 0; c < INPUT_C; ++c) {
            const int64_t idx = n * INPUT_C + c;
            pdGamma[c] += resGamma[idx];
            pdBeta[c] += resBeta[idx];
        }
    }
}

int VerifyResult(const std::vector<float>& goldenData, const std::vector<int64_t>& shape, void* deviceAddr,
    const char* name)
{
    const auto size = static_cast<size_t>(GetShapeSize(shape));
    std::vector<float> hostData(size, 0.0f);
    auto ret = aclrtMemcpy(hostData.data(), size * sizeof(float), deviceAddr, size * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy %s from device to host failed. ERROR: %d\n", name, ret); return ret);

    LOG_PRINT("%s shape: [%lld, %lld, %lld, %lld]; input assumptions: N=%lld C=%lld H=%lld W=%lld; reduce axis=N only\n",
        name, static_cast<long long>(shape[0]), static_cast<long long>(shape[1]), static_cast<long long>(shape[2]),
        static_cast<long long>(shape[3]), static_cast<long long>(INPUT_N), static_cast<long long>(INPUT_C),
        static_cast<long long>(INPUT_H), static_cast<long long>(INPUT_W));

    float maxError = 0.0f;
    size_t maxIndex = 0U;
    size_t mismatchCount = 0U;
    for (size_t i = 0; i < size; ++i) {
        const float diff = std::fabs(hostData[i] - goldenData[i]);
        if (diff > maxError) {
            maxError = diff;
            maxIndex = i;
        }
        if (diff > TOLERANCE) {
            if (mismatchCount < MAX_MISMATCH_PRINT) {
                const int64_t c = static_cast<int64_t>(i) % INPUT_C;
                LOG_PRINT("%s mismatch[%zu]: linear=%zu c=%lld expected=%.8f actual=%.8f diff=%.8f\n",
                    name, mismatchCount, i, static_cast<long long>(c), goldenData[i], hostData[i], diff);
            }
            ++mismatchCount;
        }
    }

    LOG_PRINT("%s max error: %.8f at linear=%zu expected=%.8f actual=%.8f; mismatches=%zu/%zu\n",
        name, maxError, maxIndex, goldenData[maxIndex], hostData[maxIndex], mismatchCount, size);
    if (maxError > TOLERANCE) {
        LOG_PRINT("%s precision check failed.\n", name);
        return ACL_ERROR_FAILURE;
    }
    return ACL_SUCCESS;
}
}  // namespace

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> inputShape = {INPUT_N, INPUT_C, 1, 1};
    std::vector<int64_t> outputShape = {1, INPUT_C, 1, 1};
    std::vector<float> resGammaHost;
    std::vector<float> resBetaHost;
    std::vector<float> pdGammaGolden;
    std::vector<float> pdBetaGolden;
    GenerateInputs(resGammaHost, resBetaHost);
    ComputeGolden(resGammaHost, resBetaHost, pdGammaGolden, pdBetaGolden);

    aclTensor* resGamma = nullptr;
    aclTensor* resBeta = nullptr;
    aclTensor* pdGamma = nullptr;
    aclTensor* pdBeta = nullptr;
    void* resGammaDevice = nullptr;
    void* resBetaDevice = nullptr;
    void* pdGammaDevice = nullptr;
    void* pdBetaDevice = nullptr;

    std::vector<float> pdGammaInit(INPUT_C, 0.0f);
    std::vector<float> pdBetaInit(INPUT_C, 0.0f);
    ret = CreateAclTensor(resGammaHost, inputShape, &resGammaDevice, ACL_FLOAT, &resGamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(resBetaHost, inputShape, &resBetaDevice, ACL_FLOAT, &resBeta);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(pdGammaInit, outputShape, &pdGammaDevice, ACL_FLOAT, &pdGamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(pdBetaInit, outputShape, &pdBetaDevice, ACL_FLOAT, &pdBeta);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnINTrainingUpdateGradGammaBetaGetWorkspaceSize(resGamma, resBeta, pdGamma, pdBeta, &workspaceSize,
        &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnINTrainingUpdateGradGammaBetaGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0U) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnINTrainingUpdateGradGammaBeta(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnINTrainingUpdateGradGammaBeta failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    int finalRet = ACL_SUCCESS;
    ret = VerifyResult(pdGammaGolden, outputShape, pdGammaDevice, "pd_gamma");
    if (ret != ACL_SUCCESS) {
        finalRet = ret;
    }
    ret = VerifyResult(pdBetaGolden, outputShape, pdBetaDevice, "pd_beta");
    if (ret != ACL_SUCCESS && finalRet == ACL_SUCCESS) {
        finalRet = ret;
    }
    if (finalRet == ACL_SUCCESS) {
        LOG_PRINT("INTrainingUpdateGradGammaBeta precision PASS\n");
    } else {
        LOG_PRINT("INTrainingUpdateGradGammaBeta precision FAIL\n");
    }

    aclDestroyTensor(resGamma);
    aclDestroyTensor(resBeta);
    aclDestroyTensor(pdGamma);
    aclDestroyTensor(pdBeta);
    aclrtFree(resGammaDevice);
    aclrtFree(resBetaDevice);
    aclrtFree(pdGammaDevice);
    aclrtFree(pdBetaDevice);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return finalRet;
}
