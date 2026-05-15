/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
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
#include "acl/acl.h"
#include "aclnn_layer_norm_grad.h"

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

void PrintOutResult(std::vector<int64_t>& ndShape, std::vector<int64_t>& dShape,
                    void** dxDeviceAddr, void** dgammaDeviceAddr, void** dbetaDeviceAddr,
                    const std::vector<float>& dyHostData, const std::vector<float>& xHostData,
                    const std::vector<float>& gammaHostData, const std::vector<float>& meanHostData,
                    const std::vector<float>& rstdHostData, int64_t N, int64_t D)
{
    int64_t k = 3;
    int64_t numPrint = std::min(k, N);
    int64_t numPrintD = std::min(k, D);

    std::vector<float> dxResult(numPrint * D, 0);
    std::vector<float> dgammaResult(D, 0);
    std::vector<float> dbetaResult(D, 0);

    auto ret = aclrtMemcpy(dxResult.data(), dxResult.size() * sizeof(float), *dxDeviceAddr,
                           numPrint * D * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dx result failed. ERROR: %d\n", ret); return);

    ret = aclrtMemcpy(dgammaResult.data(), dgammaResult.size() * sizeof(float), *dgammaDeviceAddr,
                      D * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dgamma result failed. ERROR: %d\n", ret); return);

    ret = aclrtMemcpy(dbetaResult.data(), dbetaResult.size() * sizeof(float), *dbetaDeviceAddr,
                      D * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy dbeta result failed. ERROR: %d\n", ret); return);

    LOG_PRINT("Notice: Only printing the first %ld rows and %ld cols.\n", numPrint, numPrintD);
    for (int64_t i = 0; i < numPrint; i++) {
        for (int64_t j = 0; j < numPrintD; j++) {
            float dyVal = dyHostData[i * D + j];
            float xVal = xHostData[i * D + j];
            float meanVal = meanHostData[i];
            float rstdVal = rstdHostData[i];
            float gammaVal = gammaHostData[j];
            float xhat = (xVal - meanVal) * rstdVal;
            float dxhat = dyVal * gammaVal;

            float ds = 0.0f;
            float db = 0.0f;
            for (int64_t jj = 0; jj < D; jj++) {
                float xx = xHostData[i * D + jj];
                float dd = dyHostData[i * D + jj];
                float xh = (xx - meanVal) * rstdVal;
                float dxh = dd * gammaHostData[jj];
                ds += dxh * xh;
                db += dxh;
            }
            float expectedDx = rstdVal * (dxhat - (db + ds * xhat) / static_cast<float>(D));
            LOG_PRINT("layer_norm_grad dx[%ld,%ld]=%f, expected=%f\n", i, j, dxResult[i * D + j], expectedDx);
        }
    }
    for (int64_t j = 0; j < numPrintD; j++) {
        float expectedDgamma = 0.0f;
        float expectedDbeta = 0.0f;
        for (int64_t i = 0; i < N; i++) {
            float xVal2 = xHostData[i * D + j];
            float dyVal2 = dyHostData[i * D + j];
            float meanVal2 = meanHostData[i];
            float rstdVal2 = rstdHostData[i];
            float xhat2 = (xVal2 - meanVal2) * rstdVal2;
            expectedDgamma += dyVal2 * xhat2;
            expectedDbeta += dyVal2;
        }
        LOG_PRINT("layer_norm_grad dgamma[%ld]=%f, expected=%f\n", j, dgammaResult[j], expectedDgamma);
        LOG_PRINT("layer_norm_grad dbeta[%ld]=%f, expected=%f\n", j, dbetaResult[j], expectedDbeta);
    }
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
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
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

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int64_t N = 4;
    int64_t D = 8;
    float eps = 1e-5f;

    // Generate simple test data
    std::vector<int64_t> ndShape = {N, D};
    std::vector<int64_t> dShape = {D};
    std::vector<int64_t> nShape = {N};

    std::vector<float> xHostData(N * D);
    std::vector<float> dyHostData(N * D);
    std::vector<float> gammaHostData(D);
    std::vector<float> meanHostData(N);
    std::vector<float> rstdHostData(N);

    for (int64_t i = 0; i < N; i++) {
        float sum = 0.0f;
        float sumSq = 0.0f;
        for (int64_t j = 0; j < D; j++) {
            float val = static_cast<float>((i * D + j) % 7 - 3) * 0.5f;
            xHostData[i * D + j] = val;
            dyHostData[i * D + j] = static_cast<float>((j % 3) - 1) * 0.5f;
            sum += val;
            sumSq += val * val;
        }
        float mean = sum / static_cast<float>(D);
        float var = sumSq / static_cast<float>(D) - mean * mean;
        meanHostData[i] = mean;
        rstdHostData[i] = 1.0f / std::sqrt(var + eps);
    }
    for (int64_t j = 0; j < D; j++) {
        gammaHostData[j] = 0.5f + static_cast<float>(j) * 0.1f;
    }

    // Output buffers
    std::vector<float> dxHostData(N * D, 0.0f);
    std::vector<float> dgammaHostData(D, 0.0f);
    std::vector<float> dbetaHostData(D, 0.0f);

    // Input: dy
    aclTensor* dy = nullptr;
    void* dyDeviceAddr = nullptr;
    ret = CreateAclTensor(dyHostData, ndShape, &dyDeviceAddr, aclDataType::ACL_FLOAT, &dy);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Input: x
    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    ret = CreateAclTensor(xHostData, ndShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Input: gamma
    aclTensor* gamma = nullptr;
    void* gammaDeviceAddr = nullptr;
    ret = CreateAclTensor(gammaHostData, dShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Input: mean
    aclTensor* mean = nullptr;
    void* meanDeviceAddr = nullptr;
    ret = CreateAclTensor(meanHostData, nShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Input: rstd
    aclTensor* rstd = nullptr;
    void* rstdDeviceAddr = nullptr;
    ret = CreateAclTensor(rstdHostData, nShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Output: dx
    aclTensor* dx = nullptr;
    void* dxDeviceAddr = nullptr;
    ret = CreateAclTensor(dxHostData, ndShape, &dxDeviceAddr, aclDataType::ACL_FLOAT, &dx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Output: dgamma
    aclTensor* dgamma = nullptr;
    void* dgammaDeviceAddr = nullptr;
    ret = CreateAclTensor(dgammaHostData, dShape, &dgammaDeviceAddr, aclDataType::ACL_FLOAT, &dgamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Output: dbeta
    aclTensor* dbeta = nullptr;
    void* dbetaDeviceAddr = nullptr;
    ret = CreateAclTensor(dbetaHostData, dShape, &dbetaDeviceAddr, aclDataType::ACL_FLOAT, &dbeta);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Call API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    ret = aclnnLayerNormGradGetWorkspaceSize(dy, x, gamma, mean, rstd, dx, dgamma, dbeta, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNormGradGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnLayerNormGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNormGrad failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    PrintOutResult(ndShape, dShape, &dxDeviceAddr, &dgammaDeviceAddr, &dbetaDeviceAddr,
                   dyHostData, xHostData, gammaHostData, meanHostData, rstdHostData, N, D);

    aclDestroyTensor(dy);
    aclDestroyTensor(x);
    aclDestroyTensor(gamma);
    aclDestroyTensor(mean);
    aclDestroyTensor(rstd);
    aclDestroyTensor(dx);
    aclDestroyTensor(dgamma);
    aclDestroyTensor(dbeta);

    aclrtFree(dyDeviceAddr);
    aclrtFree(xDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(meanDeviceAddr);
    aclrtFree(rstdDeviceAddr);
    aclrtFree(dxDeviceAddr);
    aclrtFree(dgammaDeviceAddr);
    aclrtFree(dbetaDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    aclFinalize();

    return 0;
}
