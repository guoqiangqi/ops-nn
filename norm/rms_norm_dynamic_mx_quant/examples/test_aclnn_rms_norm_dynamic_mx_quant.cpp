/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file test_aclnn_rms_norm_dynamic_mx_quant.cpp
 * \brief ACLNN Test Example for RmsNormDynamicMxQuant Operator
 * 
 * Operator: RmsNormDynamicMxQuant
 * Description: Performs RMS normalization with dynamic MX quantization
 * 
 * Inputs:
 *   - x: Input tensor (FP16/BF16)
 *   - gamma: Scale tensor (FP16/BF16/FP32)
 *   - beta: Bias tensor (optional, FP16/BF16/FP32)
 * 
 * Outputs:
 *   - y: Quantized output (FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2)
 *   - mxscale: MX scale tensor (FLOAT8_E8M0)
 *   - rstd: RMS reciprocal std (FLOAT)
 * 
 * Attributes:
 *   - epsilon: Small constant for numerical stability (default: 1e-6)
 *   - scale_alg: Quantization algorithm (0: OCP, 1: CUSTOM_NV)
 *   - round_mode: Rounding mode ("rint", "round", "floor", "ceil", "trunc")
 *   - dst_type: Output data type (default: 40 for FLOAT4_E2M1)
 *   - output_rstd: Whether to output rstd
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_rms_norm_dynamic_mx_quant.h"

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

// Data type constants for dst_type attribute
#define GE_DT_FLOAT4_E2M1 40
#define GE_DT_FLOAT4_E1M2 41
#define GE_DT_FLOAT8_E4M3FN 36
#define GE_DT_FLOAT8_E5M2 35

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

bool CheckHardwareSupport()
{
    const char* socName = aclrtGetSocName();
    if (socName == nullptr) {
        LOG_PRINT("Warning: Cannot get SOC name, skip hardware check\n");
        return true;
    }

    LOG_PRINT("Current SOC: %s\n", socName);

    // This operator only supports Ascend950
    if (strstr(socName, "Ascend950") != nullptr || strstr(socName, "ascend950") != nullptr) {
        return true;
    }

    LOG_PRINT("Warning: This operator only supports Ascend950, current SOC '%s' is not supported. Skip test.\n", socName);
    return false;
}
int Init(int32_t deviceId, aclrtStream* stream)
{
    // Initialize ACL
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

void Finalize(int32_t deviceId, aclrtStream stream)
{
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
}

int main()
{
    // 1. Initialize device and stream
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
	
	if (!CheckHardwareSupport()) {
        LOG_PRINT("\n=== Test SKIPPED (hardware not supported) ===\n");
        Finalize(deviceId, stream);
        return 0;
    }

    // 2. Define tensor shapes
    // Input shape: [batch_size, hidden_size]
    int64_t batchSize = 2;
    int64_t hiddenSize = 64;
    std::vector<int64_t> xShape = {batchSize, hiddenSize};
    std::vector<int64_t> gammaShape = {hiddenSize};
    std::vector<int64_t> yShape = {batchSize, hiddenSize};
    
    // MX scale shape: [batchSize, ceil(hiddenSize/32), 2]
    int64_t mxBlockNum = (hiddenSize + 31) / 32;
    int64_t mxscaleDim = (mxBlockNum + 1) / 2;
    std::vector<int64_t> mxscaleShape = {batchSize, mxscaleDim, 2};
    std::vector<int64_t> rstdShape = {batchSize};

    // 3. Allocate device memory pointers
    void* xDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    void* rstdDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;

    aclTensor* x = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* y = nullptr;
    aclTensor* mxscale = nullptr;
    aclTensor* rstd = nullptr;

    // 4. Initialize host data
    // Use FP16 values (1.0 in FP16 = 0x3C00)
    std::vector<uint16_t> xHostData(batchSize * hiddenSize, 0x3C00);
    std::vector<uint16_t> gammaHostData(hiddenSize, 0x3C00);
    std::vector<uint8_t> yHostData(batchSize * hiddenSize, 0);
    std::vector<uint8_t> mxscaleHostData(GetShapeSize(mxscaleShape), 0);
    std::vector<float> rstdHostData(batchSize, 0.0f);

    // 5. Operator attributes
    double epsilon = 1e-6;
    int64_t scaleAlg = 0;  // OCP algorithm
    char* roundMode = const_cast<char*>("rint");
    int64_t dstType = GE_DT_FLOAT8_E4M3FN;
    bool outputRstd = true;

    LOG_PRINT("RmsNormDynamicMxQuant Test\n");
    LOG_PRINT("Input shape: [%ld, %ld]\n", batchSize, hiddenSize);
    LOG_PRINT("MX block num: %ld, MX scale dim: %ld\n", mxBlockNum, mxscaleDim);

    // 6. Create input tensors (FP16)
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, 
              Finalize(deviceId, stream); return ret);

    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, 
              aclDestroyTensor(x); aclrtFree(xDeviceAddr); 
              Finalize(deviceId, stream); return ret);

    // 7. Create output tensors
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y);
    CHECK_RET(ret == ACL_SUCCESS, 
              aclDestroyTensor(x); aclDestroyTensor(gamma);
              aclrtFree(xDeviceAddr); aclrtFree(gammaDeviceAddr);
              Finalize(deviceId, stream); return ret);

    ret = CreateAclTensor(mxscaleHostData, mxscaleShape, &mxscaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale);
    CHECK_RET(ret == ACL_SUCCESS, 
              aclDestroyTensor(x); aclDestroyTensor(gamma); aclDestroyTensor(y);
              aclrtFree(xDeviceAddr); aclrtFree(gammaDeviceAddr); aclrtFree(yDeviceAddr);
              Finalize(deviceId, stream); return ret);

    ret = CreateAclTensor(rstdHostData, rstdShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);
    CHECK_RET(ret == ACL_SUCCESS, 
              aclDestroyTensor(x); aclDestroyTensor(gamma); aclDestroyTensor(y); aclDestroyTensor(mxscale);
              aclrtFree(xDeviceAddr); aclrtFree(gammaDeviceAddr); aclrtFree(yDeviceAddr); aclrtFree(mxscaleDeviceAddr);
              Finalize(deviceId, stream); return ret);

    // 8. Get workspace size (first stage)
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnRmsNormDynamicMxQuantGetWorkspaceSize(
        x, gamma, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd, 
        y, mxscale, rstd, &workspaceSize, &executor);

    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnRmsNormDynamicMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
        goto CLEANUP;
    }

    LOG_PRINT("Workspace size: %lu bytes\n", workspaceSize);

    // 9. Allocate workspace if needed
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("Allocate workspace failed. ERROR: %d\n", ret);
            goto CLEANUP;
        }
    }

    // 10. Execute operator (second stage)
    ret = aclnnRmsNormDynamicMxQuant(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnRmsNormDynamicMxQuant failed. ERROR: %d\n", ret);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        goto CLEANUP;
    }

    // 11. Synchronize stream
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        goto CLEANUP;
    }

    // 12. Copy results back to host
    {
        auto size = GetShapeSize(yShape);
        std::vector<uint8_t> yResult(size, 0);
        ret = aclrtMemcpy(
            yResult.data(), yResult.size() * sizeof(uint8_t), yDeviceAddr, size * sizeof(uint8_t),
            ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, 
                  LOG_PRINT("Copy y failed. ERROR: %d\n", ret);
                  if (workspaceAddr) aclrtFree(workspaceAddr); goto CLEANUP);

        LOG_PRINT("Output y (first 10 values):\n");
        for (int64_t i = 0; i < std::min(size, (int64_t)10); i++) {
            LOG_PRINT("  y[%ld] = 0x%02x\n", i, yResult[i]);
        }

        size = GetShapeSize(mxscaleShape);
        std::vector<uint8_t> mxscaleResult(size, 0);
        ret = aclrtMemcpy(
            mxscaleResult.data(), mxscaleResult.size() * sizeof(uint8_t), mxscaleDeviceAddr, 
            size * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, 
                  LOG_PRINT("Copy mxscale failed. ERROR: %d\n", ret);
                  if (workspaceAddr) aclrtFree(workspaceAddr); goto CLEANUP);

        LOG_PRINT("MX scale values (first 10):\n");
        for (int64_t i = 0; i < std::min(size, (int64_t)10); i++) {
            LOG_PRINT("  mxscale[%ld] = 0x%02x\n", i, mxscaleResult[i]);
        }

        size = GetShapeSize(rstdShape);
        std::vector<float> rstdResult(size, 0.0f);
        ret = aclrtMemcpy(
            rstdResult.data(), rstdResult.size() * sizeof(float), rstdDeviceAddr, 
            size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, 
                  LOG_PRINT("Copy rstd failed. ERROR: %d\n", ret);
                  if (workspaceAddr) aclrtFree(workspaceAddr); goto CLEANUP);

        LOG_PRINT("Rstd values:\n");
        for (int64_t i = 0; i < size; i++) {
            LOG_PRINT("  rstd[%ld] = %f\n", i, rstdResult[i]);
        }
    }

    LOG_PRINT("\n=== Test PASSED ===\n");

    if (workspaceAddr) aclrtFree(workspaceAddr);

CLEANUP:
    // 13. Release resources
    (void)aclDestroyTensor(x);
    (void)aclDestroyTensor(gamma);
    (void)aclDestroyTensor(y);
    (void)aclDestroyTensor(mxscale);
    (void)aclDestroyTensor(rstd);
    
    aclrtFree(xDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(mxscaleDeviceAddr);
    aclrtFree(rstdDeviceAddr);

    Finalize(deviceId, stream);
    return 0;
}
