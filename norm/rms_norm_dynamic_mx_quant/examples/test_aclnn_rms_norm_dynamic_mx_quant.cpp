/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_rms_norm_dynamic_mx_quant.cpp
 * \brief aclnn example for RmsNormDynamicMxQuant operator with multiple test cases.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>
#include <string>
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
        fflush(stdout);                 \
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

int CreateTensor(const std::vector<int64_t>& shape, aclDataType dataType,
    void** deviceAddr, aclTensor** tensor)
{
    int64_t size = GetShapeSize(shape) * ((dataType == ACL_FLOAT) ? 4 : 2);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemset(*deviceAddr, size, 0, size);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemset failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

struct TestCase {
    const char* name;
    int64_t numRows;
    int64_t numCols;
    aclDataType inputDtype;
    int64_t dstType;  // 35=FP8_E5M2, 36=FP8_E4M3FN, 40=FP4_E2M1, 41=FP4_E1M2
    int64_t quantAlg;
    bool useBeta;
    bool useRstd;
};

int RunTestCase(const TestCase& tc)
{
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("Test Case: %s\n", tc.name);
    LOG_PRINT("Shape: [%ld, %ld], Input dtype: %s, dst_type: %ld, quant_alg: %ld\n",
              tc.numRows, tc.numCols,
              tc.inputDtype == ACL_BF16 ? "bf16" : (tc.inputDtype == ACL_FLOAT16 ? "fp16" : "fp32"),
              tc.dstType, tc.quantAlg);
    LOG_PRINT("Use beta: %s, Use rstd: %s\n", tc.useBeta ? "yes" : "no", tc.useRstd ? "yes" : "no");
    LOG_PRINT("----------------------------------------\n");

    double epsilon = 1e-6;
    const char* roundMode = "rint";
    
    int64_t scaleNum = ((tc.numCols + 31) / 32);
    int64_t scaleDim = ((scaleNum + 1) / 2) * 2;
    
    aclDataType yDtype, mxscaleDtype;
    switch (tc.dstType) {
        case 35: yDtype = ACL_FLOAT8_E5M2; break;
        case 36: yDtype = ACL_FLOAT8_E4M3FN; break;
        case 40: yDtype = ACL_FLOAT4_E2M1; break;
        case 41: yDtype = ACL_FLOAT4_E1M2; break;
        default: yDtype = ACL_FLOAT8_E4M3FN;
    }
    mxscaleDtype = ACL_FLOAT8_E8M0;

    std::vector<int64_t> xShape = {tc.numRows, tc.numCols};
    std::vector<int64_t> gammaShape = {tc.numCols};
    std::vector<int64_t> yShape = {tc.numRows, tc.numCols};
    std::vector<int64_t> mxscaleShape = {tc.numRows, scaleDim};
    std::vector<int64_t> rstdShape = {tc.numRows};

    void *x1Device = nullptr, *gammaDevice = nullptr, *betaDevice = nullptr;
    void *yDevice = nullptr, *mxscaleDevice = nullptr, *rstdDevice = nullptr;
    aclTensor *x1Tensor = nullptr, *gammaTensor = nullptr, *betaTensor = nullptr;
    aclTensor *yTensor = nullptr, *mxscaleTensor = nullptr, *rstdTensor = nullptr;

    CreateTensor(xShape, tc.inputDtype, &x1Device, &x1Tensor);
    CreateTensor(gammaShape, tc.inputDtype, &gammaDevice, &gammaTensor);
    if (tc.useBeta) {
        CreateTensor(gammaShape, tc.inputDtype, &betaDevice, &betaTensor);
    }
    CreateTensor(yShape, yDtype, &yDevice, &yTensor);
    CreateTensor(mxscaleShape, mxscaleDtype, &mxscaleDevice, &mxscaleTensor);
    if (tc.useRstd) {
        CreateTensor(rstdShape, ACL_FLOAT, &rstdDevice, &rstdTensor);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    auto ret = aclnnRmsNormDynamicMxQuantGetWorkspaceSize(
        x1Tensor, gammaTensor, tc.useBeta ? betaTensor : nullptr,
        epsilon, tc.dstType, tc.quantAlg, const_cast<char*>(roundMode),
        yTensor, mxscaleTensor, tc.useRstd ? rstdTensor : nullptr,
        &workspaceSize, &executor);
    
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("❌ GetWorkspaceSize failed. ERROR: %d\n", ret);
        return -1;
    }
    LOG_PRINT("✓ workspaceSize = %lu\n", workspaceSize);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnRmsNormDynamicMxQuant(workspace, workspaceSize, executor, 0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("❌ RmsNorm execution failed. ERROR: %d\n", ret);
        return -1;
    }
    
    ret = aclrtSynchronizeStream(0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("❌ Stream sync failed. ERROR: %d\n", ret);
        return -1;
    }

    LOG_PRINT("✓ Operator execution completed successfully.\n");

    // Cleanup
    aclrtFree(x1Device);
    aclrtFree(gammaDevice);
    if (tc.useBeta) aclrtFree(betaDevice);
    aclrtFree(yDevice);
    aclrtFree(mxscaleDevice);
    if (tc.useRstd) aclrtFree(rstdDevice);
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(x1Tensor);
    aclDestroyTensor(gammaTensor);
    if (tc.useBeta) aclDestroyTensor(betaTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(mxscaleTensor);
    if (tc.useRstd) aclDestroyTensor(rstdTensor);

    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n");
    LOG_PRINT("╔════════════════════════════════════════════════════════════╗\n");
    LOG_PRINT("║   RmsNormDynamicMxQuant Multi-Test Suite                   ║\n");
    LOG_PRINT("╚════════════════════════════════════════════════════════════╝\n");

    // Define test cases
    TestCase testCases[] = {
        // TC1: Basic FP16 + FP8_E5M2
        {"TC01_FP16_FP8E5M2_Basic", 2, 128, ACL_FLOAT16, 35, 0, false, false},
        
        // TC2: BF16 + FP8_E4M3FN with beta and rstd
        {"TC02_BF16_FP8E4M3_WithBetaRstd", 4, 256, ACL_BF16, 36, 0, true, true},
        
        // TC3: FP32 + FP4_E2M1 (different output type)
        {"TC03_FP32_FP4E2M1", 2, 128, ACL_FLOAT, 40, 0, false, false},
        
        // TC4: Large shape with FP16
        {"TC04_FP16_LargeShape", 8, 512, ACL_FLOAT16, 35, 0, true, false},
        
        // TC5: quant_alg=1 (ceil exponent) with FP8_E4M3FN
        {"TC05_BF16_FP8E4M3_CeilExp", 4, 256, ACL_BF16, 36, 1, false, true},
        
        // TC6: FP4_E1M2 with beta
        {"TC06_FP16_FP4E1M2_WithBeta", 2, 128, ACL_FLOAT16, 41, 0, true, false},
        
        // TC7: Small shape FP32
        {"TC07_FP32_SmallShape", 1, 64, ACL_FLOAT, 35, 0, false, true},
    };

    int totalTests = sizeof(testCases) / sizeof(testCases[0]);
    int passedTests = 0;
    int failedTests = 0;

    for (int i = 0; i < totalTests; i++) {
        int result = RunTestCase(testCases[i]);
        if (result == 0) {
            passedTests++;
        } else {
            failedTests++;
        }
    }

    LOG_PRINT("\n========================================\n");
    LOG_PRINT("Test Summary:\n");
    LOG_PRINT("  Total:  %d\n", totalTests);
    LOG_PRINT("  Passed: %d ✓\n", passedTests);
    LOG_PRINT("  Failed: %d %s\n", failedTests, failedTests > 0 ? "❌" : "");
    LOG_PRINT("========================================\n");

    return failedTests > 0 ? 1 : 0;
}
