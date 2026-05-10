/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_apply_adam_w.cpp
 * \brief Eager (aclnn) runner example for ApplyAdamW (experimental/optim).
 *
 * Runs a simple shape={4,4} test with float32 to verify the operator end-to-end.
 *
 * Inputs (all float32):
 *   var          = 1.0  (shape {4,4})
 *   m            = 0.0  (shape {4,4})
 *   v            = 0.0  (shape {4,4})
 *   beta1_power  = 0.9  (shape {1})
 *   beta2_power  = 0.999 (shape {1})
 *   lr           = 0.001 (shape {1})
 *   weight_decay = 0.01  (shape {1})
 *   beta1        = 0.9   (shape {1})
 *   beta2        = 0.999 (shape {1})
 *   epsilon      = 1e-8  (shape {1})
 *   grad         = 0.5  (shape {4,4})
 *   amsgrad = false, maximize = false
 *
 * Expected results (hand-computed):
 *   m_out   = 0*0.9 + 0.1*0.5 = 0.050000
 *   v_out   = 0*0.999 + 0.001*0.25 = 0.000250
 *   var_t   = 1.0*(1 - 0.001*0.01) = 0.999990
 *   b1p_out = 0.9*0.9 = 0.81,  b2p_out = 0.999*0.999 = 0.998001
 *   denom   = sqrt(0.000250/(1-0.998001)) + 1e-8 ≈ 0.353642
 *   step    = 0.001/(1-0.81) ≈ 0.005263
 *   var_out = 0.999990 - 0.005263*(0.05/0.353642) ≈ 0.999246
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_apply_adam_w.h"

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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> varShape    = {4, 4};
    std::vector<int64_t> scalarShape = {1};
    int64_t elemCount = GetShapeSize(varShape);

    // Host data
    std::vector<float> varData(elemCount,  1.0f);
    std::vector<float> mData(elemCount,    0.0f);
    std::vector<float> vData(elemCount,    0.0f);
    std::vector<float> beta1PowerData = {0.9f};
    std::vector<float> beta2PowerData = {0.999f};
    std::vector<float> lrData         = {0.001f};
    std::vector<float> weightDecayData = {0.01f};
    std::vector<float> beta1Data       = {0.9f};
    std::vector<float> beta2Data       = {0.999f};
    std::vector<float> epsData         = {1e-8f};
    std::vector<float> gradData(elemCount, 0.5f);

    // Device pointers
    void *varDev = nullptr, *mDev = nullptr, *vDev = nullptr;
    void *beta1PowerDev = nullptr, *beta2PowerDev = nullptr;
    void *lrDev = nullptr, *weightDecayDev = nullptr;
    void *beta1Dev = nullptr, *beta2Dev = nullptr, *epsDev = nullptr;
    void *gradDev = nullptr;

    // aclTensor handles
    aclTensor *varTensor = nullptr, *mTensor = nullptr, *vTensor = nullptr;
    aclTensor *beta1PowerTensor = nullptr, *beta2PowerTensor = nullptr;
    aclTensor *lrTensor = nullptr, *weightDecayTensor = nullptr;
    aclTensor *beta1Tensor = nullptr, *beta2Tensor = nullptr, *epsTensor = nullptr;
    aclTensor *gradTensor = nullptr;

    ret = CreateAclTensor(varData,        varShape,    &varDev,         aclDataType::ACL_FLOAT, &varTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mData,          varShape,    &mDev,           aclDataType::ACL_FLOAT, &mTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vData,          varShape,    &vDev,           aclDataType::ACL_FLOAT, &vTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta1PowerData, scalarShape, &beta1PowerDev,  aclDataType::ACL_FLOAT, &beta1PowerTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta2PowerData, scalarShape, &beta2PowerDev,  aclDataType::ACL_FLOAT, &beta2PowerTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(lrData,         scalarShape, &lrDev,          aclDataType::ACL_FLOAT, &lrTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(weightDecayData,scalarShape, &weightDecayDev, aclDataType::ACL_FLOAT, &weightDecayTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta1Data,      scalarShape, &beta1Dev,       aclDataType::ACL_FLOAT, &beta1Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(beta2Data,      scalarShape, &beta2Dev,       aclDataType::ACL_FLOAT, &beta2Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(epsData,        scalarShape, &epsDev,         aclDataType::ACL_FLOAT, &epsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradData,       varShape,    &gradDev,        aclDataType::ACL_FLOAT, &gradTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    bool amsgrad  = false;
    bool maximize = false;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // Phase 1: compute workspace size
    ret = aclnnApplyAdamWGetWorkspaceSize(
        varTensor, mTensor, vTensor,
        beta1PowerTensor, beta2PowerTensor, lrTensor, weightDecayTensor,
        beta1Tensor, beta2Tensor, epsTensor, gradTensor,
        /*maxGradNormOptional=*/nullptr,
        amsgrad, maximize,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnApplyAdamWGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Phase 2: execute
    ret = aclnnApplyAdamW(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnApplyAdamW failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Read back results (in-place: var, m, v updated on device)
    std::vector<float> varResult(elemCount, 0.0f);
    std::vector<float> mResult(elemCount,   0.0f);
    std::vector<float> vResult(elemCount,   0.0f);

    ret = aclrtMemcpy(varResult.data(), elemCount * sizeof(float),
                      varDev, elemCount * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy var failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(mResult.data(), elemCount * sizeof(float),
                      mDev, elemCount * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy m failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(vResult.data(), elemCount * sizeof(float),
                      vDev, elemCount * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy v failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("[var_out] after update (expect ≈ 0.999246):\n");
    for (int64_t i = 0; i < elemCount && i < 4; i++) {
        LOG_PRINT("  var[%ld] = %f\n", i, varResult[i]);
    }
    LOG_PRINT("[m_out] after update (expect ≈ 0.050000):\n");
    for (int64_t i = 0; i < elemCount && i < 4; i++) {
        LOG_PRINT("  m[%ld] = %f\n", i, mResult[i]);
    }
    LOG_PRINT("[v_out] after update (expect ≈ 0.000250):\n");
    for (int64_t i = 0; i < elemCount && i < 4; i++) {
        LOG_PRINT("  v[%ld] = %f\n", i, vResult[i]);
    }

    // Cleanup
    aclDestroyTensor(varTensor);
    aclDestroyTensor(mTensor);
    aclDestroyTensor(vTensor);
    aclDestroyTensor(beta1PowerTensor);
    aclDestroyTensor(beta2PowerTensor);
    aclDestroyTensor(lrTensor);
    aclDestroyTensor(weightDecayTensor);
    aclDestroyTensor(beta1Tensor);
    aclDestroyTensor(beta2Tensor);
    aclDestroyTensor(epsTensor);
    aclDestroyTensor(gradTensor);

    aclrtFree(varDev);
    aclrtFree(mDev);
    aclrtFree(vDev);
    aclrtFree(beta1PowerDev);
    aclrtFree(beta2PowerDev);
    aclrtFree(lrDev);
    aclrtFree(weightDecayDev);
    aclrtFree(beta1Dev);
    aclrtFree(beta2Dev);
    aclrtFree(epsDev);
    aclrtFree(gradDev);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
