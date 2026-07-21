/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnnop/aclnn_fused_adamw.h"
#include <iostream>
#include <vector>
#include <cmath>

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

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr, const char* name)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return );
    LOG_PRINT("====== %s results ======\n", name);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  [%ld] = %f\n", i, resultData[i]);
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

// Reference AdamW computation (same as CUDA kernel)
void referenceAdamW(const std::vector<float>& paramsIn, const std::vector<float>& gradsIn,
                    const std::vector<float>& expAvgsIn, const std::vector<float>& expAvgSqsIn,
                    std::vector<float>& paramsOut, std::vector<float>& gradsOut,
                    std::vector<float>& expAvgsOut, std::vector<float>& expAvgSqsOut,
                    float lr, float beta1, float beta2, float weightDecay, float eps,
                    float gradScale, float stepCount)
{
    size_t n = paramsIn.size();
    paramsOut.resize(n);
    gradsOut.resize(n);
    expAvgsOut.resize(n);
    expAvgSqsOut.resize(n);

    double biasCorrection1 = 1.0 - std::pow(beta1, stepCount);
    double biasCorrection2Sqrt = std::sqrt(1.0 - std::pow(beta2, stepCount));
    double stepSize = lr / biasCorrection1;

    for (size_t i = 0; i < n; i++) {
        double param = paramsIn[i];
        double grad = gradsIn[i];
        double expAvg = expAvgsIn[i];
        double expAvgSq = expAvgSqsIn[i];

        if (gradScale != 0.0f) {
            grad = grad / gradScale;
        }
        double gradToStore = grad;

        if (weightDecay != 0.0) {
            param = param * (1.0 - lr * weightDecay);
        }
        expAvg = beta1 * expAvg + (1.0 - beta1) * grad;
        expAvgSq = beta2 * expAvgSq + (1.0 - beta2) * grad * grad;
        double denom = std::sqrt(expAvgSq) / biasCorrection2Sqrt + eps;
        param = param - stepSize * expAvg / denom;

        paramsOut[i] = static_cast<float>(param);
        gradsOut[i] = static_cast<float>(gradToStore);
        expAvgsOut[i] = static_cast<float>(expAvg);
        expAvgSqsOut[i] = static_cast<float>(expAvgSq);
    }
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // Tensor 1: shape [2, 4]
    std::vector<float> paramsHostData1 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> gradsHostData1 = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    std::vector<float> expAvgsHostData1 = {0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f};
    std::vector<float> expAvgSqsHostData1 = {0.001f, 0.002f, 0.003f, 0.004f, 0.005f, 0.006f, 0.007f, 0.008f};
    std::vector<float> stateStepsHostData1 = {1.0f};

    // Tensor 2: shape [4]
    std::vector<float> paramsHostData2 = {9.0f, 10.0f, 11.0f, 12.0f};
    std::vector<float> gradsHostData2 = {0.9f, 1.0f, 1.1f, 1.2f};
    std::vector<float> expAvgsHostData2 = {0.09f, 0.10f, 0.11f, 0.12f};
    std::vector<float> expAvgSqsHostData2 = {0.009f, 0.010f, 0.011f, 0.012f};
    std::vector<float> stateStepsHostData2 = {1.0f};

    std::vector<float> gradScaleHostData = {1.0f};
    std::vector<float> foundInfHostData = {0.0f};

    std::vector<int64_t> shape1 = {2, 4};
    std::vector<int64_t> shape2 = {4};
    std::vector<int64_t> scalarShape = {1};

    void *params1DeviceAddr, *grads1DeviceAddr, *expAvgs1DeviceAddr, *expAvgSqs1DeviceAddr;
    void *stateSteps1DeviceAddr;
    void *params2DeviceAddr, *grads2DeviceAddr, *expAvgs2DeviceAddr, *expAvgSqs2DeviceAddr;
    void *stateSteps2DeviceAddr;
    void *gradScaleDeviceAddr, *foundInfDeviceAddr;

    aclTensor *params1, *grads1, *expAvgs1, *expAvgSqs1, *stateSteps1;
    aclTensor *params2, *grads2, *expAvgs2, *expAvgSqs2, *stateSteps2;
    aclTensor *gradScale, *foundInf;

    ret = CreateAclTensor(paramsHostData1, shape1, &params1DeviceAddr, aclDataType::ACL_FLOAT, &params1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradsHostData1, shape1, &grads1DeviceAddr, aclDataType::ACL_FLOAT, &grads1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expAvgsHostData1, shape1, &expAvgs1DeviceAddr, aclDataType::ACL_FLOAT, &expAvgs1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expAvgSqsHostData1, shape1, &expAvgSqs1DeviceAddr, aclDataType::ACL_FLOAT, &expAvgSqs1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(stateStepsHostData1, scalarShape, &stateSteps1DeviceAddr, aclDataType::ACL_FLOAT, &stateSteps1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(paramsHostData2, shape2, &params2DeviceAddr, aclDataType::ACL_FLOAT, &params2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(gradsHostData2, shape2, &grads2DeviceAddr, aclDataType::ACL_FLOAT, &grads2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expAvgsHostData2, shape2, &expAvgs2DeviceAddr, aclDataType::ACL_FLOAT, &expAvgs2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(expAvgSqsHostData2, shape2, &expAvgSqs2DeviceAddr, aclDataType::ACL_FLOAT, &expAvgSqs2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(stateStepsHostData2, scalarShape, &stateSteps2DeviceAddr, aclDataType::ACL_FLOAT, &stateSteps2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(gradScaleHostData, scalarShape, &gradScaleDeviceAddr, aclDataType::ACL_FLOAT, &gradScale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(foundInfHostData, scalarShape, &foundInfDeviceAddr, aclDataType::ACL_FLOAT, &foundInf);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Build tensor lists
    std::vector<aclTensor*> paramsListData = {params1, params2};
    std::vector<aclTensor*> gradsListData = {grads1, grads2};
    std::vector<aclTensor*> expAvgsListData = {expAvgs1, expAvgs2};
    std::vector<aclTensor*> expAvgSqsListData = {expAvgSqs1, expAvgSqs2};
    std::vector<aclTensor*> stateStepsListData = {stateSteps1, stateSteps2};

    aclTensorList* paramsList = aclCreateTensorList(paramsListData.data(), paramsListData.size());
    aclTensorList* gradsList = aclCreateTensorList(gradsListData.data(), gradsListData.size());
    aclTensorList* expAvgsList = aclCreateTensorList(expAvgsListData.data(), expAvgsListData.size());
    aclTensorList* expAvgSqsList = aclCreateTensorList(expAvgSqsListData.data(), expAvgSqsListData.size());
    aclTensorList* stateStepsList = aclCreateTensorList(stateStepsListData.data(), stateStepsListData.size());

    // AdamW hyperparameters
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weightDecay = 0.01f;
    float eps = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    ret = aclnnFusedAdamWGetWorkspaceSize(paramsList, gradsList, expAvgsList, expAvgSqsList, nullptr,
                                          stateStepsList, gradScale, lr, beta1, beta2, weightDecay, eps,
                                          amsgrad, maximize, paramsList, gradsList, expAvgsList, expAvgSqsList,
                                          nullptr, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedAdamWGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnFusedAdamW(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFusedAdamW failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n========== NPU FusedAdamW Results ==========\n");
    PrintOutResult(shape1, &params1DeviceAddr, "Tensor1 params_ref");
    PrintOutResult(shape1, &grads1DeviceAddr, "Tensor1 grads_ref");
    PrintOutResult(shape1, &expAvgs1DeviceAddr, "Tensor1 exp_avgs_ref");
    PrintOutResult(shape1, &expAvgSqs1DeviceAddr, "Tensor1 exp_avg_sqs_ref");
    PrintOutResult(shape2, &params2DeviceAddr, "Tensor2 params_ref");
    PrintOutResult(shape2, &grads2DeviceAddr, "Tensor2 grads_ref");
    PrintOutResult(shape2, &expAvgs2DeviceAddr, "Tensor2 exp_avgs_ref");
    PrintOutResult(shape2, &expAvgSqs2DeviceAddr, "Tensor2 exp_avg_sqs_ref");

    // Compute reference for comparison
    LOG_PRINT("\n========== Reference (CPU) Results ==========\n");
    std::vector<float> refParams1, refGrads1, refExpAvgs1, refExpAvgSqs1;
    referenceAdamW(paramsHostData1, gradsHostData1, expAvgsHostData1, expAvgSqsHostData1,
                   refParams1, refGrads1, refExpAvgs1, refExpAvgSqs1,
                   lr, beta1, beta2, weightDecay, eps, 1.0f, 1.0f);

    LOG_PRINT("====== Tensor1 params_ref (reference) ======\n");
    for (size_t i = 0; i < refParams1.size(); i++) {
        LOG_PRINT("  [%zu] = %f\n", i, refParams1[i]);
    }
    LOG_PRINT("====== Tensor1 exp_avgs_ref (reference) ======\n");
    for (size_t i = 0; i < refExpAvgs1.size(); i++) {
        LOG_PRINT("  [%zu] = %f\n", i, refExpAvgs1[i]);
    }

    std::vector<float> refParams2, refGrads2, refExpAvgs2, refExpAvgSqs2;
    referenceAdamW(paramsHostData2, gradsHostData2, expAvgsHostData2, expAvgSqsHostData2,
                   refParams2, refGrads2, refExpAvgs2, refExpAvgSqs2,
                   lr, beta1, beta2, weightDecay, eps, 1.0f, 1.0f);

    LOG_PRINT("====== Tensor2 params_ref (reference) ======\n");
    for (size_t i = 0; i < refParams2.size(); i++) {
        LOG_PRINT("  [%zu] = %f\n", i, refParams2[i]);
    }

    // Cleanup
    aclDestroyTensorList(paramsList);
    aclDestroyTensorList(gradsList);
    aclDestroyTensorList(expAvgsList);
    aclDestroyTensorList(expAvgSqsList);
    aclDestroyTensorList(stateStepsList);
    aclDestroyTensor(gradScale);
    aclDestroyTensor(foundInf);

    aclrtFree(params1DeviceAddr);
    aclrtFree(grads1DeviceAddr);
    aclrtFree(expAvgs1DeviceAddr);
    aclrtFree(expAvgSqs1DeviceAddr);
    aclrtFree(stateSteps1DeviceAddr);
    aclrtFree(params2DeviceAddr);
    aclrtFree(grads2DeviceAddr);
    aclrtFree(expAvgs2DeviceAddr);
    aclrtFree(expAvgSqs2DeviceAddr);
    aclrtFree(stateSteps2DeviceAddr);
    aclrtFree(gradScaleDeviceAddr);
    aclrtFree(foundInfDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    ret = aclrtDestroyStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("destroy stream failed. ERROR: %d\n", ret); return ret);
    ret = aclrtResetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("reset device failed. ERROR: %d\n", ret); return ret);
    ret = aclFinalize();
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("finalize acl failed. ERROR: %d\n", ret); return ret);
    return 0;
}