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
 * ApplyAdagradV2d ACLNN 调用示例
 *
 * 演示 ACLNN 两段式接口调用流程：
 * 1. aclInit() 初始化
 * 2. aclrtSetDevice() 设置设备
 * 3. aclrtCreateStream() 创建流
 * 4. 分配 Device 内存并拷贝输入数据
 * 5. aclnnApplyAdagradV2DGetWorkspaceSize() 获取 workspace 和执行器
 * 6. aclnnApplyAdagradV2D() 执行计算
 * 7. 拷贝输出数据并验证
 * 8. 资源释放
 *
 * 公式：
 *   accum_new = accum + grad^2       (updateSlots=true)
 *   var_new   = var - lr * grad / (sqrt(accum_new) + epsilon)
 *
 * 编译：参见 CMakeLists.txt
 * 运行：参见 run.sh
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>

#include "acl/acl.h"
#include "aclnn/opdev/op_errno.h"
#include "aclnn_apply_adagrad_v2d.h"

#define ACL_CHECK(ret, msg)                                          \
    do {                                                             \
        aclError _ret = (ret);                                       \
        if (_ret != ACL_SUCCESS) {                                   \
            std::cerr << "[ERROR] " << msg << " failed, ret="        \
                      << _ret << std::endl;                          \
            return 1;                                                \
        }                                                            \
    } while (0)

#define ACLNN_CHECK(ret, msg)                                        \
    do {                                                             \
        aclnnStatus _ret = (ret);                                    \
        if (_ret != ACLNN_SUCCESS) {                                 \
            std::cerr << "[ERROR] " << msg << " failed, ret="        \
                      << _ret << std::endl;                          \
            return 1;                                                \
        }                                                            \
    } while (0)

static void ComputeGolden(const float* var, const float* accum, const float* grad,
                          double lr, double epsilon, bool updateSlots,
                          float* outVar, float* outAccum, int64_t numElements)
{
    for (int64_t i = 0; i < numElements; ++i) {
        float accumNew = updateSlots ? (accum[i] + grad[i] * grad[i]) : accum[i];
        outAccum[i] = accumNew;
        float denom = std::sqrt(accumNew) + epsilon;
        outVar[i] = var[i] - lr * grad[i] / denom;
    }
}

static int TestFloat32(aclrtStream stream)
{
    const int64_t numElements = 8;
    const float lrVal = 0.01f;
    const float epsilonVal = 1e-10f;
    const bool updateSlots = true;

    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;
    std::vector<int64_t> scalarShape = {};

    std::vector<float> hVar(numElements);
    std::vector<float> hAccum(numElements);
    std::vector<float> hGrad(numElements);
    std::vector<float> hOutVar(numElements, 0.0f);
    std::vector<float> hOutAccum(numElements, 0.0f);

    for (int64_t i = 0; i < numElements; ++i) {
        hVar[i] = 1.0f + 0.1f * static_cast<float>(i);
        hAccum[i] = 0.5f + 0.05f * static_cast<float>(i);
        hGrad[i] = 0.2f + 0.02f * static_cast<float>(i);
    }

    std::vector<float> hExpectedVar(numElements);
    std::vector<float> hExpectedAccum(numElements);
    ComputeGolden(hVar.data(), hAccum.data(), hGrad.data(),
                  lrVal, epsilonVal, updateSlots,
                  hExpectedVar.data(), hExpectedAccum.data(), numElements);

    int64_t tensorSize = numElements * sizeof(float);
    void* dVar = nullptr;
    void* dAccum = nullptr;
    void* dGrad = nullptr;
    void* dOutVar = nullptr;
    void* dOutAccum = nullptr;
    void* dLr = nullptr;
    void* dEpsilon = nullptr;

    ACL_CHECK(aclrtMalloc(&dVar, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dVar");
    ACL_CHECK(aclrtMalloc(&dAccum, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dAccum");
    ACL_CHECK(aclrtMalloc(&dGrad, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dGrad");
    ACL_CHECK(aclrtMalloc(&dOutVar, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOutVar");
    ACL_CHECK(aclrtMalloc(&dOutAccum, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOutAccum");
    ACL_CHECK(aclrtMalloc(&dLr, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dLr");
    ACL_CHECK(aclrtMalloc(&dEpsilon, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dEpsilon");

    ACL_CHECK(aclrtMemcpy(dVar, tensorSize, hVar.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dVar");
    ACL_CHECK(aclrtMemcpy(dAccum, tensorSize, hAccum.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dAccum");
    ACL_CHECK(aclrtMemcpy(dGrad, tensorSize, hGrad.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dGrad");
    ACL_CHECK(aclrtMemcpy(dLr, sizeof(float), &lrVal, sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dLr");
    ACL_CHECK(aclrtMemcpy(dEpsilon, sizeof(float), &epsilonVal, sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dEpsilon");

    aclDataType dataType = ACL_FLOAT;
    aclFormat format = ACL_FORMAT_ND;

    aclTensor* aclVar = aclCreateTensor(shape.data(), numDims, dataType,
                                        nullptr, 0, format, shape.data(), numDims, dVar);
    aclTensor* aclAccum = aclCreateTensor(shape.data(), numDims, dataType,
                                          nullptr, 0, format, shape.data(), numDims, dAccum);
    aclTensor* aclGrad = aclCreateTensor(shape.data(), numDims, dataType,
                                         nullptr, 0, format, shape.data(), numDims, dGrad);
    aclTensor* aclLr = aclCreateTensor(scalarShape.data(), 0, dataType,
                                       nullptr, 0, format, scalarShape.data(), 0, dLr);
    aclTensor* aclEpsilon = aclCreateTensor(scalarShape.data(), 0, dataType,
                                            nullptr, 0, format, scalarShape.data(), 0, dEpsilon);
    aclTensor* aclOutVar = aclCreateTensor(shape.data(), numDims, dataType,
                                           nullptr, 0, format, shape.data(), numDims, dOutVar);
    aclTensor* aclOutAccum = aclCreateTensor(shape.data(), numDims, dataType,
                                             nullptr, 0, format, shape.data(), numDims, dOutAccum);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ACLNN_CHECK(aclnnApplyAdagradV2DGetWorkspaceSize(
                    aclVar, aclAccum, aclGrad, aclLr, aclEpsilon, updateSlots,
                    aclOutVar, aclOutAccum, &workspaceSize, &executor),
                "aclnnApplyAdagradV2DGetWorkspaceSize");

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc workspace");
    }

    ACLNN_CHECK(aclnnApplyAdagradV2D(workspace, workspaceSize, executor, stream),
                "aclnnApplyAdagradV2D");

    ACL_CHECK(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    ACL_CHECK(aclrtMemcpy(hOutVar.data(), tensorSize, dOutVar, tensorSize,
                          ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOutVar");
    ACL_CHECK(aclrtMemcpy(hOutAccum.data(), tensorSize, dOutAccum, tensorSize,
                          ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOutAccum");

    const float rtol = 1e-3f;
    const float atol = 1e-3f;
    bool passed = true;

    std::cout << "--- Test: float32, shape=[" << numElements << "] ---" << std::endl;
    std::cout << "lr=" << lrVal << ", epsilon=" << epsilonVal
              << ", updateSlots=" << (updateSlots ? "true" : "false") << std::endl;

    for (int64_t i = 0; i < numElements; ++i) {
        float varErr = std::abs(hOutVar[i] - hExpectedVar[i]);
        float varTol = atol + rtol * std::abs(hExpectedVar[i]);
        float accumErr = std::abs(hOutAccum[i] - hExpectedAccum[i]);
        float accumTol = atol + rtol * std::abs(hExpectedAccum[i]);

        bool varOk = (varErr <= varTol);
        bool accumOk = (accumErr <= accumTol);

        if (!varOk || !accumOk) {
            passed = false;
        }

        std::cout << "  [" << i << "] var: " << hOutVar[i]
                  << " (expected: " << hExpectedVar[i]
                  << ", err: " << varErr << (varOk ? " OK" : " FAIL") << ")"
                  << " | accum: " << hOutAccum[i]
                  << " (expected: " << hExpectedAccum[i]
                  << ", err: " << accumErr << (accumOk ? " OK" : " FAIL") << ")"
                  << std::endl;
    }

    std::cout << (passed ? "[PASS] float32" : "[FAIL] float32") << std::endl << std::endl;

    aclDestroyTensor(aclVar);
    aclDestroyTensor(aclAccum);
    aclDestroyTensor(aclGrad);
    aclDestroyTensor(aclLr);
    aclDestroyTensor(aclEpsilon);
    aclDestroyTensor(aclOutVar);
    aclDestroyTensor(aclOutAccum);

    if (workspace) aclrtFree(workspace);
    aclrtFree(dVar);
    aclrtFree(dAccum);
    aclrtFree(dGrad);
    aclrtFree(dOutVar);
    aclrtFree(dOutAccum);
    aclrtFree(dLr);
    aclrtFree(dEpsilon);

    return passed ? 0 : 1;
}

static uint16_t FloatToHalf(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t frac = (bits >> 13) & 0x3FF;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00);
    return static_cast<uint16_t>(sign | (exp << 10) | frac);
}

static float HalfToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (frac << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static int TestFloat16(aclrtStream stream)
{
    const int64_t numElements = 8;
    const float lrVal = 0.01f;
    const float epsilonVal = 1e-10f;
    const bool updateSlots = true;

    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;
    std::vector<int64_t> scalarShape = {};

    std::vector<uint16_t> hVar(numElements);
    std::vector<uint16_t> hAccum(numElements);
    std::vector<uint16_t> hGrad(numElements);
    std::vector<uint16_t> hOutVar(numElements, 0);
    std::vector<uint16_t> hOutAccum(numElements, 0);

    std::vector<float> fVar(numElements), fAccum(numElements), fGrad(numElements);
    for (int64_t i = 0; i < numElements; ++i) {
        fVar[i] = 1.0f + 0.1f * static_cast<float>(i);
        fAccum[i] = 0.5f + 0.05f * static_cast<float>(i);
        fGrad[i] = 0.2f + 0.02f * static_cast<float>(i);
        hVar[i] = FloatToHalf(fVar[i]);
        hAccum[i] = FloatToHalf(fAccum[i]);
        hGrad[i] = FloatToHalf(fGrad[i]);
    }

    std::vector<float> hExpectedVar(numElements);
    std::vector<float> hExpectedAccum(numElements);
    ComputeGolden(fVar.data(), fAccum.data(), fGrad.data(),
                  lrVal, epsilonVal, updateSlots,
                  hExpectedVar.data(), hExpectedAccum.data(), numElements);

    int64_t tensorSize = numElements * sizeof(uint16_t);
    void* dVar = nullptr;
    void* dAccum = nullptr;
    void* dGrad = nullptr;
    void* dOutVar = nullptr;
    void* dOutAccum = nullptr;
    void* dLr = nullptr;
    void* dEpsilon = nullptr;

    ACL_CHECK(aclrtMalloc(&dVar, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dVar");
    ACL_CHECK(aclrtMalloc(&dAccum, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dAccum");
    ACL_CHECK(aclrtMalloc(&dGrad, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dGrad");
    ACL_CHECK(aclrtMalloc(&dOutVar, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOutVar");
    ACL_CHECK(aclrtMalloc(&dOutAccum, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOutAccum");
    ACL_CHECK(aclrtMalloc(&dLr, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dLr");
    ACL_CHECK(aclrtMalloc(&dEpsilon, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dEpsilon");

    ACL_CHECK(aclrtMemcpy(dVar, tensorSize, hVar.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dVar");
    ACL_CHECK(aclrtMemcpy(dAccum, tensorSize, hAccum.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dAccum");
    ACL_CHECK(aclrtMemcpy(dGrad, tensorSize, hGrad.data(), tensorSize,
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dGrad");
    ACL_CHECK(aclrtMemcpy(dLr, sizeof(float), &lrVal, sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dLr");
    ACL_CHECK(aclrtMemcpy(dEpsilon, sizeof(float), &epsilonVal, sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dEpsilon");

    aclDataType dataType = ACL_FLOAT16;
    aclFormat format = ACL_FORMAT_ND;

    aclTensor* aclVar = aclCreateTensor(shape.data(), numDims, dataType,
                                        nullptr, 0, format, shape.data(), numDims, dVar);
    aclTensor* aclAccum = aclCreateTensor(shape.data(), numDims, dataType,
                                          nullptr, 0, format, shape.data(), numDims, dAccum);
    aclTensor* aclGrad = aclCreateTensor(shape.data(), numDims, dataType,
                                         nullptr, 0, format, shape.data(), numDims, dGrad);
    // lr/epsilon 为 FLOAT 标量 Tensor（即使 var 是 FP16，lr/epsilon 仍是 FLOAT）
    aclTensor* aclLr = aclCreateTensor(scalarShape.data(), 0, ACL_FLOAT,
                                       nullptr, 0, format, scalarShape.data(), 0, dLr);
    aclTensor* aclEpsilon = aclCreateTensor(scalarShape.data(), 0, ACL_FLOAT,
                                            nullptr, 0, format, scalarShape.data(), 0, dEpsilon);
    aclTensor* aclOutVar = aclCreateTensor(shape.data(), numDims, dataType,
                                           nullptr, 0, format, shape.data(), numDims, dOutVar);
    aclTensor* aclOutAccum = aclCreateTensor(shape.data(), numDims, dataType,
                                             nullptr, 0, format, shape.data(), numDims, dOutAccum);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ACLNN_CHECK(aclnnApplyAdagradV2DGetWorkspaceSize(
                    aclVar, aclAccum, aclGrad, aclLr, aclEpsilon, updateSlots,
                    aclOutVar, aclOutAccum, &workspaceSize, &executor),
                "aclnnApplyAdagradV2DGetWorkspaceSize");

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc workspace");
    }

    ACLNN_CHECK(aclnnApplyAdagradV2D(workspace, workspaceSize, executor, stream),
                "aclnnApplyAdagradV2D");

    ACL_CHECK(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");

    ACL_CHECK(aclrtMemcpy(hOutVar.data(), tensorSize, dOutVar, tensorSize,
                          ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOutVar");
    ACL_CHECK(aclrtMemcpy(hOutAccum.data(), tensorSize, dOutAccum, tensorSize,
                          ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOutAccum");

    const float rtol = 1e-3f;
    const float atol = 1e-3f;
    bool passed = true;

    std::cout << "--- Test: float16, shape=[" << numElements << "] ---" << std::endl;
    std::cout << "lr=" << lrVal << ", epsilon=" << epsilonVal
              << ", updateSlots=" << (updateSlots ? "true" : "false") << std::endl;

    for (int64_t i = 0; i < numElements; ++i) {
        float actualVar = HalfToFloat(hOutVar[i]);
        float actualAccum = HalfToFloat(hOutAccum[i]);
        float varErr = std::abs(actualVar - hExpectedVar[i]);
        float varTol = atol + rtol * std::abs(hExpectedVar[i]);
        float accumErr = std::abs(actualAccum - hExpectedAccum[i]);
        float accumTol = atol + rtol * std::abs(hExpectedAccum[i]);

        bool varOk = (varErr <= varTol);
        bool accumOk = (accumErr <= accumTol);

        if (!varOk || !accumOk) {
            passed = false;
        }

        std::cout << "  [" << i << "] var: " << actualVar
                  << " (expected: " << hExpectedVar[i]
                  << ", err: " << varErr << (varOk ? " OK" : " FAIL") << ")"
                  << " | accum: " << actualAccum
                  << " (expected: " << hExpectedAccum[i]
                  << ", err: " << accumErr << (accumOk ? " OK" : " FAIL") << ")"
                  << std::endl;
    }

    std::cout << (passed ? "[PASS] float16" : "[FAIL] float16") << std::endl << std::endl;

    aclDestroyTensor(aclVar);
    aclDestroyTensor(aclAccum);
    aclDestroyTensor(aclGrad);
    aclDestroyTensor(aclLr);
    aclDestroyTensor(aclEpsilon);
    aclDestroyTensor(aclOutVar);
    aclDestroyTensor(aclOutAccum);

    if (workspace) aclrtFree(workspace);
    aclrtFree(dVar);
    aclrtFree(dAccum);
    aclrtFree(dGrad);
    aclrtFree(dOutVar);
    aclrtFree(dOutAccum);
    aclrtFree(dLr);
    aclrtFree(dEpsilon);

    return passed ? 0 : 1;
}

int main()
{
    const int32_t deviceId = 0;

    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(deviceId), "aclrtSetDevice");

    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    std::cout << "=== ApplyAdagradV2d ACLNN Test ===" << std::endl << std::endl;

    int ret32 = TestFloat32(stream);
    int ret16 = TestFloat16(stream);

    bool allPassed = (ret32 == 0 && ret16 == 0);
    if (allPassed) {
        std::cout << "[PASS] All dtype tests passed." << std::endl;
    } else {
        std::cout << "[FAIL] Some dtype tests failed." << std::endl;
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return allPassed ? 0 : 1;
}
