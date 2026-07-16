/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * SmoothL1LossGrad ACLNN 调用示例
 *
 * 演示 ACLNN 两段式接口调用流程：
 * 1. aclInit() 初始化
 * 2. aclrtSetDevice() 设置设备 / aclrtCreateStream() 创建流
 * 3. 分配 Device 内存并拷贝输入数据
 * 4. aclnnSmoothL1LossGradGetWorkspaceSize() 获取 workspace 和执行器（本算子预期 workspaceSize=0）
 * 5. aclnnSmoothL1LossGrad() 执行计算
 * 6. 拷贝输出数据并与 CPU golden 比对（双千双万商用标准）
 * 7. 资源释放
 *
 * 算子语义：gradient = clamp((predict - label) / sigma, -1, 1) * dout（逐元素，reduction='none'）
 *   gradient dtype/shape 与 predict 一致（无广播、无类型提升）；gradient 不支持空指针。
 *
 * 覆盖：float32 / float16（sigma=1.0，含 diff>σ / |diff|≤σ / diff<−σ / diff=0 拐点）+ sigma 变体（fp32 sigma=2.0）。
 *
 * 编译：参见 CMakeLists.txt   运行：参见 run.sh
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>

#include "acl/acl.h"
#include "aclnn_smooth_l1_loss_grad.h"

#ifndef ACLNN_SUCCESS
#define ACLNN_SUCCESS 0
#endif

#define ACL_CHECK_GOTO(ret, msg, cleanup)                                           \
    do {                                                                            \
        aclError _ret = (ret);                                                      \
        if (_ret != ACL_SUCCESS) {                                                  \
            std::cerr << "[ERROR] " << msg << " failed, ret=" << _ret << std::endl; \
            goto cleanup;                                                           \
        }                                                                           \
    } while (0)

#define ACLNN_CHECK_GOTO(ret, msg, cleanup)                                         \
    do {                                                                            \
        aclnnStatus _ret = (ret);                                                   \
        if (_ret != ACLNN_SUCCESS) {                                                \
            std::cerr << "[ERROR] " << msg << " failed, ret=" << _ret << std::endl; \
            goto cleanup;                                                           \
        }                                                                           \
    } while (0)

// ---- fp16 <-> float 互转（round-to-nearest-even，简化版，足够演示范围数值精确）
static uint16_t FloatToHalf(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t frac = (bits >> 13) & 0x3FFu;
    if (exp <= 0)
        return static_cast<uint16_t>(sign);
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (exp << 10) | frac);
}

static float HalfToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---- CPU golden：gradient = clamp((predict - label) / sigma, -1, 1) * dout（独立于 kernel，double 直算）
static float GoldenScalar(float predict, float label, float dout, double sigma)
{
    double diff = static_cast<double>(predict) - static_cast<double>(label);
    double c = std::min(std::max(diff, -sigma), sigma);
    double s = c / sigma;
    return static_cast<float>(s * static_cast<double>(dout));
}

// ---- float32 用例
static int TestFloat32(aclrtStream stream)
{
    const double sigma = 1.0;
    // 覆盖 diff>σ / |diff|≤σ / diff<−σ / diff=0
    std::vector<float> hPredict = {3.0f, -2.0f, 0.5f, 1.0f, -0.5f, 5.0f, -5.0f, 2.0f};
    std::vector<float> hLabel = {0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 2.0f};
    std::vector<float> hDout = {1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 0.5f, 0.5f, 3.0f};
    const int64_t numElements = static_cast<int64_t>(hPredict.size());
    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;

    std::vector<float> hExpected(numElements);
    for (int64_t i = 0; i < numElements; ++i)
        hExpected[i] = GoldenScalar(hPredict[i], hLabel[i], hDout[i], sigma);

    std::vector<float> hOut(numElements, 0.0f);
    int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(float));

    void* dPredict = nullptr;
    void* dLabel = nullptr;
    void* dDout = nullptr;
    void* dOut = nullptr;
    aclTensor* aclPredict = nullptr;
    aclTensor* aclLabel = nullptr;
    aclTensor* aclDout = nullptr;
    aclTensor* aclOut = nullptr;
    void* workspace = nullptr;
    bool passed = false;

    ACL_CHECK_GOTO(aclrtMalloc(&dPredict, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dPredict", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dLabel, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dLabel", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dDout, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dDout", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dOut, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOut", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dPredict, tensorSize, hPredict.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dPredict", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dLabel, tensorSize, hLabel.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dLabel", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dDout, tensorSize, hDout.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dDout", cleanup);

    aclPredict = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                                 dPredict);
    aclLabel = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                               dLabel);
    aclDout = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                              dDout);
    aclOut = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims, dOut);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ACLNN_CHECK_GOTO(
        aclnnSmoothL1LossGradGetWorkspaceSize(aclPredict, aclLabel, aclDout, sigma, aclOut, &workspaceSize, &executor),
        "aclnnSmoothL1LossGradGetWorkspaceSize", cleanup);

    if (workspaceSize > 0) {
        ACL_CHECK_GOTO(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace",
                       cleanup);
    }

    ACLNN_CHECK_GOTO(aclnnSmoothL1LossGrad(workspace, workspaceSize, executor, stream), "aclnnSmoothL1LossGrad",
                     cleanup);
    ACL_CHECK_GOTO(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize, ACL_MEMCPY_DEVICE_TO_HOST),
                   "aclrtMemcpy hOut", cleanup);

    // fp32 双万分之一：rtol=atol=1e-4
    const float rtol = 1e-4f;
    const float atol = 1e-4f;
    passed = true;

    std::cout << "--- Test: float32, shape=[" << numElements << "], sigma=" << sigma << " ---" << std::endl;
    std::cout << "  workspaceSize=" << workspaceSize << " (预期 0)" << std::endl;
    for (int64_t i = 0; i < numElements; ++i) {
        float err = std::abs(hOut[i] - hExpected[i]);
        float tol = atol + rtol * std::abs(hExpected[i]);
        bool ok = (err <= tol);
        if (!ok)
            passed = false;
        std::cout << "  predict=" << hPredict[i] << " label=" << hLabel[i] << " dout=" << hDout[i]
                  << " -> gradient=" << hOut[i] << " (expected " << hExpected[i] << ", err " << err
                  << (ok ? " OK" : " FAIL") << ")" << std::endl;
    }
    std::cout << (passed ? "[PASS] float32" : "[FAIL] float32") << std::endl << std::endl;

cleanup:
    if (aclPredict)
        aclDestroyTensor(aclPredict);
    if (aclLabel)
        aclDestroyTensor(aclLabel);
    if (aclDout)
        aclDestroyTensor(aclDout);
    if (aclOut)
        aclDestroyTensor(aclOut);
    if (workspace)
        aclrtFree(workspace);
    if (dPredict)
        aclrtFree(dPredict);
    if (dLabel)
        aclrtFree(dLabel);
    if (dDout)
        aclrtFree(dDout);
    if (dOut)
        aclrtFree(dOut);
    return passed ? 0 : 1;
}

// ---- float32 sigma 变体用例（sigma=2.0，平滑阈值放大）
static int TestFloat32Sigma(aclrtStream stream)
{
    const double sigma = 2.0;
    std::vector<float> hPredict = {3.0f, -2.0f, 0.5f, 1.0f, -0.5f, 5.0f, -5.0f, 2.0f};
    std::vector<float> hLabel = {0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 2.0f};
    std::vector<float> hDout = {1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 0.5f, 0.5f, 3.0f};
    const int64_t numElements = static_cast<int64_t>(hPredict.size());
    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;

    std::vector<float> hExpected(numElements);
    for (int64_t i = 0; i < numElements; ++i)
        hExpected[i] = GoldenScalar(hPredict[i], hLabel[i], hDout[i], sigma);

    std::vector<float> hOut(numElements, 0.0f);
    int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(float));

    void* dPredict = nullptr;
    void* dLabel = nullptr;
    void* dDout = nullptr;
    void* dOut = nullptr;
    aclTensor* aclPredict = nullptr;
    aclTensor* aclLabel = nullptr;
    aclTensor* aclDout = nullptr;
    aclTensor* aclOut = nullptr;
    void* workspace = nullptr;
    bool passed = false;

    ACL_CHECK_GOTO(aclrtMalloc(&dPredict, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dPredict", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dLabel, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dLabel", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dDout, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dDout", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dOut, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOut", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dPredict, tensorSize, hPredict.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dPredict", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dLabel, tensorSize, hLabel.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dLabel", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dDout, tensorSize, hDout.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dDout", cleanup);

    aclPredict = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                                 dPredict);
    aclLabel = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                               dLabel);
    aclDout = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                              dDout);
    aclOut = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims, dOut);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ACLNN_CHECK_GOTO(
        aclnnSmoothL1LossGradGetWorkspaceSize(aclPredict, aclLabel, aclDout, sigma, aclOut, &workspaceSize, &executor),
        "aclnnSmoothL1LossGradGetWorkspaceSize", cleanup);
    if (workspaceSize > 0) {
        ACL_CHECK_GOTO(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace",
                       cleanup);
    }
    ACLNN_CHECK_GOTO(aclnnSmoothL1LossGrad(workspace, workspaceSize, executor, stream), "aclnnSmoothL1LossGrad",
                     cleanup);
    ACL_CHECK_GOTO(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize, ACL_MEMCPY_DEVICE_TO_HOST),
                   "aclrtMemcpy hOut", cleanup);

    const float rtol = 1e-4f;
    const float atol = 1e-4f;
    passed = true;
    std::cout << "--- Test: float32, shape=[" << numElements << "], sigma=" << sigma << " ---" << std::endl;
    for (int64_t i = 0; i < numElements; ++i) {
        float err = std::abs(hOut[i] - hExpected[i]);
        float tol = atol + rtol * std::abs(hExpected[i]);
        bool ok = (err <= tol);
        if (!ok)
            passed = false;
        std::cout << "  predict=" << hPredict[i] << " label=" << hLabel[i] << " dout=" << hDout[i]
                  << " -> gradient=" << hOut[i] << " (expected " << hExpected[i] << ", err " << err
                  << (ok ? " OK" : " FAIL") << ")" << std::endl;
    }
    std::cout << (passed ? "[PASS] float32 sigma=2.0" : "[FAIL] float32 sigma=2.0") << std::endl << std::endl;

cleanup:
    if (aclPredict)
        aclDestroyTensor(aclPredict);
    if (aclLabel)
        aclDestroyTensor(aclLabel);
    if (aclDout)
        aclDestroyTensor(aclDout);
    if (aclOut)
        aclDestroyTensor(aclOut);
    if (workspace)
        aclrtFree(workspace);
    if (dPredict)
        aclrtFree(dPredict);
    if (dLabel)
        aclrtFree(dLabel);
    if (dDout)
        aclrtFree(dDout);
    if (dOut)
        aclrtFree(dOut);
    return passed ? 0 : 1;
}

// ---- float16 用例
static int TestFloat16(aclrtStream stream)
{
    const double sigma = 1.0;
    std::vector<float> fPredict = {3.0f, -2.0f, 0.5f, 1.0f, -0.5f, 5.0f, -5.0f, 2.0f};
    std::vector<float> fLabel = {0.0f, 0.0f, 0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 2.0f};
    std::vector<float> fDout = {1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 0.5f, 0.5f, 3.0f};
    const int64_t numElements = static_cast<int64_t>(fPredict.size());
    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;

    std::vector<uint16_t> hPredict(numElements);
    std::vector<uint16_t> hLabel(numElements);
    std::vector<uint16_t> hDout(numElements);
    for (int64_t i = 0; i < numElements; ++i) {
        hPredict[i] = FloatToHalf(fPredict[i]);
        hLabel[i] = FloatToHalf(fLabel[i]);
        hDout[i] = FloatToHalf(fDout[i]);
    }

    std::vector<float> hExpected(numElements);
    for (int64_t i = 0; i < numElements; ++i)
        hExpected[i] = GoldenScalar(fPredict[i], fLabel[i], fDout[i], sigma);

    std::vector<uint16_t> hOut(numElements, 0);
    int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(uint16_t));

    void* dPredict = nullptr;
    void* dLabel = nullptr;
    void* dDout = nullptr;
    void* dOut = nullptr;
    aclTensor* aclPredict = nullptr;
    aclTensor* aclLabel = nullptr;
    aclTensor* aclDout = nullptr;
    aclTensor* aclOut = nullptr;
    void* workspace = nullptr;
    bool passed = false;

    ACL_CHECK_GOTO(aclrtMalloc(&dPredict, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dPredict", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dLabel, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dLabel", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dDout, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dDout", cleanup);
    ACL_CHECK_GOTO(aclrtMalloc(&dOut, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOut", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dPredict, tensorSize, hPredict.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dPredict", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dLabel, tensorSize, hLabel.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dLabel", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(dDout, tensorSize, hDout.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE),
                   "aclrtMemcpy dDout", cleanup);

    aclPredict = aclCreateTensor(shape.data(), numDims, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                                 dPredict);
    aclLabel = aclCreateTensor(shape.data(), numDims, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                               dLabel);
    aclDout = aclCreateTensor(shape.data(), numDims, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                              dDout);
    aclOut = aclCreateTensor(shape.data(), numDims, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape.data(), numDims,
                             dOut);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ACLNN_CHECK_GOTO(
        aclnnSmoothL1LossGradGetWorkspaceSize(aclPredict, aclLabel, aclDout, sigma, aclOut, &workspaceSize, &executor),
        "aclnnSmoothL1LossGradGetWorkspaceSize", cleanup);
    if (workspaceSize > 0) {
        ACL_CHECK_GOTO(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace",
                       cleanup);
    }
    ACLNN_CHECK_GOTO(aclnnSmoothL1LossGrad(workspace, workspaceSize, executor, stream), "aclnnSmoothL1LossGrad",
                     cleanup);
    ACL_CHECK_GOTO(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream", cleanup);
    ACL_CHECK_GOTO(aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize, ACL_MEMCPY_DEVICE_TO_HOST),
                   "aclrtMemcpy hOut", cleanup);

    // fp16 双千分之一：rtol=atol=1e-3
    const float rtol = 1e-3f;
    const float atol = 1e-3f;
    passed = true;
    std::cout << "--- Test: float16, shape=[" << numElements << "], sigma=" << sigma << " ---" << std::endl;
    for (int64_t i = 0; i < numElements; ++i) {
        float actual = HalfToFloat(hOut[i]);
        float err = std::abs(actual - hExpected[i]);
        float tol = atol + rtol * std::abs(hExpected[i]);
        bool ok = (err <= tol);
        if (!ok)
            passed = false;
        std::cout << "  predict=" << fPredict[i] << " label=" << fLabel[i] << " dout=" << fDout[i]
                  << " -> gradient=" << actual << " (expected " << hExpected[i] << ", err " << err
                  << (ok ? " OK" : " FAIL") << ")" << std::endl;
    }
    std::cout << (passed ? "[PASS] float16" : "[FAIL] float16") << std::endl << std::endl;

cleanup:
    if (aclPredict)
        aclDestroyTensor(aclPredict);
    if (aclLabel)
        aclDestroyTensor(aclLabel);
    if (aclDout)
        aclDestroyTensor(aclDout);
    if (aclOut)
        aclDestroyTensor(aclOut);
    if (workspace)
        aclrtFree(workspace);
    if (dPredict)
        aclrtFree(dPredict);
    if (dLabel)
        aclrtFree(dLabel);
    if (dDout)
        aclrtFree(dDout);
    if (dOut)
        aclrtFree(dOut);
    return passed ? 0 : 1;
}

int main()
{
    const int32_t deviceId = 0;

    ACL_CHECK_GOTO(aclInit(nullptr), "aclInit", fail);
    ACL_CHECK_GOTO(aclrtSetDevice(deviceId), "aclrtSetDevice", fail);
    aclrtStream stream = nullptr;
    ACL_CHECK_GOTO(aclrtCreateStream(&stream), "aclrtCreateStream", fail);

    std::cout << "=== SmoothL1LossGrad ACLNN Test"
              << " (gradient = clamp((predict-label)/sigma, -1, 1) * dout) ===" << std::endl
              << std::endl;

    int r1 = TestFloat32(stream);
    int r2 = TestFloat32Sigma(stream);
    int r3 = TestFloat16(stream);

    bool allPassed = (r1 == 0 && r2 == 0 && r3 == 0);
    std::cout << (allPassed ? "[PASS] All ACLNN dtype/sigma tests passed." : "[FAIL] Some ACLNN tests failed.")
              << std::endl;

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return allPassed ? 0 : 1;

fail:
    return 1;
}
