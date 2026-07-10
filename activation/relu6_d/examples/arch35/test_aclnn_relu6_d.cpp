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
 * Relu6D ACLNN 调用示例（aclnn_inner，内部验收接口）
 *
 * 演示 ACLNN 两段式接口调用流程：
 * 1. aclInit() 初始化
 * 2. aclrtSetDevice() 设置设备 / aclrtCreateStream() 创建流
 * 3. 分配 Device 内存并拷贝输入数据
 * 4. aclnnRelu6DGetWorkspaceSize() 获取 workspace 和执行器（本算子预期 workspaceSize=0）
 * 5. aclnnRelu6D() 执行计算
 * 6. 拷贝输出数据并与 CPU golden 比对（双千双万商用标准）
 * 7. 资源释放
 *
 * 算子语义：y = min(max(x, 0), 6*scale)（逐元素 clamp，值域 [0, 6*scale]）
 *   out dtype/shape 与 x 一致（无广播、无类型提升）；out 不支持空指针。
 *
 * 覆盖：float32 / float16（scale=1.0，含负/零/中段/上界拐点/饱和）+ scale 变体（fp32 scale=0.5）。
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
#include "aclnn_relu6_d.h"

// aclnnStatus 成功码为 0（等价 ACL_SUCCESS）；aclnn_relu6_d.h 仅含 aclnn_base.h，
// 不引入 opdev/op_errno.h 的 ACLNN_SUCCESS 宏，故此处显式定义兜底。
#ifndef ACLNN_SUCCESS
#define ACLNN_SUCCESS 0
#endif

#define ACL_CHECK(ret, msg)                                                         \
    do {                                                                            \
        aclError _ret = (ret);                                                      \
        if (_ret != ACL_SUCCESS) {                                                  \
            std::cerr << "[ERROR] " << msg << " failed, ret=" << _ret << std::endl; \
            return 1;                                                               \
        }                                                                           \
    } while (0)

#define ACLNN_CHECK(ret, msg)                                                       \
    do {                                                                            \
        aclnnStatus _ret = (ret);                                                   \
        if (_ret != ACLNN_SUCCESS) {                                                \
            std::cerr << "[ERROR] " << msg << " failed, ret=" << _ret << std::endl; \
            return 1;                                                               \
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

// ---- CPU golden：y = min(max(x, 0), 6*scale)（独立于 kernel，double 直算）
static float GoldenScalar(float x, double scale)
{
    double upper = 6.0 * scale;
    return static_cast<float>(std::min(std::max(static_cast<double>(x), 0.0), upper));
}

// ---- float32 用例
static int TestFloat32(aclrtStream stream)
{
    const double scale = 1.0; // 上界 6.0
    // 覆盖 负 / 零 / 中段 / 上界拐点 / 饱和
    std::vector<float> hX = {-8.f, -1.f, 0.f, 0.5f, 3.f, 6.f, 7.f, 1000.f};
    const int64_t numElements = static_cast<int64_t>(hX.size());
    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;

    std::vector<float> hExpected(numElements);
    for (int64_t i = 0; i < numElements; ++i)
        hExpected[i] = GoldenScalar(hX[i], scale);

    std::vector<float> hOut(numElements, 0.0f);
    int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(float));

    void* dX = nullptr;
    void* dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dX, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dX");
    ACL_CHECK(aclrtMalloc(&dOut, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOut");
    ACL_CHECK(aclrtMemcpy(dX, tensorSize, hX.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dX");

    aclTensor* aclX = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                      numDims, dX);
    aclTensor* aclOut = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                        numDims, dOut);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ACLNN_CHECK(aclnnRelu6DGetWorkspaceSize(aclX, scale, aclOut, &workspaceSize, &executor),
                "aclnnRelu6DGetWorkspaceSize");

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
    }

    ACLNN_CHECK(aclnnRelu6D(workspace, workspaceSize, executor, stream), "aclnnRelu6D");
    ACL_CHECK(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    ACL_CHECK(aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOut");

    // fp32 双万分之一：rtol=atol=1e-4
    const float rtol = 1e-4f;
    const float atol = 1e-4f;
    bool passed = true;

    std::cout << "--- Test: float32, shape=[" << numElements << "], scale=" << scale << " (上界 " << 6.0 * scale
              << ") ---" << std::endl;
    std::cout << "  workspaceSize=" << workspaceSize << " (预期 0)" << std::endl;
    for (int64_t i = 0; i < numElements; ++i) {
        float err = std::abs(hOut[i] - hExpected[i]);
        float tol = atol + rtol * std::abs(hExpected[i]);
        bool ok = (err <= tol);
        if (!ok)
            passed = false;
        std::cout << "  x=" << hX[i] << " -> y=" << hOut[i] << " (expected " << hExpected[i] << ", err " << err
                  << (ok ? " OK" : " FAIL") << ")" << std::endl;
    }
    std::cout << (passed ? "[PASS] float32" : "[FAIL] float32") << std::endl << std::endl;

    aclDestroyTensor(aclX);
    aclDestroyTensor(aclOut);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(dX);
    aclrtFree(dOut);
    return passed ? 0 : 1;
}

// ---- float32 scale 变体用例（scale=0.5，上界 3.0）
static int TestFloat32Scale(aclrtStream stream)
{
    const double scale = 0.5; // 上界 3.0
    std::vector<float> hX = {-8.f, -1.f, 0.f, 0.5f, 3.f, 6.f, 7.f, 1000.f};
    const int64_t numElements = static_cast<int64_t>(hX.size());
    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;

    std::vector<float> hExpected(numElements);
    for (int64_t i = 0; i < numElements; ++i)
        hExpected[i] = GoldenScalar(hX[i], scale);

    std::vector<float> hOut(numElements, 0.0f);
    int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(float));

    void* dX = nullptr;
    void* dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dX, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dX");
    ACL_CHECK(aclrtMalloc(&dOut, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOut");
    ACL_CHECK(aclrtMemcpy(dX, tensorSize, hX.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dX");

    aclTensor* aclX = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                      numDims, dX);
    aclTensor* aclOut = aclCreateTensor(shape.data(), numDims, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                        numDims, dOut);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ACLNN_CHECK(aclnnRelu6DGetWorkspaceSize(aclX, scale, aclOut, &workspaceSize, &executor),
                "aclnnRelu6DGetWorkspaceSize");
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
    }
    ACLNN_CHECK(aclnnRelu6D(workspace, workspaceSize, executor, stream), "aclnnRelu6D");
    ACL_CHECK(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    ACL_CHECK(aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOut");

    const float rtol = 1e-4f;
    const float atol = 1e-4f;
    bool passed = true;
    std::cout << "--- Test: float32, shape=[" << numElements << "], scale=" << scale << " (上界 " << 6.0 * scale
              << ") ---" << std::endl;
    for (int64_t i = 0; i < numElements; ++i) {
        float err = std::abs(hOut[i] - hExpected[i]);
        float tol = atol + rtol * std::abs(hExpected[i]);
        bool ok = (err <= tol);
        if (!ok)
            passed = false;
        std::cout << "  x=" << hX[i] << " -> y=" << hOut[i] << " (expected " << hExpected[i] << ", err " << err
                  << (ok ? " OK" : " FAIL") << ")" << std::endl;
    }
    std::cout << (passed ? "[PASS] float32 scale=0.5" : "[FAIL] float32 scale=0.5") << std::endl << std::endl;

    aclDestroyTensor(aclX);
    aclDestroyTensor(aclOut);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(dX);
    aclrtFree(dOut);
    return passed ? 0 : 1;
}

// ---- float16 用例
static int TestFloat16(aclrtStream stream)
{
    const double scale = 1.0; // 上界 6.0
    std::vector<float> fX = {-8.f, -1.f, 0.f, 0.5f, 3.f, 6.f, 7.f, 1000.f};
    const int64_t numElements = static_cast<int64_t>(fX.size());
    std::vector<int64_t> shape = {numElements};
    int64_t numDims = 1;

    std::vector<uint16_t> hX(numElements);
    for (int64_t i = 0; i < numElements; ++i)
        hX[i] = FloatToHalf(fX[i]);

    std::vector<float> hExpected(numElements);
    for (int64_t i = 0; i < numElements; ++i)
        hExpected[i] = GoldenScalar(fX[i], scale);

    std::vector<uint16_t> hOut(numElements, 0);
    int64_t tensorSize = numElements * static_cast<int64_t>(sizeof(uint16_t));

    void* dX = nullptr;
    void* dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dX, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dX");
    ACL_CHECK(aclrtMalloc(&dOut, tensorSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc dOut");
    ACL_CHECK(aclrtMemcpy(dX, tensorSize, hX.data(), tensorSize, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy dX");

    aclTensor* aclX = aclCreateTensor(shape.data(), numDims, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                      numDims, dX);
    aclTensor* aclOut = aclCreateTensor(shape.data(), numDims, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                        numDims, dOut);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ACLNN_CHECK(aclnnRelu6DGetWorkspaceSize(aclX, scale, aclOut, &workspaceSize, &executor),
                "aclnnRelu6DGetWorkspaceSize");
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
    }
    ACLNN_CHECK(aclnnRelu6D(workspace, workspaceSize, executor, stream), "aclnnRelu6D");
    ACL_CHECK(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    ACL_CHECK(aclrtMemcpy(hOut.data(), tensorSize, dOut, tensorSize, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy hOut");

    // fp16 双千分之一：rtol=atol=1e-3
    const float rtol = 1e-3f;
    const float atol = 1e-3f;
    bool passed = true;
    std::cout << "--- Test: float16, shape=[" << numElements << "], scale=" << scale << " (上界 " << 6.0 * scale
              << ") ---" << std::endl;
    for (int64_t i = 0; i < numElements; ++i) {
        float actual = HalfToFloat(hOut[i]);
        float err = std::abs(actual - hExpected[i]);
        float tol = atol + rtol * std::abs(hExpected[i]);
        bool ok = (err <= tol);
        if (!ok)
            passed = false;
        std::cout << "  x=" << fX[i] << " -> y=" << actual << " (expected " << hExpected[i] << ", err " << err
                  << (ok ? " OK" : " FAIL") << ")" << std::endl;
    }
    std::cout << (passed ? "[PASS] float16" : "[FAIL] float16") << std::endl << std::endl;

    aclDestroyTensor(aclX);
    aclDestroyTensor(aclOut);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(dX);
    aclrtFree(dOut);
    return passed ? 0 : 1;
}

int main()
{
    const int32_t deviceId = 0;

    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(deviceId), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    std::cout << "=== Relu6D ACLNN Test (y = min(max(x,0), 6*scale)) ===" << std::endl << std::endl;

    int r1 = TestFloat32(stream);
    int r2 = TestFloat32Scale(stream);
    int r3 = TestFloat16(stream);

    bool allPassed = (r1 == 0 && r2 == 0 && r3 == 0);
    std::cout << (allPassed ? "[PASS] All ACLNN dtype/scale tests passed." : "[FAIL] Some ACLNN tests failed.")
              << std::endl;

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return allPassed ? 0 : 1;
}
