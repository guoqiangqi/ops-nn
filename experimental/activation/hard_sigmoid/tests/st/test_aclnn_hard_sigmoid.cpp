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
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 
 
/**
 * @file test_aclnn_hard_sigmoid.cpp
 * @brief HardSigmoid 算子 ST 测试代码
 *
 * 功能：计算 HardSigmoid 激活函数
 * 公式：if x <= -3: y = 0
 *       if x >= 3: y = 1
 *       if -3 < x < 3: y = (x + 3) / 6
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_hard_sigmoid.h"
#endif

// ============================================================================
// 宏定义
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// 辅助函数
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden 计算函数
// ============================================================================

template<typename T>
void ComputeGolden(const T* x, T* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        T val = x[i];
        if (val <= static_cast<T>(-3.0)) {
            output[i] = static_cast<T>(0.0);
        } else if (val >= static_cast<T>(3.0)) {
            output[i] = static_cast<T>(1.0);
        } else {
            output[i] = (val + static_cast<T>(3.0)) / static_cast<T>(6.0);
        }
    }
}

// ============================================================================
// 精度比对函数
// ============================================================================

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size, double rtol = 1e-5, double atol = 1e-8) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f",
                         i, static_cast<double>(golden[i]), static_cast<double>(actual[i]), diff);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] 所有 %zu 个元素一致 (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] 发现 %d 个不匹配", mismatch);
        return false;
    }
}

// ============================================================================
// CPU Golden 自测
// ============================================================================

void TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测");
    LOG_PRINT("========================================");

    {
        float x[] = {-5.0f, -3.0f, -1.5f, 0.0f, 1.5f, 3.0f, 5.0f};
        float output[7];
        float expected[] = {0.0f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.0f};

        ComputeGolden(x, output, 7);
        LOG_PRINT("\n测试 1: HardSigmoid 基础功能");
        bool match = CompareResults(expected, output, 7);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    {
        float x[] = {-3.0f, -2.9f, 2.9f, 3.0f};
        float output[4];
        float expected[] = {0.0f, 0.01666667f, 0.98333333f, 1.0f};

        ComputeGolden(x, output, 4);
        LOG_PRINT("\n测试 2: 边界值测试");
        bool match = CompareResults(expected, output, 4, 1e-5, 1e-6);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    LOG_PRINT("\n========================================");
}

// ============================================================================
// Real 模式辅助函数
// ============================================================================

#ifndef USE_MOCK_ACLNN

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

template<typename T>
int CreateAclTensor(const std::vector<T>& hostData,
                   const std::vector<int64_t>& shape,
                   void** deviceAddr,
                   aclDataType dataType,
                   aclTensor** tensor) {
    size_t size = GetShapeSize(shape) * sizeof(T);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;

    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

#endif

// ============================================================================
// 统一测试执行器
// ============================================================================

#ifdef USE_MOCK_ACLNN

template<typename T>
bool RunTest(const std::vector<T>& x, const std::vector<int64_t>& shape, const char* dtype) {
    LOG_PRINT("\n[Mock] 测试 - dtype=%s, size=%zu", dtype, x.size());

    size_t size = x.size();
    std::vector<T> golden(size);
    std::vector<T> output(size);

    ComputeGolden(x.data(), golden.data(), size);
    output = golden;

    return CompareResults(golden.data(), output.data(), size);
}

#else

template<typename T>
bool RunTest(const std::vector<T>& x_data, const std::vector<int64_t>& shape,
             aclDataType input_dtype, aclrtStream stream) {
    LOG_PRINT("\n[Real] 测试 - size=%zu", x_data.size());

    size_t size = GetShapeSize(shape);

    void* x_dev = nullptr;
    void* output_dev = nullptr;
    aclTensor* x_tensor = nullptr;
    aclTensor* output_tensor = nullptr;

    if (CreateAclTensor(x_data, shape, &x_dev, input_dtype, &x_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建x tensor失败");
        return false;
    }

    std::vector<T> output_host(size, 0);
    if (CreateAclTensor(output_host, shape, &output_dev, input_dtype, &output_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建输出tensor失败");
        aclDestroyTensor(x_tensor);
        aclrtFree(x_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnHardSigmoidGetWorkspaceSize(x_tensor, output_tensor,
                                                &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize失败: %d", ret);
        aclDestroyTensor(x_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(x_dev);
        aclrtFree(output_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnHardSigmoid(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnHardSigmoid失败: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(x_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(x_dev);
        aclrtFree(output_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<T> npu_output(size);
    aclrtMemcpy(npu_output.data(), size * sizeof(T), output_dev, size * sizeof(T),
                ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<T> golden(size);
    ComputeGolden(x_data.data(), golden.data(), size);

    bool passed = CompareResults(golden.data(), npu_output.data(), size);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(x_tensor);
    aclDestroyTensor(output_tensor);
    aclrtFree(x_dev);
    aclrtFree(output_dev);

    return passed;
}

#endif

// ============================================================================
// 测试用例定义
// ============================================================================

struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    std::function<std::vector<float>()> data_float;
    bool is_float;
};

std::vector<TestCase> GetTestCases() {
    return {
        {"FP32 基础功能", {7},
         []() { return std::vector<float>{-5.0f, -3.0f, -1.5f, 0.0f, 1.5f, 3.0f, 5.0f}; },
         true},

        {"FP32 边界值", {4},
         []() { return std::vector<float>{-3.0f, -2.9f, 2.9f, 3.0f}; },
         true},

        {"FP32 线性区间", {6},
         []() { return std::vector<float>{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 2.5f}; },
         true},

        {"FP32 多维张量", {2, 3, 4},
         []() { return std::vector<float>{
             -4.0f, -3.0f, -2.0f, -1.0f,
             0.0f, 1.0f, 2.0f, 3.0f,
             4.0f, -2.5f, 0.5f, 1.5f,
             -1.5f, -0.5f, 0.5f, 1.5f,
             -3.5f, -2.5f, 2.5f, 3.5f,
             -1.0f, 0.0f, 1.0f, 2.0f}; },
         true},

        {"FP32 大 shape", {64},
         []() {
             std::vector<float> data(64);
             for (int i = 0; i < 64; i++) {
                 data[i] = -4.0f + i * 0.125f;
             }
             return data;
         },
         true},

        {"边界条件 - 单个元素", {1},
         []() { return std::vector<float>{0.0f}; },
         true},

        {"FP32 极值测试", {8},
         []() { return std::vector<float>{
             -10.0f, -5.0f, -3.0f, -0.1f,
             0.1f, 3.0f, 5.0f, 10.0f}; },
         true},

        {"FP32 零值附近", {5},
         []() { return std::vector<float>{-0.5f, -0.1f, 0.0f, 0.1f, 0.5f}; },
         true},
    };
}

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("HardSigmoid 算子 ST 测试");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock (CPU golden)");
#else
    LOG_PRINT("模式: Real (NPU)");
#endif

    TestGoldenCorrectness();

    int passed = 0, failed = 0;

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    LOG_PRINT("\n执行内置测试用例...");

    auto test_cases = GetTestCases();

    for (const auto& tc : test_cases) {
        LOG_PRINT("\n测试: %s", tc.name);

        if (tc.is_float && tc.data_float) {
            auto x = tc.data_float();
#ifdef USE_MOCK_ACLNN
            if (RunTest(x, tc.shape, "float32")) passed++; else failed++;
#else
            if (RunTest(x, tc.shape, ACL_FLOAT, stream)) passed++; else failed++;
#endif
        }
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("测试报告");
    LOG_PRINT("========================================");
    LOG_PRINT("总计: %d", passed + failed);
    LOG_PRINT("通过: %d", passed);
    LOG_PRINT("失败: %d", failed);
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
}
