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
 * @file test_geir_fast_gelu_v2.cpp
 * @brief FastGeluV2 ACLNN 多数据类型 + 多参数配置 调用示例
 *
 * 本示例展示 FastGeluV2 在不同数据类型（float32/float16）和不同标量参数
 * (a, b) 配置下的端到端调用流程，并自动校验计算精度。
 *
 * 与 test_aclnn_fast_gelu_v2.cpp 的区别：
 * - 基础示例 (test_aclnn_*.cpp): 单次 float32 调用，展示基本流程
 * - 本示例 (test_geir_*.cpp):    多 dtype + 多参数组合，展示高级用法
 *
 * 覆盖场景：
 *   1. float32 + 默认参数 (a=-0.5, b=-0.7978845608)
 *   2. float32 + 自定义参数 (a=0.7978845608, b=-0.044715)
 *   3. float16 + 默认参数（展示低精度 dtype 调用方式）
 *   4. 多维度 shape [4, 8] 验证
 *
 * 编译运行:
 *   cd examples && bash run.sh --geir
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <random>
#include <string>

#include "acl/acl.h"
#include "aclnn_fast_gelu_v2.h"

// ============================================================================
// Macros
// ============================================================================

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// Helper functions
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

std::string FormatShape(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

// IEEE 754 float32 <-> float16 software conversion
static inline uint16_t FloatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00 | (mant ? 0x200 : 0));
    } else if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000;
        uint32_t shift = 14 - exp;
        uint32_t half_mant = mant >> shift;
        if ((mant >> (shift - 1)) & 1) half_mant += 1;
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t round_bit = (mant >> 12) & 1;
    uint16_t result = static_cast<uint16_t>(sign | (exp << 10) | half_mant);
    if (round_bit) result += 1;
    return result;
}

static inline float HalfToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp -= 1; }
            mant &= 0x3FF;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000 | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// ============================================================================
// CPU Golden Reference
// ============================================================================

void ComputeGolden(const float* x, float* output, size_t size, float a, float b) {
    const double eps = 1e-12;
    for (size_t i = 0; i < size; ++i) {
        double xd = static_cast<double>(x[i]);
        double x_eps = xd + eps;
        double sgn_x = x_eps / std::abs(x_eps);
        double abs_x = std::abs(xd);
        double neg_b = static_cast<double>(-b);
        double clipped = std::min(abs_x, neg_b);
        double shifted = clipped + static_cast<double>(b);
        double squared = shifted * shifted;
        double scaled = (static_cast<double>(a) / 2.0) * squared + 0.5;
        double inner = sgn_x * scaled + 0.5;
        output[i] = static_cast<float>(xd * inner);
    }
}

// ============================================================================
// Test case structure
// ============================================================================

struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    aclDataType dtype;
    double a;
    double b;
    std::vector<float> input_data;  // float32 source data
};

// ============================================================================
// Run a single test case
// ============================================================================

bool RunTestCase(const TestCase& tc, aclrtStream stream) {
    int64_t totalSize = GetShapeSize(tc.shape);
    std::string shapeStr = FormatShape(tc.shape);
    const char* dtypeName = (tc.dtype == ACL_FLOAT) ? "float32" : "float16";
    size_t elemBytes = (tc.dtype == ACL_FLOAT) ? 4 : 2;
    size_t byteSize = static_cast<size_t>(totalSize) * elemBytes;

    LOG_PRINT("\n--- %s ---", tc.name);
    LOG_PRINT("  Shape=%s, dtype=%s, a=%.10f, b=%.10f, elements=%ld",
              shapeStr.c_str(), dtypeName, tc.a, tc.b, static_cast<long>(totalSize));

    // Prepare input bytes in target dtype
    std::vector<uint8_t> inputBytes(byteSize, 0);
    if (tc.dtype == ACL_FLOAT) {
        std::memcpy(inputBytes.data(), tc.input_data.data(), byteSize);
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(inputBytes.data());
        for (int64_t i = 0; i < totalSize; ++i) {
            dst[i] = FloatToHalf(tc.input_data[i]);
        }
    }

    // Allocate device memory
    void* xDev = nullptr;
    void* outDev = nullptr;
    aclrtMalloc(&xDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(xDev, byteSize, inputBytes.data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMalloc(&outDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);

    // Create tensors
    auto strides = ComputeStrides(tc.shape);
    aclTensor* xTensor = aclCreateTensor(tc.shape.data(), tc.shape.size(), tc.dtype,
                                          strides.data(), 0, ACL_FORMAT_ND,
                                          tc.shape.data(), tc.shape.size(), xDev);
    aclTensor* outTensor = aclCreateTensor(tc.shape.data(), tc.shape.size(), tc.dtype,
                                            strides.data(), 0, ACL_FORMAT_ND,
                                            tc.shape.data(), tc.shape.size(), outDev);

    // Phase 1: GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnFastGeluV2GetWorkspaceSize(xTensor, tc.a, tc.b, outTensor,
                                                &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] GetWorkspaceSize failed: %d", ret);
        aclDestroyTensor(xTensor); aclDestroyTensor(outTensor);
        aclrtFree(xDev); aclrtFree(outDev);
        return false;
    }

    // Phase 2: Execute
    void* workspace = nullptr;
    if (workspaceSize > 0) aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ret = aclnnFastGeluV2(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [FAIL] aclnnFastGeluV2 execution failed: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(xTensor); aclDestroyTensor(outTensor);
        aclrtFree(xDev); aclrtFree(outDev);
        return false;
    }
    aclrtSynchronizeStream(stream);

    // Read back output
    std::vector<uint8_t> outBytes(byteSize, 0);
    aclrtMemcpy(outBytes.data(), byteSize, outDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<float> npuOutput(totalSize, 0.0f);
    if (tc.dtype == ACL_FLOAT) {
        std::memcpy(npuOutput.data(), outBytes.data(), byteSize);
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(outBytes.data());
        for (int64_t i = 0; i < totalSize; ++i) {
            npuOutput[i] = HalfToFloat(src[i]);
        }
    }

    // Compute golden using quantized inputs
    std::vector<float> goldenInput(totalSize);
    if (tc.dtype == ACL_FLOAT) {
        goldenInput = tc.input_data;
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(inputBytes.data());
        for (int64_t i = 0; i < totalSize; ++i) {
            goldenInput[i] = HalfToFloat(src[i]);
        }
    }

    std::vector<float> golden(totalSize, 0.0f);
    ComputeGolden(goldenInput.data(), golden.data(), totalSize,
                  static_cast<float>(tc.a), static_cast<float>(tc.b));

    // Apply output quantization to golden for fp16
    if (tc.dtype == ACL_FLOAT16) {
        for (int64_t i = 0; i < totalSize; ++i) {
            golden[i] = HalfToFloat(FloatToHalf(golden[i]));
        }
    }

    // Compare
    int mismatch = 0;
    const double rtol = 1e-3, atol = 1e-3;
    for (int64_t i = 0; i < totalSize; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(npuOutput[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));
        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 3) {
                LOG_PRINT("  Mismatch [%ld]: expected=%.8f, actual=%.8f, diff=%.8e",
                          static_cast<long>(i), golden[i], npuOutput[i], diff);
            }
        }
    }

    bool pass = (mismatch == 0);
    LOG_PRINT("  Result: %s (%d/%ld elements match)", pass ? "PASS" : "FAIL",
              static_cast<int>(totalSize - mismatch), static_cast<long>(totalSize));

    // Cleanup
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(outTensor);
    aclrtFree(xDev);
    aclrtFree(outDev);

    return pass;
}

// ============================================================================
// Generate random data
// ============================================================================

std::vector<float> RandomData(int64_t size, float low, float high, unsigned seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<float> data(size);
    for (int64_t i = 0; i < size; ++i) data[i] = dist(rng);
    return data;
}

// ============================================================================
// Main
// ============================================================================

int main() {
    LOG_PRINT("========================================");
    LOG_PRINT("FastGeluV2 Multi-dtype/Multi-param Example");
    LOG_PRINT("========================================");

    // Initialize ACL
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    aclrtStream stream;
    aclrtCreateStream(&stream);
    LOG_PRINT("[INFO] ACL runtime initialized, device=%d", deviceId);

    // Define test cases
    std::vector<TestCase> cases = {
        // Case 1: float32 + default params
        {"Case 1: float32, default params, shape=[8]",
         {8}, ACL_FLOAT, -0.5, -0.7978845608,
         {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f}},

        // Case 2: float32 + custom params (GELU-like)
        {"Case 2: float32, custom params (a=0.7979, b=-0.0447), shape=[8]",
         {8}, ACL_FLOAT, 0.7978845608, -0.044715,
         {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f}},

        // Case 3: float16 + default params
        {"Case 3: float16, default params, shape=[16]",
         {16}, ACL_FLOAT16, -0.5, -0.7978845608,
         RandomData(16, -3.0f, 3.0f, 100)},

        // Case 4: float32, multi-dim shape [4, 8]
        {"Case 4: float32, default params, shape=[4,8]",
         {4, 8}, ACL_FLOAT, -0.5, -0.7978845608,
         RandomData(32, -5.0f, 5.0f, 200)},
    };

    // Execute all test cases
    int passed = 0, failed = 0;
    for (const auto& tc : cases) {
        if (RunTestCase(tc, stream)) {
            passed++;
        } else {
            failed++;
        }
    }

    // Summary
    LOG_PRINT("\n========================================");
    LOG_PRINT("Summary: %d passed, %d failed (out of %zu)", passed, failed, cases.size());
    LOG_PRINT("Result: %s", failed == 0 ? "ALL PASS" : "FAILED");
    LOG_PRINT("========================================");

    // Cleanup
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    LOG_PRINT("[INFO] Resources released. Done.");

    return failed == 0 ? 0 : 1;
}
