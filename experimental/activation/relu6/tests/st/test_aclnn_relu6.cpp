/**
 * @file test_aclnn_relu6.cpp
 * @brief Relu6 算子 ST 测试代码
 *
 * 功能：验证 Relu6 算子 y = min(max(x, 0), 6) 的计算正确性
 * 公式：relu6(x) = clamp(x, 0, 6)
 *
 * 迭代三全量覆盖：
 * - 4 种 dtype：float16, float, int32, bfloat16
 * - 5 类 shape：1D, 2D, 3D, 4D, 5D
 * - 边界场景：全0, 全6, 全负数, 全大于6, 单元素, 大张量
 * - 特殊值：-Inf, +Inf, NaN, 极大值, 极小值, int32极值
 * - 非对齐：1D(33), 2D(7x11), 3D(3x5x7)
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>
#include <algorithm>
#include <cstring>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_relu6.h"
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
// Float16 辅助转换（使用 uint16_t 表示 float16 数据）
// ============================================================================

/**
 * float 转 uint16_t (IEEE 754 half precision)
 * 使用标准位操作实现，不依赖编译器内置
 */
static uint16_t FloatToHalf(float val) {
    uint32_t f;
    memcpy(&f, &val, sizeof(uint32_t));

    uint32_t sign = (f >> 31) & 0x1;
    uint32_t exp  = (f >> 23) & 0xFF;
    uint32_t frac = f & 0x7FFFFF;

    // NaN / Inf
    if (exp == 0xFF) {
        uint16_t h = (sign << 15) | 0x7C00;
        if (frac != 0) h |= 0x0200; // NaN
        return h;
    }

    // 零
    if (exp == 0 && frac == 0) {
        return (sign << 15);
    }

    // 次正规数
    if (exp < 103) {
        return (sign << 15); // flush to zero
    }

    // 溢出到 Inf
    if (exp > 142) {
        return (sign << 15) | 0x7C00;
    }

    // 正规数转换
    uint32_t h_exp = exp - 127 + 15;
    uint32_t h_frac = frac >> 13; // 截断到 10 位

    return (sign << 15) | (h_exp << 10) | h_frac;
}

/**
 * uint16_t (half) 转 float
 */
static float HalfToFloat(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;

    uint32_t f;
    if (exp == 0) {
        if (frac == 0) {
            f = sign << 31;
        } else {
            // 次正规数
            exp = 1;
            while ((frac & 0x400) == 0) {
                frac <<= 1;
                exp--;
            }
            frac &= 0x3FF;
            f = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
        }
    } else if (exp == 0x1F) {
        f = (sign << 31) | (0xFF << 23) | (frac << 13);
    } else {
        f = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13);
    }

    float result;
    memcpy(&result, &f, sizeof(float));
    return result;
}

// ============================================================================
// BFloat16 辅助转换（使用 uint16_t 表示 bfloat16 数据）
// ============================================================================

/**
 * float 转 uint16_t (bfloat16 - 截断高 16 位)
 */
static uint16_t FloatToBFloat16(float val) {
    uint32_t f;
    memcpy(&f, &val, sizeof(uint32_t));
    return static_cast<uint16_t>(f >> 16);
}

/**
 * uint16_t (bfloat16) 转 float
 */
static float BFloat16ToFloat(uint16_t h) {
    uint32_t f = static_cast<uint32_t>(h) << 16;
    float result;
    memcpy(&result, &f, sizeof(float));
    return result;
}

// ============================================================================
// CPU Golden 计算函数
// ============================================================================

/**
 * Relu6 CPU Golden Reference: min(max(x, 0), 6)
 *
 * 模板函数，支持 float 和 uint16_t (half) 类型。
 * 对于 float16，内部使用 float 计算，最后转换回 half 表示。
 */
template<typename T>
void ComputeGolden(const T* input, T* output, size_t size);

// float 特化版本
template<>
void ComputeGolden<float>(const float* input, float* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        float val = input[i];
        // Relu6: y = min(max(x, 0), 6)
        val = std::max(val, 0.0f);
        val = std::min(val, 6.0f);
        output[i] = val;
    }
}

// uint16_t (half) 特化版本：使用 float 中转计算
template<>
void ComputeGolden<uint16_t>(const uint16_t* input, uint16_t* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        float val = HalfToFloat(input[i]);
        // Relu6: y = min(max(x, 0), 6)
        val = std::max(val, 0.0f);
        val = std::min(val, 6.0f);
        output[i] = FloatToHalf(val);
    }
}

/**
 * int32 CPU Golden Reference: min(max(x, 0), 6)
 */
template<>
void ComputeGolden<int32_t>(const int32_t* input, int32_t* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        int32_t val = input[i];
        val = std::max(val, static_cast<int32_t>(0));
        val = std::min(val, static_cast<int32_t>(6));
        output[i] = val;
    }
}

/**
 * bfloat16 (uint16_t 存储) CPU Golden Reference: min(max(x, 0), 6)
 * 内部使用 float 中转计算
 */
void ComputeGoldenBFloat16(const uint16_t* input, uint16_t* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        float val = BFloat16ToFloat(input[i]);
        val = std::max(val, 0.0f);
        val = std::min(val, 6.0f);
        output[i] = FloatToBFloat16(val);
    }
}

// ============================================================================
// 精度比对函数
// ============================================================================

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size,
                    double rtol = 1e-5, double atol = 1e-8) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(golden[i]);
        double a = static_cast<double>(actual[i]);
        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::abs(g);

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f",
                         i, g, a, diff);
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

/**
 * float16 (uint16_t) 精度比对特化版本
 * 转换为 float 后使用 half 容差比对
 */
template<>
bool CompareResults<uint16_t>(const uint16_t* golden, const uint16_t* actual, size_t size,
                              double rtol, double atol) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(HalfToFloat(golden[i]));
        double a = static_cast<double>(HalfToFloat(actual[i]));

        // NaN 特殊处理
        bool g_nan = std::isnan(g);
        bool a_nan = std::isnan(a);
        if (g_nan && a_nan) continue;
        if (g_nan || a_nan) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%s, 实际=%s",
                         i, g_nan ? "NaN" : std::to_string(g).c_str(),
                         a_nan ? "NaN" : std::to_string(a).c_str());
            }
            continue;
        }

        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::abs(g);

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f",
                         i, g, a, diff);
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
// BFloat16 精度比对函数
// ============================================================================

/**
 * 判断 bfloat16 值是否为 NaN
 */
static bool IsBFloat16NaN(uint16_t h) {
    uint32_t exp = (h >> 7) & 0xFF;
    uint32_t frac = h & 0x7F;
    return (exp == 0xFF && frac != 0);
}

/**
 * bfloat16 (uint16_t) 精度比对（含 NaN 处理，容差 atol=1e-2）
 * 转换为 float 后使用 bfloat16 容差比对（精度低于 float16）
 */
bool CompareResultsBFloat16(const uint16_t* golden, const uint16_t* actual, size_t size,
                            double rtol = 1e-2, double atol = 1e-2) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(BFloat16ToFloat(golden[i]));
        double a = static_cast<double>(BFloat16ToFloat(actual[i]));

        // NaN 特殊处理
        bool g_nan = IsBFloat16NaN(golden[i]);
        bool a_nan = IsBFloat16NaN(actual[i]);
        if (g_nan && a_nan) continue;
        if (g_nan || a_nan) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%s, 实际=%s",
                         i, g_nan ? "NaN" : std::to_string(g).c_str(),
                         a_nan ? "NaN" : std::to_string(a).c_str());
            }
            continue;
        }

        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::abs(g);

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f",
                         i, g, a, diff);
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

/**
 * int32 精度比对：精确匹配，无容差
 */
bool CompareResultsInt32(const int32_t* golden, const int32_t* actual, size_t size) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        if (golden[i] != actual[i]) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%d, 实际=%d",
                         i, golden[i], actual[i]);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] 所有 %zu 个元素精确匹配", size);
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

    // 测试 1: float 普通值
    {
        float input[] = {-5.0f, -1.0f, 0.0f, 1.5f, 3.0f, 6.0f, 7.0f, 100.0f};
        float expected[] = {0.0f, 0.0f, 0.0f, 1.5f, 3.0f, 6.0f, 6.0f, 6.0f};
        float output[8];

        ComputeGolden(input, output, 8);

        LOG_PRINT("\n测试 1: float 普通值 Relu6");
        bool match = CompareResults(expected, output, 8);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    // 测试 2: float 边界值
    {
        float input[] = {0.0f, 6.0f, -0.0f, 5.999f, 6.001f};
        float expected[] = {0.0f, 6.0f, 0.0f, 5.999f, 6.0f};
        float output[5];

        ComputeGolden(input, output, 5);

        LOG_PRINT("\n测试 2: float 边界值 Relu6");
        bool match = CompareResults(expected, output, 5);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    // 测试 3: uint16_t (float16) 普通值
    {
        float raw_input[] = {-5.0f, -1.0f, 0.0f, 1.5f, 3.0f, 6.0f, 7.0f, 100.0f};
        uint16_t input[8];
        uint16_t expected[8];
        uint16_t output[8];
        for (int i = 0; i < 8; i++) {
            input[i] = FloatToHalf(raw_input[i]);
            float g = std::max(raw_input[i], 0.0f);
            g = std::min(g, 6.0f);
            expected[i] = FloatToHalf(g);
        }

        ComputeGolden(input, output, 8);

        LOG_PRINT("\n测试 3: float16 普通值 Relu6");
        bool match = CompareResults(expected, output, 8, 1e-3, 1e-3);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    // 测试 4: int32 普通值
    {
        int32_t input[] = {-5, -1, 0, 1, 3, 6, 7, 100};
        int32_t expected[] = {0, 0, 0, 1, 3, 6, 6, 6};
        int32_t output[8];

        ComputeGolden(input, output, 8);

        LOG_PRINT("\n测试 4: int32 普通值 Relu6");
        bool match = CompareResultsInt32(expected, output, 8);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    // 测试 5: int32 边界值
    {
        int32_t input[] = {0, 6, -100, 5, 7};
        int32_t expected[] = {0, 6, 0, 5, 6};
        int32_t output[5];

        ComputeGolden(input, output, 5);

        LOG_PRINT("\n测试 5: int32 边界值 Relu6");
        bool match = CompareResultsInt32(expected, output, 5);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    // 测试 6: bfloat16 普通值
    {
        float raw_input[] = {-5.0f, -1.0f, 0.0f, 1.5f, 3.0f, 6.0f, 7.0f, 100.0f};
        uint16_t input[8];
        uint16_t expected[8];
        uint16_t output[8];
        for (int i = 0; i < 8; i++) {
            input[i] = FloatToBFloat16(raw_input[i]);
            float g = std::max(raw_input[i], 0.0f);
            g = std::min(g, 6.0f);
            expected[i] = FloatToBFloat16(g);
        }

        ComputeGoldenBFloat16(input, output, 8);

        LOG_PRINT("\n测试 6: bfloat16 普通值 Relu6");
        bool match = CompareResultsBFloat16(expected, output, 8, 1e-2, 1e-2);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    // 测试 7: float 特殊值（Inf, NaN）
    {
        float input[] = {0.0f, 3.0f, std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()};
        float output[5];

        ComputeGolden(input, output, 5);

        LOG_PRINT("\n测试 7: float 特殊值 Relu6 (Inf, NaN)");
        bool pass = true;

        if (output[0] != 0.0f) { LOG_PRINT("  失败: 0.0 -> %.6f (期望 0.0)", output[0]); pass = false; }
        if (output[1] != 3.0f) { LOG_PRINT("  失败: 3.0 -> %.6f (期望 3.0)", output[1]); pass = false; }
        if (output[2] != 6.0f) { LOG_PRINT("  失败: +Inf -> %.6f (期望 6.0)", output[2]); pass = false; }
        if (output[3] != 0.0f) { LOG_PRINT("  失败: -Inf -> %.6f (期望 0.0)", output[3]); pass = false; }
        if (!std::isnan(output[4])) { LOG_PRINT("  失败: NaN -> %.6f (期望 NaN)", output[4]); pass = false; }

        LOG_PRINT("  结果: %s", pass ? "PASS" : "FAIL");
    }

    LOG_PRINT("\n========================================");
}

// ============================================================================
// Real 模式辅助函数
// ============================================================================

#ifndef USE_MOCK_ACLNN

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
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

/**
 * Mock 模式测试执行器：CPU Golden 直接作为输出，验证测试框架流程
 * 支持 4 种 dtype：float16, float, int32, bfloat16
 */

// float 类型 Mock 执行器
bool RunTestFloat(const std::vector<float>& input,
                  const std::vector<int64_t>& shape,
                  const char* dtype,
                  double rtol, double atol) {
    LOG_PRINT("\n[Mock] 测试 - dtype=%s, shape=", dtype);
    for (size_t i = 0; i < shape.size(); i++) {
        printf("%ld%s", shape[i], i == shape.size() - 1 ? "" : "x");
    }
    printf(", size=%zu\n", input.size());

    size_t size = input.size();
    std::vector<float> golden(size);
    std::vector<float> output(size);

    ComputeGolden(input.data(), golden.data(), size);
    output = golden;

    return CompareResults(golden.data(), output.data(), size, rtol, atol);
}

// float16 类型 Mock 执行器
bool RunTestHalf(const std::vector<uint16_t>& input,
                 const std::vector<int64_t>& shape,
                 const char* dtype,
                 double rtol, double atol) {
    LOG_PRINT("\n[Mock] 测试 - dtype=%s, shape=", dtype);
    for (size_t i = 0; i < shape.size(); i++) {
        printf("%ld%s", shape[i], i == shape.size() - 1 ? "" : "x");
    }
    printf(", size=%zu\n", input.size());

    size_t size = input.size();
    std::vector<uint16_t> golden(size);
    std::vector<uint16_t> output(size);

    ComputeGolden(input.data(), golden.data(), size);
    output = golden;

    return CompareResults<uint16_t>(golden.data(), output.data(), size, rtol, atol);
}

// int32 类型 Mock 执行器（精确匹配，无容差）
bool RunTestInt32(const std::vector<int32_t>& input,
                  const std::vector<int64_t>& shape,
                  const char* dtype,
                  double rtol, double atol) {
    LOG_PRINT("\n[Mock] 测试 - dtype=%s, shape=", dtype);
    for (size_t i = 0; i < shape.size(); i++) {
        printf("%ld%s", shape[i], i == shape.size() - 1 ? "" : "x");
    }
    printf(", size=%zu\n", input.size());

    size_t size = input.size();
    std::vector<int32_t> golden(size);
    std::vector<int32_t> output(size);

    ComputeGolden(input.data(), golden.data(), size);
    output = golden;

    return CompareResultsInt32(golden.data(), output.data(), size);
}

// bfloat16 类型 Mock 执行器
bool RunTestBFloat16(const std::vector<uint16_t>& input,
                     const std::vector<int64_t>& shape,
                     const char* dtype,
                     double rtol, double atol) {
    LOG_PRINT("\n[Mock] 测试 - dtype=%s, shape=", dtype);
    for (size_t i = 0; i < shape.size(); i++) {
        printf("%ld%s", shape[i], i == shape.size() - 1 ? "" : "x");
    }
    printf(", size=%zu\n", input.size());

    size_t size = input.size();
    std::vector<uint16_t> golden(size);
    std::vector<uint16_t> output(size);

    ComputeGoldenBFloat16(input.data(), golden.data(), size);
    output = golden;

    return CompareResultsBFloat16(golden.data(), output.data(), size, rtol, atol);
}

#else

/**
 * Real 模式测试执行器：真实 NPU 执行，与 CPU Golden 比对
 */

/**
 * Real 模式测试执行器（float）
 */
bool RunTestRealFloat(const std::vector<float>& input_data,
                      const std::vector<int64_t>& shape,
                      aclDataType input_dtype,
                      aclrtStream stream,
                      double rtol, double atol) {
    size_t size = GetShapeSize(shape);

    void* input_dev = nullptr;
    void* output_dev = nullptr;
    aclTensor* input_tensor = nullptr;
    aclTensor* output_tensor = nullptr;

    LOG_PRINT("\n[Real] 测试 - dtype=float, size=%zu", size);

    if (CreateAclTensor(input_data, shape, &input_dev, input_dtype, &input_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 input tensor 失败");
        return false;
    }

    std::vector<float> output_host(size, 0);
    if (CreateAclTensor(output_host, shape, &output_dev, input_dtype, &output_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 output tensor 失败");
        aclDestroyTensor(input_tensor);
        aclrtFree(input_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnRelu6GetWorkspaceSize(input_tensor, output_tensor,
                                          &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize 失败: %d", ret);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnRelu6(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnRelu6 失败: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<float> npu_output(size);
    aclrtMemcpy(npu_output.data(), size * sizeof(float), output_dev, size * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<float> golden(size);
    ComputeGolden(input_data.data(), golden.data(), size);

    bool passed = CompareResults(golden.data(), npu_output.data(), size, rtol, atol);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(input_tensor);
    aclDestroyTensor(output_tensor);
    aclrtFree(input_dev);
    aclrtFree(output_dev);

    return passed;
}

/**
 * Real 模式测试执行器（float16）
 */
bool RunTestRealFloat16(const std::vector<uint16_t>& input_data,
                        const std::vector<int64_t>& shape,
                        aclDataType input_dtype,
                        aclrtStream stream,
                        double rtol, double atol) {
    size_t size = GetShapeSize(shape);

    void* input_dev = nullptr;
    void* output_dev = nullptr;
    aclTensor* input_tensor = nullptr;
    aclTensor* output_tensor = nullptr;

    LOG_PRINT("\n[Real] 测试 - dtype=float16, size=%zu", size);

    if (CreateAclTensor(input_data, shape, &input_dev, input_dtype, &input_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 input tensor 失败");
        return false;
    }

    std::vector<uint16_t> output_host(size, 0);
    if (CreateAclTensor(output_host, shape, &output_dev, input_dtype, &output_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 output tensor 失败");
        aclDestroyTensor(input_tensor);
        aclrtFree(input_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnRelu6GetWorkspaceSize(input_tensor, output_tensor,
                                          &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize 失败: %d", ret);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnRelu6(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnRelu6 失败: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<uint16_t> npu_output(size);
    aclrtMemcpy(npu_output.data(), size * sizeof(uint16_t), output_dev, size * sizeof(uint16_t),
                ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<uint16_t> golden(size);
    ComputeGolden(input_data.data(), golden.data(), size);

    bool passed = CompareResults(golden.data(), npu_output.data(), size, rtol, atol);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(input_tensor);
    aclDestroyTensor(output_tensor);
    aclrtFree(input_dev);
    aclrtFree(output_dev);

    return passed;
}

/**
 * Real 模式测试执行器（int32，精确匹配）
 */
bool RunTestRealInt32(const std::vector<int32_t>& input_data,
                      const std::vector<int64_t>& shape,
                      aclDataType input_dtype,
                      aclrtStream stream,
                      double rtol, double atol) {
    size_t size = GetShapeSize(shape);

    void* input_dev = nullptr;
    void* output_dev = nullptr;
    aclTensor* input_tensor = nullptr;
    aclTensor* output_tensor = nullptr;

    LOG_PRINT("\n[Real] 测试 - dtype=int32, size=%zu", size);

    if (CreateAclTensor(input_data, shape, &input_dev, input_dtype, &input_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 input tensor 失败");
        return false;
    }

    std::vector<int32_t> output_host(size, 0);
    if (CreateAclTensor(output_host, shape, &output_dev, input_dtype, &output_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 output tensor 失败");
        aclDestroyTensor(input_tensor);
        aclrtFree(input_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnRelu6GetWorkspaceSize(input_tensor, output_tensor,
                                          &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize 失败: %d", ret);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnRelu6(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnRelu6 失败: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<int32_t> npu_output(size);
    aclrtMemcpy(npu_output.data(), size * sizeof(int32_t), output_dev, size * sizeof(int32_t),
                ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<int32_t> golden(size);
    ComputeGolden(input_data.data(), golden.data(), size);

    bool passed = CompareResultsInt32(golden.data(), npu_output.data(), size);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(input_tensor);
    aclDestroyTensor(output_tensor);
    aclrtFree(input_dev);
    aclrtFree(output_dev);

    return passed;
}

/**
 * Real 模式测试执行器（bfloat16）
 */
bool RunTestRealBFloat16(const std::vector<uint16_t>& input_data,
                         const std::vector<int64_t>& shape,
                         aclDataType input_dtype,
                         aclrtStream stream,
                         double rtol, double atol) {
    size_t size = GetShapeSize(shape);

    void* input_dev = nullptr;
    void* output_dev = nullptr;
    aclTensor* input_tensor = nullptr;
    aclTensor* output_tensor = nullptr;

    LOG_PRINT("\n[Real] 测试 - dtype=bfloat16, size=%zu", size);

    if (CreateAclTensor(input_data, shape, &input_dev, input_dtype, &input_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 input tensor 失败");
        return false;
    }

    std::vector<uint16_t> output_host(size, 0);
    if (CreateAclTensor(output_host, shape, &output_dev, input_dtype, &output_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建 output tensor 失败");
        aclDestroyTensor(input_tensor);
        aclrtFree(input_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnRelu6GetWorkspaceSize(input_tensor, output_tensor,
                                          &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize 失败: %d", ret);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnRelu6(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnRelu6 失败: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(input_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(input_dev);
        aclrtFree(output_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<uint16_t> npu_output(size);
    aclrtMemcpy(npu_output.data(), size * sizeof(uint16_t), output_dev, size * sizeof(uint16_t),
                ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<uint16_t> golden(size);
    ComputeGoldenBFloat16(input_data.data(), golden.data(), size);

    bool passed = CompareResultsBFloat16(golden.data(), npu_output.data(), size, rtol, atol);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(input_tensor);
    aclDestroyTensor(output_tensor);
    aclrtFree(input_dev);
    aclrtFree(output_dev);

    return passed;
}

#endif

// ============================================================================
// 测试用例定义
// ============================================================================

/**
 * 测试用例结构体
 * - name: 用例名称
 * - shape: 张量形状
 * - data_float: float 数据生成函数 (用于 float 类型)
 * - data_half: float16 数据生成函数 (uint16_t 存储)
 * - data_int32: int32 数据生成函数
 * - data_bfloat16: bfloat16 数据生成函数 (uint16_t 存储)
 * - dtype: 数据类型标识 (0=float, 1=float16, 2=int32, 3=bfloat16)
 * - rtol/atol: 精度容差
 */
struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    std::function<std::vector<float>()> data_float;
    std::function<std::vector<uint16_t>()> data_half;
    std::function<std::vector<int32_t>()> data_int32;
    std::function<std::vector<uint16_t>()> data_bfloat16;
    int dtype;  // 0=float, 1=float16, 2=int32, 3=bfloat16
    double rtol;
    double atol;
};

// 数据类型标识枚举
enum DtypeType {
    DTYPE_FLOAT = 0,
    DTYPE_FLOAT16 = 1,
    DTYPE_INT32 = 2,
    DTYPE_BFLOAT16 = 3
};

/**
 * 数据模式生成器：循环填充 负数/[0,6]/大于6 的混合值
 */
template<typename T>
std::vector<T> GenerateMixedFloatData(int size) {
    std::vector<T> data(size);
    float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
    for (int i = 0; i < size; i++) {
        data[i] = static_cast<T>(pattern[i % 10]);
    }
    return data;
}

std::vector<uint16_t> GenerateMixedHalfData(int size) {
    std::vector<uint16_t> data(size);
    float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
    for (int i = 0; i < size; i++) {
        data[i] = FloatToHalf(pattern[i % 10]);
    }
    return data;
}

std::vector<int32_t> GenerateMixedInt32Data(int size) {
    std::vector<int32_t> data(size);
    int32_t pattern[] = {-100, -5, 0, 1, 3, 5, 6, 7, 10, 1000};
    for (int i = 0; i < size; i++) {
        data[i] = pattern[i % 10];
    }
    return data;
}

std::vector<uint16_t> GenerateMixedBFloat16Data(int size) {
    std::vector<uint16_t> data(size);
    float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
    for (int i = 0; i < size; i++) {
        data[i] = FloatToBFloat16(pattern[i % 10]);
    }
    return data;
}

/**
 * 获取全量 ST 测试用例
 * 覆盖：4 种 dtype (float16/float/int32/bfloat16)，5 类 shape (1D~5D)，9 种边界场景
 */
std::vector<TestCase> GetTestCases() {
    return {
        // ====================================================================
        // float16 测试用例 (迭代一 + 迭代二保留)
        // ====================================================================

        // TC-1D-002: float16 小 1D 混合值 (基础 shape)
        {"float16-1D-1024-混合值", {1024},
         nullptr, []() { return GenerateMixedHalfData(1024); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // float16 2D 基础 shape (32x32)
        {"float16-2D-32x32-混合值", {32, 32},
         nullptr, []() { return GenerateMixedHalfData(1024); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // 边界值: float16 全 0 输入
        {"float16-2D-32x32-全0", {32, 32},
         nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToHalf(0.0f)); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // 边界值: float16 全 6 输入
        {"float16-2D-32x32-全6", {32, 32},
         nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToHalf(6.0f)); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // 边界值: float16 全负数输入
        {"float16-2D-32x32-全负数", {32, 32},
         nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToHalf(-10.0f)); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // 边界值: float16 全大于 6 输入
        {"float16-2D-32x32-全大于6", {32, 32},
         nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToHalf(100.0f)); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // 特殊场景: 单元素张量
        {"float16-1D-1-单元素", {1},
         nullptr,
         []() { return std::vector<uint16_t>{FloatToHalf(-5.0f)}; },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // float16 3D 混合值 (8, 16, 32) = 4096 元素
        {"float16-3D-8x16x32-混合值", {8, 16, 32},
         nullptr, []() { return GenerateMixedHalfData(4096); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // float16 3D 中大张量 (32, 64, 128) = 262144 元素
        {"float16-3D-32x64x128-混合值", {32, 64, 128},
         nullptr, []() { return GenerateMixedHalfData(262144); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // float16 4D CV 图像格式 (1, 3, 224, 224) = 150528 元素
        {"float16-4D-1x3x224x224-CV图像", {1, 3, 224, 224},
         nullptr, []() { return GenerateMixedHalfData(150528); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // float16 4D Batch 处理格式 (2, 8, 64, 64) = 65536 元素
        {"float16-4D-2x8x64x64-Batch", {2, 8, 64, 64},
         nullptr, []() { return GenerateMixedHalfData(65536); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // float16 大 1D (65536,) = 65536 元素
        {"float16-1D-65536-大张量", {65536},
         nullptr, []() { return GenerateMixedHalfData(65536); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // float16 5D 张量 (2, 2, 4, 8, 8) = 1024 元素
        {"float16-5D-2x2x4x8x8-混合值", {2, 2, 4, 8, 8},
         nullptr, []() { return GenerateMixedHalfData(1024); },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // ====================================================================
        // float 测试用例 (迭代三新增)
        // ====================================================================

        // float 小 1D 混合值
        {"float-1D-1024-混合值", {1024},
         []() { return GenerateMixedFloatData<float>(1024); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // float 2D 混合值
        {"float-2D-32x32-混合值", {32, 32},
         []() { return GenerateMixedFloatData<float>(1024); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // 边界值: float 全 0
        {"float-2D-32x32-全0", {32, 32},
         []() { return std::vector<float>(1024, 0.0f); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // 边界值: float 全负数
        {"float-2D-32x32-全负数", {32, 32},
         []() { return std::vector<float>(1024, -10.0f); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // 边界值: float 全大于 6
        {"float-2D-32x32-全大于6", {32, 32},
         []() { return std::vector<float>(1024, 100.0f); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // float 单元素
        {"float-1D-1-单元素", {1},
         []() { return std::vector<float>{-5.0f}; },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // float 大 1D (多循环场景)
        {"float-1D-262144-大张量", {262144},
         []() { return GenerateMixedFloatData<float>(262144); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // float 4D 图像格式
        {"float-4D-1x3x224x224-CV图像", {1, 3, 224, 224},
         []() { return GenerateMixedFloatData<float>(150528); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // float 5D 张量
        {"float-5D-2x2x4x8x8-混合值", {2, 2, 4, 8, 8},
         []() { return GenerateMixedFloatData<float>(1024); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-8},

        // ====================================================================
        // int32 测试用例 (迭代三新增)
        // ====================================================================

        // int32 小 1D 混合值
        {"int32-1D-1024-混合值", {1024},
         nullptr, nullptr,
         []() { return GenerateMixedInt32Data(1024); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // int32 2D 混合值
        {"int32-2D-32x32-混合值", {32, 32},
         nullptr, nullptr,
         []() { return GenerateMixedInt32Data(1024); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // 边界值: int32 全 0
        {"int32-2D-32x32-全0", {32, 32},
         nullptr, nullptr,
         []() { return std::vector<int32_t>(1024, 0); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // 边界值: int32 全负数
        {"int32-2D-32x32-全负数", {32, 32},
         nullptr, nullptr,
         []() { return std::vector<int32_t>(1024, -100); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // 边界值: int32 全大于 6
        {"int32-2D-32x32-全大于6", {32, 32},
         nullptr, nullptr,
         []() { return std::vector<int32_t>(1024, 1000); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // int32 单元素
        {"int32-1D-1-单元素", {1},
         nullptr, nullptr,
         []() { return std::vector<int32_t>{-5}; },
         nullptr,
         DTYPE_INT32, 0, 0},

        // int32 大 1D (多循环场景)
        {"int32-1D-262144-大张量", {262144},
         nullptr, nullptr,
         []() { return GenerateMixedInt32Data(262144); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // int32 5D 张量
        {"int32-5D-2x2x4x8x8-混合值", {2, 2, 4, 8, 8},
         nullptr, nullptr,
         []() { return GenerateMixedInt32Data(1024); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // ====================================================================
        // bfloat16 测试用例 (迭代三新增)
        // ====================================================================

        // bfloat16 小 1D 混合值
        {"bfloat16-1D-1024-混合值", {1024},
         nullptr, nullptr, nullptr,
         []() { return GenerateMixedBFloat16Data(1024); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // bfloat16 2D 混合值
        {"bfloat16-2D-32x32-混合值", {32, 32},
         nullptr, nullptr, nullptr,
         []() { return GenerateMixedBFloat16Data(1024); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // 边界值: bfloat16 全 0
        {"bfloat16-2D-32x32-全0", {32, 32},
         nullptr, nullptr, nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToBFloat16(0.0f)); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // 边界值: bfloat16 全负数
        {"bfloat16-2D-32x32-全负数", {32, 32},
         nullptr, nullptr, nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToBFloat16(-10.0f)); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // 边界值: bfloat16 全大于 6
        {"bfloat16-2D-32x32-全大于6", {32, 32},
         nullptr, nullptr, nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToBFloat16(100.0f)); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // bfloat16 单元素
        {"bfloat16-1D-1-单元素", {1},
         nullptr, nullptr, nullptr,
         []() { return std::vector<uint16_t>{FloatToBFloat16(-5.0f)}; },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // bfloat16 大 1D (多循环场景)
        {"bfloat16-1D-262144-大张量", {262144},
         nullptr, nullptr, nullptr,
         []() { return GenerateMixedBFloat16Data(262144); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // bfloat16 5D 张量
        {"bfloat16-5D-2x2x4x8x8-混合值", {2, 2, 4, 8, 8},
         nullptr, nullptr, nullptr,
         []() { return GenerateMixedBFloat16Data(1024); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：边界值 - 全 6（其他 dtype 补充）
        // ====================================================================

        // float 全 6
        {"float-2D-32x32-全6", {32, 32},
         []() { return std::vector<float>(1024, 6.0f); },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // int32 全 6
        {"int32-2D-32x32-全6", {32, 32},
         nullptr, nullptr,
         []() { return std::vector<int32_t>(1024, 6); },
         nullptr,
         DTYPE_INT32, 0, 0},

        // bfloat16 全 6
        {"bfloat16-2D-32x32-全6", {32, 32},
         nullptr, nullptr, nullptr,
         []() { return std::vector<uint16_t>(1024, FloatToBFloat16(6.0f)); },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：边界值 - 包含 -Inf（浮点类型）
        // ====================================================================

        // float 包含 -Inf
        {"float-2D-128x256-包含-Inf", {128, 256},
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = -std::numeric_limits<float>::infinity();
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float16 包含 -Inf
        {"float16-2D-128x256-包含-Inf", {128, 256},
         nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = -std::numeric_limits<float>::infinity();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToHalf(data[i]);
             return result;
         },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // bfloat16 包含 -Inf
        {"bfloat16-2D-128x256-包含-Inf", {128, 256},
         nullptr, nullptr, nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = -std::numeric_limits<float>::infinity();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToBFloat16(data[i]);
             return result;
         },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：边界值 - 包含 +Inf（浮点类型）
        // ====================================================================

        // float 包含 +Inf
        {"float-2D-128x256-包含+Inf", {128, 256},
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::infinity();
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float16 包含 +Inf
        {"float16-2D-128x256-包含+Inf", {128, 256},
         nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::infinity();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToHalf(data[i]);
             return result;
         },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // bfloat16 包含 +Inf
        {"bfloat16-2D-128x256-包含+Inf", {128, 256},
         nullptr, nullptr, nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::infinity();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToBFloat16(data[i]);
             return result;
         },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：边界值 - 包含 NaN（浮点类型）
        // ====================================================================

        // float 包含 NaN
        {"float-2D-128x256-包含NaN", {128, 256},
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::quiet_NaN();
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float16 包含 NaN
        {"float16-2D-128x256-包含NaN", {128, 256},
         nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::quiet_NaN();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToHalf(data[i]);
             return result;
         },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // bfloat16 包含 NaN
        {"bfloat16-2D-128x256-包含NaN", {128, 256},
         nullptr, nullptr, nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::quiet_NaN();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToBFloat16(data[i]);
             return result;
         },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：边界值 - 包含极小值（浮点类型）
        // ====================================================================

        // float 包含极小值
        {"float-2D-128x256-包含极小值", {128, 256},
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = -std::numeric_limits<float>::max();
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float16 包含极小值
        {"float16-2D-128x256-包含极小值", {128, 256},
         nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = -65504.0f; // float16 最小值
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToHalf(data[i]);
             return result;
         },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // bfloat16 包含极小值
        {"bfloat16-2D-128x256-包含极小值", {128, 256},
         nullptr, nullptr, nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = -std::numeric_limits<float>::max();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToBFloat16(data[i]);
             return result;
         },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：边界值 - 包含极大值（浮点类型）
        // ====================================================================

        // float 包含极大值
        {"float-2D-128x256-包含极大值", {128, 256},
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::max();
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float16 包含极大值
        {"float16-2D-128x256-包含极大值", {128, 256},
         nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = 65504.0f; // float16 最大值
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToHalf(data[i]);
             return result;
         },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // bfloat16 包含极大值
        {"bfloat16-2D-128x256-包含极大值", {128, 256},
         nullptr, nullptr, nullptr,
         []() {
             std::vector<float> data(32768, 3.0f);
             data[0] = std::numeric_limits<float>::max();
             std::vector<uint16_t> result(32768);
             for (size_t i = 0; i < 32768; i++) result[i] = FloatToBFloat16(data[i]);
             return result;
         },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：边界值 - int32 极值
        // ====================================================================

        // int32 包含极大值 (INT_MAX)
        {"int32-2D-128x256-包含极大值", {128, 256},
         nullptr, nullptr,
         []() {
             std::vector<int32_t> data(32768, 3);
             data[0] = std::numeric_limits<int32_t>::max();
             return data;
         },
         nullptr,
         DTYPE_INT32, 0, 0},

        // int32 包含极小值 (INT_MIN)
        {"int32-2D-128x256-包含极小值", {128, 256},
         nullptr, nullptr,
         []() {
             std::vector<int32_t> data(32768, 3);
             data[0] = std::numeric_limits<int32_t>::min();
             return data;
         },
         nullptr,
         DTYPE_INT32, 0, 0},

        // ====================================================================
        // 迭代三 L2：特殊场景 - 单元素张量（其他 dtype 补充）
        // ====================================================================

        // float 单元素-零
        {"float-1D-1-单元素-零", {1},
         []() { return std::vector<float>{0.0f}; },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float 单元素-区间内
        {"float-1D-1-单元素-区间内", {1},
         []() { return std::vector<float>{3.5f}; },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float 单元素-6
        {"float-1D-1-单元素-6", {1},
         []() { return std::vector<float>{6.0f}; },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float 单元素-大于6
        {"float-1D-1-单元素-大于6", {1},
         []() { return std::vector<float>{10.0f}; },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // bfloat16 单元素-零
        {"bfloat16-1D-1-单元素-零", {1},
         nullptr, nullptr, nullptr,
         []() { return std::vector<uint16_t>{FloatToBFloat16(0.0f)}; },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // ====================================================================
        // 迭代三 L2：特殊场景 - 非 32 字节对齐 Shape
        // ====================================================================

        // float 非对齐 1D(33)
        {"float-1D-33-非对齐", {33},
         []() {
             std::vector<float> data(33);
             float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
             for (int i = 0; i < 33; i++) data[i] = pattern[i % 10];
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // float16 非对齐 1D(33)
        {"float16-1D-33-非对齐", {33},
         nullptr,
         []() {
             std::vector<uint16_t> data(33);
             float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
             for (int i = 0; i < 33; i++) data[i] = FloatToHalf(pattern[i % 10]);
             return data;
         },
         nullptr, nullptr,
         DTYPE_FLOAT16, 1e-3, 1e-3},

        // int32 非对齐 1D(33)
        {"int32-1D-33-非对齐", {33},
         nullptr, nullptr,
         []() {
             std::vector<int32_t> data(33);
             int32_t pattern[] = {-5, -1, 0, 1, 3, 6, 7, 100};
             for (int i = 0; i < 33; i++) data[i] = pattern[i % 8];
             return data;
         },
         nullptr,
         DTYPE_INT32, 0, 0},

        // bfloat16 非对齐 1D(33)
        {"bfloat16-1D-33-非对齐", {33},
         nullptr, nullptr, nullptr,
         []() {
             std::vector<uint16_t> data(33);
             float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
             for (int i = 0; i < 33; i++) data[i] = FloatToBFloat16(pattern[i % 10]);
             return data;
         },
         DTYPE_BFLOAT16, 1e-2, 1e-2},

        // float 非对齐 2D(7,11) = 77
        {"float-2D-7x11-非对齐", {7, 11},
         []() {
             std::vector<float> data(77);
             float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
             for (int i = 0; i < 77; i++) data[i] = pattern[i % 10];
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // int32 非对齐 2D(7,11) = 77
        {"int32-2D-7x11-非对齐", {7, 11},
         nullptr, nullptr,
         []() {
             std::vector<int32_t> data(77);
             int32_t pattern[] = {-5, -1, 0, 1, 3, 6, 7, 100};
             for (int i = 0; i < 77; i++) data[i] = pattern[i % 8];
             return data;
         },
         nullptr,
         DTYPE_INT32, 0, 0},

        // float 非对齐 3D(3,5,7) = 105
        {"float-3D-3x5x7-非对齐", {3, 5, 7},
         []() {
             std::vector<float> data(105);
             float pattern[] = {-5.0f, -1.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.5f, 6.0f, 7.0f, 100.0f};
             for (int i = 0; i < 105; i++) data[i] = pattern[i % 10];
             return data;
         },
         nullptr, nullptr, nullptr,
         DTYPE_FLOAT, 1e-5, 1e-5},

        // int32 非对齐 3D(3,5,7) = 105
        {"int32-3D-3x5x7-非对齐", {3, 5, 7},
         nullptr, nullptr,
         []() {
             std::vector<int32_t> data(105);
             int32_t pattern[] = {-5, -1, 0, 1, 3, 6, 7, 100};
             for (int i = 0; i < 105; i++) data[i] = pattern[i % 8];
             return data;
         },
         nullptr,
         DTYPE_INT32, 0, 0},
    };
}

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("Relu6 算子 ST 测试");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock (CPU golden 验证)");
#else
    LOG_PRINT("模式: Real (NPU 执行)");
#endif

    // 1. CPU Golden 自测
    TestGoldenCorrectness();

    int passed = 0, failed = 0;

#ifndef USE_MOCK_ACLNN
    // Real 模式: 初始化 ACL 环境
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    // 2. 执行测试用例
    LOG_PRINT("\n执行内置测试用例...");

    auto test_cases = GetTestCases();

    for (const auto& tc : test_cases) {
        LOG_PRINT("\n----------------------------------------");
        LOG_PRINT("测试: %s", tc.name);
        LOG_PRINT("----------------------------------------");

        switch (tc.dtype) {
        case DTYPE_FLOAT16:
            if (tc.data_half) {
                auto input = tc.data_half();
#ifdef USE_MOCK_ACLNN
                if (RunTestHalf(input, tc.shape, "float16", tc.rtol, tc.atol)) {
                    passed++;
                } else {
                    failed++;
                }
#else
                if (RunTestRealFloat16(input, tc.shape, ACL_FLOAT16, stream, tc.rtol, tc.atol)) {
                    passed++;
                } else {
                    failed++;
                }
#endif
            }
            break;

        case DTYPE_FLOAT:
            if (tc.data_float) {
                auto input = tc.data_float();
#ifdef USE_MOCK_ACLNN
                if (RunTestFloat(input, tc.shape, "float", tc.rtol, tc.atol)) {
                    passed++;
                } else {
                    failed++;
                }
#else
                if (RunTestRealFloat(input, tc.shape, ACL_FLOAT, stream, tc.rtol, tc.atol)) {
                    passed++;
                } else {
                    failed++;
                }
#endif
            }
            break;

        case DTYPE_INT32:
            if (tc.data_int32) {
                auto input = tc.data_int32();
#ifdef USE_MOCK_ACLNN
                if (RunTestInt32(input, tc.shape, "int32", tc.rtol, tc.atol)) {
                    passed++;
                } else {
                    failed++;
                }
#else
                if (RunTestRealInt32(input, tc.shape, ACL_INT32, stream, 0, 0)) {
                    passed++;
                } else {
                    failed++;
                }
#endif
            }
            break;

        case DTYPE_BFLOAT16:
            if (tc.data_bfloat16) {
                auto input = tc.data_bfloat16();
#ifdef USE_MOCK_ACLNN
                if (RunTestBFloat16(input, tc.shape, "bfloat16", tc.rtol, tc.atol)) {
                    passed++;
                } else {
                    failed++;
                }
#else
                if (RunTestRealBFloat16(input, tc.shape, ACL_BF16, stream, tc.rtol, tc.atol)) {
                    passed++;
                } else {
                    failed++;
                }
#endif
            }
            break;
        }
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    // 3. 输出测试报告
    LOG_PRINT("\n========================================");
    LOG_PRINT("测试报告");
    LOG_PRINT("========================================");
    LOG_PRINT("总计: %d", passed + failed);
    LOG_PRINT("通过: %d", passed);
    LOG_PRINT("失败: %d", failed);
    if (passed + failed > 0) {
        LOG_PRINT("通过率: %.1f%%", 100.0 * passed / (passed + failed));
    }
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
}
