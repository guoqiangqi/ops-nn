/**
 * @file test_aclnn_hard_swish.cpp
 * @brief HardSwish ST test -- full dtype coverage (fp32 + fp16 + bf16)
 *
 * Formula: y = x * max(0, min(x + 3, 6)) / 6
 * Piecewise:
 *   y = 0,              if x <= -3
 *   y = x,              if x >= 3
 *   y = x * (x + 3) / 6, otherwise
 *
 * Iteration 1: L0 standard cases, fp32 only (18 cases).
 * Iteration 2: Multi-shape cases, fp32 only (45 cases).
 * Iteration 3: Full dtype coverage (fp32 + fp16 + bf16) + boundary + special values.
 *   Added fp16 and bf16 test suites covering:
 *   - Basic shapes and value ranges
 *   - Multi-shape (various Tiling paths)
 *   - Boundary values (-3, 3, inf, -inf, nan, 0)
 *   - All three dtypes with appropriate precision thresholds
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>
#include <random>
#include <algorithm>
#include <cstring>
#include <string>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_hard_swish.h"
#endif

// ============================================================================
// Macros
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// Data type enumeration for test cases
// ============================================================================
enum class DType {
    FP32,
    FP16,
    BF16
};

static const char* DTypeName(DType dt) {
    switch (dt) {
        case DType::FP32: return "float32";
        case DType::FP16: return "float16";
        case DType::BF16: return "bfloat16";
    }
    return "unknown";
}

// ============================================================================
// FP16 / BF16 host-side conversion utilities
// ============================================================================

// IEEE 754 half-precision (fp16): 1 sign + 5 exponent + 10 mantissa
static uint16_t FloatToFp16(float val) {
    uint32_t f;
    std::memcpy(&f, &val, sizeof(f));

    uint32_t sign = (f >> 16) & 0x8000;
    int32_t exponent = ((f >> 23) & 0xFF) - 127;
    uint32_t mantissa = f & 0x7FFFFF;

    // Handle special cases
    if (exponent == 128) {
        // inf or nan
        if (mantissa == 0) {
            return static_cast<uint16_t>(sign | 0x7C00); // inf
        } else {
            return static_cast<uint16_t>(sign | 0x7C00 | (mantissa >> 13)); // nan
        }
    }

    if (exponent > 15) {
        // overflow -> inf
        return static_cast<uint16_t>(sign | 0x7C00);
    }

    if (exponent > -15) {
        // normal number
        uint16_t h = static_cast<uint16_t>(sign | ((exponent + 15) << 10) | (mantissa >> 13));
        // Round to nearest even
        uint32_t remainder = mantissa & 0x1FFF;
        if (remainder > 0x1000 || (remainder == 0x1000 && (h & 1))) {
            h++;
        }
        return h;
    }

    if (exponent >= -24) {
        // subnormal
        mantissa |= 0x800000;
        uint32_t shift = static_cast<uint32_t>(-14 - exponent);
        uint16_t h = static_cast<uint16_t>(sign | (mantissa >> (shift + 13)));
        return h;
    }

    // too small -> zero
    return static_cast<uint16_t>(sign);
}

static float Fp16ToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x03FF;

    uint32_t f;
    if (exponent == 0) {
        if (mantissa == 0) {
            f = sign; // zero
        } else {
            // subnormal -> normalize
            exponent = 1;
            while (!(mantissa & 0x0400)) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03FF;
            f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        // inf or nan
        f = sign | 0x7F800000 | (mantissa << 13);
    } else {
        f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
}

// bfloat16: 1 sign + 8 exponent + 7 mantissa (truncated fp32)
static uint16_t FloatToBf16(float val) {
    uint32_t f;
    std::memcpy(&f, &val, sizeof(f));
    // Round to nearest even
    uint32_t rounding_bias = ((f >> 16) & 1) + 0x7FFF;
    // Check for NaN - NaN stays NaN
    if ((f & 0x7FFFFFFF) > 0x7F800000) {
        return static_cast<uint16_t>((f >> 16) | 0x0040); // quiet NaN
    }
    f += rounding_bias;
    return static_cast<uint16_t>(f >> 16);
}

static float Bf16ToFloat(uint16_t b) {
    uint32_t f = static_cast<uint32_t>(b) << 16;
    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
}

// ============================================================================
// Helper functions
// ============================================================================

static int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 1; // 0-D scalar
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden: HardSwish
// Uses double precision for reference accuracy.
// ============================================================================

static double HardSwishScalar(double x) {
    if (x <= -3.0) return 0.0;
    if (x >= 3.0) return x;
    return x * (x + 3.0) / 6.0;
}

/**
 * HardSwishScalarFp32: simulates NPU fp32 computation exactly.
 * Mirrors the Kernel's Compute sequence:
 *   tmp = x + 3.0f
 *   tmp = min(tmp, 6.0f)
 *   tmp = max(tmp, 0.0f)
 *   x_clamped = max(x, -3.0f)   // ISSUE-001 fix
 *   y = x_clamped * tmp
 *   y = y * (1.0f / 6.0f)
 * All operations in float to match NPU vector unit behavior.
 */
static float HardSwishScalarFp32(float x) {
    float tmp = x + 3.0f;
    tmp = std::min(tmp, 6.0f);
    tmp = std::max(tmp, 0.0f);
    float x_clamped = std::max(x, -3.0f);
    float y = x_clamped * tmp;
    y = y * (1.0f / 6.0f);
    return y;
}

/**
 * ComputeGolden: works on float arrays regardless of target dtype.
 * Input/output are always float (host representation).
 * Uses fp32 precision to match NPU computation.
 */
static void ComputeGoldenFloat(const float* input, float* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        output[i] = HardSwishScalarFp32(input[i]);
    }
}

/**
 * ComputeGoldenWithDtype: simulates NPU computation for bit-exact comparison.
 * For fp16/bf16: round input through target dtype, compute HardSwish in fp32
 * (matching NPU's Cast→fp32 compute→Cast path), round output through target dtype.
 * For fp32: compute HardSwish in fp32 directly.
 */
static void ComputeGoldenWithDtype(const float* input, float* output, size_t size, DType dtype) {
    if (dtype == DType::FP32) {
        for (size_t i = 0; i < size; ++i) {
            output[i] = HardSwishScalarFp32(input[i]);
        }
        return;
    }

    // For fp16/bf16: simulate Cast→fp32 compute→Cast (matching NPU exactly)
    for (size_t i = 0; i < size; ++i) {
        float rounded_input;
        if (dtype == DType::FP16) {
            rounded_input = Fp16ToFloat(FloatToFp16(input[i]));
        } else { // BF16
            rounded_input = Bf16ToFloat(FloatToBf16(input[i]));
        }

        float y = HardSwishScalarFp32(rounded_input);

        // Round output through target dtype (matching NPU's Cast back)
        if (dtype == DType::FP16) {
            output[i] = Fp16ToFloat(FloatToFp16(y));
        } else {
            output[i] = Bf16ToFloat(FloatToBf16(y));
        }
    }
}

// ============================================================================
// Precision comparison
// ============================================================================

static bool CompareResults(const float* golden, const float* actual, size_t size,
                           double rtol, double atol, double pass_ratio) {
    if (size == 0) {
        LOG_PRINT("  [PASS] empty tensor");
        return true;
    }

    int total = static_cast<int>(size);
    int pass_count = 0;
    int mismatch_printed = 0;

    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(golden[i]);
        double a = static_cast<double>(actual[i]);

        // Handle special values
        if (std::isnan(g) && std::isnan(a)) { pass_count++; continue; }
        if (std::isinf(g) && std::isinf(a) && ((g > 0) == (a > 0))) { pass_count++; continue; }

        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::max(std::abs(g), std::abs(a));

        if (diff <= tolerance) {
            pass_count++;
        } else {
            if (mismatch_printed < 5) {
                LOG_PRINT("  mismatch [%zu]: expected=%.10f, actual=%.10f, diff=%.10e, tol=%.10e",
                         i, g, a, diff, tolerance);
                mismatch_printed++;
            }
        }
    }

    double ratio = static_cast<double>(pass_count) / total;
    bool passed = (ratio >= pass_ratio);

    if (passed) {
        LOG_PRINT("  [PASS] %d/%d elements within tolerance (ratio=%.6f, required=%.4f, rtol=%.1e, atol=%.1e)",
                 pass_count, total, ratio, pass_ratio, rtol, atol);
    } else {
        LOG_PRINT("  [FAIL] %d/%d elements within tolerance (ratio=%.6f, required=%.4f)",
                 pass_count, total, ratio, pass_ratio);
    }
    return passed;
}

// ============================================================================
// CPU Golden self-test
// ============================================================================

static bool TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden correctness self-test");
    LOG_PRINT("========================================");

    bool all_pass = true;

    // Test 1: piecewise boundary x = -3 -> y = 0
    {
        float input[] = {-3.0f};
        float output[1];
        float expected[] = {0.0f};
        ComputeGoldenFloat(input, output, 1);
        LOG_PRINT("\nTest 1: x=-3 (boundary, y should be 0)");
        bool ok = CompareResults(expected, output, 1, 0.0, 0.0, 1.0);
        if (!ok) all_pass = false;
    }

    // Test 2: piecewise boundary x = 3 -> y = 3
    {
        float input[] = {3.0f};
        float output[1];
        float expected[] = {3.0f};
        ComputeGoldenFloat(input, output, 1);
        LOG_PRINT("\nTest 2: x=3 (boundary, y should be 3)");
        bool ok = CompareResults(expected, output, 1, 0.0, 0.0, 1.0);
        if (!ok) all_pass = false;
    }

    // Test 3: x < -3 -> y = 0
    {
        float input[] = {-5.0f, -100.0f, -1e6f};
        float output[3];
        float expected[] = {0.0f, 0.0f, 0.0f};
        ComputeGoldenFloat(input, output, 3);
        LOG_PRINT("\nTest 3: x < -3 (y should be 0)");
        bool ok = CompareResults(expected, output, 3, 0.0, 0.0, 1.0);
        if (!ok) all_pass = false;
    }

    // Test 4: x > 3 -> y = x
    {
        float input[] = {5.0f, 100.0f, 1e6f};
        float output[3];
        float expected[] = {5.0f, 100.0f, 1e6f};
        ComputeGoldenFloat(input, output, 3);
        LOG_PRINT("\nTest 4: x > 3 (y should be x)");
        bool ok = CompareResults(expected, output, 3, 0.0, 0.0, 1.0);
        if (!ok) all_pass = false;
    }

    // Test 5: transition region -3 < x < 3
    {
        float input[] = {0.0f, 1.0f, -1.0f, 1.5f, -2.0f};
        float output[5];
        float expected[] = {0.0f, 0.666666666f, -0.333333333f, 1.125f, -0.333333333f};
        ComputeGoldenFloat(input, output, 5);
        LOG_PRINT("\nTest 5: transition region (-3 < x < 3)");
        bool ok = CompareResults(expected, output, 5, 1e-5, 1e-7, 1.0);
        if (!ok) all_pass = false;
    }

    // Test 6: special values (inf, -inf, nan, 0)
    {
        float input[] = {
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            0.0f
        };
        float output[4];
        ComputeGoldenFloat(input, output, 4);
        LOG_PRINT("\nTest 6: special values (inf, -inf, nan, 0)");
        bool ok = true;
        if (!std::isinf(output[0]) || output[0] <= 0) {
            LOG_PRINT("  [FAIL] inf input: expected inf, got %f", output[0]);
            ok = false;
        }
        if (output[1] != 0.0f) {
            LOG_PRINT("  [FAIL] -inf input: expected 0, got %f", output[1]);
            ok = false;
        }
        if (!std::isnan(output[2])) {
            LOG_PRINT("  [FAIL] nan input: expected nan, got %f", output[2]);
            ok = false;
        }
        if (output[3] != 0.0f) {
            LOG_PRINT("  [FAIL] 0 input: expected 0, got %f", output[3]);
            ok = false;
        }
        if (ok) {
            LOG_PRINT("  [PASS] special values correct");
        } else {
            all_pass = false;
        }
    }

    // Test 7: fp16 round-trip precision
    {
        LOG_PRINT("\nTest 7: fp16 conversion round-trip");
        float test_vals[] = {0.0f, 1.0f, -1.0f, 0.5f, 65504.0f, -65504.0f,
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()};
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            float roundtrip = Fp16ToFloat(FloatToFp16(test_vals[i]));
            if (std::isnan(test_vals[i])) {
                if (!std::isnan(roundtrip)) { ok = false; break; }
            } else if (std::isinf(test_vals[i])) {
                if (!std::isinf(roundtrip) || ((test_vals[i] > 0) != (roundtrip > 0))) { ok = false; break; }
            } else {
                // fp16 has limited precision, just check it's close
                double diff = std::abs(static_cast<double>(test_vals[i]) - static_cast<double>(roundtrip));
                double tol = std::abs(static_cast<double>(test_vals[i])) * 0.01 + 1e-7;
                if (diff > tol) { ok = false; break; }
            }
        }
        if (ok) {
            LOG_PRINT("  [PASS] fp16 round-trip correct");
        } else {
            LOG_PRINT("  [FAIL] fp16 round-trip error");
            all_pass = false;
        }
    }

    // Test 8: bf16 round-trip precision
    {
        LOG_PRINT("\nTest 8: bf16 conversion round-trip");
        float test_vals[] = {0.0f, 1.0f, -1.0f, 0.5f, 3.38e+38f, -3.38e+38f,
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()};
        bool ok = true;
        for (int i = 0; i < 8; ++i) {
            float roundtrip = Bf16ToFloat(FloatToBf16(test_vals[i]));
            if (std::isnan(test_vals[i])) {
                if (!std::isnan(roundtrip)) { ok = false; break; }
            } else if (std::isinf(test_vals[i])) {
                if (!std::isinf(roundtrip) || ((test_vals[i] > 0) != (roundtrip > 0))) { ok = false; break; }
            } else {
                double diff = std::abs(static_cast<double>(test_vals[i]) - static_cast<double>(roundtrip));
                double tol = std::abs(static_cast<double>(test_vals[i])) * 0.01 + 1e-7;
                if (diff > tol) { ok = false; break; }
            }
        }
        if (ok) {
            LOG_PRINT("  [PASS] bf16 round-trip correct");
        } else {
            LOG_PRINT("  [FAIL] bf16 round-trip error");
            all_pass = false;
        }
    }

    // Test 9: fp16 golden with special values
    {
        LOG_PRINT("\nTest 9: fp16 golden (special values: -inf -> 0, inf -> inf, nan -> nan)");
        float input[] = {
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            0.0f
        };
        float output[4];
        ComputeGoldenWithDtype(input, output, 4, DType::FP16);
        bool ok = true;
        // -inf -> 0 (x <= -3)
        if (output[0] != 0.0f) {
            LOG_PRINT("  [FAIL] fp16 -inf: expected 0, got %f", output[0]);
            ok = false;
        }
        // inf -> inf (x >= 3)
        if (!std::isinf(output[1]) || output[1] <= 0) {
            LOG_PRINT("  [FAIL] fp16 inf: expected inf, got %f", output[1]);
            ok = false;
        }
        // nan -> nan
        if (!std::isnan(output[2])) {
            LOG_PRINT("  [FAIL] fp16 nan: expected nan, got %f", output[2]);
            ok = false;
        }
        // 0 -> 0
        if (output[3] != 0.0f) {
            LOG_PRINT("  [FAIL] fp16 0: expected 0, got %f", output[3]);
            ok = false;
        }
        if (ok) {
            LOG_PRINT("  [PASS] fp16 golden special values correct");
        } else {
            all_pass = false;
        }
    }

    // Test 10: bf16 golden with special values
    {
        LOG_PRINT("\nTest 10: bf16 golden (special values: -inf -> 0, inf -> inf, nan -> nan)");
        float input[] = {
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            0.0f
        };
        float output[4];
        ComputeGoldenWithDtype(input, output, 4, DType::BF16);
        bool ok = true;
        if (output[0] != 0.0f) {
            LOG_PRINT("  [FAIL] bf16 -inf: expected 0, got %f", output[0]);
            ok = false;
        }
        if (!std::isinf(output[1]) || output[1] <= 0) {
            LOG_PRINT("  [FAIL] bf16 inf: expected inf, got %f", output[1]);
            ok = false;
        }
        if (!std::isnan(output[2])) {
            LOG_PRINT("  [FAIL] bf16 nan: expected nan, got %f", output[2]);
            ok = false;
        }
        if (output[3] != 0.0f) {
            LOG_PRINT("  [FAIL] bf16 0: expected 0, got %f", output[3]);
            ok = false;
        }
        if (ok) {
            LOG_PRINT("  [PASS] bf16 golden special values correct");
        } else {
            all_pass = false;
        }
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("Golden self-test: %s", all_pass ? "ALL PASS" : "SOME FAILED");
    LOG_PRINT("========================================");
    return all_pass;
}

// ============================================================================
// Real mode helper functions
// ============================================================================

#ifndef USE_MOCK_ACLNN

static std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    if (shape.empty()) return {};
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

template<typename T>
static int CreateAclTensor(const std::vector<T>& hostData,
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
    int64_t ndim = static_cast<int64_t>(shape.size());
    if (ndim == 0) {
        // 0-D scalar: shape={}, strides={}
        *tensor = aclCreateTensor(nullptr, 0, dataType, nullptr, 0,
                                  aclFormat::ACL_FORMAT_ND, nullptr, 0, *deviceAddr);
    } else {
        *tensor = aclCreateTensor(shape.data(), ndim, dataType, strides.data(),
                                  0, aclFormat::ACL_FORMAT_ND, shape.data(), ndim, *deviceAddr);
    }
    return ACL_SUCCESS;
}

#endif

// ============================================================================
// Unified test executor -- supports fp32, fp16, bf16 in both Mock and Real
// ============================================================================

#ifdef USE_MOCK_ACLNN

/**
 * RunTestWithDtype: Mock mode test runner.
 * Input data is in float. For fp16/bf16, we simulate precision loss.
 */
static bool RunTestWithDtype(const std::vector<float>& input_float,
                             const std::vector<int64_t>& shape,
                             DType dtype,
                             double rtol, double atol, double pass_ratio) {
    size_t size = input_float.size();
    LOG_PRINT("\n  [Mock] dtype=%s, size=%zu", DTypeName(dtype), size);

    std::vector<float> golden(size);
    ComputeGoldenWithDtype(input_float.data(), golden.data(), size, dtype);

    // In Mock mode, output equals golden (simulates perfect NPU)
    std::vector<float> output(golden.begin(), golden.end());

    return CompareResults(golden.data(), output.data(), size, rtol, atol, pass_ratio);
}

#else

/**
 * RunTestWithDtype: Real mode test runner.
 * Handles fp32, fp16, bf16 by converting data to the appropriate format.
 */
static bool RunTestWithDtype(const std::vector<float>& input_float,
                             const std::vector<int64_t>& shape,
                             DType dtype,
                             aclrtStream stream,
                             double rtol, double atol, double pass_ratio) {
    size_t size = GetShapeSize(shape);
    LOG_PRINT("\n  [Real] dtype=%s, size=%zu", DTypeName(dtype), size);

    aclDataType acl_dtype;
    switch (dtype) {
        case DType::FP32: acl_dtype = ACL_FLOAT; break;
        case DType::FP16: acl_dtype = ACL_FLOAT16; break;
        case DType::BF16: acl_dtype = ACL_BF16; break;
    }

    void* self_dev = nullptr;
    void* out_dev = nullptr;
    aclTensor* self_tensor = nullptr;
    aclTensor* out_tensor = nullptr;
    bool result = false;

    if (dtype == DType::FP32) {
        // FP32 path: use float directly
        if (CreateAclTensor(input_float, shape, &self_dev, acl_dtype, &self_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create self tensor");
            return false;
        }
        std::vector<float> output_host(size, 0);
        if (CreateAclTensor(output_host, shape, &out_dev, acl_dtype, &out_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create output tensor");
            aclDestroyTensor(self_tensor); aclrtFree(self_dev);
            return false;
        }
    } else {
        // FP16/BF16 path: convert float -> uint16_t
        std::vector<uint16_t> input_u16(size);
        for (size_t i = 0; i < size; ++i) {
            input_u16[i] = (dtype == DType::FP16) ? FloatToFp16(input_float[i]) : FloatToBf16(input_float[i]);
        }
        if (CreateAclTensor(input_u16, shape, &self_dev, acl_dtype, &self_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create self tensor");
            return false;
        }
        std::vector<uint16_t> output_host(size, 0);
        if (CreateAclTensor(output_host, shape, &out_dev, acl_dtype, &out_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create output tensor");
            aclDestroyTensor(self_tensor); aclrtFree(self_dev);
            return false;
        }
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnHardSwishGetWorkspaceSize(self_tensor, out_tensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize failed: %d", ret);
        aclDestroyTensor(self_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(self_dev); aclrtFree(out_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnHardSwish(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnHardSwish failed: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(self_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(self_dev); aclrtFree(out_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    // Read back output and convert to float for comparison
    std::vector<float> npu_output_float(size);
    if (dtype == DType::FP32) {
        std::vector<float> npu_output(size);
        aclrtMemcpy(npu_output.data(), size * sizeof(float), out_dev, size * sizeof(float),
                     ACL_MEMCPY_DEVICE_TO_HOST);
        npu_output_float = npu_output;
    } else {
        std::vector<uint16_t> npu_output_u16(size);
        aclrtMemcpy(npu_output_u16.data(), size * sizeof(uint16_t), out_dev, size * sizeof(uint16_t),
                     ACL_MEMCPY_DEVICE_TO_HOST);
        for (size_t i = 0; i < size; ++i) {
            npu_output_float[i] = (dtype == DType::FP16) ?
                Fp16ToFloat(npu_output_u16[i]) : Bf16ToFloat(npu_output_u16[i]);
        }
    }

    // Compute golden
    std::vector<float> golden(size);
    ComputeGoldenWithDtype(input_float.data(), golden.data(), size, dtype);

    result = CompareResults(golden.data(), npu_output_float.data(), size, rtol, atol, pass_ratio);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(self_tensor);
    aclDestroyTensor(out_tensor);
    aclrtFree(self_dev);
    aclrtFree(out_dev);

    return result;
}

#endif

// ============================================================================
// Test case definition
// ============================================================================

struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    DType dtype;
    std::function<std::vector<float>()> data_generator;
    double rtol;
    double atol;
    double pass_ratio;
};

/**
 * Generate random float data in [lo, hi].
 * For special range markers like inf/-inf/nan, generates those specific values.
 */
static std::vector<float> GenerateRandomData(const std::vector<int64_t>& shape,
                                              float lo, float hi, unsigned seed = 42) {
    int64_t size = GetShapeSize(shape);
    std::vector<float> data(size);
    std::mt19937 gen(seed);

    if (std::isnan(lo) || std::isnan(hi)) {
        for (int64_t i = 0; i < size; ++i) data[i] = std::numeric_limits<float>::quiet_NaN();
    } else if (std::isinf(lo) && lo > 0 && std::isinf(hi) && hi > 0) {
        for (int64_t i = 0; i < size; ++i) data[i] = std::numeric_limits<float>::infinity();
    } else if (std::isinf(lo) && lo < 0 && std::isinf(hi) && hi < 0) {
        for (int64_t i = 0; i < size; ++i) data[i] = -std::numeric_limits<float>::infinity();
    } else if (lo == hi) {
        for (int64_t i = 0; i < size; ++i) data[i] = lo;
    } else {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (int64_t i = 0; i < size; ++i) data[i] = dist(gen);
    }
    return data;
}

/**
 * Generate data with mixed special values: a mix of -inf, inf, nan, 0,
 * along with normal values from [-5, 5].
 */
static std::vector<float> GenerateMixedSpecialData(const std::vector<int64_t>& shape, unsigned seed = 42) {
    int64_t size = GetShapeSize(shape);
    std::vector<float> data(size);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> normal_dist(-5.0f, 5.0f);

    float specials[] = {
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        0.0f,
        -3.0f,
        3.0f
    };

    for (int64_t i = 0; i < size; ++i) {
        if (i < 6) {
            data[i] = specials[i]; // first 6 are guaranteed specials
        } else if (i % 7 == 0) {
            data[i] = specials[gen() % 6]; // sprinkle specials
        } else {
            data[i] = normal_dist(gen);
        }
    }
    return data;
}

// ============================================================================
// Test case lists
// ============================================================================

/**
 * GetFp32TestCases - returns fp32 test cases (Iteration 1 + 2 + boundary enhancements).
 *
 * Precision: rtol=1e-4, atol=1e-6, pass_ratio=0.9999
 */
static std::vector<TestCase> GetFp32TestCases() {
    const double rtol = 0;
    const double atol = 0;
    const double ratio = 1.0;

    return {
        // =================================================================
        // Iteration 1: L0 fp32 cases (18 cases)
        // =================================================================

        {"L0-002 fp32 1D [0.01,1]", {1024}, DType::FP32,
         []() { return GenerateRandomData({1024}, 0.01f, 1.0f, 2); }, rtol, atol, ratio},

        {"L0-012 fp32 1D subnormal", {512}, DType::FP32,
         []() { return GenerateRandomData({512}, 1.1754943508e-38f, 1.1754943508e-38f, 12); }, rtol, atol, ratio},

        {"L0-013 fp32 2D [-1,-0.01]", {91, 32}, DType::FP32,
         []() { return GenerateRandomData({91, 32}, -1.0f, -0.01f, 13); }, rtol, atol, ratio},

        {"L0-014 fp32 6D [-0.01,-0.001]", {1, 2, 11, 1, 1, 5}, DType::FP32,
         []() { return GenerateRandomData({1, 2, 11, 1, 1, 5}, -0.01f, -0.001f, 14); }, rtol, atol, ratio},

        {"L0-015 fp32 7D full-range", {1, 1, 2, 1, 1, 1, 8}, DType::FP32,
         []() { return GenerateRandomData({1, 1, 2, 1, 1, 1, 8}, -3.4028235e+38f, 3.4028235e+38f, 15); }, rtol, atol, ratio},

        {"L0-026 fp32 2D neg-subnormal", {91, 32}, DType::FP32,
         []() { return GenerateRandomData({91, 32}, -1.1754943508e-38f, -1.1754943508e-38f, 26); }, rtol, atol, ratio},

        {"L0-027 fp32 4D [2,4] boundary", {25, 4, 3, 3}, DType::FP32,
         []() { return GenerateRandomData({25, 4, 3, 3}, 2.0f, 4.0f, 27); }, rtol, atol, ratio},

        {"L0-028 fp32 5D [-1,1]", {1, 1, 2, 4, 5}, DType::FP32,
         []() { return GenerateRandomData({1, 1, 2, 4, 5}, -1.0f, 1.0f, 28); }, rtol, atol, ratio},

        {"fp32 Boundary x=-3 (y=0)", {8}, DType::FP32,
         []() { return std::vector<float>(8, -3.0f); }, rtol, atol, ratio},

        {"fp32 Boundary x=3 (y=x)", {8}, DType::FP32,
         []() { return std::vector<float>(8, 3.0f); }, rtol, atol, ratio},

        {"fp32 x<-3 region (y=0)", {16}, DType::FP32,
         []() { return GenerateRandomData({16}, -100.0f, -3.01f, 100); }, rtol, atol, ratio},

        {"fp32 x>3 region (y=x)", {16}, DType::FP32,
         []() { return GenerateRandomData({16}, 3.01f, 100.0f, 101); }, rtol, atol, ratio},

        {"fp32 Zero input (y=0)", {8}, DType::FP32,
         []() { return std::vector<float>(8, 0.0f); }, rtol, atol, ratio},

        {"fp32 inf input (y=inf)", {4}, DType::FP32,
         []() { return std::vector<float>(4, std::numeric_limits<float>::infinity()); }, rtol, atol, ratio},

        {"fp32 -inf input (y=0)", {4}, DType::FP32,
         []() { return std::vector<float>(4, -std::numeric_limits<float>::infinity()); }, rtol, atol, ratio},

        {"fp32 nan input (y=nan)", {4}, DType::FP32,
         []() { return std::vector<float>(4, std::numeric_limits<float>::quiet_NaN()); }, rtol, atol, ratio},

        {"fp32 Transition [-3,3]", {256}, DType::FP32,
         []() { return GenerateRandomData({256}, -3.0f, 3.0f, 200); }, rtol, atol, ratio},

        {"fp32 Cross -3 boundary [-4,-2]", {64}, DType::FP32,
         []() { return GenerateRandomData({64}, -4.0f, -2.0f, 201); }, rtol, atol, ratio},

        // =================================================================
        // Iteration 2: Multi-shape fp32 cases (45 cases)
        // =================================================================

        // --- Category A: 0-D scalar and tiny shapes ---
        {"Iter2-A1 fp32 0D scalar", {}, DType::FP32,
         []() { return std::vector<float>{1.5f}; }, rtol, atol, ratio},

        {"Iter2-A2 fp32 1D single-element", {1}, DType::FP32,
         []() { return std::vector<float>{-2.5f}; }, rtol, atol, ratio},

        {"Iter2-A3 fp32 tiny non-aligned (3)", {3}, DType::FP32,
         []() { return GenerateRandomData({3}, -3.0f, 3.0f, 300); }, rtol, atol, ratio},

        {"Iter2-A4 fp32 tiny prime (5)", {5}, DType::FP32,
         []() { return GenerateRandomData({5}, -5.0f, 5.0f, 301); }, rtol, atol, ratio},

        {"Iter2-A5 fp32 tiny under-block (7)", {7}, DType::FP32,
         []() { return GenerateRandomData({7}, -10.0f, 10.0f, 302); }, rtol, atol, ratio},

        // --- Category B: Small shapes ---
        {"Iter2-B1 fp32 1D aligned-8", {8}, DType::FP32,
         []() { return GenerateRandomData({8}, -3.0f, 3.0f, 310); }, rtol, atol, ratio},

        {"Iter2-B2 fp32 1D aligned-16", {16}, DType::FP32,
         []() { return GenerateRandomData({16}, -3.0f, 3.0f, 311); }, rtol, atol, ratio},

        {"Iter2-B3 fp32 1D aligned-32", {32}, DType::FP32,
         []() { return GenerateRandomData({32}, -5.0f, 5.0f, 312); }, rtol, atol, ratio},

        {"Iter2-B4 fp32 2D small (10x10=100)", {10, 10}, DType::FP32,
         []() { return GenerateRandomData({10, 10}, -3.0f, 3.0f, 313); }, rtol, atol, ratio},

        {"Iter2-B5 fp32 1D pow2-128", {128}, DType::FP32,
         []() { return GenerateRandomData({128}, -3.0f, 3.0f, 314); }, rtol, atol, ratio},

        {"Iter2-B6 fp32 1D non-aligned-255", {255}, DType::FP32,
         []() { return GenerateRandomData({255}, -3.0f, 3.0f, 315); }, rtol, atol, ratio},

        {"Iter2-B7 fp32 1D pow2-256", {256}, DType::FP32,
         []() { return GenerateRandomData({256}, -5.0f, 5.0f, 316); }, rtol, atol, ratio},

        {"Iter2-B8 fp32 1D prime-997", {997}, DType::FP32,
         []() { return GenerateRandomData({997}, -3.0f, 3.0f, 317); }, rtol, atol, ratio},

        // --- Category C: Medium shapes ---
        {"Iter2-C1 fp32 2D medium (64x64)", {64, 64}, DType::FP32,
         []() { return GenerateRandomData({64, 64}, -3.0f, 3.0f, 320); }, rtol, atol, ratio},

        {"Iter2-C2 fp32 1D pow2-8192", {8192}, DType::FP32,
         []() { return GenerateRandomData({8192}, -5.0f, 5.0f, 321); }, rtol, atol, ratio},

        {"Iter2-C3 fp32 2D medium (100x100)", {100, 100}, DType::FP32,
         []() { return GenerateRandomData({100, 100}, -3.0f, 3.0f, 322); }, rtol, atol, ratio},

        {"Iter2-C4 fp32 3D medium (16x32x32)", {16, 32, 32}, DType::FP32,
         []() { return GenerateRandomData({16, 32, 32}, -3.0f, 3.0f, 323); }, rtol, atol, ratio},

        {"Iter2-C5 fp32 1D pow2-32768", {32768}, DType::FP32,
         []() { return GenerateRandomData({32768}, -3.0f, 3.0f, 324); }, rtol, atol, ratio},

        {"Iter2-C6 fp32 2D non-square (200x250)", {200, 250}, DType::FP32,
         []() { return GenerateRandomData({200, 250}, -3.0f, 3.0f, 325); }, rtol, atol, ratio},

        {"Iter2-C7 fp32 4D medium (4x16x32x32)", {4, 16, 32, 32}, DType::FP32,
         []() { return GenerateRandomData({4, 16, 32, 32}, -3.0f, 3.0f, 326); }, rtol, atol, ratio},

        {"Iter2-C8 fp32 1D prime-65537", {65537}, DType::FP32,
         []() { return GenerateRandomData({65537}, -3.0f, 3.0f, 327); }, rtol, atol, ratio},

        // --- Category D: Large shapes ---
        {"Iter2-D1 fp32 1D large-131072", {131072}, DType::FP32,
         []() { return GenerateRandomData({131072}, -3.0f, 3.0f, 330); }, rtol, atol, ratio},

        {"Iter2-D2 fp32 2D large (512x512)", {512, 512}, DType::FP32,
         []() { return GenerateRandomData({512, 512}, -5.0f, 5.0f, 331); }, rtol, atol, ratio},

        {"Iter2-D3 fp32 3D large (8x256x256)", {8, 256, 256}, DType::FP32,
         []() { return GenerateRandomData({8, 256, 256}, -3.0f, 3.0f, 332); }, rtol, atol, ratio},

        {"Iter2-D4 fp32 2D large (1000x1000)", {1000, 1000}, DType::FP32,
         []() { return GenerateRandomData({1000, 1000}, -3.0f, 3.0f, 333); }, rtol, atol, ratio},

        {"Iter2-D5 fp32 1D large-1M", {1048576}, DType::FP32,
         []() { return GenerateRandomData({1048576}, -3.0f, 3.0f, 334); }, rtol, atol, ratio},

        // --- Category E: Non-aligned shapes ---
        {"Iter2-E1 fp32 1D non-aligned-9", {9}, DType::FP32,
         []() { return GenerateRandomData({9}, -3.0f, 3.0f, 340); }, rtol, atol, ratio},

        {"Iter2-E2 fp32 1D non-aligned-17", {17}, DType::FP32,
         []() { return GenerateRandomData({17}, -5.0f, 5.0f, 341); }, rtol, atol, ratio},

        {"Iter2-E3 fp32 2D non-aligned (3x11)", {3, 11}, DType::FP32,
         []() { return GenerateRandomData({3, 11}, -3.0f, 3.0f, 342); }, rtol, atol, ratio},

        {"Iter2-E4 fp32 1D prime-127", {127}, DType::FP32,
         []() { return GenerateRandomData({127}, -3.0f, 3.0f, 343); }, rtol, atol, ratio},

        {"Iter2-E5 fp32 1D near-pow2-1023", {1023}, DType::FP32,
         []() { return GenerateRandomData({1023}, -3.0f, 3.0f, 344); }, rtol, atol, ratio},

        {"Iter2-E6 fp32 1D prime-4099", {4099}, DType::FP32,
         []() { return GenerateRandomData({4099}, -3.0f, 3.0f, 345); }, rtol, atol, ratio},

        {"Iter2-E7 fp32 1D large-prime-100003", {100003}, DType::FP32,
         []() { return GenerateRandomData({100003}, -3.0f, 3.0f, 346); }, rtol, atol, ratio},

        // --- Category F: Multi-dimensional shapes ---
        {"Iter2-F1 fp32 2D batch (32x128)", {32, 128}, DType::FP32,
         []() { return GenerateRandomData({32, 128}, -3.0f, 3.0f, 350); }, rtol, atol, ratio},

        {"Iter2-F2 fp32 3D feature (4x64x64)", {4, 64, 64}, DType::FP32,
         []() { return GenerateRandomData({4, 64, 64}, -3.0f, 3.0f, 351); }, rtol, atol, ratio},

        {"Iter2-F3 fp32 4D NCHW (1x3x224x224)", {1, 3, 224, 224}, DType::FP32,
         []() { return GenerateRandomData({1, 3, 224, 224}, -3.0f, 3.0f, 352); }, rtol, atol, ratio},

        {"Iter2-F4 fp32 4D NCHW (2x16x8x8)", {2, 16, 8, 8}, DType::FP32,
         []() { return GenerateRandomData({2, 16, 8, 8}, -3.0f, 3.0f, 353); }, rtol, atol, ratio},

        {"Iter2-F5 fp32 5D (2x3x4x5x6)", {2, 3, 4, 5, 6}, DType::FP32,
         []() { return GenerateRandomData({2, 3, 4, 5, 6}, -3.0f, 3.0f, 354); }, rtol, atol, ratio},

        {"Iter2-F6 fp32 6D (2x2x3x4x5x7)", {2, 2, 3, 4, 5, 7}, DType::FP32,
         []() { return GenerateRandomData({2, 2, 3, 4, 5, 7}, -3.0f, 3.0f, 355); }, rtol, atol, ratio},

        {"Iter2-F7 fp32 7D (2x2x2x3x3x4x5)", {2, 2, 2, 3, 3, 4, 5}, DType::FP32,
         []() { return GenerateRandomData({2, 2, 2, 3, 3, 4, 5}, -3.0f, 3.0f, 356); }, rtol, atol, ratio},

        {"Iter2-F8 fp32 8D max-dim (2x2x2x2x3x3x3x5)", {2, 2, 2, 2, 3, 3, 3, 5}, DType::FP32,
         []() { return GenerateRandomData({2, 2, 2, 2, 3, 3, 3, 5}, -3.0f, 3.0f, 357); }, rtol, atol, ratio},

        // --- Category G: Shape + value-range combinations ---
        {"Iter2-G1 fp32 large all-negative", {8192}, DType::FP32,
         []() { return GenerateRandomData({8192}, -100.0f, -3.0f, 360); }, rtol, atol, ratio},

        {"Iter2-G2 fp32 large all-positive", {8192}, DType::FP32,
         []() { return GenerateRandomData({8192}, 3.0f, 100.0f, 361); }, rtol, atol, ratio},

        {"Iter2-G3 fp32 large transition", {16384}, DType::FP32,
         []() { return GenerateRandomData({16384}, -3.0f, 3.0f, 362); }, rtol, atol, ratio},

        {"Iter2-G4 fp32 medium mixed regions", {128, 64}, DType::FP32,
         []() { return GenerateRandomData({128, 64}, -10.0f, 10.0f, 363); }, rtol, atol, ratio},

        // =================================================================
        // Iteration 3: fp32 boundary enhancement (special values, -inf fix verification)
        // =================================================================

        {"Iter3 fp32 mixed specials (inf/-inf/nan/0/-3/3)", {64}, DType::FP32,
         []() { return GenerateMixedSpecialData({64}, 500); }, rtol, atol, ratio},

        {"Iter3 fp32 -inf verify fix (y must be 0)", {16}, DType::FP32,
         []() { return std::vector<float>(16, -std::numeric_limits<float>::infinity()); }, rtol, atol, ratio},

        {"Iter3 fp32 near-boundary [-3.001,-2.999]", {32}, DType::FP32,
         []() { return GenerateRandomData({32}, -3.001f, -2.999f, 501); }, rtol, atol, ratio},

        {"Iter3 fp32 near-boundary [2.999,3.001]", {32}, DType::FP32,
         []() { return GenerateRandomData({32}, 2.999f, 3.001f, 502); }, rtol, atol, ratio},
    };
}

/**
 * GetFp16TestCases - returns fp16 test cases for Iteration 3.
 *
 * Covers: basic shapes, multi-shape, boundary values, special values (inf/-inf/nan/0).
 * Precision: bit-exact (rtol=0, atol=0, pass_ratio=1.0)
 * fp16 intermediate computation is promoted to fp32, CPU golden matches NPU compute chain.
 */
static std::vector<TestCase> GetFp16TestCases() {
    const double rtol = 0;
    const double atol = 0;
    const double ratio = 1.0;

    return {
        // --- Basic shapes and value ranges ---
        {"fp16 1D basic [-1,1]", {1024}, DType::FP16,
         []() { return GenerateRandomData({1024}, -1.0f, 1.0f, 1000); }, rtol, atol, ratio},

        {"fp16 1D [0.01,1]", {512}, DType::FP16,
         []() { return GenerateRandomData({512}, 0.01f, 1.0f, 1001); }, rtol, atol, ratio},

        {"fp16 2D [-1,-0.01]", {32, 16}, DType::FP16,
         []() { return GenerateRandomData({32, 16}, -1.0f, -0.01f, 1002); }, rtol, atol, ratio},

        {"fp16 1D [1,2]", {256}, DType::FP16,
         []() { return GenerateRandomData({256}, 1.0f, 2.0f, 1003); }, rtol, atol, ratio},

        {"fp16 1D [2,10]", {256}, DType::FP16,
         []() { return GenerateRandomData({256}, 2.0f, 10.0f, 1004); }, rtol, atol, ratio},

        {"fp16 1D [10,1000]", {128}, DType::FP16,
         []() { return GenerateRandomData({128}, 10.0f, 1000.0f, 1005); }, rtol, atol, ratio},

        {"fp16 1D [-1000,-10]", {128}, DType::FP16,
         []() { return GenerateRandomData({128}, -1000.0f, -10.0f, 1006); }, rtol, atol, ratio},

        {"fp16 1D [-10,-2]", {256}, DType::FP16,
         []() { return GenerateRandomData({256}, -10.0f, -2.0f, 1007); }, rtol, atol, ratio},

        {"fp16 2D transition [-3,3]", {64, 32}, DType::FP16,
         []() { return GenerateRandomData({64, 32}, -3.0f, 3.0f, 1008); }, rtol, atol, ratio},

        {"fp16 1D full-range [-65504,65504]", {512}, DType::FP16,
         []() { return GenerateRandomData({512}, -65504.0f, 65504.0f, 1009); }, rtol, atol, ratio},

        // --- Multi-shape (exercise different Tiling paths) ---
        {"fp16 0D scalar", {}, DType::FP16,
         []() { return std::vector<float>{1.5f}; }, rtol, atol, ratio},

        {"fp16 1D tiny (3)", {3}, DType::FP16,
         []() { return GenerateRandomData({3}, -3.0f, 3.0f, 1010); }, rtol, atol, ratio},

        {"fp16 1D small (16)", {16}, DType::FP16,
         []() { return GenerateRandomData({16}, -5.0f, 5.0f, 1011); }, rtol, atol, ratio},

        {"fp16 1D aligned-256", {256}, DType::FP16,
         []() { return GenerateRandomData({256}, -3.0f, 3.0f, 1012); }, rtol, atol, ratio},

        {"fp16 1D prime-997", {997}, DType::FP16,
         []() { return GenerateRandomData({997}, -3.0f, 3.0f, 1013); }, rtol, atol, ratio},

        {"fp16 2D medium (64x64)", {64, 64}, DType::FP16,
         []() { return GenerateRandomData({64, 64}, -3.0f, 3.0f, 1014); }, rtol, atol, ratio},

        {"fp16 3D medium (8x32x32)", {8, 32, 32}, DType::FP16,
         []() { return GenerateRandomData({8, 32, 32}, -3.0f, 3.0f, 1015); }, rtol, atol, ratio},

        {"fp16 1D large-65536", {65536}, DType::FP16,
         []() { return GenerateRandomData({65536}, -3.0f, 3.0f, 1016); }, rtol, atol, ratio},

        {"fp16 1D large-131072", {131072}, DType::FP16,
         []() { return GenerateRandomData({131072}, -3.0f, 3.0f, 1017); }, rtol, atol, ratio},

        {"fp16 4D NCHW (1x3x32x32)", {1, 3, 32, 32}, DType::FP16,
         []() { return GenerateRandomData({1, 3, 32, 32}, -3.0f, 3.0f, 1018); }, rtol, atol, ratio},

        {"fp16 5D (2x3x4x5x6)", {2, 3, 4, 5, 6}, DType::FP16,
         []() { return GenerateRandomData({2, 3, 4, 5, 6}, -3.0f, 3.0f, 1019); }, rtol, atol, ratio},

        {"fp16 8D max-dim (2x2x2x2x3x3x3x5)", {2, 2, 2, 2, 3, 3, 3, 5}, DType::FP16,
         []() { return GenerateRandomData({2, 2, 2, 2, 3, 3, 3, 5}, -3.0f, 3.0f, 1020); }, rtol, atol, ratio},

        {"fp16 1D non-aligned-17", {17}, DType::FP16,
         []() { return GenerateRandomData({17}, -5.0f, 5.0f, 1021); }, rtol, atol, ratio},

        {"fp16 1D prime-127", {127}, DType::FP16,
         []() { return GenerateRandomData({127}, -3.0f, 3.0f, 1022); }, rtol, atol, ratio},

        // --- Boundary values ---
        {"fp16 Boundary x=-3 (y=0)", {16}, DType::FP16,
         []() { return std::vector<float>(16, -3.0f); }, rtol, atol, ratio},

        {"fp16 Boundary x=3 (y=x)", {16}, DType::FP16,
         []() { return std::vector<float>(16, 3.0f); }, rtol, atol, ratio},

        {"fp16 x<-3 region (y=0)", {32}, DType::FP16,
         []() { return GenerateRandomData({32}, -100.0f, -3.01f, 1030); }, rtol, atol, ratio},

        {"fp16 x>3 region (y=x)", {32}, DType::FP16,
         []() { return GenerateRandomData({32}, 3.01f, 100.0f, 1031); }, rtol, atol, ratio},

        {"fp16 Cross -3 boundary [-4,-2]", {64}, DType::FP16,
         []() { return GenerateRandomData({64}, -4.0f, -2.0f, 1032); }, rtol, atol, ratio},

        {"fp16 Cross 3 boundary [2,4]", {64}, DType::FP16,
         []() { return GenerateRandomData({64}, 2.0f, 4.0f, 1033); }, rtol, atol, ratio},

        {"fp16 near-boundary [-3.01,-2.99]", {32}, DType::FP16,
         []() { return GenerateRandomData({32}, -3.01f, -2.99f, 1034); }, rtol, atol, ratio},

        {"fp16 near-boundary [2.99,3.01]", {32}, DType::FP16,
         []() { return GenerateRandomData({32}, 2.99f, 3.01f, 1035); }, rtol, atol, ratio},

        // --- Special values ---
        {"fp16 Zero input (y=0)", {16}, DType::FP16,
         []() { return std::vector<float>(16, 0.0f); }, rtol, atol, ratio},

        {"fp16 inf input (y=inf)", {8}, DType::FP16,
         []() { return std::vector<float>(8, std::numeric_limits<float>::infinity()); }, rtol, atol, ratio},

        {"fp16 -inf input (y=0, verify fix)", {16}, DType::FP16,
         []() { return std::vector<float>(16, -std::numeric_limits<float>::infinity()); }, rtol, atol, ratio},

        {"fp16 nan input (y=nan)", {8}, DType::FP16,
         []() { return std::vector<float>(8, std::numeric_limits<float>::quiet_NaN()); }, rtol, atol, ratio},

        {"fp16 mixed specials (inf/-inf/nan/0/-3/3)", {64}, DType::FP16,
         []() { return GenerateMixedSpecialData({64}, 1040); }, rtol, atol, ratio},

        {"fp16 fp16-max (65504)", {8}, DType::FP16,
         []() { return std::vector<float>(8, 65504.0f); }, rtol, atol, ratio},

        {"fp16 fp16-neg-max (-65504)", {8}, DType::FP16,
         []() { return std::vector<float>(8, -65504.0f); }, rtol, atol, ratio},

        {"fp16 subnormal (6.1e-05)", {16}, DType::FP16,
         []() { return std::vector<float>(16, 6.103515625e-05f); }, rtol, atol, ratio},

        {"fp16 neg-subnormal (-6.1e-05)", {16}, DType::FP16,
         []() { return std::vector<float>(16, -6.103515625e-05f); }, rtol, atol, ratio},

        // --- Large shape with value-range combinations ---
        {"fp16 large all-negative (y=0)", {4096}, DType::FP16,
         []() { return GenerateRandomData({4096}, -100.0f, -3.0f, 1050); }, rtol, atol, ratio},

        {"fp16 large all-positive (y=x)", {4096}, DType::FP16,
         []() { return GenerateRandomData({4096}, 3.0f, 100.0f, 1051); }, rtol, atol, ratio},

        {"fp16 large transition [-3,3]", {8192}, DType::FP16,
         []() { return GenerateRandomData({8192}, -3.0f, 3.0f, 1052); }, rtol, atol, ratio},

        {"fp16 large mixed [-10,10]", {4096}, DType::FP16,
         []() { return GenerateRandomData({4096}, -10.0f, 10.0f, 1053); }, rtol, atol, ratio},

        {"fp16 [-0.01,0.01] small values", {256}, DType::FP16,
         []() { return GenerateRandomData({256}, -0.01f, 0.01f, 1054); }, rtol, atol, ratio},

        {"fp16 [-0.001,0.001] near-zero", {128}, DType::FP16,
         []() { return GenerateRandomData({128}, -0.001f, 0.001f, 1055); }, rtol, atol, ratio},
    };
}

/**
 * GetBf16TestCases - returns bf16 test cases for Iteration 3.
 *
 * Covers: basic shapes, multi-shape, boundary values, special values.
 * Precision: bit-exact (rtol=0, atol=0, pass_ratio=1.0)
 * bf16 intermediate computation is promoted to fp32, CPU golden matches NPU compute chain.
 */
static std::vector<TestCase> GetBf16TestCases() {
    const double rtol = 0;
    const double atol = 0;
    const double ratio = 1.0;

    return {
        // --- Basic shapes and value ranges ---
        {"bf16 1D basic [-1,1]", {1024}, DType::BF16,
         []() { return GenerateRandomData({1024}, -1.0f, 1.0f, 2000); }, rtol, atol, ratio},

        {"bf16 1D [0.01,1]", {512}, DType::BF16,
         []() { return GenerateRandomData({512}, 0.01f, 1.0f, 2001); }, rtol, atol, ratio},

        {"bf16 2D [-1,-0.01]", {32, 16}, DType::BF16,
         []() { return GenerateRandomData({32, 16}, -1.0f, -0.01f, 2002); }, rtol, atol, ratio},

        {"bf16 1D [1,2]", {256}, DType::BF16,
         []() { return GenerateRandomData({256}, 1.0f, 2.0f, 2003); }, rtol, atol, ratio},

        {"bf16 1D [2,10]", {256}, DType::BF16,
         []() { return GenerateRandomData({256}, 2.0f, 10.0f, 2004); }, rtol, atol, ratio},

        {"bf16 1D [10,1000]", {128}, DType::BF16,
         []() { return GenerateRandomData({128}, 10.0f, 1000.0f, 2005); }, rtol, atol, ratio},

        {"bf16 1D [-1000,-10]", {128}, DType::BF16,
         []() { return GenerateRandomData({128}, -1000.0f, -10.0f, 2006); }, rtol, atol, ratio},

        {"bf16 1D [-10,-2]", {256}, DType::BF16,
         []() { return GenerateRandomData({256}, -10.0f, -2.0f, 2007); }, rtol, atol, ratio},

        {"bf16 2D transition [-3,3]", {64, 32}, DType::BF16,
         []() { return GenerateRandomData({64, 32}, -3.0f, 3.0f, 2008); }, rtol, atol, ratio},

        {"bf16 1D full-range [-3.38e38,3.38e38]", {512}, DType::BF16,
         []() { return GenerateRandomData({512}, -3.38e+38f, 3.38e+38f, 2009); }, rtol, atol, ratio},

        // --- Multi-shape ---
        {"bf16 0D scalar", {}, DType::BF16,
         []() { return std::vector<float>{1.5f}; }, rtol, atol, ratio},

        {"bf16 1D tiny (3)", {3}, DType::BF16,
         []() { return GenerateRandomData({3}, -3.0f, 3.0f, 2010); }, rtol, atol, ratio},

        {"bf16 1D small (16)", {16}, DType::BF16,
         []() { return GenerateRandomData({16}, -5.0f, 5.0f, 2011); }, rtol, atol, ratio},

        {"bf16 1D aligned-256", {256}, DType::BF16,
         []() { return GenerateRandomData({256}, -3.0f, 3.0f, 2012); }, rtol, atol, ratio},

        {"bf16 1D prime-997", {997}, DType::BF16,
         []() { return GenerateRandomData({997}, -3.0f, 3.0f, 2013); }, rtol, atol, ratio},

        {"bf16 2D medium (64x64)", {64, 64}, DType::BF16,
         []() { return GenerateRandomData({64, 64}, -3.0f, 3.0f, 2014); }, rtol, atol, ratio},

        {"bf16 3D medium (8x32x32)", {8, 32, 32}, DType::BF16,
         []() { return GenerateRandomData({8, 32, 32}, -3.0f, 3.0f, 2015); }, rtol, atol, ratio},

        {"bf16 1D large-65536", {65536}, DType::BF16,
         []() { return GenerateRandomData({65536}, -3.0f, 3.0f, 2016); }, rtol, atol, ratio},

        {"bf16 1D large-131072", {131072}, DType::BF16,
         []() { return GenerateRandomData({131072}, -3.0f, 3.0f, 2017); }, rtol, atol, ratio},

        {"bf16 4D NCHW (1x3x32x32)", {1, 3, 32, 32}, DType::BF16,
         []() { return GenerateRandomData({1, 3, 32, 32}, -3.0f, 3.0f, 2018); }, rtol, atol, ratio},

        {"bf16 5D (2x3x4x5x6)", {2, 3, 4, 5, 6}, DType::BF16,
         []() { return GenerateRandomData({2, 3, 4, 5, 6}, -3.0f, 3.0f, 2019); }, rtol, atol, ratio},

        {"bf16 8D max-dim (2x2x2x2x3x3x3x5)", {2, 2, 2, 2, 3, 3, 3, 5}, DType::BF16,
         []() { return GenerateRandomData({2, 2, 2, 2, 3, 3, 3, 5}, -3.0f, 3.0f, 2020); }, rtol, atol, ratio},

        {"bf16 1D non-aligned-17", {17}, DType::BF16,
         []() { return GenerateRandomData({17}, -5.0f, 5.0f, 2021); }, rtol, atol, ratio},

        {"bf16 1D prime-127", {127}, DType::BF16,
         []() { return GenerateRandomData({127}, -3.0f, 3.0f, 2022); }, rtol, atol, ratio},

        // --- Boundary values ---
        {"bf16 Boundary x=-3 (y=0)", {16}, DType::BF16,
         []() { return std::vector<float>(16, -3.0f); }, rtol, atol, ratio},

        {"bf16 Boundary x=3 (y=x)", {16}, DType::BF16,
         []() { return std::vector<float>(16, 3.0f); }, rtol, atol, ratio},

        {"bf16 x<-3 region (y=0)", {32}, DType::BF16,
         []() { return GenerateRandomData({32}, -100.0f, -3.01f, 2030); }, rtol, atol, ratio},

        {"bf16 x>3 region (y=x)", {32}, DType::BF16,
         []() { return GenerateRandomData({32}, 3.01f, 100.0f, 2031); }, rtol, atol, ratio},

        {"bf16 Cross -3 boundary [-4,-2]", {64}, DType::BF16,
         []() { return GenerateRandomData({64}, -4.0f, -2.0f, 2032); }, rtol, atol, ratio},

        {"bf16 Cross 3 boundary [2,4]", {64}, DType::BF16,
         []() { return GenerateRandomData({64}, 2.0f, 4.0f, 2033); }, rtol, atol, ratio},

        {"bf16 near-boundary [-3.01,-2.99]", {32}, DType::BF16,
         []() { return GenerateRandomData({32}, -3.01f, -2.99f, 2034); }, rtol, atol, ratio},

        {"bf16 near-boundary [2.99,3.01]", {32}, DType::BF16,
         []() { return GenerateRandomData({32}, 2.99f, 3.01f, 2035); }, rtol, atol, ratio},

        // --- Special values ---
        {"bf16 Zero input (y=0)", {16}, DType::BF16,
         []() { return std::vector<float>(16, 0.0f); }, rtol, atol, ratio},

        {"bf16 inf input (y=inf)", {8}, DType::BF16,
         []() { return std::vector<float>(8, std::numeric_limits<float>::infinity()); }, rtol, atol, ratio},

        {"bf16 -inf input (y=0, verify fix)", {16}, DType::BF16,
         []() { return std::vector<float>(16, -std::numeric_limits<float>::infinity()); }, rtol, atol, ratio},

        {"bf16 nan input (y=nan)", {8}, DType::BF16,
         []() { return std::vector<float>(8, std::numeric_limits<float>::quiet_NaN()); }, rtol, atol, ratio},

        {"bf16 mixed specials (inf/-inf/nan/0/-3/3)", {64}, DType::BF16,
         []() { return GenerateMixedSpecialData({64}, 2040); }, rtol, atol, ratio},

        {"bf16 bf16-max (3.38e+38)", {8}, DType::BF16,
         []() { return std::vector<float>(8, 3.3895313892515355e+38f); }, rtol, atol, ratio},

        {"bf16 bf16-neg-max (-3.38e+38)", {8}, DType::BF16,
         []() { return std::vector<float>(8, -3.3895313892515355e+38f); }, rtol, atol, ratio},

        // --- Large shape with value-range combinations ---
        {"bf16 large all-negative (y=0)", {4096}, DType::BF16,
         []() { return GenerateRandomData({4096}, -100.0f, -3.0f, 2050); }, rtol, atol, ratio},

        {"bf16 large all-positive (y=x)", {4096}, DType::BF16,
         []() { return GenerateRandomData({4096}, 3.0f, 100.0f, 2051); }, rtol, atol, ratio},

        {"bf16 large transition [-3,3]", {8192}, DType::BF16,
         []() { return GenerateRandomData({8192}, -3.0f, 3.0f, 2052); }, rtol, atol, ratio},

        {"bf16 large mixed [-10,10]", {4096}, DType::BF16,
         []() { return GenerateRandomData({4096}, -10.0f, 10.0f, 2053); }, rtol, atol, ratio},

        {"bf16 [-0.01,0.01] small values", {256}, DType::BF16,
         []() { return GenerateRandomData({256}, -0.01f, 0.01f, 2054); }, rtol, atol, ratio},

        {"bf16 [-3,3] segment boundary", {256}, DType::BF16,
         []() { return GenerateRandomData({256}, -3.0f, 3.0f, 2055); }, rtol, atol, ratio},
    };
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("HardSwish ST Test (Iteration 3: Full dtype)");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: Mock (CPU golden)");
#else
    LOG_PRINT("Mode: Real (NPU)");
#endif

    // Step 1: CPU Golden self-test
    if (!TestGoldenCorrectness()) {
        LOG_PRINT("\n[FATAL] CPU Golden self-test FAILED. Aborting.");
        return 1;
    }

    // Step 2: Collect all test cases
    auto fp32_cases = GetFp32TestCases();
    auto fp16_cases = GetFp16TestCases();
    auto bf16_cases = GetBf16TestCases();

    std::vector<TestCase> all_cases;
    all_cases.insert(all_cases.end(), fp32_cases.begin(), fp32_cases.end());
    all_cases.insert(all_cases.end(), fp16_cases.begin(), fp16_cases.end());
    all_cases.insert(all_cases.end(), bf16_cases.begin(), bf16_cases.end());

    LOG_PRINT("\nTotal test cases: %zu (fp32=%zu, fp16=%zu, bf16=%zu)",
              all_cases.size(), fp32_cases.size(), fp16_cases.size(), bf16_cases.size());

    // Step 3: Run test cases
    int passed = 0, failed = 0;
    int fp32_pass = 0, fp32_fail = 0;
    int fp16_pass = 0, fp16_fail = 0;
    int bf16_pass = 0, bf16_fail = 0;

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    for (size_t idx = 0; idx < all_cases.size(); ++idx) {
        const auto& tc = all_cases[idx];
        LOG_PRINT("\n--- Case %zu/%zu: %s ---", idx + 1, all_cases.size(), tc.name);

        // Print shape
        std::string shape_str = "[";
        for (size_t s = 0; s < tc.shape.size(); ++s) {
            if (s > 0) shape_str += ", ";
            shape_str += std::to_string(tc.shape[s]);
        }
        shape_str += "]";
        LOG_PRINT("  Shape: %s, elements: %ld, dtype: %s",
                  shape_str.c_str(), GetShapeSize(tc.shape), DTypeName(tc.dtype));

        auto input_data = tc.data_generator();
        bool ok;

#ifdef USE_MOCK_ACLNN
        ok = RunTestWithDtype(input_data, tc.shape, tc.dtype, tc.rtol, tc.atol, tc.pass_ratio);
#else
        ok = RunTestWithDtype(input_data, tc.shape, tc.dtype, stream, tc.rtol, tc.atol, tc.pass_ratio);
#endif

        if (ok) {
            passed++;
            switch (tc.dtype) {
                case DType::FP32: fp32_pass++; break;
                case DType::FP16: fp16_pass++; break;
                case DType::BF16: bf16_pass++; break;
            }
        } else {
            failed++;
            switch (tc.dtype) {
                case DType::FP32: fp32_fail++; break;
                case DType::FP16: fp16_fail++; break;
                case DType::BF16: bf16_fail++; break;
            }
        }
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("Test Report");
    LOG_PRINT("========================================");
    LOG_PRINT("Total:  %d", passed + failed);
    LOG_PRINT("Passed: %d", passed);
    LOG_PRINT("Failed: %d", failed);
    LOG_PRINT("----------------------------------------");
    LOG_PRINT("fp32:  %d passed, %d failed (of %zu)", fp32_pass, fp32_fail, fp32_cases.size());
    LOG_PRINT("fp16:  %d passed, %d failed (of %zu)", fp16_pass, fp16_fail, fp16_cases.size());
    LOG_PRINT("bf16:  %d passed, %d failed (of %zu)", bf16_pass, bf16_fail, bf16_cases.size());
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
}
