/**
 * @file test_aclnn_softplus_v2.cpp
 * @brief SoftplusV2 operator ST test code
 *
 * Formula:
 *   y_i = (1/beta) * ln(1 + exp(beta * x_i))   if beta * x_i <= threshold
 *   y_i = x_i                                    if beta * x_i > threshold
 *
 * Precision standard (from TEST.md):
 *   float32:  rtol=0.0001, atol=0.0001
 *   float16:  rtol=0.001,  atol=0.001
 *   bfloat16: rtol=0.001,  atol=0.001
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>
#include <cstring>
#include <random>
#include <algorithm>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_softplus.h"
#endif

// ============================================================================
// Macros
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// Half-precision (float16) support
// ============================================================================

// Minimal float16 type for CPU golden computation
struct Float16 {
    uint16_t val;

    Float16() : val(0) {}
    Float16(float f) { fromFloat(f); }

    void fromFloat(float f) {
        uint32_t fbits;
        std::memcpy(&fbits, &f, sizeof(float));
        uint32_t sign = (fbits >> 16) & 0x8000;
        int32_t exponent = ((fbits >> 23) & 0xFF) - 127 + 15;
        uint32_t mantissa = fbits & 0x007FFFFF;

        if (std::isnan(f)) {
            val = static_cast<uint16_t>(sign | 0x7E00);
            return;
        }
        if (std::isinf(f)) {
            val = static_cast<uint16_t>(sign | 0x7C00);
            return;
        }
        if (exponent <= 0) {
            if (exponent < -10) {
                val = static_cast<uint16_t>(sign);
                return;
            }
            mantissa = (mantissa | 0x00800000) >> (1 - exponent);
            val = static_cast<uint16_t>(sign | (mantissa >> 13));
            return;
        }
        if (exponent >= 31) {
            val = static_cast<uint16_t>(sign | 0x7C00);
            return;
        }
        val = static_cast<uint16_t>(sign | (exponent << 10) | (mantissa >> 13));
    }

    float toFloat() const {
        uint32_t sign = (val & 0x8000) << 16;
        uint32_t exponent = (val >> 10) & 0x1F;
        uint32_t mantissa = val & 0x03FF;

        if (exponent == 0x1F) {
            uint32_t result = sign | 0x7F800000 | (mantissa << 13);
            float f;
            std::memcpy(&f, &result, sizeof(float));
            return f;
        }
        if (exponent == 0) {
            if (mantissa == 0) {
                uint32_t result = sign;
                float f;
                std::memcpy(&f, &result, sizeof(float));
                return f;
            }
            while (!(mantissa & 0x0400)) {
                mantissa <<= 1;
                exponent--;
            }
            exponent++;
            mantissa &= ~0x0400;
        }
        uint32_t result = sign | ((exponent + 112) << 23) | (mantissa << 13);
        float f;
        std::memcpy(&f, &result, sizeof(float));
        return f;
    }

    operator float() const { return toFloat(); }
};

// Minimal bfloat16 type for CPU golden computation
struct BFloat16 {
    uint16_t val;

    BFloat16() : val(0) {}
    BFloat16(float f) { fromFloat(f); }

    void fromFloat(float f) {
        uint32_t fbits;
        std::memcpy(&fbits, &f, sizeof(float));
        // Round to nearest even
        uint32_t rounding_bias = ((fbits >> 16) & 1) + 0x7FFF;
        fbits += rounding_bias;
        val = static_cast<uint16_t>(fbits >> 16);
    }

    float toFloat() const {
        uint32_t result = static_cast<uint32_t>(val) << 16;
        float f;
        std::memcpy(&f, &result, sizeof(float));
        return f;
    }

    operator float() const { return toFloat(); }
};

// ============================================================================
// Helper functions
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 1; // scalar tensor
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden computation
// ============================================================================

// Compute SoftplusV2 golden using double precision for accuracy
void ComputeGoldenFloat64(const double* x, double* output, size_t size,
                          double beta, double threshold) {
    for (size_t i = 0; i < size; ++i) {
        double bx = beta * x[i];
        if (bx > threshold) {
            output[i] = x[i];
        } else {
            output[i] = (1.0 / beta) * std::log(1.0 + std::exp(bx));
        }
    }
}

// ComputeGolden for float32: cast to double, compute, cast back
void ComputeGolden(const float* x, float* output, size_t size,
                   float beta, float threshold) {
    for (size_t i = 0; i < size; ++i) {
        double dx = static_cast<double>(x[i]);
        double dbeta = static_cast<double>(beta);
        double dthreshold = static_cast<double>(threshold);
        double bx = dbeta * dx;
        if (bx > dthreshold) {
            output[i] = x[i];
        } else {
            output[i] = static_cast<float>((1.0 / dbeta) * std::log(1.0 + std::exp(bx)));
        }
    }
}

// ComputeGolden for float16: cast to double, compute, cast back to float16
void ComputeGoldenFp16(const Float16* x, Float16* output, size_t size,
                       float beta, float threshold) {
    for (size_t i = 0; i < size; ++i) {
        double dx = static_cast<double>(x[i].toFloat());
        double dbeta = static_cast<double>(beta);
        double dthreshold = static_cast<double>(threshold);
        double bx = dbeta * dx;
        if (bx > dthreshold) {
            output[i] = Float16(x[i].toFloat());
        } else {
            float result = static_cast<float>((1.0 / dbeta) * std::log(1.0 + std::exp(bx)));
            output[i] = Float16(result);
        }
    }
}

// ComputeGolden for bfloat16: cast to double, compute, cast back to bfloat16
void ComputeGoldenBf16(const BFloat16* x, BFloat16* output, size_t size,
                       float beta, float threshold) {
    for (size_t i = 0; i < size; ++i) {
        double dx = static_cast<double>(x[i].toFloat());
        double dbeta = static_cast<double>(beta);
        double dthreshold = static_cast<double>(threshold);
        double bx = dbeta * dx;
        if (bx > dthreshold) {
            output[i] = BFloat16(x[i].toFloat());
        } else {
            float result = static_cast<float>((1.0 / dbeta) * std::log(1.0 + std::exp(bx)));
            output[i] = BFloat16(result);
        }
    }
}

// ============================================================================
// Precision comparison
// ============================================================================

bool CompareResultsFloat(const float* golden, const float* actual, size_t size,
                         double rtol, double atol) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(golden[i]);
        double a = static_cast<double>(actual[i]);

        // Special value handling
        if (std::isnan(g) && std::isnan(a)) continue;
        if (std::isinf(g) && std::isinf(a) && ((g > 0) == (a > 0))) continue;

        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::abs(g);

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  mismatch [%zu]: expected=%.8f, actual=%.8f, diff=%.8e, tol=%.8e",
                         i, g, a, diff, tolerance);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] All %zu elements matched (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] Found %d mismatches out of %zu elements", mismatch, size);
        return false;
    }
}

bool CompareResultsFp16(const Float16* golden, const Float16* actual, size_t size,
                        double rtol, double atol) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(golden[i].toFloat());
        double a = static_cast<double>(actual[i].toFloat());

        if (std::isnan(g) && std::isnan(a)) continue;
        if (std::isinf(g) && std::isinf(a) && ((g > 0) == (a > 0))) continue;

        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::abs(g);

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  mismatch [%zu]: expected=%.6f, actual=%.6f, diff=%.6e",
                         i, g, a, diff);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] All %zu elements matched (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] Found %d mismatches out of %zu elements", mismatch, size);
        return false;
    }
}

bool CompareResultsBf16(const BFloat16* golden, const BFloat16* actual, size_t size,
                        double rtol, double atol) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(golden[i].toFloat());
        double a = static_cast<double>(actual[i].toFloat());

        if (std::isnan(g) && std::isnan(a)) continue;
        if (std::isinf(g) && std::isinf(a) && ((g > 0) == (a > 0))) continue;

        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::abs(g);

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  mismatch [%zu]: expected=%.6f, actual=%.6f, diff=%.6e",
                         i, g, a, diff);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] All %zu elements matched (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] Found %d mismatches out of %zu elements", mismatch, size);
        return false;
    }
}

// ============================================================================
// CPU Golden self-test
// ============================================================================

bool TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden correctness self-test");
    LOG_PRINT("========================================");

    bool all_pass = true;

    // Test 1: Basic softplus with beta=1.0, threshold=20.0
    {
        float x[] = {0.0f, 1.0f, -1.0f, 5.0f, -5.0f};
        float output[5];
        float expected[5];
        // Compute expected using double precision
        for (int i = 0; i < 5; ++i) {
            double dx = static_cast<double>(x[i]);
            double bx = 1.0 * dx;
            if (bx > 20.0) {
                expected[i] = x[i];
            } else {
                expected[i] = static_cast<float>(std::log(1.0 + std::exp(bx)));
            }
        }

        ComputeGolden(x, output, 5, 1.0f, 20.0f);
        LOG_PRINT("\nTest 1: Basic softplus (beta=1.0, threshold=20.0)");
        bool match = CompareResultsFloat(expected, output, 5, 1e-6, 1e-6);
        LOG_PRINT("  Result: %s", match ? "PASS" : "FAIL");
        all_pass &= match;
    }

    // Test 2: Linear branch - beta*x > threshold
    {
        float x[] = {25.0f, 30.0f, 100.0f};
        float output[3];
        // When beta=1.0, threshold=20.0: beta*x > threshold => output = x
        ComputeGolden(x, output, 3, 1.0f, 20.0f);
        LOG_PRINT("\nTest 2: Linear branch (beta*x > threshold)");
        bool match = true;
        for (int i = 0; i < 3; ++i) {
            if (output[i] != x[i]) {
                LOG_PRINT("  mismatch [%d]: expected=%.6f, actual=%.6f", i, x[i], output[i]);
                match = false;
            }
        }
        if (match) LOG_PRINT("  [PASS] All 3 elements matched");
        LOG_PRINT("  Result: %s", match ? "PASS" : "FAIL");
        all_pass &= match;
    }

    // Test 3: Zero input => ln(2)/beta
    {
        float x[] = {0.0f};
        float output[1];
        ComputeGolden(x, output, 1, 1.0f, 20.0f);
        float expected_val = static_cast<float>(std::log(2.0)); // ln(1+exp(0)) = ln(2)
        LOG_PRINT("\nTest 3: Zero input => ln(2)/beta = %.6f", expected_val);
        bool match = CompareResultsFloat(&expected_val, output, 1, 1e-6, 1e-6);
        LOG_PRINT("  Result: %s", match ? "PASS" : "FAIL");
        all_pass &= match;
    }

    // Test 4: Different beta value
    {
        float x[] = {2.0f};
        float output[1];
        float beta = 0.5f;
        // beta*x = 1.0 <= 20.0, so: (1/0.5)*ln(1+exp(0.5*2.0)) = 2*ln(1+e)
        float expected_val = static_cast<float>(2.0 * std::log(1.0 + std::exp(1.0)));
        ComputeGolden(x, output, 1, beta, 20.0f);
        LOG_PRINT("\nTest 4: beta=0.5, x=2.0, expected=%.6f", expected_val);
        bool match = CompareResultsFloat(&expected_val, output, 1, 1e-6, 1e-6);
        LOG_PRINT("  Result: %s", match ? "PASS" : "FAIL");
        all_pass &= match;
    }

    // Test 5: Float16 golden
    {
        Float16 x[] = {Float16(1.0f), Float16(-1.0f), Float16(0.0f)};
        Float16 output[3];
        ComputeGoldenFp16(x, output, 3, 1.0f, 20.0f);
        LOG_PRINT("\nTest 5: Float16 golden");
        // Verify manually: softplus(1) ~= 1.3133, softplus(-1) ~= 0.3133, softplus(0) ~= 0.6931
        float results[3] = {output[0].toFloat(), output[1].toFloat(), output[2].toFloat()};
        float fp16_expected[3];
        fp16_expected[0] = static_cast<float>(std::log(1.0 + std::exp(1.0)));
        fp16_expected[1] = static_cast<float>(std::log(1.0 + std::exp(-1.0)));
        fp16_expected[2] = static_cast<float>(std::log(2.0));
        bool match = true;
        for (int i = 0; i < 3; ++i) {
            double diff = std::abs(results[i] - fp16_expected[i]);
            if (diff > 0.01) { // fp16 has limited precision
                LOG_PRINT("  mismatch [%d]: expected~%.4f, got=%.4f", i, fp16_expected[i], results[i]);
                match = false;
            }
        }
        if (match) LOG_PRINT("  [PASS] All 3 fp16 elements within tolerance");
        LOG_PRINT("  Result: %s", match ? "PASS" : "FAIL");
        all_pass &= match;
    }

    // Test 6: BFloat16 golden
    {
        BFloat16 x[] = {BFloat16(1.0f), BFloat16(-1.0f), BFloat16(0.0f)};
        BFloat16 output[3];
        ComputeGoldenBf16(x, output, 3, 1.0f, 20.0f);
        LOG_PRINT("\nTest 6: BFloat16 golden");
        float results[3] = {output[0].toFloat(), output[1].toFloat(), output[2].toFloat()};
        float bf16_expected[3];
        bf16_expected[0] = static_cast<float>(std::log(1.0 + std::exp(1.0)));
        bf16_expected[1] = static_cast<float>(std::log(1.0 + std::exp(-1.0)));
        bf16_expected[2] = static_cast<float>(std::log(2.0));
        bool match = true;
        for (int i = 0; i < 3; ++i) {
            double diff = std::abs(results[i] - bf16_expected[i]);
            if (diff > 0.02) { // bf16 has even more limited precision
                LOG_PRINT("  mismatch [%d]: expected~%.4f, got=%.4f", i, bf16_expected[i], results[i]);
                match = false;
            }
        }
        if (match) LOG_PRINT("  [PASS] All 3 bf16 elements within tolerance");
        LOG_PRINT("  Result: %s", match ? "PASS" : "FAIL");
        all_pass &= match;
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("Golden self-test result: %s", all_pass ? "ALL PASS" : "SOME FAILED");
    LOG_PRINT("========================================");

    return all_pass;
}

// ============================================================================
// Real mode helper functions
// ============================================================================

#ifndef USE_MOCK_ACLNN

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    if (shape.empty()) return {};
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
    auto size = GetShapeSize(shape) * sizeof(T);
    if (size == 0) {
        // Empty tensor
        *deviceAddr = nullptr;
        auto strides = ComputeStrides(shape);
        *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                                  strides.empty() ? nullptr : strides.data(),
                                  0, aclFormat::ACL_FORMAT_ND,
                                  shape.data(), shape.size(), nullptr);
        return ACL_SUCCESS;
    }

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;

    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.empty() ? nullptr : strides.data(),
                              0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

#endif

// ============================================================================
// Data type enum for test cases
// ============================================================================
enum class DType {
    FLOAT32,
    FLOAT16,
    BFLOAT16
};

const char* DTypeToString(DType dt) {
    switch (dt) {
        case DType::FLOAT32: return "float32";
        case DType::FLOAT16: return "float16";
        case DType::BFLOAT16: return "bfloat16";
    }
    return "unknown";
}

// ============================================================================
// Test case definition
// ============================================================================

struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    DType dtype;
    float beta;
    float threshold;
    // Data generation: returns vector<float> as the input values (will be cast to dtype)
    std::function<std::vector<float>()> gen_data;
};

// ============================================================================
// Unified test executor
// ============================================================================

#ifdef USE_MOCK_ACLNN

bool RunTest(const TestCase& tc) {
    LOG_PRINT("\n[Mock] Test: %s (dtype=%s, beta=%.4f, threshold=%.4f)",
              tc.name, DTypeToString(tc.dtype), tc.beta, tc.threshold);

    size_t size = GetShapeSize(tc.shape);
    if (size == 0) {
        LOG_PRINT("  [PASS] Empty tensor, skip");
        return true;
    }

    auto input_data = tc.gen_data();
    if (input_data.size() != static_cast<size_t>(size)) {
        LOG_PRINT("  [FAIL] Data size mismatch: gen=%zu, shape=%lld", input_data.size(), (long long)size);
        return false;
    }

    if (tc.dtype == DType::FLOAT32) {
        std::vector<float> golden(size);
        std::vector<float> output(size);
        ComputeGolden(input_data.data(), golden.data(), size, tc.beta, tc.threshold);
        // In mock mode, output = golden
        output = golden;
        return CompareResultsFloat(golden.data(), output.data(), size, 0.0001, 0.0001);
    } else if (tc.dtype == DType::FLOAT16) {
        std::vector<Float16> x_fp16(size);
        for (size_t i = 0; i < size; ++i) x_fp16[i] = Float16(input_data[i]);
        std::vector<Float16> golden(size);
        std::vector<Float16> output(size);
        ComputeGoldenFp16(x_fp16.data(), golden.data(), size, tc.beta, tc.threshold);
        output = golden;
        return CompareResultsFp16(golden.data(), output.data(), size, 0.001, 0.001);
    } else { // BFLOAT16
        std::vector<BFloat16> x_bf16(size);
        for (size_t i = 0; i < size; ++i) x_bf16[i] = BFloat16(input_data[i]);
        std::vector<BFloat16> golden(size);
        std::vector<BFloat16> output(size);
        ComputeGoldenBf16(x_bf16.data(), golden.data(), size, tc.beta, tc.threshold);
        output = golden;
        return CompareResultsBf16(golden.data(), output.data(), size, 0.001, 0.001);
    }
}

#else

bool RunTest(const TestCase& tc, aclrtStream stream) {
    LOG_PRINT("\n[Real] Test: %s (dtype=%s, beta=%.4f, threshold=%.4f)",
              tc.name, DTypeToString(tc.dtype), tc.beta, tc.threshold);

    size_t size = GetShapeSize(tc.shape);
    if (size == 0) {
        LOG_PRINT("  [PASS] Empty tensor, skip");
        return true;
    }

    auto input_data = tc.gen_data();

    aclDataType aclDtype;
    switch (tc.dtype) {
        case DType::FLOAT32: aclDtype = ACL_FLOAT; break;
        case DType::FLOAT16: aclDtype = ACL_FLOAT16; break;
        case DType::BFLOAT16: aclDtype = ACL_BF16; break;
    }

    // Create aclScalar for beta and threshold
    float sbeta = tc.beta;
    float sthreshold = tc.threshold;
    aclScalar* betaScalar = aclCreateScalar(&sbeta, ACL_FLOAT);
    aclScalar* thresholdScalar = aclCreateScalar(&sthreshold, ACL_FLOAT);

    // Prepare input data in the correct dtype format
    void* x_dev = nullptr;
    void* y_dev = nullptr;
    aclTensor* x_tensor = nullptr;
    aclTensor* y_tensor = nullptr;
    bool result = false;

    if (tc.dtype == DType::FLOAT32) {
        std::vector<float> x_host(input_data.begin(), input_data.end());
        std::vector<float> y_host(size, 0.0f);

        if (CreateAclTensor(x_host, tc.shape, &x_dev, aclDtype, &x_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create x tensor");
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            return false;
        }
        if (CreateAclTensor(y_host, tc.shape, &y_dev, aclDtype, &y_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create y tensor");
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclrtFree(x_dev);
            return false;
        }

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        auto ret = aclnnSoftplusGetWorkspaceSize(x_tensor, betaScalar, thresholdScalar,
                                                    y_tensor, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  GetWorkspaceSize failed: %d", ret);
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclDestroyTensor(y_tensor);
            aclrtFree(x_dev); aclrtFree(y_dev);
            return false;
        }

        void* workspace = nullptr;
        if (workspaceSize > 0) {
            aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        }

        ret = aclnnSoftplus(workspace, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnSoftplus failed: %d", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclDestroyTensor(y_tensor);
            aclrtFree(x_dev); aclrtFree(y_dev);
            return false;
        }

        aclrtSynchronizeStream(stream);

        std::vector<float> npu_output(size);
        aclrtMemcpy(npu_output.data(), size * sizeof(float), y_dev,
                     size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

        // Compute golden
        std::vector<float> golden(size);
        ComputeGolden(x_host.data(), golden.data(), size, tc.beta, tc.threshold);

        result = CompareResultsFloat(golden.data(), npu_output.data(), size, 0.0001, 0.0001);

        if (workspace) aclrtFree(workspace);
    } else if (tc.dtype == DType::FLOAT16) {
        std::vector<Float16> x_host(size);
        for (size_t i = 0; i < size; ++i) x_host[i] = Float16(input_data[i]);
        std::vector<Float16> y_host(size);

        if (CreateAclTensor(x_host, tc.shape, &x_dev, aclDtype, &x_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create x tensor");
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            return false;
        }
        if (CreateAclTensor(y_host, tc.shape, &y_dev, aclDtype, &y_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create y tensor");
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclrtFree(x_dev);
            return false;
        }

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        auto ret = aclnnSoftplusGetWorkspaceSize(x_tensor, betaScalar, thresholdScalar,
                                                    y_tensor, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  GetWorkspaceSize failed: %d", ret);
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclDestroyTensor(y_tensor);
            aclrtFree(x_dev); aclrtFree(y_dev);
            return false;
        }

        void* workspace = nullptr;
        if (workspaceSize > 0) {
            aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        }

        ret = aclnnSoftplus(workspace, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnSoftplus failed: %d", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclDestroyTensor(y_tensor);
            aclrtFree(x_dev); aclrtFree(y_dev);
            return false;
        }

        aclrtSynchronizeStream(stream);

        std::vector<Float16> npu_output(size);
        aclrtMemcpy(npu_output.data(), size * sizeof(Float16), y_dev,
                     size * sizeof(Float16), ACL_MEMCPY_DEVICE_TO_HOST);

        // Compute golden
        std::vector<Float16> golden(size);
        ComputeGoldenFp16(x_host.data(), golden.data(), size, tc.beta, tc.threshold);

        result = CompareResultsFp16(golden.data(), npu_output.data(), size, 0.001, 0.001);

        if (workspace) aclrtFree(workspace);
    } else { // BFLOAT16
        std::vector<BFloat16> x_host(size);
        for (size_t i = 0; i < size; ++i) x_host[i] = BFloat16(input_data[i]);
        std::vector<BFloat16> y_host(size);

        if (CreateAclTensor(x_host, tc.shape, &x_dev, aclDtype, &x_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create x tensor");
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            return false;
        }
        if (CreateAclTensor(y_host, tc.shape, &y_dev, aclDtype, &y_tensor) != ACL_SUCCESS) {
            LOG_PRINT("  Failed to create y tensor");
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclrtFree(x_dev);
            return false;
        }

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        auto ret = aclnnSoftplusGetWorkspaceSize(x_tensor, betaScalar, thresholdScalar,
                                                    y_tensor, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  GetWorkspaceSize failed: %d", ret);
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclDestroyTensor(y_tensor);
            aclrtFree(x_dev); aclrtFree(y_dev);
            return false;
        }

        void* workspace = nullptr;
        if (workspaceSize > 0) {
            aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        }

        ret = aclnnSoftplus(workspace, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnSoftplus failed: %d", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyScalar(betaScalar); aclDestroyScalar(thresholdScalar);
            aclDestroyTensor(x_tensor); aclDestroyTensor(y_tensor);
            aclrtFree(x_dev); aclrtFree(y_dev);
            return false;
        }

        aclrtSynchronizeStream(stream);

        std::vector<BFloat16> npu_output(size);
        aclrtMemcpy(npu_output.data(), size * sizeof(BFloat16), y_dev,
                     size * sizeof(BFloat16), ACL_MEMCPY_DEVICE_TO_HOST);

        // Compute golden
        std::vector<BFloat16> golden(size);
        ComputeGoldenBf16(x_host.data(), golden.data(), size, tc.beta, tc.threshold);

        result = CompareResultsBf16(golden.data(), npu_output.data(), size, 0.001, 0.001);

        if (workspace) aclrtFree(workspace);
    }

    aclDestroyScalar(betaScalar);
    aclDestroyScalar(thresholdScalar);
    aclDestroyTensor(x_tensor);
    aclDestroyTensor(y_tensor);
    if (x_dev) aclrtFree(x_dev);
    if (y_dev) aclrtFree(y_dev);

    return result;
}

#endif

// ============================================================================
// Random data generation helper
// ============================================================================

std::vector<float> GenRandomData(size_t count, float low, float high, unsigned seed = 42) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(low, high);
    std::vector<float> data(count);
    for (size_t i = 0; i < count; ++i) data[i] = dist(gen);
    return data;
}

std::vector<float> GenConstantData(size_t count, float val) {
    return std::vector<float>(count, val);
}

// ============================================================================
// Test cases (L0 - Iteration 1: basic shapes + all 3 dtypes)
// ============================================================================

std::vector<TestCase> GetIterOneTestCases() {
    return {
        // ---- FP32 basic cases ----
        {"L0-FP32-basic-2d", {4, 8}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 100); }},

        {"L0-FP32-1d", {16}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(16, -3.0f, 3.0f, 101); }},

        {"L0-FP32-3d", {2, 3, 4}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(24, -10.0f, 10.0f, 102); }},

        {"L0-FP32-beta-0.5", {8}, DType::FLOAT32, 0.5f, 20.0f,
         []() { return GenRandomData(8, -2.0f, 2.0f, 103); }},

        {"L0-FP32-threshold-0.5", {8}, DType::FLOAT32, 1.0f, 0.5f,
         []() { return GenRandomData(8, -2.0f, 2.0f, 104); }},

        {"L0-FP32-zero-input", {4}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenConstantData(4, 0.0f); }},

        {"L0-FP32-linear-branch", {4}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return std::vector<float>{25.0f, 30.0f, 50.0f, 100.0f}; }},

        {"L0-FP32-negative-input", {4}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return std::vector<float>{-10.0f, -5.0f, -1.0f, -0.01f}; }},

        // ---- FP16 basic cases ----
        {"L0-FP16-basic-2d", {4, 8}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 200); }},

        {"L0-FP16-1d", {16}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(16, -3.0f, 3.0f, 201); }},

        {"L0-FP16-3d", {2, 3, 4}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(24, -1.0f, 1.0f, 202); }},

        {"L0-FP16-beta-2.0", {8}, DType::FLOAT16, 2.0f, 20.0f,
         []() { return GenRandomData(8, -1.0f, 1.0f, 203); }},

        {"L0-FP16-zero-input", {4}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenConstantData(4, 0.0f); }},

        // ---- BF16 basic cases ----
        {"L0-BF16-basic-2d", {4, 8}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 300); }},

        {"L0-BF16-1d", {16}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(16, -3.0f, 3.0f, 301); }},

        {"L0-BF16-3d", {2, 3, 4}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(24, -1.0f, 1.0f, 302); }},

        {"L0-BF16-beta-0.5", {8}, DType::BFLOAT16, 0.5f, 20.0f,
         []() { return GenRandomData(8, -2.0f, 2.0f, 303); }},

        {"L0-BF16-zero-input", {4}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenConstantData(4, 0.0f); }},
    };
}

// ============================================================================
// Test cases (L0 - Iteration 2: multi-shape combinations)
// Derived from L0 test cases CSV, covering diverse dimensions and sizes
// to exercise different Tiling strategies.
// ============================================================================

std::vector<TestCase> GetIterTwoTestCases() {
    return {
        // ---- FP32 multi-shape cases ----
        // 2D medium shape (from L0-012: [1,9] with zero input, threshold=0)
        {"L0-FP32-2d-1x9-zero-threshold0", {1, 9}, DType::FLOAT32, 1.0f, 0.0f,
         []() { return GenConstantData(9, 0.0f); }},

        // 4D shape with negative beta (from L0-013: [5509,3,1,4])
        {"L0-FP32-4d-medium-neg-beta", {64, 3, 1, 4}, DType::FLOAT32, -4.042f, 73.74f,
         []() { return GenRandomData(768, 0.01f, 1.0f, 400); }},

        // 6D shape with inf input (from L0-014: [1,1,479,4,1,4])
        {"L0-FP32-6d-inf-input", {1, 1, 8, 4, 1, 4}, DType::FLOAT32, 3.006f, 0.701f,
         []() {
             auto data = std::vector<float>(128);
             float inf_val = std::numeric_limits<float>::infinity();
             for (size_t i = 0; i < 128; ++i) data[i] = inf_val;
             return data;
         }},

        // 7D shape with full range (from L0-016: [1,3333,1,1,1,3,2])
        {"L0-FP32-7d-neg-beta-fullrange", {1, 32, 1, 1, 1, 3, 2}, DType::FLOAT32, -1.509f, 0.545f,
         []() { return GenRandomData(192, -100.0f, 100.0f, 401); }},

        // 5D shape with max float (from L0-019: [46,3,2,4,10])
        {"L0-FP32-5d-max-float", {4, 3, 2, 4, 10}, DType::FLOAT32, 0.1f, 0.804f,
         []() {
             float max_val = 3.4028235e+38f;
             return GenConstantData(960, max_val);
         }},

        // 8D shape with tiny values (from L0-020: [1689,7,30,9,1,1,1,5])
        {"L0-FP32-8d-tiny-values-neg-threshold", {2, 7, 3, 3, 1, 1, 1, 5}, DType::FLOAT32, 5.162f, -1.0f,
         []() { return GenRandomData(630, -3.05e-05f, 3.05e-05f, 402); }},

        // 8D shape with tiny neg denorm (from L0-024: [6944,21,13,1,2,1,2,4])
        {"L0-FP32-8d-denorm-large-beta", {2, 3, 4, 1, 2, 1, 2, 4}, DType::FLOAT32, 7.113f, 59.82f,
         []() { return GenConstantData(384, -1.1754943508e-38f); }},

        // 4D shape with nan input (from L0-029: [1,1,1,4])
        {"L0-FP32-4d-nan-neg-beta", {1, 1, 1, 4}, DType::FLOAT32, -3.104f, 1.0f,
         []() {
             float nan_val = std::numeric_limits<float>::quiet_NaN();
             return std::vector<float>{nan_val, nan_val, nan_val, nan_val};
         }},

        // Large 1D shape to test multi-core splitting
        {"L0-FP32-1d-large", {65536}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(65536, -10.0f, 10.0f, 403); }},

        // ---- FP16 multi-shape cases ----
        // 1D small (from L0-001: [9])
        {"L0-FP16-1d-9-small-neg-beta", {9}, DType::FLOAT16, -0.00615f, 72.05f,
         []() { return GenRandomData(9, 0.001f, 0.01f, 500); }},

        // 4D shape (from L0-005: [4,331,13,4])
        {"L0-FP16-4d-fullrange-small-beta", {4, 16, 13, 4}, DType::FLOAT16, 0.1f, 11.18f,
         []() { return GenRandomData(3328, -100.0f, 100.0f, 501); }},

        // 6D shape with small values (from L0-006: [4,1,1,1,1,18])
        {"L0-FP16-6d-neg-threshold", {4, 1, 1, 1, 1, 18}, DType::FLOAT16, 1.0f, -1.0f,
         []() { return GenRandomData(72, 2.0f, 10.0f, 502); }},

        // 5D shape with max fp16 (from L0-008: [1,179,9,1,3])
        {"L0-FP16-5d-max-fp16", {1, 8, 9, 1, 3}, DType::FLOAT16, 0.00812f, 0.420f,
         []() { return GenConstantData(216, 65504.0f); }},

        // 1D large (from L0-010: [13458])
        {"L0-FP16-1d-large-neg-beta", {13458}, DType::FLOAT16, -0.770f, 50.0f,
         []() { return GenRandomData(13458, -100.0f, 100.0f, 503); }},

        // 2D shape (from L0-021: [1,6])
        {"L0-FP16-2d-tiny-range", {1, 6}, DType::FLOAT16, 1.417f, 1.0f,
         []() { return GenRandomData(6, -0.01f, 0.01f, 504); }},

        // 6D shape (from L0-022: [30,3,3,1,3,2])
        {"L0-FP16-6d-tiny-range", {4, 3, 3, 1, 3, 2}, DType::FLOAT16, 1.0f, 10.81f,
         []() { return GenRandomData(216, -0.0078125f, 0.0078125f, 505); }},

        // 8D shape with neg fp16 max (from L0-011: [377,29,1,2,1,1,2,4])
        {"L0-FP16-8d-neg-max-fp16", {2, 3, 1, 2, 1, 1, 2, 4}, DType::FLOAT16, 0.0244f, 43.63f,
         []() { return GenConstantData(96, -65504.0f); }},

        // 1D very small (from L0-017: [35])
        {"L0-FP16-1d-35-neg-tiny-range", {35}, DType::FLOAT16, -0.00962f, 20.0f,
         []() { return GenRandomData(35, -0.001f, 0.0f, 506); }},

        // Large 3D to test multi-core (from L0-004: [60,31,1547])
        {"L0-FP16-3d-large", {8, 16, 256}, DType::FLOAT16, 2.0f, 1.0f,
         []() { return GenRandomData(32768, 10.0f, 1000.0f, 507); }},

        // ---- BF16 multi-shape cases ----
        // 2D shape (from L0-003: [185,58])
        {"L0-BF16-2d-medium-neg-threshold", {32, 58}, DType::BFLOAT16, 1.971f, -10.0f,
         []() { return GenRandomData(1856, 1.0f, 2.0f, 600); }},

        // 8D shape with denorm (from L0-007: [1,3,1,3,1,2,1,5])
        {"L0-BF16-8d-denorm-large-beta", {1, 3, 1, 3, 1, 2, 1, 5}, DType::BFLOAT16, 15.494f, 0.000976f,
         []() { return GenConstantData(90, 1.1754943508e-38f); }},

        // 7D shape with small values (from L0-009: [1,1,1,1,1,1,7])
        {"L0-BF16-7d-small", {1, 1, 1, 1, 1, 1, 7}, DType::BFLOAT16, 1.0f, 10.0f,
         []() { return GenRandomData(7, -1.0f, 1.0f, 601); }},

        // 4D shape with neg bf16 extreme (from L0-015: [1,1,1,4])
        {"L0-BF16-4d-neg-extreme", {1, 1, 1, 4}, DType::BFLOAT16, 2.0f, 0.5f,
         []() { return GenConstantData(4, -3.3895e+38f); }},

        // 5D shape (from L0-025: [2,2,1,2,4])
        {"L0-BF16-5d-neg-values-large-beta", {2, 2, 1, 2, 4}, DType::BFLOAT16, 5.0f, 35.47f,
         []() { return GenRandomData(32, -2.0f, -1.0f, 602); }},

        // Large 1D to test multi-core
        {"L0-BF16-1d-large", {32768}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(32768, -5.0f, 5.0f, 603); }},

        // 3D medium with small beta
        {"L0-BF16-3d-medium-small-beta", {8, 16, 32}, DType::BFLOAT16, 0.1f, 20.0f,
         []() { return GenRandomData(4096, -10.0f, 10.0f, 604); }},
    };
}

// ============================================================================
// Test cases (L0/L1 - Iteration 3: full dtype, boundary, special values)
// ============================================================================

std::vector<TestCase> GetIterThreeTestCases() {
    float f32_max = 3.4028235e+38f;
    float f32_min_pos = 1.1754943508e-38f; // smallest normal float32
    float fp16_max = 65504.0f;
    float fp16_min_pos = 6.103515625e-05f; // smallest normal float16
    float inf_val = std::numeric_limits<float>::infinity();
    float nan_val = std::numeric_limits<float>::quiet_NaN();

    return {
        // ================================================================
        // Group 1: Full dtype cross-validation (fp32/fp16/bf16 x shapes)
        // ================================================================

        // -- FP32 cross-validation shapes --
        {"Iter3-FP32-scalar-0d", {}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return std::vector<float>{2.5f}; }},

        {"Iter3-FP32-1elem", {1}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return std::vector<float>{-3.0f}; }},

        {"Iter3-FP32-5d-cross", {2, 3, 2, 2, 2}, DType::FLOAT32, 0.5f, 10.0f,
         []() { return GenRandomData(48, -5.0f, 5.0f, 700); }},

        {"Iter3-FP32-7d-cross", {1, 2, 1, 3, 1, 2, 4}, DType::FLOAT32, 2.0f, 20.0f,
         []() { return GenRandomData(48, -10.0f, 10.0f, 701); }},

        {"Iter3-FP32-non-aligned-17", {17}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(17, -5.0f, 5.0f, 702); }},

        {"Iter3-FP32-non-aligned-33", {33}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(33, -5.0f, 5.0f, 703); }},

        {"Iter3-FP32-non-aligned-127", {127}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(127, -10.0f, 10.0f, 704); }},

        {"Iter3-FP32-non-aligned-1023", {1023}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(1023, -10.0f, 10.0f, 705); }},

        {"Iter3-FP32-2d-3x7", {3, 7}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(21, -3.0f, 3.0f, 706); }},

        // -- FP16 cross-validation shapes --
        {"Iter3-FP16-scalar-0d", {}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return std::vector<float>{1.5f}; }},

        {"Iter3-FP16-1elem", {1}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return std::vector<float>{-2.0f}; }},

        {"Iter3-FP16-5d-cross", {2, 3, 2, 2, 2}, DType::FLOAT16, 0.5f, 10.0f,
         []() { return GenRandomData(48, -5.0f, 5.0f, 710); }},

        {"Iter3-FP16-7d-cross", {1, 2, 1, 3, 1, 2, 4}, DType::FLOAT16, 2.0f, 20.0f,
         []() { return GenRandomData(48, -5.0f, 5.0f, 711); }},

        {"Iter3-FP16-non-aligned-17", {17}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(17, -5.0f, 5.0f, 712); }},

        {"Iter3-FP16-non-aligned-33", {33}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(33, -5.0f, 5.0f, 713); }},

        {"Iter3-FP16-non-aligned-127", {127}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(127, -5.0f, 5.0f, 714); }},

        {"Iter3-FP16-2d-3x7", {3, 7}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(21, -3.0f, 3.0f, 715); }},

        // -- BF16 cross-validation shapes --
        {"Iter3-BF16-scalar-0d", {}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return std::vector<float>{0.5f}; }},

        {"Iter3-BF16-1elem", {1}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return std::vector<float>{-1.0f}; }},

        {"Iter3-BF16-5d-cross", {2, 3, 2, 2, 2}, DType::BFLOAT16, 0.5f, 10.0f,
         []() { return GenRandomData(48, -5.0f, 5.0f, 720); }},

        {"Iter3-BF16-7d-cross", {1, 2, 1, 3, 1, 2, 4}, DType::BFLOAT16, 2.0f, 20.0f,
         []() { return GenRandomData(48, -5.0f, 5.0f, 721); }},

        {"Iter3-BF16-non-aligned-17", {17}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(17, -5.0f, 5.0f, 722); }},

        {"Iter3-BF16-non-aligned-33", {33}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(33, -5.0f, 5.0f, 723); }},

        {"Iter3-BF16-non-aligned-127", {127}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(127, -5.0f, 5.0f, 724); }},

        {"Iter3-BF16-2d-3x7", {3, 7}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(21, -3.0f, 3.0f, 725); }},

        // ================================================================
        // Group 2: Special parameter combinations
        // ================================================================

        // -- Extreme small beta --
        {"Iter3-FP32-beta-0.001", {32}, DType::FLOAT32, 0.001f, 20.0f,
         []() { return GenRandomData(32, -10.0f, 10.0f, 730); }},

        {"Iter3-FP16-beta-0.001", {32}, DType::FLOAT16, 0.001f, 20.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 731); }},

        {"Iter3-BF16-beta-0.001", {32}, DType::BFLOAT16, 0.001f, 20.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 732); }},

        // -- Extreme large beta --
        {"Iter3-FP32-beta-100", {32}, DType::FLOAT32, 100.0f, 20.0f,
         []() { return GenRandomData(32, -0.1f, 0.1f, 733); }},

        {"Iter3-FP16-beta-100", {32}, DType::FLOAT16, 100.0f, 20.0f,
         []() { return GenRandomData(32, -0.1f, 0.1f, 734); }},

        {"Iter3-BF16-beta-100", {32}, DType::BFLOAT16, 100.0f, 20.0f,
         []() { return GenRandomData(32, -0.1f, 0.1f, 735); }},

        // -- Negative beta (all dtypes) --
        {"Iter3-FP32-neg-beta-minus1", {32}, DType::FLOAT32, -1.0f, 20.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 736); }},

        {"Iter3-FP16-neg-beta-minus0.01", {32}, DType::FLOAT16, -0.01f, 20.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 737); }},

        {"Iter3-BF16-neg-beta-minus5", {32}, DType::BFLOAT16, -5.0f, 20.0f,
         []() { return GenRandomData(32, -2.0f, 2.0f, 738); }},

        // -- Threshold extreme values --
        {"Iter3-FP32-threshold-0", {32}, DType::FLOAT32, 1.0f, 0.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 740); }},

        {"Iter3-FP16-threshold-0", {32}, DType::FLOAT16, 1.0f, 0.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 741); }},

        {"Iter3-BF16-threshold-0", {32}, DType::BFLOAT16, 1.0f, 0.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 742); }},

        {"Iter3-FP32-threshold-neg10", {32}, DType::FLOAT32, 1.0f, -10.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 743); }},

        {"Iter3-FP16-threshold-neg10", {32}, DType::FLOAT16, 1.0f, -10.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 744); }},

        {"Iter3-BF16-threshold-neg10", {32}, DType::BFLOAT16, 1.0f, -10.0f,
         []() { return GenRandomData(32, -5.0f, 5.0f, 745); }},

        {"Iter3-FP32-threshold-100", {32}, DType::FLOAT32, 1.0f, 100.0f,
         []() { return GenRandomData(32, -50.0f, 50.0f, 746); }},

        {"Iter3-FP16-threshold-100", {32}, DType::FLOAT16, 1.0f, 100.0f,
         []() { return GenRandomData(32, -50.0f, 50.0f, 747); }},

        // -- Combined extreme beta + threshold --
        {"Iter3-FP32-beta-0.001-threshold-0", {16}, DType::FLOAT32, 0.001f, 0.0f,
         []() { return GenRandomData(16, -10.0f, 10.0f, 750); }},

        {"Iter3-FP32-beta-100-threshold-neg5", {16}, DType::FLOAT32, 100.0f, -5.0f,
         []() { return GenRandomData(16, -1.0f, 1.0f, 751); }},

        {"Iter3-FP32-neg-beta-neg-threshold", {16}, DType::FLOAT32, -2.0f, -10.0f,
         []() { return GenRandomData(16, -5.0f, 5.0f, 752); }},

        // ================================================================
        // Group 3: Special input values (inf, nan, extreme, all-zero)
        // ================================================================

        // -- inf inputs (all dtypes) --
        {"Iter3-FP32-inf-input", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [inf_val]() { return std::vector<float>{inf_val, inf_val, inf_val, inf_val,
                                                  inf_val, inf_val, inf_val, inf_val}; }},

        {"Iter3-FP16-inf-input", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [inf_val]() { return std::vector<float>{inf_val, inf_val, inf_val, inf_val,
                                                  inf_val, inf_val, inf_val, inf_val}; }},

        {"Iter3-BF16-inf-input", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         [inf_val]() { return std::vector<float>{inf_val, inf_val, inf_val, inf_val,
                                                  inf_val, inf_val, inf_val, inf_val}; }},

        // -- negative inf inputs (all dtypes) --
        {"Iter3-FP32-neg-inf-input", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [inf_val]() { return std::vector<float>{-inf_val, -inf_val, -inf_val, -inf_val,
                                                  -inf_val, -inf_val, -inf_val, -inf_val}; }},

        {"Iter3-FP16-neg-inf-input", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [inf_val]() { return std::vector<float>{-inf_val, -inf_val, -inf_val, -inf_val,
                                                  -inf_val, -inf_val, -inf_val, -inf_val}; }},

        {"Iter3-BF16-neg-inf-input", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         [inf_val]() { return std::vector<float>{-inf_val, -inf_val, -inf_val, -inf_val,
                                                  -inf_val, -inf_val, -inf_val, -inf_val}; }},

        // -- nan inputs (all dtypes) --
        {"Iter3-FP32-nan-input", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [nan_val]() { return std::vector<float>{nan_val, nan_val, nan_val, nan_val,
                                                  nan_val, nan_val, nan_val, nan_val}; }},

        {"Iter3-FP16-nan-input", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [nan_val]() { return std::vector<float>{nan_val, nan_val, nan_val, nan_val,
                                                  nan_val, nan_val, nan_val, nan_val}; }},

        {"Iter3-BF16-nan-input", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         [nan_val]() { return std::vector<float>{nan_val, nan_val, nan_val, nan_val,
                                                  nan_val, nan_val, nan_val, nan_val}; }},

        // -- mixed special values --
        {"Iter3-FP32-mixed-special", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [inf_val, nan_val]() { return std::vector<float>{0.0f, inf_val, -inf_val, nan_val,
                                                           1.0f, -1.0f, inf_val, nan_val}; }},

        {"Iter3-FP16-mixed-special", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [inf_val, nan_val]() { return std::vector<float>{0.0f, inf_val, -inf_val, nan_val,
                                                           1.0f, -1.0f, inf_val, nan_val}; }},

        {"Iter3-BF16-mixed-special", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         [inf_val, nan_val]() { return std::vector<float>{0.0f, inf_val, -inf_val, nan_val,
                                                           1.0f, -1.0f, inf_val, nan_val}; }},

        // -- extreme large positive values (all dtypes) --
        {"Iter3-FP32-extreme-large", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [f32_max]() { return GenConstantData(8, f32_max); }},

        {"Iter3-FP16-extreme-large", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [fp16_max]() { return GenConstantData(8, fp16_max); }},

        {"Iter3-BF16-extreme-large", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenConstantData(8, 3.3895e+38f); }},

        // -- extreme large negative values (all dtypes) --
        {"Iter3-FP32-extreme-neg-large", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [f32_max]() { return GenConstantData(8, -f32_max); }},

        {"Iter3-FP16-extreme-neg-large", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [fp16_max]() { return GenConstantData(8, -fp16_max); }},

        {"Iter3-BF16-extreme-neg-large", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenConstantData(8, -3.3895e+38f); }},

        // -- extreme small positive values (denormals/min normal) --
        {"Iter3-FP32-extreme-small-pos", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [f32_min_pos]() { return GenConstantData(8, f32_min_pos); }},

        {"Iter3-FP16-extreme-small-pos", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [fp16_min_pos]() { return GenConstantData(8, fp16_min_pos); }},

        {"Iter3-BF16-extreme-small-pos", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         [f32_min_pos]() { return GenConstantData(8, f32_min_pos); }},

        // -- extreme small negative values --
        {"Iter3-FP32-extreme-small-neg", {8}, DType::FLOAT32, 1.0f, 20.0f,
         [f32_min_pos]() { return GenConstantData(8, -f32_min_pos); }},

        {"Iter3-FP16-extreme-small-neg", {8}, DType::FLOAT16, 1.0f, 20.0f,
         [fp16_min_pos]() { return GenConstantData(8, -fp16_min_pos); }},

        {"Iter3-BF16-extreme-small-neg", {8}, DType::BFLOAT16, 1.0f, 20.0f,
         [f32_min_pos]() { return GenConstantData(8, -f32_min_pos); }},

        // -- all-zero inputs (all dtypes) --
        {"Iter3-FP32-all-zero-32", {32}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenConstantData(32, 0.0f); }},

        {"Iter3-FP16-all-zero-32", {32}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenConstantData(32, 0.0f); }},

        {"Iter3-BF16-all-zero-32", {32}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenConstantData(32, 0.0f); }},

        // -- all-zero with various beta/threshold --
        {"Iter3-FP32-all-zero-beta-0.5", {16}, DType::FLOAT32, 0.5f, 20.0f,
         []() { return GenConstantData(16, 0.0f); }},

        {"Iter3-FP32-all-zero-beta-5", {16}, DType::FLOAT32, 5.0f, 20.0f,
         []() { return GenConstantData(16, 0.0f); }},

        {"Iter3-FP32-all-zero-threshold-0", {16}, DType::FLOAT32, 1.0f, 0.0f,
         []() { return GenConstantData(16, 0.0f); }},

        // ================================================================
        // Group 4: Special values with extreme beta/threshold combos
        // ================================================================

        {"Iter3-FP32-inf-neg-beta", {4}, DType::FLOAT32, -1.0f, 20.0f,
         [inf_val]() { return std::vector<float>{inf_val, -inf_val, inf_val, -inf_val}; }},

        {"Iter3-FP32-nan-beta-100", {4}, DType::FLOAT32, 100.0f, 20.0f,
         [nan_val]() { return std::vector<float>{nan_val, nan_val, nan_val, nan_val}; }},

        {"Iter3-FP16-inf-threshold-0", {4}, DType::FLOAT16, 1.0f, 0.0f,
         [inf_val]() { return std::vector<float>{inf_val, -inf_val, inf_val, -inf_val}; }},

        {"Iter3-BF16-nan-neg-beta", {4}, DType::BFLOAT16, -2.0f, 20.0f,
         [nan_val]() { return std::vector<float>{nan_val, nan_val, nan_val, nan_val}; }},

        // ================================================================
        // Group 5: Boundary shape - non-aligned sizes with various dtypes
        // ================================================================

        {"Iter3-FP32-non-aligned-2d-5x3", {5, 3}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(15, -5.0f, 5.0f, 760); }},

        {"Iter3-FP16-non-aligned-2d-7x5", {7, 5}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(35, -5.0f, 5.0f, 761); }},

        {"Iter3-BF16-non-aligned-3d-3x5x7", {3, 5, 7}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(105, -5.0f, 5.0f, 762); }},

        {"Iter3-FP32-non-aligned-255", {255}, DType::FLOAT32, 2.0f, 20.0f,
         []() { return GenRandomData(255, -10.0f, 10.0f, 763); }},

        {"Iter3-FP16-non-aligned-511", {511}, DType::FLOAT16, 0.5f, 20.0f,
         []() { return GenRandomData(511, -5.0f, 5.0f, 764); }},

        {"Iter3-BF16-non-aligned-1025", {1025}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(1025, -5.0f, 5.0f, 765); }},

        // ================================================================
        // Group 6: Full dtype coverage with diverse value ranges
        // ================================================================

        // Values crossing softplus/linear boundary
        {"Iter3-FP32-boundary-crossing", {16}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return std::vector<float>{19.0f, 19.5f, 19.9f, 20.0f, 20.1f, 20.5f, 21.0f, 25.0f,
                                           -19.0f, -19.5f, -19.9f, -20.0f, -20.1f, -20.5f, -21.0f, -25.0f}; }},

        {"Iter3-FP16-boundary-crossing-beta2", {8}, DType::FLOAT16, 2.0f, 20.0f,
         []() { return std::vector<float>{9.0f, 9.5f, 9.9f, 10.0f, 10.1f, 10.5f, 11.0f, 15.0f}; }},

        {"Iter3-BF16-boundary-crossing-beta0.5", {8}, DType::BFLOAT16, 0.5f, 20.0f,
         []() { return std::vector<float>{38.0f, 39.0f, 39.9f, 40.0f, 40.1f, 41.0f, 42.0f, 50.0f}; }},

        // Dense coverage near zero
        {"Iter3-FP32-near-zero", {16}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return std::vector<float>{-0.001f, -0.0001f, -0.00001f, -1e-7f,
                                           0.0f, 1e-7f, 0.00001f, 0.0001f,
                                           0.001f, 0.01f, 0.1f, -0.01f,
                                           -0.1f, 1e-10f, -1e-10f, 0.0f}; }},

        {"Iter3-FP16-near-zero", {16}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return std::vector<float>{-0.001f, -0.0001f, -0.00001f, -1e-5f,
                                           0.0f, 1e-5f, 0.00001f, 0.0001f,
                                           0.001f, 0.01f, 0.1f, -0.01f,
                                           -0.1f, 1e-4f, -1e-4f, 0.0f}; }},

        {"Iter3-BF16-near-zero", {16}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return std::vector<float>{-0.001f, -0.01f, -0.1f, -1e-5f,
                                           0.0f, 1e-5f, 0.001f, 0.01f,
                                           0.1f, 0.5f, -0.5f, -0.001f,
                                           1e-3f, -1e-3f, 0.0f, 0.0f}; }},

        // Large element count for multi-core coverage
        {"Iter3-FP32-large-131072", {131072}, DType::FLOAT32, 1.0f, 20.0f,
         []() { return GenRandomData(131072, -10.0f, 10.0f, 770); }},

        {"Iter3-FP16-large-65536", {65536}, DType::FLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(65536, -5.0f, 5.0f, 771); }},

        {"Iter3-BF16-large-65536", {65536}, DType::BFLOAT16, 1.0f, 20.0f,
         []() { return GenRandomData(65536, -5.0f, 5.0f, 772); }},
    };
}

// ============================================================================
// Combined test cases: Iteration 1 + Iteration 2 + Iteration 3
// ============================================================================

std::vector<TestCase> GetTestCases() {
    auto cases = GetIterOneTestCases();
    auto iter2 = GetIterTwoTestCases();
    auto iter3 = GetIterThreeTestCases();
    cases.insert(cases.end(), iter2.begin(), iter2.end());
    cases.insert(cases.end(), iter3.begin(), iter3.end());
    return cases;
}

// ============================================================================
// Main function
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("SoftplusV2 operator ST test");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: Mock (CPU golden)");
#else
    LOG_PRINT("Mode: Real (NPU)");
#endif

    // Run golden self-test first
    if (!TestGoldenCorrectness()) {
        LOG_PRINT("\n[FATAL] CPU Golden self-test failed! Aborting.");
        return 1;
    }

    int passed = 0, failed = 0;

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    LOG_PRINT("\nExecuting test cases...");

    auto test_cases = GetTestCases();

    for (const auto& tc : test_cases) {
#ifdef USE_MOCK_ACLNN
        if (RunTest(tc)) passed++; else failed++;
#else
        if (RunTest(tc, stream)) passed++; else failed++;
#endif
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("Test Report");
    LOG_PRINT("========================================");
    LOG_PRINT("Total: %d", passed + failed);
    LOG_PRINT("Passed: %d", passed);
    LOG_PRINT("Failed: %d", failed);
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
}
