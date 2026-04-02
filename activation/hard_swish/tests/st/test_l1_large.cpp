/**
 * @file test_l1_large.cpp
 * @brief HardSwish L1 ultra-large shape test cases
 *
 * 4 test cases with element counts from 337M to 1.77B.
 * Uses streaming (chunked) data generation + partial golden comparison
 * (first 1M elements) to avoid host OOM.
 *
 * Formula: y = x * max(0, min(x + 3, 6)) / 6
 *
 * Precision: rtol=0.001, atol=0.001, pass_ratio=0.999
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdint>
#include <random>
#include <algorithm>
#include <cstring>
#include <string>
#include <chrono>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_hard_swish.h"
#endif

// ============================================================================
// Macros
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// Maximum elements to verify for golden comparison
static const size_t MAX_VERIFY_ELEMENTS = 1000000;

// Chunk size for streaming data generation and device upload (elements)
static const size_t CHUNK_ELEMENTS = 4 * 1024 * 1024;  // 4M elements per chunk

// ============================================================================
// Data type enumeration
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

static size_t DTypeSize(DType dt) {
    switch (dt) {
        case DType::FP32: return 4;
        case DType::FP16: return 2;
        case DType::BF16: return 2;
    }
    return 4;
}

// ============================================================================
// FP16 / BF16 conversion utilities
// ============================================================================

static uint16_t FloatToFp16(float val) {
    uint32_t f;
    std::memcpy(&f, &val, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000;
    int32_t exponent = ((f >> 23) & 0xFF) - 127;
    uint32_t mantissa = f & 0x7FFFFF;
    if (exponent == 128) {
        if (mantissa == 0) return static_cast<uint16_t>(sign | 0x7C00);
        else return static_cast<uint16_t>(sign | 0x7C00 | (mantissa >> 13));
    }
    if (exponent > 15) return static_cast<uint16_t>(sign | 0x7C00);
    if (exponent > -15) {
        uint16_t h = static_cast<uint16_t>(sign | ((exponent + 15) << 10) | (mantissa >> 13));
        uint32_t remainder = mantissa & 0x1FFF;
        if (remainder > 0x1000 || (remainder == 0x1000 && (h & 1))) h++;
        return h;
    }
    if (exponent >= -24) {
        mantissa |= 0x800000;
        uint32_t shift = static_cast<uint32_t>(-14 - exponent);
        return static_cast<uint16_t>(sign | (mantissa >> (shift + 13)));
    }
    return static_cast<uint16_t>(sign);
}

static float Fp16ToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x03FF;
    uint32_t f;
    if (exponent == 0) {
        if (mantissa == 0) { f = sign; }
        else {
            exponent = 1;
            while (!(mantissa & 0x0400)) { mantissa <<= 1; exponent--; }
            mantissa &= 0x03FF;
            f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        f = sign | 0x7F800000 | (mantissa << 13);
    } else {
        f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
}

static uint16_t FloatToBf16(float val) {
    uint32_t f;
    std::memcpy(&f, &val, sizeof(f));
    uint32_t rounding_bias = ((f >> 16) & 1) + 0x7FFF;
    if ((f & 0x7FFFFFFF) > 0x7F800000) return static_cast<uint16_t>((f >> 16) | 0x0040);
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
    if (shape.empty()) return 1;
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden: HardSwish
// ============================================================================

static double HardSwishScalar(double x) {
    if (x <= -3.0) return 0.0;
    if (x >= 3.0) return x;
    return x * (x + 3.0) / 6.0;
}

static void ComputeGoldenWithDtype(const float* input, float* output, size_t size, DType dtype) {
    for (size_t i = 0; i < size; ++i) {
        float rounded_input = input[i];
        if (dtype == DType::FP16) {
            rounded_input = Fp16ToFloat(FloatToFp16(input[i]));
        } else if (dtype == DType::BF16) {
            rounded_input = Bf16ToFloat(FloatToBf16(input[i]));
        }

        double x = static_cast<double>(rounded_input);
        double y = HardSwishScalar(x);
        float fout = static_cast<float>(y);

        if (dtype == DType::FP16) {
            output[i] = Fp16ToFloat(FloatToFp16(fout));
        } else if (dtype == DType::BF16) {
            output[i] = Bf16ToFloat(FloatToBf16(fout));
        } else {
            output[i] = fout;
        }
    }
}

// ============================================================================
// Precision comparison (partial -- only first N elements)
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
        LOG_PRINT("  [PASS] %d/%d elements within tolerance (ratio=%.6f, required=%.4f)",
                 pass_count, total, ratio, pass_ratio);
    } else {
        LOG_PRINT("  [FAIL] %d/%d elements within tolerance (ratio=%.6f, required=%.4f)",
                 pass_count, total, ratio, pass_ratio);
    }
    return passed;
}

// ============================================================================
// Test case definition
// ============================================================================

struct LargeTestCase {
    const char* name;
    std::vector<int64_t> shape;
    DType dtype;
    float range_lo;
    float range_hi;
    unsigned seed;
    double rtol;
    double atol;
    double pass_ratio;
};

// ============================================================================
// Real-mode helpers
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

/**
 * Streaming test runner for ultra-large shapes.
 *
 * Strategy:
 * 1. Allocate device memory for input and output (device memory only, no full host copy)
 * 2. Generate random data in chunks and upload to device in chunks
 * 3. Run the operator on device
 * 4. Download only the first MAX_VERIFY_ELEMENTS from output
 * 5. Regenerate the same random data for the first MAX_VERIFY_ELEMENTS, compute golden, compare
 */
static bool RunLargeTestCase(const LargeTestCase& tc, aclrtStream stream) {
    int64_t total_elements = GetShapeSize(tc.shape);
    size_t elem_size = DTypeSize(tc.dtype);
    size_t total_bytes = static_cast<size_t>(total_elements) * elem_size;
    size_t verify_count = std::min(static_cast<size_t>(total_elements), MAX_VERIFY_ELEMENTS);

    LOG_PRINT("  Total elements: %ld (%.2f GB device per tensor)",
              total_elements, static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0));
    LOG_PRINT("  Verifying first %zu elements for golden comparison", verify_count);

    aclDataType acl_dtype;
    switch (tc.dtype) {
        case DType::FP32: acl_dtype = ACL_FLOAT; break;
        case DType::FP16: acl_dtype = ACL_FLOAT16; break;
        case DType::BF16: acl_dtype = ACL_BF16; break;
    }

    // Step 1: Allocate device memory
    void* self_dev = nullptr;
    void* out_dev = nullptr;

    auto ret = aclrtMalloc(&self_dev, total_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [SKIP] Failed to allocate device memory for input (%zu bytes): error %d",
                  total_bytes, ret);
        return false;
    }

    ret = aclrtMalloc(&out_dev, total_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [SKIP] Failed to allocate device memory for output (%zu bytes): error %d",
                  total_bytes, ret);
        aclrtFree(self_dev);
        return false;
    }

    // Step 2: Generate random data in chunks and upload to device
    LOG_PRINT("  Uploading input data to device in chunks...");
    {
        std::mt19937 gen(tc.seed);
        std::uniform_real_distribution<float> dist(tc.range_lo, tc.range_hi);
        bool constant_val = (tc.range_lo == tc.range_hi);

        size_t offset_bytes = 0;
        int64_t remaining = total_elements;

        // Host chunk buffer -- sized to CHUNK_ELEMENTS
        // For fp32: 4M * 4 = 16MB; for fp16/bf16: 4M * 2 = 8MB
        while (remaining > 0) {
            size_t chunk_elems = std::min(static_cast<size_t>(remaining), CHUNK_ELEMENTS);
            size_t chunk_bytes = chunk_elems * elem_size;

            if (tc.dtype == DType::FP32) {
                std::vector<float> chunk(chunk_elems);
                if (constant_val) {
                    std::fill(chunk.begin(), chunk.end(), tc.range_lo);
                } else {
                    for (size_t i = 0; i < chunk_elems; ++i) chunk[i] = dist(gen);
                }
                ret = aclrtMemcpy(
                    static_cast<char*>(self_dev) + offset_bytes,
                    chunk_bytes, chunk.data(), chunk_bytes,
                    ACL_MEMCPY_HOST_TO_DEVICE);
            } else {
                // FP16 or BF16: generate float, convert, upload
                std::vector<uint16_t> chunk_u16(chunk_elems);
                if (constant_val) {
                    uint16_t cv = (tc.dtype == DType::FP16)
                        ? FloatToFp16(tc.range_lo) : FloatToBf16(tc.range_lo);
                    std::fill(chunk_u16.begin(), chunk_u16.end(), cv);
                } else {
                    for (size_t i = 0; i < chunk_elems; ++i) {
                        float v = dist(gen);
                        chunk_u16[i] = (tc.dtype == DType::FP16)
                            ? FloatToFp16(v) : FloatToBf16(v);
                    }
                }
                ret = aclrtMemcpy(
                    static_cast<char*>(self_dev) + offset_bytes,
                    chunk_bytes, chunk_u16.data(), chunk_bytes,
                    ACL_MEMCPY_HOST_TO_DEVICE);
            }

            if (ret != ACL_SUCCESS) {
                LOG_PRINT("  [SKIP] Failed to upload chunk at offset %zu: error %d",
                          offset_bytes, ret);
                aclrtFree(self_dev);
                aclrtFree(out_dev);
                return false;
            }

            offset_bytes += chunk_bytes;
            remaining -= static_cast<int64_t>(chunk_elems);
        }
    }
    LOG_PRINT("  Upload complete.");

    // Step 3: Create ACL tensors (using pre-allocated device memory)
    auto strides = ComputeStrides(tc.shape);
    int64_t ndim = static_cast<int64_t>(tc.shape.size());

    aclTensor* self_tensor = aclCreateTensor(
        tc.shape.data(), ndim, acl_dtype, strides.data(),
        0, aclFormat::ACL_FORMAT_ND, tc.shape.data(), ndim, self_dev);

    aclTensor* out_tensor = aclCreateTensor(
        tc.shape.data(), ndim, acl_dtype, strides.data(),
        0, aclFormat::ACL_FORMAT_ND, tc.shape.data(), ndim, out_dev);

    if (!self_tensor || !out_tensor) {
        LOG_PRINT("  [SKIP] Failed to create ACL tensors");
        if (self_tensor) aclDestroyTensor(self_tensor);
        if (out_tensor) aclDestroyTensor(out_tensor);
        aclrtFree(self_dev);
        aclrtFree(out_dev);
        return false;
    }

    // Step 4: Get workspace and execute operator
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnHardSwishGetWorkspaceSize(self_tensor, out_tensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [SKIP] GetWorkspaceSize failed: %d", ret);
        aclDestroyTensor(self_tensor);
        aclDestroyTensor(out_tensor);
        aclrtFree(self_dev);
        aclrtFree(out_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  [SKIP] Failed to allocate workspace (%lu bytes): %d",
                      workspaceSize, ret);
            aclDestroyTensor(self_tensor);
            aclDestroyTensor(out_tensor);
            aclrtFree(self_dev);
            aclrtFree(out_dev);
            return false;
        }
    }

    LOG_PRINT("  Executing aclnnHardSwish on NPU...");
    auto exec_start = std::chrono::steady_clock::now();

    ret = aclnnHardSwish(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [SKIP] aclnnHardSwish failed: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(self_tensor);
        aclDestroyTensor(out_tensor);
        aclrtFree(self_dev);
        aclrtFree(out_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    auto exec_end = std::chrono::steady_clock::now();
    double exec_seconds = std::chrono::duration<double>(exec_end - exec_start).count();
    LOG_PRINT("  NPU execution time: %.3f seconds", exec_seconds);

    // Step 5: Download first verify_count elements from output for comparison
    size_t verify_bytes = verify_count * elem_size;
    std::vector<float> npu_output_float(verify_count);

    if (tc.dtype == DType::FP32) {
        std::vector<float> npu_out(verify_count);
        ret = aclrtMemcpy(npu_out.data(), verify_bytes, out_dev, verify_bytes,
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  [SKIP] Failed to download output: %d", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyTensor(self_tensor);
            aclDestroyTensor(out_tensor);
            aclrtFree(self_dev);
            aclrtFree(out_dev);
            return false;
        }
        npu_output_float = npu_out;
    } else {
        std::vector<uint16_t> npu_out_u16(verify_count);
        ret = aclrtMemcpy(npu_out_u16.data(), verify_bytes, out_dev, verify_bytes,
                          ACL_MEMCPY_DEVICE_TO_HOST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  [SKIP] Failed to download output: %d", ret);
            if (workspace) aclrtFree(workspace);
            aclDestroyTensor(self_tensor);
            aclDestroyTensor(out_tensor);
            aclrtFree(self_dev);
            aclrtFree(out_dev);
            return false;
        }
        for (size_t i = 0; i < verify_count; ++i) {
            npu_output_float[i] = (tc.dtype == DType::FP16)
                ? Fp16ToFloat(npu_out_u16[i]) : Bf16ToFloat(npu_out_u16[i]);
        }
    }

    // Step 6: Regenerate the first verify_count elements and compute golden
    LOG_PRINT("  Computing golden for first %zu elements...", verify_count);
    std::vector<float> input_float(verify_count);
    {
        std::mt19937 gen(tc.seed);
        std::uniform_real_distribution<float> dist(tc.range_lo, tc.range_hi);
        bool constant_val = (tc.range_lo == tc.range_hi);
        if (constant_val) {
            std::fill(input_float.begin(), input_float.end(), tc.range_lo);
        } else {
            for (size_t i = 0; i < verify_count; ++i) {
                input_float[i] = dist(gen);
            }
        }
    }

    std::vector<float> golden(verify_count);
    ComputeGoldenWithDtype(input_float.data(), golden.data(), verify_count, tc.dtype);

    // Step 7: Compare
    bool result = CompareResults(golden.data(), npu_output_float.data(), verify_count,
                                  tc.rtol, tc.atol, tc.pass_ratio);

    // Cleanup
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(self_tensor);
    aclDestroyTensor(out_tensor);
    aclrtFree(self_dev);
    aclrtFree(out_dev);

    return result;
}

#else  // USE_MOCK_ACLNN

/**
 * Mock mode: just generate first verify_count elements, compute golden, compare with itself.
 */
static bool RunLargeTestCase(const LargeTestCase& tc) {
    int64_t total_elements = GetShapeSize(tc.shape);
    size_t verify_count = std::min(static_cast<size_t>(total_elements), MAX_VERIFY_ELEMENTS);

    LOG_PRINT("  [Mock] Total elements: %ld, verifying first %zu", total_elements, verify_count);

    std::vector<float> input_float(verify_count);
    {
        std::mt19937 gen(tc.seed);
        std::uniform_real_distribution<float> dist(tc.range_lo, tc.range_hi);
        bool constant_val = (tc.range_lo == tc.range_hi);
        if (constant_val) {
            std::fill(input_float.begin(), input_float.end(), tc.range_lo);
        } else {
            for (size_t i = 0; i < verify_count; ++i) {
                input_float[i] = dist(gen);
            }
        }
    }

    std::vector<float> golden(verify_count);
    ComputeGoldenWithDtype(input_float.data(), golden.data(), verify_count, tc.dtype);

    // Mock: output == golden
    return CompareResults(golden.data(), golden.data(), verify_count,
                          tc.rtol, tc.atol, tc.pass_ratio);
}

#endif

// ============================================================================
// 4 Ultra-large test cases
// ============================================================================

static std::vector<LargeTestCase> GetLargeTestCases() {
    return {
        // L1-004: 1D 337M elements, fp16, range [-1000, -10]
        // Memory: ~644MB input + ~644MB output on device
        {"L1-004: shape=[337912700] fp16 [-1000,-10]",
         {337912700}, DType::FP16,
         -1000.0f, -10.0f, 4u,
         0.001, 0.001, 0.999},

        // L1-011: 1D 451M elements, bf16, range [2, 10]
        // Memory: ~860MB input + ~860MB output on device
        {"L1-011: shape=[451753375] bf16 [2,10]",
         {451753375}, DType::BF16,
         2.0f, 10.0f, 11u,
         0.001, 0.001, 0.999},

        // L1-007: 8D 630M elements, fp16, range [-0.01, 0.01]
        // Memory: ~1.2GB input + ~1.2GB output on device
        {"L1-007: shape=[15391,5853,1,1,1,1,1,7] fp16 [-0.01,0.01]",
         {15391, 5853, 1, 1, 1, 1, 1, 7}, DType::FP16,
         -0.01f, 0.01f, 7u,
         0.001, 0.001, 0.999},

        // L1-015: 1D 1.77B elements, fp32, range [-4, -2]
        // Memory: ~6.6GB input + ~6.6GB output on device
        {"L1-015: shape=[1768208161] fp32 [-4,-2]",
         {1768208161}, DType::FP32,
         -4.0f, -2.0f, 15u,
         0.001, 0.001, 0.999},
    };
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("HardSwish L1 Ultra-Large Shape Tests");
    LOG_PRINT("========================================");
    LOG_PRINT("4 test cases, partial golden comparison (first %zu elements)", MAX_VERIFY_ELEMENTS);
    LOG_PRINT("Precision: rtol=0.001, atol=0.001, pass_ratio=0.999");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: Mock (CPU golden)");
#else
    LOG_PRINT("Mode: Real (NPU)");
#endif

    auto all_cases = GetLargeTestCases();
    LOG_PRINT("Total test cases: %zu\n", all_cases.size());

    // Optional: run a single case by index from command line
    int run_only = -1;
    if (argc >= 2) {
        run_only = std::atoi(argv[1]);
        if (run_only < 0 || run_only >= static_cast<int>(all_cases.size())) {
            LOG_PRINT("Invalid case index: %d (valid: 0-%zu)", run_only, all_cases.size() - 1);
            return 1;
        }
        LOG_PRINT("Running only case %d: %s\n", run_only, all_cases[run_only].name);
    }

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    int passed = 0, failed = 0, skipped = 0;
    auto wall_start = std::chrono::steady_clock::now();

    for (int idx = 0; idx < static_cast<int>(all_cases.size()); ++idx) {
        if (run_only >= 0 && idx != run_only) continue;

        const auto& tc = all_cases[idx];
        LOG_PRINT("========================================");
        LOG_PRINT("Case %d/%zu: %s", idx + 1, all_cases.size(), tc.name);
        LOG_PRINT("========================================");

        std::string shape_str = "[";
        for (size_t s = 0; s < tc.shape.size(); ++s) {
            if (s > 0) shape_str += ", ";
            shape_str += std::to_string(tc.shape[s]);
        }
        shape_str += "]";
        int64_t num_elem = GetShapeSize(tc.shape);
        LOG_PRINT("  Shape: %s", shape_str.c_str());
        LOG_PRINT("  Elements: %ld (%.2f M)", num_elem, num_elem / 1e6);
        LOG_PRINT("  DType: %s, Range: [%.4f, %.4f]", DTypeName(tc.dtype), tc.range_lo, tc.range_hi);

        auto case_start = std::chrono::steady_clock::now();
        bool ok = false;

#ifdef USE_MOCK_ACLNN
        ok = RunLargeTestCase(tc);
#else
        ok = RunLargeTestCase(tc, stream);
#endif

        auto case_end = std::chrono::steady_clock::now();
        double case_seconds = std::chrono::duration<double>(case_end - case_start).count();

        if (ok) {
            LOG_PRINT("  >> RESULT: PASS (%.1f seconds)", case_seconds);
            passed++;
        } else {
            // Check if it was a SKIP (OOM or API failure) vs a precision FAIL
            // The RunLargeTestCase function prints [SKIP] for OOM/API errors
            // and [FAIL] for precision failures
            LOG_PRINT("  >> RESULT: FAIL/SKIP (%.1f seconds)", case_seconds);
            failed++;
        }
        LOG_PRINT("");
    }

    auto wall_end = std::chrono::steady_clock::now();
    double wall_seconds = std::chrono::duration<double>(wall_end - wall_start).count();

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("========================================");
    LOG_PRINT("L1 Ultra-Large Test Report");
    LOG_PRINT("========================================");
    LOG_PRINT("Total:   %d", passed + failed);
    LOG_PRINT("Passed:  %d", passed);
    LOG_PRINT("Failed:  %d", failed);
    LOG_PRINT("Wall time: %.1f seconds", wall_seconds);
    LOG_PRINT("========================================\n");

    return (failed == 0) ? 0 : 1;
}
