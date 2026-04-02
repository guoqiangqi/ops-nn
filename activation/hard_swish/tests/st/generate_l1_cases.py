#!/usr/bin/env python3
"""
Parse L1_test_cases.csv and generate test_l1_cases.cpp for hard_swish ST test.

Skips cases with >100M elements to avoid OOM.
Handles special ranges: -inf, inf, nan, constant values.
"""

import csv
import ast
import re
import sys
import os

CSV_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../../../result/hard_swish_v2/L1_test_cases.csv"
)

MAX_ELEMENTS = 100_000_000  # 100M element limit


def parse_shape(shape_str):
    """Parse shape string like '[[299, 1, 45, 2]]' -> [299, 1, 45, 2]"""
    shape_str = shape_str.strip()
    # Remove outer brackets: [[...]] -> [...]
    inner = ast.literal_eval(shape_str)
    if isinstance(inner, list) and len(inner) == 1 and isinstance(inner[0], list):
        return inner[0]
    if isinstance(inner, list) and len(inner) == 1 and isinstance(inner[0], (int, float)):
        return inner
    if isinstance(inner, list) and all(isinstance(x, (int, float)) for x in inner):
        return inner
    return inner[0] if isinstance(inner, list) else inner


def parse_range(range_str):
    """Parse range string like '[[-1, -0.01]]' or "[['inf', 'inf']]" -> (lo, hi)
    Returns tuple of (lo_str, hi_str) as C++ float literals.
    """
    range_str = range_str.strip()
    # Replace Python-style string markers
    range_str = range_str.replace("'", '"')

    # Use regex to extract the inner pair
    # Patterns: [[-1, -0.01]], [["inf", "inf"]], [['-inf', '-inf']]
    # After replace: [[-1, -0.01]], [["inf", "inf"]], [["-inf", "-inf"]]

    # Try to extract the two values
    # Match pattern: [[val1, val2]]
    m = re.search(r'\[\[\s*(.+?)\s*,\s*(.+?)\s*\]\]', range_str)
    if not m:
        return ("0.0f", "0.0f")

    lo_raw = m.group(1).strip().strip('"').strip("'")
    hi_raw = m.group(2).strip().strip('"').strip("'")

    def to_cpp_float(val):
        val = val.strip()
        if val == 'inf':
            return "std::numeric_limits<float>::infinity()"
        elif val == '-inf':
            return "-std::numeric_limits<float>::infinity()"
        elif val == 'nan':
            return "std::numeric_limits<float>::quiet_NaN()"
        else:
            try:
                f = float(val)
                if f == float('inf'):
                    return "std::numeric_limits<float>::infinity()"
                elif f == float('-inf'):
                    return "-std::numeric_limits<float>::infinity()"
                # Ensure the literal always has a decimal point for valid C++ float suffix
                s = str(val)
                if '.' not in s and 'e' not in s and 'E' not in s:
                    s = s + ".0"
                return f"{s}f"
            except ValueError:
                return "0.0f"

    return (to_cpp_float(lo_raw), to_cpp_float(hi_raw))


def parse_dtype(dtype_str):
    """Parse dtype string like "['fp16']" -> DType enum"""
    dtype_str = dtype_str.strip().lower()
    if 'fp32' in dtype_str or 'float32' in dtype_str:
        return 'DType::FP32'
    elif 'fp16' in dtype_str or 'float16' in dtype_str:
        return 'DType::FP16'
    elif 'bf16' in dtype_str or 'bfloat16' in dtype_str:
        return 'DType::BF16'
    return 'DType::FP32'


def compute_num_elements(shape):
    result = 1
    for d in shape:
        result *= d
    return result


def main():
    csv_path = CSV_PATH
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]

    cases = []
    skipped = []

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            case_name = row['case_name']
            shape = parse_shape(row['input_tensor_shape'])
            num_elem = compute_num_elements(shape)

            if num_elem > MAX_ELEMENTS:
                skipped.append((case_name, shape, num_elem))
                continue

            lo_str, hi_str = parse_range(row['input_tensor_range'])
            dtype = parse_dtype(row['input_tensor_dtype'])

            # Extract case number from name for seed
            m = re.search(r'L1-(\d+)', case_name)
            seed = int(m.group(1)) if m else len(cases)

            cases.append({
                'name': case_name,
                'shape': shape,
                'num_elem': num_elem,
                'lo': lo_str,
                'hi': hi_str,
                'dtype': dtype,
                'seed': seed,
            })

    print(f"Total cases in CSV: {len(cases) + len(skipped)}")
    print(f"Valid cases (<=100M elements): {len(cases)}")
    print(f"Skipped cases (>100M elements): {len(skipped)}")
    for name, shape, num in skipped:
        print(f"  SKIP: {name}, shape={shape}, elements={num}")

    # Generate C++ file
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_l1_cases.cpp")
    with open(output_path, 'w') as out:
        out.write(generate_cpp(cases, skipped))

    print(f"\nGenerated: {output_path}")
    print(f"  {len(cases)} test cases embedded")


def generate_cpp(cases, skipped):
    """Generate the full C++ test file."""

    # Build test case entries
    case_entries = []
    for i, c in enumerate(cases):
        shape_str = '{' + ', '.join(str(d) for d in c['shape']) + '}'
        name = c['name'].replace('"', '\\"')
        lo = c['lo']
        hi = c['hi']
        seed = c['seed']

        # Build lambda for data_generator
        entry = (
            f'        {{"{name}", {{{shape_str}}}, {c["dtype"]},\n'
            f'         [=]() {{ return GenerateRandomData({{{shape_str}}}, {lo}, {hi}, {seed}u); }},\n'
            f'         0.001, 0.001, 0.999}}'
        )
        case_entries.append(entry)

    cases_block = ',\n\n'.join(case_entries)
    num_skipped = len(skipped)

    cpp = f'''\
/**
 * @file test_l1_cases.cpp
 * @brief HardSwish L1 test cases -- auto-generated from L1_test_cases.csv
 *
 * Generated by generate_l1_cases.py
 * Total CSV cases: {len(cases) + num_skipped}
 * Embedded cases: {len(cases)} (skipped {num_skipped} with >100M elements)
 *
 * Formula: y = x * max(0, min(x + 3, 6)) / 6
 *
 * Precision: rtol=0.001, atol=0.001, pass_ratio=0.999 (from CSV)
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
#include <chrono>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_hard_swish.h"
#endif

// ============================================================================
// Macros
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\\n", ##__VA_ARGS__)

// ============================================================================
// Data type enumeration
// ============================================================================
enum class DType {{
    FP32,
    FP16,
    BF16
}};

static const char* DTypeName(DType dt) {{
    switch (dt) {{
        case DType::FP32: return "float32";
        case DType::FP16: return "float16";
        case DType::BF16: return "bfloat16";
    }}
    return "unknown";
}}

// ============================================================================
// FP16 / BF16 conversion utilities
// ============================================================================

static uint16_t FloatToFp16(float val) {{
    uint32_t f;
    std::memcpy(&f, &val, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000;
    int32_t exponent = ((f >> 23) & 0xFF) - 127;
    uint32_t mantissa = f & 0x7FFFFF;
    if (exponent == 128) {{
        if (mantissa == 0) return static_cast<uint16_t>(sign | 0x7C00);
        else return static_cast<uint16_t>(sign | 0x7C00 | (mantissa >> 13));
    }}
    if (exponent > 15) return static_cast<uint16_t>(sign | 0x7C00);
    if (exponent > -15) {{
        uint16_t h = static_cast<uint16_t>(sign | ((exponent + 15) << 10) | (mantissa >> 13));
        uint32_t remainder = mantissa & 0x1FFF;
        if (remainder > 0x1000 || (remainder == 0x1000 && (h & 1))) h++;
        return h;
    }}
    if (exponent >= -24) {{
        mantissa |= 0x800000;
        uint32_t shift = static_cast<uint32_t>(-14 - exponent);
        return static_cast<uint16_t>(sign | (mantissa >> (shift + 13)));
    }}
    return static_cast<uint16_t>(sign);
}}

static float Fp16ToFloat(uint16_t h) {{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x03FF;
    uint32_t f;
    if (exponent == 0) {{
        if (mantissa == 0) {{ f = sign; }}
        else {{
            exponent = 1;
            while (!(mantissa & 0x0400)) {{ mantissa <<= 1; exponent--; }}
            mantissa &= 0x03FF;
            f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }}
    }} else if (exponent == 31) {{
        f = sign | 0x7F800000 | (mantissa << 13);
    }} else {{
        f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }}
    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
}}

static uint16_t FloatToBf16(float val) {{
    uint32_t f;
    std::memcpy(&f, &val, sizeof(f));
    uint32_t rounding_bias = ((f >> 16) & 1) + 0x7FFF;
    if ((f & 0x7FFFFFFF) > 0x7F800000) return static_cast<uint16_t>((f >> 16) | 0x0040);
    f += rounding_bias;
    return static_cast<uint16_t>(f >> 16);
}}

static float Bf16ToFloat(uint16_t b) {{
    uint32_t f = static_cast<uint32_t>(b) << 16;
    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
}}

// ============================================================================
// Helper functions
// ============================================================================

static int64_t GetShapeSize(const std::vector<int64_t>& shape) {{
    if (shape.empty()) return 1;
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}}

// ============================================================================
// CPU Golden: HardSwish
// ============================================================================

static double HardSwishScalar(double x) {{
    if (x <= -3.0) return 0.0;
    if (x >= 3.0) return x;
    return x * (x + 3.0) / 6.0;
}}

static void ComputeGoldenFloat(const float* input, float* output, size_t size) {{
    for (size_t i = 0; i < size; ++i) {{
        double x = static_cast<double>(input[i]);
        output[i] = static_cast<float>(HardSwishScalar(x));
    }}
}}

static void ComputeGoldenWithDtype(const float* input, float* output, size_t size, DType dtype) {{
    if (dtype == DType::FP32) {{
        ComputeGoldenFloat(input, output, size);
        return;
    }}
    for (size_t i = 0; i < size; ++i) {{
        float rounded_input;
        if (dtype == DType::FP16) rounded_input = Fp16ToFloat(FloatToFp16(input[i]));
        else rounded_input = Bf16ToFloat(FloatToBf16(input[i]));
        double x = static_cast<double>(rounded_input);
        double y = HardSwishScalar(x);
        float fout = static_cast<float>(y);
        if (dtype == DType::FP16) output[i] = Fp16ToFloat(FloatToFp16(fout));
        else output[i] = Bf16ToFloat(FloatToBf16(fout));
    }}
}}

// ============================================================================
// Precision comparison
// ============================================================================

static bool CompareResults(const float* golden, const float* actual, size_t size,
                           double rtol, double atol, double pass_ratio) {{
    if (size == 0) {{ LOG_PRINT("  [PASS] empty tensor"); return true; }}
    int total = static_cast<int>(size);
    int pass_count = 0;
    int mismatch_printed = 0;
    for (size_t i = 0; i < size; ++i) {{
        double g = static_cast<double>(golden[i]);
        double a = static_cast<double>(actual[i]);
        if (std::isnan(g) && std::isnan(a)) {{ pass_count++; continue; }}
        if (std::isinf(g) && std::isinf(a) && ((g > 0) == (a > 0))) {{ pass_count++; continue; }}
        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::max(std::abs(g), std::abs(a));
        if (diff <= tolerance) {{
            pass_count++;
        }} else {{
            if (mismatch_printed < 5) {{
                LOG_PRINT("  mismatch [%zu]: expected=%.10f, actual=%.10f, diff=%.10e, tol=%.10e",
                         i, g, a, diff, tolerance);
                mismatch_printed++;
            }}
        }}
    }}
    double ratio = static_cast<double>(pass_count) / total;
    bool passed = (ratio >= pass_ratio);
    if (passed) {{
        LOG_PRINT("  [PASS] %d/%d elements within tolerance (ratio=%.6f, required=%.4f)",
                 pass_count, total, ratio, pass_ratio);
    }} else {{
        LOG_PRINT("  [FAIL] %d/%d elements within tolerance (ratio=%.6f, required=%.4f)",
                 pass_count, total, ratio, pass_ratio);
    }}
    return passed;
}}

// ============================================================================
// Data generation
// ============================================================================

static std::vector<float> GenerateRandomData(const std::vector<int64_t>& shape,
                                              float lo, float hi, unsigned seed = 42) {{
    int64_t size = GetShapeSize(shape);
    std::vector<float> data(size);
    std::mt19937 gen(seed);
    if (std::isnan(lo) || std::isnan(hi)) {{
        for (int64_t i = 0; i < size; ++i) data[i] = std::numeric_limits<float>::quiet_NaN();
    }} else if (std::isinf(lo) && lo > 0 && std::isinf(hi) && hi > 0) {{
        for (int64_t i = 0; i < size; ++i) data[i] = std::numeric_limits<float>::infinity();
    }} else if (std::isinf(lo) && lo < 0 && std::isinf(hi) && hi < 0) {{
        for (int64_t i = 0; i < size; ++i) data[i] = -std::numeric_limits<float>::infinity();
    }} else if (lo == hi) {{
        for (int64_t i = 0; i < size; ++i) data[i] = lo;
    }} else {{
        std::uniform_real_distribution<float> dist(lo, hi);
        for (int64_t i = 0; i < size; ++i) data[i] = dist(gen);
    }}
    return data;
}}

// ============================================================================
// Real-mode helpers
// ============================================================================

#ifndef USE_MOCK_ACLNN

static std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {{
    if (shape.empty()) return {{}};
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {{
        strides[i] = shape[i + 1] * strides[i + 1];
    }}
    return strides;
}}

template<typename T>
static int CreateAclTensor(const std::vector<T>& hostData,
                           const std::vector<int64_t>& shape,
                           void** deviceAddr,
                           aclDataType dataType,
                           aclTensor** tensor) {{
    size_t size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = ComputeStrides(shape);
    int64_t ndim = static_cast<int64_t>(shape.size());
    if (ndim == 0) {{
        *tensor = aclCreateTensor(nullptr, 0, dataType, nullptr, 0,
                                  aclFormat::ACL_FORMAT_ND, nullptr, 0, *deviceAddr);
    }} else {{
        *tensor = aclCreateTensor(shape.data(), ndim, dataType, strides.data(),
                                  0, aclFormat::ACL_FORMAT_ND, shape.data(), ndim, *deviceAddr);
    }}
    return ACL_SUCCESS;
}}

#endif

// ============================================================================
// Test executor
// ============================================================================

#ifdef USE_MOCK_ACLNN

static bool RunTestWithDtype(const std::vector<float>& input_float,
                             const std::vector<int64_t>& shape,
                             DType dtype,
                             double rtol, double atol, double pass_ratio) {{
    size_t size = input_float.size();
    LOG_PRINT("  [Mock] dtype=%s, size=%zu", DTypeName(dtype), size);
    std::vector<float> golden(size);
    ComputeGoldenWithDtype(input_float.data(), golden.data(), size, dtype);
    std::vector<float> output(golden.begin(), golden.end());
    return CompareResults(golden.data(), output.data(), size, rtol, atol, pass_ratio);
}}

#else

static bool RunTestWithDtype(const std::vector<float>& input_float,
                             const std::vector<int64_t>& shape,
                             DType dtype,
                             aclrtStream stream,
                             double rtol, double atol, double pass_ratio) {{
    size_t size = GetShapeSize(shape);
    LOG_PRINT("  [Real] dtype=%s, size=%zu", DTypeName(dtype), size);

    aclDataType acl_dtype;
    switch (dtype) {{
        case DType::FP32: acl_dtype = ACL_FLOAT; break;
        case DType::FP16: acl_dtype = ACL_FLOAT16; break;
        case DType::BF16: acl_dtype = ACL_BF16; break;
    }}

    void* self_dev = nullptr;
    void* out_dev = nullptr;
    aclTensor* self_tensor = nullptr;
    aclTensor* out_tensor = nullptr;
    bool result = false;

    if (dtype == DType::FP32) {{
        if (CreateAclTensor(input_float, shape, &self_dev, acl_dtype, &self_tensor) != ACL_SUCCESS) {{
            LOG_PRINT("  Failed to create self tensor");
            return false;
        }}
        std::vector<float> output_host(size, 0);
        if (CreateAclTensor(output_host, shape, &out_dev, acl_dtype, &out_tensor) != ACL_SUCCESS) {{
            LOG_PRINT("  Failed to create output tensor");
            aclDestroyTensor(self_tensor); aclrtFree(self_dev);
            return false;
        }}
    }} else {{
        std::vector<uint16_t> input_u16(size);
        for (size_t i = 0; i < size; ++i) {{
            input_u16[i] = (dtype == DType::FP16) ? FloatToFp16(input_float[i]) : FloatToBf16(input_float[i]);
        }}
        if (CreateAclTensor(input_u16, shape, &self_dev, acl_dtype, &self_tensor) != ACL_SUCCESS) {{
            LOG_PRINT("  Failed to create self tensor");
            return false;
        }}
        std::vector<uint16_t> output_host(size, 0);
        if (CreateAclTensor(output_host, shape, &out_dev, acl_dtype, &out_tensor) != ACL_SUCCESS) {{
            LOG_PRINT("  Failed to create output tensor");
            aclDestroyTensor(self_tensor); aclrtFree(self_dev);
            return false;
        }}
    }}

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnHardSwishGetWorkspaceSize(self_tensor, out_tensor,
                                                 &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {{
        LOG_PRINT("  GetWorkspaceSize failed: %d", ret);
        aclDestroyTensor(self_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(self_dev); aclrtFree(out_dev);
        return false;
    }}

    void* workspace = nullptr;
    if (workspaceSize > 0) {{
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }}

    ret = aclnnHardSwish(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {{
        LOG_PRINT("  aclnnHardSwish failed: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(self_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(self_dev); aclrtFree(out_dev);
        return false;
    }}

    aclrtSynchronizeStream(stream);

    std::vector<float> npu_output_float(size);
    if (dtype == DType::FP32) {{
        std::vector<float> npu_output(size);
        aclrtMemcpy(npu_output.data(), size * sizeof(float), out_dev, size * sizeof(float),
                     ACL_MEMCPY_DEVICE_TO_HOST);
        npu_output_float = npu_output;
    }} else {{
        std::vector<uint16_t> npu_output_u16(size);
        aclrtMemcpy(npu_output_u16.data(), size * sizeof(uint16_t), out_dev, size * sizeof(uint16_t),
                     ACL_MEMCPY_DEVICE_TO_HOST);
        for (size_t i = 0; i < size; ++i) {{
            npu_output_float[i] = (dtype == DType::FP16) ?
                Fp16ToFloat(npu_output_u16[i]) : Bf16ToFloat(npu_output_u16[i]);
        }}
    }}

    std::vector<float> golden(size);
    ComputeGoldenWithDtype(input_float.data(), golden.data(), size, dtype);
    result = CompareResults(golden.data(), npu_output_float.data(), size, rtol, atol, pass_ratio);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(self_tensor);
    aclDestroyTensor(out_tensor);
    aclrtFree(self_dev);
    aclrtFree(out_dev);
    return result;
}}

#endif

// ============================================================================
// Test case definition
// ============================================================================

struct TestCase {{
    const char* name;
    std::vector<int64_t> shape;
    DType dtype;
    std::function<std::vector<float>()> data_generator;
    double rtol;
    double atol;
    double pass_ratio;
}};

// ============================================================================
// L1 test cases from CSV ({len(cases)} cases, {num_skipped} skipped)
// ============================================================================

static std::vector<TestCase> GetL1TestCases() {{
    return {{
{cases_block}
    }};
}}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {{
    LOG_PRINT("\\n========================================");
    LOG_PRINT("HardSwish L1 Test ({len(cases)} cases from CSV)");
    LOG_PRINT("Skipped: {num_skipped} cases with >100M elements");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: Mock (CPU golden)");
#else
    LOG_PRINT("Mode: Real (NPU)");
#endif

    auto all_cases = GetL1TestCases();
    LOG_PRINT("Total L1 test cases: %zu", all_cases.size());

    int passed = 0, failed = 0, skipped = 0;
    int fp32_pass = 0, fp32_fail = 0;
    int fp16_pass = 0, fp16_fail = 0;
    int bf16_pass = 0, bf16_fail = 0;

    // Optional: filter by case index range from command line
    int start_idx = 0;
    int end_idx = static_cast<int>(all_cases.size());
    if (argc >= 2) start_idx = std::atoi(argv[1]);
    if (argc >= 3) end_idx = std::min(std::atoi(argv[2]), end_idx);
    if (start_idx < 0) start_idx = 0;
    if (start_idx >= end_idx) {{
        LOG_PRINT("No cases to run (start=%d, end=%d)", start_idx, end_idx);
        return 0;
    }}
    LOG_PRINT("Running cases [%d, %d) of %zu", start_idx, end_idx, all_cases.size());

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    auto wall_start = std::chrono::steady_clock::now();

    for (int idx = start_idx; idx < end_idx; ++idx) {{
        const auto& tc = all_cases[idx];
        LOG_PRINT("\\n--- Case %d/%d: %s ---", idx + 1, end_idx, tc.name);

        std::string shape_str = "[";
        for (size_t s = 0; s < tc.shape.size(); ++s) {{
            if (s > 0) shape_str += ", ";
            shape_str += std::to_string(tc.shape[s]);
        }}
        shape_str += "]";
        int64_t num_elem = GetShapeSize(tc.shape);
        LOG_PRINT("  Shape: %s, elements: %ld, dtype: %s",
                  shape_str.c_str(), num_elem, DTypeName(tc.dtype));

        auto input_data = tc.data_generator();
        bool ok;

#ifdef USE_MOCK_ACLNN
        ok = RunTestWithDtype(input_data, tc.shape, tc.dtype, tc.rtol, tc.atol, tc.pass_ratio);
#else
        ok = RunTestWithDtype(input_data, tc.shape, tc.dtype, stream, tc.rtol, tc.atol, tc.pass_ratio);
#endif

        if (ok) {{
            passed++;
            switch (tc.dtype) {{
                case DType::FP32: fp32_pass++; break;
                case DType::FP16: fp16_pass++; break;
                case DType::BF16: bf16_pass++; break;
            }}
        }} else {{
            failed++;
            switch (tc.dtype) {{
                case DType::FP32: fp32_fail++; break;
                case DType::FP16: fp16_fail++; break;
                case DType::BF16: bf16_fail++; break;
            }}
        }}
    }}

    auto wall_end = std::chrono::steady_clock::now();
    double wall_seconds = std::chrono::duration<double>(wall_end - wall_start).count();

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\\n========================================");
    LOG_PRINT("L1 Test Report");
    LOG_PRINT("========================================");
    LOG_PRINT("Total:   %d", passed + failed);
    LOG_PRINT("Passed:  %d", passed);
    LOG_PRINT("Failed:  %d", failed);
    LOG_PRINT("Skipped: {num_skipped} (>100M elements, excluded at generation time)");
    LOG_PRINT("Wall time: %.1f seconds", wall_seconds);
    LOG_PRINT("----------------------------------------");
    LOG_PRINT("fp32:  %d passed, %d failed", fp32_pass, fp32_fail);
    LOG_PRINT("fp16:  %d passed, %d failed", fp16_pass, fp16_fail);
    LOG_PRINT("bf16:  %d passed, %d failed", bf16_pass, bf16_fail);
    LOG_PRINT("========================================\\n");

    return failed == 0 ? 0 : 1;
}}
'''
    return cpp


if __name__ == '__main__':
    main()
