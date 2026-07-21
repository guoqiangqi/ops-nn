/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 *
 * CSV-driven full-set ST runner for NormalizeBBox (Real / NPU only).
 * ----------------------------------------------------------------------------
 * Purpose: execute EVERY authoritative black-box case from
 *   tests/st/testcases/aclnnNormalizeBBox_l{0,1,2}_test_cases.csv
 * on the real NPU, keyed by the exact CSV case_id, so that per-case real
 * execution evidence exists for the full designed set (cp2 target/CSV/manifest/
 * passed reconciliation). The compute/golden/compare logic is identical to the
 * proven representative runner (test_aclnn_normalize_bbox.cpp); only the case
 * source differs (compile-time tables generated from the CSVs by gen_csv_cases.py).
 *
 * Route: st_real. Each compute case runs aclnnNormalizeBBoxGetWorkspaceSize +
 * aclnnNormalizeBBox on the NPU and compares against an fp64 CPU golden
 * (spec.yaml numerical_tolerance.per_dtype). Each L2 error case asserts
 * aclnnNormalizeBBoxGetWorkspaceSize returns ACLNN_ERR_PARAM_INVALID (161002).
 *
 * Per-case machine-parsable line: "[CASE] <case_id> <level> st_real <PASS|FAIL>".
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <string>

#include "acl/acl.h"
#include "aclnn_normalize_bbox.h"
#include "csv_cases_generated.h"

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

static constexpr int EXPECT_PARAM_INVALID = 161002;

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ---- fp16 (IEEE 754 half) helpers (copied verbatim from the proven runner) ----
struct Fp16 { uint16_t bits; Fp16() : bits(0) {} };

static uint16_t FloatToHalfBits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        int32_t shift = 14 - exp;
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) half_mant += 1;
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant += 1;
        if (half_mant == 0x400u) { half_mant = 0; exp += 1; }
        if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

static float HalfBitsToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) { out = sign; }
        else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp -= 1; }
            mant &= 0x3FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline double ToDouble(float v)  { return static_cast<double>(v); }
static inline double ToDouble(Fp16 v)   { return static_cast<double>(HalfBitsToFloat(v.bits)); }
static inline void   FromDouble(double d, float& out) { out = static_cast<float>(d); }
static inline void   FromDouble(double d, Fp16& out)  { out.bits = FloatToHalfBits(static_cast<float>(d)); }

// ---- CPU golden: y = boxes / [h,w,h,w] per batch (fp64, then cast) ----
template<typename T>
void ComputeGolden(const T* boxes, const int32_t* shape_hw,
                   const std::vector<int64_t>& boxes_shape, bool reversed_box, T* out) {
    int64_t B = boxes_shape[0];
    if (B == 0) return;
    int64_t d1 = boxes_shape[1];
    int64_t d2 = boxes_shape[2];
    int64_t per_batch = d1 * d2;
    for (int64_t b = 0; b < B; ++b) {
        double h = static_cast<double>(shape_hw[b * 3 + 0]);
        double w = static_cast<double>(shape_hw[b * 3 + 1]);
        const T* pb = boxes + b * per_batch;
        T* po = out + b * per_batch;
        if (!reversed_box) {
            int64_t num = d1;
            for (int64_t n = 0; n < num; ++n)
                for (int64_t c = 0; c < d2; ++c) {
                    double div = ((c & 1) == 0) ? h : w;
                    FromDouble(ToDouble(pb[n * d2 + c]) / div, po[n * d2 + c]);
                }
        } else {
            int64_t rows = d1;
            int64_t num = d2;
            for (int64_t r = 0; r < rows; ++r) {
                double div = ((r & 1) == 0) ? h : w;
                for (int64_t n = 0; n < num; ++n)
                    FromDouble(ToDouble(pb[r * num + n]) / div, po[r * num + n]);
            }
        }
    }
}

// ---- precision comparison (spec numerical_tolerance, MERE/MARE + special values) ----
template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size, double threshold) {
    if (size == 0) return true;
    if (golden == nullptr || actual == nullptr) return false;
    double mere = 0.0, mare = 0.0;
    size_t special_mismatch = 0, finite_cnt = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = ToDouble(golden[i]);
        double a = ToDouble(actual[i]);
        bool g_nan = std::isnan(g), a_nan = std::isnan(a);
        bool g_inf = std::isinf(g), a_inf = std::isinf(a);
        if (g_nan || a_nan) { if (!(g_nan && a_nan)) special_mismatch++; continue; }
        if (g_inf || a_inf) {
            if (!(g_inf && a_inf && (std::signbit(g) == std::signbit(a)))) special_mismatch++;
            continue;
        }
        double rel_err = std::abs(a - g) / (std::abs(g) + 1e-7);
        mere += rel_err;
        if (rel_err > mare) mare = rel_err;
        finite_cnt++;
    }
    if (finite_cnt > 0) mere /= static_cast<double>(finite_cnt);
    double mare_threshold = 10.0 * threshold;
    return (special_mismatch == 0) && (mere < threshold) && (mare < mare_threshold);
}

// ---- deterministic data generation (identical policy to the proven runner) ----
template<typename T>
std::vector<T> GenBoxes(int64_t n, double lo, double hi) {
    std::vector<T> v(static_cast<size_t>(n < 0 ? 0 : n));
    bool is_nan = std::isnan(lo) || std::isnan(hi);
    bool is_inf = std::isinf(lo) || std::isinf(hi);
    for (int64_t i = 0; i < n; ++i) {
        double val;
        if (is_nan) val = std::numeric_limits<double>::quiet_NaN();
        else if (is_inf) val = (lo < 0) ? -std::numeric_limits<double>::infinity()
                                        :  std::numeric_limits<double>::infinity();
        else if (hi <= lo) val = lo;
        else { double t = static_cast<double>(i % 5) / 4.0; val = lo + t * (hi - lo); }
        FromDouble(val, v[static_cast<size_t>(i)]);
    }
    return v;
}

std::vector<int32_t> GenShapeHw(int64_t B, double lo, double hi) {
    std::vector<int32_t> v(static_cast<size_t>(B < 0 ? 0 : B) * 3, 0);
    for (int64_t b = 0; b < B; ++b) {
        int32_t h, w;
        if (hi <= lo) { h = static_cast<int32_t>(lo); w = static_cast<int32_t>(lo); }
        else {
            int64_t span = static_cast<int64_t>(hi) - static_cast<int64_t>(lo) + 1;
            h = static_cast<int32_t>(static_cast<int64_t>(lo) + (b % span));
            w = static_cast<int32_t>(static_cast<int64_t>(lo) + ((b + 1) % span));
        }
        v[b * 3 + 0] = h; v[b * 3 + 1] = w; v[b * 3 + 2] = 0;
    }
    return v;
}

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    return strides;
}

template<typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    int64_t elem = GetShapeSize(shape);
    size_t size = static_cast<size_t>(elem < 0 ? 0 : elem) * sizeof(T);
    size_t alloc = size == 0 ? sizeof(T) : size;
    auto ret = aclrtMalloc(deviceAddr, alloc, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    if (size > 0) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
        if (ret != ACL_SUCCESS) { aclrtFree(*deviceAddr); return ret; }
    }
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

int CreateRawTensor(const std::vector<int64_t>& shape, size_t elemSize, aclDataType dataType,
                    void** deviceAddr, aclTensor** tensor) {
    int64_t elem = GetShapeSize(shape);
    size_t size = static_cast<size_t>(elem < 0 ? 0 : elem) * elemSize;
    size_t alloc = size == 0 ? elemSize : size;
    auto ret = aclrtMalloc(deviceAddr, alloc, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

// ---- compute-case executor (Real / NPU) ----
template<typename T>
bool RunCompute(const CsvComputeCase& tc, aclDataType boxes_dtype, aclrtStream stream) {
    std::vector<int64_t> boxes_shape = {tc.B, tc.d1, tc.d2};
    std::vector<int64_t> hw_shape = {tc.B, 3};
    int64_t total = GetShapeSize(boxes_shape);
    std::vector<T> boxes = GenBoxes<T>(total, tc.box_lo, tc.box_hi);
    std::vector<int32_t> hw = GenShapeHw(tc.B, tc.hw_lo, tc.hw_hi);
    std::vector<T> golden(static_cast<size_t>(total < 0 ? 0 : total));
    ComputeGolden(boxes.data(), hw.data(), boxes_shape, tc.reversed_box, golden.data());

    void *boxes_dev = nullptr, *hw_dev = nullptr, *y_dev = nullptr;
    aclTensor *boxes_t = nullptr, *hw_t = nullptr, *y_t = nullptr;
    std::vector<T> y_host(static_cast<size_t>(total < 0 ? 0 : total), T{});
    void* workspace = nullptr;
    bool ok = false;
    auto cleanup = [&]() {
        if (workspace) aclrtFree(workspace);
        if (boxes_t) aclDestroyTensor(boxes_t);
        if (hw_t) aclDestroyTensor(hw_t);
        if (y_t) aclDestroyTensor(y_t);
        if (boxes_dev) aclrtFree(boxes_dev);
        if (hw_dev) aclrtFree(hw_dev);
        if (y_dev) aclrtFree(y_dev);
    };
    if (CreateAclTensor(boxes, boxes_shape, &boxes_dev, boxes_dtype, &boxes_t) != ACL_SUCCESS ||
        CreateAclTensor(hw, hw_shape, &hw_dev, ACL_INT32, &hw_t) != ACL_SUCCESS ||
        CreateAclTensor(y_host, boxes_shape, &y_dev, boxes_dtype, &y_t) != ACL_SUCCESS) {
        cleanup();
        return false;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnNormalizeBBoxGetWorkspaceSize(boxes_t, hw_t, tc.reversed_box, y_t,
                                                  &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) { LOG_PRINT("  GetWorkspaceSize ret=%d", ret); cleanup(); return false; }
    if (workspaceSize > 0 &&
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        cleanup(); return false;
    }
    ret = aclnnNormalizeBBox(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) { LOG_PRINT("  aclnnNormalizeBBox ret=%d", ret); cleanup(); return false; }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) { cleanup(); return false; }
    size_t bytes = static_cast<size_t>(total < 0 ? 0 : total) * sizeof(T);
    if (bytes > 0 &&
        aclrtMemcpy(y_host.data(), bytes, y_dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        cleanup(); return false;
    }
    ok = CompareResults(golden.data(), y_host.data(), static_cast<size_t>(total < 0 ? 0 : total), tc.threshold);
    cleanup();
    return ok;
}

// ---- L2 error-case executor: assert GetWorkspaceSize rejects with 161002 ----
bool RunError(const CsvErrorCase& tc, aclrtStream /*stream*/) {
    std::vector<int64_t> boxes_shape(tc.boxes_dims, tc.boxes_dims + tc.boxes_rank);
    std::vector<int64_t> hw_shape(tc.hw_dims, tc.hw_dims + tc.hw_rank);
    void *boxes_dev = nullptr, *hw_dev = nullptr, *y_dev = nullptr;
    aclTensor *boxes_t = nullptr, *hw_t = nullptr, *y_t = nullptr;
    bool ok = false;
    auto cleanup = [&]() {
        if (boxes_t) aclDestroyTensor(boxes_t);
        if (hw_t) aclDestroyTensor(hw_t);
        if (y_t) aclDestroyTensor(y_t);
        if (boxes_dev) aclrtFree(boxes_dev);
        if (hw_dev) aclrtFree(hw_dev);
        if (y_dev) aclrtFree(y_dev);
    };
    if (CreateRawTensor(boxes_shape, tc.boxes_elem, static_cast<aclDataType>(tc.boxes_acl_dt),
                        &boxes_dev, &boxes_t) != ACL_SUCCESS ||
        CreateRawTensor(hw_shape, tc.hw_elem, static_cast<aclDataType>(tc.hw_acl_dt),
                        &hw_dev, &hw_t) != ACL_SUCCESS ||
        CreateRawTensor(boxes_shape, tc.boxes_elem, static_cast<aclDataType>(tc.boxes_acl_dt),
                        &y_dev, &y_t) != ACL_SUCCESS) {
        cleanup();
        return false;
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnNormalizeBBoxGetWorkspaceSize(boxes_t, hw_t, tc.reversed_box, y_t,
                                                  &workspaceSize, &executor);
    ok = (ret == tc.expected_err);
    if (!ok) LOG_PRINT("  L2 GetWorkspaceSize ret=%d expected=%d", ret, tc.expected_err);
    cleanup();
    return ok;
}

int main() {
    LOG_PRINT("========================================");
    LOG_PRINT("NormalizeBBox CSV-driven full-set ST (Real/NPU)");
    LOG_PRINT("compute cases=%d  error cases=%d", kCsvComputeCount, kCsvErrorCount);
    LOG_PRINT("route=st_real  impl=aclnnNormalizeBBoxGetWorkspaceSize/aclnnNormalizeBBox");
    LOG_PRINT("========================================");

    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    if (aclInit(nullptr) != ACL_SUCCESS) { LOG_PRINT("[FATAL] aclInit"); return 1; }
    if (aclrtSetDevice(deviceId) != ACL_SUCCESS) { LOG_PRINT("[FATAL] aclrtSetDevice"); aclFinalize(); return 1; }
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) { LOG_PRINT("[FATAL] aclrtCreateStream"); aclrtResetDevice(deviceId); aclFinalize(); return 1; }

    int pass = 0, fail = 0;
    for (int i = 0; i < kCsvComputeCount; ++i) {
        const CsvComputeCase& tc = kCsvComputeCases[i];
        bool ok = (tc.dtype == 0) ? RunCompute<float>(tc, ACL_FLOAT, stream)
                                  : RunCompute<Fp16>(tc, ACL_FLOAT16, stream);
        LOG_PRINT("[CASE] %s %s st_real %s", tc.case_id, tc.level, ok ? "PASS" : "FAIL");
        if (ok) pass++; else fail++;
    }
    for (int i = 0; i < kCsvErrorCount; ++i) {
        const CsvErrorCase& tc = kCsvErrorCases[i];
        bool ok = RunError(tc, stream);
        LOG_PRINT("[CASE] %s %s st_real %s", tc.case_id, tc.level, ok ? "PASS" : "FAIL");
        if (ok) pass++; else fail++;
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    int total = pass + fail;
    LOG_PRINT("========================================");
    LOG_PRINT("[SUMMARY] total=%d pass=%d fail=%d", total, pass, fail);
    LOG_PRINT("========================================");
    return fail == 0 ? 0 : 1;
}
