/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// ascend_requant_package/tests/ut/op_api/test_aclnn_ascend_requant.cpp
// =============================================================================
//
// ROLE: ACLNN ST (System Test) for AscendRequant — Branch-0 (rank-le-4, tilingKey=0)
//                              + Branch-1 (rank-gt-4, tilingKey=1).
//
//   Phase: TDD test-first (Task 28 Branch-0, Task 35 Branch-1). Kernel not yet
//   implemented for Branch-1 → precision cases expected to FAIL (TDD red).
//   Only requires compilable + build exit 0.
//
// Coverage:
//   - DESIGN §4.2 用例 #1–#14 (rank 1–4, all dtype combo int32/uint64→int8)
//   - DESIGN-BRANCH-0.md §9 主块/尾块/单核多核细分
//   - Subdivision cases S1–S3 (exact-tile main-only, main+tail, rank=3 gap)
//   - DESIGN-BRANCH-1.md §9 用例 #1–#14 (rank 5–8: scalar/per-channel/full-shape
//     broadcast + outer flat loop rank=5/6/7/8 + axis≥3/axis<3 + empty/special/
//     max-shape/non-aligned)
//
// Oracle independence:
//   Expected values computed by compute_golden() — a pure C++ float
//   round×saturate implementation mirroring docs/ascend_requant/develop/golden.py
//   (numpy rint × clip[-128,127] × optional ReLU). Does NOT call any aclnn
//   function or read kernel output — fully independent reference oracle.
//
// DeqScale decoding contract (DESIGN §4.1):
//   The test framework provides UINT64 `req_scale` whose numeric value (when
//   converted to float32, same as numpy `astype(np.float32)`) IS the equivalent
//   float scale. The golden consumes this directly (no DeqScale bit-level
//   decoding). Both kernel (UINT64 hardware encoding) and golden (float32
//   equivalent) receive the same conceptual scale value.
//
// Prototype (from docs/ascend_requant/develop/proto.md):
//   Input  x         : DT_INT32
//   Input  req_scale : DT_UINT64
//   Output y         : DT_INT8
//   Attr   relu_flag : Bool (default=false)
//
// Generated ACLNN API:
//   aclnnAscendRequantGetWorkspaceSize(x, reqScale, reluFlag, y, &wsSize, &executor)
//   aclnnAscendRequant(workspace, wsSize, executor, stream)
//
// The original sample test logic is preserved as a [REF_SAMPLE] comment below.
// =============================================================================

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

#include "acl/acl.h"
#include "aclnn_ascend_requant.h"

// ---------------------------------------------------------------------------
// CHECK_ACL(x) — assert ACL call succeeds
// ---------------------------------------------------------------------------
#define CHECK_ACL(x)                                                                       \
    do {                                                                                   \
        aclError __ret = (x);                                                              \
        if (__ret != ACL_SUCCESS) {                                                        \
            fprintf(stderr, "ACL error %d at %s:%d: %s\n", __ret, __FILE__, __LINE__, #x); \
            return -1;                                                                     \
        }                                                                                  \
    } while (0)

// ---------------------------------------------------------------------------
// CHECK_ACLNN(x) — assert ACLNN call succeeds
// ---------------------------------------------------------------------------
#define CHECK_ACLNN(x)                                                                       \
    do {                                                                                     \
        aclnnStatus __ret = (x);                                                             \
        if (__ret != 0) {                                                                    \
            fprintf(stderr, "ACLNN error %d at %s:%d: %s\n", __ret, __FILE__, __LINE__, #x); \
            return -1;                                                                       \
        }                                                                                    \
    } while (0)

// ===========================================================================
// test_minimal_call_path — minimal ACLNN call path test (no precision check)
//
// Creates small int32 x and uint64 req_scale tensors, an int8 y output tensor,
// and calls the full aclnnAscendRequantGetWorkspaceSize → aclnnAscendRequant
// chain. Verifies only that the call succeeds (returns ACLNN_SUCCESS).
//
// Returns: 0 on success, -1 on failure
// ===========================================================================
static int test_minimal_call_path()
{
    // --- Tensor shapes ---
    // x: int32, shape [4]
    // req_scale: uint64, shape [1] (scalar, broadcasts to x)
    // y: int8, shape [4] (same as x)
    const int64_t dimsX[] = {4};
    const int64_t dimsS[] = {1};
    const int64_t dimsY[] = {4};
    const int64_t strides[] = {1};
    const int64_t storage[] = {4};
    const int64_t storageS[] = {1};

    size_t xBytes = 4 * sizeof(int32_t);  // 4 elements * 4 bytes
    size_t sBytes = 1 * sizeof(uint64_t); // 1 element * 8 bytes
    size_t yBytes = 4 * sizeof(int8_t);   // 4 elements * 1 byte

    // Host-side data (values don't matter for stub kernel)
    std::vector<int32_t> xHost = {1, 2, 3, 4};
    std::vector<uint64_t> sHost = {100};
    std::vector<int8_t> yHost(4, 0);

    // Allocate device memory
    void *devX = nullptr, *devS = nullptr, *devY = nullptr;
    CHECK_ACL(aclrtMalloc(&devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devS, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devY, yBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // Create stream
    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    // Copy host data to device
    CHECK_ACL(aclrtMemcpy(devX, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devS, sBytes, sHost.data(), sBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // Create aclTensor descriptors
    aclTensor* x = aclCreateTensor(dimsX, 1, ACL_INT32, strides, 0, ACL_FORMAT_ND, storage, 1, devX);
    aclTensor* reqScale = aclCreateTensor(dimsS, 1, ACL_UINT64, strides, 0, ACL_FORMAT_ND, storageS, 1, devS);
    aclTensor* y = aclCreateTensor(dimsY, 1, ACL_INT8, strides, 0, ACL_FORMAT_ND, storage, 1, devY);

    // Attr: relu_flag = false
    bool reluFlag = false;

    // --- ACLNN Phase 1: Get workspace size and executor ---
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK_ACLNN(aclnnAscendRequantGetWorkspaceSize(x, reqScale, reluFlag, y, &workspaceSize, &executor));

    // Allocate workspace if needed
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // --- ACLNN Phase 2: Execute the operator ---
    CHECK_ACLNN(aclnnAscendRequant(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    fprintf(stdout, "Test PASSED: minimal_call_path (aclnnAscendRequant call chain succeeded)\n");

    // Cleanup
    if (workspace)
        aclrtFree(workspace);
    aclDestroyTensor(x);
    aclDestroyTensor(reqScale);
    aclDestroyTensor(y);
    aclrtFree(devX);
    aclrtFree(devS);
    aclrtFree(devY);
    aclrtDestroyStream(stream);

    return 0;
}

// ===========================================================================
// ===== Branch-0 ST (rank-le-4, tilingKey=0) — Task 28 TDD test-first =====
// ===========================================================================
//
// Coverage: DESIGN §4.2 #1–#14 (rank 1–4) + DESIGN-BRANCH-0.md §9
//           主块/尾块/单核多核细分 + S1–S3 subdivision cases.
//
// Oracle:   compute_golden() — independent C++ float round×saturate
//           (mirrors docs/ascend_requant/develop/golden.py, numpy rint×clip).
//           Does NOT call any aclnn function or read kernel output.
//
// Contract: DeqScale decoding — test provides UINT64 req_scale whose numeric
//           float32 value IS the equivalent scale (same as golden.py astype).
//
// TDD:      Kernel is a stub (no computation). Output is pre-filled with 0xDE
//           so non-empty cases FAIL (0xDE ≠ golden). Empty tensor passes
//           vacuously (0 elements). Expected Branch-0 pass ≈ 0–1.
// ===========================================================================

// ---------------------------------------------------------------------------
// Helper: compute row-major strides for a shape
// ---------------------------------------------------------------------------
static std::vector<int64_t> compute_strides(const std::vector<int64_t>& dims)
{
    int n = static_cast<int>(dims.size());
    std::vector<int64_t> strides(n);
    if (n > 0) {
        strides[n - 1] = 1;
        for (int i = n - 2; i >= 0; --i)
            strides[i] = strides[i + 1] * dims[i + 1];
    }
    return strides;
}

// ---------------------------------------------------------------------------
// Helper: total element count from dims
// ---------------------------------------------------------------------------
static int64_t total_elems(const std::vector<int64_t>& dims)
{
    int64_t total = 1;
    for (int64_t d : dims)
        total *= d;
    return total;
}

// ---------------------------------------------------------------------------
// Independent Golden Oracle (mirrors docs/ascend_requant/develop/golden.py)
//
// Pure C++ float round×saturate — does NOT call any aclnn/kernel function.
//
// Formula (spec.yaml math_semantics.formula, line-by-line):
//   scale    = req_scale.astype(np.float32)      // uint64 → float32
//   scaled   = x.astype(np.float32) * scale       // numpy broadcast
//   rounded  = np.rint(scaled)                     // round-to-nearest-even
//   saturated = np.clip(rounded, -128, 127)        // saturate to INT8
//   z        = saturated.astype(np.int8)
//   y        = np.maximum(z, 0) if relu_flag else z
//
// Broadcasting: numpy right-aligns scale shape to x shape, size-1 dims
// broadcast (stride=0). Scalar ([1]) broadcasts to all elements.
// ---------------------------------------------------------------------------
static std::vector<int8_t> compute_golden(const std::vector<int32_t>& x_data, const std::vector<int64_t>& x_dims,
                                          const std::vector<uint64_t>& scale_data,
                                          const std::vector<int64_t>& scale_dims, bool relu_flag)
{
    int64_t x_total = total_elems(x_dims);
    std::vector<int8_t> y(static_cast<size_t>(x_total));
    if (x_total == 0)
        return y; // empty tensor → empty output

    int x_rank = static_cast<int>(x_dims.size());
    int s_rank = static_cast<int>(scale_dims.size());

    // Compute x strides (row-major) for flat→multi-index conversion
    std::vector<int64_t> x_strides = compute_strides(x_dims);

    // Pad scale shape on left with 1s to match x_rank, then compute strides
    // with size-1 dims → stride 0 (numpy broadcast semantics)
    std::vector<int64_t> padded_s(x_rank, 1);
    for (int i = 0; i < s_rank; ++i)
        padded_s[x_rank - s_rank + i] = scale_dims[i];

    std::vector<int64_t> s_strides(x_rank, 0);
    if (s_rank > 0) {
        s_strides[x_rank - 1] = 1;
        for (int i = x_rank - 2; i >= 0; --i)
            s_strides[i] = s_strides[i + 1] * padded_s[i + 1];
    }
    // Broadcast: size-1 dims get stride 0
    for (int i = 0; i < x_rank; ++i)
        if (padded_s[i] == 1)
            s_strides[i] = 0;

    for (int64_t i = 0; i < x_total; ++i) {
        // Convert flat index to multi-index, compute scale flat index
        int64_t rem = i;
        int64_t s_idx = 0;
        for (int d = 0; d < x_rank; ++d) {
            int64_t coord = rem / x_strides[d];
            rem %= x_strides[d];
            s_idx += coord * s_strides[d];
        }

        // --- spec.yaml formula (independent of kernel) ---
        float scale = static_cast<float>(scale_data[static_cast<size_t>(s_idx)]);
        float scaled = static_cast<float>(x_data[static_cast<size_t>(i)]) * scale;
        // std::rintf = round-to-nearest-even (default FE_TONEAREST, matches np.rint)
        float rounded = std::rintf(scaled);
        // Saturate to INT8 [-128, 127] (clip before cast, same as np.clip then astype)
        if (rounded > 127.0f)
            rounded = 127.0f;
        if (rounded < -128.0f)
            rounded = -128.0f;
        int8_t z = static_cast<int8_t>(static_cast<int>(rounded));
        // Optional ReLU (relu_flag=true → negative values zeroed)
        if (relu_flag && z < 0)
            z = 0;
        y[static_cast<size_t>(i)] = z;
    }
    return y;
}

// ---------------------------------------------------------------------------
// CaseResult — per-case pass/fail + match count
// ---------------------------------------------------------------------------
struct CaseResult {
    const char* case_id;
    const char* description;
    bool pass;
    int matched;
    int total;
};

// ---------------------------------------------------------------------------
// run_st_case — generic Branch-0 ST case runner
//
// Constructs aclTensors, calls aclnn two-phase API, computes independent
// golden, compares bitwise (int8, rtol=atol=0 per DESIGN §4.3).
//
// Output device memory is pre-filled with 0xDE so a stub kernel (no write)
// produces 0xDE ≠ golden → FAIL (TDD red).
// ---------------------------------------------------------------------------
static CaseResult run_st_case(const char* case_id, const char* description, const std::vector<int64_t>& x_dims,
                              const std::vector<int32_t>& x_data, const std::vector<int64_t>& scale_dims,
                              const std::vector<uint64_t>& scale_data, bool relu_flag, aclrtStream stream)
{
    CaseResult result = {case_id, description, false, 0, 0};

    int64_t x_total = total_elems(x_dims);
    int64_t s_total = total_elems(scale_dims);
    size_t x_bytes = static_cast<size_t>(x_total) * sizeof(int32_t);
    size_t s_bytes = static_cast<size_t>(s_total) * sizeof(uint64_t);
    size_t y_bytes = static_cast<size_t>(x_total) * sizeof(int8_t);

    // Allocate device memory (min 1 byte for empty tensors)
    void *devX = nullptr, *devS = nullptr, *devY = nullptr;
    if (aclrtMalloc(&devX, x_bytes > 0 ? x_bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fprintf(stderr, "[%s] devX alloc failed\n", case_id);
        return result;
    }
    if (aclrtMalloc(&devS, s_bytes > 0 ? s_bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fprintf(stderr, "[%s] devS alloc failed\n", case_id);
        aclrtFree(devX);
        return result;
    }
    if (aclrtMalloc(&devY, y_bytes > 0 ? y_bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fprintf(stderr, "[%s] devY alloc failed\n", case_id);
        aclrtFree(devX);
        aclrtFree(devS);
        return result;
    }

    // Copy inputs to device
    if (x_bytes > 0)
        aclrtMemcpy(devX, x_bytes, x_data.data(), x_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (s_bytes > 0)
        aclrtMemcpy(devS, s_bytes, scale_data.data(), s_bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    // Pre-fill output with 0xDE (detect stub kernel that doesn't write output)
    if (y_bytes > 0) {
        std::vector<int8_t> init(y_bytes, static_cast<int8_t>(0xDE));
        aclrtMemcpy(devY, y_bytes, init.data(), y_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // Create aclTensors
    std::vector<int64_t> x_strides = compute_strides(x_dims);
    std::vector<int64_t> s_strides = compute_strides(scale_dims);

    aclTensor* x = aclCreateTensor(x_dims.data(), x_dims.size(), ACL_INT32, x_strides.data(), 0, ACL_FORMAT_ND,
                                   x_dims.data(), x_dims.size(), devX);
    aclTensor* reqScale = aclCreateTensor(scale_dims.data(), scale_dims.size(), ACL_UINT64, s_strides.data(), 0,
                                          ACL_FORMAT_ND, scale_dims.data(), scale_dims.size(), devS);
    aclTensor* y = aclCreateTensor(x_dims.data(), x_dims.size(), ACL_INT8, x_strides.data(), 0, ACL_FORMAT_ND,
                                   x_dims.data(), x_dims.size(), devY);

    // --- ACLNN Phase 1: GetWorkspaceSize ---
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret1 = aclnnAscendRequantGetWorkspaceSize(x, reqScale, relu_flag, y, &wsSize, &executor);
    if (ret1 != 0) {
        fprintf(stderr, "[%s] FAILED: GetWorkspaceSize error %d\n", case_id, ret1);
        aclDestroyTensor(x);
        aclDestroyTensor(reqScale);
        aclDestroyTensor(y);
        aclrtFree(devX);
        aclrtFree(devS);
        aclrtFree(devY);
        return result;
    }

    // --- Allocate workspace ---
    void* workspace = nullptr;
    if (wsSize > 0) {
        if (aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            fprintf(stderr, "[%s] workspace alloc failed\n", case_id);
            aclDestroyTensor(x);
            aclDestroyTensor(reqScale);
            aclDestroyTensor(y);
            aclrtFree(devX);
            aclrtFree(devS);
            aclrtFree(devY);
            return result;
        }
    }

    // --- ACLNN Phase 2: Execute ---
    aclnnStatus ret2 = aclnnAscendRequant(workspace, wsSize, executor, stream);
    if (ret2 != 0) {
        fprintf(stderr, "[%s] FAILED: aclnnAscendRequant error %d\n", case_id, ret2);
        if (workspace)
            aclrtFree(workspace);
        aclDestroyTensor(x);
        aclDestroyTensor(reqScale);
        aclDestroyTensor(y);
        aclrtFree(devX);
        aclrtFree(devS);
        aclrtFree(devY);
        return result;
    }
    aclrtSynchronizeStream(stream);

    // --- Copy output back to host ---
    std::vector<int8_t> y_host(static_cast<size_t>(x_total), 0);
    if (y_bytes > 0)
        aclrtMemcpy(y_host.data(), y_bytes, devY, y_bytes, ACL_MEMCPY_DEVICE_TO_HOST);

    // --- Compute independent golden ---
    std::vector<int8_t> golden = compute_golden(x_data, x_dims, scale_data, scale_dims, relu_flag);

    // --- Compare bitwise (int8, rtol=atol=0, DESIGN §4.3) ---
    int matched = 0;
    for (int64_t i = 0; i < x_total; ++i) {
        if (y_host[static_cast<size_t>(i)] == golden[static_cast<size_t>(i)])
            ++matched;
    }
    result.matched = matched;
    result.total = static_cast<int>(x_total);
    result.pass = (matched == x_total);

    fprintf(result.pass ? stdout : stderr, "Test %s: %s [%d/%d matched] %s\n", result.pass ? "PASSED" : "FAILED",
            case_id, matched, static_cast<int>(x_total), description);

    // --- Cleanup ---
    if (workspace)
        aclrtFree(workspace);
    aclDestroyTensor(x);
    aclDestroyTensor(reqScale);
    aclDestroyTensor(y);
    aclrtFree(devX);
    aclrtFree(devS);
    aclrtFree(devY);
    return result;
}

// ---------------------------------------------------------------------------
// run_negative_case — negative test case (expect operator to reject input)
//
// For shape_mismatch / incompatible-broadcast cases (DESIGN §4.3 error path):
// the operator should reject the input by returning non-zero from
// GetWorkspaceSize. This is a PASS (correct rejection), not a failure.
// ---------------------------------------------------------------------------
static CaseResult run_negative_case(const char* case_id, const char* description, const std::vector<int64_t>& x_dims,
                                    const std::vector<int64_t>& scale_dims, bool relu_flag, aclrtStream stream)
{
    CaseResult result = {case_id, description, false, 0, 0};

    int64_t x_total = total_elems(x_dims);
    int64_t s_total = total_elems(scale_dims);
    size_t x_bytes = static_cast<size_t>(x_total) * sizeof(int32_t);
    size_t s_bytes = static_cast<size_t>(s_total) * sizeof(uint64_t);
    size_t y_bytes = static_cast<size_t>(x_total) * sizeof(int8_t);

    void *devX = nullptr, *devS = nullptr, *devY = nullptr;
    if (aclrtMalloc(&devX, x_bytes > 0 ? x_bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fprintf(stderr, "[%s] devX alloc failed\n", case_id);
        return result;
    }
    if (aclrtMalloc(&devS, s_bytes > 0 ? s_bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fprintf(stderr, "[%s] devS alloc failed\n", case_id);
        aclrtFree(devX);
        return result;
    }
    if (aclrtMalloc(&devY, y_bytes > 0 ? y_bytes : 1, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        fprintf(stderr, "[%s] devY alloc failed\n", case_id);
        aclrtFree(devX);
        aclrtFree(devS);
        return result;
    }

    std::vector<int64_t> x_strides = compute_strides(x_dims);
    std::vector<int64_t> s_strides = compute_strides(scale_dims);

    aclTensor* x = aclCreateTensor(x_dims.data(), x_dims.size(), ACL_INT32, x_strides.data(), 0, ACL_FORMAT_ND,
                                   x_dims.data(), x_dims.size(), devX);
    aclTensor* reqScale = aclCreateTensor(scale_dims.data(), scale_dims.size(), ACL_UINT64, s_strides.data(), 0,
                                          ACL_FORMAT_ND, scale_dims.data(), scale_dims.size(), devS);
    aclTensor* y = aclCreateTensor(x_dims.data(), x_dims.size(), ACL_INT8, x_strides.data(), 0, ACL_FORMAT_ND,
                                   x_dims.data(), x_dims.size(), devY);

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret1 = aclnnAscendRequantGetWorkspaceSize(x, reqScale, relu_flag, y, &wsSize, &executor);

    // Negative case: expect GetWorkspaceSize to fail (operator correctly rejects)
    result.pass = (ret1 != 0);
    fprintf(result.pass ? stdout : stderr, "Test %s: %s [GetWorkspaceSize returned %d, expected non-zero] %s\n",
            result.pass ? "PASSED" : "FAILED", case_id, ret1, description);

    aclDestroyTensor(x);
    aclDestroyTensor(reqScale);
    aclDestroyTensor(y);
    aclrtFree(devX);
    aclrtFree(devS);
    aclrtFree(devY);
    return result;
}

// ---------------------------------------------------------------------------
// Data generation helpers (deterministic for reproducibility)
// ---------------------------------------------------------------------------
static std::vector<int32_t> gen_x_range(int64_t n, int32_t lo, int32_t hi)
{
    std::vector<int32_t> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        v[static_cast<size_t>(i)] = lo + static_cast<int32_t>((i * 37) % (hi - lo + 1));
    return v;
}

static std::vector<int32_t> gen_x_const(int64_t n, int32_t val)
{
    return std::vector<int32_t>(static_cast<size_t>(n), val);
}

static std::vector<uint64_t> gen_scale_const(int64_t n, uint64_t val)
{
    return std::vector<uint64_t>(static_cast<size_t>(n), val);
}

static std::vector<uint64_t> gen_scale_range(int64_t n, uint64_t lo, uint64_t hi)
{
    std::vector<uint64_t> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i)
        v[static_cast<size_t>(i)] = lo + static_cast<uint64_t>(i % (hi - lo + 1));
    return v;
}

// ===========================================================================
// Branch-0 ST Cases — DESIGN §4.2 #1–#14 + §9 subdivisions + S1–S3
// ===========================================================================
//
// Each case returns CaseResult. Cases are run via run_branch0_st_cases().

static std::vector<CaseResult> run_branch0_st_cases(aclrtStream stream)
{
    std::vector<CaseResult> results;

    fprintf(stdout, "\n==== Branch-0 ST (rank-le-4, tilingKey=0) ====\n");

    // --- #1: [16] | [1](scalar) | false | rank=1, broadcast-scalar, main block, single-core ---
    {
        auto x = gen_x_range(16, -100, 100);
        auto s = gen_scale_const(1, 1);
        results.push_back(
            run_st_case("#1", "rank=1 scalar-broadcast main-block single-core", {16}, x, {1}, s, false, stream));
    }

    // --- #2: [4,8] | [8] | false | rank=2, per-channel size-1, main block ---
    {
        auto x = gen_x_range(32, -100, 100);
        auto s = gen_scale_range(8, 1, 3); // varied per-channel scales
        results.push_back(run_st_case("#2", "rank=2 per-channel size-1 main-block", {4, 8}, x, {8}, s, false, stream));
    }

    // --- #3: [2,3,5,5] | [1,3,1,1] | false | rank=4, per-channel size-1 (ND feature map) ---
    {
        auto x = gen_x_range(150, -100, 100);
        auto s = gen_scale_range(3, 1, 3);
        results.push_back(run_st_case("#3", "rank=4 per-channel [1,C,1,1] main-block", {2, 3, 5, 5}, x, {1, 3, 1, 1}, s,
                                      false, stream));
    }

    // --- #4: [3,4] | [3,4] | false | rank=2, full-shape (no broadcast) ---
    {
        auto x = gen_x_range(12, -100, 100);
        auto s = gen_scale_const(12, 1);
        results.push_back(run_st_case("#4", "rank=2 full-shape no-broadcast", {3, 4}, x, {3, 4}, s, false, stream));
    }

    // --- #5: [2,4] | [4] | true | rank=2, relu_flag=true (do_relu branch) ---
    {
        auto x = gen_x_range(8, -200, 200); // some values saturate, relu zeroes negatives
        auto s = gen_scale_range(4, 1, 2);
        results.push_back(run_st_case("#5", "rank=2 relu_flag=true do-relu", {2, 4}, x, {4}, s, true, stream));
    }

    // --- #6: [0,3] | [3] | false | rank=2, empty tensor (totalTiles=0 short-circuit) ---
    {
        auto x = std::vector<int32_t>{}; // 0 elements
        auto s = gen_scale_const(3, 1);
        results.push_back(run_st_case("#6", "rank=2 empty-tensor returns_empty", {0, 3}, x, {3}, s, false, stream));
    }

    // --- #7: [16] | [16] | false | rank=1, all-zero input (invariant zero_input_y_zero) ---
    {
        auto x = gen_x_const(16, 0);
        auto s = gen_scale_const(16, 1);
        results.push_back(run_st_case("#7", "rank=1 all-zero-input y==0 invariant", {16}, x, {16}, s, false, stream));
    }

    // --- #8: [8] | [1](scalar) | false | rank=1, INT32_MAX (saturate to 127) ---
    {
        auto x = gen_x_const(8, 2147483647);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("#8", "rank=1 INT32_MAX saturate-to-127", {8}, x, {1}, s, false, stream));
    }

    // --- #9: [8] | [1](scalar) | false | rank=1, INT32_MIN (saturate to -128) ---
    {
        auto x = gen_x_const(8, -2147483647 - 1); // INT32_MIN without overflow
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("#9", "rank=1 INT32_MIN saturate-to-(-128)", {8}, x, {1}, s, false, stream));
    }

    // --- #10: [8] | [1](scalar) | true | rank=1, INT32_MIN + relu (saturate -128 → max(·,0)=0) ---
    {
        auto x = gen_x_const(8, -2147483647 - 1);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("#10", "rank=1 INT32_MIN relu=true y==0", {8}, x, {1}, s, true, stream));
    }

    // --- #11: [65536] | [1](scalar) | false | rank=1, max shape 1D (multi-core) ---
    {
        auto x = gen_x_range(65536, -127, 127);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("#11", "rank=1 max-shape-1D multi-core", {65536}, x, {1}, s, false, stream));
    }

    // --- #12: [1024,1024] | [1024] | false | rank=2, max shape 2D (multi-core, per-channel) ---
    {
        auto x = gen_x_range(1024 * 1024, -127, 127);
        auto s = gen_scale_const(1024, 1);
        results.push_back(run_st_case("#12", "rank=2 max-shape-2D per-channel multi-core", {1024, 1024}, x, {1024}, s,
                                      false, stream));
    }

    // --- #13: [4,7,3,5] | [1,7,1,1] | false | rank=4, non-aligned last dim 7 (tail block) ---
    {
        auto x = gen_x_range(420, -100, 100);
        auto s = gen_scale_range(7, 1, 3);
        results.push_back(run_st_case("#13", "rank=4 non-aligned-7 tail-block DataCopyPad", {4, 7, 3, 5}, x,
                                      {1, 7, 1, 1}, s, false, stream));
    }

    // --- #14: [5,9] | [9] | false | rank=2, non-aligned last dim 9 (tail block) ---
    {
        auto x = gen_x_range(45, -100, 100);
        auto s = gen_scale_range(9, 1, 3);
        results.push_back(
            run_st_case("#14", "rank=2 non-aligned-9 tail-block size-1-broadcast", {5, 9}, x, {9}, s, false, stream));
    }

    // --- §9 subdivision cases ---

    // --- S1: [10920] | [1] | false | exact perBufElems, single tile, main block only ---
    //   perBufElems=10920 (DESIGN-BRANCH-0.md §2), single tile fills exactly → no tail
    {
        auto x = gen_x_range(10920, -127, 127);
        auto s = gen_scale_const(1, 1);
        results.push_back(
            run_st_case("S1", "rank=1 exact-perBufElems single-tile main-only", {10920}, x, {1}, s, false, stream));
    }

    // --- S2: [10921] | [1] | false | main block + 1-elem tail (aITail=1) ---
    //   10921 = 10920 + 1 → first tile full (main), second tile 1 element (tail)
    {
        auto x = gen_x_range(10921, -127, 127);
        auto s = gen_scale_const(1, 1);
        results.push_back(
            run_st_case("S2", "rank=1 main-block + 1-elem-tail aITail=1", {10921}, x, {1}, s, false, stream));
    }

    // --- S3: [2,3,4] | [4] | false | rank=3 per-channel (fills rank=3 coverage gap) ---
    //   §4.2 #1–#14 has no rank=3 case; S3 fills this gap
    {
        auto x = gen_x_range(24, -100, 100);
        auto s = gen_scale_range(4, 1, 2);
        results.push_back(
            run_st_case("S3", "rank=3 per-channel size-1 (rank-3 gap fill)", {2, 3, 4}, x, {4}, s, false, stream));
    }

    // --- Whitebox failure reproduction cases (Task 32) ---
    //   These cases reproduce the TTK whitebox failures from Task 31 in the C++ ST
    //   framework. They verify the empty-tensor short-circuit fix and the
    //   shape_mismatch negative case.

    // --- E1: [0,3] | [0,3] | false | rank=2 empty tensor, both inputs 0-dim ---
    //   Reproduces TTK case00048: x=[0,3] s=[0,3] → y=[0,3] (empty output)
    {
        auto x = std::vector<int32_t>{};
        auto s = std::vector<uint64_t>{};
        results.push_back(run_st_case("E1", "rank=2 empty-tensor both-0-dim returns_empty (WB-01-048)", {0, 3}, x,
                                      {0, 3}, s, false, stream));
    }

    // --- E2: [0] | [0] | false | rank=1 empty tensor, pure empty vector ---
    //   Reproduces TTK case00049: x=[0] s=[0] → y=[0] (empty output)
    {
        auto x = std::vector<int32_t>{};
        auto s = std::vector<uint64_t>{};
        results.push_back(run_st_case("E2", "rank=1 empty-tensor pure-empty returns_empty (WB-01-049)", {0}, x, {0}, s,
                                      false, stream));
    }

    // --- E3: [2,0,3] | [2,0,3] | false | rank=3 empty tensor, 0-dim in middle ---
    //   Reproduces TTK case00050: x=[2,0,3] s=[2,0,3] → y=[2,0,3] (empty output)
    {
        auto x = std::vector<int32_t>{};
        auto s = std::vector<uint64_t>{};
        results.push_back(run_st_case("E3", "rank=3 empty-tensor mid-0-dim returns_empty (WB-01-050)", {2, 0, 3}, x,
                                      {2, 0, 3}, s, false, stream));
    }

    // --- N1: [2,3] | [2,4] | false | incompat-broadcast (expect_error) ---
    //   Reproduces TTK case00054: x=[2,3] s=[2,4] dim 3≠4 → operator should reject
    //   (shape_mismatch negative case, DESIGN §4.3 error path)
    {
        results.push_back(run_negative_case("N1", "incompat-broadcast shape_mismatch expect_error (WB-01-054)", {2, 3},
                                            {2, 4}, false, stream));
    }

    // --- Blackbox failure reproduction (Task 41) ---
    //   Reproduces TTK blackbox failures: all 31 failures have uint64 scale
    //   values >= 2^63 (high bit set). Kernel did signed int64→fp32 cast,
    //   golden does unsigned uint64→fp32. These cases verify the fix.

    // --- U1: [16] | [1](scalar) | false | scale=UINT64_MAX → all saturate ---
    //   uint64 max = 2^64-1, float(uint64_max) ≈ 2^64 → x*scale saturates to ±128
    {
        auto x = gen_x_range(16, -100, 100);
        auto s = gen_scale_const(1, 18446744073709551615ULL); // UINT64_MAX
        results.push_back(run_st_case("U1", "rank=1 scalar scale=UINT64_MAX unsigned-cast (BB-repro)", {16}, x, {1}, s,
                                      false, stream));
    }

    // --- U2: [32] | [1](scalar) | false | scale=2^63 (boundary) ---
    //   2^63 is the first value where signed and unsigned interpretations diverge
    {
        auto x = gen_x_range(32, -100, 100);
        auto s = gen_scale_const(1, 9223372036854775808ULL); // 2^63
        results.push_back(
            run_st_case("U2", "rank=1 scalar scale=2^63 boundary (BB-repro)", {32}, x, {1}, s, false, stream));
    }

    // --- U3: [4,8] | [8] | true | per-channel mixed high/low scales + relu ---
    //   Alternates small (< 2^63) and large (>= 2^63) per-channel scales with relu
    {
        auto x = gen_x_range(32, -100, 100);
        std::vector<uint64_t> s = {5, 18446744073709551615ULL, 3, 9223372036854775808ULL,
                                   1, 18446744073709551614ULL, 2, 9223372036854775809ULL};
        results.push_back(
            run_st_case("U3", "rank=2 per-channel mixed hi/lo scale relu (BB-repro)", {4, 8}, x, {8}, s, true, stream));
    }

    // --- U4: [4,7,3,5] | [1,7,1,1] | false | rank=4 broadcast mixed scales ---
    //   Reproduces BB L0_004 shape with mixed high/low per-channel scales
    {
        auto x = gen_x_range(420, -10, -2);
        std::vector<uint64_t> s = {
            18446744073709551615ULL, 0, 9223372036854775808ULL, 2, 18446744073709551614ULL, 1, 3};
        results.push_back(run_st_case("U4", "rank=4 broadcast mixed hi/lo scale (BB-repro L0_004)", {4, 7, 3, 5}, x,
                                      {1, 7, 1, 1}, s, false, stream));
    }

    return results;
}

// ===========================================================================
// Branch-1 ST Cases — DESIGN-BRANCH-1.md §9 #1–#14 (rank 5–8, tilingKey=1)
// ===========================================================================
//
// Coverage: rank 5–8 ND high-rank scenarios per DESIGN-BRANCH-1.md §9:
//   - #1:  rank=5 scalar broadcast (PadAndSqueeze to RANK=8)
//   - #2:  rank=6 per-channel size-1 broadcast + outer flat loop (1 outer dim)
//   - #3:  rank=7 per-channel size-1 broadcast + outer flat loop (2 outer dims)
//   - #4:  rank=8 per-channel size-1 broadcast + outer flat loop (3 outer dims) + axis≥3
//   - #5:  rank=8 full-shape no-broadcast + outer flat loop
//   - #6:  rank=8 relu_flag=true fused ReLU + per-channel broadcast
//   - #7:  rank=8 empty tensor (totalTiles=0 short-circuit)
//   - #8:  rank=8 all-zero input x (invariant zero_input_y_zero)
//   - #9:  rank=8 INT32_MAX (saturate to 127)
//   - #10: rank=8 INT32_MIN + relu=false (saturate to -128)
//   - #11: rank=8 INT32_MIN + relu=true (saturate -128 → max(·,0)=0)
//   - #12: rank=8 max shape (stress UB split / multi-core / outer flat loop)
//   - #13: rank=8 non-aligned last dim 7 (tail block pad + DataCopyPad path)
//   - #14: rank=8 split axis in NDDMA outer (axis<3, outer flat loop drives aO)
//
// Oracle: compute_golden() — same independent C++ float round×saturate as
//         Branch-0 (mirrors golden.py, DESIGN §4.1). DeqScale contract same
//         as Branch-0: UINT64 req_scale numeric value IS the equivalent float
//         scale (no DeqScale bit-level decoding in golden).
//
// TDD: Kernel for Branch-1 not yet implemented (Task 35 test-first). Output
//      pre-filled with 0xDE so non-empty cases FAIL (0xDE ≠ golden). Empty
//      tensor (#7) passes vacuously (0 elements). Expected pass ≈ 0–1.
//
// Design deviations (documented for verifier):
//   - #2 scale shape [7] (design §9 table lists [6], but x last dim=7;
//     [6] is non-broadcastable → corrected to [7] for valid numpy broadcast).
//   - #14 shape [2,3,4,3,6,7,8,9] (design §9 table lists [2,3,4,5,6,7,8,9]
//     but that yields axis=3 (≥3); adjusted dim[3] 5→3 so inner product at
//     k=3 = 3*6*7*8*9=9072 ≤ perBufElems=10920, k=2 = 4*9072=36288 > 10920
//     → axis=2 (<3) per §9 "axis<3 path" coverage requirement).

static std::vector<CaseResult> run_branch1_st_cases(aclrtStream stream)
{
    std::vector<CaseResult> results;

    fprintf(stdout, "\n==== Branch-1 ST (rank-gt-4, tilingKey=1) ====\n");

    // --- B1-#1: [2,3,4,5,6] | [1](scalar) | false | rank=5 scalar broadcast ---
    {
        auto x = gen_x_range(720, -100, 100); // 2*3*4*5*6=720
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("B1-#1", "rank=5 scalar-broadcast PadAndSqueeze-to-RANK8", {2, 3, 4, 5, 6}, x,
                                      {1}, s, false, stream));
    }

    // --- B1-#2: [2,3,4,5,6,7] | [7] | false | rank=6 per-channel + outer flat loop (1 outer dim) ---
    //   Design §9 lists scale [6] (typo: x last dim=7 → non-broadcastable) → corrected to [7]
    {
        auto x = gen_x_range(5040, -100, 100); // 2*3*4*5*6*7=5040
        auto s = gen_scale_range(7, 1, 3);
        results.push_back(run_st_case("B1-#2", "rank=6 per-channel size-1 outer-flat-loop-1dim", {2, 3, 4, 5, 6, 7}, x,
                                      {7}, s, false, stream));
    }

    // --- B1-#3: [2,3,4,5,6,7,8] | [1,1,1,1,1,1,8] | false | rank=7 per-channel + outer flat loop (2 outer dims) ---
    {
        auto x = gen_x_range(40320, -100, 100); // 2*3*4*5*6*7*8=40320
        auto s = gen_scale_range(8, 1, 3);
        results.push_back(run_st_case("B1-#3", "rank=7 per-channel size-1 outer-flat-loop-2dim", {2, 3, 4, 5, 6, 7, 8},
                                      x, {1, 1, 1, 1, 1, 1, 8}, s, false, stream));
    }

    // --- B1-#4: [2,3,4,5,6,7,8,9] | [1,1,1,1,1,1,1,9] | false | rank=8 per-channel + outer flat loop (3 outer dims) +
    // axis≥3 ---
    {
        auto x = gen_x_range(362880, -127, 127); // 2*3*4*5*6*7*8*9=362880
        auto s = gen_scale_range(9, 1, 3);
        results.push_back(run_st_case("B1-#4", "rank=8 per-channel size-1 outer-flat-loop-3dim axis>=3",
                                      {2, 3, 4, 5, 6, 7, 8, 9}, x, {1, 1, 1, 1, 1, 1, 1, 9}, s, false, stream));
    }

    // --- B1-#5: [2,3,4,5,6,7,8,9] | [2,3,4,5,6,7,8,9] | false | rank=8 full-shape no-broadcast ---
    {
        auto x = gen_x_range(362880, -127, 127);
        auto s = gen_scale_const(362880, 1);
        results.push_back(run_st_case("B1-#5", "rank=8 full-shape no-broadcast outer-flat-loop",
                                      {2, 3, 4, 5, 6, 7, 8, 9}, x, {2, 3, 4, 5, 6, 7, 8, 9}, s, false, stream));
    }

    // --- B1-#6: [2,3,4,5,6,7,8,9] | [9] | true | rank=8 relu_flag=true + per-channel ---
    {
        auto x = gen_x_range(362880, -200, 200);
        auto s = gen_scale_range(9, 1, 2);
        results.push_back(run_st_case("B1-#6", "rank=8 relu_flag=true do-relu per-channel", {2, 3, 4, 5, 6, 7, 8, 9}, x,
                                      {9}, s, true, stream));
    }

    // --- B1-#7: [0,3,4,5,6,7,8,9] | [9] | false | rank=8 empty tensor ---
    {
        auto x = std::vector<int32_t>{};
        auto s = gen_scale_range(9, 1, 3);
        results.push_back(run_st_case("B1-#7", "rank=8 empty-tensor returns_empty", {0, 3, 4, 5, 6, 7, 8, 9}, x, {9}, s,
                                      false, stream));
    }

    // --- B1-#8: [2,3,4,5,6,7,8,9] | [1](scalar) | false | rank=8 all-zero x ---
    {
        auto x = gen_x_const(362880, 0);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("B1-#8", "rank=8 all-zero-input y==0 invariant", {2, 3, 4, 5, 6, 7, 8, 9}, x, {1},
                                      s, false, stream));
    }

    // --- B1-#9: [1,1,1,1,1,1,1,16] | [1](scalar) | false | rank=8 INT32_MAX → saturate 127 ---
    {
        auto x = gen_x_const(16, 2147483647);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("B1-#9", "rank=8 INT32_MAX saturate-to-127", {1, 1, 1, 1, 1, 1, 1, 16}, x, {1}, s,
                                      false, stream));
    }

    // --- B1-#10: [1,1,1,1,1,1,1,16] | [1](scalar) | false | rank=8 INT32_MIN → saturate -128 ---
    {
        auto x = gen_x_const(16, -2147483647 - 1);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("B1-#10", "rank=8 INT32_MIN saturate-to-(-128)", {1, 1, 1, 1, 1, 1, 1, 16}, x,
                                      {1}, s, false, stream));
    }

    // --- B1-#11: [1,1,1,1,1,1,1,16] | [1](scalar) | true | rank=8 INT32_MIN + relu → 0 ---
    {
        auto x = gen_x_const(16, -2147483647 - 1);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("B1-#11", "rank=8 INT32_MIN relu=true y==0", {1, 1, 1, 1, 1, 1, 1, 16}, x, {1}, s,
                                      true, stream));
    }

    // --- B1-#12: [2,3,4,5,6,7,8,1024] | [1](scalar) | false | rank=8 max shape ---
    {
        // 2*3*4*5*6*7*8*1024 = 41287680 elements (~41M, stress UB split/multicore/outer flat loop)
        auto x = gen_x_range(41287680, -127, 127);
        auto s = gen_scale_const(1, 1);
        results.push_back(run_st_case("B1-#12", "rank=8 max-shape stress UB-split multicore outer-flat-loop",
                                      {2, 3, 4, 5, 6, 7, 8, 1024}, x, {1}, s, false, stream));
    }

    // --- B1-#13: [2,3,4,5,6,7,8,7] | [7] | false | rank=8 non-aligned last dim 7 ---
    {
        auto x = gen_x_range(282240, -100, 100); // 2*3*4*5*6*7*8*7=282240
        auto s = gen_scale_range(7, 1, 3);
        results.push_back(run_st_case("B1-#13", "rank=8 non-aligned-7 tail-block DataCopyPad", {2, 3, 4, 5, 6, 7, 8, 7},
                                      x, {7}, s, false, stream));
    }

    // --- B1-#14: [2,3,4,3,6,7,8,9] | [1,1,1,1,1,1,1,9] | false | rank=8 axis<3 ---
    //   Design §9 lists [2,3,4,5,6,7,8,9] (yields axis=3 ≥3). Adjusted dim[3] 5→3
    //   so axis=2 (<3): inner@k3 = 3*6*7*8*9=9072 ≤ 10920, inner@k2 = 4*9072=36288 > 10920.
    {
        auto x = gen_x_range(217728, -100, 100); // 2*3*4*3*6*7*8*9=217728
        auto s = gen_scale_range(9, 1, 3);
        results.push_back(run_st_case("B1-#14", "rank=8 axis<3 outer-flat-loop-drives-aO", {2, 3, 4, 3, 6, 7, 8, 9}, x,
                                      {1, 1, 1, 1, 1, 1, 1, 9}, s, false, stream));
    }

    // --- Blackbox failure reproduction (Task 41) — Branch-1 rank>4 ---
    //   Reproduces TTK blackbox failures with uint64 scale >= 2^63 on rank>4.

    // --- B1-U1: [2,3,4,5,6] | [1](scalar) | false | rank=5 scale=UINT64_MAX ---
    {
        auto x = gen_x_range(720, -100, 100);
        auto s = gen_scale_const(1, 18446744073709551615ULL);
        results.push_back(run_st_case("B1-U1", "rank=5 scalar scale=UINT64_MAX unsigned-cast (BB-repro)",
                                      {2, 3, 4, 5, 6}, x, {1}, s, false, stream));
    }

    // --- B1-U2: [2,3,4,5,6,7] | [7] | true | rank=6 per-channel mixed + relu ---
    {
        auto x = gen_x_range(5040, -100, 100);
        std::vector<uint64_t> s = {5, 18446744073709551615ULL, 3, 9223372036854775808ULL, 1,
                                   2, 18446744073709551614ULL};
        results.push_back(run_st_case("B1-U2", "rank=6 per-channel mixed hi/lo scale relu (BB-repro)",
                                      {2, 3, 4, 5, 6, 7}, x, {7}, s, true, stream));
    }

    return results;
}

// ===========================================================================
// main() — test orchestrator
//
// Initializes ACL, runs:
//   1. test_minimal_call_path (Task 18 minimal call path — no precision check)
//   2. Branch-0 ST cases (Task 28 TDD test-first — precision vs independent golden)
//   3. Branch-1 ST cases (Task 35 TDD test-first — precision vs independent golden)
//
// Returns: 0 if the test harness ran successfully (build/run OK).
//           Pass/fail counts are in stdout output, not the exit code.
//           During TDD red (kernel stub), Branch-0/1 precision cases expected
//           to FAIL — this is normal and does not make main() return non-zero.
// ===========================================================================
int main()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    // --- Task 18: minimal call path (no precision check) ---
    int minimal_ret = test_minimal_call_path();

    // --- Task 28: Branch-0 ST cases (TDD test-first, precision vs golden) ---
    std::vector<CaseResult> b0_results = run_branch0_st_cases(stream);

    // --- Task 35: Branch-1 ST cases (TDD test-first, precision vs golden) ---
    std::vector<CaseResult> b1_results = run_branch1_st_cases(stream);

    // --- Summary ---
    int b0_passed = 0;
    int b0_total = static_cast<int>(b0_results.size());
    for (const auto& r : b0_results)
        if (r.pass)
            ++b0_passed;

    int b1_passed = 0;
    int b1_total = static_cast<int>(b1_results.size());
    for (const auto& r : b1_results)
        if (r.pass)
            ++b1_passed;

    fprintf(stdout, "\n==== Branch-0 ST summary: %d/%d cases PASSED ====\n", b0_passed, b0_total);
    fprintf(stdout, "==== Branch-1 ST summary: %d/%d cases PASSED ====\n", b1_passed, b1_total);
    fprintf(stdout, "==== minimal_call_path: %s ====\n", minimal_ret == 0 ? "PASSED" : "FAILED");
    fprintf(stdout, "==== Total: %d/%d Branch-0 + %d/%d Branch-1 + %s minimal ====\n", b0_passed, b0_total, b1_passed,
            b1_total, minimal_ret == 0 ? "1" : "0");

    aclrtDestroyStream(stream);
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());

    // Return 0 = harness ran successfully (TDD red is expected, not a harness error).
    // Pass/fail is reported in stdout for the verifier to inspect.
    return 0;
}

// [REF_SAMPLE] Original sample test logic preserved below (disabled via #if 0):
#if 0
// =============================================================================
// BEGIN [REF_SAMPLE] — Original sample test logic (y = x * scale + bias)
//
// The original tests validated scalar-scale and broadcast-vector-scale patterns
// for FP16 and FP32 dtypes. These are preserved for reference but disabled
// because the prototype has changed (proto.md: x=int32, req_scale=uint64, y=int8).
// =============================================================================

#include <cmath>
#include <type_traits>
#include "aclnn/opdev/fp16_t.h"

// y = x * scalar
template <typename T>
static int test_scale_scalar(int64_t n, float scaleVal)
{
    constexpr bool isFp16 = std::is_same_v<T, op::fp16_t>;
    const aclDataType aclType = isFp16 ? ACL_FLOAT16 : ACL_FLOAT;
    const char* dtypeName = isFp16 ? "fp16" : "fp32";

    size_t nU = static_cast<size_t>(n);
    size_t xBytes = nU * sizeof(T);
    size_t sBytes = sizeof(T);

    std::vector<T> xHost(nU), scaleHost(1), outHost(nU);
    scaleHost[0] = static_cast<T>(scaleVal);
    for (size_t i = 0; i < nU; ++i) {
        xHost[i] = static_cast<T>(static_cast<float>(i % 256) * 0.5f);
    }

    void *devX = nullptr, *devScale = nullptr, *devOut = nullptr;
    CHECK_ACL(aclrtMalloc(&devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devScale, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devOut, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    CHECK_ACL(aclrtMemcpy(devX, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devScale, sBytes, scaleHost.data(), sBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    const int64_t dimsX[] = {n};
    const int64_t stridesX[] = {1};
    const int64_t storageX[] = {n};
    aclTensor *x = aclCreateTensor(dimsX, 1, aclType, stridesX, 0, ACL_FORMAT_ND, storageX, 1, devX);
    const int64_t dimsS[] = {1};
    const int64_t stridesS[] = {1};
    const int64_t storageS[] = {1};
    aclTensor *scale = aclCreateTensor(dimsS, 1, aclType, stridesS, 0, ACL_FORMAT_ND, storageS, 1, devScale);
    aclTensor *out = aclCreateTensor(dimsX, 1, aclType, stridesX, 0, ACL_FORMAT_ND, storageX, 1, devOut);

    int64_t axis = 0;
    int64_t numAxes = -1;
    bool scaleFromBlob = false;

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    // Original API (now changed):
    // aclnnAscendRequantGetWorkspaceSize(x, scale, nullptr, axis, numAxes, scaleFromBlob, out, &workspaceSize, &executor)
    // This call is no longer valid with the new prototype.

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    // aclnnAscendRequant(workspace, workspaceSize, executor, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(outHost.data(), xBytes, devOut, xBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    bool ok = true;
    for (size_t i = 0; i < nU; ++i) {
        float expected = static_cast<float>(xHost[i]) * scaleVal;
        float got = static_cast<float>(outHost[i]);
        float tol = isFp16 ? 0.01f : 1e-4f;
        if (std::fabs(got - expected) > tol) {
            fprintf(stderr, "[%s] Mismatch at [%zu]: got %f, expected %f\n", dtypeName, i, got, expected);
            ok = false;
            break;
        }
    }
    fprintf(ok ? stdout : stderr, "Test %s/%s scalar_scale n=%ld\n", ok ? "PASSED" : "FAILED", dtypeName, n);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(x);
    aclDestroyTensor(scale);
    aclDestroyTensor(out);
    aclrtFree(devX);
    aclrtFree(devScale);
    aclrtFree(devOut);
    aclrtDestroyStream(stream);
    return ok ? 0 : -1;
}

// y = x * scale_vec (broadcast along axis=1)
template <typename T>
static int test_scale_broadcast_vec(int64_t n, int64_t m, float scaleVal)
{
    constexpr bool isFp16 = std::is_same_v<T, op::fp16_t>;
    const aclDataType aclType = isFp16 ? ACL_FLOAT16 : ACL_FLOAT;
    const char* dtypeName = isFp16 ? "fp16" : "fp32";

    size_t nU = static_cast<size_t>(n);
    size_t mU = static_cast<size_t>(m);
    size_t totalElems = nU * mU;
    size_t xBytes = totalElems * sizeof(T);
    size_t sBytes = mU * sizeof(T);

    std::vector<T> xHost(totalElems), scaleHost(mU), outHost(totalElems);
    for (size_t j = 0; j < mU; ++j) {
        scaleHost[j] = static_cast<T>(scaleVal + static_cast<float>(j) * 0.1f);
    }
    for (size_t i = 0; i < nU; ++i) {
        for (size_t j = 0; j < mU; ++j) {
            xHost[i * mU + j] = static_cast<T>(static_cast<float>((i + j) % 256) * 0.5f);
        }
    }

    void *devX = nullptr, *devScale = nullptr, *devOut = nullptr;
    CHECK_ACL(aclrtMalloc(&devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devScale, sBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devOut, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream));

    CHECK_ACL(aclrtMemcpy(devX, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devScale, sBytes, scaleHost.data(), sBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    const int64_t dimsX[] = {n, m};
    const int64_t stridesX[] = {m, 1};
    const int64_t storageX[] = {n, m};
    aclTensor *x = aclCreateTensor(dimsX, 2, aclType, stridesX, 0, ACL_FORMAT_ND, storageX, 2, devX);
    const int64_t dimsS[] = {m};
    const int64_t stridesS[] = {1};
    const int64_t storageS[] = {m};
    aclTensor *scale = aclCreateTensor(dimsS, 1, aclType, stridesS, 0, ACL_FORMAT_ND, storageS, 1, devScale);
    aclTensor *out = aclCreateTensor(dimsX, 2, aclType, stridesX, 0, ACL_FORMAT_ND, storageX, 2, devOut);

    int64_t axis = 1;
    int64_t numAxes = 1;
    bool scaleFromBlob = false;

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    // Original API (now changed):
    // aclnnAscendRequantGetWorkspaceSize(x, scale, nullptr, axis, numAxes, scaleFromBlob, out, &workspaceSize, &executor)

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    // aclnnAscendRequant(workspace, workspaceSize, executor, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    CHECK_ACL(aclrtMemcpy(outHost.data(), xBytes, devOut, xBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    bool ok = true;
    for (size_t i = 0; i < nU; ++i) {
        for (size_t j = 0; j < mU; ++j) {
            T expectedT = static_cast<T>(static_cast<float>(xHost[i * mU + j]) * static_cast<float>(scaleHost[j]));
            float expected = static_cast<float>(expectedT);
            float got = static_cast<float>(outHost[i * mU + j]);
            float tol = isFp16 ? 0.01f : 1e-4f;
            if (std::fabs(got - expected) > tol) {
                fprintf(stderr, "[%s] Mismatch at [%zu,%zu]: got %f, expected %f\n", dtypeName, i, j, got, expected);
                ok = false;
                break;
            }
        }
        if (!ok) break;
    }
    fprintf(ok ? stdout : stderr, "Test %s/%s broadcast_vec n=%ld,m=%ld\n", ok ? "PASSED" : "FAILED", dtypeName, n, m);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(x);
    aclDestroyTensor(scale);
    aclDestroyTensor(out);
    aclrtFree(devX);
    aclrtFree(devScale);
    aclrtFree(devOut);
    aclrtDestroyStream(stream);
    return ok ? 0 : -1;
}

// Original main: ran scalar and broadcast tests for FP16 and FP32
int main_original()
{
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    const std::vector<int64_t> shapes = {1, 7, 16, 100, 1023, 1024, 1025, 4096, 4097, 9973, 16384, 100000};
    int ret = 0;
    int passed = 0;

    fprintf(stdout, "\n==== Scalar scale tests ====\n");
    for (int64_t n : shapes) {
        if (test_scale_scalar<op::fp16_t>(n, 2.5f) == 0) ++passed; else ret = -1;
        if (test_scale_scalar<float>(n, 2.5f) == 0) ++passed; else ret = -1;
    }

    fprintf(stdout, "\n==== Broadcast scale tests ====\n");
    const std::vector<std::pair<int64_t, int64_t>> bcShapes = {
        {4, 8}, {32, 16}, {64, 128}, {256, 64}, {100, 7}
    };
    for (auto [n, m] : bcShapes) {
        if (test_scale_broadcast_vec<op::fp16_t>(n, m, 2.0f) == 0) ++passed; else ret = -1;
        if (test_scale_broadcast_vec<float>(n, m, 2.0f) == 0) ++passed; else ret = -1;
    }

    size_t total = shapes.size() * 2 + bcShapes.size() * 2;
    fprintf(stdout, "\n==== ACLNN AscendRequant summary: %d/%zu cases PASSED ====\n", passed, total);

    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());
    return ret;
}
// =============================================================================
// END [REF_SAMPLE]
// =============================================================================
#endif
