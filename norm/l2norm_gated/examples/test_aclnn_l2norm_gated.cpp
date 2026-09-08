/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_l2norm_gated.cpp
 * \brief l2norm_gated functional + accuracy verification: calls aclnnL2normGated, compares with C++ CPU golden (RMS+pre-gate).
 *
 * Test path: RMSNorm + pre-gate(norm_before_gate=false) + hasZ + no-bias (vllm AscendRMSNormGated actual use case).
 *   gate = z * sigmoid(z); pre-gate: x <- x*gate; rstd = 1/sqrt(mean(x²)+eps); y = x*rstd*weight.
 * Covers Branch A (M<=4096, tilingKey=1) and Branch B (M>4096, tilingKey=0).
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_l2norm_gated.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

// ---------- bf16 <-> float conversion ----------
static uint16_t FloatToBf16(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // round to nearest even
    uint32_t roundingBias = (u >> 16) & 1;
    uint16_t bf16 = static_cast<uint16_t>((u + 0x7FFFU + roundingBias) >> 16);
    return bf16;
}

static float Bf16ToFloat(uint16_t b)
{
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(u));
    return f;
}

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t s = 1;
    for (auto d : shape) { s *= d; }
    return s;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
static int CreateBf16AclTensor(const std::vector<T>& hostFloatData, const std::vector<int64_t>& shape,
                               void** deviceAddr, aclTensor** tensor)
{
    int64_t elemNum = GetShapeSize(shape);
    auto size = static_cast<int64_t>(elemNum * sizeof(uint16_t));  // bf16 = 2B
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // float -> bf16
    std::vector<uint16_t> bf16Data(elemNum);
    for (int64_t i = 0; i < elemNum; ++i) {
        bf16Data[i] = FloatToBf16(static_cast<float>(hostFloatData[i]));
    }
    ret = aclrtMemcpy(*deviceAddr, size, bf16Data.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); aclrtFree(*deviceAddr); *deviceAddr = nullptr; return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_BF16, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    if (*tensor == nullptr) {
        LOG_PRINT("aclCreateTensor failed\n");
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return -1;
    }
    return 0;
}

static void DestroyTensor(aclTensor*& tensor)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
        tensor = nullptr;
    }
}

static void FreeDevice(void*& addr)
{
    if (addr != nullptr) {
        aclrtFree(addr);
        addr = nullptr;
    }
}

// CPU golden: RMSNorm + pre-gate + hasZ + no-bias
// Input is first quantized to bf16 then back to float, matching what the operator sees
// (receives bf16 input, computes in fp32), so only the final fp32→bf16 cast error (~bf16 ULP)
// is compared, not the bf16 input quantization error.
static float Qbf16(float f) { return Bf16ToFloat(FloatToBf16(f)); }

static void GoldenRmsGatedPre(const std::vector<float>& x, const std::vector<float>& w,
                              const std::vector<float>& z, float eps, int64_t M, int64_t N,
                              std::vector<float>& y)
{
    y.assign(M * N, 0.0f);
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < N; ++c) {
            int64_t idx = r * N + c;
            float xv = Qbf16(x[idx]);
            float zv = Qbf16(z[idx]);
            float g = zv / (1.0f + std::exp(-zv));  // z * sigmoid(z)
            y[idx] = xv * g;                          // pre-gate
        }
        float sumSq = 0.0f;
        for (int64_t c = 0; c < N; ++c) { sumSq += y[r * N + c] * y[r * N + c]; }
        float rstd = 1.0f / std::sqrt(sumSq / static_cast<float>(N) + eps);
        for (int64_t c = 0; c < N; ++c) {
            int64_t idx = r * N + c;
            float wv = Qbf16(w[c]);
            y[idx] = y[idx] * rstd * wv;
        }
    }
}

struct TestCase {
    int64_t M;
    int64_t N;
    const char* tag;
};

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // RMS + pre-gate + hasZ + no-bias; covers Branch A (M<=4096) and Branch B (M>4096)
    std::vector<TestCase> cases = {
        {1, 128, "M=1 BranchA"},
        {64, 128, "M=64 BranchA"},
        {1024, 128, "M=1024 BranchA"},
        {5120, 128, "M=5120 BranchB"},
    };

    int nPass = 0;
    float worstAbs = 0.0f;
    for (const auto& tc : cases) {
        int64_t M = tc.M;
        int64_t N = tc.N;
        std::vector<int64_t> xShape = {M, N};
        std::vector<int64_t> wShape = {N};
        std::vector<int64_t> yShape = {M, N};

        // Construct float inputs (deterministic)
        std::vector<float> xF(M * N), wF(N), zF(M * N);
        for (int64_t i = 0; i < M * N; ++i) { xF[i] = 0.5f * std::sin(static_cast<float>(i)); }
        for (int64_t i = 0; i < N; ++i) { wF[i] = 0.1f * static_cast<float>(i % 7) + 1.0f; }
        for (int64_t i = 0; i < M * N; ++i) { zF[i] = std::cos(static_cast<float>(i)); }

        // CPU golden (using original float values, avoiding bf16 quantization)
        std::vector<float> golden;
        GoldenRmsGatedPre(xF, wF, zF, 1e-6f, M, N, golden);

        void* xDev = nullptr;
        void* wDev = nullptr;
        void* zDev = nullptr;
        void* yDev = nullptr;
        void* workspace = nullptr;
        aclTensor* xT = nullptr;
        aclTensor* wT = nullptr;
        aclTensor* zT = nullptr;
        aclTensor* yT = nullptr;
        auto cleanup = [&]() {
            if (workspace != nullptr) { aclrtFree(workspace); workspace = nullptr; }
            DestroyTensor(xT);
            DestroyTensor(wT);
            DestroyTensor(zT);
            DestroyTensor(yT);
            FreeDevice(xDev);
            FreeDevice(wDev);
            FreeDevice(zDev);
            FreeDevice(yDev);
        };

        CHECK_RET(CreateBf16AclTensor(xF, xShape, &xDev, &xT) == 0,
                  LOG_PRINT("create x failed\n"); cleanup(); continue);
        CHECK_RET(CreateBf16AclTensor(wF, wShape, &wDev, &wT) == 0,
                  LOG_PRINT("create w failed\n"); cleanup(); continue);
        CHECK_RET(CreateBf16AclTensor(zF, xShape, &zDev, &zT) == 0,
                  LOG_PRINT("create z failed\n"); cleanup(); continue);
        // y output placeholder (device memory)
        auto yBytes = static_cast<int64_t>(M * N * sizeof(uint16_t));
        CHECK_RET(aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                  LOG_PRINT("malloc y failed\n"); cleanup(); continue);
        std::vector<int64_t> yStrides = {N, 1};
        yT = aclCreateTensor(yShape.data(), yShape.size(), aclDataType::ACL_BF16, yStrides.data(), 0,
                             aclFormat::ACL_FORMAT_ND, yShape.data(), yShape.size(), yDev);
        if (yT == nullptr) {
            LOG_PRINT("[%s] aclCreateTensor y failed\n", tc.tag);
            cleanup();
            continue;
        }

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        // bias=nullptr (no bias); group_size=-1 (single group=N); norm_before_gate=false; is_rms_norm=true
        ret = aclnnL2normGatedGetWorkspaceSize(xT, wT, nullptr, zT, 1e-6, -1, false, true, yT,
                                               &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("[%s] aclnnL2normGatedGetWorkspaceSize failed. ERROR: %d\n", tc.tag, ret);
            cleanup();
            continue;
        }

        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                LOG_PRINT("[%s] workspace malloc failed. ERROR: %d\n", tc.tag, ret);
                cleanup();
                continue;
            }
        }
        ret = aclnnL2normGated(workspace, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("[%s] aclnnL2normGated failed. ERROR: %d\n", tc.tag, ret);
            cleanup();
            continue;
        }
        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] sync failed. ERROR: %d\n", tc.tag, ret); cleanup(); continue);

        // Copy back y
        std::vector<uint16_t> yBf16(M * N);
        ret = aclrtMemcpy(yBf16.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] memcpy y failed\n", tc.tag); cleanup(); continue);

        // Compare
        float maxAbs = 0.0f;
        for (int64_t i = 0; i < M * N; ++i) {
            float a = Bf16ToFloat(yBf16[i]);
            float g = golden[i];
            float d = std::fabs(a - g);
            if (d > maxAbs) { maxAbs = d; }
        }
        if (maxAbs > worstAbs) { worstAbs = maxAbs; }
        const float tol = 2e-2f;  // bf16 realistic threshold
        bool ok = maxAbs <= tol;
        LOG_PRINT("[%s] max_abs=%.4e  %s\n", tc.tag, maxAbs, ok ? "PASS" : "FAIL");
        if (ok) { ++nPass; }

        cleanup();
    }

    LOG_PRINT("\nSummary: %d/%zu passed, worst max_abs=%.4e\n", nPass, cases.size(), worstAbs);
    LOG_PRINT("RESULT: %s\n", (nPass == static_cast<int>(cases.size())) ? "PASS" : "FAIL");

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return (nPass == static_cast<int>(cases.size())) ? 0 : 1;
}
