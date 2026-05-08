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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
/**
 * @file test_aclnn_lars_v2_update.cpp
 * @brief LarsV2Update aclnn two-phase invocation example with CPU golden.
 *
 * dtype matrix: fp32 only (op_host/lars_v2_update_def.cpp declares
 * only ge::DT_FLOAT for every input/output).
 *
 * Cases follow api_description.md §8 (test plan) with sizes scaled down for
 * sim-friendly runtime. For each case:
 *   wn   = sqrt(w_square_sum)
 *   gn   = sqrt(g_square_sum)
 *   coef = (wn == 0 || gn == 0) ? 1
 *        : eta * wn / (gn + weight_decay * wn + epsilon)
 *   if use_clip: coef = clamp(coef / lr, 0, 1)
 *   y[i] = coef * (g[i] + weight_decay * w[i])
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <limits>

#include "acl/acl.h"
#include "aclnn_lars_v2_update.h"

#define CHECK_RET(cond, action) do { if (!(cond)) { action; } } while (0)
#define LOG_PRINT(msg, ...) do { printf(msg, ##__VA_ARGS__); } while (0)

static int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

static int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit fail %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice fail %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream fail %d\n", ret); return ret);
    return 0;
}

template <typename T>
static int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                           void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc fail %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy fail %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = (int64_t)shape.size() - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// CPU reference: LARS gradient rescaling stage 2.
static void CpuLarsV2Update(const std::vector<float>& w, const std::vector<float>& g,
                            float wss, float gss, float wd, float lr,
                            float eta, float epsilon, bool useClip,
                            std::vector<float>& yOut) {
    float wn = std::sqrt(wss);
    float gn = std::sqrt(gss);
    float coef;
    if (wn == 0.0f || gn == 0.0f) {
        coef = 1.0f;
    } else {
        coef = eta * wn / (gn + wd * wn + epsilon);
        if (useClip) {
            float c = (lr != 0.0f) ? (coef / lr) : 0.0f;
            if (c < 0.0f) c = 0.0f;
            if (c > 1.0f) c = 1.0f;
            coef = c;
        }
    }
    yOut.resize(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        yOut[i] = coef * (g[i] + wd * w[i]);
    }
}

struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    float wd;       // weight_decay
    float lr;       // learning_rate
    float eta;      // hyperpara
    float epsilon;
    bool  useClip;
    bool  forceZeroW;  // override w to all zeros (zero_w bypass)
    bool  forceZeroG;  // override g to all zeros (zero_g bypass)
    float scaleW;
    float scaleG;
    float tol;
};

static int RunCase(const TestCase& tc, aclrtStream stream, int& passed, float& globalMaxErr) {
    int64_t numel = GetShapeSize(tc.shape);
    std::vector<int64_t> scalarShape = {1};

    // Deterministic data: linear ramp scaled per case.
    std::vector<float> wHost(numel), gHost(numel);
    for (int64_t i = 0; i < numel; ++i) {
        wHost[i] = tc.forceZeroW ? 0.0f : tc.scaleW * (((float)((i * 13) % 199) - 99.0f) / 100.0f);
        gHost[i] = tc.forceZeroG ? 0.0f : tc.scaleG * (((float)((i * 7)  % 211) - 105.0f) / 100.0f);
    }

    float wss = 0.0f, gss = 0.0f;
    for (int64_t i = 0; i < numel; ++i) {
        wss += wHost[i] * wHost[i];
        gss += gHost[i] * gHost[i];
    }
    std::vector<float> wssVec{wss}, gssVec{gss}, wdVec{tc.wd}, lrVec{tc.lr};
    std::vector<float> yHost(numel, 0.0f);

    std::vector<float> golden;
    CpuLarsV2Update(wHost, gHost, wss, gss, tc.wd, tc.lr,
                    tc.eta, tc.epsilon, tc.useClip, golden);

    void *wDev = nullptr, *gDev = nullptr, *yDev = nullptr;
    void *wssDev = nullptr, *gssDev = nullptr, *wdDev = nullptr, *lrDev = nullptr;
    aclTensor *wT = nullptr, *gT = nullptr, *yT = nullptr;
    aclTensor *wssT = nullptr, *gssT = nullptr, *wdT = nullptr, *lrT = nullptr;

    CreateAclTensor(wHost,   tc.shape,    &wDev,   ACL_FLOAT, &wT);
    CreateAclTensor(gHost,   tc.shape,    &gDev,   ACL_FLOAT, &gT);
    CreateAclTensor(yHost,   tc.shape,    &yDev,   ACL_FLOAT, &yT);
    CreateAclTensor(wssVec,  scalarShape, &wssDev, ACL_FLOAT, &wssT);
    CreateAclTensor(gssVec,  scalarShape, &gssDev, ACL_FLOAT, &gssT);
    CreateAclTensor(wdVec,   scalarShape, &wdDev,  ACL_FLOAT, &wdT);
    CreateAclTensor(lrVec,   scalarShape, &lrDev,  ACL_FLOAT, &lrT);

    uint64_t wsSize = 0;
    aclOpExecutor* exe = nullptr;
    auto ret = aclnnLarsV2UpdateGetWorkspaceSize(
        wT, gT, wssT, gssT, wdT, lrT,
        (double)tc.eta, (double)tc.epsilon, tc.useClip,
        yT, &wsSize, &exe);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] GetWS fail %d\n", tc.name, ret); return ret);

    void* wsAddr = nullptr;
    if (wsSize > 0) aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnLarsV2Update(wsAddr, wsSize, exe, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] Exec fail %d\n", tc.name, ret); return ret);
    aclrtSynchronizeStream(stream);

    std::vector<float> result(numel);
    aclrtMemcpy(result.data(), numel * sizeof(float), yDev,
                numel * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    float maxErr = 0.0f;
    for (int64_t i = 0; i < numel; ++i) {
        float e = std::fabs(result[i] - golden[i]);
        if (e > maxErr) maxErr = e;
    }
    bool pass = maxErr < tc.tol;
    if (pass) passed++;
    if (maxErr > globalMaxErr) globalMaxErr = maxErr;
    LOG_PRINT("[%s %s] numel=%lld wd=%.1e lr=%.1e eta=%.1e use_clip=%d  max_err=%.3e  tol=%.3e\n",
              pass ? "PASS" : "FAIL", tc.name, (long long)numel,
              tc.wd, tc.lr, tc.eta, tc.useClip ? 1 : 0, maxErr, tc.tol);

    aclDestroyTensor(wT);  aclDestroyTensor(gT);  aclDestroyTensor(yT);
    aclDestroyTensor(wssT); aclDestroyTensor(gssT);
    aclDestroyTensor(wdT); aclDestroyTensor(lrT);
    aclrtFree(wDev);  aclrtFree(gDev);  aclrtFree(yDev);
    aclrtFree(wssDev); aclrtFree(gssDev);
    aclrtFree(wdDev); aclrtFree(lrDev);
    if (wsSize > 0) aclrtFree(wsAddr);
    return 0;
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    if (Init(deviceId, &stream) != 0) return -1;

    // api_description.md §8 test plan, downsampled for sim runtime.
    // shape, weight_decay, lr, eta=hyperpara, epsilon, use_clip.
    std::vector<TestCase> cases = {
        // tiny boundary
        {"tiny_4",        {4},          1e-4f, 1.0f, 1e-3f, 1e-5f, false, false, false, 1.0f, 1.0f, 1e-5f},
        // small shape that fits a single tile
        {"small_1d_64",   {64},         1e-4f, 1.0f, 1e-3f, 1e-5f, false, false, false, 1.0f, 1.0f, 1e-5f},
        // 2-d shape, multi tile per core
        {"shape_2d_4x16", {4, 16},      1e-4f, 1.0f, 1e-3f, 1e-5f, false, false, false, 1.0f, 1.0f, 1e-5f},
        // medium 1k for multi-core split
        {"medium_1024",   {1024},       1e-4f, 1.0f, 1e-3f, 1e-5f, false, false, false, 1.0f, 1.0f, 1e-4f},
        // wd_zero: weight_decay=0 path (Add term = g only)
        {"wd_zero",       {1024},       0.0f,  1.0f, 1e-3f, 1e-5f, false, false, false, 1.0f, 1.0f, 1e-4f},
        // very_small_g: gn << wn -> coef large
        {"very_small_g",  {1024},       1e-4f, 1.0f, 1e-3f, 1e-5f, false, false, false, 1.0f, 1e-3f, 1e-3f},
        // very_small_w: wn << gn -> coef tiny
        {"very_small_w",  {1024},       1e-4f, 1.0f, 1e-3f, 1e-5f, false, false, false, 1e-3f, 1.0f, 1e-5f},
        // safety bypass: zero w -> coef = 1
        {"zero_w",        {1024},       1e-4f, 1.0f, 1e-3f, 1e-5f, false, true,  false, 1.0f, 1.0f, 1e-5f},
        // safety bypass: zero g -> coef = 1
        {"zero_g",        {1024},       1e-4f, 1.0f, 1e-3f, 1e-5f, false, false, true,  1.0f, 1.0f, 1e-5f},
        // with_clip: coef/lr clipped to [0, 1]; lr=1.0 makes clipped path numerically equivalent to clamp(coef, 0, 1)
        {"with_clip",     {1024},       1e-4f, 1.0f, 1e-2f, 1e-5f, true,  false, false, 1.0f, 1.0f, 1e-4f},
    };

    int passed = 0;
    float globalMaxErr = 0.0f;
    for (const auto& c : cases) RunCase(c, stream, passed, globalMaxErr);

    LOG_PRINT("\n==== SUMMARY ====\n");
    LOG_PRINT("Passed: %d / %zu\n", passed, cases.size());
    LOG_PRINT("Global max_err: %.6e\n", globalMaxErr);
    LOG_PRINT("Result: %s\n", passed == (int)cases.size() ? "ALL PASSED" : "FAILURES");

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return passed == (int)cases.size() ? 0 : 1;
}
