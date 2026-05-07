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

/*!
 * \file test_aclnn_in_training_update_grad.cpp
 * \brief INTrainingUpdateGrad aclnn 两段式调用 + 多用例自动验证。
 *
 * 算子语义（与 toolkit op_proto/inc/reduce_ops.h:1270 REG_OP(INTrainingUpdateGrad) 对齐）：
 *     inv_std   = 1 / sqrt(variance + 1e-6)            // EPSLON 硬编码
 *     x_norm    = (x - mean) * inv_std
 *     res_gamma = sum_{h,w}(dy * x_norm)               // per (n, c) keep-dim
 *     res_beta  = sum_{h,w}(dy)                        // per (n, c) keep-dim
 *
 * 两个 dtype 注册变体 (def.cpp)：
 *     v0: dy/x = fp32, variance/mean/res_gamma/res_beta = fp32
 *     v1: dy/x = fp16, variance/mean/res_gamma/res_beta = fp32
 *
 * 测试矩阵覆盖：
 *   - fp32 单 tile (rowSize <= MAX_TILE_SIZE=4096)
 *   - fp32 多 tile (rowSize > 4096)
 *   - fp16 单 tile（验证 widening Cast 路径）
 *   - 非对齐 shape (尾块 padding)
 *   - 小 shape (单核单行)
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnn_in_training_update_grad.h"

#define CHECK_RET(cond, action) do { if (!(cond)) { action; } } while (0)
#define LOG_PRINT(msg, ...) do { printf(msg, ##__VA_ARGS__); } while (0)

constexpr float EPSLON = 1e-6f;

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t s = 1;
    for (auto d : shape) { s *= d; }
    return s;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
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
                           void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc fail %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D fail %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// CCE-toolchain-friendly fp16 helpers (mirror Threshold INT5 style; we don't depend on
// Ascend's halfdt header from a host-side test binary, so use ieee 754 binary16 bitops).
static uint16_t Float32ToFloat16(float v)
{
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exp  = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) { return static_cast<uint16_t>(sign); }
        mant = (mant | 0x800000U) >> (1 - exp);
        return static_cast<uint16_t>(sign | (mant >> 13));
    }
    if (exp >= 31) { return static_cast<uint16_t>(sign | 0x7C00U); }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static float Float16ToFloat32(uint16_t h)
{
    uint32_t sign = (h & 0x8000U) << 16;
    uint32_t exp  = (h & 0x7C00U) >> 10;
    uint32_t mant = (h & 0x03FFU);
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal -> normalize
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x0400U) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((mant & 0x03FFU) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

// CPU reference: per (n, c) reduce -> res_gamma, res_beta. Compute always in fp64
// so the host golden is dtype-agnostic.
static void CpuRef(const std::vector<float>& dy, const std::vector<float>& x,
                   const std::vector<float>& var, const std::vector<float>& mean,
                   int N, int C, int H, int W,
                   std::vector<float>& outRg, std::vector<float>& outRb)
{
    int rows = N * C;
    int rowSize = H * W;
    outRg.assign(rows, 0.0f);
    outRb.assign(rows, 0.0f);
    for (int r = 0; r < rows; ++r) {
        double inv = 1.0 / std::sqrt(static_cast<double>(var[r]) + EPSLON);
        double m = static_cast<double>(mean[r]);
        double sumG = 0.0;
        double sumB = 0.0;
        for (int k = 0; k < rowSize; ++k) {
            double xv = static_cast<double>(x[r * rowSize + k]);
            double dv = static_cast<double>(dy[r * rowSize + k]);
            double xn = (xv - m) * inv;
            sumG += dv * xn;
            sumB += dv;
        }
        outRg[r] = static_cast<float>(sumG);
        outRb[r] = static_cast<float>(sumB);
    }
}

struct TestCase {
    const char* name;
    int N, C, H, W;
    bool fp16;
    float tolRg;
    float tolRb;
};

static int RunCase(const TestCase& tc, aclrtStream stream, int& passed, float& globalMaxErr)
{
    int rows = tc.N * tc.C;
    int rowSize = tc.H * tc.W;
    int64_t total = static_cast<int64_t>(rows) * rowSize;

    std::vector<int64_t> dxShape  = {tc.N, tc.C, tc.H, tc.W};
    std::vector<int64_t> redShape = {tc.N, tc.C, 1, 1};

    // Fixed seed per-case to make cannsim runs deterministic.
    std::srand(0x1234U + static_cast<unsigned>(tc.N * 31 + tc.C * 17 + tc.H * 7 + tc.W));

    std::vector<float> dyFp32(total), xFp32(total);
    for (int64_t i = 0; i < total; ++i) {
        dyFp32[i] = static_cast<float>((std::rand() % 2000 - 1000)) / 1000.0f;   // [-1, 1]
        xFp32[i]  = static_cast<float>((std::rand() % 4000 - 2000)) / 1000.0f;   // [-2, 2]
    }
    std::vector<float> varFp32(rows), meanFp32(rows);
    for (int r = 0; r < rows; ++r) {
        varFp32[r]  = 0.1f + 0.5f * (static_cast<float>(std::rand() % 1000) / 1000.0f);  // [0.1, 0.6]
        meanFp32[r] = -0.5f + (static_cast<float>(std::rand() % 1000) / 1000.0f);        // [-0.5, 0.5]
    }

    std::vector<float> refRg, refRb;
    if (tc.fp16) {
        // Quantize dy/x to fp16 then back to fp32 — golden must reflect the inputs the kernel sees.
        std::vector<float> dyRound(total), xRound(total);
        for (int64_t i = 0; i < total; ++i) {
            dyRound[i] = Float16ToFloat32(Float32ToFloat16(dyFp32[i]));
            xRound[i]  = Float16ToFloat32(Float32ToFloat16(xFp32[i]));
        }
        CpuRef(dyRound, xRound, varFp32, meanFp32, tc.N, tc.C, tc.H, tc.W, refRg, refRb);
    } else {
        CpuRef(dyFp32, xFp32, varFp32, meanFp32, tc.N, tc.C, tc.H, tc.W, refRg, refRb);
    }

    // Device tensors. Inputs dy/x respect dtype; var/mean/outputs always fp32.
    void *dyDev = nullptr,  *xDev = nullptr;
    void *varDev = nullptr, *meanDev = nullptr;
    void *rgDev = nullptr,  *rbDev = nullptr;
    aclTensor *dyT = nullptr,  *xT = nullptr;
    aclTensor *varT = nullptr, *meanT = nullptr;
    aclTensor *rgT = nullptr,  *rbT = nullptr;

    int ret = 0;
    if (tc.fp16) {
        std::vector<uint16_t> dyHalf(total), xHalf(total);
        for (int64_t i = 0; i < total; ++i) {
            dyHalf[i] = Float32ToFloat16(dyFp32[i]);
            xHalf[i]  = Float32ToFloat16(xFp32[i]);
        }
        ret |= CreateAclTensor(dyHalf, dxShape, &dyDev, ACL_FLOAT16, &dyT);
        ret |= CreateAclTensor(xHalf,  dxShape, &xDev,  ACL_FLOAT16, &xT);
    } else {
        ret |= CreateAclTensor(dyFp32, dxShape, &dyDev, ACL_FLOAT, &dyT);
        ret |= CreateAclTensor(xFp32,  dxShape, &xDev,  ACL_FLOAT, &xT);
    }
    ret |= CreateAclTensor(varFp32,  redShape, &varDev,  ACL_FLOAT, &varT);
    ret |= CreateAclTensor(meanFp32, redShape, &meanDev, ACL_FLOAT, &meanT);

    std::vector<float> rgInit(rows, 0.0f), rbInit(rows, 0.0f);
    ret |= CreateAclTensor(rgInit, redShape, &rgDev, ACL_FLOAT, &rgT);
    ret |= CreateAclTensor(rbInit, redShape, &rbDev, ACL_FLOAT, &rbT);
    CHECK_RET(ret == 0, LOG_PRINT("[%s] CreateAclTensor fail\n", tc.name); return 1);

    uint64_t wsSize = 0;
    aclOpExecutor* exe = nullptr;
    auto retAcl = aclnnINTrainingUpdateGradGetWorkspaceSize(
        dyT, xT, varT, meanT, rgT, rbT, &wsSize, &exe);
    CHECK_RET(retAcl == ACL_SUCCESS,
              LOG_PRINT("[%s] GetWS fail %d\n", tc.name, retAcl); return 1);

    void* wsAddr = nullptr;
    if (wsSize > 0) {
        retAcl = aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(retAcl == ACL_SUCCESS,
                  LOG_PRINT("[%s] alloc ws fail %d\n", tc.name, retAcl); return 1);
    }

    retAcl = aclnnINTrainingUpdateGrad(wsAddr, wsSize, exe, stream);
    CHECK_RET(retAcl == ACL_SUCCESS,
              LOG_PRINT("[%s] Exec fail %d\n", tc.name, retAcl); return 1);
    aclrtSynchronizeStream(stream);

    std::vector<float> rgOut(rows, 0.0f), rbOut(rows, 0.0f);
    aclrtMemcpy(rgOut.data(), rows * sizeof(float), rgDev, rows * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(rbOut.data(), rows * sizeof(float), rbDev, rows * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);

    float maxRelRg = 0.0f, maxRelRb = 0.0f;
    for (int r = 0; r < rows; ++r) {
        float refG = refRg[r];
        float refB = refRb[r];
        float relG = std::fabs(rgOut[r] - refG) / (std::fabs(refG) + 1e-6f);
        float relB = std::fabs(rbOut[r] - refB) / (std::fabs(refB) + 1e-6f);
        if (relG > maxRelRg) { maxRelRg = relG; }
        if (relB > maxRelRb) { maxRelRb = relB; }
    }
    bool pass = (maxRelRg < tc.tolRg) && (maxRelRb < tc.tolRb);
    if (pass) { passed++; }
    if (maxRelRg > globalMaxErr) { globalMaxErr = maxRelRg; }
    if (maxRelRb > globalMaxErr) { globalMaxErr = maxRelRb; }

    LOG_PRINT("[%s %s] (%d,%d,%d,%d) %s rg_rel=%.3e rb_rel=%.3e tol_rg=%.1e tol_rb=%.1e\n",
              pass ? "PASS" : "FAIL", tc.name,
              tc.N, tc.C, tc.H, tc.W, tc.fp16 ? "fp16" : "fp32",
              maxRelRg, maxRelRb, tc.tolRg, tc.tolRb);

    aclDestroyTensor(dyT);  aclDestroyTensor(xT);
    aclDestroyTensor(varT); aclDestroyTensor(meanT);
    aclDestroyTensor(rgT);  aclDestroyTensor(rbT);
    aclrtFree(dyDev);  aclrtFree(xDev);
    aclrtFree(varDev); aclrtFree(meanDev);
    aclrtFree(rgDev);  aclrtFree(rbDev);
    if (wsSize > 0) { aclrtFree(wsAddr); }
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    if (Init(deviceId, &stream) != 0) { return -1; }

    std::vector<TestCase> cases = {
        // name              N  C  H  W   fp16  tol_rg   tol_rb
        {"tiny_fp32",        1, 4,  2,  2, false, 1e-4f,  1e-4f},
        {"small_fp32",       2, 8,  4,  4, false, 1e-4f,  1e-4f},
        {"unet_fp32",        2, 16, 32, 32, false, 1e-3f, 1e-3f},
        {"large_hw_fp32",    1, 8,  64, 64, false, 1e-3f, 1e-3f},
        {"multi_tile_fp32",  1, 4,  80, 80, false, 1e-3f, 1e-3f},
        {"non_aligned_fp32", 2, 7,  17, 13, false, 1e-3f, 1e-3f},
        {"small_fp16",       2, 8,  4,  4, true,  5e-3f,  5e-3f},
        {"unet_fp16",        2, 16, 16, 16, true, 5e-2f,  5e-2f},
        {"non_aligned_fp16", 3, 7,  9,  11, true, 5e-2f,  5e-2f},
    };

    int passed = 0;
    float globalMaxErr = 0.0f;
    for (const auto& c : cases) { (void)RunCase(c, stream, passed, globalMaxErr); }

    LOG_PRINT("\n==== SUMMARY ====\n");
    LOG_PRINT("Passed: %d / %zu\n", passed, cases.size());
    LOG_PRINT("Global max rel_err: %.6e\n", globalMaxErr);
    LOG_PRINT("Result: %s\n", passed == static_cast<int>(cases.size()) ? "ALL PASSED" : "FAILURES");

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return passed == static_cast<int>(cases.size()) ? 0 : 1;
}
