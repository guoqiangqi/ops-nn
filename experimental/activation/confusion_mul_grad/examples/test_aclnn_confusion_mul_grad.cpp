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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnn_confusion_mul_grad.h"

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

// ----- fp16 helpers (IEEE 754 half) -----
static uint16_t F32ToF16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x & 0x7FFFFFu);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        if (mant & 0x1000u) mant += 0x2000u;
        return (uint16_t)(sign | (mant >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (mant & 0x1000u) {
        mant += 0x2000u;
        if (mant & 0x800000u) { mant = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}
static float F16ToF32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {
            while (!(mant & 0x400u)) { mant <<= 1; exp--; }
            exp++; mant &= 0x3FFu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    std::vector<int64_t> axes;
    bool keepDims;
    aclDataType dtype;     // ACL_FLOAT or ACL_FLOAT16
    float tol;
};

static int RunCase(const TestCase& tc, aclrtStream stream, int& passed, float& globalMaxErr) {
    int64_t total = GetShapeSize(tc.shape);

    // Generate fp32 reference inputs
    std::srand(42);
    std::vector<float> a32(total), b32(total), c32(total);
    for (int64_t i = 0; i < total; i++) {
        a32[i] = (float)((std::rand() % 2000 - 1000)) / 200.0f;
        b32[i] = (float)((std::rand() % 2000 - 1000)) / 250.0f;
        c32[i] = (float)((std::rand() % 2000 - 1000)) / 300.0f;
    }

    // CPU reference for output0 = input0 * input1
    std::vector<float> ref(total);
    for (int64_t i = 0; i < total; i++) {
        ref[i] = a32[i] * b32[i];
    }

    // Build dtype-specific host buffers
    void *aDev = nullptr, *bDev = nullptr, *cDev = nullptr;
    void *o0Dev = nullptr, *o1Dev = nullptr;
    aclTensor *aT = nullptr, *bT = nullptr, *cT = nullptr;
    aclTensor *o0T = nullptr, *o1T = nullptr;

    int ret = 0;
    if (tc.dtype == ACL_FLOAT) {
        std::vector<float> o0(total, 0.0f);
        ret = CreateAclTensor(a32, tc.shape, &aDev, ACL_FLOAT, &aT);
        ret = CreateAclTensor(b32, tc.shape, &bDev, ACL_FLOAT, &bT);
        ret = CreateAclTensor(c32, tc.shape, &cDev, ACL_FLOAT, &cT);
        ret = CreateAclTensor(o0,  tc.shape, &o0Dev, ACL_FLOAT, &o0T);
        std::vector<float> o1(1, 0.0f);
        std::vector<int64_t> o1Shape = {1};
        ret = CreateAclTensor(o1, o1Shape, &o1Dev, ACL_FLOAT, &o1T);
    } else {
        std::vector<uint16_t> a16(total), b16(total), c16(total), o0(total, 0);
        for (int64_t i = 0; i < total; i++) {
            a16[i] = F32ToF16(a32[i]);
            b16[i] = F32ToF16(b32[i]);
            c16[i] = F32ToF16(c32[i]);
        }
        ret = CreateAclTensor(a16, tc.shape, &aDev, ACL_FLOAT16, &aT);
        ret = CreateAclTensor(b16, tc.shape, &bDev, ACL_FLOAT16, &bT);
        ret = CreateAclTensor(c16, tc.shape, &cDev, ACL_FLOAT16, &cT);
        ret = CreateAclTensor(o0,  tc.shape, &o0Dev, ACL_FLOAT16, &o0T);
        std::vector<uint16_t> o1(1, 0);
        std::vector<int64_t> o1Shape = {1};
        ret = CreateAclTensor(o1, o1Shape, &o1Dev, ACL_FLOAT16, &o1T);
    }

    aclIntArray* axes = nullptr;
    if (!tc.axes.empty()) {
        axes = aclCreateIntArray(tc.axes.data(), tc.axes.size());
    }

    uint64_t wsSize = 0;
    aclOpExecutor* exe = nullptr;
    ret = aclnnConfusionMulGradGetWorkspaceSize(aT, bT, cT, axes, tc.keepDims,
                                                o0T, o1T, &wsSize, &exe);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] GetWS fail %d\n", tc.name, ret); return ret);

    void* wsAddr = nullptr;
    if (wsSize > 0) aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnConfusionMulGrad(wsAddr, wsSize, exe, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] Exec fail %d\n", tc.name, ret); return ret);
    aclrtSynchronizeStream(stream);

    // Read back output0 and compare to CPU reference
    std::vector<float> got(total);
    if (tc.dtype == ACL_FLOAT) {
        aclrtMemcpy(got.data(), total * sizeof(float),
                    o0Dev, total * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST);
    } else {
        std::vector<uint16_t> got16(total);
        aclrtMemcpy(got16.data(), total * sizeof(uint16_t),
                    o0Dev, total * sizeof(uint16_t),
                    ACL_MEMCPY_DEVICE_TO_HOST);
        for (int64_t i = 0; i < total; i++) got[i] = F16ToF32(got16[i]);
    }

    float maxErr = 0.0f;
    for (int64_t i = 0; i < total; i++) {
        float e = std::fabs(got[i] - ref[i]);
        if (e > maxErr) maxErr = e;
    }
    bool pass = maxErr <= tc.tol;
    if (pass) passed++;
    if (maxErr > globalMaxErr) globalMaxErr = maxErr;

    const char* dtypeName = (tc.dtype == ACL_FLOAT) ? "fp32" : "fp16";
    LOG_PRINT("[%s %s] dtype=%s total=%lld  max_err=%.3e  tol=%.3e  axes=[",
              pass ? "PASS" : "FAIL", tc.name, dtypeName, (long long)total, maxErr, tc.tol);
    for (size_t i = 0; i < tc.axes.size(); i++) {
        LOG_PRINT("%s%lld", i == 0 ? "" : ",", (long long)tc.axes[i]);
    }
    LOG_PRINT("] keepDims=%d\n", tc.keepDims ? 1 : 0);

    if (axes) aclDestroyIntArray(axes);
    aclDestroyTensor(aT); aclDestroyTensor(bT); aclDestroyTensor(cT);
    aclDestroyTensor(o0T); aclDestroyTensor(o1T);
    aclrtFree(aDev); aclrtFree(bDev); aclrtFree(cDev);
    aclrtFree(o0Dev); aclrtFree(o1Dev);
    if (wsSize > 0) aclrtFree(wsAddr);
    return 0;
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    if (Init(deviceId, &stream) != 0) return -1;

    std::vector<TestCase> cases = {
        {"small_4x4_fp32",     {4, 4},      {-1},   false, ACL_FLOAT,   1e-5f},
        {"vec_64_fp32",        {64},        {0},    false, ACL_FLOAT,   1e-5f},
        {"non_aligned_3x17",   {3, 17},     {-1},   true,  ACL_FLOAT,   1e-5f},
        {"3d_2x8x16_fp32",     {2, 8, 16},  {0, 2}, false, ACL_FLOAT,   1e-5f},
        {"large_1024_fp32",    {1024},      {-1},   false, ACL_FLOAT,   1e-5f},
        {"small_4x4_fp16",     {4, 4},      {-1},   false, ACL_FLOAT16, 2e-2f},
        {"vec_64_fp16",        {64},        {0},    false, ACL_FLOAT16, 2e-2f},
        {"non_aligned_3x17_fp16", {3, 17},  {-1},   true,  ACL_FLOAT16, 2e-2f},
        {"large_1024_fp16",    {1024},      {-1},   false, ACL_FLOAT16, 2e-2f},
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
