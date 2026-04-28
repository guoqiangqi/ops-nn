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
 * \file test_aclnn_threshold.cpp
 * \brief aclnn two-stage host program covering fp32 / fp16 / bf16
 *        with edge cases: ReLU degeneration (threshold=0, value=0),
 *        identity (threshold=-inf), and NaN input propagation.
 *
 * Reference semantic (matches CAKE kernel implementation):
 *   y[i] = (x[i] <= threshold) ? value : x[i]
 *
 * NB: NaN compares False against any predicate, so for NaN inputs
 *     mask=0 and the "keep x" branch is taken, leaving NaN in the output.
 *     This differs from torch.nn.functional.threshold which substitutes
 *     `value` for NaN; documented here as a known divergence of the CAKE
 *     pipeline output for the maintainer to weigh.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <cstring>
#include <cstdint>
#include <functional>
#include "acl/acl.h"
#include "aclnn_threshold.h"

#define CHECK_RET(cond, action)        \
    do {                                \
        if (!(cond)) {                  \
            action;                     \
        }                               \
    } while (0)

#define LOG_PRINT(msg, ...)             \
    do {                                \
        printf(msg, ##__VA_ARGS__);     \
    } while (0)

// ---------------------------------------------------------------------------
// fp16 / bf16 host conversion helpers (avoid pulling extra deps).
// ---------------------------------------------------------------------------
static uint16_t FloatToFp16Bits(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 31) & 0x1;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127;
    uint32_t mant = bits & 0x7FFFFF;
    uint16_t out;
    if (exp == 128) {                    // inf / nan
        out = static_cast<uint16_t>((sign << 15) | (0x1F << 10) | (mant ? 0x200 : 0));
    } else if (exp >= 16) {              // overflow → inf
        out = static_cast<uint16_t>((sign << 15) | (0x1F << 10));
    } else if (exp >= -14) {              // normal
        out = static_cast<uint16_t>((sign << 15) | ((exp + 15) << 10) | (mant >> 13));
    } else if (exp >= -24) {              // subnormal
        uint32_t shift = static_cast<uint32_t>(-14 - exp);
        out = static_cast<uint16_t>((sign << 15) | ((mant | 0x800000) >> (13 + shift)));
    } else {
        out = static_cast<uint16_t>(sign << 15);
    }
    return out;
}

static float Fp16BitsToFloat(uint16_t h)
{
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t fbits;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign << 31;
        } else {
            // subnormal
            int32_t e = -14;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FF;
            fbits = (sign << 31) | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        fbits = (sign << 31) | (0xFFu << 23) | (mant << 13);
    } else {
        fbits = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &fbits, sizeof(f));
    return f;
}

static uint16_t FloatToBf16Bits(float f)
{
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x7FFFFF)) {
        return static_cast<uint16_t>(bits >> 16); // NaN: keep top 16 bits
    }
    // round-to-nearest-even
    uint32_t lsb = (bits >> 16) & 0x1;
    uint32_t roundBias = 0x7FFFu + lsb;
    bits += roundBias;
    return static_cast<uint16_t>(bits >> 16);
}

static float Bf16BitsToFloat(uint16_t h)
{
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t s = 1;
    for (auto d : shape) {
        s *= d;
    }
    return s;
}

template <typename T>
static int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                            void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * static_cast<int64_t>(sizeof(T));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D failed: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// ---------------------------------------------------------------------------
// Reference: CAKE-implementation semantic.
//   (NaN <= t) is False → mask=0 → keep x → NaN preserved.
static inline float ThresholdRef(float x, float t, float v)
{
    if (std::isnan(x)) {
        return x;     // NaN preserved (CAKE LE + reversed-Select branch)
    }
    return (x <= t) ? v : x;
}

// ---------------------------------------------------------------------------
struct CaseResult {
    const char* name;
    bool passed;
    double maxAbsErr;
    int firstFailIdx;
};

template <typename HostT>
static CaseResult RunCaseGeneric(const char* name,
                                  const std::vector<int64_t>& shape,
                                  const std::vector<float>& xRef,
                                  float threshold,
                                  float value,
                                  aclDataType aclDt,
                                  aclrtStream stream,
                                  std::function<HostT(float)> floatToHost,
                                  std::function<float(HostT)> hostToFloat,
                                  double atol)
{
    CaseResult result{name, false, 0.0, -1};
    int64_t n = static_cast<int64_t>(xRef.size());

    std::vector<HostT> xHost(n);
    std::vector<HostT> yHost(n, HostT{});
    for (int64_t i = 0; i < n; i++) {
        xHost[i] = floatToHost(xRef[i]);
    }

    aclTensor *xT = nullptr, *yT = nullptr;
    void *xDev = nullptr, *yDev = nullptr;
    int ret = CreateAclTensor(xHost, shape, &xDev, aclDt, &xT);
    CHECK_RET(ret == 0, LOG_PRINT("[%s] create x failed\n", name); return result);
    ret = CreateAclTensor(yHost, shape, &yDev, aclDt, &yT);
    CHECK_RET(ret == 0, LOG_PRINT("[%s] create y failed\n", name); return result);

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus status = aclnnThresholdGetWorkspaceSize(xT, threshold, value, yT, &wsSize, &executor);
    CHECK_RET(status == ACL_SUCCESS,
              LOG_PRINT("[%s] aclnnThresholdGetWorkspaceSize failed: %d\n", name, status); return result);

    void* wsAddr = nullptr;
    if (wsSize > 0) {
        ret = aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] alloc ws failed: %d\n", name, ret); return result);
    }

    status = aclnnThreshold(wsAddr, wsSize, executor, stream);
    CHECK_RET(status == ACL_SUCCESS,
              LOG_PRINT("[%s] aclnnThreshold failed: %d\n", name, status); return result);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] sync failed: %d\n", name, ret); return result);

    std::vector<HostT> outHost(n);
    ret = aclrtMemcpy(outHost.data(), n * sizeof(HostT), yDev, n * sizeof(HostT), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] D2H failed: %d\n", name, ret); return result);

    bool allOk = true;
    double maxErr = 0.0;
    int firstFail = -1;
    for (int64_t i = 0; i < n; i++) {
        float ref = ThresholdRef(xRef[i], threshold, value);
        float got = hostToFloat(outHost[i]);
        if (std::isnan(ref)) {
            // For NaN ref expect output is also NaN.
            if (!std::isnan(got)) {
                allOk = false;
                if (firstFail < 0) firstFail = static_cast<int>(i);
            }
            continue;
        }
        if (std::isnan(got)) {
            allOk = false;
            if (firstFail < 0) firstFail = static_cast<int>(i);
            continue;
        }
        double err = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
        if (err > maxErr) {
            maxErr = err;
        }
        if (err > atol) {
            allOk = false;
            if (firstFail < 0) firstFail = static_cast<int>(i);
        }
    }

    aclDestroyTensor(xT);
    aclDestroyTensor(yT);
    aclrtFree(xDev);
    aclrtFree(yDev);
    if (wsSize > 0) {
        aclrtFree(wsAddr);
    }

    result.passed = allOk;
    result.maxAbsErr = maxErr;
    result.firstFailIdx = firstFail;
    return result;
}

// ---------------------------------------------------------------------------
static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init failed\n"); return -1);

    const float NEG_INF = -std::numeric_limits<float>::infinity();
    const float NAN_F = std::numeric_limits<float>::quiet_NaN();

    auto fp32ToHost = std::function<float(float)>([](float f){ return f; });
    auto fp32FromHost = std::function<float(float)>([](float f){ return f; });
    auto fp16ToHost = std::function<uint16_t(float)>(&FloatToFp16Bits);
    auto fp16FromHost = std::function<float(uint16_t)>(&Fp16BitsToFloat);
    auto bf16ToHost = std::function<uint16_t(float)>(&FloatToBf16Bits);
    auto bf16FromHost = std::function<float(uint16_t)>(&Bf16BitsToFloat);

    std::vector<CaseResult> all;

    // Mid-range input shared across dtype runs.
    std::vector<float> xMid = {-3.5f, -1.0f, -0.25f, 0.0f, 0.25f, 1.0f, 3.5f, 7.0f};
    std::vector<int64_t> shape8 = {8};

    // Case 1: fp32 base, threshold=1.0, value=-1.0
    all.push_back(RunCaseGeneric<float>("fp32_base", shape8, xMid, 1.0f, -1.0f,
                                          ACL_FLOAT, stream, fp32ToHost, fp32FromHost, 1e-6));

    // Case 2: fp32 ReLU degeneration, threshold=0, value=0.
    all.push_back(RunCaseGeneric<float>("fp32_relu_degeneration", shape8, xMid, 0.0f, 0.0f,
                                          ACL_FLOAT, stream, fp32ToHost, fp32FromHost, 1e-6));

    // Case 3: fp32 identity, threshold=-inf (no element <= -inf, so y = x).
    all.push_back(RunCaseGeneric<float>("fp32_identity_neg_inf", shape8, xMid, NEG_INF, 999.0f,
                                          ACL_FLOAT, stream, fp32ToHost, fp32FromHost, 1e-6));

    // Case 4: fp32 with NaN input, threshold=0, value=-1.
    {
        std::vector<float> xNan = {NAN_F, -2.0f, 0.0f, 2.0f};
        all.push_back(RunCaseGeneric<float>("fp32_nan", {4}, xNan, 0.0f, -1.0f,
                                              ACL_FLOAT, stream, fp32ToHost, fp32FromHost, 1e-6));
    }

    // Case 5: fp32 multi-core (100k elements) with sweep input.
    {
        const int N = 100000;
        std::vector<float> xLarge(N);
        for (int i = 0; i < N; i++) {
            xLarge[i] = static_cast<float>(i % 200) * 0.1f - 10.0f;
        }
        all.push_back(RunCaseGeneric<float>("fp32_large_multicore", {N}, xLarge, 0.5f, -2.0f,
                                              ACL_FLOAT, stream, fp32ToHost, fp32FromHost, 1e-6));
    }

    // Case 6: fp16 base.
    all.push_back(RunCaseGeneric<uint16_t>("fp16_base", shape8, xMid, 1.0f, -1.0f,
                                             ACL_FLOAT16, stream, fp16ToHost, fp16FromHost, 5e-3));

    // Case 7: fp16 ReLU degeneration.
    all.push_back(RunCaseGeneric<uint16_t>("fp16_relu_degeneration", shape8, xMid, 0.0f, 0.0f,
                                             ACL_FLOAT16, stream, fp16ToHost, fp16FromHost, 5e-3));

    // Case 8: bf16 base.
    all.push_back(RunCaseGeneric<uint16_t>("bf16_base", shape8, xMid, 1.0f, -1.0f,
                                             ACL_BF16, stream, bf16ToHost, bf16FromHost, 1e-2));

    // Case 9: bf16 ReLU degeneration (round-to-nearest-even bf16 introduces
    //          slightly larger atol than fp16 due to 7-bit mantissa).
    all.push_back(RunCaseGeneric<uint16_t>("bf16_relu_degeneration", shape8, xMid, 0.0f, 0.0f,
                                             ACL_BF16, stream, bf16ToHost, bf16FromHost, 1e-2));

    // Case 10: small non-aligned shape (tail handling).
    {
        std::vector<float> xSeven = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
        all.push_back(RunCaseGeneric<float>("fp32_unaligned_7", {7}, xSeven, 0.5f, -1.0f,
                                              ACL_FLOAT, stream, fp32ToHost, fp32FromHost, 1e-6));
    }

    int passCount = 0;
    LOG_PRINT("\n=================== Threshold aclnn results ===================\n");
    for (const auto& r : all) {
        LOG_PRINT("[%s] %-7s  max_err=%.3e", r.passed ? "PASS" : "FAIL", r.name, r.maxAbsErr);
        if (!r.passed) {
            LOG_PRINT("  first_fail_idx=%d", r.firstFailIdx);
        }
        LOG_PRINT("\n");
        if (r.passed) {
            passCount++;
        }
    }
    LOG_PRINT("================================================================\n");
    LOG_PRINT("PASSED %d / %d cases\n", passCount, static_cast<int>(all.size()));

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return passCount == static_cast<int>(all.size()) ? 0 : 1;
}
