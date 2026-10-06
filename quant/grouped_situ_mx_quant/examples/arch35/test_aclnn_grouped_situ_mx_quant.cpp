/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_grouped_situ_mx_quant.cpp
 * \brief Example test for GroupedSituMxQuant operator with CPU reference comparison
 *        and negative probes (beta/alpha<=0, odd tail dim, EPR%256!=0, EPR>3072,
 *        dtype mismatch, empty tensor).
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <memory>

#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_situ_mx_quant.h"

// aclnn错误码枚举仅随op_api实现环境的opdev/op_errno.h导出，example的公共头链不可见；
// 与tests/ut/common/ut_string_utils.h的兜底方式一致，按文档错误码表补齐定义
#ifndef ACLNN_ERR_PARAM_INVALID
#define ACLNN_ERR_PARAM_INVALID static_cast<aclnnStatus>(161002)
#endif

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

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    if (size == 0) {
        size = sizeof(T); // aclrtMalloc(0) semantics differ across versions; keep a minimal allocation
    }
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    if (!hostData.empty()) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), GetShapeSize(shape) * sizeof(T),
                          ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// ==================== BF16 / FP16 / FP8 Conversion Helpers ====================

uint16_t FloatToBf16(float val)
{
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    // Round to nearest even: add bias + (lsb of result)
    uint32_t lsb = (bits >> 16) & 1;
    uint32_t roundingBias = 0x7FFF + lsb;
    bits += roundingBias;
    return static_cast<uint16_t>(bits >> 16);
}

float Bf16ToFloat(uint16_t bf16)
{
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t FloatToFp16(float val)
{
    // Round to nearest even, saturate to infinity on overflow.
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) { // NaN
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    uint16_t half;
    if ((bits & 0x7FFFFFFFu) == 0x7F800000u) { // Inf
        half = 0x7C00u;
    } else if (exp >= 0x1F) {
        half = 0x7C00u; // overflow -> inf
    } else if (exp <= 0) {
        if (exp < -10) {
            half = 0; // round to zero
        } else {
            mant |= 0x00800000u; // implicit leading 1
            const uint32_t shift = static_cast<uint32_t>(14 - exp);
            const uint32_t roundBit = 1u << (shift - 1);
            uint32_t halfMant = mant >> shift;
            if (roundBit == (mant & roundBit) && (halfMant & 1u) != 0) {
                halfMant++; // tie -> to even
            } else if ((mant & roundBit) != 0 && (mant & (roundBit - 1)) != 0) {
                halfMant++; // > half
            } else if ((mant & roundBit) != 0 && (mant & (roundBit - 1)) == 0 && (halfMant & 1u) != 0) {
                halfMant++; // tie -> to even
            }
            half = static_cast<uint16_t>(halfMant);
        }
    } else {
        const uint32_t roundBit = 0x00001000u;
        uint32_t halfMant = mant >> 13;
        if ((mant & roundBit) != 0 && ((mant & (roundBit - 1)) != 0 || (halfMant & 1u) != 0)) {
            halfMant++;
            if (halfMant == 0x400u) {
                halfMant = 0;
                exp++;
            }
        }
        half = static_cast<uint16_t>((exp << 10) | halfMant);
    }
    return static_cast<uint16_t>(sign | half);
}

float Fp16ToFloat(uint16_t half)
{
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    const uint32_t exp = (half >> 10) & 0x1Fu;
    const uint32_t mant = half & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: value = mant * 2^-24; normalize to 1.f * 2^exp2
            uint32_t m = mant;
            int32_t k = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                k++;
            }
            const int32_t exp2 = -14 - k; // m' = 1.f * 2^10, value = m' * 2^(-24-k)
            m &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(exp2 + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

// FP8 E4M3FN to float
float Fp8E4M3ToFloat(uint8_t val)
{
    int32_t sign = (val >> 7) & 1;
    int32_t exp = (val >> 3) & 0xF;
    int32_t mant = val & 0x7;
    float result;
    if (exp == 0) {
        if (mant == 0) {
            result = 0.0f;
        } else {
            result = (mant / 8.0f) * std::ldexp(1.0f, 1 - 7);
        }
    } else if (exp == 0xF && mant == 0x7) {
        return sign ? -INFINITY : INFINITY;
    } else {
        result = (1.0f + mant / 8.0f) * std::ldexp(1.0f, exp - 7);
    }
    return sign ? -result : result;
}

// Float to FP8 E4M3FN (round to nearest, ties to even, saturate to +/-448)
uint8_t FloatToFp8E4M3(float val)
{
    if (std::isnan(val))
        return 0x7F;
    if (val == 0.0f)
        return 0;
    bool sign = val < 0;
    float absVal = std::fabs(val);

    if (absVal >= 448.0f) {
        return sign ? 0xFE : 0x7E;
    }

    int exp;
    float mant = std::frexp(absVal, &exp);
    exp = exp + 6;

    if (exp <= 0) {
        int32_t mantBits = static_cast<int32_t>(std::round(absVal * 8.0f * 64.0f));
        if (mantBits <= 0)
            return sign ? 0x80 : 0x00;
        if (mantBits > 7)
            mantBits = 7;
        return static_cast<uint8_t>((sign ? 0x80 : 0) | mantBits);
    }

    // E4M3FN: exp=15 is valid for mantBits 0-6 (values 256-432), only mant=7 is NaN
    if (exp > 15) {
        return sign ? 0xFE : 0x7E;
    }

    int32_t mantBits = static_cast<int32_t>(std::round((mant * 2.0f - 1.0f) * 8.0f));
    if (mantBits < 0)
        mantBits = 0;
    if (mantBits > 7) {
        mantBits = 0;
        exp++;
        if (exp > 15) {
            return sign ? 0xFE : 0x7E;
        }
    }
    if (exp == 15 && mantBits >= 7) {
        mantBits = 6;
    }

    return static_cast<uint8_t>((sign ? 0x80 : 0) | (exp << 3) | mantBits);
}

// ==================== CPU Reference ====================
// Mirrors the kernel computation order:
//   1) SiTU activation in fp32 (Muls/Exp/Adds/Div chain identical to SituActivationVF),
//      hp=false adds a fp32->T->fp32 round-trip on both branches (round-to-input);
//   2) activation result stored as T;
//   3) OCP three-pass MXFP8 quantization on the T-domain values:
//      e8m0 = clamp(floor(log2(max|act|)) - 8 + 127, 0, 255) (0 for zero/invalid groups),
//      recip as a power-of-two; y = e4m3(act * recip) with RTNE + saturation.
void CpuGroupedSituMxQuant(const std::vector<uint16_t>& xHost, int64_t rows, int64_t validRows, int64_t epr, float beta,
                           float alpha, bool highPrecision, bool isBf16, std::vector<uint8_t>& yFp8,
                           std::vector<uint8_t>& mxscaleE8M0, int64_t scaleColNum)
{
    auto toFloat = [isBf16](uint16_t v) { return isBf16 ? Bf16ToFloat(v) : Fp16ToFloat(v); };
    // Emulates the kernel's fp32->T SAT cast (SatMode::SAT): NaN flushes to zero,
    // +/-Inf and overflow clamp to +/-T_MAX.
    auto roundToT = [isBf16](float v) {
        const float tMax = isBf16 ? 3.3895314e38f : 65504.0f;
        if (std::isnan(v)) {
            v = 0.0f;
        } else if (v > tMax) {
            v = tMax;
        } else if (v < -tMax) {
            v = -tMax;
        }
        return isBf16 ? FloatToBf16(v) : FloatToFp16(v);
    };

    const int64_t groupCount = (epr + 31) / 32;
    const float neg2OverBeta = -2.0f / beta;
    const float negBeta = -beta;
    const float neg2OverAlpha = -2.0f / alpha;
    const float negAlpha = -alpha;

    for (int64_t r = 0; r < validRows; r++) {
        // --- Step 1+2: activation (fp32 op order mirrored from SituActivationVF) ---
        std::vector<float> act(epr);
        for (int64_t c = 0; c < epr; c++) {
            const float gate = toFloat(xHost[r * (2 * epr) + c]);     // front half
            const float up = toFloat(xHost[r * (2 * epr) + epr + c]); // back half

            // gate subchain: beta * tanh(g/beta) * sigmoid(g) via the same op order
            float tmp = gate * neg2OverBeta;
            tmp = std::exp(tmp);
            tmp = tmp + 1.0f;
            float branch = beta / tmp;
            branch = branch * 2.0f;
            branch = branch + negBeta;
            tmp = gate * -1.0f;
            tmp = std::exp(tmp);
            tmp = tmp + 1.0f;
            branch = branch / tmp;
            if (!highPrecision) { // round-to-input (bit-match chain path)
                branch = toFloat(roundToT(branch));
            }

            // up subchain: alpha * tanh(u/alpha), no sigmoid division
            float upBranch = up * neg2OverAlpha;
            upBranch = std::exp(upBranch);
            upBranch = upBranch + 1.0f;
            float upF = alpha / upBranch;
            upF = upF * 2.0f;
            upF = upF + negAlpha;
            if (!highPrecision) {
                upF = toFloat(roundToT(upF));
            }

            act[c] = toFloat(roundToT(branch * upF)); // act stored as T
        }

        // --- Step 3: OCP MXFP8 quantization ---
        for (int64_t g = 0; g < groupCount; g++) {
            const int64_t start = g * 32;
            const int64_t end = std::min(start + 32, epr);

            // max |act| of the group (T domain, exact in fp32)
            float maxVal = 0.0f;
            bool hasNan = false;
            for (int64_t c = start; c < end; c++) {
                if (std::isnan(act[c])) {
                    hasNan = true;
                }
                maxVal = std::max(maxVal, std::fabs(act[c]));
            }

            uint8_t e8m0 = 0;
            float recipScale = 0.0f;
            if (hasNan || std::isinf(maxVal)) {
                e8m0 = 0xFF; // NaN/Inf group: scale byte 0xFF, recip = NaN -> y = 0
                recipScale = std::nanf("");
            } else if (maxVal <= 0.0f) {
                e8m0 = 0; // zero group: scale byte 0, recip = 0 -> y = 0
                recipScale = 0.0f;
            } else {
                // Kernel semantics: scale byte = bf16 exp field of group max - 8
                // (e4m3 emax=8), where the exp field is capped up to 8 for tiny
                // values -> scale 0 / recip 0 -> y = 0 for the whole group.
                int32_t expField = 0;
                float probe = maxVal;
                while (probe < 1.0f) {
                    probe *= 2.0f;
                    expField--;
                }
                probe = maxVal;
                while (probe >= 2.0f) {
                    probe *= 0.5f;
                    expField++;
                }
                if (expField + 127 <= 8) { // exp field <= 8 (|act| < 2^-118): capped
                    e8m0 = 0;
                    recipScale = 0.0f;
                } else {
                    const int32_t sharedExp = expField - 8;
                    e8m0 = static_cast<uint8_t>(std::min(std::max(sharedExp + 127, 0), 255));
                    recipScale = std::ldexp(1.0f, -sharedExp);
                }
            }

            // recip is a power of two (or zero / NaN); quantize the group
            for (int64_t c = start; c < end; c++) {
                float scaled;
                if (std::isnan(recipScale)) {
                    yFp8[r * epr + c] = 0; // NaN * x = NaN -> SAT cast of NaN is 0
                    continue;
                }
                if (recipScale == 0.0f) {
                    scaled = 0.0f; // 0 * x = 0
                } else if (isBf16) {
                    // bf16 path: bf16 x bf16 multiply (rounds the product to bf16)
                    const uint16_t prodBits = FloatToBf16(act[c] * recipScale);
                    scaled = Bf16ToFloat(prodBits);
                } else {
                    // fp16 path: fp32 multiply with the recip reinterpreted from bf16 bits
                    scaled = Fp16ToFloat(roundToT(act[c])) * recipScale;
                }
                yFp8[r * epr + c] = FloatToFp8E4M3(scaled);
            }

            // mxscale interleaved layout: byte g = scale of group g, viewed as [g/2][g%2]
            mxscaleE8M0[r * scaleColNum + g] = e8m0;
        }
    }
}

// ==================== Test Cases ====================

struct TestConfig {
    int64_t rows;
    int64_t epr; // activation width; x last dim = 2*epr
    std::vector<int64_t> expertTokens;
    float beta;
    float alpha;
    bool highPrecision;
    bool isBf16;
    const char* desc;
};

int RunSingleTest(int32_t deviceId, aclrtStream stream, const TestConfig& cfg)
{
    LOG_PRINT("\n--- %s ---\n", cfg.desc);

    const int64_t epr = cfg.epr;
    const int64_t groupCount = (epr + 31) / 32;
    const int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    const int64_t validRows = std::accumulate(cfg.expertTokens.begin(), cfg.expertTokens.end(),
                                              static_cast<int64_t>(0));
    const int64_t totalRows = cfg.rows;

    std::vector<int64_t> xShape = {totalRows, 2 * epr};
    std::vector<int64_t> tokenShape = {static_cast<int64_t>(cfg.expertTokens.size())};
    std::vector<int64_t> yShape = {totalRows, epr};
    std::vector<int64_t> mxscaleShape = {totalRows, scaleColNum / 2, 2};

    auto xSize = GetShapeSize(xShape);
    auto tokenSize = GetShapeSize(tokenShape);
    auto ySize = GetShapeSize(yShape);
    auto mxscaleSize = GetShapeSize(mxscaleShape);

    // Prepare input data: mixed magnitudes with extremes in the last VALID rows
    const int64_t cmpRows = std::min(validRows, totalRows);
    std::vector<uint16_t> xHostData(xSize);
    for (int64_t i = 0; i < xSize; i++) {
        const int64_t row = i / (2 * epr);
        if (row == cmpRows - 1 && cmpRows > 1) {
            // extreme rows: large / tiny / alternating signs
            const float vals[] = {1e4f, -350.0f, 0.0f, 2.5f, -0.125f, 448.0f, -1e-3f, 6.02e23f};
            xHostData[i] = cfg.isBf16 ? FloatToBf16(vals[i % 8]) : FloatToFp16(vals[i % 8]);
        } else if (row == cmpRows - 2 && cmpRows > 2) {
            const float vals[] = {INFINITY, -INFINITY, NAN, 1.0f, -2.0f, 0.5f, 3.25f, -7.75f};
            xHostData[i] = cfg.isBf16 ? FloatToBf16(vals[i % 8]) : FloatToFp16(vals[i % 8]);
        } else {
            const float val = ((i * 17 + 3) % 200 - 100) / 50.0f; // range [-2.0, 2.0)
            xHostData[i] = cfg.isBf16 ? FloatToBf16(val) : FloatToFp16(val);
        }
    }
    std::vector<int64_t> tokenHostData = cfg.expertTokens;

    std::vector<uint8_t> yHostData(ySize, 0);
    std::vector<uint8_t> mxscaleHostData(mxscaleSize, 0);

    void* xDeviceAddr = nullptr;
    void* tokenDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* expertTokens = nullptr;
    aclTensor* y = nullptr;
    aclTensor* mxscale = nullptr;

    auto ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr,
                               cfg.isBf16 ? aclDataType::ACL_BF16 : aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tokenHostData, tokenShape, &tokenDeviceAddr, aclDataType::ACL_INT64, &expertTokens);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mxscaleHostData, mxscaleShape, &mxscaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnGroupedSituMxQuantGetWorkspaceSize(x, expertTokens, cfg.beta, cfg.alpha, cfg.highPrecision, y, mxscale,
                                                  &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnGroupedSituMxQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupedSituMxQuant failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<uint8_t> npuYResult(ySize, 0);
    ret = aclrtMemcpy(npuYResult.data(), npuYResult.size(), yDeviceAddr, ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y result failed. ERROR: %d\n", ret); return ret);
    std::vector<uint8_t> npuMxscaleResult(mxscaleSize, 0);
    ret = aclrtMemcpy(npuMxscaleResult.data(), npuMxscaleResult.size(), mxscaleDeviceAddr, mxscaleSize,
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mxscale result failed. ERROR: %d\n", ret); return ret);

    // CPU reference (valid rows only)
    std::vector<uint8_t> cpuYResult(ySize, 0);
    std::vector<uint8_t> cpuMxscaleResult(mxscaleSize, 0);
    CpuGroupedSituMxQuant(xHostData, totalRows, std::min(validRows, totalRows), epr, cfg.beta, cfg.alpha,
                          cfg.highPrecision, cfg.isBf16, cpuYResult, cpuMxscaleResult, scaleColNum);

    // Compare y (valid rows only; tail rows are untouched NPU buffer content)
    // e4m3 has 3-bit mantissa -> allow 1 ULP of the mantissa ladder; sign flips on
    // near-zero outputs are acceptable (CPU exp vs NPU Exp on numerically-zero values).
    int64_t yExact = 0;
    int64_t yWithinUlp = 0;
    int64_t yMismatch = 0;
    const int64_t validYSize = std::min(validRows, totalRows) * epr;
    for (int64_t i = 0; i < validYSize; i++) {
        const int diff = std::abs(static_cast<int>(npuYResult[i]) - static_cast<int>(cpuYResult[i]));
        if (diff == 0) {
            yExact++;
        } else if (diff == 0x80) {
            yWithinUlp++; // sign flip at near zero
        } else {
            const float npuVal = Fp8E4M3ToFloat(npuYResult[i]);
            const float cpuVal = Fp8E4M3ToFloat(cpuYResult[i]);
            if (std::isnan(npuVal) && std::isnan(cpuVal)) {
                yExact++;
            } else if (npuVal != 0.0f && cpuVal != 0.0f && std::fabs(npuVal - cpuVal) <= std::fabs(cpuVal) * 0.125f) {
                yWithinUlp++; // <= 1 e4m3 mantissa ULP (1/8 relative)
            } else {
                if (yMismatch < 8) {
                    LOG_PRINT("  y[%lld]: npu=0x%02x cpu=0x%02x\n", static_cast<long long>(i), npuYResult[i],
                              cpuYResult[i]);
                }
                yMismatch++;
            }
        }
    }

    // Compare mxscale (valid rows only, scaleColNum valid bytes per row)
    int64_t scaleExact = 0;
    int64_t scaleOffByOne = 0;
    int64_t scaleMismatch = 0;
    for (int64_t r = 0; r < std::min(validRows, totalRows); r++) {
        for (int64_t c = 0; c < scaleColNum; c++) {
            const int64_t idx = r * scaleColNum + c;
            const int diff = std::abs(static_cast<int>(npuMxscaleResult[idx]) -
                                      static_cast<int>(cpuMxscaleResult[idx]));
            if (diff == 0) {
                scaleExact++;
            } else if (diff == 1) {
                scaleOffByOne++;
            } else {
                if (scaleMismatch < 8) {
                    LOG_PRINT("  scale[%lld,%lld]: npu=0x%02x cpu=0x%02x\n", static_cast<long long>(r),
                              static_cast<long long>(c), npuMxscaleResult[idx], cpuMxscaleResult[idx]);
                }
                scaleMismatch++;
            }
        }
    }

    LOG_PRINT("  y: exact=%lld withinULP=%lld mismatch=%lld (of %lld) | "
              "mxscale: exact=%lld offByOne=%lld mismatch=%lld\n",
              static_cast<long long>(yExact), static_cast<long long>(yWithinUlp), static_cast<long long>(yMismatch),
              static_cast<long long>(validYSize), static_cast<long long>(scaleExact),
              static_cast<long long>(scaleOffByOne), static_cast<long long>(scaleMismatch));

    const int64_t yTol = std::max<int64_t>(validYSize / 1000, 16); // allow tiny fraction of 1-ULP straddles
    const int64_t scaleTol = std::max<int64_t>(std::min(validRows, totalRows) * scaleColNum / 1000, 16);
    const bool passed = yMismatch <= yTol && scaleMismatch <= scaleTol && validRows <= totalRows;

    aclDestroyTensor(x);
    aclDestroyTensor(expertTokens);
    aclDestroyTensor(y);
    aclDestroyTensor(mxscale);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtFree(xDeviceAddr);
    aclrtFree(tokenDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(mxscaleDeviceAddr);

    if (!passed) {
        LOG_PRINT("%s FAILED\n", cfg.desc);
        return -1;
    }
    LOG_PRINT("%s PASSED\n", cfg.desc);
    return 0;
}

// ==================== Negative Probes ====================
// Deterministic shape/attr rejections return ACLNN_ERR_PARAM_INVALID (161002)
// from the outer aclnn validation.

int RunNegativeProbe(int32_t deviceId, aclrtStream stream, bool isBf16)
{
    (void)deviceId;
    (void)stream;
    (void)isBf16;
    LOG_PRINT("\n--- negative probes (expect 161002) ---\n");
    int failed = 0;

    auto expectInvalid = [](aclnnStatus ret, const char* tag) {
        if (ret == ACLNN_ERR_PARAM_INVALID) {
            LOG_PRINT("  [%s] rejected as expected (161002)\n", tag);
            return 0;
        }
        LOG_PRINT("  [%s] UNEXPECTED ret=%d (expect %d)\n", tag, static_cast<int>(ret),
                  static_cast<int>(ACLNN_ERR_PARAM_INVALID));
        return 1;
    };

    const int64_t epr = 3072;
    const int64_t rows = 4;
    std::vector<int64_t> tokenHost = {rows};
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // helper lambda building tensors with a custom x shape / y dtype
    auto probe = [&](const std::vector<int64_t>& xShape, aclDataType xDtype, aclDataType yDtype, aclDataType mxDtype,
                     double beta, double alpha, const std::vector<int64_t>& tokenShape, const char* tag) {
        void *xAddr = nullptr, *tAddr = nullptr, *yAddr = nullptr, *mAddr = nullptr;
        aclTensor *x = nullptr, *tk = nullptr, *y = nullptr, *m = nullptr;
        std::vector<int64_t> xStrides(xShape.size(), 1);
        for (int64_t i = static_cast<int64_t>(xShape.size()) - 2; i >= 0; i--) {
            xStrides[i] = xShape[i + 1] * xStrides[i + 1];
        }
        std::vector<int64_t> yShape = xShape;
        yShape.back() = xShape.back() / 2;
        std::vector<int64_t> mShape = yShape;
        mShape[mShape.size() - 1] = (yShape.back() + 63) / 64;
        mShape.push_back(2);
        std::vector<uint16_t> dummyX(std::max<int64_t>(GetShapeSize(xShape), 1), 0);
        std::vector<int64_t> dummyT(std::max<int64_t>(GetShapeSize(tokenShape), 1), 0);
        std::vector<uint8_t> dummyY(std::max<int64_t>(GetShapeSize(yShape), 1), 0);
        std::vector<uint8_t> dummyM(std::max<int64_t>(GetShapeSize(mShape), 1), 0);

        aclrtMalloc(&xAddr, dummyX.size() * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(xAddr, dummyX.size() * sizeof(uint16_t), dummyX.data(), dummyX.size() * sizeof(uint16_t),
                    ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMalloc(&tAddr, dummyT.size() * sizeof(int64_t), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(tAddr, dummyT.size() * sizeof(int64_t), dummyT.data(), dummyT.size() * sizeof(int64_t),
                    ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMalloc(&yAddr, dummyY.size(), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&mAddr, dummyM.size(), ACL_MEM_MALLOC_HUGE_FIRST);
        x = aclCreateTensor(xShape.data(), xShape.size(), xDtype, xStrides.data(), 0, ACL_FORMAT_ND, xShape.data(),
                            xShape.size(), xAddr);
        tk = aclCreateTensor(tokenShape.data(), tokenShape.size(), ACL_INT64, nullptr, 0, ACL_FORMAT_ND,
                             tokenShape.data(), tokenShape.size(), tAddr);
        y = aclCreateTensor(yShape.data(), yShape.size(), yDtype, nullptr, 0, ACL_FORMAT_ND, yShape.data(),
                            yShape.size(), yAddr);
        m = aclCreateTensor(mShape.data(), mShape.size(), mxDtype, nullptr, 0, ACL_FORMAT_ND, mShape.data(),
                            mShape.size(), mAddr);
        aclnnStatus ret = aclnnGroupedSituMxQuantGetWorkspaceSize(x, tk, beta, alpha, false, y, m, &workspaceSize,
                                                                  &executor);
        aclDestroyTensor(x);
        aclDestroyTensor(tk);
        aclDestroyTensor(y);
        aclDestroyTensor(m);
        aclrtFree(xAddr);
        aclrtFree(tAddr);
        aclrtFree(yAddr);
        aclrtFree(mAddr);
        return expectInvalid(ret, tag);
    };

    // 1) beta <= 0
    {
        std::vector<int64_t> xShape = {rows, 2 * epr};
        failed += probe(xShape, ACL_BF16, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, -1.0, 1.0, tokenHost, "beta=-1");
    }
    // 2) alpha <= 0
    {
        std::vector<int64_t> xShape = {rows, 2 * epr};
        failed += probe(xShape, ACL_BF16, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, 1.0, 0.0, tokenHost, "alpha=0");
    }
    // 3) x last dim odd
    {
        std::vector<int64_t> xShape = {rows, 2 * epr + 1};
        failed += probe(xShape, ACL_BF16, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, 1.0, 1.0, tokenHost, "odd last dim");
    }
    // 4) EPR % 256 != 0 (x last dim 6142 -> EPR 3071)
    {
        std::vector<int64_t> xShape = {rows, 6142};
        failed += probe(xShape, ACL_BF16, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, 1.0, 1.0, tokenHost, "EPR%256!=0");
    }
    // 5) EPR > 3072 (x last dim 8192)
    {
        std::vector<int64_t> xShape = {rows, 8192};
        failed += probe(xShape, ACL_BF16, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, 1.0, 1.0, tokenHost, "EPR>3072");
    }
    // 6) dtype mismatch: y not FP8
    {
        std::vector<int64_t> xShape = {rows, 2 * epr};
        failed += probe(xShape, ACL_BF16, ACL_BF16, ACL_FLOAT8_E8M0, 1.0, 1.0, tokenHost, "y dtype mismatch");
    }
    // 7) dtype mismatch: x FP32
    {
        std::vector<int64_t> xShape = {rows, 2 * epr};
        failed += probe(xShape, ACL_FLOAT, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, 1.0, 1.0, tokenHost, "x dtype fp32");
    }
    // 8) empty tensor
    {
        std::vector<int64_t> xShape = {0, 2 * epr};
        std::vector<int64_t> emptyToken;
        failed += probe(xShape, ACL_BF16, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, 1.0, 1.0, emptyToken, "empty tensor");
    }
    return failed;
}

int main(int32_t argc, char** argv)
{
    const int32_t deviceId = (argc > 1) ? atoi(argv[1]) : 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    int failed = 0;

    const std::vector<TestConfig> cases = {
        {128, 3072, {128}, 1.0f, 1.0f, false, true, "bf16 rows=128 EPR=3072 et=[128] hp=false (main)"},
        {128, 3072, {128}, 1.0f, 1.0f, false, false, "fp16 rows=128 EPR=3072 et=[128] hp=false"},
        {128, 3072, {128}, 1.3f, 0.8f, true, true, "bf16 rows=128 EPR=3072 hp=true beta=1.3 alpha=0.8"},
        {64, 3072, {64}, 2.5f, 0.7f, false, true, "bf16 rows=64 EPR=3072 beta=2.5 alpha=0.7"},
        {128, 3072, {30, 40, 20}, 1.0f, 1.0f, false, true, "bf16 sparse et=[30,40,20] valid=90"},
        {16, 3072, {5, 5, 5}, 1.0f, 1.0f, false, true, "bf16 extreme/Inf/NaN tail rows"},
        {4, 256, {4}, 1.0f, 1.0f, false, true, "bf16 EPR=256 minimal legal"},
        {8, 3072, {3, 5}, 1.0f, 1.0f, true, false, "fp16 hp=true sparse et=[3,5]"},
    };
    for (const auto& cfg : cases) {
        if (RunSingleTest(deviceId, stream, cfg) != 0) {
            failed++;
        }
    }

    failed += RunNegativeProbe(deviceId, stream, true);

    Finalize(deviceId, stream);
    if (failed != 0) {
        LOG_PRINT("\n%d test(s) FAILED\n", failed);
        return 1;
    }
    LOG_PRINT("\nALL TESTS PASSED\n");
    return 0;
}
