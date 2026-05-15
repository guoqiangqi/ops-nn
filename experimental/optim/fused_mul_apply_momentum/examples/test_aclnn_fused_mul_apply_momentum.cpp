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
 * @file test_aclnn_fused_mul_apply_momentum.cpp
 * @brief FusedMulApplyMomentum aclnn 两段式调用 + 精度对照
 *
 * 公式（单步）：
 *   g'    = x1 * x2_scalar
 *   accum = momentum_scalar * accum + g'
 *   var   = use_nesterov ? var - lr*(momentum*accum + g')
 *                        : var - lr*accum
 *
 * 覆盖：fp32 / fp16 / bf16，两条 use_nesterov 路径，多 shape。
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include "acl/acl.h"
#include "aclnn_fused_mul_apply_momentum.h"

#define CHECK_RET(cond, action) do { if (!(cond)) { action; } } while (0)
#define LOG_PRINT(msg, ...) do { printf(msg, ##__VA_ARGS__); } while (0)

static int   gPass   = 0;
static int   gTotal  = 0;
static float gMaxErr = 0.0f;

// ----- f32 / fp16 / bf16 位转换（host 侧，aclrtMemcpy 用） ----------
static uint16_t F32ToFp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 31) & 0x1u;
    int32_t  expo = static_cast<int32_t>((x >> 23) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (expo == 128) {  // Inf / NaN
        uint16_t v = static_cast<uint16_t>((sign << 15) | (0x1fu << 10));
        if (mant) v |= 0x200u;  // qNaN
        return v;
    }
    int32_t  newExpo = expo + 15;
    if (newExpo >= 31) {
        return static_cast<uint16_t>((sign << 15) | (0x1fu << 10));  // Inf
    }
    if (newExpo <= 0) return static_cast<uint16_t>(sign << 15);  // underflow -> 0
    uint16_t newMant = static_cast<uint16_t>(mant >> 13);
    return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(newExpo) << 10) | newMant);
}

static float Fp16ToF32(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1u;
    uint32_t expo = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (expo == 0) {
        if (mant == 0) {
            x = sign << 31;
        } else {
            // subnormal: normalize
            int shift = 0;
            while ((mant & 0x400u) == 0u) { mant <<= 1; shift++; }
            mant &= 0x3ffu;
            uint32_t newExpo = static_cast<uint32_t>(127 - 14 - shift);
            x = (sign << 31) | (newExpo << 23) | (mant << 13);
        }
    } else if (expo == 31) {
        x = (sign << 31) | (0xffu << 23) | (mant << 13);  // Inf / NaN
    } else {
        uint32_t newExpo = expo - 15 + 127;
        x = (sign << 31) | (newExpo << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

static uint16_t F32ToBf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    // round-to-nearest-even
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t round = 0x7fffu + lsb;
    x += round;
    return static_cast<uint16_t>(x >> 16);
}

static float Bf16ToF32(uint16_t b) {
    uint32_t x = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

// ----- helpers ---------------------------------------------------
int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    if (size == 0) size = sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    if (!hostData.empty()) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(),
                          hostData.size() * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed: %d\n", ret); return ret);
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// ----- Test case -------------------------------------------------
enum class DT { FP32, FP16, BF16 };

struct Case {
    const char*           name;
    std::vector<int64_t>  shape;
    DT                    dt;
    float                 lr;
    float                 momentum;
    float                 x2;
    bool                  useNesterov;
    bool                  accumZero;  // first_step: accum = 0
};

static const char* DtName(DT d) {
    switch (d) {
        case DT::FP32: return "fp32";
        case DT::FP16: return "fp16";
        case DT::BF16: return "bf16";
    }
    return "??";
}

static aclDataType DtToAcl(DT d) {
    switch (d) {
        case DT::FP32: return ACL_FLOAT;
        case DT::FP16: return ACL_FLOAT16;
        case DT::BF16: return ACL_BF16;
    }
    return ACL_FLOAT;
}

// fill reference fp32 vectors, return tolerance for the dtype
static float DtTolerance(DT d) {
    switch (d) {
        case DT::FP32: return 1e-5f;
        case DT::FP16: return 5e-3f;
        case DT::BF16: return 1e-2f;
    }
    return 1e-5f;
}

// host-side casting from fp32 reference to dtype-specific bytes (and back for compare).
// We always create / read tensors as uint16_t for fp16/bf16.
static int RunCase(aclrtStream stream, const Case& c) {
    gTotal++;
    int64_t total = GetShapeSize(c.shape);
    LOG_PRINT("[Case %2d] %-22s  total=%-7ld  dt=%s  m=%.2f x2=%.4f nest=%d%s\n",
              gTotal, c.name, (long)total, DtName(c.dt), c.momentum, c.x2,
              c.useNesterov ? 1 : 0, c.accumZero ? "  accum=0" : "");

    // Generate deterministic fp32 inputs
    std::vector<float> varH(total), accumH(total), x1H(total);
    for (int64_t i = 0; i < total; i++) {
        varH[i]   = static_cast<float>((i * 7 % 17) - 8) * 0.05f;
        accumH[i] = c.accumZero ? 0.0f
                                : static_cast<float>((i * 11 % 13) - 6) * 0.03f;
        x1H[i]    = static_cast<float>((i * 5 % 19) - 9) * 0.04f;
    }

    // Reference compute (fp32 throughout)
    std::vector<float> varRef(total), accumRef(total);
    for (int64_t i = 0; i < total; i++) {
        float gi   = x1H[i] * c.x2;
        float ai   = c.momentum * accumH[i] + gi;
        accumRef[i] = ai;
        if (c.useNesterov) {
            varRef[i] = varH[i] - c.lr * (c.momentum * ai + gi);
        } else {
            varRef[i] = varH[i] - c.lr * ai;
        }
    }

    // For dtype-specific tensor data, convert to T's bytes (and round-trip ref so that
    // comparison is fair vs what the kernel would produce after CAST_RINT down)
    auto castAndBack = [&](const std::vector<float>& src, std::vector<float>& roundTripRef,
                           DT d, std::vector<uint8_t>& bytesOut, aclDataType& aclDt, size_t& elemSize) {
        elemSize = (d == DT::FP32) ? 4u : 2u;
        aclDt = DtToAcl(d);
        bytesOut.assign(src.size() * elemSize, 0);
        roundTripRef.assign(src.size(), 0.0f);
        if (d == DT::FP32) {
            std::memcpy(bytesOut.data(), src.data(), src.size() * sizeof(float));
            roundTripRef = src;
        } else if (d == DT::FP16) {
            uint16_t* p = reinterpret_cast<uint16_t*>(bytesOut.data());
            for (size_t i = 0; i < src.size(); i++) {
                p[i] = F32ToFp16(src[i]);
                roundTripRef[i] = Fp16ToF32(p[i]);
            }
        } else {
            uint16_t* p = reinterpret_cast<uint16_t*>(bytesOut.data());
            for (size_t i = 0; i < src.size(); i++) {
                p[i] = F32ToBf16(src[i]);
                roundTripRef[i] = Bf16ToF32(p[i]);
            }
        }
    };

    // Inputs as dtype bytes
    aclDataType aclDt = ACL_FLOAT;
    size_t elemSize = 4;
    std::vector<float> varRT, accumRT, x1RT;
    std::vector<uint8_t> varBytes, accumBytes, x1Bytes;
    castAndBack(varH,   varRT,   c.dt, varBytes,   aclDt, elemSize);
    castAndBack(accumH, accumRT, c.dt, accumBytes, aclDt, elemSize);
    castAndBack(x1H,    x1RT,    c.dt, x1Bytes,    aclDt, elemSize);

    // scalars (shape (1,))
    std::vector<uint8_t> lrBytes, momBytes, x2Bytes;
    std::vector<float> lrRT, momRT, x2RT;
    castAndBack({c.lr},       lrRT,  c.dt, lrBytes,  aclDt, elemSize);
    castAndBack({c.momentum}, momRT, c.dt, momBytes, aclDt, elemSize);
    castAndBack({c.x2},       x2RT,  c.dt, x2Bytes,  aclDt, elemSize);

    // Allocate device tensors
    auto allocAndCopy = [&](const std::vector<uint8_t>& bytes, const std::vector<int64_t>& shape,
                            void** dev, aclTensor** tensor) -> int {
        size_t size = bytes.empty() ? elemSize : bytes.size();
        auto ret = aclrtMalloc(dev, size, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) return ret;
        if (!bytes.empty()) {
            ret = aclrtMemcpy(*dev, size, bytes.data(), bytes.size(), ACL_MEMCPY_HOST_TO_DEVICE);
            if (ret != ACL_SUCCESS) return ret;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--)
            strides[i] = shape[i + 1] * strides[i + 1];
        *tensor = aclCreateTensor(shape.data(), shape.size(), aclDt,
                                  strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                  shape.data(), shape.size(), *dev);
        return 0;
    };

    void *varDev = nullptr, *accumDev = nullptr, *lrDev = nullptr;
    void *x1Dev = nullptr, *momDev = nullptr, *x2Dev = nullptr;
    void *varOutDev = nullptr, *accumOutDev = nullptr;
    aclTensor *varT = nullptr, *accumT = nullptr, *lrT = nullptr;
    aclTensor *x1T = nullptr, *momT = nullptr, *x2T = nullptr;
    aclTensor *varOutT = nullptr, *accumOutT = nullptr;

    std::vector<int64_t> scalarShape = {1};
    std::vector<uint8_t> emptyBytes(total * elemSize, 0);

    auto ret = ACL_SUCCESS;
    ret = allocAndCopy(varBytes,   c.shape,    &varDev,    &varT);    CHECK_RET(ret == 0, return -1);
    ret = allocAndCopy(accumBytes, c.shape,    &accumDev,  &accumT);  CHECK_RET(ret == 0, return -1);
    ret = allocAndCopy(lrBytes,    scalarShape,&lrDev,     &lrT);     CHECK_RET(ret == 0, return -1);
    ret = allocAndCopy(x1Bytes,    c.shape,    &x1Dev,     &x1T);     CHECK_RET(ret == 0, return -1);
    ret = allocAndCopy(momBytes,   scalarShape,&momDev,    &momT);    CHECK_RET(ret == 0, return -1);
    ret = allocAndCopy(x2Bytes,    scalarShape,&x2Dev,     &x2T);     CHECK_RET(ret == 0, return -1);
    ret = allocAndCopy(emptyBytes, c.shape,    &varOutDev, &varOutT); CHECK_RET(ret == 0, return -1);
    ret = allocAndCopy(emptyBytes, c.shape,    &accumOutDev, &accumOutT); CHECK_RET(ret == 0, return -1);

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnFusedMulApplyMomentumGetWorkspaceSize(
        varT, accumT, lrT, x1T, momT, x2T, c.useNesterov,
        varOutT, accumOutT, &wsSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  GetWS failed: %d\n", ret); return -1);

    void* wsAddr = nullptr;
    if (wsSize > 0) aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ret = aclnnFusedMulApplyMomentum(wsAddr, wsSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  Execute failed: %d\n", ret); return -1);

    aclrtSynchronizeStream(stream);

    // Pull back outputs
    std::vector<uint8_t> varOutBytes(total * elemSize, 0), accumOutBytes(total * elemSize, 0);
    aclrtMemcpy(varOutBytes.data(),   varOutBytes.size(),   varOutDev,   total * elemSize, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(accumOutBytes.data(), accumOutBytes.size(), accumOutDev, total * elemSize, ACL_MEMCPY_DEVICE_TO_HOST);

    // Decode to fp32
    std::vector<float> varOut(total), accumOut(total);
    if (c.dt == DT::FP32) {
        std::memcpy(varOut.data(),   varOutBytes.data(),   total * sizeof(float));
        std::memcpy(accumOut.data(), accumOutBytes.data(), total * sizeof(float));
    } else if (c.dt == DT::FP16) {
        const uint16_t* pV = reinterpret_cast<const uint16_t*>(varOutBytes.data());
        const uint16_t* pA = reinterpret_cast<const uint16_t*>(accumOutBytes.data());
        for (int64_t i = 0; i < total; i++) {
            varOut[i]   = Fp16ToF32(pV[i]);
            accumOut[i] = Fp16ToF32(pA[i]);
        }
    } else {
        const uint16_t* pV = reinterpret_cast<const uint16_t*>(varOutBytes.data());
        const uint16_t* pA = reinterpret_cast<const uint16_t*>(accumOutBytes.data());
        for (int64_t i = 0; i < total; i++) {
            varOut[i]   = Bf16ToF32(pV[i]);
            accumOut[i] = Bf16ToF32(pA[i]);
        }
    }

    // For fp16/bf16 fairness: also run reference using round-tripped inputs
    // (so the reference path matches what the kernel sees after Cast).
    std::vector<float> varRefRT(total), accumRefRT(total);
    float lrRTv = lrRT[0], momRTv = momRT[0], x2RTv = x2RT[0];
    for (int64_t i = 0; i < total; i++) {
        float gi   = x1RT[i] * x2RTv;
        float ai   = momRTv * accumRT[i] + gi;
        accumRefRT[i] = ai;
        if (c.useNesterov) {
            varRefRT[i] = varRT[i] - lrRTv * (momRTv * ai + gi);
        } else {
            varRefRT[i] = varRT[i] - lrRTv * ai;
        }
    }

    float maxErr = 0.0f;
    for (int64_t i = 0; i < total; i++) {
        float ev = std::fabs(varOut[i]   - varRefRT[i]);
        float ea = std::fabs(accumOut[i] - accumRefRT[i]);
        // relative tolerance for non-trivial magnitudes
        float refMag = std::max(std::fabs(varRefRT[i]), std::fabs(accumRefRT[i]));
        float scaled = (refMag > 1.0f) ? refMag : 1.0f;
        ev /= scaled;
        ea /= scaled;
        if (ev > maxErr) maxErr = ev;
        if (ea > maxErr) maxErr = ea;
    }
    if (maxErr > gMaxErr) gMaxErr = maxErr;

    float tol = DtTolerance(c.dt);
    bool pass = (maxErr < tol);
    LOG_PRINT("  var[0]=%.6f  ref[0]=%.6f  accum[0]=%.6f  ref[0]=%.6f  max_err=%.2e  tol=%.0e  %s\n",
              varOut[0], varRefRT[0], accumOut[0], accumRefRT[0],
              maxErr, tol, pass ? "PASS" : "FAIL");
    if (pass) gPass++;

    aclDestroyTensor(varT);     aclDestroyTensor(accumT);
    aclDestroyTensor(lrT);      aclDestroyTensor(x1T);
    aclDestroyTensor(momT);     aclDestroyTensor(x2T);
    aclDestroyTensor(varOutT);  aclDestroyTensor(accumOutT);
    aclrtFree(varDev);   aclrtFree(accumDev);
    aclrtFree(lrDev);    aclrtFree(x1Dev);
    aclrtFree(momDev);   aclrtFree(x2Dev);
    aclrtFree(varOutDev); aclrtFree(accumOutDev);
    if (wsAddr) aclrtFree(wsAddr);
    return 0;
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, return ret);

    std::vector<Case> cases = {
        // name              shape              dt       lr     mu    x2     nest  acc=0
        {"resnet50_layer", {256, 256, 3, 3}, DT::FP32, 0.01f, 0.9f, 1.0f,    false, false},
        {"bert_proj_bf16", {768, 768},        DT::BF16, 0.0001f,0.9f,1.0f,   false, false},
        {"nesterov",       {1024},            DT::FP32, 0.01f, 0.9f, 1.0f,    true,  false},
        {"scale_lossfix",  {1024},            DT::FP32, 0.001f,0.9f, 32768.f, false, false},
        {"wd_scale",       {256, 512},        DT::BF16, 0.01f, 0.9f, 0.9999f, false, false},
        {"momentum_zero",  {1024},            DT::FP32, 0.01f, 0.0f, 1.0f,    false, false},
        {"tiny",           {8},               DT::FP32, 0.01f, 0.9f, 1.0f,    false, false},
        {"non_aligned",    {3, 1023},         DT::BF16, 0.01f, 0.9f, 1.0f,    false, false},
        {"fp16",           {4096},            DT::FP16, 0.001f,0.9f, 1.0f,    false, false},
        {"first_step",     {1024},            DT::FP32, 0.01f, 0.9f, 1.0f,    false, true },
    };
    for (auto& c : cases) RunCase(stream, c);

    LOG_PRINT("\n=== SUMMARY: %d/%d PASSED, max_err=%.2e ===\n", gPass, gTotal, gMaxErr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return (gPass == gTotal) ? 0 : 1;
}
