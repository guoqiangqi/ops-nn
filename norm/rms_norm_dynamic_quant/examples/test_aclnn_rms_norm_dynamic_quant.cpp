/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_rms_norm_dynamic_quant.h"

// ========== 配置区：改这里即可 ==========
// dtype: ACL_FLOAT16 or ACL_BF16
static const aclDataType kDtype = ACL_BF16;

// xShape, gammaShape  (scaleShape 自动 = xShape 去掉最后一维)
static const std::vector<int64_t> kXShape     = {2, 8};
static const std::vector<int64_t> kGammaShape = {8};

// 输入原值 (float), 会自动转成 kDtype 对应的 raw 表示
static const float kXValue           = -1.1754943508e-38f;
static const float kGammaValue       = 0.001f;
static const float kSmoothValue      = -1.1754943508e-38f;  // 和 x 相同
static const float kBetaValue        = 0.0f;                // 0.0 就不传
static const bool  kUseSmoothScales  = false;
static const bool  kUseBeta          = false;

static const float  kEpsilon = 1e-6f;
static const int64_t kDstType = 2;  // DT_INT8
// ===========================================

#define CHECK_RET(cond, return_expr) \
    do { if (!(cond)) { return_expr; } } while (0)
#define LOG_PRINT(message, ...) do { printf(message, ##__VA_ARGS__); } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t s = 1;
    for (auto i : shape) s *= i;
    return s;
}

int Init(int32_t deviceId, aclrtStream* stream) {
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// float → raw uint16  (fp16 or bf16)
uint16_t float_to_raw(float f, aclDataType dt) {
    if (dt == ACL_BF16) {
        uint32_t raw; memcpy(&raw, &f, sizeof(raw));
        uint32_t rounding = ((raw >> 16) & 1) + 0x7FFF;
        raw += rounding;
        return static_cast<uint16_t>(raw >> 16);
    }
    // fp16: just truncate (TODO: proper fp16 rounding if needed)
    if (std::isinf(f) || std::isnan(f)) return 0x7E00;
    if (f == 0.0f) return (std::signbit(f) ? 0x8000 : 0x0000);
    // for extreme small values that underflow
    if (std::fabs(f) < 5.96e-8f) return (std::signbit(f) ? 0x8000 : 0x0000);
    // fallback: reinterpret fp32 as bf16-like (good enough for simple values)
    uint32_t raw; memcpy(&raw, &f, sizeof(raw));
    uint32_t rounding = ((raw >> 16) & 1) + 0x7FFF;
    raw += rounding;
    return static_cast<uint16_t>(raw >> 16);
}

int main() {
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. %d\n", ret); return ret);

    // ---- 计算 shape ----
    std::vector<int64_t> xShape     = kXShape;
    std::vector<int64_t> gammaShape = kGammaShape;
    std::vector<int64_t> scaleShape(xShape.begin(), xShape.end() - 1);

    int64_t xCnt     = GetShapeSize(xShape);
    int64_t gammaCnt = GetShapeSize(gammaShape);
    int64_t scaleCnt = GetShapeSize(scaleShape);

    // ---- 编码输入 raw 数据 ----
    const char* dtype_name = (kDtype == ACL_BF16) ? "bf16" : "fp16";
    uint16_t x_raw      = float_to_raw(kXValue,      kDtype);
    uint16_t gamma_raw  = float_to_raw(kGammaValue,  kDtype);
    uint16_t smooth_raw = float_to_raw(kSmoothValue, kDtype);
    uint16_t beta_raw   = float_to_raw(kBetaValue,   kDtype);

    LOG_PRINT("dtype: %s\n", dtype_name);
    LOG_PRINT("x:      raw=0x%04X  float=%.15e\n", x_raw,      kXValue);
    LOG_PRINT("gamma:  raw=0x%04X  float=%f\n",     gamma_raw,  kGammaValue);
    LOG_PRINT("smooth: raw=0x%04X  float=%.15e  (use=%d)\n", smooth_raw, kSmoothValue, kUseSmoothScales);
    LOG_PRINT("beta:   raw=0x%04X  float=%f  (use=%d)\n",     beta_raw,   kBetaValue,   kUseBeta);

    std::vector<uint16_t> xHostData(xCnt, x_raw);
    std::vector<uint16_t> gammaHostData(gammaCnt, gamma_raw);
    std::vector<uint16_t> smoothHostData(gammaCnt, smooth_raw);
    std::vector<uint16_t> betaHostData(gammaCnt, beta_raw);

    std::vector<int8_t> yHostData(xCnt, 0);
    std::vector<float>  scaleHostData(scaleCnt, 0);

    // ---- 创建 tensor ----
    void *xDev = nullptr, *gammaDev = nullptr, *smoothDev = nullptr, *betaDev = nullptr;
    void *yDev = nullptr, *scaleDev = nullptr;
    aclTensor *xT = nullptr, *gammaT = nullptr, *smoothT = nullptr, *betaT = nullptr;
    aclTensor *yT = nullptr, *scaleT = nullptr;

    ret = CreateAclTensor(xHostData,      xShape,     &xDev,      kDtype,      &xT);
    ret = CreateAclTensor(gammaHostData,   gammaShape, &gammaDev,  kDtype,      &gammaT);
    if (kUseSmoothScales)
        ret = CreateAclTensor(smoothHostData, gammaShape, &smoothDev, kDtype,   &smoothT);
    if (kUseBeta)
        ret = CreateAclTensor(betaHostData,   gammaShape, &betaDev,   kDtype,   &betaT);
    ret = CreateAclTensor(yHostData,      xShape,     &yDev,      ACL_INT8,    &yT);
    ret = CreateAclTensor(scaleHostData,  scaleShape, &scaleDev,  ACL_FLOAT,   &scaleT);

    // ---- 调用算子 ----
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnRmsNormDynamicQuantGetWorkspaceSize(
        xT, gammaT,
        kUseSmoothScales ? smoothT : nullptr,
        kUseBeta         ? betaT   : nullptr,
        kEpsilon, kDstType,
        yT, scaleT, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("alloc workspace failed. %d\n", ret); return ret);
    }
    ret = aclnnRmsNormDynamicQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("exec failed. %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);

    // ---- 打印结果 ----
    std::vector<int8_t> yRet(xCnt, 0);
    aclrtMemcpy(yRet.data(), xCnt, yDev, xCnt, ACL_MEMCPY_DEVICE_TO_HOST);
    LOG_PRINT("=== y (INT8) ===\n");
    for (int64_t i = 0; i < xCnt; i++) LOG_PRINT("y[%ld]: %d\n", i, yRet[i]);

    std::vector<float> sRet(scaleCnt, 0);
    aclrtMemcpy(sRet.data(), scaleCnt * sizeof(float), scaleDev,
                scaleCnt * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    LOG_PRINT("=== scale (FLOAT32) ===\n");
    for (int64_t i = 0; i < scaleCnt; i++) LOG_PRINT("scale[%ld]: %.15e\n", i, sRet[i]);

    // ---- 释放 ----
    aclDestroyTensor(xT);     aclrtFree(xDev);
    aclDestroyTensor(gammaT); aclrtFree(gammaDev);
    if (smoothT) { aclDestroyTensor(smoothT); aclrtFree(smoothDev); }
    if (betaT)   { aclDestroyTensor(betaT);   aclrtFree(betaDev); }
    aclDestroyTensor(yT);     aclrtFree(yDev);
    aclDestroyTensor(scaleT); aclrtFree(scaleDev);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
