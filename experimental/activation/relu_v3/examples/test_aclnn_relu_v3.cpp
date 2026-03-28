/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

#include "acl/acl.h"
#include "aclnn_relu_v3.h"

#define CHECK_RET(cond, return_expr) \
    do { if (!(cond)) { return_expr; } } while (0)

#define LOG_PRINT(message, ...) \
    do { printf(message, ##__VA_ARGS__); } while (0)

// ===================== dtype helpers =====================

static size_t DtypeSize(aclDataType dt)
{
    switch (dt) {
        case ACL_FLOAT:   return 4;
        case ACL_FLOAT16: return 2;
        case ACL_BF16:    return 2;
        case ACL_INT8:    return 1;
        case ACL_INT32:   return 4;
        case ACL_UINT8:   return 1;
        default:          return 0;
    }
}

static const char *DtypeName(aclDataType dt)
{
    switch (dt) {
        case ACL_FLOAT:   return "float32";
        case ACL_FLOAT16: return "float16";
        case ACL_BF16:    return "bfloat16";
        case ACL_INT8:    return "int8";
        case ACL_INT32:   return "int32";
        case ACL_UINT8:   return "uint8";
        default:          return "unknown";
    }
}

// ===================== fp16 / bf16 conversion =====================

static uint16_t FloatToFp16(float val)
{
    uint32_t f;
    memcpy(&f, &val, sizeof(f));
    uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000);
    int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = f & 0x7FFFFF;
    if (exp <= 0)  return sign;
    if (exp >= 31) return sign | 0x7C00;
    return sign | static_cast<uint16_t>(exp << 10) | static_cast<uint16_t>(mant >> 13);
}

static float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t result;
    if (exp == 0) {
        result = (mant == 0) ? sign : (sign | ((127 - 14) << 23) | (mant << 13));
    } else if (exp == 31) {
        result = sign | 0x7F800000 | (mant << 13);
    } else {
        result = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float r;
    memcpy(&r, &result, sizeof(r));
    return r;
}

static uint16_t FloatToBf16(float val)
{
    uint32_t f;
    memcpy(&f, &val, sizeof(f));
    return static_cast<uint16_t>(f >> 16);
}

static float Bf16ToFloat(uint16_t b)
{
    uint32_t v = static_cast<uint32_t>(b) << 16;
    float r;
    memcpy(&r, &v, sizeof(r));
    return r;
}

// ===================== typed byte conversion =====================

static std::vector<uint8_t> FloatToTypedBytes(const std::vector<float> &src, aclDataType dt)
{
    size_t n = src.size();
    size_t es = DtypeSize(dt);
    std::vector<uint8_t> out(n * es, 0);
    for (size_t i = 0; i < n; ++i) {
        switch (dt) {
            case ACL_FLOAT:   { memcpy(&out[i * 4], &src[i], 4); break; }
            case ACL_FLOAT16: { uint16_t h = FloatToFp16(src[i]); memcpy(&out[i * 2], &h, 2); break; }
            case ACL_BF16:    { uint16_t b = FloatToBf16(src[i]); memcpy(&out[i * 2], &b, 2); break; }
            case ACL_INT8:    { int8_t v = static_cast<int8_t>(src[i]); out[i] = static_cast<uint8_t>(v); break; }
            case ACL_INT32:   { int32_t v = static_cast<int32_t>(src[i]); memcpy(&out[i * 4], &v, 4); break; }
            case ACL_UINT8:   { out[i] = static_cast<uint8_t>(src[i]); break; }
            default: break;
        }
    }
    return out;
}

static std::vector<float> TypedBytesToFloat(const uint8_t *data, size_t count, aclDataType dt)
{
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        switch (dt) {
            case ACL_FLOAT:   { memcpy(&out[i], &data[i * 4], 4); break; }
            case ACL_FLOAT16: { uint16_t h; memcpy(&h, &data[i * 2], 2); out[i] = Fp16ToFloat(h); break; }
            case ACL_BF16:    { uint16_t b; memcpy(&b, &data[i * 2], 2); out[i] = Bf16ToFloat(b); break; }
            case ACL_INT8:    { out[i] = static_cast<float>(static_cast<int8_t>(data[i])); break; }
            case ACL_INT32:   { int32_t v; memcpy(&v, &data[i * 4], 4); out[i] = static_cast<float>(v); break; }
            case ACL_UINT8:   { out[i] = static_cast<float>(data[i]); break; }
            default: break;
        }
    }
    return out;
}

// ===================== reference ReLU + mask =====================

static void ComputeReluRef(const std::vector<float> &input,
                           std::vector<float> &refY,
                           std::vector<uint8_t> &refMask)
{
    size_t n = input.size();
    refY.resize(n);
    size_t maskBytes = (n + 7) / 8;
    refMask.assign(maskBytes, 0);
    for (size_t i = 0; i < n; ++i) {
        refY[i] = input[i] > 0.0f ? input[i] : 0.0f;
        if (input[i] > 0.0f) {
            refMask[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
        }
    }
}

// ===================== tensor helpers =====================

static int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t s = 1;
    for (auto d : shape) s *= d;
    return s;
}

static int CreateAclTensor(const void *hostData, size_t dataBytes,
                           const std::vector<int64_t> &shape,
                           aclDataType dataType, aclFormat format,
                           void **deviceAddr, aclTensor **tensor)
{
    auto ret = aclrtMalloc(deviceAddr, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, dataBytes, hostData, dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D failed: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0, format,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return -1);
    return 0;
}

// ===================== test case =====================

struct TestCase {
    std::string           name;
    aclDataType           dtype;
    std::vector<int64_t>  shape;
    float                 tolerance;
    int                   repeatCount;
    int                   dataPattern = 0;
};

static bool RunTestCase(const TestCase &tc, aclrtStream stream)
{
    LOG_PRINT("\n--- [%s] dtype=%s shape=(", tc.name.c_str(), DtypeName(tc.dtype));
    for (size_t i = 0; i < tc.shape.size(); ++i) LOG_PRINT("%s%ld", i ? "," : "", tc.shape[i]);
    LOG_PRINT(") elems=%ld repeat=%d ---\n", GetShapeSize(tc.shape), tc.repeatCount);

    int64_t elemCount = GetShapeSize(tc.shape);
    size_t  elemSize  = DtypeSize(tc.dtype);

    // --- generate float test data ---
    std::vector<float> floatInput(static_cast<size_t>(elemCount));
    switch (tc.dataPattern) {
        case 1:
            std::fill(floatInput.begin(), floatInput.end(), 0.0f);
            break;
        case 2:
            for (size_t i = 0; i < floatInput.size(); ++i)
                floatInput[i] = static_cast<float>((i % 127) + 1);
            break;
        case 3:
            for (size_t i = 0; i < floatInput.size(); ++i)
                floatInput[i] = -static_cast<float>((i % 127) + 1);
            break;
        default:
            for (size_t i = 0; i < floatInput.size(); ++i) {
                float val = static_cast<float>((i % 127) + 1);
                floatInput[i] = (i % 2 == 0) ? -val : val;
            }
            if (tc.dtype == ACL_UINT8) {
                for (size_t i = 0; i < floatInput.size(); ++i)
                    floatInput[i] = (i % 3 == 0) ? 0.0f : static_cast<float>((i % 200) + 1);
            }
            break;
    }

    // --- convert to target dtype, re-read as float for accurate reference ---
    std::vector<uint8_t> typedInput = FloatToTypedBytes(floatInput, tc.dtype);
    std::vector<float> actualFloatIn = TypedBytesToFloat(typedInput.data(),
                                                         static_cast<size_t>(elemCount), tc.dtype);
    std::vector<float>   refY;
    std::vector<uint8_t> refMask;
    ComputeReluRef(actualFloatIn, refY, refMask);

    // --- prepare device buffers ---
    size_t xBytes        = static_cast<size_t>(elemCount) * elemSize;
    size_t yBytes        = xBytes;
    size_t maskByteCount = static_cast<size_t>((elemCount + 7) / 8);
    size_t maskAlloc     = std::max(maskByteCount, static_cast<size_t>(256));

    std::vector<uint8_t> yInit(yBytes, 0);
    std::vector<uint8_t> maskInit(maskAlloc, 0);

    aclTensor *x = nullptr, *yOut = nullptr, *maskOut = nullptr;
    void *xDev = nullptr, *yDev = nullptr, *maskDev = nullptr;
    void *workspaceAddr = nullptr;
    bool ok = true;

    if (ok && CreateAclTensor(typedInput.data(), xBytes, tc.shape,
                              tc.dtype, ACL_FORMAT_NC1HWC0, &xDev, &x) != 0) {
        LOG_PRINT("  FAIL: create x tensor\n"); ok = false;
    }
    if (ok && CreateAclTensor(yInit.data(), yBytes, tc.shape,
                              tc.dtype, ACL_FORMAT_NC1HWC0, &yDev, &yOut) != 0) {
        LOG_PRINT("  FAIL: create y tensor\n"); ok = false;
    }
    if (ok && CreateAclTensor(maskInit.data(), maskAlloc, tc.shape,
                              ACL_UINT1, ACL_FORMAT_ND, &maskDev, &maskOut) != 0) {
        LOG_PRINT("  FAIL: create mask tensor\n"); ok = false;
    }

    // --- run kernel ---
    if (ok) {
        uint64_t workspaceSize = 0;
        aclOpExecutor *executor = nullptr;
        auto ret = aclnnReluV3GetWorkspaceSize(x, yOut, maskOut, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  FAIL: GetWorkspaceSize error %d\n", ret);
            ok = false;
        }
        if (ok && workspaceSize > 0) {
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) { LOG_PRINT("  FAIL: workspace malloc\n"); ok = false; }
        }

        if (ok) {
            // warmup
            ret = aclnnReluV3(workspaceAddr, workspaceSize, executor, stream);
            if (ret != ACL_SUCCESS) { LOG_PRINT("  FAIL: warmup aclnnReluV3 %d\n", ret); ok = false; }
            if (ok) aclrtSynchronizeStream(stream);
        }

        // timed runs (repeatCount - 1 additional)
        if (ok && tc.repeatCount > 1) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 1; r < tc.repeatCount && ok; ++r) {
                ret = aclnnReluV3GetWorkspaceSize(x, yOut, maskOut, &workspaceSize, &executor);
                if (ret != ACL_SUCCESS) { LOG_PRINT("  FAIL: GetWS iter %d err %d\n", r, ret); ok = false; break; }
                ret = aclnnReluV3(workspaceAddr, workspaceSize, executor, stream);
                if (ret != ACL_SUCCESS) { LOG_PRINT("  FAIL: ReluV3 iter %d err %d\n", r, ret); ok = false; break; }
            }
            if (ok) aclrtSynchronizeStream(stream);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            LOG_PRINT("  Perf: %d extra runs, total %.2f ms, avg %.4f ms/run\n",
                      tc.repeatCount - 1, ms, ms / (tc.repeatCount - 1));
        }
    }

    // --- verify ---
    int yErrors = 0, maskErrors = 0;
    if (ok) {
        std::vector<uint8_t> yHostOut(yBytes, 0);
        aclrtMemcpy(yHostOut.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        std::vector<float> actualY = TypedBytesToFloat(yHostOut.data(),
                                                       static_cast<size_t>(elemCount), tc.dtype);

        for (size_t i = 0; i < static_cast<size_t>(elemCount); ++i) {
            float diff = std::fabs(actualY[i] - refY[i]);
            if (diff > tc.tolerance) {
                if (yErrors < 5)
                    LOG_PRINT("  y[%zu] got=%f ref=%f diff=%f\n", i, actualY[i], refY[i], diff);
                ++yErrors;
            }
        }

        std::vector<uint8_t> maskHostOut(maskAlloc, 0);
        aclrtMemcpy(maskHostOut.data(), maskAlloc, maskDev, maskAlloc, ACL_MEMCPY_DEVICE_TO_HOST);

        for (size_t i = 0; i < static_cast<size_t>(elemCount); ++i) {
            uint8_t actual = (maskHostOut[i / 8] >> (i % 8)) & 1;
            uint8_t ref    = (refMask[i / 8] >> (i % 8)) & 1;
            if (actual != ref) {
                if (maskErrors < 5)
                    LOG_PRINT("  mask[%zu] got=%d ref=%d (input=%f)\n", i, actual, ref, actualFloatIn[i]);
                ++maskErrors;
            }
        }
    }

    // --- cleanup ---
    if (x)       aclDestroyTensor(x);
    if (yOut)    aclDestroyTensor(yOut);
    if (maskOut) aclDestroyTensor(maskOut);
    if (xDev)    aclrtFree(xDev);
    if (yDev)    aclrtFree(yDev);
    if (maskDev) aclrtFree(maskDev);
    if (workspaceAddr) aclrtFree(workspaceAddr);

    if (!ok) {
        LOG_PRINT("  => FAIL (runtime error)\n");
    } else if (yErrors == 0 && maskErrors == 0) {
        LOG_PRINT("  => PASS  y OK(%ld) mask OK(%ld bits)\n", elemCount, elemCount);
    } else {
        LOG_PRINT("  => FAIL  y_errors=%d mask_errors=%d\n", yErrors, maskErrors);
        ok = false;
    }
    return ok;
}

// ===================== main =====================

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);

    // elemCount >= 256 ensures mask DMA alignment (256 elems = 32 mask bytes)
    std::vector<TestCase> cases = {
        // ---- dtype coverage (256 elems, NC1HWC0 5D) ----
        {"dtype_float32",  ACL_FLOAT,   {1, 1, 4, 4, 16}, 1e-6f, 1},
        {"dtype_float16",  ACL_FLOAT16, {1, 1, 4, 4, 16}, 1e-2f, 1},
        {"dtype_bfloat16", ACL_BF16,    {1, 1, 4, 4, 16}, 5e-2f, 1},
        {"dtype_int8",     ACL_INT8,    {1, 1, 4, 4, 16}, 0.0f,  1},
        {"dtype_int32",    ACL_INT32,   {1, 1, 4, 4, 16}, 0.0f,  1},
        {"dtype_uint8",    ACL_UINT8,   {1, 1, 4, 4, 16}, 0.0f,  1},

        // ---- shape coverage (float32, NC1HWC0 5D) ----
        {"shape_256",   ACL_FLOAT, {1, 1, 1, 1, 256},  1e-6f, 1},
        {"shape_512",   ACL_FLOAT, {1, 1, 1, 2, 256},  1e-6f, 1},
        {"shape_2048",  ACL_FLOAT, {1, 2, 8, 8, 16},   1e-6f, 1},
        {"shape_16384", ACL_FLOAT, {1, 4, 16, 16, 16},  1e-6f, 1},
        {"shape_2304",  ACL_FLOAT, {1, 1, 3, 3, 256},  1e-6f, 1},

        // ---- performance (float32, 131072 elems, 100 runs) ----
        {"perf_131072",  ACL_FLOAT, {1, 8, 32, 32, 16}, 1e-6f, 100},

        // ---- boundary data patterns ----
        {"boundary_all_zero",      ACL_FLOAT,   {1, 1, 4, 4, 16}, 1e-6f, 1, 1},
        {"boundary_all_positive",  ACL_FLOAT,   {1, 1, 4, 4, 16}, 1e-6f, 1, 2},
        {"boundary_all_negative",  ACL_FLOAT,   {1, 1, 4, 4, 16}, 1e-6f, 1, 3},
        {"boundary_fp16_all_neg",  ACL_FLOAT16, {1, 1, 4, 4, 16}, 1e-2f, 1, 3},
        {"boundary_int8_all_neg",  ACL_INT8,    {1, 1, 4, 4, 16}, 0.0f,  1, 3},

        // ---- non-256-aligned element count (tail block in tiling) ----
        {"shape_nonalign_48",      ACL_FLOAT,   {1, 1, 1, 3, 16}, 1e-6f, 1},
        {"shape_nonalign_144",     ACL_FLOAT16, {1, 1, 3, 3, 16}, 1e-2f, 1},

        // ---- larger shape cross-dtype coverage ----
        {"shape_fp16_2048",        ACL_FLOAT16, {1, 2, 8, 8, 16}, 1e-2f, 1},
        {"shape_int8_2048",        ACL_INT8,    {1, 2, 8, 8, 16}, 0.0f,  1},
        {"shape_bf16_2048",        ACL_BF16,    {1, 2, 8, 8, 16}, 5e-2f, 1},
    };

    int passed = 0, failed = 0;
    for (const auto &tc : cases) {
        if (RunTestCase(tc, stream)) ++passed;
        else ++failed;
    }

    LOG_PRINT("\n============ Summary ============\n");
    LOG_PRINT("Total: %d  Passed: %d  Failed: %d\n", passed + failed, passed, failed);
    LOG_PRINT("=================================\n");

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return failed > 0 ? 1 : 0;
}
