/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * A16S4 INT4 NZ per-channel 变体 e2e 测试:
 *   1. 带 bias (FP16)
 *   2. BF16 x/scale
 *   3. K/N 非 16 对齐 (NZ padding)
 *   4. per-channel scale 传 2D [1, N] 形式
 * 流程均为: weight_quant_preprocess (ND->NZ_C0_16) -> aclnnWeightQuantBatchMatmulNz
 */
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <random>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"
#include "aclnn_weight_quant_batch_matmul_nz.h"

#define CHECK_RET(cond, msg)                            \
    do {                                                \
        if (!(cond)) {                                  \
            std::cerr << "ERROR: " << msg << std::endl; \
            return 1;                                   \
        }                                               \
    } while (0)

#define CHECK_ACL(ret, msg)                                                      \
    do {                                                                         \
        if ((ret) != ACL_SUCCESS) {                                              \
            std::cerr << "ACL ERROR: " << msg << ", ret=" << (ret) << std::endl; \
            return 1;                                                            \
        }                                                                        \
    } while (0)

uint16_t float_to_fp16(float f)
{
    uint32_t x = *reinterpret_cast<uint32_t*>(&f);
    uint16_t h = ((x >> 16) & 0x8000) | ((((x & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) | ((x >> 13) & 0x03ff);
    return h;
}

float fp16_to_float(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exponent = (h & 0x7c00) >> 10;
    uint32_t mantissa = (h & 0x03ff);

    if (exponent == 0) {
        if (mantissa == 0) {
            uint32_t result = sign;
            return *reinterpret_cast<float*>(&result);
        }
        exponent = 1;
    }

    uint32_t result = sign | ((exponent + 112) << 23) | (mantissa << 13);
    return *reinterpret_cast<float*>(&result);
}

uint16_t float_to_bf16(float f)
{
    uint32_t x = *reinterpret_cast<uint32_t*>(&f);
    return static_cast<uint16_t>(x >> 16);
}

float bf16_to_float(uint16_t h)
{
    uint32_t x = static_cast<uint32_t>(h) << 16;
    return *reinterpret_cast<float*>(&x);
}

struct TestCfg {
    int64_t M, K, N;
    bool withBias = false;
    bool useBf16 = false; // x/scale/y 用 BF16
    bool scale2D = false; // per-channel scale 传 [1, N]
};

int RunVariant(const TestCfg& cfg)
{
    int64_t M = cfg.M, K = cfg.K, cfgN = cfg.N;
    std::cout << "\n===== Variant: M=" << M << " K=" << K << " N=" << cfgN << " bias=" << cfg.withBias
              << " bf16=" << cfg.useBf16 << " scale2D=" << cfg.scale2D << " =====" << std::endl;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> int4_dist(-8, 7);

    // weight: random INT4, [K,N] non-transposed packed
    std::vector<int8_t> w_unpacked(K * cfgN);
    for (auto& v : w_unpacked) {
        v = static_cast<int8_t>(int4_dist(rng));
    }
    std::vector<int8_t> w_packed(K * cfgN / 2);
    for (int64_t e = 0; e < K * cfgN; e += 2) {
        w_packed[e / 2] = static_cast<int8_t>(((w_unpacked[e + 1] & 0xF) << 4) | (w_unpacked[e] & 0xF));
    }

    aclDataType ioDtype = cfg.useBf16 ? ACL_BF16 : ACL_FLOAT16;
    auto to_io = cfg.useBf16 ? float_to_bf16 : float_to_fp16;
    auto from_io = cfg.useBf16 ? bf16_to_float : fp16_to_float;

    // scale: per-channel, exact values
    const float sc[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    std::uniform_int_distribution<int> sp(0, 3);
    std::vector<uint16_t> scale(cfgN);
    std::vector<float> scale_f(cfgN);
    for (int64_t i = 0; i < cfgN; i++) {
        scale[i] = to_io(sc[sp(rng)]);
        scale_f[i] = from_io(scale[i]);
    }

    // x: exact values
    const float xc[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
    std::uniform_int_distribution<int> xp(0, 3);
    std::vector<uint16_t> x(M * K);
    std::vector<float> x_f(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = to_io(xc[xp(rng)]);
        x_f[i] = from_io(x[i]);
    }

    // bias: per-channel [N], exact values
    std::vector<uint16_t> bias(cfgN);
    std::vector<float> bias_f(cfgN, 0.0f);
    if (cfg.withBias) {
        for (int64_t i = 0; i < cfgN; i++) {
            bias[i] = to_io(xc[xp(rng)]);
            bias_f[i] = from_io(bias[i]);
        }
    }

    // CPU golden: y = x @ (w * scale) + bias
    std::vector<float> y_golden(M * cfgN, 0.0f);
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < cfgN; n++) {
            float sum = cfg.withBias ? bias_f[n] : 0.0f;
            for (int64_t k = 0; k < K; k++) {
                sum += x_f[m * K + k] * static_cast<float>(w_unpacked[k * cfgN + n]) * scale_f[n];
            }
            y_golden[m * cfgN + n] = sum;
        }
    }

    int64_t outK = (K + 15) / 16;
    int64_t outN = (cfgN + 15) / 16;
    int64_t outWeightBytes = outK * outN * 16 * 16 / 2;
    size_t ioSize = cfg.useBf16 ? 2 : 2;

    void *xD = nullptr, *wD = nullptr, *sD = nullptr, *bD = nullptr;
    void *owD = nullptr, *osD = nullptr, *obD = nullptr, *yD = nullptr, *ws = nullptr;
    CHECK_ACL(aclrtMalloc(&xD, M * K * ioSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&wD, K * cfgN / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&sD, cfgN * ioSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    CHECK_ACL(aclrtMalloc(&bD, cfgN * ioSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc bias");
    CHECK_ACL(aclrtMalloc(&owD, outWeightBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&osD, cfgN * ioSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&obD, cfgN * ioSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outBias");
    CHECK_ACL(aclrtMalloc(&yD, M * cfgN * ioSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    CHECK_ACL(aclrtMemcpy(xD, M * K * ioSize, x.data(), M * K * ioSize, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(wD, K * cfgN / 2, w_packed.data(), K * cfgN / 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy w");
    CHECK_ACL(aclrtMemcpy(sD, cfgN * ioSize, scale.data(), cfgN * ioSize, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");
    if (cfg.withBias) {
        CHECK_ACL(aclrtMemcpy(bD, cfgN * ioSize, bias.data(), cfgN * ioSize, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy bias");
    }

    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xT = aclCreateTensor(xShape.data(), 2, ioDtype, xStride.data(), 0, ACL_FORMAT_ND, xShape.data(), 2, xD);

    std::vector<int64_t> wShape = {K, cfgN};
    std::vector<int64_t> wStride = {cfgN, 1};
    aclTensor* wT = aclCreateTensor(wShape.data(), 2, ACL_INT4, wStride.data(), 0, ACL_FORMAT_ND, wShape.data(), 2, wD);

    std::vector<int64_t> sShape = cfg.scale2D ? std::vector<int64_t>{1, cfgN} : std::vector<int64_t>{cfgN};
    std::vector<int64_t> sStride = cfg.scale2D ? std::vector<int64_t>{cfgN, 1} : std::vector<int64_t>{1};
    aclTensor* sT = aclCreateTensor(sShape.data(), sShape.size(), ioDtype, sStride.data(), 0, ACL_FORMAT_ND,
                                    sShape.data(), sShape.size(), sD);

    std::vector<int64_t> bShape = {cfgN};
    std::vector<int64_t> bStride = {1};
    aclTensor* bT = nullptr;
    aclTensor* obT = nullptr;
    if (cfg.withBias) {
        bT = aclCreateTensor(bShape.data(), 1, ioDtype, bStride.data(), 0, ACL_FORMAT_ND, bShape.data(), 1, bD);
        obT = aclCreateTensor(bShape.data(), 1, ioDtype, bStride.data(), 0, ACL_FORMAT_ND, bShape.data(), 1, obD);
    }

    std::vector<int64_t> owViewShape = {K, cfgN};
    std::vector<int64_t> owStorageShape = {outN, outK, 16, 16};
    aclTensor* owT = aclCreateTensor(owViewShape.data(), 2, ACL_INT4, nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_16,
                                     owStorageShape.data(), 4, owD);

    aclTensor* osT = aclCreateTensor(sShape.data(), sShape.size(), ioDtype, sStride.data(), 0, ACL_FORMAT_ND,
                                     sShape.data(), sShape.size(), osD);

    std::vector<int64_t> yShape = {M, cfgN};
    std::vector<int64_t> yStride = {cfgN, 1};
    aclTensor* yT = aclCreateTensor(yShape.data(), 2, ioDtype, yStride.data(), 0, ACL_FORMAT_ND, yShape.data(), 2, yD);

    // preprocess
    uint64_t wsSize = 0;
    aclOpExecutor* ex = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(wT, sT, nullptr, bT, ioDtype, ACL_DT_UNDEFINED, 0, owT, osT,
                                                          nullptr, obT, &wsSize, &ex);
    CHECK_ACL(ret, "preprocess GetWorkspaceSize");
    if (wsSize > 0) {
        CHECK_ACL(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws");
    }
    aclrtStream st = nullptr;
    CHECK_ACL(aclrtCreateStream(&st), "stream");
    CHECK_ACL(aclnnWeightQuantPreprocess(ws, wsSize, ex, st), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(st), "sync preprocess");

    // wqbmmNz (antiquantScale 用 [1, N] 形式)
    std::vector<int64_t> asShape = {1, cfgN};
    std::vector<int64_t> asStride = {cfgN, 1};
    aclTensor* asT = aclCreateTensor(asShape.data(), 2, ioDtype, asStride.data(), 0, ACL_FORMAT_ND, asShape.data(), 2,
                                     osD);

    wsSize = 0;
    ex = nullptr;
    ret = aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xT, owT, asT, nullptr, nullptr, nullptr, obT, 0, yT, &wsSize,
                                                        &ex);
    CHECK_ACL(ret, "wqbmmNz GetWorkspaceSize");
    if (wsSize > 0) {
        if (ws != nullptr) {
            aclrtFree(ws);
        }
        CHECK_ACL(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws2");
    }
    CHECK_ACL(aclnnWeightQuantBatchMatmulNz(ws, wsSize, ex, st), "wqbmmNz");
    CHECK_ACL(aclrtSynchronizeStream(st), "sync wqbmmNz");

    std::vector<uint16_t> yh(M * cfgN);
    CHECK_ACL(aclrtMemcpy(yh.data(), M * cfgN * ioSize, yD, M * cfgN * ioSize, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");

    int mismatch = 0;
    float maxDiff = 0.0f;
    // bf16 输出舍入相对误差可达 ~0.4%(2^-8)，阈值按 dtype 区分
    float atol = cfg.useBf16 ? 1e-1f : 1e-2f;
    float rtol = cfg.useBf16 ? 1e-2f : 1e-3f;
    for (int64_t i = 0; i < M * cfgN; i++) {
        float actual = from_io(yh[i]);
        float diff = std::abs(actual - y_golden[i]);
        float relDiff = diff / (std::abs(y_golden[i]) + 1e-8f);
        maxDiff = std::max(maxDiff, diff);
        if (diff > atol && relDiff > rtol) {
            if (mismatch < 10) {
                std::cerr << "Mismatch at [" << i << "]: golden=" << y_golden[i] << ", actual=" << actual << std::endl;
            }
            mismatch++;
        }
    }
    std::cout << "Max abs diff: " << maxDiff << ", Mismatch: " << mismatch << " / " << (M * cfgN) << std::endl;

    aclDestroyTensor(xT);
    aclDestroyTensor(wT);
    aclDestroyTensor(sT);
    aclDestroyTensor(owT);
    aclDestroyTensor(osT);
    aclDestroyTensor(asT);
    aclDestroyTensor(yT);
    if (bT != nullptr) {
        aclDestroyTensor(bT);
        aclDestroyTensor(obT);
    }
    if (ws != nullptr) {
        aclrtFree(ws);
    }
    aclrtFree(xD);
    aclrtFree(wD);
    aclrtFree(sD);
    aclrtFree(bD);
    aclrtFree(owD);
    aclrtFree(osD);
    aclrtFree(obD);
    aclrtFree(yD);
    aclrtDestroyStream(st);

    if (mismatch == 0) {
        std::cout << "✓ Variant PASSED" << std::endl;
        return 0;
    }
    std::cerr << "✗ Variant FAILED" << std::endl;
    return 1;
}

int main()
{
    std::cout << "=== A16S4 INT4 NZ Per-Channel Variants Test ===" << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int ret = 0;

    TestCfg base{16, 256, 128, false, false, false};
    ret |= RunVariant(base);

    TestCfg withBias{16, 256, 128, true, false, false};
    ret |= RunVariant(withBias);

    TestCfg bf16{16, 256, 128, false, true, false};
    ret |= RunVariant(bf16);

    TestCfg bf16Bias{16, 256, 128, true, true, false};
    ret |= RunVariant(bf16Bias);

    TestCfg pad{16, 250, 120, false, false, false}; // K/N 非 16 对齐
    ret |= RunVariant(pad);

    TestCfg tinyN{16, 256, 4, false, false, false}; // N=4: 偶数但非 16 对齐(单 N-block,重度 padding)
    ret |= RunVariant(tinyN);

    TestCfg tinyN2{16, 128, 2, false, false, false}; // N=2: 最小偶数
    ret |= RunVariant(tinyN2);

    TestCfg tinyK{16, 34, 128, false, false, false}; // K 非 16 对齐且非 32 倍数
    ret |= RunVariant(tinyK);

    TestCfg scale2d{16, 256, 128, false, false, true};
    ret |= RunVariant(scale2d);

    aclrtResetDevice(0);
    aclFinalize();

    if (ret == 0) {
        std::cout << "\n========== ALL VARIANT TESTS PASSED ==========" << std::endl;
        return 0;
    }
    std::cerr << "\n========== SOME TESTS FAILED ==========" << std::endl;
    return 1;
}
