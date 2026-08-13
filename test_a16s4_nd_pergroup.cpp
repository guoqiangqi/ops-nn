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
 * A16S4 INT4 ND per-group end-to-end test with golden comparison
 * Flow: weight_quant_preprocess (ND direct copy as-is, MM_A16S4_ND_PERGROUP)
 *       -> aclnnWeightQuantBatchMatmulV2 (INT4 ND weight, per-group scale)
 *
 * Covers both transposed weight (logical [K,N] strides [1,K]) and
 * non-transposed weight ([K,N] strides [N,1]). Note wqbmmv2 requires the
 * per-group scale layout to be consistent with the weight: transposed weight
 * needs transposed scale (view [G,N] strides [1,G]).
 */
#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <random>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"
#include "aclnn_weight_quant_batch_matmul_v2.h"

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

static std::vector<int8_t> _weight_logical; // logical [K,N] unpacked weight, set per test case

int test_nd_pergroup(int64_t M, int64_t K, int64_t N, int64_t groupSize, bool transposed)
{
    std::cout << "\n========== Test ND Per-Group (" << (transposed ? "transposed" : "non-transposed")
              << ") ==========" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << ", groupSize=" << groupSize << std::endl;

    CHECK_RET(K % groupSize == 0, "K must be divisible by groupSize");
    int64_t G = K / groupSize;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> int4_dist(-8, 7);

    // Weight physical buffer:
    //  - non-transposed: [K, N] row-major packed INT4 (logical [K,N])
    //  - transposed:     [N, K] row-major packed INT4 (logical [K,N] = its transpose)
    std::vector<int8_t> weight_packed(K * N / 2);
    {
        std::vector<int8_t> w_unpacked(K * N);
        for (auto& v : w_unpacked) {
            v = static_cast<int8_t>(int4_dist(rng));
        }
        for (int64_t k = 0; k < K; k++) {
            for (int64_t n = 0; n < N; n++) {
                int64_t e = transposed ? (n * K + k) : (k * N + n); // physical element offset
                uint8_t uv = static_cast<uint8_t>(w_unpacked[k * N + n] & 0x0F);
                if (e % 2 == 0) {
                    weight_packed[e / 2] = static_cast<int8_t>((weight_packed[e / 2] & 0xF0) | uv);
                } else {
                    weight_packed[e / 2] = static_cast<int8_t>((weight_packed[e / 2] & 0x0F) | (uv << 4));
                }
            }
        }
        // keep unpacked logical weight for golden
        _weight_logical = w_unpacked;
    }

    // Scale: per-group. transposed weight needs transposed scale (view [G,N] strides [1,G],
    // physical [N,G]); non-transposed weight needs contiguous scale [G,N].
    const float scale_choices[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    std::uniform_int_distribution<int> scale_pick(0, 3);
    std::vector<float> scale_gn(G * N);
    for (auto& s : scale_gn) {
        s = scale_choices[scale_pick(rng)];
    }
    std::vector<uint16_t> scale(G * N);    // physical buffer
    std::vector<float> scale_exact(G * N); // exact fp16 values in [G,N] logical order
    for (int64_t g = 0; g < G; g++) {
        for (int64_t n = 0; n < N; n++) {
            uint16_t h = float_to_fp16(scale_gn[g * N + n]);
            scale_exact[g * N + n] = fp16_to_float(h);
            int64_t e = transposed ? (n * G + g) : (g * N + n);
            scale[e] = h;
        }
    }

    // X: [M, K] fp16-exact
    const float x_choices[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
    std::uniform_int_distribution<int> x_pick(0, 3);
    std::vector<uint16_t> x(M * K);
    std::vector<float> x_exact(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(x_choices[x_pick(rng)]);
        x_exact[i] = fp16_to_float(x[i]);
    }

    // CPU golden: y[m][n] = sum_k x[m][k] * W[k][n] * scale[k/gs][n]
    std::vector<float> y_golden(M * N, 0.0f);
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                sum += x_exact[m * K + k] * static_cast<float>(_weight_logical[k * N + n]) *
                       scale_exact[(k / groupSize) * N + n];
            }
            y_golden[m * N + n] = sum;
        }
    }

    // Device buffers
    void *xDevice = nullptr, *weightDevice = nullptr, *scaleDevice = nullptr;
    void *outWeightDevice = nullptr, *outScaleDevice = nullptr;
    void *yDevice = nullptr, *workspace = nullptr;

    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&weightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, G * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    CHECK_ACL(aclrtMalloc(&outWeightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, G * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(weightDevice, K * N / 2, weight_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight");
    CHECK_ACL(aclrtMemcpy(scaleDevice, G * N * 2, scale.data(), G * N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND,
                                         xShape.data(), xShape.size(), xDevice);

    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = transposed ? std::vector<int64_t>{1, K} : std::vector<int64_t>{N, 1};
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(), 0,
                                              ACL_FORMAT_ND, weightShape.data(), weightShape.size(), weightDevice);

    std::vector<int64_t> scaleShape = {G, N};
    std::vector<int64_t> scaleStride = transposed ? std::vector<int64_t>{1, G} : std::vector<int64_t>{N, 1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    // outWeight: ND INT4, same view as weight (direct copy as-is)
    aclTensor* outWeightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(),
                                                 0, ACL_FORMAT_ND, weightShape.data(), weightShape.size(),
                                                 outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(),
                                                0, ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND,
                                         yShape.data(), yShape.size(), yDevice);

    // 1) preprocess: ND direct copy (MM_A16S4_ND_PERGROUP)
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weightTensor, scaleTensor, nullptr, nullptr, ACL_FLOAT16,
                                                          ACL_DT_UNDEFINED, groupSize, outWeightTensor, outScaleTensor,
                                                          nullptr, nullptr, &workspaceSize, &executor);
    CHECK_ACL(ret, "preprocess GetWorkspaceSize");

    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");
    CHECK_ACL(aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");

    // Verify direct-copy outputs are bit-identical to inputs
    std::vector<int8_t> outWeight_host(K * N / 2);
    CHECK_ACL(aclrtMemcpy(outWeight_host.data(), K * N / 2, outWeightDevice, K * N / 2, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy outWeight");
    int wDiff = 0;
    for (int64_t i = 0; i < K * N / 2; i++) {
        if (outWeight_host[i] != weight_packed[i]) {
            wDiff++;
        }
    }
    std::cout << "outWeight vs input weight: byte diffs = " << wDiff << " / " << (K * N / 2) << std::endl;
    CHECK_RET(wDiff == 0, "ND per-group outWeight must be identical to input weight");

    std::vector<uint16_t> outScale_host(G * N, 0);
    CHECK_ACL(aclrtMemcpy(outScale_host.data(), G * N * 2, outScaleDevice, G * N * 2, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy outScale");
    int sDiff = 0;
    for (int64_t i = 0; i < G * N; i++) {
        if (outScale_host[i] != scale[i]) {
            sDiff++;
        }
    }
    std::cout << "outScale vs input scale: element diffs = " << sDiff << " / " << (G * N) << std::endl;
    CHECK_RET(sDiff == 0, "ND per-group outScale must be identical to input scale");

    // 2) wqbmmv2 with INT4 ND weight + per-group scale
    workspaceSize = 0;
    executor = nullptr;
    ret = aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(xTensor, outWeightTensor, outScaleTensor, nullptr, nullptr,
                                                        nullptr, nullptr, groupSize, yTensor, &workspaceSize,
                                                        &executor);
    CHECK_ACL(ret, "wqbmmV2 GetWorkspaceSize");

    if (workspaceSize > 0) {
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace wqbmmV2");
    }

    CHECK_ACL(aclnnWeightQuantBatchMatmulV2(workspace, workspaceSize, executor, stream), "wqbmmV2");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync wqbmmV2");

    // Compare with golden
    std::vector<uint16_t> y_actual_fp16(M * N);
    CHECK_ACL(aclrtMemcpy(y_actual_fp16.data(), M * N * 2, yDevice, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");

    int mismatch = 0;
    float maxDiff = 0.0f;
    for (int64_t i = 0; i < M * N; i++) {
        float actual = fp16_to_float(y_actual_fp16[i]);
        float diff = std::abs(actual - y_golden[i]);
        float relDiff = diff / (std::abs(y_golden[i]) + 1e-8f);
        maxDiff = std::max(maxDiff, diff);
        // fp16 rounding at large magnitude can differ by 1 ulp from the fp32 golden
        if (diff > 1e-2f && relDiff > 1e-3f) {
            if (mismatch < 10) {
                std::cerr << "Mismatch at [" << i << "]: golden=" << y_golden[i] << ", actual=" << actual << std::endl;
            }
            mismatch++;
        }
    }
    std::cout << "Max abs diff: " << maxDiff << std::endl;
    std::cout << "Mismatch count: " << mismatch << " / " << (M * N) << std::endl;

    // Cleanup
    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(outScaleTensor);
    aclDestroyTensor(yTensor);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(xDevice);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    aclrtFree(yDevice);
    aclrtDestroyStream(stream);

    if (mismatch == 0) {
        std::cout << "✓ ND Per-Group test PASSED" << std::endl;
        return 0;
    }
    std::cerr << "✗ ND Per-Group test FAILED" << std::endl;
    return 1;
}

int main()
{
    std::cout << "=== A16S4 INT4 ND Per-Group End-to-End Test ===" << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int ret = 0;
    // transposed weight
    ret |= test_nd_pergroup(16, 256, 128, 64, true);
    ret |= test_nd_pergroup(16, 512, 256, 128, true);
    // non-transposed weight
    ret |= test_nd_pergroup(16, 256, 128, 64, false);
    ret |= test_nd_pergroup(16, 512, 256, 128, false);
    ret |= test_nd_pergroup(8, 1024, 512, 256, false);

    aclrtResetDevice(0);
    aclFinalize();

    if (ret == 0) {
        std::cout << "\n========== ALL TESTS PASSED ==========" << std::endl;
        return 0;
    }
    std::cerr << "\n========== SOME TESTS FAILED ==========" << std::endl;
    return 1;
}
