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
 * A16S4 INT4 ND per-channel TRANSPOSED end-to-end test with golden comparison
 * Flow: weight_quant_preprocess (ND direct copy as-is, MM_A16S4_ND_PERTENSOR)
 *       -> aclnnWeightQuantBatchMatmulV2 (INT4 ND weight, transposed)
 *
 * Weight is stored transposed: logical view [K, N] with strides [1, K],
 * i.e. the physical buffer is a row-major [N, K] packed INT4 matrix
 * (the torch nn.Linear weight layout).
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

int test_nd_transposed(int64_t M, int64_t K, int64_t N)
{
    std::cout << "\n========== Test ND Per-Channel Transposed ==========" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> int4_dist(-8, 7);

    // Weight stored transposed: physical row-major [N, K] INT4 (packed 2 per byte along K).
    // Logical weight for the matmul: W[k][n] = Wt[n][k].
    std::vector<int8_t> weight_t_unpacked(N * K); // [N, K] row-major
    for (int64_t i = 0; i < N * K; i++) {
        weight_t_unpacked[i] = static_cast<int8_t>(int4_dist(rng));
    }
    std::vector<int8_t> weight_packed(N * K / 2);
    for (int64_t e = 0; e < N * K; e += 2) {
        uint8_t uval1 = static_cast<uint8_t>(weight_t_unpacked[e] & 0x0F);
        uint8_t uval2 = static_cast<uint8_t>(weight_t_unpacked[e + 1] & 0x0F);
        // low nibble = even physical offset, high nibble = odd physical offset
        weight_packed[e / 2] = static_cast<int8_t>((uval2 << 4) | uval1);
    }

    // Scale: per-channel [N], FP16-exact values
    const float scale_choices[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    std::uniform_int_distribution<int> scale_pick(0, 3);
    std::vector<uint16_t> scale(N);
    std::vector<float> scale_fp32(N);
    for (int64_t i = 0; i < N; i++) {
        scale[i] = float_to_fp16(scale_choices[scale_pick(rng)]);
        scale_fp32[i] = fp16_to_float(scale[i]); // golden uses the exact FP16 value seen by NPU
    }

    // X: [M, K], FP16-exact values
    const float x_choices[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
    std::uniform_int_distribution<int> x_pick(0, 3);
    std::vector<uint16_t> x(M * K);
    std::vector<float> x_fp32(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(x_choices[x_pick(rng)]);
        x_fp32[i] = fp16_to_float(x[i]); // golden uses the exact FP16 value seen by NPU
    }

    // CPU golden: y[m][n] = sum_k x[m][k] * Wt[n][k] * scale[n]
    std::vector<float> y_golden(M * N, 0.0f);
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                sum += x_fp32[m * K + k] * static_cast<float>(weight_t_unpacked[n * K + k]) * scale_fp32[n];
            }
            y_golden[m * N + n] = sum;
        }
    }

    // Device buffers
    void *xDevice = nullptr, *weightDevice = nullptr, *scaleDevice = nullptr;
    void *outWeightDevice = nullptr, *outScaleDevice = nullptr;
    void *yDevice = nullptr, *workspace = nullptr;

    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&weightDevice, N * K / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    CHECK_ACL(aclrtMalloc(&outWeightDevice, N * K / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(weightDevice, N * K / 2, weight_packed.data(), N * K / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight");
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    // Tensors (all with explicit storageShape; INT4 uses the logical [K, N] shape).
    // Transposed weight: logical view [K, N] with strides [1, K].
    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND,
                                         xShape.data(), xShape.size(), xDevice);

    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = {1, K}; // transposed
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(), 0,
                                              ACL_FORMAT_ND, weightShape.data(), weightShape.size(), weightDevice);

    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    // outWeight: ND INT4, same transposed view as weight (direct copy as-is)
    aclTensor* outWeightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(),
                                                 0, ACL_FORMAT_ND, weightShape.data(), weightShape.size(),
                                                 outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(),
                                                0, ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND,
                                         yShape.data(), yShape.size(), yDevice);

    // 1) preprocess: ND direct copy (MM_A16S4_ND_PERTENSOR), transposed weight returned as-is
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weightTensor, scaleTensor, nullptr, nullptr, ACL_FLOAT16,
                                                          ACL_DT_UNDEFINED, 0, outWeightTensor, outScaleTensor, nullptr,
                                                          nullptr, &workspaceSize, &executor);
    CHECK_ACL(ret, "preprocess GetWorkspaceSize");

    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");
    CHECK_ACL(aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");

    // Verify preprocessed weight/scale content (ND direct copy should be bit-identical)
    std::vector<int8_t> outWeight_host(N * K / 2);
    CHECK_ACL(aclrtMemcpy(outWeight_host.data(), N * K / 2, outWeightDevice, N * K / 2, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy outWeight");
    int wDiff = 0;
    for (int64_t i = 0; i < N * K / 2; i++) {
        if (outWeight_host[i] != weight_packed[i]) {
            wDiff++;
        }
    }
    std::cout << "outWeight vs input weight: byte diffs = " << wDiff << " / " << (N * K / 2) << std::endl;
    CHECK_RET(wDiff == 0, "ND transposed outWeight must be identical to input weight");

    std::vector<uint16_t> outScale_host(N, 0);
    CHECK_ACL(aclrtMemcpy(outScale_host.data(), N * 2, outScaleDevice, N * 2, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy outScale");
    int sDiff = 0;
    for (int64_t i = 0; i < N; i++) {
        if (outScale_host[i] != scale[i]) {
            sDiff++;
        }
    }
    std::cout << "outScale vs input scale: element diffs = " << sDiff << " / " << N << std::endl;
    CHECK_RET(sDiff == 0, "ND transposed outScale must be identical to input scale");

    // 2) wqbmmv2 with transposed INT4 ND weight
    workspaceSize = 0;
    executor = nullptr;
    ret = aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(xTensor, outWeightTensor, outScaleTensor, nullptr, nullptr,
                                                        nullptr, nullptr, 0, yTensor, &workspaceSize, &executor);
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
        std::cout << "✓ ND Transposed test PASSED" << std::endl;
        return 0;
    }
    std::cerr << "✗ ND Transposed test FAILED" << std::endl;
    return 1;
}

int main()
{
    std::cout << "=== A16S4 INT4 ND Per-Channel Transposed End-to-End Test ===" << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int ret = 0;
    ret |= test_nd_transposed(16, 256, 128);
    ret |= test_nd_transposed(16, 512, 256);
    ret |= test_nd_transposed(32, 128, 64);
    ret |= test_nd_transposed(8, 1024, 512);

    aclrtResetDevice(0);
    aclFinalize();

    if (ret == 0) {
        std::cout << "\n========== ALL TESTS PASSED ==========" << std::endl;
        return 0;
    }
    std::cerr << "\n========== SOME TESTS FAILED ==========" << std::endl;
    return 1;
}
