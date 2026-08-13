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
 * A16S4 INT4 ND pertensor end-to-end test with golden comparison
 * Flow: weight_quant_preprocess (ND direct copy, MM_A16S4_ND_PERTENSOR)
 *       -> aclnnWeightQuantBatchMatmulV2 (INT4 ND weight, non-transposed)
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

int test_nd_pertensor(int64_t M, int64_t K, int64_t N)
{
    std::cout << "\n========== Test ND Pertensor ==========" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> int4_dist(-8, 7);

    // Weight: random INT4 values, packed 2 per byte, shape (K, N) non-transposed
    std::vector<int8_t> weight_int4_packed(K * N / 2);
    std::vector<int8_t> weight_int4_unpacked(K * N);
    for (int64_t i = 0; i < K * N; i++) {
        weight_int4_unpacked[i] = static_cast<int8_t>(int4_dist(rng));
    }
    for (int64_t i = 0; i < K * N; i += 2) {
        uint8_t uval1 = static_cast<uint8_t>(weight_int4_unpacked[i] & 0x0F);
        uint8_t uval2 = static_cast<uint8_t>(weight_int4_unpacked[i + 1] & 0x0F);
        // low nibble = even index, high nibble = odd index
        weight_int4_packed[i / 2] = static_cast<int8_t>((uval2 << 4) | uval1);
    }

    // Scale: per-channel, FP16-exact values
    const float scale_choices[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    std::uniform_int_distribution<int> scale_pick(0, 3);
    std::vector<uint16_t> scale(N);
    std::vector<float> scale_fp32(N);
    for (int64_t i = 0; i < N; i++) {
        scale[i] = float_to_fp16(scale_choices[scale_pick(rng)]);
        scale_fp32[i] = fp16_to_float(scale[i]); // golden uses the exact FP16 value seen by NPU
    }

    // X: FP16-exact values
    const float x_choices[4] = {-1.0f, -0.5f, 0.5f, 1.0f};
    std::uniform_int_distribution<int> x_pick(0, 3);
    std::vector<uint16_t> x(M * K);
    std::vector<float> x_fp32(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(x_choices[x_pick(rng)]);
        x_fp32[i] = fp16_to_float(x[i]); // golden uses the exact FP16 value seen by NPU
    }

    // CPU golden: dequant weight (per-channel) then matmul
    std::vector<float> weight_dequant(K * N);
    for (int64_t k = 0; k < K; k++) {
        for (int64_t n = 0; n < N; n++) {
            weight_dequant[k * N + n] = static_cast<float>(weight_int4_unpacked[k * N + n]) * scale_fp32[n];
        }
    }
    std::vector<float> y_golden(M * N, 0.0f);
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < N; n++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                sum += x_fp32[m * K + k] * weight_dequant[k * N + n];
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
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    CHECK_ACL(aclrtMalloc(&outWeightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(weightDevice, K * N / 2, weight_int4_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight");
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    // Tensors (all with explicit storageShape; INT4 uses the logical [K, N] shape)
    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND,
                                         xShape.data(), xShape.size(), xDevice);

    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = {N, 1}; // non-transposed
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(), 0,
                                              ACL_FORMAT_ND, weightShape.data(), weightShape.size(), weightDevice);

    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    // outWeight: ND INT4, same view/storage shape as weight (direct copy, no NZ conversion)
    aclTensor* outWeightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(),
                                                 0, ACL_FORMAT_ND, weightShape.data(), weightShape.size(),
                                                 outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(),
                                                0, ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND,
                                         yShape.data(), yShape.size(), yDevice);

    // 1) preprocess: ND direct copy (MM_A16S4_ND_PERTENSOR)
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
    std::vector<int8_t> outWeight_host(K * N / 2);
    CHECK_ACL(aclrtMemcpy(outWeight_host.data(), K * N / 2, outWeightDevice, K * N / 2, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy outWeight");
    int wDiff = 0;
    for (int64_t i = 0; i < K * N / 2; i++) {
        if (outWeight_host[i] != weight_int4_packed[i]) {
            wDiff++;
        }
    }
    std::cout << "outWeight vs input weight: byte diffs = " << wDiff << " / " << (K * N / 2) << std::endl;
    CHECK_RET(wDiff == 0, "ND pertensor outWeight must be identical to input weight");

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
    CHECK_RET(sDiff == 0, "ND pertensor outScale must be identical to input scale");

    // 2) wqbmmv2 with INT4 ND weight (non-transposed)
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
        maxDiff = std::max(maxDiff, diff);
        if (diff > 1e-2f) {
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
        std::cout << "✓ ND Pertensor test PASSED" << std::endl;
        return 0;
    }
    std::cerr << "✗ ND Pertensor test FAILED" << std::endl;
    return 1;
}

int main()
{
    std::cout << "=== A16S4 INT4 ND Pertensor End-to-End Test ===" << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int ret = 0;
    ret |= test_nd_pertensor(16, 256, 128);
    ret |= test_nd_pertensor(16, 512, 256);
    ret |= test_nd_pertensor(32, 128, 64);
    ret |= test_nd_pertensor(8, 1024, 512);

    aclrtResetDevice(0);
    aclFinalize();

    if (ret == 0) {
        std::cout << "\n========== ALL TESTS PASSED ==========" << std::endl;
        return 0;
    }
    std::cerr << "\n========== SOME TESTS FAILED ==========" << std::endl;
    return 1;
}
