/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <memory>
#include <vector>
#include <cstring>
#include <cmath>
#include <random>
#include <iomanip>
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

int test_per_channel(int64_t M, int64_t K, int64_t N)
{
    std::cout << "\n========== Test Per-Channel ==========" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    // Generate weight: first row all 1s, rest all 0s
    std::vector<int8_t> weight_int4_packed(K * N / 2);
    std::vector<int8_t> weight_int4_unpacked(K * N);
    for (int64_t k = 0; k < K; k++) {
        for (int64_t n = 0; n < N; n++) {
            int64_t idx = k * N + n;
            weight_int4_unpacked[idx] = (k == 0) ? 1 : 0;
        }
    }
    for (int64_t i = 0; i < K * N; i += 2) {
        int8_t val1 = weight_int4_unpacked[i];
        int8_t val2 = weight_int4_unpacked[i + 1];
        uint8_t uval1 = static_cast<uint8_t>(val1 & 0x0F);
        uint8_t uval2 = static_cast<uint8_t>(val2 & 0x0F);
        weight_int4_packed[i / 2] = static_cast<int8_t>((uval2 << 4) | uval1);
    }

    // Generate scale: all 1.0
    std::vector<float> scale_fp32(N, 1.0f);
    std::vector<uint16_t> scale(N);
    for (int64_t i = 0; i < N; i++) {
        scale[i] = float_to_fp16(scale_fp32[i]);
    }

    // Generate x: all 1.0
    std::vector<float> x_fp32(M * K, 1.0f);
    std::vector<uint16_t> x(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(x_fp32[i]);
    }

    // CPU Golden: y[m][n] = sum_k x[m][k] * weight[k][n] * scale[n]
    // Since only weight[0][n] = 1, y[m][n] = x[m][0] * 1 * 1 = 1
    std::vector<float> y_golden(M * N, 1.0f);

    aclDataType xDtype = ACL_FLOAT16;
    aclDataType weightDtype = ACL_INT4;
    aclDataType scaleDtype = ACL_FLOAT16;
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;
    int64_t kGroupSize = 0;
    int antiquantGroupSize = 0;

    void *xDevice = nullptr, *weightDevice = nullptr, *scaleDevice = nullptr;
    void *outWeightDevice = nullptr, *outScaleDevice = nullptr;
    void *yDevice = nullptr, *workspace = nullptr;

    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&weightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");

    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;
    // Try different storageShape orders
    std::cout << "Testing storageShape [N/16, K/16, 16, 16] = [" << outN << ", " << outK << ", 16, 16]" << std::endl;
    CHECK_ACL(aclrtMalloc(&outWeightDevice, outN * outK * 16 * 16, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(weightDevice, K * N / 2, weight_int4_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight");
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), xDtype, xStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, xDevice);

    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = {N, 1};
    std::vector<int64_t> weightStorageShape = {K, N};
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), weightDtype, weightStride.data(),
                                              0, ACL_FORMAT_ND, weightStorageShape.data(), weightStorageShape.size(),
                                              weightDevice);

    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    std::vector<int64_t> outWeightViewShape = {K, N};
    // Use [N/16, K/16, 16, 16] to match physical layout
    std::vector<int64_t> outWeightStorageShape = {outN, outK, 16, 16};
    aclTensor* outWeightTensor = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(), weightDtype,
                                                 nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape.data(),
                                                 outWeightStorageShape.size(), outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                                ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), xDtype, yStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, yDevice);

    // Preprocess
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    std::cout << "Calling preprocess with storageShape [N/16, K/16, 16, 16]..." << std::endl;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weightTensor, scaleTensor, nullptr, nullptr, xDtype,
                                                          xScaleDtype, kGroupSize, outWeightTensor, outScaleTensor,
                                                          nullptr, nullptr, &workspaceSize, &executor);
    std::cout << "preprocess GetWorkspaceSize returned: " << ret << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cerr << "Preprocess failed with storageShape [N/16, K/16, 16, 16]" << std::endl;
        return 1;
    }

    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");
    CHECK_ACL(aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");
    std::cout << "preprocess completed" << std::endl;

    // wqbmmNz
    workspaceSize = 0;
    executor = nullptr;
    CHECK_ACL(aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xTensor, outWeightTensor, outScaleTensor, nullptr, nullptr,
                                                            nullptr, nullptr, antiquantGroupSize, yTensor,
                                                            &workspaceSize, &executor),
              "wqbmmNz GetWorkspaceSize");

    if (workspaceSize > 0) {
        if (workspace)
            aclrtFree(workspace);
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace for wqbmmNz");
    }

    CHECK_ACL(aclnnWeightQuantBatchMatmulNz(workspace, workspaceSize, executor, stream), "wqbmmNz");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync wqbmmNz");

    std::vector<uint16_t> y_actual_fp16(M * N);
    CHECK_ACL(aclrtMemcpy(y_actual_fp16.data(), M * N * 2, yDevice, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");

    std::vector<float> y_actual(M * N);
    for (int64_t i = 0; i < M * N; i++) {
        y_actual[i] = fp16_to_float(y_actual_fp16[i]);
    }

    std::cout << "\nComparing with golden..." << std::endl;
    int mismatch_count = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < y_golden.size(); i++) {
        float diff = std::abs(y_golden[i] - y_actual[i]);
        max_diff = std::max(max_diff, diff);
        if (diff > 0.5f) {
            if (mismatch_count < 10) {
                std::cerr << "Mismatch at [" << i << "]: golden=" << y_golden[i] << ", actual=" << y_actual[i]
                          << ", diff=" << diff << std::endl;
            }
            mismatch_count++;
        }
    }

    std::cout << "Max abs diff: " << max_diff << std::endl;
    std::cout << "Mismatch count: " << mismatch_count << " / " << y_golden.size() << std::endl;

    // Cleanup
    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(outScaleTensor);
    aclDestroyTensor(yTensor);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(xDevice);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    aclrtFree(yDevice);
    aclrtDestroyStream(stream);

    if (mismatch_count == 0) {
        std::cout << "✓ Per-Channel test PASSED" << std::endl;
        return 0;
    } else {
        std::cerr << "✗ Per-Channel test FAILED" << std::endl;
        return 1;
    }
}

int main()
{
    std::cout << "=== A16S4 INT4 End-to-End Test with Correct StorageShape ===" << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int ret = test_per_channel(16, 256, 128);

    aclrtResetDevice(0);
    aclFinalize();

    if (ret == 0) {
        std::cout << "\n========== TEST PASSED ==========" << std::endl;
        return 0;
    } else {
        std::cerr << "\n========== TEST FAILED ==========" << std::endl;
        return 1;
    }
}
