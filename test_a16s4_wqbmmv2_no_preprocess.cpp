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
#include "acl/acl.h"
#include "aclnn_weight_quant_batch_matmul_v2.h"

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

int main()
{
    std::cout << "=== A16S4 INT4 wqbmmV2 Direct Test (No Preprocess) ===" << std::endl;

    int64_t M = 16, K = 256, N = 128;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    // Weight: INT32 carrier, shape [K, N/8] (packed), first row all 1s
    int64_t packedN = N / 8; // 128 / 8 = 16
    std::vector<int32_t> weight_host(K * packedN, 0);
    // Set first row: each INT32 = 0x11111111 (8 INT4 values of 1)
    for (int64_t n = 0; n < packedN; n++) {
        weight_host[n] = 0x11111111;
    }

    // Scale: FP16, all 1.0
    std::vector<uint16_t> scale(N);
    for (int64_t i = 0; i < N; i++)
        scale[i] = float_to_fp16(1.0f);

    // X: FP16, all 1.0
    std::vector<uint16_t> x(M * K);
    for (int64_t i = 0; i < M * K; i++)
        x[i] = float_to_fp16(1.0f);

    void *xDevice, *weightDevice, *scaleDevice, *yDevice, *workspace;
    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&weightDevice, K * packedN * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(
        aclrtMemcpy(weightDevice, K * packedN * 4, weight_host.data(), K * packedN * 4, ACL_MEMCPY_HOST_TO_DEVICE),
        "memcpy weight");
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    // X tensor: [M, K], FP16
    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, xDevice);

    // Weight tensor: [K, N/8], INT32, non-transposed stride [N/8, 1]
    std::vector<int64_t> weightShape = {K, packedN};
    std::vector<int64_t> weightStride = {packedN, 1};
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT32, weightStride.data(), 0,
                                              ACL_FORMAT_ND, nullptr, 0, weightDevice);

    // Scale tensor: [N], FP16
    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, nullptr, 0, scaleDevice);

    // Y tensor: [M, N], FP16
    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, yDevice);

    std::cout << "\nCalling wqbmmV2 directly (no preprocess)..." << std::endl;

    // Call wqbmmV2 directly with ND INT32 weight
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(xTensor, weightTensor, scaleTensor, nullptr, nullptr,
                                                             nullptr, nullptr, 0, yTensor, &workspaceSize, &executor);
    std::cout << "wqbmmV2 GetWorkspaceSize returned: " << ret << ", workspaceSize=" << workspaceSize << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cerr << "wqbmmV2 failed" << std::endl;
        return 1;
    }

    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");
    CHECK_ACL(aclnnWeightQuantBatchMatmulV2(workspace, workspaceSize, executor, stream), "wqbmmV2");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync");

    std::vector<uint16_t> y_actual_fp16(M * N);
    CHECK_ACL(aclrtMemcpy(y_actual_fp16.data(), M * N * 2, yDevice, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");

    std::cout << "\nResults (first 16 elements):" << std::endl;
    for (int i = 0; i < 16; i++) {
        std::cout << "y[0][" << i << "] = " << fp16_to_float(y_actual_fp16[i]) << " (expected 1.0)" << std::endl;
    }

    int correct = 0;
    for (int64_t i = 0; i < M * N; i++) {
        float val = fp16_to_float(y_actual_fp16[i]);
        if (std::abs(val - 1.0f) < 0.5f)
            correct++;
    }
    std::cout << "\nCorrect: " << correct << " / " << (M * N) << std::endl;

    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(yTensor);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(xDevice);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(yDevice);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    if (correct == M * N) {
        std::cout << "\n========== TEST PASSED ==========" << std::endl;
        return 0;
    } else {
        std::cerr << "\n========== TEST FAILED ==========" << std::endl;
        return 1;
    }
}
