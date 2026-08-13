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
#include <vector>
#include <cstring>
#include <cmath>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"
#include "aclnn_weight_quant_batch_matmul_nz.h"
#include "aclnn/opdev/op_executor.h"
#include "graph/types.h"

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
    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int64_t M = 16, K = 256, N = 128;

    std::cout << "=== All-1 Weight Test ===" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    // Generate weight: all 1s
    std::vector<int8_t> weight_int4_packed(K * N / 2);
    for (int64_t i = 0; i < K * N / 2; i++) {
        weight_int4_packed[i] = 0x11; // Both nibbles = 1
    }

    // Generate scale: all 1.0
    std::vector<uint16_t> scale(N, 0x3C00); // FP16 1.0

    // Generate x: all 1.0
    std::vector<uint16_t> x(M * K);
    for (int64_t i = 0; i < M * K; i++) {
        x[i] = float_to_fp16(1.0f);
    }

    // Expected: y[m][n] = sum_k(x[m][k] * weight[k][n] * scale[n]) = K * 1 * 1 = 256
    float expected = static_cast<float>(K);

    void *xDevice = nullptr, *weightDevice = nullptr, *scaleDevice = nullptr;
    void *outWeightDevice = nullptr, *outScaleDevice = nullptr;
    void *yDevice = nullptr, *workspace = nullptr;

    CHECK_ACL(aclrtMalloc(&xDevice, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    CHECK_ACL(aclrtMalloc(&weightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");

    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;
    int64_t outWeightBytes = outK * outN * 16 * 16 / 2;
    CHECK_ACL(aclrtMalloc(&outWeightDevice, outWeightBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");
    CHECK_ACL(aclrtMalloc(&yDevice, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");

    CHECK_ACL(aclrtMemcpy(xDevice, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    CHECK_ACL(aclrtMemcpy(weightDevice, K * N / 2, weight_int4_packed.data(), K * N / 2, ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy weight");
    CHECK_ACL(aclrtMemcpy(scaleDevice, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy scale");

    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = {N, 1};
    std::vector<int64_t> weightStorageShape = {K, N};
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(), 0,
                                              ACL_FORMAT_ND, weightStorageShape.data(), weightStorageShape.size(),
                                              weightDevice);

    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    std::vector<int64_t> outWeightViewShape = {K, N};
    std::vector<int64_t> outWeightStorageShape = {outN, outK, 16, 16}; // N-first: [N/16, K/16, 16, 16]
    aclTensor* outWeightTensor = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(), ACL_INT4,
                                                 nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape.data(),
                                                 outWeightStorageShape.size(), outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(),
                                                0, ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    // Preprocess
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

    // Dump first 16384 bytes of outWeight to verify data layout
    std::vector<uint8_t> outWeightDump(16384);
    CHECK_ACL(aclrtMemcpy(outWeightDump.data(), 16384, outWeightDevice, 16384, ACL_MEMCPY_DEVICE_TO_HOST),
              "memcpy dump");
    std::cout << "outWeight first 16384 bytes (hex, showing non-zero bytes):" << std::endl;
    int nonZeroCount = 0;
    for (int i = 0; i < 16384; i++) {
        if (outWeightDump[i] != 0) {
            nonZeroCount++;
        }
    }
    std::cout << "Non-zero bytes: " << nonZeroCount << " / 16384" << std::endl;
    std::cout << "First 256 bytes:" << std::endl;
    for (int i = 0; i < 256; i++) {
        printf("%02x ", outWeightDump[i]);
        if ((i + 1) % 16 == 0)
            printf("\n");
    }
    std::cout << std::endl;

    // 检查 preprocess 输出的 format
    std::cout << "Preprocess output format: " << static_cast<int>(outWeightTensor->GetStorageFormat()) << std::endl;
    std::cout << "  (FORMAT_FRACTAL_NZ=29, FORMAT_FRACTAL_NZ_C0_16=50)" << std::endl;

    // 尝试手动修改 format 为 FORMAT_FRACTAL_NZ
    std::cout << "\n=== Attempting to change format to FORMAT_FRACTAL_NZ ===" << std::endl;
    outWeightTensor->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
    std::cout << "After modification, format: " << static_cast<int>(outWeightTensor->GetStorageFormat()) << std::endl;

    // wqbmmNz
    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    aclTensor* xTensor = aclCreateTensor(xShape.data(), xShape.size(), ACL_FLOAT16, xStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, xDevice);

    std::vector<int64_t> antiScaleShape = {1, N};
    std::vector<int64_t> antiScaleStride = {N, 1};
    aclTensor* antiScaleTensor = aclCreateTensor(antiScaleShape.data(), antiScaleShape.size(), ACL_FLOAT16,
                                                 antiScaleStride.data(), 0, ACL_FORMAT_ND, nullptr, 0, outScaleDevice);

    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    aclTensor* yTensor = aclCreateTensor(yShape.data(), yShape.size(), ACL_FLOAT16, yStride.data(), 0, ACL_FORMAT_ND,
                                         nullptr, 0, yDevice);

    workspaceSize = 0;
    executor = nullptr;
    auto wqbmm_ret = aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(xTensor, outWeightTensor, antiScaleTensor, nullptr,
                                                                   nullptr, nullptr, nullptr, 0, yTensor,
                                                                   &workspaceSize, &executor);
    CHECK_ACL(wqbmm_ret, "wqbmmNz GetWorkspaceSize");

    if (workspaceSize > 0) {
        if (workspace)
            aclrtFree(workspace);
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace for wqbmmNz");
    }

    CHECK_ACL(aclnnWeightQuantBatchMatmulNz(workspace, workspaceSize, executor, stream), "wqbmmNz");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync wqbmmNz");

    std::vector<uint16_t> y_actual_fp16(M * N);
    CHECK_ACL(aclrtMemcpy(y_actual_fp16.data(), M * N * 2, yDevice, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy y");

    // Check results
    int errors = 0;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float actual = fp16_to_float(y_actual_fp16[m * N + n]);
            if (std::abs(actual - expected) > 1.0f) {
                if (errors < 10) {
                    std::cerr << "MISMATCH at [" << m << "," << n << "]: expected=" << expected << ", got=" << actual
                              << std::endl;
                }
                errors++;
            }
        }
    }

    if (errors == 0) {
        std::cout << "=== PASS: All values correct (expected " << expected << ") ===" << std::endl;
    } else {
        std::cerr << "=== FAIL: " << errors << " mismatches ===" << std::endl;
    }

    // Cleanup
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(outScaleTensor);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(antiScaleTensor);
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
    aclrtResetDevice(0);
    aclFinalize();

    return errors > 0 ? 1 : 0;
}
