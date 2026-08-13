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
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"

#define CHECK_ACL(ret, msg)                                                      \
    do {                                                                         \
        if ((ret) != ACL_SUCCESS) {                                              \
            std::cerr << "ACL ERROR: " << msg << ", ret=" << (ret) << std::endl; \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main()
{
    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int64_t K = 32;
    int64_t N = 32;

    std::cout << "=== Preprocess Verification Test ===" << std::endl;
    std::cout << "K=" << K << ", N=" << N << std::endl;

    // Generate weight: weight[k][n] = ((k + n) & 0x7) - 4  (range: -4 to 3)
    std::vector<int8_t> weight_int4_packed(K * N / 2);
    std::vector<int8_t> weight_int4_unpacked(K * N);
    for (int64_t k = 0; k < K; k++) {
        for (int64_t n = 0; n < N; n++) {
            int64_t idx = k * N + n;
            weight_int4_unpacked[idx] = ((k + n) & 0x7) - 4; // range: -4 to 3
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
    std::vector<uint16_t> scale(N, 0x3C00); // FP16 1.0

    void *weightDevice = nullptr, *scaleDevice = nullptr;
    void *outWeightDevice = nullptr, *outScaleDevice = nullptr;

    CHECK_ACL(aclrtMalloc(&weightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");

    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;
    int64_t outWeightBytes = outK * outN * 16 * 16 / 2;
    CHECK_ACL(aclrtMalloc(&outWeightDevice, outWeightBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");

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
                                             ACL_FORMAT_ND, nullptr, 0, scaleDevice);

    std::vector<int64_t> outWeightViewShape = {K, N};
    std::vector<int64_t> outWeightStorageShape = {outN, outK, 16, 16};
    aclTensor* outWeightTensor = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(), ACL_INT4,
                                                 nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape.data(),
                                                 outWeightStorageShape.size(), outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(),
                                                0, ACL_FORMAT_ND, nullptr, 0, outScaleDevice);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weightTensor, scaleTensor, nullptr, nullptr, ACL_FLOAT16,
                                                          ACL_DT_UNDEFINED, 0, outWeightTensor, outScaleTensor, nullptr,
                                                          nullptr, &workspaceSize, &executor);
    CHECK_ACL(ret, "preprocess GetWorkspaceSize");

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream), "create stream");
    CHECK_ACL(aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream), "preprocess");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync preprocess");

    std::vector<int8_t> outWeight_host(outWeightBytes);
    CHECK_ACL(
        aclrtMemcpy(outWeight_host.data(), outWeightBytes, outWeightDevice, outWeightBytes, ACL_MEMCPY_DEVICE_TO_HOST),
        "memcpy outWeight");

    // Verify all blocks
    int errors = 0;
    for (int64_t ni = 0; ni < outN; ni++) {
        for (int64_t ki = 0; ki < outK; ki++) {
            for (int64_t k_local = 0; k_local < 16; k_local++) {
                for (int64_t n_local = 0; n_local < 16; n_local++) {
                    int64_t src_k = ki * 16 + k_local;
                    int64_t src_n = ni * 16 + n_local;
                    if (src_k >= K || src_n >= N)
                        continue;

                    int8_t expected = weight_int4_unpacked[src_k * N + src_n];

                    // NZ layout: [N/16, K/16, 16, 16]
                    int64_t block_idx = ni * outK + ki;
                    int64_t elem_in_block = k_local * 16 + n_local;
                    int64_t byte_idx = block_idx * 128 + elem_in_block / 2;
                    int8_t actual;
                    if (elem_in_block % 2 == 0) {
                        actual = outWeight_host[byte_idx] & 0x0F;
                    } else {
                        actual = (outWeight_host[byte_idx] >> 4) & 0x0F;
                    }
                    if (actual >= 8)
                        actual -= 16;

                    if (actual != expected) {
                        if (errors < 10) {
                            std::cerr << "MISMATCH block(" << ni << "," << ki << ") k=" << k_local << " n=" << n_local
                                      << ": expected=" << (int)expected << ", got=" << (int)actual << std::endl;
                        }
                        errors++;
                    }
                }
            }
        }
    }

    if (errors == 0) {
        std::cout << "=== PASS: All elements verified ===" << std::endl;
    } else {
        std::cerr << "=== FAIL: " << errors << " mismatches ===" << std::endl;
    }

    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(outScaleTensor);
    if (workspace)
        aclrtFree(workspace);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return errors > 0 ? 1 : 0;
}
