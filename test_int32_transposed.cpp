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
#include "aclnn_weight_quant_preprocess.h"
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
    return ((x >> 16) & 0x8000) | ((((x & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) | ((x >> 13) & 0x03ff);
}
float fp16_to_float(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exponent = (h & 0x7c00) >> 10;
    uint32_t mantissa = (h & 0x03ff);
    if (exponent == 0) {
        if (mantissa == 0) {
            uint32_t r = sign;
            return *reinterpret_cast<float*>(&r);
        }
        exponent = 1;
    }
    uint32_t result = sign | ((exponent + 112) << 23) | (mantissa << 13);
    return *reinterpret_cast<float*>(&result);
}

int main()
{
    int64_t M = 16, K = 256, N = 128;
    std::cout << "=== Test: wqbmmV2 with INT32 carrier, transposed weight ===" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    // Weight: INT32 carrier, TRANSPOSED storage
    // viewShape = [K, N] = [256, 128]
    // storageShape = [N/8, K] = [16, 256] (transposed)
    // viewStrides = [1, K] = [1, 256] (transposed)
    int64_t packedN = N / 8; // 16
    std::vector<int32_t> weight_host(packedN * K, 0);
    // Set first row (k=0): all INT4 values = 1
    // In transposed storage, row k=0 is at positions [n * K + 0] for n in [0, packedN)
    for (int64_t n = 0; n < packedN; n++) {
        weight_host[n * K + 0] = 0x11111111; // 8 INT4 values of 1
    }

    std::vector<uint16_t> scale(N, float_to_fp16(1.0f));
    std::vector<uint16_t> x(M * K, float_to_fp16(1.0f));

    void *xDev, *wDev, *sDev, *yDev, *ws;
    CHECK_ACL(aclrtMalloc(&xDev, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mx");
    CHECK_ACL(aclrtMalloc(&wDev, packedN * K * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mw");
    CHECK_ACL(aclrtMalloc(&sDev, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "ms");
    CHECK_ACL(aclrtMalloc(&yDev, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "my");
    CHECK_ACL(aclrtMemcpy(xDev, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "cx");
    CHECK_ACL(aclrtMemcpy(wDev, packedN * K * 4, weight_host.data(), packedN * K * 4, ACL_MEMCPY_HOST_TO_DEVICE), "cw");
    CHECK_ACL(aclrtMemcpy(sDev, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "cs");

    // X: [M, K], FP16, non-transposed
    std::vector<int64_t> xS = {M, K}, xSt = {K, 1};
    auto xT = aclCreateTensor(xS.data(), 2, ACL_FLOAT16, xSt.data(), 0, ACL_FORMAT_ND, nullptr, 0, xDev);

    // Weight: [K, N], INT32, TRANSPOSED storage [N/8, K], strides [1, K]
    std::vector<int64_t> wS = {K, N}, wSt = {1, K};
    std::vector<int64_t> wStorageS = {packedN, K};
    auto wT = aclCreateTensor(wS.data(), 2, ACL_INT32, wSt.data(), 0, ACL_FORMAT_ND, wStorageS.data(), 2, wDev);

    // Scale: [N], FP16
    std::vector<int64_t> sS = {N}, sSt = {1};
    auto sT = aclCreateTensor(sS.data(), 1, ACL_FLOAT16, sSt.data(), 0, ACL_FORMAT_ND, nullptr, 0, sDev);

    // Y: [M, N], FP16
    std::vector<int64_t> yS = {M, N}, ySt = {N, 1};
    auto yT = aclCreateTensor(yS.data(), 2, ACL_FLOAT16, ySt.data(), 0, ACL_FORMAT_ND, nullptr, 0, yDev);

    std::cout << "Weight: viewShape=[" << K << "," << N << "], storageShape=[" << packedN << "," << K
              << "], strides=[1," << K << "]" << std::endl;
    std::cout << "transposeWeight should be TRUE (stride[0]=1, stride[1]=K=" << K << ")" << std::endl;

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    auto ret = aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(xT, wT, sT, nullptr, nullptr, nullptr, nullptr, 0, yT,
                                                             &wsSize, &exec);
    std::cout << "wqbmmV2 GetWorkspaceSize returned: " << ret << ", wsSize=" << wsSize << std::endl;
    if (ret != ACL_SUCCESS) {
        std::cerr << "FAILED" << std::endl;
        return 1;
    }

    if (wsSize > 0)
        CHECK_ACL(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "mws");

    aclrtStream stream;
    CHECK_ACL(aclrtCreateStream(&stream), "cs");
    CHECK_ACL(aclnnWeightQuantBatchMatmulV2(ws, wsSize, exec, stream), "run");
    CHECK_ACL(aclrtSynchronizeStream(stream), "sync");

    std::vector<uint16_t> y_host(M * N);
    CHECK_ACL(aclrtMemcpy(y_host.data(), M * N * 2, yDev, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "cy");

    std::cout << "\nResults (first 16):" << std::endl;
    for (int i = 0; i < 16; i++)
        std::cout << "y[0][" << i << "] = " << fp16_to_float(y_host[i]) << std::endl;

    int correct = 0;
    for (int64_t i = 0; i < M * N; i++) {
        if (std::abs(fp16_to_float(y_host[i]) - 1.0f) < 0.5f)
            correct++;
    }
    std::cout << "\nCorrect: " << correct << " / " << M * N << std::endl;

    aclDestroyTensor(xT);
    aclDestroyTensor(wT);
    aclDestroyTensor(sT);
    aclDestroyTensor(yT);
    if (ws)
        aclrtFree(ws);
    aclrtFree(xDev);
    aclrtFree(wDev);
    aclrtFree(sDev);
    aclrtFree(yDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return (correct == M * N) ? 0 : 1;
}
