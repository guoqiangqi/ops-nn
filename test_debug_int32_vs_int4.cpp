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

int main()
{
    int64_t M = 16, K = 256, N = 128;
    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    // INT32 carrier: weight [K, N/8] = [256, 16]
    int64_t packedN = N / 8;
    std::vector<int32_t> weight_host(K * packedN, 0x11111111);
    std::vector<uint16_t> scale(N, float_to_fp16(1.0f));
    std::vector<uint16_t> x(M * K, float_to_fp16(1.0f));

    void *xDev, *wDev, *sDev, *yDev, *ws;
    CHECK_ACL(aclrtMalloc(&xDev, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "mx");
    CHECK_ACL(aclrtMalloc(&wDev, K * packedN * 4, ACL_MEM_MALLOC_HUGE_FIRST), "mw");
    CHECK_ACL(aclrtMalloc(&sDev, N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "ms");
    CHECK_ACL(aclrtMalloc(&yDev, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "my");
    CHECK_ACL(aclrtMemcpy(xDev, M * K * 2, x.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "cx");
    CHECK_ACL(aclrtMemcpy(wDev, K * packedN * 4, weight_host.data(), K * packedN * 4, ACL_MEMCPY_HOST_TO_DEVICE), "cw");
    CHECK_ACL(aclrtMemcpy(sDev, N * 2, scale.data(), N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "cs");

    std::vector<int64_t> xS = {M, K}, xSt = {K, 1}, wS = {K, packedN}, wSt = {packedN, 1}, sS = {N}, sSt = {1},
                         yS = {M, N}, ySt = {N, 1};
    auto xT = aclCreateTensor(xS.data(), 2, ACL_FLOAT16, xSt.data(), 0, ACL_FORMAT_ND, nullptr, 0, xDev);
    auto wT = aclCreateTensor(wS.data(), 2, ACL_INT32, wSt.data(), 0, ACL_FORMAT_ND, nullptr, 0, wDev);
    auto sT = aclCreateTensor(sS.data(), 1, ACL_FLOAT16, sSt.data(), 0, ACL_FORMAT_ND, nullptr, 0, sDev);
    auto yT = aclCreateTensor(yS.data(), 2, ACL_FLOAT16, ySt.data(), 0, ACL_FORMAT_ND, nullptr, 0, yDev);

    std::cout << "=== INT32 carrier test ===" << std::endl;
    std::cout << "weight viewShape: [" << K << ", " << packedN << "]" << std::endl;
    std::cout << "weight viewStrides: [" << packedN << ", 1]" << std::endl;
    std::cout << "weight dtype: INT32" << std::endl;

    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    auto ret = aclnnWeightQuantBatchMatmulV2GetWorkspaceSize(xT, wT, sT, nullptr, nullptr, nullptr, nullptr, 0, yT,
                                                             &wsSize, &exec);
    std::cout << "wqbmmV2 GetWorkspaceSize returned: " << ret << std::endl;

    if (ret == ACL_SUCCESS && wsSize > 0) {
        CHECK_ACL(aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "mws");
        aclrtStream stream;
        CHECK_ACL(aclrtCreateStream(&stream), "cs");
        CHECK_ACL(aclnnWeightQuantBatchMatmulV2(ws, wsSize, exec, stream), "run");
        CHECK_ACL(aclrtSynchronizeStream(stream), "sync");

        std::vector<uint16_t> y_host(M * N);
        CHECK_ACL(aclrtMemcpy(y_host.data(), M * N * 2, yDev, M * N * 2, ACL_MEMCPY_DEVICE_TO_HOST), "cy");
        int correct = 0;
        for (int i = 0; i < M * N; i++) {
            uint32_t sign = (y_host[i] & 0x8000) << 16;
            uint32_t exp = (y_host[i] & 0x7c00) >> 10;
            uint32_t man = (y_host[i] & 0x03ff);
            float val;
            if (exp == 0) {
                uint32_t r = sign;
                val = *reinterpret_cast<float*>(&r);
            } else {
                uint32_t r = sign | ((exp + 112) << 23) | (man << 13);
                val = *reinterpret_cast<float*>(&r);
            }
            if (std::abs(val - 1.0f) < 0.5f)
                correct++;
        }
        std::cout << "Correct: " << correct << " / " << M * N << std::endl;
        aclrtFree(ws);
        aclrtDestroyStream(stream);
    }

    aclDestroyTensor(xT);
    aclDestroyTensor(wT);
    aclDestroyTensor(sT);
    aclDestroyTensor(yT);
    aclrtFree(xDev);
    aclrtFree(wDev);
    aclrtFree(sDev);
    aclrtFree(yDev);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
