/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Branch coverage probe for MatMul custom op package (9.0.1 + vendor custom_nn_nn).
// Usage: probe_branch <M> <K> <N> [nd|nz]
//   nd: plain ND x/w, one aclnnMatMul call (for ND-branch probes: MidM/ColFirst/ClampDepth)
//   nz: TransMatmulWeight then aclnnMatMul (WeightNZ main-case branch capture)
// No golden compare; success = aclnnMatMul returns 0. Branch evidence comes from OP_LOGI logs.
#include <cstdio>
#include <cstring>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_trans_matmul_weight.h"

#define ACL_CALL(expr, what) do { \
    int _r = (expr); \
    if (_r != 0) { fprintf(stderr, "[probe][ERROR] %s ret=%d\n", what, _r); return 1; } \
} while (0)

static aclTensor* MakeTensor(const std::vector<int64_t>& shape, void* addr) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return aclCreateTensor(shape.data(), shape.size(), ACL_BF16, strides.data(), 0,
                           ACL_FORMAT_ND, shape.data(), shape.size(), addr);
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <M> <K> <N> [nd|nz]\n", argv[0]);
        return 2;
    }
    const int64_t M = atoll(argv[1]);
    const int64_t K = atoll(argv[2]);
    const int64_t N = atoll(argv[3]);
    const bool nz = (strcmp(argv[4], "nz") == 0);

    ACL_CALL(aclInit(nullptr), "aclInit");
    ACL_CALL(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CALL(aclrtCreateStream(&stream), "aclrtCreateStream");

    void *xDev = nullptr, *wDev = nullptr, *yDev = nullptr;
    ACL_CALL(aclrtMalloc(&xDev, M * K * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    ACL_CALL(aclrtMalloc(&wDev, K * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc w");
    ACL_CALL(aclrtMalloc(&yDev, M * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y");
    std::vector<uint16_t> host(std::max<size_t>(M * K, 1024), 0x3f80);
    ACL_CALL(aclrtMemcpy(xDev, M * K * 2, host.data(), M * K * 2, ACL_MEMCPY_HOST_TO_DEVICE), "cpy x");
    host.assign(std::max<size_t>(K * N, 1024), 0x3f80);
    ACL_CALL(aclrtMemcpy(wDev, K * N * 2, host.data(), K * N * 2, ACL_MEMCPY_HOST_TO_DEVICE), "cpy w");

    aclTensor* xT = MakeTensor({M, K}, xDev);
    aclTensor* wT = MakeTensor({K, N}, wDev);
    aclTensor* yT = MakeTensor({M, N}, yDev);

    if (nz) {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        ACL_CALL(aclnnTransMatmulWeightGetWorkspaceSize(wT, &ws, &ex), "TMW gws");
        void* tmw = nullptr;
        if (ws > 0) ACL_CALL(aclrtMalloc(&tmw, ws, ACL_MEM_MALLOC_HUGE_FIRST), "malloc tmw ws");
        ACL_CALL(aclnnTransMatmulWeight(tmw, ws, ex, stream), "TMW run");
        if (tmw) aclrtFree(tmw);
        ACL_CALL(aclrtSynchronizeStream(stream), "sync TMW");
    }

    uint64_t ws = 0;
    aclOpExecutor* ex = nullptr;
    ACL_CALL(aclnnMatmulGetWorkspaceSize(xT, wT, yT, 0, &ws, &ex), "MM gws");
    void* wsBuf = nullptr;
    if (ws > 0) ACL_CALL(aclrtMalloc(&wsBuf, ws, ACL_MEM_MALLOC_HUGE_FIRST), "malloc mm ws");
    ACL_CALL(aclnnMatmul(wsBuf, ws, ex, stream), "MM run");
    if (wsBuf) aclrtFree(wsBuf);
    ACL_CALL(aclrtSynchronizeStream(stream), "sync MM");

    aclDestroyTensor(xT);
    aclDestroyTensor(wT);
    aclDestroyTensor(yT);
    aclrtFree(xDev);
    aclrtFree(wDev);
    aclrtFree(yDev);
    aclrtDestroyStream(stream);
    ACL_CALL(aclrtResetDevice(0), "aclrtResetDevice");
    ACL_CALL(aclFinalize(), "aclFinalize");
    printf("[probe] M=%lld K=%lld N=%lld mode=%s OK\n", (long long)M, (long long)K, (long long)N,
           nz ? "nz" : "nd");
    return 0;
}
