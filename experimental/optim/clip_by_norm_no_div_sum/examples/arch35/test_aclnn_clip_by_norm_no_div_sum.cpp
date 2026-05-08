/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * @file test_aclnn_clip_by_norm_no_div_sum.cpp
 * @brief ClipByNormNoDivSum ACLNN example (two-stage GetWorkspaceSize + Kernel).
 *
 * Exercises the fused sequence
 *    tmp1 = where(x > g0, x,     s1)
 *    tmp2 = sqrt(tmp1)
 *    tmp3 = where(x > g0, tmp2,  x)
 *    y    = max(tmp3, m1)
 * against a CPU golden on a 16-element float32 vector that covers both
 * branches of the select (x > g0 and x <= g0) and both branches of the
 * final max (tmp3 > m1 and tmp3 <= m1).
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn_clip_by_norm_no_div_sum.h"

#define CHECK_ACL(expr)                                                                \
    do {                                                                               \
        auto _ret = (expr);                                                            \
        if (_ret != ACL_SUCCESS) {                                                     \
            std::cerr << "ACL Error: " << #expr << " returned " << _ret                \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;           \
            goto cleanup;                                                              \
        }                                                                              \
    } while (0)

namespace {

inline float ClipByNormNoDivSumGolden(float x, float g0, float s1, float m1)
{
    float tmp1 = (x > g0) ? x : s1;
    float s    = std::sqrt(tmp1);
    float tmp3 = (x > g0) ? s : x;
    return (tmp3 > m1) ? tmp3 : m1;
}

inline bool ApproxEq(float a, float b, float atol = 1e-5f, float rtol = 1e-5f)
{
    float diff = std::fabs(a - b);
    return diff <= atol + rtol * std::fabs(b);
}

}  // namespace

int main()
{
    constexpr int64_t ELEM_COUNT = 16;
    const int64_t shape[]   = {ELEM_COUNT};
    const int64_t strides[] = {1};
    constexpr int64_t ndim  = 1;

    // Input data -- covers both select branches and both max branches.
    float hostX[ELEM_COUNT]  = {
         4.0f,  9.0f,  0.04f, 16.0f,
         0.25f, 2.25f, 25.0f,  1.0f,
        -1.0f, -0.5f,  0.0f,   0.5f,
         0.81f, 1.44f, 3.24f,  6.25f,
    };
    float hostG0[ELEM_COUNT] = {
         0.0f,  0.0f,  0.0f,   0.0f,
         0.0f,  0.0f,  0.0f,   0.0f,
         0.0f,  0.0f,  0.0f,   0.0f,
         0.0f,  0.0f,  0.0f,   0.0f,
    };
    float hostS1[ELEM_COUNT] = {
         1.0f,  1.0f,  1.0f,   1.0f,
         1.0f,  1.0f,  1.0f,   1.0f,
         1.0f,  1.0f,  1.0f,   1.0f,
         1.0f,  1.0f,  1.0f,   1.0f,
    };
    // maximum_ones varies per element so both max branches are exercised.
    float hostM1[ELEM_COUNT] = {
         1.0f,   1.0f,  0.1f,   2.0f,
         0.4f,   1.0f,  5.0f,   0.5f,
         0.5f,   0.5f,  1.0f,   0.25f,
         0.5f,   1.0f,  1.5f,   2.0f,
    };

    float golden[ELEM_COUNT];
    for (int i = 0; i < ELEM_COUNT; ++i) {
        golden[i] = ClipByNormNoDivSumGolden(hostX[i], hostG0[i],
                                             hostS1[i], hostM1[i]);
    }

    int32_t ret = 1;
    aclrtStream stream = nullptr;
    void *devX = nullptr, *devG0 = nullptr, *devS1 = nullptr, *devM1 = nullptr;
    void *devY = nullptr, *workspace = nullptr;
    aclTensor *tX = nullptr, *tG0 = nullptr, *tS1 = nullptr, *tM1 = nullptr, *tY = nullptr;

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    CHECK_ACL(aclrtCreateStream(&stream));

    {
        const size_t bytes = ELEM_COUNT * sizeof(float);

        CHECK_ACL(aclrtMalloc(&devX,  bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devG0, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devS1, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devM1, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devY,  bytes, ACL_MEM_MALLOC_HUGE_FIRST));

        CHECK_ACL(aclrtMemcpy(devX,  bytes, hostX,  bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devG0, bytes, hostG0, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devS1, bytes, hostS1, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devM1, bytes, hostM1, bytes, ACL_MEMCPY_HOST_TO_DEVICE));

        tX  = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                              ACL_FORMAT_ND, shape, ndim, devX);
        tG0 = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                              ACL_FORMAT_ND, shape, ndim, devG0);
        tS1 = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                              ACL_FORMAT_ND, shape, ndim, devS1);
        tM1 = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                              ACL_FORMAT_ND, shape, ndim, devM1);
        tY  = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                              ACL_FORMAT_ND, shape, ndim, devY);

        if (!tX || !tG0 || !tS1 || !tM1 || !tY) {
            std::cerr << "aclCreateTensor failed" << std::endl;
            goto cleanup;
        }

        uint64_t       workspaceSize = 0;
        aclOpExecutor *executor      = nullptr;

        CHECK_ACL(aclnnClipByNormNoDivSumGetWorkspaceSize(
            tX, tG0, tS1, tM1, tY, &workspaceSize, &executor));

        if (workspaceSize > 0) {
            CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
        }

        CHECK_ACL(aclnnClipByNormNoDivSum(workspace, workspaceSize, executor, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));

        float npuY[ELEM_COUNT] = {};
        CHECK_ACL(aclrtMemcpy(npuY, bytes, devY, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

        std::cout << "ClipByNormNoDivSum Example (shape: [16], dtype: float32)\n";
        std::cout << "  Formula: y = max( where(x > g0, sqrt(where(x > g0, x, s1)), x), m1 )\n";
        std::cout << "---------------------------------------------------------------\n";
        std::printf("  %3s | %9s | %9s | %9s | %9s | %9s | %9s | %s\n",
                    "Idx", "x", "g0", "s1", "m1", "y_npu", "y_gold", "Status");
        std::cout << "---------------------------------------------------------------\n";

        int pass = 0;
        float maxAbsErr = 0.0f;
        for (int i = 0; i < ELEM_COUNT; ++i) {
            bool ok = ApproxEq(npuY[i], golden[i]);
            if (ok) ++pass;
            float e = std::fabs(npuY[i] - golden[i]);
            if (e > maxAbsErr) maxAbsErr = e;
            std::printf("  %3d | %9.5f | %9.5f | %9.5f | %9.5f | %9.5f | %9.5f | %s\n",
                        i, hostX[i], hostG0[i], hostS1[i], hostM1[i],
                        npuY[i], golden[i], ok ? "PASS" : "FAIL");
        }

        std::cout << "---------------------------------------------------------------\n";
        std::cout << "Result: " << pass << "/" << ELEM_COUNT
                  << "  max_abs_err=" << std::scientific << std::setprecision(3)
                  << maxAbsErr << std::defaultfloat << std::endl;
        if (pass == ELEM_COUNT) {
            std::cout << "ALL PASS" << std::endl;
            ret = 0;
        } else {
            std::cout << "FAILED" << std::endl;
            ret = 1;
        }
    }

cleanup:
    if (tX)        aclDestroyTensor(tX);
    if (tG0)       aclDestroyTensor(tG0);
    if (tS1)       aclDestroyTensor(tS1);
    if (tM1)       aclDestroyTensor(tM1);
    if (tY)        aclDestroyTensor(tY);
    if (workspace) aclrtFree(workspace);
    if (devX)      aclrtFree(devX);
    if (devG0)     aclrtFree(devG0);
    if (devS1)     aclrtFree(devS1);
    if (devM1)     aclrtFree(devM1);
    if (devY)      aclrtFree(devY);
    if (stream)    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ret;
}
