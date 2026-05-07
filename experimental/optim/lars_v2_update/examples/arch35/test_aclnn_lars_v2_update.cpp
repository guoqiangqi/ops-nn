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
 * @file test_aclnn_lars_v2_update.cpp
 * @brief LarsV2Update 算子 ACLNN 调用示例（两段式接口）
 *
 * 演示一次完整的 LARS stage-2 调用：
 *   1. 在 host 侧准备 w / g（vector）+ w_square_sum / g_square_sum / weight_decay /
 *      learning_rate（4 个 1-element 标量张量）+ 3 个 attr (hyperpara, epsilon,
 *      use_clip)。
 *   2. CPU Golden 与算子语义完全一致。
 *   3. 调用 aclnnLarsV2UpdateGetWorkspaceSize + aclnnLarsV2Update 两段式接口。
 *   4. 拷回 y 并逐元素与 Golden 比对。
 */

#include <iostream>
#include <iomanip>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>

#include "acl/acl.h"
#include "aclnn_lars_v2_update.h"

#define CHECK_ACL(expr)                                                                 \
    do {                                                                                \
        auto _ret = (expr);                                                             \
        if (_ret != ACL_SUCCESS) {                                                      \
            std::cerr << "ACL Error: " << #expr << " returned " << _ret                 \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;            \
            goto cleanup;                                                               \
        }                                                                               \
    } while (0)

namespace {

// ---------------------------------------------------------------------------
// CPU Golden: 与算子语义完全一致。
//   wn = sqrt(w_square_sum), gn = sqrt(g_square_sum)
//   coef = 1                              if wn==0 or gn==0
//        = hyperpara*wn / (gn + wd*wn + eps) otherwise
//   coef = clamp(coef / lr, 0, 1)         if use_clip
//   y[i] = coef * (g[i] + wd * w[i])
// ---------------------------------------------------------------------------
void CpuGolden(const float* w, const float* g, int64_t n,
               float wSquareSum, float gSquareSum,
               float weightDecay, float learningRate,
               float hyperpara, float epsilon, bool useClip,
               float* y)
{
    float wn = std::sqrt(wSquareSum);
    float gn = std::sqrt(gSquareSum);
    float coef;
    if (wn == 0.0f || gn == 0.0f) {
        coef = 1.0f;
    } else {
        float denom = gn + weightDecay * wn + epsilon;
        coef = hyperpara * wn / denom;
        if (useClip) {
            float c = (learningRate != 0.0f) ? (coef / learningRate) : 0.0f;
            if (c < 0.0f) c = 0.0f;
            if (c > 1.0f) c = 1.0f;
            coef = c;
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        y[i] = coef * (g[i] + weightDecay * w[i]);
    }
}

inline bool ApproxEq(float a, float b, float atol = 1e-5f, float rtol = 1e-5f)
{
    float diff = std::fabs(a - b);
    return diff <= atol + rtol * std::fabs(b);
}

}  // namespace

int main()
{
    // =========================================================================
    // 1. 参数设置：shape=[16]、dtype=float32
    // =========================================================================
    constexpr int64_t ELEM_COUNT = 16;
    const int64_t shape[]   = {ELEM_COUNT};
    const int64_t strides[] = {1};
    constexpr int64_t ndim  = 1;

    const int64_t scalarShape[]   = {1};
    const int64_t scalarStrides[] = {1};

    float hostW[ELEM_COUNT] = {
         1.00f, -1.00f,  0.50f, -0.50f,
         0.10f, -0.10f,  0.00f,  2.00f,
        -2.00f,  0.05f, -0.05f,  3.50f,
        -3.50f,  0.01f, -0.01f,  0.25f,
    };
    float hostG[ELEM_COUNT] = {
         0.10f,  0.10f, -0.20f,  0.20f,
         0.30f, -0.30f,  0.10f, -0.50f,
         0.50f,  0.05f, -0.05f,  1.00f,
        -1.00f,  0.40f, -0.40f,  0.15f,
    };

    float hostWss[1] = {0.0f};
    float hostGss[1] = {0.0f};
    for (int i = 0; i < ELEM_COUNT; ++i) {
        hostWss[0] += hostW[i] * hostW[i];
        hostGss[0] += hostG[i] * hostG[i];
    }
    float hostWd[1] = {1e-4f};
    float hostLr[1] = {1.0f};   // use_clip=false 时其值不影响 coef

    const float hyperpara = 1e-3f;
    const float epsilon   = 1e-5f;
    const bool  useClip   = false;

    // CPU Golden
    float goldY[ELEM_COUNT];
    CpuGolden(hostW, hostG, ELEM_COUNT,
              hostWss[0], hostGss[0], hostWd[0], hostLr[0],
              hyperpara, epsilon, useClip, goldY);

    // =========================================================================
    // 2. ACL 初始化
    // =========================================================================
    int32_t ret = 1;
    aclrtStream stream = nullptr;
    void *devW = nullptr, *devG = nullptr;
    void *devWss = nullptr, *devGss = nullptr;
    void *devWd = nullptr, *devLr = nullptr;
    void *devY = nullptr;
    void *workspace = nullptr;
    aclTensor *tW = nullptr, *tG = nullptr;
    aclTensor *tWss = nullptr, *tGss = nullptr;
    aclTensor *tWd = nullptr, *tLr = nullptr;
    aclTensor *tY = nullptr;

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    CHECK_ACL(aclrtCreateStream(&stream));

    // =========================================================================
    // 3. 设备内存分配 & 输入数据拷贝 Host→Device
    // =========================================================================
    {
        const size_t vecBytes    = ELEM_COUNT * sizeof(float);
        const size_t scalarBytes = 1 * sizeof(float);

        CHECK_ACL(aclrtMalloc(&devW,   vecBytes,    ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devG,   vecBytes,    ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devY,   vecBytes,    ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devWss, scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devGss, scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devWd,  scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&devLr,  scalarBytes, ACL_MEM_MALLOC_HUGE_FIRST));

        CHECK_ACL(aclrtMemcpy(devW,   vecBytes, hostW, vecBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devG,   vecBytes, hostG, vecBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devWss, scalarBytes, hostWss, scalarBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devGss, scalarBytes, hostGss, scalarBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devWd,  scalarBytes, hostWd,  scalarBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(devLr,  scalarBytes, hostLr,  scalarBytes, ACL_MEMCPY_HOST_TO_DEVICE));

        // =====================================================================
        // 4. 创建 aclTensor
        // =====================================================================
        tW   = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                               ACL_FORMAT_ND, shape, ndim, devW);
        tG   = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                               ACL_FORMAT_ND, shape, ndim, devG);
        tWss = aclCreateTensor(scalarShape, 1, ACL_FLOAT, scalarStrides, 0,
                               ACL_FORMAT_ND, scalarShape, 1, devWss);
        tGss = aclCreateTensor(scalarShape, 1, ACL_FLOAT, scalarStrides, 0,
                               ACL_FORMAT_ND, scalarShape, 1, devGss);
        tWd  = aclCreateTensor(scalarShape, 1, ACL_FLOAT, scalarStrides, 0,
                               ACL_FORMAT_ND, scalarShape, 1, devWd);
        tLr  = aclCreateTensor(scalarShape, 1, ACL_FLOAT, scalarStrides, 0,
                               ACL_FORMAT_ND, scalarShape, 1, devLr);
        tY   = aclCreateTensor(shape, ndim, ACL_FLOAT, strides, 0,
                               ACL_FORMAT_ND, shape, ndim, devY);

        if (!tW || !tG || !tWss || !tGss || !tWd || !tLr || !tY) {
            std::cerr << "aclCreateTensor failed" << std::endl;
            goto cleanup;
        }

        // =====================================================================
        // 5. 调用 aclnnLarsV2Update（两段式接口）
        // =====================================================================
        uint64_t       workspaceSize = 0;
        aclOpExecutor *executor      = nullptr;

        CHECK_ACL(aclnnLarsV2UpdateGetWorkspaceSize(
            tW, tG, tWss, tGss, tWd, tLr,
            hyperpara, epsilon, useClip,
            tY,
            &workspaceSize, &executor));

        if (workspaceSize > 0) {
            CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
        }

        CHECK_ACL(aclnnLarsV2Update(workspace, workspaceSize, executor, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));

        // =====================================================================
        // 6. 读取 y & 精度验证
        // =====================================================================
        float npuY[ELEM_COUNT] = {};
        const size_t vecBytesOut = ELEM_COUNT * sizeof(float);
        CHECK_ACL(aclrtMemcpy(npuY, vecBytesOut, devY, vecBytesOut, ACL_MEMCPY_DEVICE_TO_HOST));

        std::cout << "LarsV2Update Example (shape: [16], dtype: float32)" << std::endl;
        std::cout << "  attrs:    hyperpara=" << hyperpara
                  << "  epsilon=" << epsilon
                  << "  use_clip=" << (useClip ? "true" : "false") << std::endl;
        std::cout << "  scalars:  w_square_sum=" << hostWss[0]
                  << "  g_square_sum=" << hostGss[0]
                  << "  weight_decay=" << hostWd[0]
                  << "  learning_rate=" << hostLr[0] << std::endl;
        std::cout << "-------------------------------------------------------------------------------" << std::endl;
        std::printf("  %4s | %10s | %10s | %10s | %10s | %s\n",
                    "Idx", "w", "g", "y_npu", "y_gold", "Status");
        std::cout << "-------------------------------------------------------------------------------" << std::endl;

        int passY = 0;
        for (int i = 0; i < ELEM_COUNT; ++i) {
            bool ok = ApproxEq(npuY[i], goldY[i]);
            if (ok) ++passY;
            std::printf("  %4d | %10.5f | %10.5f | %10.6f | %10.6f | %s\n",
                        i, hostW[i], hostG[i], npuY[i], goldY[i],
                        ok ? "PASS" : "FAIL");
        }

        std::cout << "-------------------------------------------------------------------------------" << std::endl;
        std::cout << "Result: " << passY << "/" << ELEM_COUNT << " passed" << std::endl;
        if (passY == ELEM_COUNT) {
            std::cout << "ALL PASS" << std::endl;
            ret = 0;
        } else {
            std::cout << "FAILED" << std::endl;
            ret = 1;
        }
    }

    // =========================================================================
    // 7. 资源释放
    // =========================================================================
cleanup:
    if (tW)        aclDestroyTensor(tW);
    if (tG)        aclDestroyTensor(tG);
    if (tWss)      aclDestroyTensor(tWss);
    if (tGss)      aclDestroyTensor(tGss);
    if (tWd)       aclDestroyTensor(tWd);
    if (tLr)       aclDestroyTensor(tLr);
    if (tY)        aclDestroyTensor(tY);
    if (workspace) aclrtFree(workspace);
    if (devW)      aclrtFree(devW);
    if (devG)      aclrtFree(devG);
    if (devY)      aclrtFree(devY);
    if (devWss)    aclrtFree(devWss);
    if (devGss)    aclrtFree(devGss);
    if (devWd)     aclrtFree(devWd);
    if (devLr)     aclrtFree(devLr);
    if (stream)    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return ret;
}
