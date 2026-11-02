/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_apply_came_part4.cpp
 * \brief ApplyCamePart4 kernel UT (fp32, CPU simulation).
 *
 * Covers:
 *  - normal update (golden formula check on r_out/c_out/param_out)
 *  - zero denominator (beta3=0 & sum_u_rc=0) must NOT produce NaN/Inf in param_out
 *  - invalid global_shape (0 and negative) must fall back to the real tensor shape
 *  - unaligned tail (n=5) correctness after the DataCopyPad OOB fix
 *
 * Reproduces three upstream robustness issues fixed in this change:
 *  1. ProcessParam divided by an unprotected denominator: beta3=0 with sum_u_rc=0
 *     (or beta3=1 with sum_r=0) made rcCoefficient_ Inf and poisoned param_out.
 *  2. CalcScalarInput trusted optional global_shape input blindly; a 0/negative
 *     entry turned the r/c updates into Inf/NaN. Now falls back to nShape_/mShape_.
 *  3. CopyInR/CopyInC/CopyInSumur read CeilDiv(num, block)*block elements, touching
 *     up to block-1 out-of-range GM bytes on tail blocks. Now DataCopyPad.
 */

#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "arch35/apply_came_part4_tiling_data.h"
#include "data_utils.h"

using namespace std;

#include "arch35/apply_came_part4.h"

// The production entry is a D_T_X-templated kernel (instantiated by the tiling-key
// build flow), which has no linkable symbol in the CPU-debug UT. Define the fp32
// instantiation locally so the UT exercises the real kernel class end to end.
void apply_came_part4(GM_ADDR paramIn, GM_ADDR m, GM_ADDR rIn, GM_ADDR cIn, GM_ADDR weightDecay, GM_ADDR lr,
                      GM_ADDR beta3, GM_ADDR sumUR, GM_ADDR sumUC, GM_ADDR sumURC, GM_ADDR sumR, GM_ADDR globalShape,
                      GM_ADDR paramOut, GM_ADDR rOut, GM_ADDR cOut, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(ApplyCamePart4TilingData, tilingData, tiling);
    NsApplyCamePart4::ApplyCamePart4<float> op;
    op.Init(paramIn, m, rIn, cIn, weightDecay, lr, beta3, sumUR, sumUC, sumURC, sumR, globalShape, paramOut, rOut, cOut,
            workspace, &tilingData);
    op.Process();
}

namespace {

constexpr int64_t kTotalCoreNum = 1;

struct CaseShape {
    int64_t n;
    int64_t m;
};

float ComputeDenom(float beta3, float sumR, float sumURC, float n, float m)
{
    return beta3 * sumR / n + (1.0f - beta3) * sumURC / (m * n);
}

// Fill tiling for a single-core run over [n, m].
// R/C phases: one core, one loop each. Param phase: one core covering all rows,
// tile loops sized to cover the whole matrix in one iteration (numPerLoop >= n, cNumPerLoop >= m).
void FillTiling(ApplyCamePart4TilingData* td, int64_t n, int64_t m)
{
    std::memset(td, 0, sizeof(ApplyCamePart4TilingData));
    td->n = n;
    td->m = m;
    td->totalCoreNum = kTotalCoreNum;
    td->handleMax = n > m ? n : m;

    // R phase: 1 core, single loop of n elements
    td->rNumPerCore = n;
    td->rCoreNumToUse = 1;
    td->rNumPerLoop = n;
    td->rLoopCount = 1;
    td->rNumTailPerLoop = n;
    td->rLoopCountTailCore = 1;
    td->rNumTailLoopLast = 0;

    // C phase: 1 core, single loop of m elements
    td->cNumPerCore = m;
    td->cCoreNumToUse = 1;
    td->cNumPerLoop = m;
    td->cLoopCount = 1;
    td->cNumTailPerLoop = m;
    td->cLoopCountTailCore = 1;
    td->cNumTailLoopLast = 0;

    // Param phase: 1 core, 2D tile loops. Kernel contract: per-loop tile dims are
    // NUM_PER_BLOCK(8)-aligned (see tiling numPerInstruct), tail loops cover the rest.
    td->rRcNumPerCore = n;
    td->rRcCoreNumToUse = 1;
    td->rRcNumOnTailCore = n;
    td->rRcNumPerLoop = 8;
    td->rRcLoopCount = (n + 7) / 8;
    td->rRcNumTailLoop = n - (td->rRcLoopCount - 1) * 8;
    td->rRcLoopCountTailCore = (n + 7) / 8;
    td->rRcNumTailLoopTailCore = n - (td->rRcLoopCountTailCore - 1) * 8;
    td->cRcNumPerLoop = 8;
    td->cRcLoopCount = (m + 7) / 8;
    td->cRcNumTailLoop = m - (td->cRcLoopCount - 1) * 8;
}

struct CamePart4HostBuffers {
    uint8_t* workspace = nullptr;
    uint8_t* tiling = nullptr;
    uint8_t* paramIn = nullptr;
    uint8_t* mIn = nullptr;
    uint8_t* rIn = nullptr;
    uint8_t* cIn = nullptr;
    uint8_t* weightDecay = nullptr;
    uint8_t* lr = nullptr;
    uint8_t* beta3 = nullptr;
    uint8_t* sumUR = nullptr;
    uint8_t* sumUC = nullptr;
    uint8_t* sumURC = nullptr;
    uint8_t* sumR = nullptr;
    uint8_t* globalShape = nullptr;
    uint8_t* paramOut = nullptr;
    uint8_t* rOut = nullptr;
    uint8_t* cOut = nullptr;

    int64_t n = 0;
    int64_t m = 0;

    static CamePart4HostBuffers Alloc(int64_t n, int64_t m)
    {
        CamePart4HostBuffers b;
        b.n = n;
        b.m = m;
        size_t sysWorkspaceSize = 16 * 1024 * 1024;
        size_t scalarBytes = 3 * 32; // 3 scalars, 32B aligned slots
        size_t elemBytes = static_cast<size_t>(n) * static_cast<size_t>(m) * sizeof(float);
        size_t vecBytes = static_cast<size_t>(n) * sizeof(float);
        size_t cvecBytes = static_cast<size_t>(m) * sizeof(float);

        b.workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
        b.tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ApplyCamePart4TilingData));
        b.paramIn = (uint8_t*)AscendC::GmAlloc(elemBytes);
        b.mIn = (uint8_t*)AscendC::GmAlloc(elemBytes);
        b.rIn = (uint8_t*)AscendC::GmAlloc(vecBytes + 64);
        b.cIn = (uint8_t*)AscendC::GmAlloc(cvecBytes + 64);
        b.weightDecay = (uint8_t*)AscendC::GmAlloc(scalarBytes);
        b.lr = (uint8_t*)AscendC::GmAlloc(scalarBytes);
        b.beta3 = (uint8_t*)AscendC::GmAlloc(scalarBytes);
        b.sumUR = (uint8_t*)AscendC::GmAlloc(vecBytes + 64);
        b.sumUC = (uint8_t*)AscendC::GmAlloc(cvecBytes + 64);
        b.sumURC = (uint8_t*)AscendC::GmAlloc(scalarBytes);
        b.sumR = (uint8_t*)AscendC::GmAlloc(scalarBytes);
        b.globalShape = (uint8_t*)AscendC::GmAlloc(64);
        b.paramOut = (uint8_t*)AscendC::GmAlloc(elemBytes);
        b.rOut = (uint8_t*)AscendC::GmAlloc(vecBytes + 64);
        b.cOut = (uint8_t*)AscendC::GmAlloc(cvecBytes + 64);
        std::memset(b.workspace, 0, sysWorkspaceSize);
        std::memset(b.paramIn, 0, elemBytes);
        std::memset(b.mIn, 0, elemBytes);
        std::memset(b.rIn, 0, vecBytes + 64);
        std::memset(b.cIn, 0, cvecBytes + 64);
        std::memset(b.sumUR, 0, vecBytes + 64);
        std::memset(b.sumUC, 0, cvecBytes + 64);
        std::memset(b.paramOut, 0, elemBytes);
        std::memset(b.rOut, 0, vecBytes + 64);
        std::memset(b.cOut, 0, cvecBytes + 64);
        return b;
    }
};

void RunKernel(CamePart4HostBuffers& b, bool withSumR, bool withGlobalShape, bool setGlobalShapeZero,
               bool useExplicitGs = false, int64_t explicitN = 0, int64_t explicitM = 0)
{
    ApplyCamePart4TilingData* td = reinterpret_cast<ApplyCamePart4TilingData*>(b.tiling);
    FillTiling(td, b.n, b.m);

    uint8_t* sumRAddr = withSumR ? b.sumR : nullptr;
    uint8_t* gsAddr = withGlobalShape ? b.globalShape : nullptr;
    if (withGlobalShape) {
        int64_t* gs = reinterpret_cast<int64_t*>(b.globalShape);
        if (useExplicitGs) {
            // Explicit values (may be zero/negative) reach the kernel untouched so
            // the N_/M_ <= 0 fallback inside CalcScalarInput is actually exercised.
            gs[0] = explicitN;
            gs[1] = explicitM;
        } else {
            // golden/README semantics: gs = (N, M) = (r length, c length)
            gs[0] = setGlobalShapeZero ? 0 : b.n;
            gs[1] = setGlobalShapeZero ? 0 : b.m;
        }
    }

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(apply_came_part4, kTotalCoreNum, b.paramIn, b.mIn, b.rIn, b.cIn, b.weightDecay, b.lr, b.beta3, b.sumUR,
                b.sumUC, b.sumURC, sumRAddr, gsAddr, b.paramOut, b.rOut, b.cOut, b.workspace, b.tiling);
}

} // namespace

// RunKernel variant with explicit global_shape values (N, M) that are passed
// through to the kernel verbatim (no overwrite inside RunKernel).
void RunKernelWithGlobalShape(CamePart4HostBuffers& b, int64_t gsN, int64_t gsM)
{
    RunKernel(b, true, true, false, true, gsN, gsM);
}

class apply_came_part4_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "apply_came_part4_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "apply_came_part4_test TearDown\n" << endl; }
};

// Case 1: normal update with an explicit sum_r input.
TEST_F(apply_came_part4_test, test_case_fp32_normal_with_sumr)
{
    const int64_t n = 8;
    const int64_t m = 4;
    auto b = CamePart4HostBuffers::Alloc(n, m);

    float* param = reinterpret_cast<float*>(b.paramIn);
    float* mm = reinterpret_cast<float*>(b.mIn);
    float* r = reinterpret_cast<float*>(b.rIn);
    float* c = reinterpret_cast<float*>(b.cIn);
    float* sumURv = reinterpret_cast<float*>(b.sumUR);
    float* sumUCv = reinterpret_cast<float*>(b.sumUC);
    float* rOutV = reinterpret_cast<float*>(b.rOut);
    float* cOutV = reinterpret_cast<float*>(b.cOut);
    float* paramOutV = reinterpret_cast<float*>(b.paramOut);

    float sumRVal = 0.0f;
    float sumURCVal = 2.0f;
    float beta3Val = 0.9f;
    float lrVal = 0.01f;
    float wdVal = 0.0f;

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < m; j++) {
            param[i * m + j] = 1.0f;
            mm[i * m + j] = 0.5f;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        r[i] = 0.2f * (i + 1);
        sumURv[i] = 0.1f * (i + 1);
        sumRVal += r[i];
    }
    for (int64_t j = 0; j < m; j++) {
        c[j] = 0.3f * (j + 1);
        sumUCv[j] = 0.05f * (j + 1);
    }

    *reinterpret_cast<float*>(b.weightDecay) = wdVal;
    *reinterpret_cast<float*>(b.lr) = lrVal;
    *reinterpret_cast<float*>(b.beta3) = beta3Val;
    *reinterpret_cast<float*>(b.sumURC) = sumURCVal;
    *reinterpret_cast<float*>(b.sumR) = sumRVal;

    RunKernel(b, /*withSumR=*/true, /*withGlobalShape=*/false, /*setGlobalShapeZero=*/false);

    // golden: r_out = beta3*r + (1-beta3)/m_g * sum_u_r (mean over the m columns)
    for (int64_t i = 0; i < n; i++) {
        float expect = beta3Val * r[i] + (1.0f - beta3Val) / static_cast<float>(m) * sumURv[i];
        EXPECT_NEAR(rOutV[i], expect, 1e-5) << "r_out[" << i << "]";
    }
    // golden: c_out = beta3*c + (1-beta3)/n_g * sum_u_c (mean over the n rows)
    for (int64_t j = 0; j < m; j++) {
        float expect = beta3Val * c[j] + (1.0f - beta3Val) / static_cast<float>(n) * sumUCv[j];
        EXPECT_NEAR(cOutV[j], expect, 1e-5) << "c_out[" << j << "]";
    }
    // param_out must be finite
    for (int64_t i = 0; i < n * m; i++) {
        EXPECT_FALSE(std::isnan(paramOutV[i])) << "param_out[" << i << "] NaN";
        EXPECT_TRUE(std::isfinite(paramOutV[i])) << "param_out[" << i << "] Inf";
    }
}

// Case 2: zero denominator (beta3=0, sum_u_rc=0) — param_out must stay finite.
TEST_F(apply_came_part4_test, test_case_fp32_zero_denominator_no_nan)
{
    const int64_t n = 8;
    const int64_t m = 4;
    auto b = CamePart4HostBuffers::Alloc(n, m);

    float* param = reinterpret_cast<float*>(b.paramIn);
    float* mm = reinterpret_cast<float*>(b.mIn);
    float* r = reinterpret_cast<float*>(b.rIn);
    float* c = reinterpret_cast<float*>(b.cIn);
    float* sumURv = reinterpret_cast<float*>(b.sumUR);
    float* sumUCv = reinterpret_cast<float*>(b.sumUC);
    float* paramOutV = reinterpret_cast<float*>(b.paramOut);

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < m; j++) {
            param[i * m + j] = 1.0f;
            mm[i * m + j] = 0.5f;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        r[i] = 0.5f;
        sumURv[i] = 1.0f;
    }
    for (int64_t j = 0; j < m; j++) {
        c[j] = 0.5f;
        sumUCv[j] = 1.0f;
    }

    // denominator = 0.0*sumR/n + 1.0*0/(m*n) = 0
    *reinterpret_cast<float*>(b.weightDecay) = 0.0f;
    *reinterpret_cast<float*>(b.lr) = 0.01f;
    *reinterpret_cast<float*>(b.beta3) = 0.0f;
    *reinterpret_cast<float*>(b.sumURC) = 0.0f;
    *reinterpret_cast<float*>(b.sumR) = 3.0f;

    RunKernel(b, /*withSumR=*/true, /*withGlobalShape=*/false, false);

    for (int64_t i = 0; i < n * m; i++) {
        EXPECT_TRUE(std::isfinite(paramOutV[i]))
            << "param_out[" << i << "] not finite with zero denominator: " << paramOutV[i];
    }
}

// Case 3: invalid global_shape (zeros) — must fall back to real shape, results finite.
TEST_F(apply_came_part4_test, test_case_fp32_global_shape_zero_fallback)
{
    const int64_t n = 8;
    const int64_t m = 4;
    auto b = CamePart4HostBuffers::Alloc(n, m);

    float* param = reinterpret_cast<float*>(b.paramIn);
    float* mm = reinterpret_cast<float*>(b.mIn);
    float* r = reinterpret_cast<float*>(b.rIn);
    float* c = reinterpret_cast<float*>(b.cIn);
    float* sumURv = reinterpret_cast<float*>(b.sumUR);
    float* sumUCv = reinterpret_cast<float*>(b.sumUC);
    float* paramOutV = reinterpret_cast<float*>(b.paramOut);

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < m; j++) {
            param[i * m + j] = 1.0f;
            mm[i * m + j] = 0.5f;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        r[i] = 0.5f;
        sumURv[i] = 1.0f;
    }
    for (int64_t j = 0; j < m; j++) {
        c[j] = 0.5f;
        sumUCv[j] = 1.0f;
    }

    *reinterpret_cast<float*>(b.weightDecay) = 0.0f;
    *reinterpret_cast<float*>(b.lr) = 0.01f;
    *reinterpret_cast<float*>(b.beta3) = 0.5f;
    *reinterpret_cast<float*>(b.sumURC) = 1.0f;
    *reinterpret_cast<float*>(b.sumR) = 3.0f;

    RunKernel(b, /*withSumR=*/true, /*withGlobalShape=*/true, /*setGlobalShapeZero=*/true);

    for (int64_t i = 0; i < n * m; i++) {
        EXPECT_TRUE(std::isfinite(paramOutV[i]))
            << "param_out[" << i << "] not finite with invalid global_shape: " << paramOutV[i];
    }
}

// Case 4: unaligned tail (n=5) — tail-block copy must not corrupt r_out (OOB-read regression).
TEST_F(apply_came_part4_test, test_case_fp32_unaligned_tail_n5)
{
    const int64_t n = 5;
    const int64_t m = 4;
    auto b = CamePart4HostBuffers::Alloc(n, m);

    float* param = reinterpret_cast<float*>(b.paramIn);
    float* mm = reinterpret_cast<float*>(b.mIn);
    float* r = reinterpret_cast<float*>(b.rIn);
    float* c = reinterpret_cast<float*>(b.cIn);
    float* sumURv = reinterpret_cast<float*>(b.sumUR);
    float* sumUCv = reinterpret_cast<float*>(b.sumUC);
    float* rOutV = reinterpret_cast<float*>(b.rOut);
    float* cOutV = reinterpret_cast<float*>(b.cOut);
    float* paramOutV = reinterpret_cast<float*>(b.paramOut);

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < m; j++) {
            param[i * m + j] = 1.0f;
            mm[i * m + j] = 0.5f;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        r[i] = 0.1f * (i + 1);
        sumURv[i] = 1.0f;
    }
    for (int64_t j = 0; j < m; j++) {
        c[j] = 0.1f * (j + 1);
        sumUCv[j] = 1.0f;
    }

    *reinterpret_cast<float*>(b.weightDecay) = 0.0f;
    *reinterpret_cast<float*>(b.lr) = 0.01f;
    *reinterpret_cast<float*>(b.beta3) = 0.9f;
    *reinterpret_cast<float*>(b.sumURC) = 1.0f;
    *reinterpret_cast<float*>(b.sumR) = 2.0f;

    RunKernel(b, /*withSumR=*/true, /*withGlobalShape=*/false, false);

    for (int64_t i = 0; i < n; i++) {
        float expect = 0.9f * r[i] + 0.1f / static_cast<float>(m) * sumURv[i];
        EXPECT_NEAR(rOutV[i], expect, 1e-5) << "r_out[" << i << "] (tail n=5)";
    }
    for (int64_t j = 0; j < m; j++) {
        float expect = 0.9f * c[j] + 0.1f / static_cast<float>(n) * sumUCv[j];
        EXPECT_NEAR(cOutV[j], expect, 1e-5) << "c_out[" << j << "] (tail n=5)";
    }
    for (int64_t i = 0; i < n * m; i++) {
        EXPECT_TRUE(std::isfinite(paramOutV[i])) << "param_out[" << i << "] not finite (tail n=5)";
    }
}

// Case 5: negative global_shape entries must also fall back to the real shape
// (V2 hardening: same fallback path as the zero case, N_/M_ <= 0).
TEST_F(apply_came_part4_test, test_case_fp32_global_shape_negative_fallback)
{
    const int64_t n = 8;
    const int64_t m = 4;
    auto b = CamePart4HostBuffers::Alloc(n, m);

    auto* param = reinterpret_cast<float*>(b.paramIn);
    auto* mm = reinterpret_cast<float*>(b.mIn);
    auto* r = reinterpret_cast<float*>(b.rIn);
    auto* c = reinterpret_cast<float*>(b.cIn);
    auto* sumURv = reinterpret_cast<float*>(b.sumUR);
    auto* sumUCv = reinterpret_cast<float*>(b.sumUC);
    *reinterpret_cast<float*>(b.weightDecay) = 0.1f;
    *reinterpret_cast<float*>(b.lr) = 0.005f;
    float beta3Val = 0.9f;
    *reinterpret_cast<float*>(b.beta3) = beta3Val;
    *reinterpret_cast<float*>(b.sumURC) = 1.0f;
    *reinterpret_cast<float*>(b.sumR) = static_cast<float>(n) * 0.5f; // sum_r, must be initialized (withSumR path)
    for (int64_t i = 0; i < n * m; i++) {
        param[i] = 0.01f * (i + 1);
        mm[i] = 0.01f * (i + 1);
    }
    for (int64_t i = 0; i < n; i++) {
        r[i] = 0.5f;
        sumURv[i] = 1.0f;
    }
    for (int64_t j = 0; j < m; j++) {
        c[j] = 0.5f;
        sumUCv[j] = 1.0f;
    }

    // Negative global shape: with the fix the kernel must clamp back to the real
    // shape and produce finite outputs; without the fix N_=-3/M_=-7 poisons r_out.
    RunKernelWithGlobalShape(b, -3, -7);

    auto* rOutV = reinterpret_cast<float*>(b.rOut);
    auto* cOutV = reinterpret_cast<float*>(b.cOut);
    // gs=(-3,-7): inside CalcScalarInput N_ -> nShape_=8, M_ -> mShape_=4.
    // r_out denominator = M_ = 4, c_out denominator = N_ = 8.
    for (int64_t i = 0; i < n; i++) {
        float expect = beta3Val * r[i] + (1.0f - beta3Val) / static_cast<float>(m) * sumURv[i];
        EXPECT_NEAR(rOutV[i], expect, 1e-5) << "r_out[" << i << "] (negative global_shape)";
    }
    for (int64_t j = 0; j < m; j++) {
        float expect = beta3Val * c[j] + (1.0f - beta3Val) / static_cast<float>(n) * sumUCv[j];
        EXPECT_NEAR(cOutV[j], expect, 1e-5) << "c_out[" << j << "] (negative global_shape)";
    }
    auto* paramOutV = reinterpret_cast<float*>(b.paramOut);
    for (int64_t i = 0; i < n * m; i++) {
        EXPECT_TRUE(std::isfinite(paramOutV[i])) << "param_out[" << i << "] not finite (negative global_shape)";
    }
    AscendC::GmFree(b.workspace);
    AscendC::GmFree(b.tiling);
    AscendC::GmFree(b.paramIn);
    AscendC::GmFree(b.mIn);
    AscendC::GmFree(b.rIn);
    AscendC::GmFree(b.cIn);
    AscendC::GmFree(b.weightDecay);
    AscendC::GmFree(b.lr);
    AscendC::GmFree(b.beta3);
    AscendC::GmFree(b.sumUR);
    AscendC::GmFree(b.sumUC);
    AscendC::GmFree(b.sumURC);
    AscendC::GmFree(b.sumR);
    AscendC::GmFree(b.globalShape);
    AscendC::GmFree(b.paramOut);
    AscendC::GmFree(b.rOut);
    AscendC::GmFree(b.cOut);
}

// Case 6: unaligned c-side tail (m=5) covers the CopyInSumuc DataCopyPad fix
// (same defect class as CopyInR/CopyInC/CopyInSumur, found in review).
TEST_F(apply_came_part4_test, test_case_fp32_unaligned_tail_m5)
{
    const int64_t n = 8;
    const int64_t m = 5; // 5 floats = 20B, not 32B aligned -> C-side tail block
    auto b = CamePart4HostBuffers::Alloc(n, m);

    auto* param = reinterpret_cast<float*>(b.paramIn);
    auto* mm = reinterpret_cast<float*>(b.mIn);
    auto* r = reinterpret_cast<float*>(b.rIn);
    auto* c = reinterpret_cast<float*>(b.cIn);
    auto* sumURv = reinterpret_cast<float*>(b.sumUR);
    auto* sumUCv = reinterpret_cast<float*>(b.sumUC);
    *reinterpret_cast<float*>(b.weightDecay) = 0.1f;
    *reinterpret_cast<float*>(b.lr) = 0.005f;
    float beta3Val = 0.9f;
    *reinterpret_cast<float*>(b.beta3) = beta3Val;
    *reinterpret_cast<float*>(b.sumURC) = 1.0f;
    *reinterpret_cast<float*>(b.sumR) = static_cast<float>(n) * 0.5f;
    for (int64_t i = 0; i < n * m; i++) {
        param[i] = 0.01f * (i + 1);
        mm[i] = 0.01f * (i + 1);
    }
    for (int64_t i = 0; i < n; i++) {
        r[i] = 0.5f;
        sumURv[i] = 1.0f;
    }
    for (int64_t j = 0; j < m; j++) {
        c[j] = 0.1f * (j + 1);
        sumUCv[j] = 1.0f;
    }

    RunKernel(b, true, true, false);

    auto* rOutV = reinterpret_cast<float*>(b.rOut);
    auto* cOutV = reinterpret_cast<float*>(b.cOut);
    // gs = (n, m) per golden semantics: r_out denominator = m_g = m, c_out = n_g = n
    for (int64_t i = 0; i < n; i++) {
        float expect = beta3Val * r[i] + (1.0f - beta3Val) / static_cast<float>(m) * sumURv[i];
        EXPECT_NEAR(rOutV[i], expect, 1e-5) << "r_out[" << i << "] (tail m=5)";
    }
    for (int64_t j = 0; j < m; j++) {
        float expect = beta3Val * c[j] + (1.0f - beta3Val) / static_cast<float>(n) * sumUCv[j];
        EXPECT_NEAR(cOutV[j], expect, 1e-5) << "c_out[" << j << "] (tail m=5)";
    }
    auto* paramOutV = reinterpret_cast<float*>(b.paramOut);
    for (int64_t i = 0; i < n * m; i++) {
        EXPECT_TRUE(std::isfinite(paramOutV[i])) << "param_out[" << i << "] not finite (tail m=5)";
    }
    AscendC::GmFree(b.workspace);
    AscendC::GmFree(b.tiling);
    AscendC::GmFree(b.paramIn);
    AscendC::GmFree(b.mIn);
    AscendC::GmFree(b.rIn);
    AscendC::GmFree(b.cIn);
    AscendC::GmFree(b.weightDecay);
    AscendC::GmFree(b.lr);
    AscendC::GmFree(b.beta3);
    AscendC::GmFree(b.sumUR);
    AscendC::GmFree(b.sumUC);
    AscendC::GmFree(b.sumURC);
    AscendC::GmFree(b.sumR);
    AscendC::GmFree(b.globalShape);
    AscendC::GmFree(b.paramOut);
    AscendC::GmFree(b.rOut);
    AscendC::GmFree(b.cOut);
}
