/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_apply_ftrl.cpp
 * \brief Kernel-direct (CPU) UT for the RegBase ApplyFtrl kernel (DAV_3510 / arch35).
 *
 * SCOPE OF THIS FILE (CPU-side, tikicpulib):
 *   Run-only smoke coverage — compile + launch + branch-structure exercise, matching the
 *   repo convention for raw-VF (MicroAPI __VEC_SCOPE__) arch35 kernel-direct UT. See sibling
 *   precedents activation/relu6/tests/ut/op_kernel/arch35/test_relu6.cpp and
 *   activation/clipped_swiglu/tests/ut/op_kernel/test_clipped_swiglu.cpp: both instantiate the
 *   real kernel via a local template wrapper + ICPU_RUN_KF and assert ONLY that the launch
 *   completes (no in-CPU numerical EXPECT on the VF outputs). The raw-MicroAPI __VEC_SCOPE__
 *   register chain does not persist its writeback to UB/GM under the tikicpulib CPU simulator,
 *   so numerical golden comparison of the full FTRL compute chain is validated on the REAL NPU
 *   via the kernel-direct harness at probe/probe_full_chain/ (all branches x bf16/fp16/fp32).
 *
 * What THIS file guarantees (machine-checkable on CPU):
 *   - The templated Kernel<T> instantiates & compiles for T in {float, half, bfloat16_t}
 *     (three-dtype template coverage — LoadTileToFp32 / StoreFp32ToTile up/down cast paths,
 *      ReadScalarF bf16 ToFloat() vs static_cast paths).
 *   - Init()/Process()/ProcessTile()/ComputeTile() launch and return without fault for:
 *       * single-tile path (loopNum == 1)
 *       * multi-tile UB-split path (loopNum > 1) — Process() full+tail loop structure
 *       * mixed sign / branch dataset (linear_new >0 / <0 / ==0 ; |linear_new| >/<= l1)
 *
 * Numerical full-path evidence (Power identity, |linear|>l1 true/false Select, sign(0)=0,
 * three-way in-place writeback var/accum/linear, per-dtype tol bf16 7.8e-3 / fp16 9.8e-4 /
 * fp32 1.3e-4) lives in probe/probe_full_chain/RESULT.md (real Ascend950PR run).
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "../../../../op_kernel/arch35/apply_ftrl_tiling_data.h"
#include "../../../../op_kernel/arch35/apply_ftrl_regbase.h"

using namespace std;

// ---------------------------------------------------------------------------
// Local multi-dtype wrapper (celu paradigm). The production entry is compiled
// against a fixed DTYPE_VAR; here we drive the dtype via the template param T
// so all three dtypes build & launch in one translation unit.
// ---------------------------------------------------------------------------
template <typename T>
static void apply_ftrl_kernel(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr, GM_ADDR l1,
                              GM_ADDR l2, GM_ADDR lr_power, GM_ADDR var_out,
                              const ApplyFtrlOpTiling::ApplyFtrlEleTiling& tiling)
{
    AscendC::TPipe pipe;
    ApplyFtrlRegbase::Kernel<T> op;
    op.Init(var, accum, linear, grad, lr, l1, l2, lr_power, var_out, tiling, &pipe);
    op.Process();
}

template <typename T>
static inline T FromFloat(float v)
{
    return static_cast<T>(v);
}

static void FillTiling(ApplyFtrlOpTiling::ApplyFtrlEleTiling& t, int64_t total, int32_t ubFormer, int64_t loop,
                       int64_t tail)
{
    t.dim0 = total;
    t.coreNum = 1;
    t.ubFormer = ubFormer;
    t.blockFormer = total;
    t.blockNum = 1;
    t.ubLoopOfFormerBlock = loop;
    t.ubLoopOfTailBlock = loop;
    t.ubTailOfFormerBlock = tail;
    t.ubTailOfTailBlock = tail;
    t.elemNum = total;
    t.scheMode = 0;
}

// ---------------------------------------------------------------------------
// Generic single-launch runner: builds inputs from per-element vectors, runs the
// kernel, asserts the launch completes (run-only smoke). No numerical EXPECT on
// VF outputs — see file header for the CPU-sim rationale and NPU evidence pointer.
// ---------------------------------------------------------------------------
template <typename T>
static void RunSmoke(const std::vector<float>& varIn, const std::vector<float>& accumIn,
                     const std::vector<float>& linearIn, const std::vector<float>& gradIn, float lrS, float l1S,
                     float l2S, float lrPowerS, int32_t ubFormer, const std::string& tag)
{
    const size_t n = varIn.size();
    ASSERT_EQ(accumIn.size(), n) << tag;
    ASSERT_EQ(linearIn.size(), n) << tag;
    ASSERT_EQ(gradIn.size(), n) << tag;

    const size_t dataBytes = n * sizeof(T);
    const size_t scalarBytes = sizeof(T);

    uint8_t* var = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* accum = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* linear = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* grad = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* lr = (uint8_t*)AscendC::GmAlloc(scalarBytes);
    uint8_t* l1 = (uint8_t*)AscendC::GmAlloc(scalarBytes);
    uint8_t* l2 = (uint8_t*)AscendC::GmAlloc(scalarBytes);
    uint8_t* lrPower = (uint8_t*)AscendC::GmAlloc(scalarBytes);
    uint8_t* varOut = (uint8_t*)AscendC::GmAlloc(dataBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);

    ASSERT_NE(var, nullptr) << tag;
    ASSERT_NE(accum, nullptr) << tag;
    ASSERT_NE(linear, nullptr) << tag;
    ASSERT_NE(grad, nullptr) << tag;
    ASSERT_NE(varOut, nullptr) << tag;

    auto* varT = reinterpret_cast<T*>(var);
    auto* accumT = reinterpret_cast<T*>(accum);
    auto* linearT = reinterpret_cast<T*>(linear);
    auto* gradT = reinterpret_cast<T*>(grad);
    for (size_t i = 0; i < n; ++i) {
        varT[i] = FromFloat<T>(varIn[i]);
        accumT[i] = FromFloat<T>(accumIn[i]);
        linearT[i] = FromFloat<T>(linearIn[i]);
        gradT[i] = FromFloat<T>(gradIn[i]);
    }
    *reinterpret_cast<T*>(lr) = FromFloat<T>(lrS);
    *reinterpret_cast<T*>(l1) = FromFloat<T>(l1S);
    *reinterpret_cast<T*>(l2) = FromFloat<T>(l2S);
    *reinterpret_cast<T*>(lrPower) = FromFloat<T>(lrPowerS);

    ApplyFtrlOpTiling::ApplyFtrlEleTiling tiling;
    int64_t loop = static_cast<int64_t>((n + ubFormer - 1) / ubFormer);
    int64_t tail = static_cast<int64_t>(n - (loop - 1) * ubFormer);
    FillTiling(tiling, static_cast<int64_t>(n), ubFormer, loop, tail);

    auto Kernel = [&](GM_ADDR v, GM_ADDR a, GM_ADDR l, GM_ADDR g, GM_ADDR lrp, GM_ADDR l1p, GM_ADDR l2p, GM_ADDR pw,
                      GM_ADDR vo) { apply_ftrl_kernel<T>(v, a, l, g, lrp, l1p, l2p, pw, vo, tiling); };

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    // Run-only smoke: assert launch completes without fault (repo raw-VF UT convention).
    ICPU_RUN_KF(Kernel, 1, var, accum, linear, grad, lr, l1, l2, lrPower, varOut);
    SUCCEED() << tag << " kernel launch completed (n=" << n << ", ubFormer=" << ubFormer << ")";

    AscendC::GmFree(var);
    AscendC::GmFree(accum);
    AscendC::GmFree(linear);
    AscendC::GmFree(grad);
    AscendC::GmFree(lr);
    AscendC::GmFree(l1);
    AscendC::GmFree(l2);
    AscendC::GmFree(lrPower);
    AscendC::GmFree(varOut);
    AscendC::GmFree(workspace);
}

class ApplyFtrlKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ApplyFtrlKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "ApplyFtrlKernelTest TearDown" << endl; }
};

// ---------------------------------------------------------------------------
// Mixed dataset that exercises every branch structurally (launch coverage):
//   - some elements with linear_new > 0  (sign +1)
//   - some with linear_new < 0           (sign -1)
//   - one element engineered so |linear_new| <= l1 -> FALSE branch (var_new = 0)
//   - one element with linear_new == 0   -> sign 0
// grad varied sign/magnitude; accum > 0 (Ln domain).
// ---------------------------------------------------------------------------
static void MakeMixed(std::vector<float>& var, std::vector<float>& accum, std::vector<float>& linear,
                      std::vector<float>& grad)
{
    var = {0.5f, -0.3f, 1.2f, 0.0f, 0.7f, -0.9f, 0.25f, 2.0f};
    accum = {1.0f, 0.5f, 2.0f, 1.5f, 0.8f, 1.1f, 3.0f, 0.4f};
    linear = {0.0f, 0.2f, -0.5f, 0.0f, 0.05f, 0.6f, -0.02f, 0.9f};
    grad = {0.1f, -0.4f, 0.3f, 0.0f, -0.2f, 0.5f, 0.15f, -0.7f};
}

// ===== fp32 =====
TEST_F(ApplyFtrlKernelTest, fp32_mixed_branches)
{
    std::vector<float> var, accum, linear, grad;
    MakeMixed(var, accum, linear, grad);
    RunSmoke<float>(var, accum, linear, grad, /*lr*/ 0.01f, /*l1*/ 0.05f, /*l2*/ 0.02f, /*lr_power*/ -0.5f,
                    /*ubFormer*/ 256, "fp32_mixed");
}

TEST_F(ApplyFtrlKernelTest, fp32_ub_split)
{
    // n = 2048 > ubFormer 512 -> loopNum = 4, exercises multi-tile Process loop.
    const size_t n = 2048;
    std::vector<float> var(n), accum(n), linear(n), grad(n);
    for (size_t i = 0; i < n; ++i) {
        var[i] = 0.5f + 0.001f * (i % 7);
        accum[i] = 1.0f + 0.01f * (i % 5);
        linear[i] = (i % 2 ? 0.3f : -0.3f);
        grad[i] = 0.1f * ((i % 3) - 1);
    }
    RunSmoke<float>(var, accum, linear, grad, 0.01f, 0.01f, 0.005f, -0.5f, /*ubFormer*/ 512, "fp32_ubsplit");
}

TEST_F(ApplyFtrlKernelTest, fp32_l1_zero_all_true_branch)
{
    std::vector<float> var, accum, linear, grad;
    MakeMixed(var, accum, linear, grad);
    RunSmoke<float>(var, accum, linear, grad, 0.01f, /*l1*/ 0.0f, /*l2*/ 0.0f, -0.5f, 256, "fp32_l1zero");
}

// ===== fp16 =====
TEST_F(ApplyFtrlKernelTest, fp16_mixed_branches)
{
    std::vector<float> var, accum, linear, grad;
    MakeMixed(var, accum, linear, grad);
    RunSmoke<half>(var, accum, linear, grad, 0.01f, 0.05f, 0.02f, -0.5f, 256, "fp16_mixed");
}

TEST_F(ApplyFtrlKernelTest, fp16_ub_split)
{
    const size_t n = 1024;
    std::vector<float> var(n), accum(n), linear(n), grad(n);
    for (size_t i = 0; i < n; ++i) {
        var[i] = 0.5f;
        accum[i] = 1.0f + 0.01f * (i % 4);
        linear[i] = (i % 2 ? 0.2f : -0.2f);
        grad[i] = 0.1f;
    }
    RunSmoke<half>(var, accum, linear, grad, 0.01f, 0.01f, 0.005f, -0.5f, /*ubFormer*/ 256, "fp16_ubsplit");
}

// ===== bf16 =====
TEST_F(ApplyFtrlKernelTest, bf16_mixed_branches)
{
    std::vector<float> var, accum, linear, grad;
    MakeMixed(var, accum, linear, grad);
    RunSmoke<bfloat16_t>(var, accum, linear, grad, 0.01f, 0.05f, 0.02f, -0.5f, 256, "bf16_mixed");
}

TEST_F(ApplyFtrlKernelTest, bf16_ub_split)
{
    const size_t n = 1024;
    std::vector<float> var(n), accum(n), linear(n), grad(n);
    for (size_t i = 0; i < n; ++i) {
        var[i] = 0.5f;
        accum[i] = 1.0f + 0.01f * (i % 4);
        linear[i] = (i % 2 ? 0.25f : -0.25f);
        grad[i] = 0.1f;
    }
    RunSmoke<bfloat16_t>(var, accum, linear, grad, 0.01f, 0.01f, 0.005f, -0.5f, /*ubFormer*/ 256, "bf16_ubsplit");
}
