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
 * \file test_fused_sgd.cpp
 * \brief Kernel-direct (CPU) UT for the RegBase FusedSgd kernel (DAV_3510 / arch35).
 *
 * SCOPE OF THIS FILE (CPU-side, tikicpulib):
 *   Run-only smoke coverage — compile + launch + branch-structure exercise, matching the
 *   repo convention for raw-VF (MicroAPI __VEC_SCOPE__) arch35 kernel-direct UT. See the
 *   optim-sibling precedent optim/apply_ftrl/tests/ut/op_kernel/arch35/test_apply_ftrl.cpp
 *   (and activation/relu6/.../arch35/test_relu6.cpp): both instantiate the real kernel via a
 *   local template wrapper + ICPU_RUN_KF and assert ONLY that the launch completes (no in-CPU
 *   numerical EXPECT on the VF outputs). The raw-MicroAPI __VEC_SCOPE__ register chain does not
 *   persist its writeback to UB/GM under the tikicpulib CPU simulator, so numerical golden
 *   comparison of the full fused-SGD compute chain is validated on the REAL NPU via the
 *   kernel-direct harness under probe/ (all condition branches x bf16/fp16/fp32) and via the
 *   ST precision suite (matches_oracle torch._fused_sgd_).
 *
 * What THIS file guarantees (machine-checkable on CPU):
 *   - The templated FusedSgdRegbase<T, float> instantiates & compiles for T in
 *     {float, half, bfloat16_t} — three-dtype template coverage exercising the
 *     LoadOneTensorForDtypeT / StoreOneTensorForDtypeT up/down-cast paths and the
 *     FP32 vs FP16/BF16 UB-layout branch in Init().
 *   - Init()/Process()/ComputeTile() launch and return without fault for every attribute
 *     condition branch in the fused chain:
 *       * gradScale on / off        (Step 1 scale + g̃ writeback to grads_ref)
 *       * maximize on / off         (Step 2 negate)
 *       * weightDecay 0 / >0        (Step 3 g_wd = g_max + wd*params)
 *       * momentum first-step       (Step 4 v_next = g_wd)
 *       * momentum non-first-step   (Step 4 v_next = μ*x + (1-dampening)*g_wd)
 *       * dampening 0 / >0
 *       * nesterov on / off         (Step 5 g_final = g_wd + μ*v_next | v_next)
 *       * no-momentum passthrough   (useMomentum == 0 : gradReg stays g_wd)
 *       * single-tile (loopNum == 1) and multi-tile UB-split (loopNum > 1) Process loop
 *       * multi-tensor TensorList (tensorStart..tensorEnd range) and empty-tensor skip
 *
 * Numerical full-path evidence (per-dtype tol bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4,
 * matches_oracle torch._fused_sgd_, grads_ref g̃ writeback, momentum state persistence,
 * NaN/Inf propagation) lives on the real Ascend950PR run (probe/ + ST reports).
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <sstream>
#include <cstdint>
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "../../../../op_kernel/fused_sgd_tiling_data.h"
#include "../../../../op_kernel/arch35/fused_sgd_regbase.h"

using namespace std;
using namespace FusedSgdRegbaseNs;

// ---------------------------------------------------------------------------
// Local multi-dtype wrapper (apply_ftrl / celu paradigm). The production entry
// fused_sgd(...) is compiled against a fixed DTYPE_X; here we drive the dtype via
// the template param T so all three dtypes build & launch in one translation unit.
// Signature mirrors the production entry (arch35/fused_sgd.cpp).
// ---------------------------------------------------------------------------
template <typename T>
static void fused_sgd_kernel(GM_ADDR params, GM_ADDR grads, GM_ADDR momentum_buffer_list, GM_ADDR grad_scale,
                             GM_ADDR params_ref, GM_ADDR grads_ref, GM_ADDR momentum_buffer_list_out,
                             const FusedSgdTilingData& tilingData, uint64_t tensorStart, uint64_t tensorEnd)
{
    AscendC::TPipe pipe;
    FusedSgdRegbase<T, float> op(&pipe);
    op.Init(params, grads, momentum_buffer_list, grad_scale, params_ref, grads_ref, momentum_buffer_list_out,
            tilingData, tensorStart, tensorEnd);
    op.Process();
}

template <typename T1, typename T2>
static inline T1 CeilA2B(T1 a, T2 b)
{
    return (b == 0) ? a : (a + b - 1) / b;
}

template <typename T>
static inline T FromFloat(float v) { return static_cast<T>(v); }

// ---------------------------------------------------------------------------
// Build a ListTensorDesc GM buffer for a set of tensors (mirrors the DYNAMIC
// TensorList ABI consumed by ListTensorDesc in the kernel Init/Process). Data is
// filled in-memory (deterministic mixed dataset) — no file I/O, run-only smoke.
// ---------------------------------------------------------------------------
template <typename T>
static uint8_t* CreateTensorList(const std::vector<std::vector<uint64_t>>& shapeInfos, float base)
{
    uint64_t descCount = 1 + shapeInfos.size() * 2;
    for (auto& s : shapeInfos) {
        descCount += s.size();
    }
    std::vector<uint64_t> shapeSizeList;
    uint64_t* desc = (uint64_t*)AscendC::GmAlloc(descCount * sizeof(uint64_t));
    *desc = (descCount - shapeInfos.size()) * sizeof(uint64_t);
    uint64_t addrIndex = 0;
    for (size_t i = 0; i < shapeInfos.size(); i++) {
        addrIndex++;
        uint16_t dimCount = static_cast<uint16_t>(shapeInfos[i].size());
        *(desc + addrIndex) = ((uint64_t)(i) << 32) + dimCount;
        uint64_t shapeSize = 1;
        for (size_t j = 0; j < dimCount; j++) {
            addrIndex++;
            *(desc + addrIndex) = shapeInfos[i][j];
            shapeSize *= shapeInfos[i][j];
        }
        shapeSizeList.push_back(shapeSize);
    }
    for (size_t i = 0; i < shapeInfos.size(); i++) {
        addrIndex++;
        uint64_t dataSize = shapeSizeList[i] * sizeof(T);
        uint8_t* dataPtr = (uint8_t*)AscendC::GmAlloc(CeilA2B(dataSize, 32) * 32);
        T* typed = reinterpret_cast<T*>(dataPtr);
        for (uint64_t k = 0; k < shapeSizeList[i]; k++) {
            // Mixed sign / magnitude so maximize / weight-decay / momentum branches
            // all exercise non-trivial data.
            float v = base + 0.01f * static_cast<float>((k % 7)) - 0.03f * static_cast<float>((k % 3));
            typed[k] = FromFloat<T>(v);
        }
        *(desc + addrIndex) = (uint64_t)dataPtr;
    }
    return (uint8_t*)desc;
}

template <typename T>
static void FreeTensorList(uint8_t* addr, const std::vector<std::vector<uint64_t>>& shapeInfos)
{
    uint64_t dataPtrOffset = *((uint64_t*)addr);
    uint8_t* dataAddr = addr + dataPtrOffset;
    for (size_t i = 0; i < shapeInfos.size(); i++) {
        uint8_t* tensorAddr = (uint8_t*)(*((uint64_t*)(dataAddr) + i));
        AscendC::GmFree((void*)tensorAddr);
    }
    AscendC::GmFree((void*)addr);
}

// ---------------------------------------------------------------------------
// Generic single-launch runner. Builds params/grads/momentum TensorLists + refs +
// grad_scale from the given shapes/attrs, launches the real templated RegBase kernel,
// asserts the launch completes (run-only smoke). No numerical EXPECT on VF outputs —
// see file header for the CPU-sim rationale and NPU/ST evidence pointer.
// ---------------------------------------------------------------------------
struct SgdAttrs {
    float weightDecay = 0.0f;
    float momentum = 0.0f;
    float lr = 0.001f;
    float dampening = 0.0f;
    uint64_t nesterov = 0;
    uint64_t maximize = 0;
    uint64_t isFirstStep = 1;
    uint64_t useGradScale = 1;
    uint64_t useMomentum = 1;
    float gradScaleValue = 0.5f;
    uint64_t coreCalcMax = 4088;
};

template <typename T>
static void RunSmoke(const std::vector<std::vector<uint64_t>>& shapeInfos, const SgdAttrs& a, const std::string& tag)
{
    uint64_t tensorNum = shapeInfos.size();

    uint8_t* params = CreateTensorList<T>(shapeInfos, 0.5f);
    uint8_t* grads = CreateTensorList<T>(shapeInfos, 0.2f);
    uint8_t* paramsRef = CreateTensorList<T>(shapeInfos, 0.0f);
    uint8_t* gradsRef = CreateTensorList<T>(shapeInfos, 0.0f);
    uint8_t* momentum = a.useMomentum ? CreateTensorList<T>(shapeInfos, 0.1f) : nullptr;
    uint8_t* momentumOut = a.useMomentum ? CreateTensorList<T>(shapeInfos, 0.0f) : nullptr;

    uint8_t* gradScale = (uint8_t*)AscendC::GmAlloc(sizeof(float));
    *reinterpret_cast<float*>(gradScale) = a.gradScaleValue;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);

    FusedSgdTilingData tiling;
    tiling.weightDecay = a.weightDecay;
    tiling.momentum = a.momentum;
    tiling.lr = a.lr;
    tiling.dampening = a.dampening;
    tiling.nesterov = a.nesterov;
    tiling.maximize = a.maximize;
    tiling.isFirstStep = a.isFirstStep;
    tiling.useGradScale = a.useGradScale;
    tiling.useMomentum = a.useMomentum;
    tiling.tensorNum = tensorNum;
    tiling.tensorsPerCore = tensorNum;  // single block processes all tensors
    tiling.usedCoreNum = 1;
    tiling.coreCalcMax = a.coreCalcMax;

    auto Kernel = [&](GM_ADDR p, GM_ADDR g, GM_ADDR m, GM_ADDR gs, GM_ADDR pr, GM_ADDR gr, GM_ADDR mo) {
        fused_sgd_kernel<T>(p, g, m, gs, pr, gr, mo, tiling, /*tensorStart*/ 0, /*tensorEnd*/ tensorNum);
    };

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    // Run-only smoke: assert launch completes without fault (repo raw-VF UT convention).
    ICPU_RUN_KF(Kernel, 1, params, grads, momentum, gradScale, paramsRef, gradsRef, momentumOut);
    SUCCEED() << tag << " kernel launch completed (tensorNum=" << tensorNum << ")";

    FreeTensorList<T>(params, shapeInfos);
    FreeTensorList<T>(grads, shapeInfos);
    FreeTensorList<T>(paramsRef, shapeInfos);
    FreeTensorList<T>(gradsRef, shapeInfos);
    if (a.useMomentum) {
        FreeTensorList<T>(momentum, shapeInfos);
        FreeTensorList<T>(momentumOut, shapeInfos);
    }
    AscendC::GmFree(gradScale);
    AscendC::GmFree(workspace);
}

class FusedSgdAptKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "FusedSgdAptKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "FusedSgdAptKernelTest TearDown" << endl; }
};

// A canonical "all features on" attr set: gradScale + maximize + weightDecay + momentum
// (non-first-step) + dampening + nesterov-off (nesterov requires dampening==0, covered
// separately). Exercises the longest fused chain.
static SgdAttrs FullChain()
{
    SgdAttrs a;
    a.weightDecay = 0.01f;
    a.momentum = 0.9f;
    a.lr = 0.001f;
    a.dampening = 0.1f;
    a.nesterov = 0;
    a.maximize = 1;
    a.isFirstStep = 0;
    a.useGradScale = 1;
    a.useMomentum = 1;
    return a;
}

// ===================== fp32 =====================
TEST_F(FusedSgdAptKernelTest, fp32_full_chain)
{
    RunSmoke<float>({{8}}, FullChain(), "fp32_full_chain");
}

TEST_F(FusedSgdAptKernelTest, fp32_first_step_no_gradscale)
{
    SgdAttrs a;  // isFirstStep=1, useGradScale=1 default -> flip gradscale off
    a.useGradScale = 0;
    a.momentum = 0.9f;
    a.isFirstStep = 1;
    RunSmoke<float>({{16}}, a, "fp32_first_step_no_gradscale");
}

TEST_F(FusedSgdAptKernelTest, fp32_no_momentum_passthrough)
{
    SgdAttrs a;
    a.useMomentum = 0;
    a.momentum = 0.0f;
    a.weightDecay = 0.05f;
    RunSmoke<float>({{8}}, a, "fp32_no_momentum");
}

TEST_F(FusedSgdAptKernelTest, fp32_nesterov)
{
    SgdAttrs a;
    a.momentum = 0.9f;
    a.dampening = 0.0f;  // nesterov requires dampening == 0
    a.nesterov = 1;
    a.isFirstStep = 0;
    a.weightDecay = 0.01f;
    RunSmoke<float>({{8}}, a, "fp32_nesterov");
}

TEST_F(FusedSgdAptKernelTest, fp32_ub_split_multitile)
{
    // dataCount 8192 > coreCalcMax 512 -> loopNum = 16, exercises Process full+tail loop.
    SgdAttrs a = FullChain();
    a.coreCalcMax = 512;
    RunSmoke<float>({{8192}}, a, "fp32_ub_split");
}

TEST_F(FusedSgdAptKernelTest, fp32_multi_tensor_list)
{
    // Multiple tensors of differing shapes drive the per-tensor Process loop + one
    // empty tensor to exercise the tensorDataNum == 0 skip.
    RunSmoke<float>({{4}, {17}, {0}, {33}}, FullChain(), "fp32_multi_tensor");
}

// ===================== fp16 =====================
TEST_F(FusedSgdAptKernelTest, fp16_full_chain)
{
    RunSmoke<half>({{8}}, FullChain(), "fp16_full_chain");
}

TEST_F(FusedSgdAptKernelTest, fp16_first_step_no_gradscale)
{
    SgdAttrs a;
    a.useGradScale = 0;
    a.momentum = 0.9f;
    a.isFirstStep = 1;
    RunSmoke<half>({{16}}, a, "fp16_first_step_no_gradscale");
}

TEST_F(FusedSgdAptKernelTest, fp16_no_momentum_passthrough)
{
    SgdAttrs a;
    a.useMomentum = 0;
    a.momentum = 0.0f;
    a.weightDecay = 0.05f;
    RunSmoke<half>({{8}}, a, "fp16_no_momentum");
}

TEST_F(FusedSgdAptKernelTest, fp16_ub_split_multitile)
{
    SgdAttrs a = FullChain();
    a.coreCalcMax = 256;
    RunSmoke<half>({{2048}}, a, "fp16_ub_split");
}

// ===================== bf16 =====================
TEST_F(FusedSgdAptKernelTest, bf16_full_chain)
{
    RunSmoke<bfloat16_t>({{8}}, FullChain(), "bf16_full_chain");
}

TEST_F(FusedSgdAptKernelTest, bf16_first_step_no_gradscale)
{
    SgdAttrs a;
    a.useGradScale = 0;
    a.momentum = 0.9f;
    a.isFirstStep = 1;
    RunSmoke<bfloat16_t>({{16}}, a, "bf16_first_step_no_gradscale");
}

TEST_F(FusedSgdAptKernelTest, bf16_no_momentum_passthrough)
{
    SgdAttrs a;
    a.useMomentum = 0;
    a.momentum = 0.0f;
    a.weightDecay = 0.05f;
    RunSmoke<bfloat16_t>({{8}}, a, "bf16_no_momentum");
}

TEST_F(FusedSgdAptKernelTest, bf16_nesterov)
{
    SgdAttrs a;
    a.momentum = 0.9f;
    a.dampening = 0.0f;
    a.nesterov = 1;
    a.isFirstStep = 0;
    a.weightDecay = 0.01f;
    RunSmoke<bfloat16_t>({{8}}, a, "bf16_nesterov");
}

TEST_F(FusedSgdAptKernelTest, bf16_ub_split_multitile)
{
    SgdAttrs a = FullChain();
    a.coreCalcMax = 256;
    RunSmoke<bfloat16_t>({{2048}}, a, "bf16_ub_split");
}
