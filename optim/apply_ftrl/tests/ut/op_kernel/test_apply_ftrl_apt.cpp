/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_apply_ftrl_apt.cpp
 * \brief ApplyFtrl op_kernel CPU UT (arch35) — RegBase rewrite.
 *
 * Framework
 * ---------
 * tikicpulib CPU kernel direct-call, the SAME framework/convention as the
 * sibling operator apply_ftrl_v2 (optim/apply_ftrl_v2/tests/ut/op_kernel).
 * The kernel entry is compiled with -DDTYPE_VAR=float (see CMakeLists.txt) and
 * driven via ICPU_RUN_KF.
 *
 * Scope of this file (smoke) — and why golden is NOT done here
 * ------------------------------------------------------------
 * The arch35 RegBase Compute() uses high-order VF / scalar-vector instructions
 * (Power, CompareScalar, Select, ...) that the tikicpulib CPU simulator on this
 * build does NOT emulate: running the non-empty path in CPU sim emits repeated
 *     "scalar_pv.cc:204 exec unknown instr->name()"
 * and leaves every output buffer unwritten (var_out/accum/linear stay at their
 * input/sentinel values). A CPU-sim golden comparison is therefore not
 * representative of on-device behaviour. This matches the apply_ftrl_v2
 * op_kernel UT, which is likewise smoke-only.
 *
 * Consequently these cases verify:
 *   1. the kernel entry links and runs without crash/abort for representative
 *      fp32 shapes — single UB tile and multi-tile UB loop (host tiling path);
 *   2. branch-covering input data (sign / |linear|<=l1 threshold) drives the
 *      kernel without crashing;
 *   3. empty tensor (N=0): Init short-circuits and Process() returns without
 *      touching var_out — asserted via an untouched sentinel (this check does
 *      NOT depend on VF emulation, so it is a real functional assertion).
 *
 * Precision / compute-order-alignment golden verification for fp32 is covered
 * by ST on NPU (see the ST suite), not here.
 *
 * NOTE: this file only ADDS UT; it does not touch kernel/host implementation.
 *
 * Tile-size note (observed CPU-sim constraint): CompareScalar in tikicpulib
 * requires the per-call element count * sizeof to be a multiple of 256B (=64
 * fp32 elements). The kernel's Compute() aligns a tail only to 8 elements, so a
 * total whose element count is not a multiple of 64 aborts the last tile in CPU
 * sim. All smoke shapes below are 64-aligned. The task's normal shape
 * (2,56,7156,2) has total % 64 == 0 and is unaffected; arbitrary non-64-aligned
 * totals are flagged for A1 review + ST/NPU confirmation.
 */

#include <cstdint>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/arch35/apply_ftrl_tiling_data.h"

using namespace std;

// CPU KT entry: single non-template extern "C" symbol (dtype fixed to float by
// -DDTYPE_VAR=float). Declared here, defined in op_kernel/arch35/apply_ftrl.cpp.
extern "C" __global__ __aicore__ void apply_ftrl(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr,
                                                 GM_ADDR l1, GM_ADDR l2, GM_ADDR lr_power, GM_ADDR var_out,
                                                 GM_ADDR workspace, GM_ADDR tiling);

namespace {

struct FtrlScalars {
    float lr;
    float l1;
    float l2;
    float lrPower;
};

// Allocate GM, copy in host data, fill a 3-field tiling {total, blockFactor,
// ubFactor} (single core owns everything), run the kernel. Smoke only: no
// output assertion (see file header for rationale).
void RunKernelSmoke(const std::vector<float>& var, const std::vector<float>& accum, const std::vector<float>& linear,
                    const std::vector<float>& grad, const FtrlScalars& s, int64_t ubFactor)
{
    const size_t n = var.size();
    const size_t dataSize = n * sizeof(float);
    const size_t scalarSize = sizeof(float);
    const size_t tilingSize = sizeof(ApplyFtrlTilingData);
    const uint32_t blockDim = 1;

    uint8_t* varG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* accumG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* linearG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* lrG = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* l1G = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* l2G = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* lrPowerG = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* varOutG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    ASSERT_NE(varG, nullptr);
    ASSERT_NE(accumG, nullptr);
    ASSERT_NE(linearG, nullptr);
    ASSERT_NE(gradG, nullptr);
    ASSERT_NE(varOutG, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    memcpy(varG, var.data(), dataSize);
    memcpy(accumG, accum.data(), dataSize);
    memcpy(linearG, linear.data(), dataSize);
    memcpy(gradG, grad.data(), dataSize);
    *reinterpret_cast<float*>(lrG) = s.lr;
    *reinterpret_cast<float*>(l1G) = s.l1;
    *reinterpret_cast<float*>(l2G) = s.l2;
    *reinterpret_cast<float*>(lrPowerG) = s.lrPower;

    auto* td = reinterpret_cast<ApplyFtrlTilingData*>(tiling);
    td->totalElements = static_cast<int64_t>(n);
    td->blockFactor = static_cast<int64_t>(n); // single core owns everything
    td->ubFactor = ubFactor;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(apply_ftrl, blockDim, varG, accumG, linearG, gradG, lrG, l1G, l2G, lrPowerG, varOutG, workspace,
                tiling);

    AscendC::GmFree(varG);
    AscendC::GmFree(accumG);
    AscendC::GmFree(linearG);
    AscendC::GmFree(gradG);
    AscendC::GmFree(lrG);
    AscendC::GmFree(l1G);
    AscendC::GmFree(l2G);
    AscendC::GmFree(lrPowerG);
    AscendC::GmFree(varOutG);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

} // namespace

class ApplyFtrlKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ApplyFtrlKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "ApplyFtrlKernelTest TearDown" << endl; }
};

// -----------------------------------------------------------------------------
// Case 1: single full UB tile (n == ubFactor == 256). Basic uniform data.
// -----------------------------------------------------------------------------
TEST_F(ApplyFtrlKernelTest, test_fp32_smoke_single_tile)
{
    constexpr size_t n = 256;
    std::vector<float> var(n, 0.5f), accum(n, 1.0f), linear(n, 0.0f), grad(n, 0.1f);
    FtrlScalars s{0.01f, 0.0f, 0.0f, -0.5f};
    RunKernelSmoke(var, accum, linear, grad, s, /*ubFactor=*/256);
}

// -----------------------------------------------------------------------------
// Case 2: multi-tile UB loop (total=2048, ubFactor=1024 -> 2 tiles). Exercises
// the Process() UB-split loop at the host's production tile size.
// -----------------------------------------------------------------------------
TEST_F(ApplyFtrlKernelTest, test_fp32_smoke_multi_tile_ub_split)
{
    constexpr size_t n = 2048;
    std::vector<float> var(n), accum(n), linear(n), grad(n);
    for (size_t i = 0; i < n; ++i) {
        var[i] = 0.5f + 0.001f * static_cast<float>(i % 13);
        accum[i] = 1.0f + 0.05f * static_cast<float>(i % 9);
        linear[i] = -0.2f + 0.01f * static_cast<float>(i % 41);
        grad[i] = 0.1f;
    }
    FtrlScalars s{0.01f, 0.02f, 0.005f, -0.5f};
    RunKernelSmoke(var, accum, linear, grad, s, /*ubFactor=*/1024);
}

// -----------------------------------------------------------------------------
// Case 3: sign / threshold branch data (grad=0). Seeds linear across the l1
// threshold: +0.5 (GT), -0.5 (LT), +0.05/-0.05/0.0 (|ln|<=l1). Smoke-drives the
// branch code paths; branch-value correctness is asserted by ST on NPU.
// -----------------------------------------------------------------------------
TEST_F(ApplyFtrlKernelTest, test_fp32_smoke_sign_threshold_data)
{
    const std::vector<float> seed = {0.5f, -0.5f, 0.05f, -0.05f, 0.0f, 0.2f, -0.2f, 0.09f};
    constexpr size_t n = 256;
    std::vector<float> var(n, 0.5f), accum(n, 1.0f), linear(n), grad(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        linear[i] = seed[i % seed.size()];
    }
    FtrlScalars s{0.01f, 0.1f, 0.01f, -0.5f};
    RunKernelSmoke(var, accum, linear, grad, s, /*ubFactor=*/256);
}

// -----------------------------------------------------------------------------
// Case 4: empty tensor (N=0). Init sees totalElements==0 -> blockLen==0 ->
// Process() returns immediately; var_out is left untouched (sentinel intact).
// This assertion does not depend on VF emulation, so it is a real functional
// check of the early-exit path.
// -----------------------------------------------------------------------------
TEST_F(ApplyFtrlKernelTest, test_fp32_empty_tensor_early_exit)
{
    const size_t alloc = 1;
    const size_t dataSize = alloc * sizeof(float);
    const size_t scalarSize = sizeof(float);
    const size_t tilingSize = sizeof(ApplyFtrlTilingData);
    const uint32_t blockDim = 1;

    uint8_t* varG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* accumG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* linearG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* gradG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* lrG = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* l1G = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* l2G = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* lrPowerG = (uint8_t*)AscendC::GmAlloc(scalarSize);
    uint8_t* varOutG = (uint8_t*)AscendC::GmAlloc(dataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    ASSERT_NE(varOutG, nullptr);
    ASSERT_NE(tiling, nullptr);

    reinterpret_cast<float*>(varG)[0] = 0.5f;
    reinterpret_cast<float*>(accumG)[0] = 1.0f;
    reinterpret_cast<float*>(linearG)[0] = 0.0f;
    reinterpret_cast<float*>(gradG)[0] = 0.1f;
    *reinterpret_cast<float*>(lrG) = 0.01f;
    *reinterpret_cast<float*>(l1G) = 0.0f;
    *reinterpret_cast<float*>(l2G) = 0.0f;
    *reinterpret_cast<float*>(lrPowerG) = -0.5f;
    const float sentinel = -98765.0f;
    reinterpret_cast<float*>(varOutG)[0] = sentinel;

    auto* td = reinterpret_cast<ApplyFtrlTilingData*>(tiling);
    td->totalElements = 0;
    td->blockFactor = 0;
    td->ubFactor = 0;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(apply_ftrl, blockDim, varG, accumG, linearG, gradG, lrG, l1G, l2G, lrPowerG, varOutG, workspace,
                tiling);

    // N=0 must not write any output.
    EXPECT_FLOAT_EQ(reinterpret_cast<float*>(varOutG)[0], sentinel);

    AscendC::GmFree(varG);
    AscendC::GmFree(accumG);
    AscendC::GmFree(linearG);
    AscendC::GmFree(gradG);
    AscendC::GmFree(lrG);
    AscendC::GmFree(l1G);
    AscendC::GmFree(l2G);
    AscendC::GmFree(lrPowerG);
    AscendC::GmFree(varOutG);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
