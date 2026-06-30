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
 * \file test_deep_norm.cpp
 * \brief DeepNorm arch35 (Ascend950) kernel UT.
 *
 * Built only for the arch35 compute unit (ascend950pr_9599 -> target_dir arch35); the framework
 * compiles op_kernel/arch35/deep_norm.cpp (with -DDTYPE_X=half) and we drive the extern "C" entry.
 * Smoke style (mirrors the arch22 kernel UT): no golden compare, exercises the kernel control flow
 * for tiling key 0, including the non-64-aligned D path (DataCopyPad rightPadding fix).
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../../op_kernel/arch35/deep_norm_tiling_data.h"

using namespace std;

extern "C" __global__ __aicore__ void deep_norm(
    GM_ADDR x, GM_ADDR gx, GM_ADDR beta, GM_ADDR gamma, GM_ADDR mean, GM_ADDR rstd, GM_ADDR y, GM_ADDR workspace,
    GM_ADDR tiling);

class deep_norm_arch35_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "deep_norm_arch35_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "deep_norm_arch35_test TearDown\n" << endl;
    }
};

namespace {
constexpr uint32_t VL_FP32 = 256 / sizeof(float);  // 64

static uint32_t CeilAlign(uint32_t v, uint32_t a)
{
    return (v + a - 1) / a * a;
}

static uint32_t LargestPow2NoGreater(uint32_t numCol)
{
    uint32_t powerSplit = VL_FP32;
    if (numCol > VL_FP32) {
        while (powerSplit < numCol) {
            powerSplit *= 2;
        }
        powerSplit /= 2;
    }
    return powerSplit;
}

// Runs the arch35 deep_norm kernel (key 0) once for fp16 inputs of shape (N, D).
static void RunDeepNormArch35Fp16(uint32_t N, uint32_t D)
{
    size_t halfByte = sizeof(uint16_t);
    size_t floatByte = sizeof(float);
    size_t inputByteSize = static_cast<size_t>(N) * D * halfByte;
    size_t gammaByteSize = static_cast<size_t>(D) * halfByte;
    size_t scalarByteSize = static_cast<size_t>(N) * floatByte;
    size_t tiling_data_size = sizeof(DeepNormTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* gx = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* beta = (uint8_t*)AscendC::GmAlloc(gammaByteSize);
    uint8_t* gamma = (uint8_t*)AscendC::GmAlloc(gammaByteSize);
    uint8_t* mean = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* rstd = (uint8_t*)AscendC::GmAlloc(scalarByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    uint32_t numColAlign = CeilAlign(D, VL_FP32);
    uint32_t blockDim = N;  // one row per core

    DeepNormTilingData* td = reinterpret_cast<DeepNormTilingData*>(tiling);
    td->numCore = N;
    td->numCol = D;
    td->numRow = N;
    td->rowPerCore = 1;
    td->numColAlign = numColAlign;
    td->powerSplit = LargestPow2NoGreater(D);
    td->eps = 1e-6f;
    td->alpha = 0.3f;
    td->avgFactor = 1.0f / static_cast<float>(D);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(deep_norm, blockDim, x, gx, beta, gamma, mean, rstd, y, workspace, (uint8_t*)(td));

    AscendC::GmFree(x);
    AscendC::GmFree(gx);
    AscendC::GmFree(beta);
    AscendC::GmFree(gamma);
    AscendC::GmFree(mean);
    AscendC::GmFree(rstd);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

// Non-64-aligned D: exercises the DataCopyPad block-aligned rightPadding path.
TEST_F(deep_norm_arch35_test, test_case_fp16_unaligned_d)
{
    RunDeepNormArch35Fp16(2, 1000);
}

// 64-aligned D for contrast.
TEST_F(deep_norm_arch35_test, test_case_fp16_aligned_d)
{
    RunDeepNormArch35Fp16(4, 512);
}
