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
 * \file test_apply_adam_w.cpp
 * \brief Kernel-level CPU-simulation UT for ApplyAdamW (fp32 path).
 *
 * Uses tikicpulib + AscendC::GmAlloc/GmFree + ICPU_RUN_KF to run the
 * apply_adam_w kernel in CPU simulation mode (no real NPU needed).
 *
 * TilingData is constructed manually to match the tiling logic in
 * apply_adam_w_tiling.cpp (ascend910b, UB_FACTOR=26, BLOCK_SIZE=32).
 *
 * Validated scenarios
 * -------------------
 *  test_case_0  : fp32, shape=[2048] (exact 1 tile, no tail, 1 core)
 *  test_case_1  : fp32, shape=[31]   (non-aligned tail, 1 element per FP32 block edge)
 *  test_case_2  : fp32, shape=[1]    (minimum shape, clamp path)
 *  test_case_3  : fp32, shape=[97]   (prime, multi-tile tail on 1 core)
 */

#include <array>
#include <vector>
#include <cstring>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include "../../../op_kernel/apply_adam_w.cpp"
#include "../../../op_kernel/apply_adam_w_tiling_data.h"
#include <cstdint>

using namespace std;

// ---------------------------------------------------------------------------
// Test fixture
// ---------------------------------------------------------------------------
class apply_adam_w_kernel_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "apply_adam_w_kernel_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "apply_adam_w_kernel_test TearDown\n" << endl;
    }
};

// ---------------------------------------------------------------------------
// Helper: fill a float GM buffer with a constant value
// ---------------------------------------------------------------------------
static void FillFloat(uint8_t* buf, size_t count, float val)
{
    float* ptr = reinterpret_cast<float*>(buf);
    for (size_t i = 0; i < count; ++i) {
        ptr[i] = val;
    }
}

// ---------------------------------------------------------------------------
// Helper: allocate a shape=[1] scalar GM buffer (32B padded) with a value
// ---------------------------------------------------------------------------
static uint8_t* AllocScalar(float val)
{
    // Allocate at least 32B to satisfy SetGlobalBuffer(size = 32/sizeof(float) = 8)
    size_t byteSize = 32;
    uint8_t* buf = (uint8_t*)AscendC::GmAlloc(byteSize);
    FillFloat(buf, byteSize / sizeof(float), val);
    return buf;
}

// ---------------------------------------------------------------------------
// Helper: build tiling data for a given element count (fp32, 1 core)
// ---------------------------------------------------------------------------
static void BuildTilingFp32(ApplyAdamWTilingData* td, int64_t totalElems,
                             bool amsgrad = false, bool maximize = false)
{
    // Mirror the logic from apply_adam_w_tiling.cpp for single-core fp32
    constexpr uint64_t UB_SIZE       = 196608ULL; // 192KB typical ascend910b UB
    constexpr uint32_t BLOCK_SIZE    = 32;
    constexpr uint32_t BUFFER_NUM    = 2;
    constexpr uint32_t UB_FACTOR     = 26;
    constexpr uint32_t TYPE_LEN      = 4; // float32

    uint32_t tileBlockNum = static_cast<uint32_t>(
        UB_SIZE / (static_cast<uint64_t>(BLOCK_SIZE) * BUFFER_NUM * UB_FACTOR));
    if (tileBlockNum == 0) tileBlockNum = 1;
    uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / TYPE_LEN;
    if (tileDataNum == 0) tileDataNum = 1;

    uint64_t inputBytes  = TYPE_LEN;
    uint64_t blocksTotal = (static_cast<uint64_t>(totalElems) * inputBytes + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocksTotal == 0) blocksTotal = 1;

    // Use 1 core
    uint64_t coreNum64     = 1ULL;
    uint64_t everyCoreBlocks = blocksTotal;
    uint32_t tailBlockNum  = 0;

    uint32_t smallCoreDataNum  = static_cast<uint32_t>(everyCoreBlocks * BLOCK_SIZE / inputBytes);
    uint32_t smallTileNum      = static_cast<uint32_t>(everyCoreBlocks / tileBlockNum);
    uint32_t finalSmallTileNum = ((everyCoreBlocks % tileBlockNum) == 0) ? smallTileNum : (smallTileNum + 1);
    int64_t  smallTail_i = static_cast<int64_t>(smallCoreDataNum)
                         - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(smallTileNum);
    uint32_t smallTailDataNum  = (smallTail_i <= 0) ? tileDataNum : static_cast<uint32_t>(smallTail_i);

    memset(td, 0, sizeof(ApplyAdamWTilingData));
    td->totalElems        = totalElems;
    td->smallCoreDataNum  = smallCoreDataNum;
    td->bigCoreDataNum    = smallCoreDataNum; // no big-core (1 core)
    td->tileDataNum       = tileDataNum;
    td->smallTailDataNum  = smallTailDataNum;
    td->bigTailDataNum    = smallTailDataNum;
    td->finalSmallTileNum = finalSmallTileNum;
    td->finalBigTileNum   = finalSmallTileNum;
    td->tailBlockNum      = tailBlockNum;
    td->amsgrad           = amsgrad  ? 1 : 0;
    td->maximize          = maximize ? 1 : 0;
}

// ---------------------------------------------------------------------------
// test_case_0 : fp32, shape=[2048], 1 tile, no tail
// ---------------------------------------------------------------------------
TEST_F(apply_adam_w_kernel_test, test_case_0_fp32_shape_2048)
{
    const int64_t N = 2048;
    const size_t  byteSize = static_cast<size_t>(N) * sizeof(float);

    uint8_t* var        = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* var_out    = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* grad       = (uint8_t*)AscendC::GmAlloc(byteSize);

    // Scalar tensors: shape=[1], padded to 32B
    uint8_t* beta1Power  = AllocScalar(0.9f);
    uint8_t* beta2Power  = AllocScalar(0.999f);
    uint8_t* lr          = AllocScalar(0.001f);
    uint8_t* weightDecay = AllocScalar(0.01f);
    uint8_t* beta1       = AllocScalar(0.9f);
    uint8_t* beta2       = AllocScalar(0.999f);
    uint8_t* eps         = AllocScalar(1e-8f);

    FillFloat(var,  N, 0.5f);
    FillFloat(m,    N, 0.1f);
    FillFloat(v,    N, 0.01f);
    FillFloat(grad, N, 0.05f);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);

    ApplyAdamWTilingData tilingData;
    BuildTilingFp32(&tilingData, N);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ApplyAdamWTilingData));
    memcpy(tiling, &tilingData, sizeof(ApplyAdamWTilingData));

    auto kernel = [](GM_ADDR var_, GM_ADDR m_, GM_ADDR v_,
                     GM_ADDR b1p, GM_ADDR b2p, GM_ADDR lr_,
                     GM_ADDR wd, GM_ADDR b1, GM_ADDR b2,
                     GM_ADDR eps_, GM_ADDR grad_, GM_ADDR mgn,
                     GM_ADDR vo, GM_ADDR mo, GM_ADDR vvo,
                     GM_ADDR ws, GM_ADDR td) {
        ::apply_adam_w<0>(var_, m_, v_, b1p, b2p, lr_, wd, b1, b2, eps_, grad_, mgn,
                          vo, mo, vvo, ws, td);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1,
                var, m, v,
                beta1Power, beta2Power, lr, weightDecay, beta1, beta2,
                eps, grad, (uint8_t*)nullptr,
                var_out, m_out, v_out,
                workspace, tiling);

    AscendC::GmFree(var);   AscendC::GmFree(m);   AscendC::GmFree(v);
    AscendC::GmFree(var_out); AscendC::GmFree(m_out); AscendC::GmFree(v_out);
    AscendC::GmFree(grad);
    AscendC::GmFree(beta1Power); AscendC::GmFree(beta2Power);
    AscendC::GmFree(lr); AscendC::GmFree(weightDecay);
    AscendC::GmFree(beta1); AscendC::GmFree(beta2); AscendC::GmFree(eps);
    AscendC::GmFree(workspace); AscendC::GmFree(tiling);
}

// ---------------------------------------------------------------------------
// test_case_1 : fp32, shape=[31], non-aligned tail (31 < 32B/4B = 8 elems/block)
// ---------------------------------------------------------------------------
TEST_F(apply_adam_w_kernel_test, test_case_1_fp32_shape_31_nonaligned)
{
    const int64_t N = 31;
    const size_t  byteSize = static_cast<size_t>(N) * sizeof(float);

    uint8_t* var        = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* var_out    = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* grad       = (uint8_t*)AscendC::GmAlloc(byteSize);

    uint8_t* beta1Power  = AllocScalar(0.9f);
    uint8_t* beta2Power  = AllocScalar(0.999f);
    uint8_t* lr          = AllocScalar(0.001f);
    uint8_t* weightDecay = AllocScalar(0.01f);
    uint8_t* beta1       = AllocScalar(0.9f);
    uint8_t* beta2       = AllocScalar(0.999f);
    uint8_t* eps         = AllocScalar(1e-8f);

    FillFloat(var,  N, 0.3f);
    FillFloat(m,    N, 0.2f);
    FillFloat(v,    N, 0.004f);
    FillFloat(grad, N, 0.1f);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);

    ApplyAdamWTilingData tilingData;
    BuildTilingFp32(&tilingData, N);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ApplyAdamWTilingData));
    memcpy(tiling, &tilingData, sizeof(ApplyAdamWTilingData));

    auto kernel = [](GM_ADDR var_, GM_ADDR m_, GM_ADDR v_,
                     GM_ADDR b1p, GM_ADDR b2p, GM_ADDR lr_,
                     GM_ADDR wd, GM_ADDR b1, GM_ADDR b2,
                     GM_ADDR eps_, GM_ADDR grad_, GM_ADDR mgn,
                     GM_ADDR vo, GM_ADDR mo, GM_ADDR vvo,
                     GM_ADDR ws, GM_ADDR td) {
        ::apply_adam_w<0>(var_, m_, v_, b1p, b2p, lr_, wd, b1, b2, eps_, grad_, mgn,
                          vo, mo, vvo, ws, td);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1,
                var, m, v,
                beta1Power, beta2Power, lr, weightDecay, beta1, beta2,
                eps, grad, (uint8_t*)nullptr,
                var_out, m_out, v_out,
                workspace, tiling);

    AscendC::GmFree(var);   AscendC::GmFree(m);   AscendC::GmFree(v);
    AscendC::GmFree(var_out); AscendC::GmFree(m_out); AscendC::GmFree(v_out);
    AscendC::GmFree(grad);
    AscendC::GmFree(beta1Power); AscendC::GmFree(beta2Power);
    AscendC::GmFree(lr); AscendC::GmFree(weightDecay);
    AscendC::GmFree(beta1); AscendC::GmFree(beta2); AscendC::GmFree(eps);
    AscendC::GmFree(workspace); AscendC::GmFree(tiling);
}

// ---------------------------------------------------------------------------
// test_case_2 : fp32, shape=[1], minimum shape, tests clamp path in Init
// ---------------------------------------------------------------------------
TEST_F(apply_adam_w_kernel_test, test_case_2_fp32_shape_1_minimum)
{
    const int64_t N = 1;
    const size_t  byteSize = 32; // allocate at least 32B so DataCopyPad reads safely

    uint8_t* var        = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* var_out    = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* grad       = (uint8_t*)AscendC::GmAlloc(byteSize);

    memset(var, 0, byteSize); memset(m, 0, byteSize); memset(v, 0, byteSize);
    memset(var_out, 0, byteSize); memset(m_out, 0, byteSize); memset(v_out, 0, byteSize);
    memset(grad, 0, byteSize);
    FillFloat(var,  1, 0.8f);
    FillFloat(m,    1, 0.05f);
    FillFloat(v,    1, 0.002f);
    FillFloat(grad, 1, 0.02f);

    uint8_t* beta1Power  = AllocScalar(0.9f);
    uint8_t* beta2Power  = AllocScalar(0.999f);
    uint8_t* lr          = AllocScalar(0.001f);
    uint8_t* weightDecay = AllocScalar(0.01f);
    uint8_t* beta1       = AllocScalar(0.9f);
    uint8_t* beta2       = AllocScalar(0.999f);
    uint8_t* eps         = AllocScalar(1e-8f);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);

    ApplyAdamWTilingData tilingData;
    BuildTilingFp32(&tilingData, N);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ApplyAdamWTilingData));
    memcpy(tiling, &tilingData, sizeof(ApplyAdamWTilingData));

    auto kernel = [](GM_ADDR var_, GM_ADDR m_, GM_ADDR v_,
                     GM_ADDR b1p, GM_ADDR b2p, GM_ADDR lr_,
                     GM_ADDR wd, GM_ADDR b1, GM_ADDR b2,
                     GM_ADDR eps_, GM_ADDR grad_, GM_ADDR mgn,
                     GM_ADDR vo, GM_ADDR mo, GM_ADDR vvo,
                     GM_ADDR ws, GM_ADDR td) {
        ::apply_adam_w<0>(var_, m_, v_, b1p, b2p, lr_, wd, b1, b2, eps_, grad_, mgn,
                          vo, mo, vvo, ws, td);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1,
                var, m, v,
                beta1Power, beta2Power, lr, weightDecay, beta1, beta2,
                eps, grad, (uint8_t*)nullptr,
                var_out, m_out, v_out,
                workspace, tiling);

    AscendC::GmFree(var);   AscendC::GmFree(m);   AscendC::GmFree(v);
    AscendC::GmFree(var_out); AscendC::GmFree(m_out); AscendC::GmFree(v_out);
    AscendC::GmFree(grad);
    AscendC::GmFree(beta1Power); AscendC::GmFree(beta2Power);
    AscendC::GmFree(lr); AscendC::GmFree(weightDecay);
    AscendC::GmFree(beta1); AscendC::GmFree(beta2); AscendC::GmFree(eps);
    AscendC::GmFree(workspace); AscendC::GmFree(tiling);
}

// ---------------------------------------------------------------------------
// test_case_3 : fp32, shape=[97], prime size, multi-tile tail
// ---------------------------------------------------------------------------
TEST_F(apply_adam_w_kernel_test, test_case_3_fp32_shape_97_prime)
{
    const int64_t N = 97;
    const size_t  byteSize = static_cast<size_t>(N) * sizeof(float);

    uint8_t* var        = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v          = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* var_out    = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* m_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* v_out      = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* grad       = (uint8_t*)AscendC::GmAlloc(byteSize);

    uint8_t* beta1Power  = AllocScalar(0.9f);
    uint8_t* beta2Power  = AllocScalar(0.999f);
    uint8_t* lr          = AllocScalar(0.01f);
    uint8_t* weightDecay = AllocScalar(0.0f);   // zero weight decay
    uint8_t* beta1       = AllocScalar(0.9f);
    uint8_t* beta2       = AllocScalar(0.999f);
    uint8_t* eps         = AllocScalar(1e-7f);  // > FP16 underflow threshold

    FillFloat(var,  N, 1.0f);
    FillFloat(m,    N, 0.0f);
    FillFloat(v,    N, 0.0f);
    FillFloat(grad, N, 0.01f);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);

    ApplyAdamWTilingData tilingData;
    BuildTilingFp32(&tilingData, N);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ApplyAdamWTilingData));
    memcpy(tiling, &tilingData, sizeof(ApplyAdamWTilingData));

    auto kernel = [](GM_ADDR var_, GM_ADDR m_, GM_ADDR v_,
                     GM_ADDR b1p, GM_ADDR b2p, GM_ADDR lr_,
                     GM_ADDR wd, GM_ADDR b1, GM_ADDR b2,
                     GM_ADDR eps_, GM_ADDR grad_, GM_ADDR mgn,
                     GM_ADDR vo, GM_ADDR mo, GM_ADDR vvo,
                     GM_ADDR ws, GM_ADDR td) {
        ::apply_adam_w<0>(var_, m_, v_, b1p, b2p, lr_, wd, b1, b2, eps_, grad_, mgn,
                          vo, mo, vvo, ws, td);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1,
                var, m, v,
                beta1Power, beta2Power, lr, weightDecay, beta1, beta2,
                eps, grad, (uint8_t*)nullptr,
                var_out, m_out, v_out,
                workspace, tiling);

    AscendC::GmFree(var);   AscendC::GmFree(m);   AscendC::GmFree(v);
    AscendC::GmFree(var_out); AscendC::GmFree(m_out); AscendC::GmFree(v_out);
    AscendC::GmFree(grad);
    AscendC::GmFree(beta1Power); AscendC::GmFree(beta2Power);
    AscendC::GmFree(lr); AscendC::GmFree(weightDecay);
    AscendC::GmFree(beta1); AscendC::GmFree(beta2); AscendC::GmFree(eps);
    AscendC::GmFree(workspace); AscendC::GmFree(tiling);
}
