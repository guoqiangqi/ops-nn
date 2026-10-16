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
 * \file test_mlp_matmul_base.cpp
 * \brief MlpMatmulBase kernel UT（x86 CPU 仿真，y = a @ b）
 *
 * 生产入口为 Cube/AIC kernel；CMake 侧禁用被拷贝生产入口编译（MULTI_KERNEL_TARGET 不编译生产入口），
 * 本 UT 从 kernel 头文件实例化单核 AIC 入口，串行执行同一套 MatmulBaseProcess/MatmulBaseCompute 逻辑。
 */
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif

#include "../../../../op_kernel/matmul_base.h"

using namespace AscendC;
using namespace matmul;

constexpr MatmulConfig CUST_MDL = GetMDLConfig(false, false, 0, false, false, false, true);

#define UT_EXEC_MATMUL_BASE                                                                                         \
    using xType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, trans_a>;                         \
    using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, trans_b>;                    \
    using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, y_type>;                                       \
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type>;                               \
    using matmulType = matmul::MatmulImpl<xType, weightType, yType, biasType, CUST_MDL>;                            \
    matmulType mm;                                                                                                  \
    mm.SetSubBlockIdx(0);                                                                                           \
    PRELOAD(4);                                                                                                     \
    mm.Init(mmTiling, &tPipe);                                                                                      \
    MATMUL_BASE::MatmulBaseCompute<decltype(mm), tensor_type, y_type, trans_a, trans_b> computeOp(mm, tiling_data); \
    computeOp.Init(a, b, y);                                                                                        \
    MATMUL_BASE::MatmulBaseProcess<decltype(computeOp)> op(computeOp, tiling_data);                                 \
    op.Init();                                                                                                      \
    op.Process();

extern "C" __global__ __aicore__ void mlp_matmul_base_test_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
                                                                  GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (g_coreType == AIV) {
        return;
    }
    MatmulBaseTilingData tiling_data;
    memcpy(&tiling_data, tiling, sizeof(MatmulBaseTilingData));
    TPipe tPipe;
    AscendCUtils::SetOverflow(1);
    const TCubeTiling* __restrict mmTiling = &(tiling_data.mmTilingData);

    if (TILING_KEY_IS(8)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = float;
        using y_type = float;
        UT_EXEC_MATMUL_BASE
    } else if (TILING_KEY_IS(4)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using y_type = bfloat16_t;
        UT_EXEC_MATMUL_BASE
    } else if (TILING_KEY_IS(12)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using y_type = float;
        UT_EXEC_MATMUL_BASE
    } else if (TILING_KEY_IS(16)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using y_type = float;
        UT_EXEC_MATMUL_BASE
    } else if (TILING_KEY_IS(17)) {
        constexpr bool trans_a = false;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using y_type = float;
        UT_EXEC_MATMUL_BASE
    } else if (TILING_KEY_IS(18)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = false;
        using tensor_type = half;
        using y_type = float;
        UT_EXEC_MATMUL_BASE
    } else if (TILING_KEY_IS(19)) {
        constexpr bool trans_a = true;
        constexpr bool trans_b = true;
        using tensor_type = half;
        using y_type = float;
        UT_EXEC_MATMUL_BASE
    }
}

#undef UT_EXEC_MATMUL_BASE

namespace {

constexpr size_t SYS_WORKSPACE = 16UL * 1024UL * 1024UL;

float ToFloat(uint16_t bits)
{
    uint32_t out = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    memcpy(&value, &out, sizeof(value));
    return value;
}

uint16_t ToFp16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFF;
    if (exp <= 0) {
        return sign;
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00);
    }
    uint16_t half = static_cast<uint16_t>(sign | (exp << 10) | (mantissa >> 13));
    uint32_t roundBits = mantissa & 0x1FFF;
    if (roundBits > 0x1000 || (roundBits == 0x1000 && (half & 1) != 0)) {
        half++;
    }
    return half;
}

uint16_t ToBf16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

void FillCubeTiling(TCubeTiling& tiling, uint32_t m, uint32_t n, uint32_t k)
{
    auto alignUp16 = [](uint32_t value) { return (value + 15U) / 16U * 16U; };
    memset(&tiling, 0, sizeof(TCubeTiling));
    tiling.usedCoreNum = 1;
    tiling.M = static_cast<int32_t>(m);
    tiling.N = static_cast<int32_t>(n);
    tiling.Ka = static_cast<int32_t>(k);
    tiling.Kb = static_cast<int32_t>(k);
    tiling.singleCoreM = static_cast<int32_t>(m);
    tiling.singleCoreN = static_cast<int32_t>(n);
    tiling.singleCoreK = static_cast<int32_t>(k);
    tiling.baseM = static_cast<int32_t>(alignUp16(m));
    tiling.baseN = static_cast<int32_t>(alignUp16(n));
    tiling.baseK = static_cast<int32_t>(alignUp16(k));
    tiling.depthA1 = 1;
    tiling.depthB1 = 1;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 0;
    tiling.iterateOrder = 0;
    tiling.shareMode = 0;
    tiling.shareL1Size = 131072;
    tiling.shareL0CSize = 65536;
    tiling.shareUbSize = 0;
    tiling.batchM = 1;
    tiling.batchN = 1;
    tiling.singleBatchM = 1;
    tiling.singleBatchN = 1;
    tiling.dbL0A = 2;
    tiling.dbL0B = 2;
    tiling.dbL0C = 1;
    tiling.BatchNum = 0;
}

struct BaseParam {
    uint64_t tilingKey;
    bool transA;
    bool transB;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t aSize; // bytes per element
    uint32_t ySize; // bytes per element
};

template <typename A_T, typename Y_T>
void RunCase(const BaseParam& param)
{
    const uint32_t m = param.m;
    const uint32_t n = param.n;
    const uint32_t k = param.k;
    const size_t aElems = static_cast<size_t>(m) * k;
    const size_t bElems = static_cast<size_t>(k) * n;
    const size_t yElems = static_cast<size_t>(m) * n;
    const size_t aBytes = aElems * sizeof(A_T);
    const size_t bBytes = bElems * sizeof(A_T);
    const size_t yBytes = yElems * sizeof(Y_T);

    uint8_t* aGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(aBytes));
    uint8_t* bGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bBytes));
    uint8_t* yGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* workspaceGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(SYS_WORKSPACE));
    uint8_t* tilingGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(MatmulBaseTilingData)));

    std::vector<float> aFloat(aElems);
    std::vector<float> bFloat(bElems);
    for (size_t i = 0; i < aElems; ++i) {
        aFloat[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11) - 5);
    }
    for (size_t i = 0; i < bElems; ++i) {
        bFloat[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
    }

    const bool aIsBf16 = (sizeof(A_T) == 2U) && (param.tilingKey == 4 || param.tilingKey == 12);
    for (size_t i = 0; i < aElems; ++i) {
        if (sizeof(A_T) == 2U) {
            uint16_t bits = aIsBf16 ? ToBf16Bits(aFloat[i]) : ToFp16Bits(aFloat[i]);
            memcpy(aGm + i * 2U, &bits, 2U);
        } else {
            memcpy(aGm + i * 4U, &aFloat[i], 4U);
        }
    }
    for (size_t i = 0; i < bElems; ++i) {
        if (sizeof(A_T) == 2U) {
            uint16_t bits = aIsBf16 ? ToBf16Bits(bFloat[i]) : ToFp16Bits(bFloat[i]);
            memcpy(bGm + i * 2U, &bits, 2U);
        } else {
            memcpy(bGm + i * 4U, &bFloat[i], 4U);
        }
    }
    memset(yGm, 0, yBytes);

    MatmulBaseTilingData tiling;
    memset(&tiling, 0, sizeof(tiling));
    tiling.matmulBaseBaseParams.M = m;
    tiling.matmulBaseBaseParams.N = n;
    tiling.matmulBaseBaseParams.K = k;
    tiling.matmulBaseBaseParams.usedCoreNum = 1;
    tiling.matmulBaseBaseParams.transA = param.transA ? 1U : 0U;
    tiling.matmulBaseBaseParams.transB = param.transB ? 1U : 0U;
    tiling.matmulBaseBaseParams.singleM = m;
    tiling.matmulBaseBaseParams.singleN = n;
    FillCubeTiling(tiling.mmTilingData, m, n, k);
    memcpy(tilingGm, &tiling, sizeof(tiling));

    ICPU_SET_TILING_KEY(param.tilingKey);
    ICPU_RUN_KF(mlp_matmul_base_test_kernel, 1, aGm, bGm, yGm, workspaceGm, tilingGm);

    // golden: y = a @ b (float 精度)
    const float atol = sizeof(A_T) == 2U ? (aIsBf16 ? 4.0e-2f : 1.0e-2f) : 1.0e-3f;
    const float rtol = atol;
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (uint32_t kk = 0; kk < k; ++kk) {
                float lhs = param.transA ? aFloat[static_cast<size_t>(kk) * m + i] :
                                           aFloat[static_cast<size_t>(i) * k + kk];
                float rhs = param.transB ? bFloat[static_cast<size_t>(j) * k + kk] :
                                           bFloat[static_cast<size_t>(kk) * n + j];
                acc += lhs * rhs;
            }
            size_t idx = static_cast<size_t>(i) * n + j;
            float got = 0.0f;
            if (sizeof(Y_T) == 2U) {
                uint16_t bits = 0;
                memcpy(&bits, yGm + idx * 2U, 2U);
                got = ToFloat(bits);
            } else {
                memcpy(&got, yGm + idx * 4U, 4U);
            }
            float tol = atol + rtol * std::fabs(acc);
            EXPECT_LE(std::fabs(got - acc), tol) << "index " << idx << " got " << got << " expect " << acc;
        }
    }

    AscendC::GmFree(aGm);
    AscendC::GmFree(bGm);
    AscendC::GmFree(yGm);
    AscendC::GmFree(workspaceGm);
    AscendC::GmFree(tilingGm);
}

class MlpMatmulBaseKernelTest : public testing::Test {};

TEST_F(MlpMatmulBaseKernelTest, Fp32NN) { RunCase<float, float>({8, false, false, 16, 64, 32, 4, 4}); }
TEST_F(MlpMatmulBaseKernelTest, Bf16NN) { RunCase<bfloat16_t, bfloat16_t>({4, false, false, 16, 64, 32, 2, 2}); }
TEST_F(MlpMatmulBaseKernelTest, Bf16ToFp32) { RunCase<bfloat16_t, float>({12, false, false, 16, 64, 32, 2, 4}); }
TEST_F(MlpMatmulBaseKernelTest, Fp16NNToFp32) { RunCase<half, float>({16, false, false, 16, 64, 32, 2, 4}); }
TEST_F(MlpMatmulBaseKernelTest, Fp16NTToFp32) { RunCase<half, float>({17, false, true, 16, 64, 32, 2, 4}); }
TEST_F(MlpMatmulBaseKernelTest, Fp16TNToFp32) { RunCase<half, float>({18, true, false, 16, 64, 32, 2, 4}); }
TEST_F(MlpMatmulBaseKernelTest, Fp16TTToFp32) { RunCase<half, float>({19, true, true, 16, 64, 32, 2, 4}); }

} // namespace
