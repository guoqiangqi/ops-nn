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
 * \file test_mlp_symmetric_matmul.cpp
 * \brief MlpSymmetricMatmul kernel UT（x86 CPU 仿真）
 *
 * 生产入口为本仓 Cube/MIX kernel；CPU 仿真的 TmSim 无法在同一进程内建模 AIC 与 AIV 的
 * 跨核依赖，因此本 UT 提供一个从 kernel 头文件实例化的测试入口，单核串行执行同一套
 * SymmetricMatmulProcess/SymmetricMatmulCompute 逻辑。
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
#include "data_utils.h"
#include "mlp_symmetric_matmul_tiling_def.h"
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/mlp_batch_symmetric_matmul.h"
#include "../../../op_kernel/mlp_symmetric_matmul.h"

using namespace AscendC;
using namespace matmul;

#define UT_EXEC_SYMMETRIC_MATMUL(NS)                                                                          \
    using xType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, false>;                     \
    using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type, trans_b>;              \
    using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, c_type>;                                 \
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, tensor_type>;                         \
    using matmulType = matmul::Matmul<xType, weightType, yType, biasType, CFG_MDL>;                           \
    matmulType mm;                                                                                            \
    REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), mm, mmTiling);                                            \
    NS::SymmetricMatmulCompute<decltype(mm), tensor_type, c_type, trans_b> computeOp(mm, tPipe, tiling_data); \
    computeOp.Init(a, y, user);                                                                               \
    NS::SymmetricMatmulProcess<decltype(computeOp)> op(computeOp, tiling_data);                               \
    op.Init();                                                                                                \
    op.Process();

extern "C" __global__ __aicore__ void mlp_symmetric_matmul_test_kernel(GM_ADDR a, GM_ADDR y, GM_ADDR workspace,
                                                                       GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);

    TPipe tPipe;
    AscendCUtils::SetOverflow(1);

    const TCubeTiling* __restrict mmTiling = &(tiling_data.mmTilingData);

    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);

    if (TILING_KEY_IS(0)) {
        constexpr bool trans_b = false;
        using tensor_type = half;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_symmetric_matmul)
    } else if (TILING_KEY_IS(1)) {
        constexpr bool trans_b = true;
        using tensor_type = half;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_symmetric_matmul)
    } else if (TILING_KEY_IS(2)) {
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_symmetric_matmul)
    } else if (TILING_KEY_IS(3)) {
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_symmetric_matmul)
    } else if (TILING_KEY_IS(4)) {
        constexpr bool trans_b = false;
        using tensor_type = float;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_symmetric_matmul)
    } else if (TILING_KEY_IS(5)) {
        constexpr bool trans_b = true;
        using tensor_type = float;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_symmetric_matmul)
    } else if (TILING_KEY_IS(6)) {
        constexpr bool trans_b = false;
        using tensor_type = half;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_batch_symmetric_matmul)
    } else if (TILING_KEY_IS(7)) {
        constexpr bool trans_b = true;
        using tensor_type = half;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_batch_symmetric_matmul)
    } else if (TILING_KEY_IS(8)) {
        constexpr bool trans_b = false;
        using tensor_type = bfloat16_t;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_batch_symmetric_matmul)
    } else if (TILING_KEY_IS(9)) {
        constexpr bool trans_b = true;
        using tensor_type = bfloat16_t;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_batch_symmetric_matmul)
    } else if (TILING_KEY_IS(10)) {
        constexpr bool trans_b = false;
        using tensor_type = float;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_batch_symmetric_matmul)
    } else if (TILING_KEY_IS(11)) {
        constexpr bool trans_b = true;
        using tensor_type = float;
        using c_type = float;
        UT_EXEC_SYMMETRIC_MATMUL(mlp_ops_batch_symmetric_matmul)
    }
}

#undef UT_EXEC_SYMMETRIC_MATMUL

namespace {

constexpr uint32_t SINGLE_TILE = 256;
constexpr uint32_t TRANS_M = 64;
constexpr uint32_t TRANS_N = 256;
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
    // round-to-nearest-even float -> fp16 bit pattern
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
    // round-to-nearest-even
    uint32_t lsb = (bits >> 16) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

struct TestParam {
    uint64_t tilingKey;
    bool isBf16;
    bool transB;
    bool batch;
    uint32_t batchSize;
    uint32_t m; // 2D: rows of a; batch: rows per batch
    uint32_t k;
};

void FillCubeTiling(TCubeTiling& tiling, uint32_t m, uint32_t n, uint32_t k, uint32_t elementSize)
{
    // 与生产 CalMMTiling 一致：baseK 由 L0B/2 计算，baseM 由 L0A/2 与 L0C 共同约束。
    constexpr uint32_t L0A_SIZE = 65536;
    constexpr uint32_t L0B_SIZE = 65536;
    constexpr uint32_t L0C_SIZE = 131072;
    constexpr uint32_t BASE_N = 256;
    auto alignUp16 = [](uint32_t value) { return (value + 15U) / 16U * 16U; };
    uint32_t baseK = alignUp16((L0B_SIZE / 2U) / (BASE_N * elementSize));
    uint32_t maxBaseM = (L0C_SIZE / (BASE_N * sizeof(float)) + 15U) / 16U * 16U;
    uint32_t baseM = alignUp16((L0A_SIZE / 2U) / (baseK * elementSize));
    if (baseM > maxBaseM) {
        baseM = maxBaseM;
    }
    memset(&tiling, 0, sizeof(TCubeTiling));
    tiling.usedCoreNum = 1;
    tiling.M = static_cast<int32_t>(m);
    tiling.N = static_cast<int32_t>(n);
    tiling.Ka = static_cast<int32_t>(k);
    tiling.Kb = static_cast<int32_t>(k);
    tiling.singleCoreM = static_cast<int32_t>(m);
    tiling.singleCoreN = static_cast<int32_t>(n);
    tiling.singleCoreK = static_cast<int32_t>(k);
    tiling.baseM = static_cast<int32_t>(baseM);
    tiling.baseN = BASE_N;
    tiling.baseK = static_cast<int32_t>(baseK);
    tiling.depthA1 = 2;
    tiling.depthB1 = 2;
    tiling.stepM = 1;
    tiling.stepN = 1;
    tiling.stepKa = 1;
    tiling.stepKb = 1;
    tiling.isBias = 0;
    tiling.transLength = 0;
    tiling.iterateOrder = 0;
    tiling.shareMode = 0;
    tiling.shareL1Size = 524288;
    tiling.shareL0CSize = 131072;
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

// 依据 tiling 规则计算有效 tile 数（方形 tile 上三角）
uint32_t CalcValidTileNum(uint32_t m, uint32_t batch)
{
    uint32_t mTileNum = (m + SINGLE_TILE - 1U) / SINGLE_TILE;
    uint32_t validTileNum = (1U + mTileNum) * mTileNum / 2U;
    return batch * validTileNum;
}

class MlpSymmetricMatmulKernelTest : public testing::Test {};

template <typename T>
void RunCase(const TestParam& param)
{
    const uint32_t m = param.m;
    const uint32_t k = param.k;
    const uint32_t batch = param.batch ? param.batchSize : 1U;
    const size_t aElems = static_cast<size_t>(batch) * m * k;
    const size_t yElems = static_cast<size_t>(batch) * m * m;
    const size_t aBytes = aElems * sizeof(T);
    const size_t yBytes = yElems * sizeof(T);
    const size_t workspaceBytes = SYS_WORKSPACE + static_cast<size_t>(SINGLE_TILE) * SINGLE_TILE * sizeof(float);

    uint8_t* aGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(aBytes));
    uint8_t* yGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    uint8_t* workspaceGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(workspaceBytes));
    uint8_t* tilingGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SymmetricMatmulTilingData)));

    std::vector<float> aFloat(aElems);
    for (size_t i = 0; i < aElems; ++i) {
        aFloat[i] = 0.01f * static_cast<float>(static_cast<int>(i * 7 % 13) - 6);
    }
    if (!param.transB) {
        // trans_b=false 时要求输入为方阵且对称，构造对称矩阵。
        for (uint32_t b = 0; b < batch; ++b) {
            for (uint32_t i = 0; i < m; ++i) {
                for (uint32_t j = i + 1; j < m; ++j) {
                    float value = aFloat[static_cast<size_t>(b) * m * m + static_cast<size_t>(i) * m + j];
                    aFloat[static_cast<size_t>(b) * m * m + static_cast<size_t>(j) * m + i] = value;
                }
            }
        }
    }

    std::vector<T> aHost(aElems);
    for (size_t i = 0; i < aElems; ++i) {
        if (sizeof(T) == 2U && param.isBf16) {
            uint16_t bits = ToBf16Bits(aFloat[i]);
            memcpy(&aHost[i], &bits, sizeof(uint16_t));
        } else if (sizeof(T) == 2U) {
            uint16_t bits = ToFp16Bits(aFloat[i]);
            memcpy(&aHost[i], &bits, sizeof(uint16_t));
        } else {
            aHost[i] = aFloat[i];
        }
    }
    memcpy(aGm, aHost.data(), aBytes);
    memset(yGm, 0, yBytes);

    SymmetricMatmulTilingData tiling;
    memset(&tiling, 0, sizeof(tiling));
    tiling.matmulBaseParams.B = batch;
    tiling.matmulBaseParams.M = m;
    tiling.matmulBaseParams.N = m;
    tiling.matmulBaseParams.K = k;
    tiling.matmulBaseParams.transB = param.transB ? 1U : 0U;
    tiling.matmulBaseParams.usedCoreNum = 1;
    tiling.matmulBaseParams.singleM = SINGLE_TILE;
    tiling.matmulBaseParams.singleN = SINGLE_TILE;
    tiling.matmulBaseParams.transMSize = TRANS_M;
    tiling.matmulBaseParams.transNSize = TRANS_N;
    tiling.matmulBaseParams.validTileNum = CalcValidTileNum(m, batch);
    FillCubeTiling(tiling.mmTilingData, m, m, k, static_cast<uint32_t>(sizeof(T)));
    // 由 GetConfusionTransposeTilingInfo(shape=[64,256], stackBufferSize=0, typeSize=4,
    // transposeTypeIn=TRANSPOSE_ND2ND_ONLY) 得到，与生产 tiling 一致。
    memset(&tiling.transTilingData, 0, sizeof(tiling.transTilingData));
    tiling.transTilingData.param0 = 8;
    tiling.transTilingData.param1 = TRANS_M;
    tiling.transTilingData.param2 = TRANS_N;
    tiling.transTilingData.param3 = sizeof(float);
    tiling.transTilingData.param4 = TRANS_M;
    tiling.transTilingData.param5 = 32;
    memcpy(tilingGm, &tiling, sizeof(tiling));

    ICPU_SET_TILING_KEY(param.tilingKey);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(mlp_symmetric_matmul_test_kernel, 1, aGm, yGm, workspaceGm, tilingGm);

    // golden：逐元素累加（float 精度）
    std::vector<float> yGolden(yElems, 0.0f);
    for (uint32_t b = 0; b < batch; ++b) {
        const size_t aBase = static_cast<size_t>(b) * m * k;
        const size_t yBase = static_cast<size_t>(b) * m * m;
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < m; ++j) {
                float acc = 0.0f;
                for (uint32_t kk = 0; kk < k; ++kk) {
                    float lhs = aFloat[aBase + static_cast<size_t>(i) * k + kk];
                    float rhs = param.transB ? aFloat[aBase + static_cast<size_t>(j) * k + kk] :
                                               aFloat[aBase + static_cast<size_t>(kk) * m + j];
                    acc += lhs * rhs;
                }
                yGolden[yBase + static_cast<size_t>(i) * m + j] = acc;
            }
        }
    }

    std::vector<T> yHost(yElems);
    memcpy(yHost.data(), yGm, yBytes);
    const float atol = param.isBf16 ? 4.0e-2f : (sizeof(T) == 2U ? 1.0e-2f : 1.0e-3f);
    const float rtol = atol;
    for (size_t i = 0; i < yElems; ++i) {
        float got = 0.0f;
        if (sizeof(T) == 2U && param.isBf16) {
            uint16_t bits = 0;
            memcpy(&bits, &yHost[i], sizeof(uint16_t));
            got = ToFloat(bits);
        } else if (sizeof(T) == 2U) {
            uint16_t bits = 0;
            memcpy(&bits, &yHost[i], sizeof(uint16_t));
            // fp16 -> float
            uint32_t sign = static_cast<uint32_t>(bits & 0x8000) << 16;
            uint32_t exp = (bits >> 10) & 0x1F;
            uint32_t man = bits & 0x3FF;
            uint32_t out = 0;
            if (exp == 0) {
                out = sign;
            } else if (exp == 31) {
                out = sign | 0x7F800000 | (man << 13);
            } else {
                out = sign | ((exp - 15 + 127) << 23) | (man << 13);
            }
            memcpy(&got, &out, sizeof(got));
        } else {
            got = yHost[i];
        }
        float expect = yGolden[i];
        float tol = atol + rtol * std::fabs(expect);
        EXPECT_LE(std::fabs(got - expect), tol) << "index: " << i << " got: " << got << " expect: " << expect;
    }

    AscendC::GmFree(aGm);
    AscendC::GmFree(yGm);
    AscendC::GmFree(workspaceGm);
    AscendC::GmFree(tilingGm);
}

TEST_F(MlpSymmetricMatmulKernelTest, Fp16TransB) { RunCase<half>({1, false, true, false, 1, 512, 256}); }

TEST_F(MlpSymmetricMatmulKernelTest, Bf16TransB) { RunCase<bfloat16_t>({3, true, true, false, 1, 512, 256}); }

TEST_F(MlpSymmetricMatmulKernelTest, Fp32TransB) { RunCase<float>({5, false, true, false, 1, 512, 256}); }

TEST_F(MlpSymmetricMatmulKernelTest, Fp16NoTransBSingleTile) { RunCase<half>({0, false, false, false, 1, 256, 256}); }

TEST_F(MlpSymmetricMatmulKernelTest, Fp16BatchTransB) { RunCase<half>({7, false, true, true, 2, 256, 256}); }

} // namespace
