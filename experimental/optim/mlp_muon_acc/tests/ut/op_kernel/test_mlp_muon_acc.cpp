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
 * \file test_mlp_muon_acc.cpp
 * \brief MlpMuonAcc kernel UT（x86 CPU 仿真）
 */
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <iostream>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "mlp_muon_acc_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_muon_acc(GM_ADDR param, GM_ADDR update, GM_ADDR exp_update_diff,
                                                   GM_ADDR param_out, GM_ADDR workspace, GM_ADDR tiling);

namespace {
// IEEE 754 float -> bf16 位模式（round to nearest even）
uint16_t F32ToBf16Bits(float value)
{
    uint32_t u = 0;
    memcpy(&u, &value, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    return static_cast<uint16_t>(u >> 16);
}

float Bf16BitsToF32(uint16_t bits)
{
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// 将 fp32 值按 bf16 量化后再还原为 fp32
float ToBf16(float value) { return Bf16BitsToF32(F32ToBf16Bits(value)); }

// 结构化测试参数：标量统一取 2 的幂、数据取小整数，保证全部中间结果为 dyadic 精确可表示，
// 从而 golden 与 kernel 逐位一致、与 Cast 舍入模式无关。
struct MlpMuonAccTestParams {
    uint32_t totalElements = 0;
    uint32_t coreNum = 1;
    uint32_t tilingKey = 0;
    float betaAccel = 0.5f;
    float alphaAccel = 0.5f;
    float adjustedLr = 0.25f;
    float wdFactor = 0.5f;
    float adaptiveScale = 1.0f;
    bool paramBf16 = false;
    bool stateBf16 = false;
    bool lite = false;
    std::vector<float> param;
    std::vector<float> update;
    std::vector<float> state;
};

struct MlpMuonAccGolden {
    std::vector<float> paramOut;
    std::vector<float> stateOut;
};

// 逐元素 golden：严格复刻 kernel 的运算顺序与 bf16 量化点
MlpMuonAccGolden ComputeGolden(const MlpMuonAccTestParams& p)
{
    const uint32_t n = p.totalElements;
    MlpMuonAccGolden golden;
    golden.paramOut.resize(n);
    golden.stateOut.resize(n);

    const float oneMinus = p.lite ? ToBf16(1.0f - p.betaAccel) : (1.0f - p.betaAccel);
    const float lrScale = p.adjustedLr * p.adaptiveScale;

    for (uint32_t i = 0; i < n; ++i) {
        float theta = p.paramBf16 ? ToBf16(p.param[i]) : p.param[i];
        float u = p.paramBf16 ? ToBf16(p.update[i]) : p.update[i];
        float s = p.stateBf16 ? ToBf16(p.state[i]) : p.state[i];

        if (!p.lite) {
            float a = s + oneMinus * u;
            float modified = u + p.alphaAccel * a;
            golden.paramOut[i] = p.wdFactor * theta - p.adjustedLr * modified;
            golden.stateOut[i] = p.betaAccel * a - oneMinus * u;
        } else {
            float ub = ToBf16(u);
            float tmp = ToBf16(oneMinus * ub);
            float a = ToBf16(s + tmp);
            float modified = u + p.alphaAccel * a;
            float thetaOut = p.wdFactor * theta - lrScale * modified;
            float sa = ToBf16(p.betaAccel * a);
            float ub2 = ToBf16(oneMinus * ub);
            golden.paramOut[i] = p.paramBf16 ? ToBf16(thetaOut) : thetaOut;
            golden.stateOut[i] = p.stateBf16 ? ToBf16(sa - ub2) : (sa - ub2);
        }
    }
    return golden;
}

uint32_t CeilDivU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
} // namespace

class mlp_muon_acc_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_muon_acc_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_muon_acc_test TearDown\n" << endl; }

    static void RunTest(const MlpMuonAccTestParams& p)
    {
        const uint32_t n = p.totalElements;
        const uint32_t coreNum = p.coreNum;
        const size_t paramElemBytes = p.paramBf16 ? sizeof(uint16_t) : sizeof(float);
        const size_t stateElemBytes = p.stateBf16 ? sizeof(uint16_t) : sizeof(float);

        const size_t paramBytes = static_cast<size_t>(n) * paramElemBytes + 64;
        const size_t updateBytes = static_cast<size_t>(n) * paramElemBytes + 64;
        const size_t stateBytes = static_cast<size_t>(n) * stateElemBytes + 64;
        const size_t outBytes = static_cast<size_t>(n) * paramElemBytes + 64;
        const size_t workspaceBytes = 1024 * 1024;

        uint8_t* paramGM = (uint8_t*)AscendC::GmAlloc(paramBytes);
        uint8_t* updateGM = (uint8_t*)AscendC::GmAlloc(updateBytes);
        uint8_t* stateGM = (uint8_t*)AscendC::GmAlloc(stateBytes);
        uint8_t* outGM = (uint8_t*)AscendC::GmAlloc(outBytes);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceBytes);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MlpMuonAccTilingData));

        ASSERT_NE(paramGM, nullptr);
        ASSERT_NE(updateGM, nullptr);
        ASSERT_NE(stateGM, nullptr);
        ASSERT_NE(outGM, nullptr);
        ASSERT_NE(workspace, nullptr);
        ASSERT_NE(tiling, nullptr);

        memset(paramGM, 0, paramBytes);
        memset(updateGM, 0, updateBytes);
        memset(stateGM, 0, stateBytes);
        memset(outGM, 0, outBytes);
        memset(workspace, 0, workspaceBytes);
        memset(tiling, 0, sizeof(MlpMuonAccTilingData));

        // 构造输入
        for (uint32_t i = 0; i < n; ++i) {
            if (p.paramBf16) {
                reinterpret_cast<uint16_t*>(paramGM)[i] = F32ToBf16Bits(p.param[i]);
                reinterpret_cast<uint16_t*>(updateGM)[i] = F32ToBf16Bits(p.update[i]);
            } else {
                reinterpret_cast<float*>(paramGM)[i] = p.param[i];
                reinterpret_cast<float*>(updateGM)[i] = p.update[i];
            }
            if (p.stateBf16) {
                reinterpret_cast<uint16_t*>(stateGM)[i] = F32ToBf16Bits(p.state[i]);
            } else {
                reinterpret_cast<float*>(stateGM)[i] = p.state[i];
            }
        }

        // 配置 tiling（与 host tiling 字段一致）
        MlpMuonAccTilingData* tilingData = reinterpret_cast<MlpMuonAccTilingData*>(tiling);
        tilingData->totalElements = n;
        tilingData->vecCoreNum = coreNum;
        tilingData->betaAccel = p.betaAccel;
        tilingData->alphaAccel = p.alphaAccel;
        tilingData->adjustedLr = p.adjustedLr;
        tilingData->wdFactor = p.wdFactor;
        tilingData->adaptiveScale = p.adaptiveScale;
        tilingData->oneMinusBetaAccelBf16 = ToBf16(1.0f - p.betaAccel);
        tilingData->useLiteOptimizer = p.lite ? 1 : 0;

        ICPU_SET_TILING_KEY(p.tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_muon_acc, coreNum, paramGM, updateGM, stateGM, outGM, workspace, tiling);

        // 对比 golden。注意：源 kernel 将 param 结果原地写回 param 输入缓冲（paramOut 入参未被使用），
        // 因此 param 输出从 paramGM 读取，state 输出从 stateGM 读取。
        MlpMuonAccGolden golden = ComputeGolden(p);
        for (uint32_t i = 0; i < n; ++i) {
            if (p.paramBf16) {
                uint16_t actualBits = reinterpret_cast<uint16_t*>(paramGM)[i];
                uint16_t goldenBits = F32ToBf16Bits(golden.paramOut[i]);
                EXPECT_EQ(actualBits, goldenBits) << "param index: " << i;
            } else {
                float actual = reinterpret_cast<float*>(paramGM)[i];
                EXPECT_NEAR(actual, golden.paramOut[i], 1e-6f) << "param index: " << i;
            }
            if (p.stateBf16) {
                uint16_t actualBits = reinterpret_cast<uint16_t*>(stateGM)[i];
                uint16_t goldenBits = F32ToBf16Bits(golden.stateOut[i]);
                EXPECT_EQ(actualBits, goldenBits) << "exp_update_diff index: " << i;
            } else {
                float actual = reinterpret_cast<float*>(stateGM)[i];
                EXPECT_NEAR(actual, golden.stateOut[i], 1e-6f) << "exp_update_diff index: " << i;
            }
        }

        AscendC::GmFree(outGM);
        AscendC::GmFree(workspace);
        AscendC::GmFree(stateGM);
        AscendC::GmFree(updateGM);
        AscendC::GmFree(paramGM);
        AscendC::GmFree(tiling);
    }

    static MlpMuonAccTestParams MakeParams(uint32_t n, uint32_t coreNum, uint32_t tilingKey)
    {
        MlpMuonAccTestParams p;
        p.totalElements = n;
        p.coreNum = coreNum;
        p.tilingKey = tilingKey;
        p.lite = (tilingKey == 1 || tilingKey == 3);
        p.paramBf16 = (tilingKey == 2 || tilingKey == 3);
        p.stateBf16 = p.lite;
        // 小整数输入，配合 2 的幂标量确保逐位精确
        p.param.resize(n);
        p.update.resize(n);
        p.state.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            p.param[i] = static_cast<float>(static_cast<int32_t>(i % 7) - 3);
            p.update[i] = static_cast<float>(static_cast<int32_t>((i * 3) % 9) - 4);
            p.state[i] = static_cast<float>(static_cast<int32_t>((i * 5) % 11) - 5);
        }
        return p;
    }
};

// tilingKey 0: Standard fp32，多核
TEST_F(mlp_muon_acc_test, mlp_muon_acc_standard_fp32_multi_core) { RunTest(MakeParams(32, 2, 0)); }

// tilingKey 2: Standard bf16（param/update/out），多核，state fp32
TEST_F(mlp_muon_acc_test, mlp_muon_acc_standard_bf16_multi_core) { RunTest(MakeParams(32, 2, 2)); }

// tilingKey 1: Lite fp32-param，多核，state bf16
TEST_F(mlp_muon_acc_test, mlp_muon_acc_lite_fp32_multi_core)
{
    auto p = MakeParams(32, 2, 1);
    p.alphaAccel = 0.25f;
    p.adjustedLr = 0.5f;
    p.wdFactor = 0.25f;
    RunTest(p);
}

// tilingKey 3: Lite bf16-param，多核，state bf16
TEST_F(mlp_muon_acc_test, mlp_muon_acc_lite_bf16_multi_core)
{
    auto p = MakeParams(32, 2, 3);
    p.alphaAccel = 0.25f;
    p.adjustedLr = 0.5f;
    p.wdFactor = 0.25f;
    RunTest(p);
}

// tilingKey 0: Standard fp32，单核，多 tile（N > TILE），覆盖 ping-pong 流水
TEST_F(mlp_muon_acc_test, mlp_muon_acc_standard_fp32_multi_tile) { RunTest(MakeParams(12000, 1, 0)); }

// tilingKey 0: Standard fp32，单核，尾部非 32B 对齐（覆盖补 0 路径）
TEST_F(mlp_muon_acc_test, mlp_muon_acc_standard_fp32_unaligned_single_core) { RunTest(MakeParams(20, 1, 0)); }

// tilingKey 0: Standard fp32，多核，元素数非整除（覆盖核间切分/tail）
TEST_F(mlp_muon_acc_test, mlp_muon_acc_standard_fp32_tail_core) { RunTest(MakeParams(48, 5, 0)); }
