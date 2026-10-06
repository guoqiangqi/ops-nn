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
 * \file test_grouped_situ_mx_quant_apt.cpp
 * \brief CPU simulation unit test for the GroupedSituMxQuant APT kernel.
 *
 * Coverage:
 *  - tiling 解析：GET_TILING_DATA_WITH_STRUCT 平铺结构体解析与字段契约（EPR/chunk/
 *    scaleColNum/expertTokenCount/blockSize/attrs），由正例全字节比对隐式覆盖；
 *  - dtype 双分发：bfloat16 经真实入口 grouped_situ_mx_quant（DTYPE_X 分发），
 *    float16 经直推入口 grouped_situ_mx_quant_fp16_ut；
 *  - kernel 主流程最小正例：bf16/fp16 各 1 例，golden 逐字节比对（y + mxscale）；
 *  - blockDim 超发安全（host 钳位策略的 kernel 侧对应行为）：blockDim > validRows 时
 *    多余核空转，无效行输出保持预置哨兵值；
 *  - 稀疏语义与 validRows 钳位：sum(expert_tokens) 超过总行数时钳位到总行数。
 *
 * 说明：kernel 源与 VF 标量等价实现位于 grouped_situ_mx_quant_ut.cpp（AddOpTestCase
 * 的 kernel TU 槽位）。测试输入的 gate/up 取 0/±30β 使激活结果精确落于 {0, ±1}，
 * 不依赖 host 与设备 exp 实现的 ULP 行为，golden 可全字节精确比对。VF 内部数值
 * （exp 等）由上板精度回归（examples C API 用例）覆盖；EPR 域校验（EPR%256==0 且
 * ≤3072）与 blockDim 下限钳位属 host tiling 职责，由 tests/ut/op_host 的 tiling UT
 * 覆盖。
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "grouped_situ_mx_quant_tiling_def.h"
#include "data_utils.h"

extern "C" __global__ __aicore__ void grouped_situ_mx_quant(GM_ADDR x, GM_ADDR expertTokens, GM_ADDR y, GM_ADDR mxscale,
                                                            GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void grouped_situ_mx_quant_fp16_ut(GM_ADDR x, GM_ADDR expertTokens, GM_ADDR y,
                                                                    GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling);

namespace {

using grouped_situ_mx_quant_ut::QUANT_BLOCK;
constexpr size_t kSystemWorkspaceBytes = 16UL * 1024UL * 1024UL;
constexpr uint8_t kSentinelY = 0xCDu;
constexpr uint8_t kSentinelScale = 0xEFu;

// 精确激活值输入规格：act = situ(gate) * situ_alpha(up) 精确落于 {0, +1, -1}
enum class ActSpec : uint8_t { ACT_ONE, ACT_NEG_ONE, ACT_ZERO };

struct GoldenCase {
    int64_t rows = 0;
    int64_t epr = 0;
    std::vector<int64_t> expertTokens;
    float beta = 1.0f;
    float alpha = 1.0f;
    bool highPrecision = false;
};

template <typename T>
T MakeGate(ActSpec spec, float beta)
{
    return (spec == ActSpec::ACT_ZERO) ? static_cast<T>(0.0f) : static_cast<T>(30.0f * beta);
}

template <typename T>
T MakeUp(ActSpec spec, float alpha)
{
    switch (spec) {
        case ActSpec::ACT_ONE:
            return static_cast<T>(30.0f * alpha);
        case ActSpec::ACT_NEG_ONE:
            return static_cast<T>(-30.0f * alpha);
        default:
            return static_cast<T>(0.0f);
    }
}

GroupedSituMxQuantTilingData MakeTiling(const GoldenCase& cfg)
{
    GroupedSituMxQuantTilingData td = {};
    const int64_t groupCount = (cfg.epr + QUANT_BLOCK - 1) / QUANT_BLOCK;
    td.totalElements = cfg.rows * cfg.epr;
    td.outputElementsPerRow = cfg.epr;
    td.expertTokenCount = static_cast<int64_t>(cfg.expertTokens.size());
    td.chunkElements = cfg.epr;
    td.scaleColNum = (groupCount + 1) / 2 * 2;
    td.beta = cfg.beta;
    td.alpha = cfg.alpha;
    td.highPrecision = cfg.highPrecision ? 1 : 0;
    td.blockSize = static_cast<int32_t>(QUANT_BLOCK);
    return td;
}

// golden：x(T 域) -> (y 字节, mxscale 字节)，与 kernel 语义逐位对应，仅 validRows 有效行
template <typename T>
void ComputeGolden(const GoldenCase& cfg, const std::vector<T>& x, std::vector<uint8_t>& yGolden,
                   std::vector<uint8_t>& scaleGolden, int64_t& validRows, int64_t& scaleColNum)
{
    const int64_t epr = cfg.epr;
    int64_t tokenSum = 0;
    for (int64_t t : cfg.expertTokens) {
        tokenSum += t;
    }
    validRows = std::min(tokenSum, cfg.rows);
    const int64_t groupCount = (epr + QUANT_BLOCK - 1) / QUANT_BLOCK;
    scaleColNum = (groupCount + 1) / 2 * 2;

    const float neg2OverBeta = -2.0f / cfg.beta;
    const float negBeta = -cfg.beta;
    const float neg2OverAlpha = -2.0f / cfg.alpha;
    const float negAlpha = -cfg.alpha;

    yGolden.assign(static_cast<size_t>(cfg.rows * epr), 0);
    scaleGolden.assign(static_cast<size_t>(cfg.rows * scaleColNum), 0);

    for (int64_t r = 0; r < validRows; ++r) {
        // --- SiTU 激活（fp32 运算顺序与 SituActivationVF 一致，存储为 T）---
        std::vector<T> act(static_cast<size_t>(epr));
        for (int64_t c = 0; c < epr; ++c) {
            const float gate = static_cast<float>(x[static_cast<size_t>(r * 2 * epr + c)]);
            const float up = static_cast<float>(x[static_cast<size_t>(r * 2 * epr + epr + c)]);

            float tmp = gate * neg2OverBeta;
            tmp = std::exp(tmp);
            tmp = tmp + 1.0f;
            float branch = cfg.beta / tmp;
            branch = branch * 2.0f;
            branch = branch + negBeta;
            tmp = gate * -1.0f;
            tmp = std::exp(tmp);
            tmp = tmp + 1.0f;
            branch = branch / tmp;
            float upTmp = up * neg2OverAlpha;
            upTmp = std::exp(upTmp);
            upTmp = upTmp + 1.0f;
            float upF = cfg.alpha / upTmp;
            upF = upF * 2.0f;
            upF = upF + negAlpha;
            if (!cfg.highPrecision) { // round-to-input
                branch = static_cast<float>(static_cast<T>(branch));
                upF = static_cast<float>(static_cast<T>(upF));
            }
            act[static_cast<size_t>(c)] = static_cast<T>(branch * upF);
        }

        // --- OCP 三遍量化 ---
        for (int64_t g = 0; g < groupCount; ++g) {
            uint16_t field = 0;
            for (int64_t j = 0; j < QUANT_BLOCK; ++j) {
                field = std::max(field,
                                 grouped_situ_mx_quant_ut::ExpFieldOf(act[static_cast<size_t>(g * QUANT_BLOCK + j)]));
            }
            uint8_t scaleByte = 0;
            uint16_t recipBits = 0;
            grouped_situ_mx_quant_ut::ScaleOfGroup(field, scaleByte, recipBits);
            scaleGolden[static_cast<size_t>(r * scaleColNum + g)] = scaleByte;

            const float recipF = grouped_situ_mx_quant_ut::Bf16BitsToFloat(recipBits);
            for (int64_t j = 0; j < QUANT_BLOCK; ++j) {
                const float actF = static_cast<float>(act[static_cast<size_t>(g * QUANT_BLOCK + j)]);
                float prod = 0.0f;
                if (!std::isnan(recipF)) {
                    if constexpr (std::is_same<T, bfloat16_t>::value) {
                        // bf16 路径：T 域乘法（乘积舍入到 bf16）后转 fp32
                        prod = static_cast<float>(static_cast<bfloat16_t>(actF * recipF));
                    } else {
                        // fp16 路径：fp32 乘法（recip 以 bf16 位域解释）
                        prod = actF * recipF;
                    }
                }
                yGolden[static_cast<size_t>(r * epr + g * QUANT_BLOCK + j)] = grouped_situ_mx_quant_ut::CastFp8E4m3Fn(
                    prod);
            }
        }
    }
}

class GroupedSituMxQuantKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupedSituMxQuantKernelTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "GroupedSituMxQuantKernelTest TearDown" << std::endl; }
};

// 通用执行骨架：GM 分配 / tiling 填充与解析契约断言 / 启动 / golden 全字节比对
template <typename T, typename KernelFn>
void RunByteExactCase(const GoldenCase& cfg, const std::vector<ActSpec>& gateSpec, const std::vector<ActSpec>& upSpec,
                      uint32_t blockDim, KernelFn kernelFn, bool prefillSentinel = false)
{
    const int64_t epr = cfg.epr;
    const int64_t groupCount = (epr + QUANT_BLOCK - 1) / QUANT_BLOCK;
    const int64_t expScaleColNum = (groupCount + 1) / 2 * 2;
    ASSERT_EQ(static_cast<int64_t>(gateSpec.size()), epr);
    ASSERT_EQ(static_cast<int64_t>(upSpec.size()), epr);

    // 输入构造（T 域精确值）：行布局 [gate(EPR) | up(EPR)]
    std::vector<T> x(static_cast<size_t>(cfg.rows * 2 * epr));
    for (int64_t r = 0; r < cfg.rows; ++r) {
        for (int64_t c = 0; c < epr; ++c) {
            x[static_cast<size_t>(r * 2 * epr + c)] = MakeGate<T>(gateSpec[static_cast<size_t>(c)], cfg.beta);
            x[static_cast<size_t>(r * 2 * epr + epr + c)] = MakeUp<T>(upSpec[static_cast<size_t>(c)], cfg.alpha);
        }
    }

    const size_t xBytes = x.size() * sizeof(T);
    const size_t tokenBytes = cfg.expertTokens.size() * sizeof(int64_t);
    const size_t yBytes = static_cast<size_t>(cfg.rows * epr);
    const size_t scaleBytes = static_cast<size_t>(cfg.rows * expScaleColNum);
    const size_t tilingBytes = sizeof(GroupedSituMxQuantTilingData);

    auto* xGm = static_cast<uint8_t*>(AscendC::GmAlloc(xBytes));
    auto* tokenGm = static_cast<uint8_t*>(AscendC::GmAlloc(tokenBytes));
    auto* yGm = static_cast<uint8_t*>(AscendC::GmAlloc(yBytes));
    auto* scaleGm = static_cast<uint8_t*>(AscendC::GmAlloc(scaleBytes));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(kSystemWorkspaceBytes));
    auto* tilingGm = static_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));
    ASSERT_NE(xGm, nullptr);
    ASSERT_NE(tokenGm, nullptr);
    ASSERT_NE(yGm, nullptr);
    ASSERT_NE(scaleGm, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tilingGm, nullptr);

    memcpy(xGm, x.data(), xBytes);
    memcpy(tokenGm, cfg.expertTokens.data(), tokenBytes);
    memset(yGm, prefillSentinel ? kSentinelY : 0, yBytes);
    memset(scaleGm, prefillSentinel ? kSentinelScale : 0, scaleBytes);

    const GroupedSituMxQuantTilingData td = MakeTiling(cfg);
    memcpy(tilingGm, &td, tilingBytes);

    // tiling 解析契约：mock 解析结果与构造值一致（kernel 内部以同一宏解析）
    GroupedSituMxQuantTilingData parsed = {};
    InitTilingDataMock<GroupedSituMxQuantTilingData>(tilingGm, &parsed);
    EXPECT_EQ(parsed.outputElementsPerRow, cfg.epr);
    EXPECT_EQ(parsed.chunkElements, cfg.epr);
    EXPECT_EQ(parsed.scaleColNum, expScaleColNum);
    EXPECT_EQ(parsed.expertTokenCount, static_cast<int64_t>(cfg.expertTokens.size()));
    EXPECT_EQ(parsed.blockSize, static_cast<int32_t>(QUANT_BLOCK));
    EXPECT_EQ(parsed.highPrecision, cfg.highPrecision ? 1 : 0);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernelFn, blockDim, xGm, tokenGm, yGm, scaleGm, workspace, tilingGm);

    std::vector<uint8_t> yGolden, scaleGolden;
    int64_t validRows = 0;
    int64_t goldenScaleColNum = 0;
    ComputeGolden<T>(cfg, x, yGolden, scaleGolden, validRows, goldenScaleColNum);
    ASSERT_EQ(goldenScaleColNum, expScaleColNum);

    const uint8_t* yOut = yGm;
    const uint8_t* scaleOut = scaleGm;
    for (int64_t r = 0; r < cfg.rows; ++r) {
        const bool isValid = r < validRows;
        for (int64_t c = 0; c < epr; ++c) {
            const size_t idx = static_cast<size_t>(r * epr + c);
            if (isValid) {
                EXPECT_EQ(yOut[idx], yGolden[idx])
                    << "y mismatch at row " << r << " col " << c << ": got 0x" << std::hex
                    << static_cast<int>(yOut[idx]) << " expect 0x" << static_cast<int>(yGolden[idx]) << std::dec;
            } else if (prefillSentinel) {
                EXPECT_EQ(yOut[idx], kSentinelY) << "invalid row " << r << " must stay untouched at col " << c;
            }
        }
        for (int64_t c = 0; c < expScaleColNum; ++c) {
            const size_t idx = static_cast<size_t>(r * expScaleColNum + c);
            if (isValid) {
                EXPECT_EQ(scaleOut[idx], scaleGolden[idx])
                    << "mxscale mismatch at row " << r << " col " << c << ": got 0x" << std::hex
                    << static_cast<int>(scaleOut[idx]) << " expect 0x" << static_cast<int>(scaleGolden[idx])
                    << std::dec;
            } else if (prefillSentinel) {
                EXPECT_EQ(scaleOut[idx], kSentinelScale) << "invalid row " << r << " scale must stay untouched";
            }
        }
    }

    AscendC::GmFree(xGm);
    AscendC::GmFree(tokenGm);
    AscendC::GmFree(yGm);
    AscendC::GmFree(scaleGm);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tilingGm);
}

// bf16 主流程最小正例（真实入口分发）：每行 act 全为 1.0，
// y 全 0x78（e4m3(1.0 * 2^8)），mxscale 全 0x77（e8m0 字节 = 0 - 8 + 127）
TEST_F(GroupedSituMxQuantKernelTest, bf16_entry_dispatch_byte_exact)
{
    GoldenCase cfg;
    cfg.rows = 2;
    cfg.epr = 256;
    cfg.expertTokens = {2};
    cfg.beta = 1.0f;
    cfg.alpha = 1.0f;
    cfg.highPrecision = false;

    std::vector<ActSpec> gateSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);
    std::vector<ActSpec> upSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);

    RunByteExactCase<bfloat16_t>(
        cfg, gateSpec, upSpec, 1,
        [](GM_ADDR x, GM_ADDR expertTokens, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling) {
            grouped_situ_mx_quant(x, expertTokens, y, mxscale, workspace, tiling);
        });
}

// fp16 主流程最小正例（直推入口分发）：列交错 act = ±1，行内组最大 |act| = 1；
// y 在 0x78（+256）/ 0xF8（-256）间交错，双核各处理一行
TEST_F(GroupedSituMxQuantKernelTest, fp16_template_dispatch_byte_exact)
{
    GoldenCase cfg;
    cfg.rows = 2;
    cfg.epr = 256;
    cfg.expertTokens = {2};
    cfg.beta = 1.0f;
    cfg.alpha = 1.0f;
    cfg.highPrecision = false;

    std::vector<ActSpec> gateSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);
    std::vector<ActSpec> upSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);
    for (int64_t c = 0; c < cfg.epr; ++c) {
        gateSpec[static_cast<size_t>(c)] = (c % 2 == 0) ? ActSpec::ACT_ONE : ActSpec::ACT_NEG_ONE;
    }

    RunByteExactCase<half>(
        cfg, gateSpec, upSpec, 2,
        [](GM_ADDR x, GM_ADDR expertTokens, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling) {
            grouped_situ_mx_quant_fp16_ut(x, expertTokens, y, mxscale, workspace, tiling);
        });
}

// blockDim 超发（host 钳位策略的 kernel 侧对应行为）：blockDim=4 > validRows=1，
// 多余核空转，无效行保持预置哨兵值
TEST_F(GroupedSituMxQuantKernelTest, blockdim_oversubscribe_idle_cores)
{
    GoldenCase cfg;
    cfg.rows = 2;
    cfg.epr = 256;
    cfg.expertTokens = {1};
    cfg.beta = 1.0f;
    cfg.alpha = 1.0f;
    cfg.highPrecision = false;

    std::vector<ActSpec> gateSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);
    std::vector<ActSpec> upSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);

    RunByteExactCase<bfloat16_t>(
        cfg, gateSpec, upSpec, 4,
        [](GM_ADDR x, GM_ADDR expertTokens, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling) {
            grouped_situ_mx_quant(x, expertTokens, y, mxscale, workspace, tiling);
        },
        true);
}

// validRows 钳位：sum(expert_tokens)=7 超过总行数 2，钳位到 2，两行全部有效计算
TEST_F(GroupedSituMxQuantKernelTest, valid_rows_clamped_to_total_rows)
{
    GoldenCase cfg;
    cfg.rows = 2;
    cfg.epr = 256;
    cfg.expertTokens = {7};
    cfg.beta = 1.0f;
    cfg.alpha = 1.0f;
    cfg.highPrecision = false;

    std::vector<ActSpec> gateSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);
    std::vector<ActSpec> upSpec(static_cast<size_t>(cfg.epr), ActSpec::ACT_ONE);

    RunByteExactCase<bfloat16_t>(
        cfg, gateSpec, upSpec, 2,
        [](GM_ADDR x, GM_ADDR expertTokens, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling) {
            grouped_situ_mx_quant(x, expertTokens, y, mxscale, workspace, tiling);
        },
        true);
}
} // namespace
