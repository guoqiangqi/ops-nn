/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../test_add_rms_norm_cast_regbase.h"
#undef DTYPE_X1
#define DTYPE_X1 bfloat16_t
#define ADD_RMS_ALIAS_SUITE AddRmsNormCastRecomputeAliasBf16950
#define ADD_RMS_RECOMPUTE_SUITE AddRmsNormCastRecomputeBf16950
#define add_rms_norm_cast add_rms_norm_cast_recompute_bf16
#include "test_add_rms_norm_cast_apt_spilt_recompute.h"
#undef add_rms_norm_cast
#undef ADD_RMS_RECOMPUTE_SUITE
#undef ADD_RMS_ALIAS_SUITE

namespace {
// Exercise the FP32 shared-helper contract also used by multi_add_rms_norm_dynamic_quant.
// This is a helper regression, not an end-to-end test of that operator.
void SharedReduceFp32Kernel(uint8_t* a, uint8_t* b, uint8_t* sums, uint8_t* squares, uint32_t count,
                            uint32_t powerSplit)
{
    using namespace AscendC;
    TPipe pipe;
    TBuf<TPosition::VECCALC> aBuf, bBuf, sumsBuf, squaresBuf, scratchBuf;
    pipe.InitBuffer(aBuf, count * sizeof(float));
    pipe.InitBuffer(bBuf, count * sizeof(float));
    pipe.InitBuffer(sumsBuf, count * sizeof(float));
    pipe.InitBuffer(squaresBuf, 32);
    pipe.InitBuffer(scratchBuf, std::max<uint32_t>(64, powerSplit / 128) * sizeof(float));
    auto aLocal = aBuf.Get<float>();
    auto bLocal = bBuf.Get<float>();
    auto sumsLocal = sumsBuf.Get<float>();
    auto squaresLocal = squaresBuf.Get<float>();
    auto scratchLocal = scratchBuf.Get<float>();
    GlobalTensor<float> aGm, bGm, sumsGm, squaresGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a), count);
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b), count);
    sumsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sums), count);
    squaresGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(squares), 1);
    RmsNorm::DataCopyImpl<float>(aLocal, aGm, 1, count);
    RmsNorm::DataCopyImpl<float>(bLocal, bGm, 1, count);
    AddRmsNormCast::SimpleNativePipeSync<HardEvent::MTE2_V>();
    NormCommon::ReduceSumRstd<float, false, true, false>(squaresLocal, aLocal, sumsLocal, aLocal, bLocal, scratchLocal,
                                                         0, count, powerSplit);
    AddRmsNormCast::SimpleNativePipeSync<HardEvent::V_MTE3>();
    RmsNorm::DataCopyImpl<float>(sumsGm, sumsLocal, 1, count);
    RmsNorm::DataCopyImpl<float>(squaresGm, squaresLocal, 1, 1);
}

class AddRmsNormCastSharedReduce950 : public testing::TestWithParam<std::pair<uint32_t, uint32_t>> {};

TEST_P(AddRmsNormCastSharedReduce950, preserves_fp32_sums_and_matches_square_sum_with_guards)
{
    const auto [count, powerSplit] = GetParam();
    constexpr size_t GUARD = 16;
    constexpr float SENTINEL = 123.0f;
    auto a = RecomputeAllocate((count + 2 * GUARD) * sizeof(float));
    auto b = RecomputeAllocate((count + 2 * GUARD) * sizeof(float));
    auto sums = RecomputeAllocate((count + 2 * GUARD) * sizeof(float));
    auto squares = RecomputeAllocate((1 + 2 * GUARD) * sizeof(float));
    auto* aData = reinterpret_cast<float*>(a.get());
    auto* bData = reinterpret_cast<float*>(b.get());
    auto* sumsData = reinterpret_cast<float*>(sums.get());
    auto* squaresData = reinterpret_cast<float*>(squares.get());
    std::fill_n(aData, count + 2 * GUARD, SENTINEL);
    std::fill_n(bData, count + 2 * GUARD, SENTINEL);
    std::fill_n(sumsData, count + 2 * GUARD, SENTINEL);
    std::fill_n(squaresData, 1 + 2 * GUARD, SENTINEL);
    std::vector<float> expected(count);
    double expectedSquares = 0;
    for (size_t i = 0; i < count; ++i) {
        aData[GUARD + i] = (static_cast<int>(i % 31) - 15) * 0.125f;
        bData[GUARD + i] = (1 + i % 3) * 0.000244140625f;
        expected[i] = aData[GUARD + i] + bData[GUARD + i];
        expectedSquares += static_cast<double>(expected[i]) * expected[i];
    }
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(SharedReduceFp32Kernel, 1, a.get() + GUARD * sizeof(float), b.get() + GUARD * sizeof(float),
                sums.get() + GUARD * sizeof(float), squares.get() + GUARD * sizeof(float), count, powerSplit);
    EXPECT_NEAR(squaresData[GUARD], expectedSquares, expectedSquares * 1e-5);
    for (size_t i = 0; i < count; ++i) {
        ASSERT_FLOAT_EQ(sumsData[GUARD + i], expected[i]);
        ASSERT_FLOAT_EQ(aData[GUARD + i], (static_cast<int>(i % 31) - 15) * 0.125f);
        ASSERT_FLOAT_EQ(bData[GUARD + i], (1 + i % 3) * 0.000244140625f);
    }
    for (size_t i = 0; i < GUARD; ++i) {
        EXPECT_EQ(aData[i], SENTINEL);
        EXPECT_EQ(aData[GUARD + count + i], SENTINEL);
        EXPECT_EQ(bData[i], SENTINEL);
        EXPECT_EQ(bData[GUARD + count + i], SENTINEL);
        EXPECT_EQ(sumsData[i], SENTINEL);
        EXPECT_EQ(sumsData[GUARD + count + i], SENTINEL);
        EXPECT_EQ(squaresData[i], SENTINEL);
        EXPECT_EQ(squaresData[GUARD + 1 + i], SENTINEL);
    }
}

// Zero merge repetitions with/without the tail-fold loop, then one merge repetition.
INSTANTIATE_TEST_SUITE_P(SharedScratchBoundaries, AddRmsNormCastSharedReduce950,
                         testing::Values(std::make_pair(8192U, 8192U), std::make_pair(12288U, 8192U),
                                         std::make_pair(16384U, 16384U)));
} // namespace
