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
 * \file test_single_layer_lstm_tiling.cpp
 * \brief SingleLayerLstm tiling unit tests.
 *
 * Every case that expects GRAPH_FAILED is a REFUSAL the operator makes on purpose. They matter more
 * than the success case: the alternative to refusing is clamping to a tiling that overflows a
 * buffer on chip, and an on-chip overflow produces no error message anywhere.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/arch35/single_layer_lstm_tiling_data.h"

namespace {

constexpr int64_t T = 8;
constexpr int64_t B = 16;
constexpr int64_t I = 32;
constexpr int64_t H = 64;

using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

/* The faker builds the tiling context AROUND this object, so it must be a real address: passing
 * nullptr leaves the context without compute-node info and the harness then faults inside
 * GetPlatformInfo(), before the tiling function is entered. The CONTENT is unused here because the
 * harness does not call TilingParse -- the platform info it installs is what tiling reads. */
struct CompileInfoStub {
    uint64_t sysWorkspaceSize = 0;
};
CompileInfoStub g_compileInfo;

/* ascend950 as tiling sees it: 72 AIV, 248 KB of programmable UB. */
constexpr uint64_t AIV_CORE_NUM = 72;
constexpr uint64_t UB_SIZE = 248 * 1024;
constexpr uint64_t TILING_DATA_CAP = 4096;

/* One SingleLayerLstm tiling context. `hidden` is separate from `H` so a case can make init_h disagree with w
 * without rebuilding the whole list. */
gert::TilingContextPara MakePara(int64_t t, int64_t b, int64_t i, int64_t hidden, const char* direction,
                                 const char* gateOrder, int64_t wRows = -1, bool withSeqLength = false,
                                 ge::DataType dt = ge::DT_FLOAT)
{
    const int64_t gates4H = 4 * hidden;
    const int64_t rows = (wRows < 0) ? (i + hidden) : wRows;
    std::vector<TensorDesc> inputs = {
        {{{t, b, i}, {t, b, i}}, dt, ge::FORMAT_ND},             // x
        {{{rows, gates4H}, {rows, gates4H}}, dt, ge::FORMAT_ND}, // w
        {{{gates4H}, {gates4H}}, dt, ge::FORMAT_ND},             // b
        {{{b, hidden}, {b, hidden}}, dt, ge::FORMAT_ND},         // init_h
        {{{b, hidden}, {b, hidden}}, dt, ge::FORMAT_ND},         // init_c
    };
    /* seq_length is the trailing OPTIONAL input, and both shapes of context matter: a graph that
     * omits it leaves the IR index uninstantiated, which is the case that must not be read with
     * GetInputTensor. */
    if (withSeqLength) {
        inputs.push_back({{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND});
    }
    std::vector<TensorDesc> outputs(8, {{{t, b, hidden}, {t, b, hidden}}, ge::DT_FLOAT, ge::FORMAT_ND});
    std::vector<OpAttr> attrs = {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>(direction)},
        {"gate_order", Ops::NN::AnyValue::CreateFrom<std::string>(gateOrder)},
    };
    return gert::TilingContextPara("SingleLayerLstm", inputs, outputs, attrs, &g_compileInfo, AIV_CORE_NUM, UB_SIZE,
                                   TILING_DATA_CAP);
}

} // namespace

class SingleLayerLstmTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SingleLayerLstmTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SingleLayerLstmTiling TearDown" << std::endl; }
};

TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_accepts_a_supported_shape)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ifjo");
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    /* blockDim is B / rowsPerBlock and rowsPerBlock must divide B exactly, so a blockDim that does
     * not divide the batch would mean the row split silently disagreed with the kernel's. */
    EXPECT_GT(info.blockNum, 0U);
    EXPECT_EQ(B % static_cast<int64_t>(B / static_cast<int64_t>(info.blockNum)), 0);
    ASSERT_GE(info.tilingDataSize, sizeof(SingleLayerLstmTilingData));
    const auto* tiling = reinterpret_cast<const SingleLayerLstmTilingData*>(info.tilingData.get());
    EXPECT_EQ(tiling->batch, static_cast<uint32_t>(B));
    EXPECT_EQ(tiling->inputSize, static_cast<uint32_t>(I));
    EXPECT_EQ(tiling->hiddenSize, static_cast<uint32_t>(H));
    EXPECT_EQ(tiling->timeStep, static_cast<uint32_t>(T));
    /* tChunk must divide T and kChunk must divide I: the A tile lays each batch row's timesteps at a
     * fixed NZ row offset, so a short last chunk would leave holes between rows, and a ragged K tail
     * would need a second fractal count in the innermost loop. */
    ASSERT_GT(tiling->tChunk, 0U);
    ASSERT_GT(tiling->kChunk, 0U);
    EXPECT_EQ(static_cast<uint32_t>(T) % tiling->tChunk, 0U);
    EXPECT_EQ(static_cast<uint32_t>(I) % tiling->kChunk, 0U);
    EXPECT_EQ(tiling->rowsPerBlock * tiling->blockDim, static_cast<uint32_t>(B));
    /* The workspace offsets must be strictly increasing, or two of the four regions alias and the
     * recurrence reads the projection's bytes -- which builds, runs, and returns wrong numbers. */
    EXPECT_LT(tiling->offIgates, tiling->offHAll);
    EXPECT_LT(tiling->offHAll, tiling->offCAll);
    EXPECT_LT(tiling->offCAll, tiling->offStore);
}

/* w's transpose is a different matrix. The kernel reads rows [I, I+H) as the already-transposed
 * hidden weight with a pointer offset, so accepting [4H, I+H] would give plausible wrong numbers. */
/* The same shape, but with the optional seq_length instantiated. Reading an optional input that IS
 * present must work as well as skipping one that is not. */
TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_accepts_an_instantiated_seq_length)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ifjo", -1, true);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    ASSERT_GE(info.tilingDataSize, sizeof(SingleLayerLstmTilingData));
    const auto* tiling = reinterpret_cast<const SingleLayerLstmTilingData*>(info.tilingData.get());
    /* The VALUE only reaches the host when the caller materialised it there; when it does not, the
     * fallback is T, and either outcome is in range. Asserting the range rather than the value is
     * deliberate -- claiming the tail-zeroing path works needs a test with a short sequence on
     * hardware, which this is not. */
    EXPECT_LE(tiling->seqLenMax, static_cast<uint32_t>(T));
}

TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_transposed_w)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ifjo", 4 * H);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

/* hidden_size must be a multiple of the fp32 fractal width. Every strided UB copy states its row
 * pitch in 32-byte blocks, so a pitch that is not a whole number of them is not expressible: row 0
 * comes out right and everything after it is garbage. */
TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_hidden_not_c0_aligned)
{
    auto para = MakePara(T, B, I, 12, "UNIDIRECTIONAL", "ifjo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_input_not_c0_aligned)
{
    auto para = MakePara(T, B, 12, H, "UNIDIRECTIONAL", "ifjo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

/* Refused, not ignored. gate_order selects the column order of w and b; "ijfo" against "ifjo" is a
 * permutation that leaves the result smooth and plausible, so nothing downstream would report it. */
TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_unsupported_gate_order)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ijfo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_unsupported_direction)
{
    auto para = MakePara(T, B, I, H, "REDIRECTIONAL", "ifjo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

/* One gate's [H, H] fp32 tile has to fit L0B's 64 KB, so the persistent recurrence has a hidden-size
 * ceiling near 128. A shape past it is refused on the host; the kernel performs no capacity test at
 * all, because one that returned on device would leave the caller's buffers untouched -- a result
 * indistinguishable from a precision bug. */
TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_hidden_beyond_the_l0b_ceiling)
{
    auto para = MakePara(T, B, I, 1024, "UNIDIRECTIONAL", "ifjo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

/* The def declares DT_FLOAT16 and DT_BF16 so that half precision reads as a gap in this operator
 * rather than as somebody else's capability. Neither has a kernel, so both have to be refused here --
 * and these two cases are what stops a future dtype from being half-wired: declaring it in the def
 * without a kernel now fails a test instead of silently producing whatever the fp32 path does with
 * two-byte operands. */
TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_declared_but_unimplemented_fp16)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ifjo", -1, false, ge::DT_FLOAT16);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(SingleLayerLstmTiling, single_layer_lstm_tiling_refuses_declared_but_unimplemented_bf16)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ifjo", -1, false, ge::DT_BF16);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
