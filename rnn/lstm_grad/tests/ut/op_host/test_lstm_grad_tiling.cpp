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
 * \file test_lstm_grad_tiling.cpp
 * \brief LstmGrad tiling unit tests.
 *
 * Every case that expects GRAPH_FAILED is a REFUSAL the operator makes on purpose, and those matter
 * more than the success case: the alternative to refusing is a tiling that overflows a buffer on
 * chip, which produces no error message anywhere.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/arch35/lstm_grad_tiling_data.h"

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

gert::TilingContextPara MakePara(int64_t t, int64_t b, int64_t i, int64_t hidden, const char* direction,
                                 const char* gateOrder, int64_t wRows = -1)
{
    const int64_t gates4H = 4 * hidden;
    const int64_t rows = (wRows < 0) ? (i + hidden) : wRows;
    const TensorDesc seqPlane = {{{t, b, hidden}, {t, b, hidden}}, ge::DT_FLOAT, ge::FORMAT_ND};
    const TensorDesc statePlane = {{{b, hidden}, {b, hidden}}, ge::DT_FLOAT, ge::FORMAT_ND};
    std::vector<TensorDesc> inputs = {
        {{{t, b, i}, {t, b, i}}, ge::DT_FLOAT, ge::FORMAT_ND},             // x
        {{{rows, gates4H}, {rows, gates4H}}, ge::DT_FLOAT, ge::FORMAT_ND}, // w
        {{{gates4H}, {gates4H}}, ge::DT_FLOAT, ge::FORMAT_ND},             // b
        statePlane,                                                        // init_h
        statePlane,                                                        // init_c
        seqPlane,                                                          // h
        seqPlane,                                                          // c
        seqPlane,                                                          // i
        seqPlane,                                                          // j
        seqPlane,                                                          // f
        seqPlane,                                                          // o
        seqPlane,                                                          // tanhc
        seqPlane,                                                          // dy
        statePlane,                                                        // dh
        statePlane,                                                        // dc
    };
    std::vector<TensorDesc> outputs = {
        {{{rows, gates4H}, {rows, gates4H}}, ge::DT_FLOAT, ge::FORMAT_ND}, // dw
        {{{gates4H}, {gates4H}}, ge::DT_FLOAT, ge::FORMAT_ND},             // db
        {{{t, b, i}, {t, b, i}}, ge::DT_FLOAT, ge::FORMAT_ND},             // dx
        statePlane,                                                        // dh_prev
        statePlane,                                                        // dc_prev
    };
    std::vector<OpAttr> attrs = {
        {"direction", Ops::NN::AnyValue::CreateFrom<std::string>(direction)},
        {"gate_order", Ops::NN::AnyValue::CreateFrom<std::string>(gateOrder)},
    };
    return gert::TilingContextPara("LstmGrad", inputs, outputs, attrs, &g_compileInfo, AIV_CORE_NUM, UB_SIZE,
                                   TILING_DATA_CAP);
}

} // namespace

class LstmGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LstmGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "LstmGradTiling TearDown" << std::endl; }
};

TEST_F(LstmGradTiling, lstm_grad_tiling_accepts_a_supported_shape)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ifjo");
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_GT(info.blockNum, 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(LstmGradTilingData));
    const auto* tiling = reinterpret_cast<const LstmGradTilingData*>(info.tilingData.get());
    EXPECT_EQ(tiling->batch, static_cast<uint32_t>(B));
    EXPECT_EQ(tiling->inputSize, static_cast<uint32_t>(I));
    EXPECT_EQ(tiling->hiddenSize, static_cast<uint32_t>(H));
    EXPECT_EQ(tiling->timeStep, static_cast<uint32_t>(T));
    EXPECT_EQ(tiling->rowsPerBlock * tiling->blockDim, static_cast<uint32_t>(B));
    /* iChunk must divide I: the L0B tile is allocated for the full chunk and the drain's UB pitch
     * changes with it, so a ragged chunk would need a second addressing case. tChunkX and tChunkW
     * need NOT divide T -- their A tiles are t-major, so a short last chunk leaves no holes. */
    ASSERT_GT(tiling->iChunk, 0U);
    EXPECT_EQ(static_cast<uint32_t>(I) % tiling->iChunk, 0U);
    EXPECT_GT(tiling->tChunkX, 0U);
    EXPECT_GT(tiling->tChunkW, 0U);
    EXPECT_GT(tiling->jChunk, 0U);
    /* dG sits at offset 0 and xh^T follows it, so the second offset must be past the whole
     * [T, B, 4H] of the first -- otherwise the cube reads dG bytes as xh^T. */
    EXPECT_EQ(tiling->offDg, 0U);
    EXPECT_EQ(tiling->offXhT, static_cast<uint32_t>(T * B * 4 * H));
}

TEST_F(LstmGradTiling, lstm_grad_tiling_refuses_transposed_w)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ifjo", 4 * H);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(LstmGradTiling, lstm_grad_tiling_refuses_hidden_not_c0_aligned)
{
    auto para = MakePara(T, B, I, 12, "UNIDIRECTIONAL", "ifjo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(LstmGradTiling, lstm_grad_tiling_refuses_unsupported_gate_order)
{
    auto para = MakePara(T, B, I, H, "UNIDIRECTIONAL", "ijfo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(LstmGradTiling, lstm_grad_tiling_refuses_unsupported_direction)
{
    auto para = MakePara(T, B, I, H, "REDIRECTIONAL", "ifjo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

/* The reverse recurrence keeps the WHOLE W_hh resident in L1, so 4*H*H*4 bytes must fit 512 KB --
 * a tighter bound than the forward's per-gate L0B tile in one direction and looser in another, which
 * is why the two operators check their own layouts rather than sharing one ceiling. */
TEST_F(LstmGradTiling, lstm_grad_tiling_refuses_hidden_beyond_the_l1_ceiling)
{
    auto para = MakePara(T, B, I, 1024, "UNIDIRECTIONAL", "ifjo");
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
