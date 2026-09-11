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
 * \file test_single_layer_lstm_budget_tiling.cpp
 * \brief Host-side on-chip budget tests for rnn/single_layer_lstm.
 *
 * Runs the SAME functions op_host calls -- SingleLayerLstmBudget::PickProjTiling / RecurrenceFits --
 * and checks two things the compiler cannot:
 *   1. every chunk pair the pickers return actually fits the dav_3510 capacities, and
 *   2. the shapes that MUST be refused are refused, rather than clamped to something that overflows.
 *
 * The budget headers are plain C++ by construction (no AscendC), which is what lets them be exercised
 * here at all. The file name ends in `_tiling` because that is the pattern the op_host UT CMake globs
 * for; it is a tiling test. An on-chip overflow has no error message at all, so "it looked right" is not an
 * acceptable level of assurance for this arithmetic.
 */
#include <cstdio>
#include <cstdint>
#include <gtest/gtest.h>
#include <iostream>

#include "rnn/single_layer_lstm/op_host/arch35/single_layer_lstm_budget.h"

namespace {

void Expect(bool cond, const char* what) { EXPECT_TRUE(cond) << what; }

struct Shape {
    uint32_t t, b, i, h;
};

/* The shapes the reference implementation was measured on, plus the two edge cases that exposed real
 * bugs there: B=1 (the Mmad m==1 floor and the CeilDiv row split) and T=1. */
const Shape SHAPES[] = {
    {8, 16, 32, 64}, {32, 64, 128, 128}, {100, 32, 256, 128}, {4, 8, 16, 32},
    {5, 1, 16, 32},  {1, 8, 16, 64},     {6, 12, 24, 64},     {8, 8, 64, 128},
};

void CheckForward()
{
    for (const Shape& s : SHAPES) {
        char label[128];
        const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(s.b, SingleLayerLstmBudget::MAX_CLUSTERS);
        std::snprintf(label, sizeof(label), "fwd T=%u B=%u I=%u H=%u mBlk=%u", s.t, s.b, s.i, s.h, mBlk);

        Expect(mBlk >= 1 && s.b % mBlk == 0, label);
        Expect(s.b / mBlk <= SingleLayerLstmBudget::MAX_CLUSTERS, label);
        Expect(SingleLayerLstmBudget::RecurrenceFits(s.b, s.h, s.t, mBlk), label);

        uint32_t tChunk = 0;
        uint32_t kChunk = 0;
        const bool ok = SingleLayerLstmBudget::PickProjTiling(mBlk, s.i, s.h, s.t, &tChunk, &kChunk);
        Expect(ok, label);
        if (!ok) {
            continue;
        }
        /* The two divisibility rules the kernel's addressing depends on. tChunk must divide T or the
         * A tile leaves holes between batch rows; kChunk must divide I or the innermost loop needs a
         * second fractal count. */
        Expect(s.t % tChunk == 0, label);
        Expect(s.i % kChunk == 0, label);

        /* Re-derive phase A's footprints independently of the picker and check them against the
         * capacities, so a picker that returns a too-large chunk is caught here rather than on chip. */
        const uint32_t c0 = SingleLayerLstmFwd::C0F;
        const uint32_t m = tChunk * mBlk;
        const uint32_t rows = SingleLayerLstmCube::CeilDiv(mBlk, 2);
        const uint32_t a1 = SingleLayerLstmCube::CeilDiv(s.i, c0) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t a2 = SingleLayerLstmCube::CeilDiv(kChunk, c0) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t bt = SingleLayerLstmCube::CeilDiv(s.h, c0) * SingleLayerLstmCube::CeilAlign(kChunk, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t cc = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * SingleLayerLstmCube::CeilAlign(s.h, SingleLayerLstmCube::CUBE_BLOCK);
        /* The bias tile is fp32 and sits in L1 beside the A and B tiles. It is in this sum because
         * SingleLayerLstmProj::Layout takes it; leaving it out was an under-count of BtElems(H)*4. */
        const uint32_t l1 = SingleLayerLstmCube::CeilAlign(a1 * 4U, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(bt * 4U, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::BtElems(s.h) * 4U, SingleLayerLstmCube::C0_BYTES);
        const uint32_t ub = SingleLayerLstmCube::CeilAlign(tChunk * rows * s.h * 4U, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(SingleLayerLstmBudget::GATES * s.h * 4U, SingleLayerLstmCube::C0_BYTES);
        Expect(a2 * 4U <= SingleLayerLstmCube::CAP_L0A, label);
        Expect(bt * 4U <= SingleLayerLstmCube::CAP_L0B, label);
        Expect(cc * 4U <= SingleLayerLstmCube::CAP_L0C, label);
        Expect(l1 <= SingleLayerLstmCube::CAP_L1, label);
        Expect(ub <= SingleLayerLstmCube::CAP_UB, label);

        // Phase B, read off the layout object the kernel itself builds.
        const SingleLayerLstmFwd::Layout L(s.b, s.h, s.t, mBlk);
        Expect(L.aElems * 4U <= SingleLayerLstmCube::CAP_L0A, label);
        Expect(L.bElems * 4U <= SingleLayerLstmCube::CAP_L0B, label);
        Expect(L.cElems * 4U <= SingleLayerLstmCube::CAP_L0C, label);
        Expect(L.l1Bytes <= SingleLayerLstmCube::CAP_L1, label);
        Expect(L.ubBytes <= SingleLayerLstmCube::CAP_UB, label);
    }
}

/* The refusals. Each of these must come back false, because clamping instead would either overflow a
 * buffer on chip (no diagnostic at all) or make the kernel's addressing wrong. */
void CheckRefusals()
{
    uint32_t a = 0;
    uint32_t b = 0;

    // I not a multiple of the fp32 fractal width: every strided UB copy's row pitch becomes
    // inexpressible in 32-byte blocks.
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 12, 64, 8, &a, &b), "refuse I=12 (not a multiple of C0F)");
    // H likewise.
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 12, 8, &a, &b), "refuse H=12 (not a multiple of C0F)");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(64, 12, 8, 8), "refuse H=12 in the recurrence");
    // mBlk must divide the batch exactly, or SplitA's srcStride differs on the last block.
    Expect(!SingleLayerLstmBudget::RecurrenceFits(65, 64, 8, 8), "refuse mBlk that does not divide B");
    // A hidden size whose per-gate [H, H] fp32 tile exceeds L0B's 64 KB.
    Expect(!SingleLayerLstmBudget::RecurrenceFits(16, 1024, 8, 16), "refuse H=1024 (one gate's tile exceeds L0B)");
    // Zero extents.
    Expect(!SingleLayerLstmBudget::PickProjTiling(0, 32, 64, 8, &a, &b), "refuse mBlk=0");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 64, 0, &a, &b), "refuse T=0");
}

/* The row split has to be total: for EVERY batch in range the picker must return an mBlk that divides
 * it exactly and leaves the cluster count within bounds. A batch it cannot split is a shape the
 * operator refuses, and SingleLayerLstmSupports() in op_api asks this same picker before choosing the
 * node -- so a hole here becomes an aclnnLSTM call that dies at launch instead of falling back. */
void CheckRowSplit()
{
    for (uint32_t batch = 1; batch <= 256; ++batch) {
        const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(batch, SingleLayerLstmBudget::MAX_CLUSTERS);
        char label[80];
        std::snprintf(label, sizeof(label), "row split at B=%u", batch);
        Expect(mBlk != 0 && batch % mBlk == 0, label);
        if (mBlk == 0 || batch % mBlk != 0) {
            continue;
        }
        Expect(batch / mBlk <= SingleLayerLstmBudget::MAX_CLUSTERS, label);
    }
}

} // namespace

class SingleLayerLstmBudgetTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SingleLayerLstmBudgetTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SingleLayerLstmBudgetTest TearDown" << std::endl; }
};

TEST_F(SingleLayerLstmBudgetTest, forward_pickers_return_tilings_that_fit) { CheckForward(); }

TEST_F(SingleLayerLstmBudgetTest, unsupported_shapes_are_refused_not_clamped) { CheckRefusals(); }

TEST_F(SingleLayerLstmBudgetTest, every_batch_in_range_has_a_row_split) { CheckRowSplit(); }
