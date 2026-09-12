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
    /* Past each residency in turn, so the sweep exercises the streaming schedules and not only the
     * ones that fit whole: 512 streams the weights, 2048 at 64 rows per cluster streams h_{t-1} as
     * well, and both need phase A's N axis tiled to be accepted at all. */
    {8, 8, 32, 512}, {4, 64, 32, 1024},  {2, 1024, 32, 2048},
};

/* Element widths the operator is built for. Phase A carries the caller's width; phase B and the
 * epilogue are fp32 at all of them, which is why `inBytes` changes what PickProjTiling accepts and
 * leaves every phase B extent alone. fp16 and bf16 are the same width, so two values cover three
 * dtypes -- nothing below can tell them apart, and neither can the budget. */
const uint32_t IN_BYTES[] = {4U, 2U};

void CheckForward(uint32_t inBytes)
{
    const uint32_t c0In = SingleLayerLstmCube::C0_BYTES / inBytes;
    for (const Shape& s : SHAPES) {
        char label[160];
        const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(s.b, SingleLayerLstmBudget::MAX_CLUSTERS);
        std::snprintf(label, sizeof(label), "fwd T=%u B=%u I=%u H=%u mBlk=%u inBytes=%u", s.t, s.b, s.i, s.h, mBlk,
                      inBytes);

        Expect(mBlk >= 1 && s.b % mBlk == 0, label);
        Expect(s.b / mBlk <= SingleLayerLstmBudget::MAX_CLUSTERS, label);
        Expect(SingleLayerLstmBudget::RecurrenceFits(s.b, s.h, s.t, mBlk, inBytes), label);

        uint32_t tChunk = 0;
        uint32_t kChunk = 0;
        uint32_t nc = 0; // columns of one gate per cube pass -- phase A's N chunk
        const bool ok = SingleLayerLstmBudget::PickProjTiling(mBlk, s.i, s.h, s.t, inBytes, &tChunk, &kChunk, &nc);
        /* A shape whose input_size is not a multiple of the NARROW fractal is refused at fp16 and
         * bf16 and accepted at fp32, and that asymmetry is the point of running the sweep twice:
         * I=24 is a legal fp32 shape and an illegal fp16 one. Asserting `ok` unconditionally would
         * have hidden whichever of the two directions was wrong. */
        if (s.i % c0In != 0) {
            Expect(!ok, label);
            continue;
        }
        Expect(ok, label);
        if (!ok) {
            continue;
        }
        /* The two divisibility rules the kernel's addressing depends on. tChunk must divide T or the
         * A tile leaves holes between batch rows; kChunk must divide I or the innermost loop needs a
         * second fractal count. */
        Expect(s.t % tChunk == 0, label);
        Expect(s.i % kChunk == 0, label);
        /* nChunk has no divisibility rule -- the last chunk is simply shorter, the way phase B's is
         * -- but it must be positive and must not exceed the gate it chunks. */
        Expect(nc >= 1 && nc <= s.h, label);

        /* Re-derive phase A's footprints independently of the picker and check them against the
         * capacities, so a picker that returns a too-large chunk is caught here rather than on chip. */
        /* c0 follows the CALLER's width here, because these are phase A's tiles. The L0C tile and
         * the drained plane below stay at 4 bytes -- the cube accumulates in fp32 whatever it was
         * fed, and the epilogue computes in fp32. */
        const uint32_t c0 = c0In;
        const uint32_t m = tChunk * mBlk;
        const uint32_t rows = SingleLayerLstmCube::CeilDiv(mBlk, 2);
        const uint32_t a1 = SingleLayerLstmCube::CeilDiv(s.i, c0) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t a2 = SingleLayerLstmCube::CeilDiv(kChunk, c0) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        /* nc, NOT s.h. PHASE A'S N AXIS IS TILED, so the B tile, the L0C accumulator, the bias tile
         * and the drained plane are all nChunk wide. Re-deriving them from hidden_size instead
         * would make this check pass a picker that returned a chunk too large to fit -- it would
         * simply be measuring a different kernel. */
        const uint32_t ncAl = SingleLayerLstmCube::CeilAlign(nc, SingleLayerLstmCube::CUBE_BLOCK);
        const uint32_t bt = SingleLayerLstmCube::CeilDiv(ncAl, c0) * SingleLayerLstmCube::CeilAlign(kChunk, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t cc = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * ncAl;
        /* The bias tile is fp32 and sits in L1 beside the A and B tiles. It is in this sum because
         * SingleLayerLstmProj::Layout takes it; leaving it out was an under-count of BtElems(H)*4
         * bytes that only ever bites at the capacity boundary. */
        const uint32_t l1 = SingleLayerLstmCube::CeilAlign(a1 * inBytes, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(bt * inBytes, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::BtElems(nc) * 4U, SingleLayerLstmCube::C0_BYTES);
        const uint32_t ub = SingleLayerLstmCube::CeilAlign(tChunk * rows * nc * 4U, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(SingleLayerLstmBudget::GATES * nc * 4U, SingleLayerLstmCube::C0_BYTES);
        Expect(a2 * inBytes <= SingleLayerLstmCube::CAP_L0A, label);
        Expect(bt * inBytes <= SingleLayerLstmCube::CAP_L0B, label);
        /* HALF THE L0C CAP AT 2-BYTE OPERANDS. Measured on Ascend950PR_9599: phase A raises AICORE
         * error 171 ("multi-bit ECC error when fixpipe reads L0C") at fp16 above roughly 160 KB,
         * while fp32 runs 224 KB clean -- see the note on `capL0C` in single_layer_lstm_budget.h.
         * The bound is unexplained, so it is asserted here rather than left as a comment: a later
         * change that raises it because "L0C is fp32 and should not care" fails this line. */
        const uint32_t capL0C = (inBytes < 4U) ? (SingleLayerLstmCube::CAP_L0C / 2) : SingleLayerLstmCube::CAP_L0C;
        Expect(cc * 4U <= capL0C, label);
        Expect(l1 <= SingleLayerLstmCube::CAP_L1, label);
        Expect(ub <= SingleLayerLstmCube::CAP_UB, label);

        /* Phase B, read off the layout object the kernel itself builds. Fp32 at every dtype.
         * THE L0 EXTENTS ARE THE CHUNKED ONES: aTileElems is the whole A tile only while it is
         * resident, bChunkElems is one [kChunk, nChunk] tile rather than the L1 region bElems, and the
         * four L0C accumulators come out of one bump. Checking bElems here is what let a
         * hidden_size ceiling hide in a passing test. */
        const SingleLayerLstmFwd::Layout L(s.b, s.h, s.t, mBlk, inBytes);
        Expect(L.aTileElems * 4U <= SingleLayerLstmCube::CAP_L0A, label);
        /* L1 and L0A take the same A extent -- the split modes are unrepresentable. */
        Expect(L.aTileElems == (L.aResident ? L.aElems : L.aChunkElems), label);
        Expect(L.bChunkElems * 4U <= SingleLayerLstmCube::CAP_L0B, label);
        Expect(SingleLayerLstmBudget::GATES * L.cElems * 4U <= SingleLayerLstmCube::CAP_L0C, label);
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
    uint32_t nc = 0;

    // I not a multiple of the fractal width: every strided UB copy's row pitch becomes
    // inexpressible in 32-byte blocks.
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 12, 64, 8, 4, &a, &b, &nc), "refuse I=12 at fp32");
    /* THE I RULE MOVES WITH THE DTYPE AND THE H RULE DOES NOT. I=24 is 3 fp32 fractals and one and a
     * half narrow ones, so it is legal at 4 bytes and illegal at 2. H=24 is legal at both, because
     * hidden_size is bounded by phase B and the epilogue, which are fp32 whatever the caller sent.
     * Checking only one width would leave either half of that free to be wrong. */
    Expect(SingleLayerLstmBudget::PickProjTiling(8, 24, 64, 8, 4, &a, &b, &nc), "accept I=24 at fp32");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 24, 64, 8, 2, &a, &b, &nc), "refuse I=24 at fp16/bf16");
    Expect(SingleLayerLstmBudget::PickProjTiling(8, 32, 24, 8, 2, &a, &b, &nc), "accept H=24 at fp16/bf16");
    // H below the fp32 fractal width, at every dtype.
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 12, 8, 4, &a, &b, &nc), "refuse H=12 at fp32");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 12, 8, 2, &a, &b, &nc), "refuse H=12 at fp16/bf16");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(64, 12, 8, 8, 4), "refuse H=12 in the recurrence");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(64, 12, 8, 8, 2), "refuse H=12 in the recurrence at fp16/bf16");
    // mBlk must divide the batch exactly, or SplitA's srcStride differs on the last block.
    Expect(!SingleLayerLstmBudget::RecurrenceFits(65, 64, 8, 8, 4), "refuse mBlk that does not divide B");
    /* HIDDEN SIZE ON ITS OWN NO LONGER REFUSES ANYTHING, AND THAT IS THE PROPERTY UNDER TEST.
     * Both axes of the recurrence GEMM are tiled and each of the three residencies degrades into a
     * stream rather than into a refusal, so what H changes is the SCHEDULE. These cases pin the
     * transitions: past ~176 the four gates stop fitting L1 and stream from GM, and past the point
     * where [mBlk, H] fills L1 h_{t-1} streams out of hAll as well. Both widths, because every
     * buffer phase B counts is fp32 at every dtype.
     *
     * The old form of this block asserted the opposite -- "refuse H=1024" -- which was the correct
     * statement about the kernel that sent one whole gate to L0B. */
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 1024, 8, 16, 4), "accept H=1024 at fp32");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 1024, 8, 16, 2), "accept H=1024 at fp16/bf16");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 176, 8, 16, 4), "accept H=176 at fp32");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 176, 8, 16, 2), "accept H=176 at fp16/bf16");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 184, 8, 16, 4), "accept H=184: the weights stream");
    {
        const SingleLayerLstmFwd::Layout resident(16, 176, 8, 16, 4);
        const SingleLayerLstmFwd::Layout streamed(16, 184, 8, 16, 4);
        Expect(resident.wResident, "H=176: four gates still resident in L1");
        Expect(!streamed.wResident, "H=184: four gates no longer fit, so they stream");
        Expect(resident.aResident && streamed.aResident, "h_{t-1} still lives in L1 at both");
        /* The A tile is CeilAlign(mBlk, 16)*H*4 bytes, so at 16 rows per cluster it fills L1 just
         * past H=8128. Named as a formula rather than as the number, because the number moves with
         * mBlk and the formula does not. */
        const SingleLayerLstmFwd::Layout aStreamed(16, 8192, 8, 16, 4);
        Expect(!aStreamed.aResident, "H=8192 at 16 rows: h_{t-1} streams out of hAll instead");
        /* THE CASE THE SPLIT MODES GOT WRONG. At 64 rows per cluster and H=512 the whole A tile is
         * 128 KB: it fits L1 and does not fit L0A. While those were two flags it stayed in L1 and
         * SplitA re-read it once per column chunk, by which time the AIVs had overwritten the
         * leading columns with h_t -- device-measured as columns 96..511 wrong at B=1024 H=512
         * fp32. It must now come out STREAMED. */
        const SingleLayerLstmFwd::Layout aSplit(1024, 512, 8, 64, 4);
        Expect(aSplit.aElems * 4U > SingleLayerLstmCube::CAP_L0A, "B=1024 H=512: A does not fit L0A");
        Expect(!aSplit.aResident, "... so it does not stay in L1 either");
        Expect(aSplit.aTileElems == aSplit.aChunkElems, "... and both buffers hold one k-chunk");
        Expect(SingleLayerLstmBudget::RecurrenceFits(16, 8192, 8, 16, 4), "... and the shape is still accepted");
    }
    /* The one thing the narrow dtypes add: an fp32 image of W_hh^T in workspace, and ONLY once the
     * weights stream. One copy for the whole grid, so it does not scale with blockDim. */
    Expect(SingleLayerLstmBudget::RecurrenceWeightImageFloats(16, 176, 8, 16, 2) == 0,
           "no weight image while the gates are resident");
    Expect(SingleLayerLstmBudget::RecurrenceWeightImageFloats(16, 184, 8, 16, 4) == 0,
           "no weight image at fp32: the cube reads the caller's own weight");
    Expect(SingleLayerLstmBudget::RecurrenceWeightImageFloats(16, 184, 8, 16, 2) == 4U * 184U * 184U,
           "one [H, 4H] fp32 image once the gates stream at fp16/bf16");
    // Zero extents.
    Expect(!SingleLayerLstmBudget::PickProjTiling(0, 32, 64, 8, 4, &a, &b, &nc), "refuse mBlk=0");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 64, 0, 4, &a, &b, &nc), "refuse T=0");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 64, 8, 0, &a, &b, &nc), "refuse inBytes=0");

    /* The L0C cap in action, on the shape that first exposed it. At T=448 B=8 I=16 H=64 both widths
     * would pick the SAME chunk from the L0A rule -- tChunk 448, m 896, a 224 KB L0C tile -- and on
     * device only the narrow one faults. So the narrow arm must come back smaller, and "matching
     * what fp32 chose" is not the rule; the cap is. */
    uint32_t tc32 = 0, kc32 = 0, nc32 = 0, tc16 = 0, kc16 = 0, nc16 = 0;
    Expect(SingleLayerLstmBudget::PickProjTiling(2, 16, 64, 448, 4, &tc32, &kc32, &nc32), "T=448 I=16 fp32 tiles");
    Expect(SingleLayerLstmBudget::PickProjTiling(2, 16, 64, 448, 2, &tc16, &kc16, &nc16), "T=448 I=16 fp16 tiles");
    Expect(tc32 == 448, "fp32 takes the whole time axis in one pass here");
    /* THE L0C TILE IS [m, projNChunk], NOT [m, H]. This line read `tc16 * mBlk * CeilAlign(H,16) * 4`
     * back when one cube pass produced a whole gate, and it then also measured the wrong thing in a
     * second way: the M extent is CeilAlign(m, 16), not m. Now that the N axis is tiled the narrow
     * arm keeps the whole time axis AND stays under the cap, by taking a narrower N -- which is a
     * better trade than halving tChunk, and is exactly what this assertion must be written against
     * or it pins a schedule instead of the bound. */
    Expect(SingleLayerLstmCube::CeilAlign(tc16 * 2U, SingleLayerLstmCube::CUBE_BLOCK) *
                   SingleLayerLstmCube::CeilAlign(nc16, SingleLayerLstmCube::CUBE_BLOCK) * 4U <=
               SingleLayerLstmCube::CAP_L0C / 2,
           "fp16 stays inside half the L0C cap");
    Expect(SingleLayerLstmCube::CeilAlign(tc32 * 2U, SingleLayerLstmCube::CUBE_BLOCK) *
                   SingleLayerLstmCube::CeilAlign(nc32, SingleLayerLstmCube::CUBE_BLOCK) * 4U <=
               SingleLayerLstmCube::CAP_L0C,
           "fp32 stays inside the whole L0C cap");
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

TEST_F(SingleLayerLstmBudgetTest, forward_pickers_return_tilings_that_fit)
{
    for (uint32_t inBytes : IN_BYTES) {
        CheckForward(inBytes);
    }
}

TEST_F(SingleLayerLstmBudgetTest, unsupported_shapes_are_refused_not_clamped) { CheckRefusals(); }

TEST_F(SingleLayerLstmBudgetTest, every_batch_in_range_has_a_row_split) { CheckRowSplit(); }
