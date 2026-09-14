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
        const bool ok = SingleLayerLstmBudget::PickProjTiling(mBlk, s.i, s.h, s.t, inBytes, &tChunk, &kChunk);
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
        /* tChunk must divide T or the A tile leaves holes between batch rows. kChunk NEED NOT divide
         * I -- what the addressing needs is a multiple of c0, because the A tile's column blocks are
         * c0 wide and a boundary inside one is not expressible, while a short LAST block costs
         * nothing (Mmad honours its k exactly). Asking for a divisor was a REFUSAL: at I = 1032 the
         * only multiples of 8 that divide it are 8, 24, 344 and 1032. */
        Expect(s.t % tChunk == 0, label);
        Expect(kChunk % c0In == 0 && kChunk <= s.i, label);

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
        /* THE L1 IMAGE AND THE L0B SLICE ARE TWO DIFFERENT COUNTS OF ONE TILE, and re-deriving only
         * the L1 one here is why this test did not catch the 507015 at H = 72 fp32. L1 is NZ, so its
         * N extent rounds to c0; L0B is ZN and the transpose emits whole 16x16 blocks, so its N
         * extent rounds to CUBE_BLOCK. They differ at fp32 whenever H % 16 == 8. */
        const uint32_t bt = SingleLayerLstmCube::CeilDiv(s.h, c0) * SingleLayerLstmCube::CeilAlign(kChunk, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t bL0 = SingleLayerLstmFwd::L0bSliceElems(s.h, kChunk);
        const uint32_t cc = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * SingleLayerLstmCube::CeilAlign(s.h, SingleLayerLstmCube::CUBE_BLOCK);
        /* The bias tile is fp32 and sits in L1 beside the A and B tiles. It is in this sum because
         * SingleLayerLstmProj::Layout takes it; leaving it out was an under-count of BtElems(H)*4
         * bytes that only ever bites at the capacity boundary. */
        const uint32_t l1 = SingleLayerLstmCube::CeilAlign(a1 * inBytes, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(bt * inBytes, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::BtElems(s.h) * 4U, SingleLayerLstmCube::C0_BYTES);
        const uint32_t ub = SingleLayerLstmCube::CeilAlign(tChunk * rows * s.h * 4U, SingleLayerLstmCube::C0_BYTES) +
                            SingleLayerLstmCube::CeilAlign(SingleLayerLstmBudget::GATES * s.h * 4U, SingleLayerLstmCube::C0_BYTES);
        Expect(a2 * inBytes <= SingleLayerLstmCube::CAP_L0A, label);
        Expect(bL0 * inBytes <= SingleLayerLstmCube::CAP_L0B, label);
        /* THE BYTE CAP AND THE FILL BOUND ARE TWO DIFFERENT ASSERTIONS, AND BOTH ARE MADE. At
         * 2-byte operands phase A raises AICORE error 171 ("multi-bit ECC error when fixpipe reads
         * L0C") -- or silently answers wrong -- at (m, H) pairs that sit far inside the byte cap,
         * and runs clean at others that sit at its very edge. The sweep behind that is in
         * SingleLayerLstmBudget::L0cFillFits. It is asserted here rather than left as a comment
         * because the boundary is NOT a footprint: a later change that widens it because "L0C is
         * fp32 and should not care" fails this line. */
        Expect(cc * 4U <= SingleLayerLstmCube::CAP_L0C, label);
        Expect(SingleLayerLstmBudget::L0cFillFits(m, s.h, inBytes), label);
        Expect(l1 <= SingleLayerLstmCube::CAP_L1, label);
        Expect(ub <= SingleLayerLstmCube::CAP_UB, label);

        // Phase B, read off the layout object the kernel itself builds. Fp32 at every dtype.
        const SingleLayerLstmFwd::Layout L(s.b, s.h, s.t, mBlk, inBytes);
        /* ONE K SLICE against L0A / L0B, the WHOLE tiles against L1 -- phase B blocks its K axis the
         * way phase A above blocks its own. Asserting aElems / bElems here instead would be
         * asserting the very ceiling the blocking removes. */
        Expect(L.aL0Elems * 4U <= SingleLayerLstmCube::CAP_L0A, label);
        Expect(L.bL0Elems * 4U <= SingleLayerLstmCube::CAP_L0B, label);
        Expect(L.kChunk != 0 && L.kBlocks != 0, label);
        Expect(L.kChunk <= s.h && L.kChunk * L.kBlocks >= s.h, label); // the blocks cover K exactly once
        /* Every block boundary below H is a whole number of 512-byte fractals, which is SplitBK's
         * load unit; only the LAST block may be short. */
        Expect(L.kBlocks == 1 || L.kChunk % SingleLayerLstmCube::CUBE_BLOCK == 0, label);
        /* FOUR L0C TILES, NOT ONE. The Layout allocates cOff[0..3], so asserting cElems alone covers
         * a quarter of the footprint -- and while W_hh^T was resident the L0A cap happened to be the
         * same bound, which is exactly how an under-count survives until something else moves. */
        Expect(SingleLayerLstmBudget::GATES * L.cElems * 4U <= SingleLayerLstmCube::CAP_L0C, label);
        Expect(L.l1Bytes <= SingleLayerLstmCube::CAP_L1, label);
        Expect(L.ubBytes <= SingleLayerLstmCube::CAP_UB, label);
        /* EVERY SHAPE HERE KEEPS THE RESIDENT ARM, and this line is the regression guard for the
         * streaming change. These are the measured shapes, all at hidden_size <= 128; if one of them
         * ever started re-reading W_hh^T from GM per timestep the numbers would still be right and
         * the operator would simply be slower -- which is the failure a test has to catch, because
         * nothing downstream would. */
        Expect(L.stream == 0 && L.bTileK == s.h, label);
    }
}

/* The refusals. Each of these must come back false, because clamping instead would either overflow a
 * buffer on chip (no diagnostic at all) or make the kernel's addressing wrong. */
void CheckRefusals()
{
    uint32_t a = 0;
    uint32_t b = 0;

    // I not a multiple of the fractal width: every strided UB copy's row pitch becomes
    // inexpressible in 32-byte blocks.
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 12, 64, 8, 4, &a, &b), "refuse I=12 at fp32");
    /* THE I RULE MOVES WITH THE DTYPE AND THE H RULE DOES NOT. I=24 is 3 fp32 fractals and one and a
     * half narrow ones, so it is legal at 4 bytes and illegal at 2. H=24 is legal at both, because
     * hidden_size is bounded by phase B and the epilogue, which are fp32 whatever the caller sent.
     * Checking only one width would leave either half of that free to be wrong. */
    Expect(SingleLayerLstmBudget::PickProjTiling(8, 24, 64, 8, 4, &a, &b), "accept I=24 at fp32");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 24, 64, 8, 2, &a, &b), "refuse I=24 at fp16/bf16");
    Expect(SingleLayerLstmBudget::PickProjTiling(8, 32, 24, 8, 2, &a, &b), "accept H=24 at fp16/bf16");
    // H below the fp32 fractal width, at every dtype.
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 12, 8, 4, &a, &b), "refuse H=12 at fp32");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 12, 8, 2, &a, &b), "refuse H=12 at fp16/bf16");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(64, 12, 8, 8, 4), "refuse H=12 in the recurrence");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(64, 12, 8, 8, 2), "refuse H=12 in the recurrence at fp16/bf16");
    /* A STRIPE DOES NOT HAVE TO DIVIDE THE BATCH, and asking it to was what refused every batch with
     * no small divisor. What must still divide is the CLUSTER's block -- PickRowsPerBlock's answer,
     * checked at the tiling -- while the on-chip stripe only has to fit and to stay inside the
     * batch. A stripe wider than the batch is the one arrangement that is still nonsense. */
    Expect(SingleLayerLstmBudget::RecurrenceFits(65, 64, 8, 8, 4), "a stripe need not divide the batch");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(8, 64, 8, 16, 4), "refuse a stripe wider than the batch");
    /* WHERE 176 STILL IS, AND WHAT IT IS THE BOUNDARY OF NOW. It used to be L0B: one gate's whole
     * [H, H] fp32 tile had to fit 64 KB, which is 128 exactly. Phase B then blocked K
     * (SingleLayerLstmFwd::PickKChunk), so L0B holds a SLICE, and what was left was the L1 RESIDENCY
     * of all four whole tiles for the sequence -- 4 * H * CeilAlign(H, 16) * 4 against 512 KB, i.e.
     * 176. That number has NOT moved and is not supposed to: it is still exactly where W_hh^T stops
     * fitting L1. What changed is the consequence. Above it the weight is STREAMED -- re-read from GM
     * one k block at a time, every timestep -- instead of the shape being refused.
     *
     * SO THE ASSERTION IS ON `stream`, NOT ON ACCEPTANCE. Testing acceptance alone could be satisfied
     * by a residency that silently overflowed L1, and testing `stream` alone would not notice a
     * resident shape that had stopped being accepted. Both halves are stated at both widths, because
     * the tiles hold W_hh^T, which phase B keeps in fp32 so that h_{t-1} is never rounded -- so the
     * boundary is at 176 for fp32, fp16 and bf16 alike, and a kernel that fed the cube narrow
     * operands would differ here. */
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 176, 8, 16, 4), "accept H=176: L0B takes one K slice");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 176, 8, 16, 2), "accept H=176 at fp16/bf16 as well");
    Expect(SingleLayerLstmFwd::Layout(16, 176, 8, 16, 4).stream == 0, "H=176 keeps W_hh^T resident");
    Expect(SingleLayerLstmFwd::Layout(16, 176, 8, 16, 2).stream == 0, "H=176 keeps it resident at fp16/bf16");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 184, 8, 16, 4), "accept H=184 by streaming W_hh^T");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 184, 8, 16, 2), "accept H=184 at fp16/bf16 as well");
    Expect(SingleLayerLstmFwd::Layout(16, 184, 8, 16, 4).stream == 1, "H=184 is where residency stops");
    Expect(SingleLayerLstmFwd::Layout(16, 184, 8, 16, 2).stream == 1, "H=184 stops being resident at fp16/bf16");
    /* THE STREAMED TILE IS ONE K BLOCK, AND ITS EXTENTS ARE WHAT THE KERNEL ADDRESSES. `bTileK` is
     * the parent height SplitBK derives the column-block stride from, so a Layout that streamed but
     * left bTileK at hid would read the wrong column block -- silently, since every address involved
     * is inside the tile. */
    {
        const SingleLayerLstmFwd::Layout S(16, 184, 8, 16, 4);
        Expect(S.bTileK == S.kChunk && S.kChunk < S.hid, "streamed tile is one k block");
        Expect(S.bElems == SingleLayerLstmCube::CeilDiv(S.n, SingleLayerLstmFwd::C0F) *
                               SingleLayerLstmCube::CeilAlign(S.kChunk, SingleLayerLstmCube::CUBE_BLOCK) *
                               SingleLayerLstmFwd::C0F,
               "streamed bElems is [kChunk, H]");
        Expect(S.l1Bytes <= SingleLayerLstmCube::CAP_L1, "the streamed L1 footprint fits");
    }
    /* H = 1024 IS STILL REFUSED, AND NO LONGER BY L1. Streaming removes the weight from L1, and what
     * is left holding the recurrence down is the epilogue's fifteen fp32 UB planes: at one row per
     * AIV they are 15 * 1024 * 4 = 60 KB, and the stripe here carries eight. Naming which buffer
     * refuses is the whole value of the line -- "still false" would pass even if the reason had
     * become an overflow. */
    Expect(!SingleLayerLstmBudget::RecurrenceFits(16, 1024, 8, 16, 4), "refuse H=1024 at a 16-row stripe: UB");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(16, 1024, 8, 16, 2), "refuse H=1024 at fp16/bf16 as well");
    Expect(SingleLayerLstmFwd::Layout(16, 1024, 8, 16, 4).ubBytes > SingleLayerLstmCube::CAP_UB,
           "and it is UB, not L1, that refuses it");
    Expect(SingleLayerLstmFwd::Layout(16, 1024, 8, 16, 4).l1Bytes <= SingleLayerLstmCube::CAP_L1,
           "the streamed L1 footprint at H=1024 fits");
    /* A NARROWER STRIPE IS WHAT MAKES H = 1024 RUN, which is the shape of every census row this
     * change opens: two rows on chip, one per AIV. */
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 1024, 8, 2, 4), "accept H=1024 at a 2-row stripe");
    Expect(SingleLayerLstmBudget::RecurrenceFits(16, 1024, 8, 2, 2), "accept H=1024 at fp16/bf16 too");
    /* THE A TILE'S OWN FLOOR, WHICH IS ALSO THE OVERFLOW GUARD. [m, H] fp32 at the minimum 16 aligned
     * rows is 64*H bytes, so no hidden_size past CAP_L1/64 can hold it at any stripe -- and refusing
     * there is what keeps the [H, H] figure below uint32's range, where it would wrap to zero and
     * read as fitting. */
    Expect(!SingleLayerLstmBudget::RecurrenceFits(16, 8200, 8, 2, 4), "refuse H past the A tile's own floor");
    Expect(!SingleLayerLstmBudget::RecurrenceFits(16, 65536, 8, 2, 4), "refuse H where [H,H] would wrap uint32");
    // Zero extents.
    Expect(!SingleLayerLstmBudget::PickProjTiling(0, 32, 64, 8, 4, &a, &b), "refuse mBlk=0");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 64, 0, 4, &a, &b), "refuse T=0");
    Expect(!SingleLayerLstmBudget::PickProjTiling(8, 32, 64, 8, 0, &a, &b), "refuse inBytes=0");

    /* The fill bound in action, on the shape that first exposed it. At T=448 B=8 I=16 H=64 both
     * widths would pick the SAME chunk from the L0A rule -- tChunk 448, m 896, a 224 KB L0C tile --
     * and on device only the narrow one faults. So the narrow arm must come back smaller, and
     * "matching what fp32 chose" is not the rule; L0cFillFits is. */
    uint32_t tc32 = 0, kc32 = 0, tc16 = 0, kc16 = 0;
    Expect(SingleLayerLstmBudget::PickProjTiling(2, 16, 64, 448, 4, &tc32, &kc32), "T=448 I=16 fp32 tiles");
    Expect(SingleLayerLstmBudget::PickProjTiling(2, 16, 64, 448, 2, &tc16, &kc16), "T=448 I=16 fp16 tiles");
    Expect(tc32 == 448, "fp32 takes the whole time axis in one pass here");
    Expect(SingleLayerLstmBudget::L0cFillFits(tc16 * 2, 64, 2), "fp16 stays inside the measured fill bound");

    /* THE FILL BOUND IS NOT A FOOTPRINT, AND THESE TWO LINES ARE WHY IT CANNOT BE ONE. Both tiles
     * are the same 131072 bytes of L0C; on device (m=1024, H=32) is clean over seven runs and
     * (m=512, H=64) faults or answers wrong on all three. A capacity threshold admits both or
     * neither. */
    Expect(SingleLayerLstmBudget::L0cFillFits(1024, 32, 2), "m=1024 H=32 is measured clean");
    Expect(!SingleLayerLstmBudget::L0cFillFits(512, 64, 2), "m=512 H=64 is measured broken");
    /* And the width really is the discriminator: the same tile at fp32 is clean and must stay
     * available. */
    Expect(SingleLayerLstmBudget::L0cFillFits(512, 64, 4), "fp32 keeps the tile the narrow widths lose");
}

/* The degenerate batches -- no divisor in [2, MAX_CLUSTERS], so ONE cluster owns everything -- are
 * the shapes the stripe exists for. Every one of them was refused while the footprint followed the
 * ownership, at hidden sizes the recurrence has no trouble with at a neighbouring batch.
 *
 * THE FIRST ASSERTION IS THE ONE THAT MATTERS: the stripe a fitting block gets back is the block
 * itself, so this change is inert wherever it was not needed and no accepted shape can become
 * refused. The rest is that the degenerate batches now come back with something. */
void CheckRowStripe()
{
    struct Case {
        uint32_t b, i, h, t, inBytes;
    };
    // B, padded I, padded H, T, element width -- the five census rows PickRowsPerBlock degenerates on.
    const Case DEGENERATE[] = {
        {1009, 64, 64, 1, 2}, {635, 112, 72, 1, 4}, {163, 32, 120, 1, 4},
        {914, 16, 16, 2, 4},  {799, 56, 24, 1, 4},
    };
    for (const Case& c : DEGENERATE) {
        char label[160];
        const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(c.b, SingleLayerLstmBudget::MAX_CLUSTERS);
        uint32_t tc = 0;
        uint32_t kc = 0;
        const uint32_t s = SingleLayerLstmBudget::PickRowStripe(c.b, mBlk, c.i, c.h, c.t, c.inBytes, &tc, &kc);
        std::snprintf(label, sizeof(label), "stripe at B=%u I=%u H=%u T=%u w=%u (mBlk=%u -> %u)", c.b, c.i, c.h, c.t,
                      c.inBytes, mBlk, s);
        Expect(s >= 2 && s <= mBlk, label);
        Expect(tc != 0 && kc != 0, label);
        /* Both phases, at the value that was returned -- the point of picking it once. */
        Expect(SingleLayerLstmBudget::RecurrenceFits(c.b, c.h, c.t, s, c.inBytes), label);
        uint32_t tc2 = 0;
        uint32_t kc2 = 0;
        Expect(SingleLayerLstmBudget::PickProjTiling(s, c.i, c.h, c.t, c.inBytes, &tc2, &kc2), label);
    }

    /* Where the whole block already fits, the stripe IS the block and the chunks are unchanged. That
     * is what makes the striping inert on every shape that ran before it existed. */
    for (const Shape& sh : SHAPES) {
        for (uint32_t inBytes : IN_BYTES) {
            if (sh.i % (SingleLayerLstmCube::C0_BYTES / inBytes) != 0) {
                continue; // refused on input_size at this width; nothing to compare
            }
            const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(sh.b, SingleLayerLstmBudget::MAX_CLUSTERS);
            uint32_t tcOld = 0;
            uint32_t kcOld = 0;
            uint32_t tcNew = 0;
            uint32_t kcNew = 0;
            const bool old = SingleLayerLstmBudget::RecurrenceFits(sh.b, sh.h, sh.t, mBlk, inBytes) &&
                             SingleLayerLstmBudget::PickProjTiling(mBlk, sh.i, sh.h, sh.t, inBytes, &tcOld, &kcOld);
            const uint32_t s =
                SingleLayerLstmBudget::PickRowStripe(sh.b, mBlk, sh.i, sh.h, sh.t, inBytes, &tcNew, &kcNew);
            char label[160];
            std::snprintf(label, sizeof(label), "inert at T=%u B=%u I=%u H=%u w=%u", sh.t, sh.b, sh.i, sh.h, inBytes);
            if (!old) {
                continue;
            }
            Expect(s == mBlk && tcNew == tcOld && kcNew == kcOld, label);
        }
    }
}

/* The T == 1 fast path. What this checks is not "it accepts more" -- that is a census question --
 * but the three properties a caller of PickFusedRowStripe is entitled to:
 *
 *   1. WHAT COMES BACK FITS. Every extent the kernel then builds (the [m, I+H] A tile and the
 *      per-block B tile in L1, one k slice of each in L0A/L0B, the [m, H] L0C tile, and the
 *      epilogue's UB planes) is re-derived here from the returned stripe and block and compared
 *      against the capacities, because an on-chip overflow has no error message at all.
 *   2. THE K BLOCK IS ADDRESSABLE. It must be a multiple of c0 -- the A tile's column blocks are
 *      c0 wide and a boundary inside one is not expressible -- while NOT being required to divide
 *      I+H, which is the one rule this path relaxes and the reason it accepts anything at all at
 *      I=2064 H=4104.
 *   3. IT NEVER NARROWS THE OPERATOR. A T == 1 shape the persistent path accepts must be accepted
 *      here too, or putting the fused attempt FIRST in tiling would turn accepted shapes into
 *      refusals -- the one outcome this whole step is not allowed to produce.
 *
 * The arithmetic below is deliberately in uint64_t: this path is reached at hidden_size 4104 and
 * input_size 4104, where the same products in uint32_t wrap -- and a wrapped product compares SMALL,
 * so the check would pass exactly the shape it exists to catch. */
void CheckFused()
{
    struct Case {
        uint32_t b, i, h, inBytes;
    };
    /* Census rows the persistent path refuses at T=1 and this one takes: hidden sizes far past the
     * 176 that W_hh^T residency imposes, including several where I+H has no usable divisor. */
    const Case GAINED[] = {
        {256, 128, 256, 2}, {512, 256, 512, 4}, {1024, 512, 1024, 2}, {64, 64, 264, 2},
        {257, 128, 256, 2}, {513, 256, 520, 4}, {16384, 4104, 512, 4}, {3, 848, 616, 4},
        {2, 1264, 576, 2},
    };
    /* Census rows only the N block reaches: the bias table, L0B, L0C and the epilogue's UB planes
     * all bound the SAME N, so these are the shapes where that one axis had to be cut -- and the
     * widest of them need the [m, I+H] A tile streamed as well, which no N block can do for them. */
    const Case WIDE[] = {
        {1025, 528, 1032, 2},  {1025, 2056, 1032, 4}, {2049, 1040, 2056, 2}, {513, 2064, 4104, 2},
        {16384, 40, 4096, 4},  {8192, 48, 8192, 2},   {2, 16384, 4096, 4},   {8, 8192, 16384, 2},
    };
    /* `nWide` and `aStream` come BACK from the picker, so every extent below is re-derived from the
     * arrangement the kernel will actually run rather than from the shape. Checking them against
     * `c.h` and a resident tile would be checking a kernel nobody launches. */
    const Case* const SETS[] = {GAINED, WIDE};
    const size_t COUNTS[] = {sizeof(GAINED) / sizeof(Case), sizeof(WIDE) / sizeof(Case)};
    for (size_t seti = 0; seti < 2; ++seti) {
        for (size_t ci = 0; ci < COUNTS[seti]; ++ci) {
            const Case& c = SETS[seti][ci];
            char label[224];
            const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(c.b, SingleLayerLstmBudget::MAX_CLUSTERS);
            uint32_t kc = 0;
            uint32_t nw = 0;
            uint32_t as = 0;
            const uint32_t s = SingleLayerLstmBudget::PickFusedRowStripe(c.b, mBlk, c.i, c.h, c.inBytes, &kc, &nw, &as);
            std::snprintf(label, sizeof(label),
                          "fused B=%u I=%u H=%u w=%u (mBlk=%u -> stripe=%u kChunk=%u nWide=%u aStream=%u)", c.b, c.i,
                          c.h, c.inBytes, mBlk, s, kc, nw, as);
            Expect(s != 0 && s <= mBlk && kc != 0 && nw != 0, label);
            if (s == 0 || kc == 0 || nw == 0) {
                continue;
            }
            const uint32_t c0 = SingleLayerLstmCube::C0_BYTES / c.inBytes;
            Expect(kc % c0 == 0, label);
            /* An N block is addressable on the same granularity hidden_size itself is: the bias
             * slice's GM read states its length in 32-byte blocks, and the fp32 UB planes are
             * gathered one row per block. */
            Expect(nw % SingleLayerLstmFwd::C0F == 0 && nw <= c.h, label);
            /* THE 4 KB BIAS TABLE IS UNMOVED. What changed is the WIDTH asked of it: one N block of
             * a gate's row, never the whole row. This is the assertion that catches a block picked
             * too wide -- which on device was a 507015. */
            Expect(SingleLayerLstmCube::BtFits(nw), label);

            const uint32_t kFull = c.i + c.h;
            const uint32_t mAl = SingleLayerLstmCube::CeilAlign(s, SingleLayerLstmCube::CUBE_BLOCK);
            const uint64_t aL0 = static_cast<uint64_t>(SingleLayerLstmCube::CeilDiv(kc, c0)) * mAl * c0 * c.inBytes;
            const uint64_t bL0 = static_cast<uint64_t>(SingleLayerLstmCube::CeilDiv(nw, c0)) *
                                 SingleLayerLstmCube::CeilAlign(kc, SingleLayerLstmCube::CUBE_BLOCK) * c0 * c.inBytes;
            const uint64_t cL0 = static_cast<uint64_t>(mAl) *
                                 SingleLayerLstmCube::CeilAlign(nw, SingleLayerLstmCube::CUBE_BLOCK) * sizeof(float);
            /* The L1 A tile is the whole [m, I+H] when resident and ONE k block of it when streamed
             * -- and the streamed extent IS the L0A slice, which is why that arm needs no second
             * number. */
            const uint64_t a1 =
                (as != 0) ? aL0
                          : static_cast<uint64_t>(SingleLayerLstmCube::CeilDiv(kFull, c0)) * mAl * c0 * c.inBytes;
            const uint64_t bias = static_cast<uint64_t>(SingleLayerLstmCube::BtElems(nw)) * sizeof(float);
            Expect(aL0 <= SingleLayerLstmCube::CAP_L0A, label);
            Expect(bL0 <= SingleLayerLstmCube::CAP_L0B, label);
            Expect(cL0 <= SingleLayerLstmCube::CAP_L0C, label);
            /* Same Fixpipe, same L0C, so the same fill bound -- asked at (stripe, nWide), because
             * THAT is the tile the Mmad fills and the Fixpipe drains. The predicate is untouched;
             * applying it to the real tile is the whole point of the block. */
            Expect(SingleLayerLstmBudget::L0cFillFits(s, nw, c.inBytes), label);
            Expect(a1 + bL0 + bias <= SingleLayerLstmCube::CAP_L1, label);
            Expect(SingleLayerLstmBudget::FusedEpilogueFits(c.b, c.h, s, c.inBytes, nw), label);
        }
    }

    /* THE BIAS TABLE, AT ITS EXACT EDGE -- AND THE EDGE IS ON `nWide`, NOT ON hidden_size. 4 KB holds
     * one gate's row of 1024 floats, so an N BLOCK stops at 1024; hidden_size no longer does, because
     * the blocks are disjoint column ranges of that row and each is loaded on its own. This block
     * used to assert that H = 1032 is REFUSED, and retiring that assertion is exactly what the N
     * block buys: the table's capacity is untouched, the shape was made to fit it.
     *
     * BOTH DIRECTIONS ARE STILL ASSERTED, because the interesting failure was never "1032 is
     * refused" -- it is a block one value too WIDE, which is what faulted 507015 before BtFits
     * existed. */
    {
        uint32_t kcOk = 0;
        uint32_t kc32 = 0;
        uint32_t nwOk = 0;
        uint32_t nw32 = 0;
        uint32_t asOk = 0;
        uint32_t as32 = 0;
        Expect(SingleLayerLstmBudget::PickFusedRowStripe(1024, 64, 512, 1024, 2, &kcOk, &nwOk, &asOk) != 0,
               "H=1024 is the last hidden_size the 4 KB bias table holds in ONE block and must be ACCEPTED");
        Expect(nwOk == 1024, "H=1024 must still be taken in a SINGLE full-width block");
        Expect(SingleLayerLstmBudget::PickFusedRowStripe(1025, 205, 528, 1032, 2, &kc32, &nw32, &as32) != 0,
               "H=1032 must now be ACCEPTED, in N blocks -- it is census row 22");
        Expect(nw32 != 0 && nw32 < 1032 && SingleLayerLstmCube::BtFits(nw32),
               "H=1032 must come back BLOCKED, at a width the 4 KB table holds");
        Expect(SingleLayerLstmCube::BtFits(1024) && !SingleLayerLstmCube::BtFits(1032), "BtFits edge");
        Expect(SingleLayerLstmBudget::PickFusedNWide(1024, 1024, 2, 4) == 1024, "the widest block is 1024 at fp32");
        Expect(SingleLayerLstmBudget::PickFusedNWide(4096, 16384, 2, 4) <= 1024, "no block may exceed the table");
    }

    /* Never narrower than the path it is tried before -- AND IT MUST STILL TAKE IT THE SAME WAY.
     * Everything the persistent path accepts at T == 1 is a shape the FULL-WIDTH, RESIDENT arm
     * already took, so pass two of the search must not be what answers here. If it were, a row that
     * runs today would be running a different tiling tomorrow, at a different stripe and therefore a
     * different drain partition and different numbers. That is the inertness claim, as an
     * assertion. */
    for (const Shape& sh : SHAPES) {
        for (uint32_t inBytes : IN_BYTES) {
            if (sh.i % (SingleLayerLstmCube::C0_BYTES / inBytes) != 0) {
                continue; // refused on input_size at this width, by both paths
            }
            const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(sh.b, SingleLayerLstmBudget::MAX_CLUSTERS);
            uint32_t tc = 0;
            uint32_t kc = 0;
            if (SingleLayerLstmBudget::PickRowStripe(sh.b, mBlk, sh.i, sh.h, 1U, inBytes, &tc, &kc) == 0) {
                continue; // the persistent path declines it too; nothing is being taken away
            }
            uint32_t kcF = 0;
            uint32_t nwF = 0;
            uint32_t asF = 0;
            char label[176];
            std::snprintf(label, sizeof(label), "fused must not narrow: B=%u I=%u H=%u w=%u", sh.b, sh.i, sh.h,
                          inBytes);
            Expect(SingleLayerLstmBudget::PickFusedRowStripe(sh.b, mBlk, sh.i, sh.h, inBytes, &kcF, &nwF, &asF) != 0,
                   label);
            Expect(nwF == sh.h && asF == 0, label);
        }
    }
}

/* The row split has to be total, and it has to COVER: for EVERY batch in range the picker must return
 * an mBlk that leaves the cluster count within bounds, that reaches every row, and that leaves no
 * cluster empty. It no longer has to divide -- the last cluster may own fewer rows and sizes its own
 * extents from SingleLayerLstmFwd::RowsOfBlock -- so what is checked is the three properties the
 * kernel's indexing actually rests on. A batch it cannot split is a shape the operator refuses, and
 * SingleLayerLstmSupports() in op_api asks this same picker before choosing the node -- so a hole here
 * becomes an aclnnLSTM call that dies at launch instead of falling back. */
void CheckRowSplit()
{
    for (uint32_t batch = 1; batch <= 4200; ++batch) {
        const uint32_t mBlk = SingleLayerLstmFwd::PickRowsPerBlock(batch, SingleLayerLstmBudget::MAX_CLUSTERS);
        char label[80];
        std::snprintf(label, sizeof(label), "row split at B=%u", batch);
        Expect(mBlk != 0, label);
        if (mBlk == 0) {
            continue;
        }
        const uint32_t blocks = SingleLayerLstmCube::CeilDiv(batch, mBlk);
        Expect(blocks <= SingleLayerLstmBudget::MAX_CLUSTERS, label);
        Expect(blocks * mBlk >= batch, label);          // every row is owned
        Expect((blocks - 1) * mBlk < batch, label);     // ... and no cluster owns none
        /* Every cluster's own row count, as the kernel derives it, sums back to the batch. */
        uint32_t sum = 0;
        for (uint32_t k = 0; k < blocks; ++k) {
            const uint32_t rows = SingleLayerLstmFwd::RowsOfBlock(batch, mBlk, k * mBlk);
            Expect(rows != 0 && rows <= mBlk, label);
            sum += rows;
        }
        Expect(sum == batch, label);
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

TEST_F(SingleLayerLstmBudgetTest, degenerate_batches_get_a_stripe_and_fitting_ones_are_untouched)
{
    CheckRowStripe();
}

TEST_F(SingleLayerLstmBudgetTest, t1_fused_tilings_fit_and_never_narrow_the_operator) { CheckFused(); }
