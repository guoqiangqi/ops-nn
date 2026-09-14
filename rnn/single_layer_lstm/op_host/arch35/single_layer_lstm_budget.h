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
 * \file single_layer_lstm_budget.h
 * \brief Host-side on-chip budget for the SingleLayerLstm operator: the time chunk and the K block of phase A,
 *        and the feasibility test for phase B.
 *
 * Its own header so SingleLayerLstmTilingFunc and the host-side unit test call THE SAME function. A tiling that
 * hands back a chunk one step too large overflows L0A/L0B/L0C on chip with no error anywhere -- so
 * "it looked right" is not an acceptable level of assurance for this arithmetic.
 *
 * Plain C++ (single_layer_lstm_layout.h -> onchip_budget.h, no AscendC), so it builds under g++ with op_host.
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_BUDGET_H
#define OPS_RNN_SINGLE_LAYER_LSTM_BUDGET_H

#include "../../op_kernel/arch35/single_layer_lstm_layout.h"

namespace SingleLayerLstmBudget {

constexpr uint32_t GATES = 4;

/* Upper bound on clusters. ascend950 has 36 AIC, so this leaves parallelism on the table on
 * purpose: a 32-cluster MIX configuration has been observed to hang intermittently on real
 * hardware, reproduced with two unrelated kernels, and the cause is not diagnosed. A hung device
 * needs a reset, so the bound stays where the observed configurations are stable. Raise it only
 * together with a diagnosis of that hang -- not because the part has more cores. */
constexpr uint32_t MAX_CLUSTERS = 16;

/* ---------------------------------------------------------------------------------------------
 * THE L0C FILL BOUND AT 2-BYTE OPERANDS. IT IS NOT A BYTE BUDGET, AND A BYTE BUDGET CANNOT EXPRESS
 * IT -- that is the measurement, not an opinion.
 *
 * WHAT GOES WRONG. Phase A drives one Mmad of [m, kChunk] x [kChunk, H] into an L0C tile of
 * CeilAlign(m, 16) x CeilAlign(H, 16) floats and then Fixpipes that tile to UB
 * (SingleLayerLstmCube::DrainToUB). Past a boundary in (m, H) the drain reads L0C words the Mmad
 * never wrote. About half the launches then raise AICORE error 171, "a multi-bit ECC error occurs
 * when fixpipe reads L0C" (subErrType 0x4), followed by 507015 on the vector side; the other half
 * raise nothing and return a WRONG answer. At 2-byte operands the wrong answers are O(1) against
 * outputs bounded by 1, so they are not a precision story.
 *
 * THE DISCRIMINATOR IS THE OPERAND WIDTH, NOT THE FOOTPRINT. L0C is fp32 whatever the cube was fed,
 * yet every fp32 control at a faulting 2-byte point is clean, to the last bit of a CPU fp32 leg:
 *
 *     (m, H)        2-byte                          fp32
 *     512,  64      3 of 3 fault or answer wrong    clean
 *     512,  48      wrong (relmax 1.98)             clean
 *     256, 128      507015                          clean
 *    1280,  16      507015                          clean
 *    2048,  16      507015                          clean
 *
 * (the fp32 arm runs at input_size 8 where noted, because at 4-byte elements L0A is what caps m
 * otherwise; the L0C tile -- which is fp32 on both arms -- is the same one either way. fp32 was
 * also run at m = 2048 H = 32, i.e. CAP_L0C to the byte, and is clean there too.)
 *
 * fp16 and bf16 behave identically ((512, 64) faults at both), so this is width, not format.
 *
 * THE SWEEP. One shape per process with a timeout, B = 1 so that mStripe = 1 and m is the timestep
 * count exactly, I = 16, bf16 unless stated, scored against a CPU fp32 leg fed the SAME snapped
 * inputs. A clean point scores relmax 3e-3 .. 6e-3 (bf16 rounding); a broken one faults or scores
 * 0.75 .. 2.0. There is no middle ground except at the boundary itself, where the SAME shape
 * alternates -- (448, 64) scored 1.06, then 0.033, then clean four times running, which is what
 * reading never-written memory looks like and is why the single-run points below are only ever used
 * as upper bounds on what is safe.
 *
 *     nb   H     largest CLEAN m (runs)     smallest FAULTING m (runs)
 *      1    8    --                         1280 (1 wrong), 2048 (1 fault)
 *      1   16    1184 (1), 1152 (4 of 4)    1216, 1280, 1536, 2048 (all fault)
 *      2   32    1024 (7 of 7)              none reachable under the cap
 *      3   48    448 (4 of 4), 336 (1)      480 (2 of 4), 512 (1 wrong), 672 (1 fault)
 *      4   64    416 (4 of 4), 256 (1)      448 (2 of 6), 512 (3 of 3)
 *      5   80    288 (4 of 4)               320 (1 wrong), 400 (1 fault)
 *      6   96    288 (1), 160 (1)           320 (1 wrong)
 *      7  112    224 (1)                    none measured
 *      8  128    192 (1), 128 (1)           224 (1 wrong), 256 (1 fault)
 *     11  176    144 (1), 80 (1)            none measured
 *
 * (nb is CeilDiv(H, 16), the tile's column blocks. H = 24 at m = 1024 and H = 32 at I = 32 and at
 * T = 2048 were run as well and behave as their nb says, so the axis is the tile, not hidden_size.)
 *
 * WHY NO BYTE CAP CAN CARRY THIS. nb = 2 is CLEAN at 131072 bytes (m = 1024, H = 32, seven runs,
 * across two dtypes, two input sizes and two chunk counts) while nb = 1 FAULTS at 77824 (m = 1216,
 * H = 16) and nb = 3 FAULTS at 98304 (m = 512, H = 48). A threshold in bytes that admits the first
 * admits both of the others. `cElems * 4 <= CAP_L0C / 2` -- the rule this replaces -- is the same
 * mistake one notch tighter: it is what let every shape in the table above be chosen in the first
 * place, because PickProjTiling takes the LARGEST chunk the budget allows, so a cap that is not the
 * real boundary puts every shape exactly on the wrong side of it.
 *
 * WHAT THE TWO TERMS ARE. Read as a ceiling on m the sweep has two regimes, and they are NOT the
 * same constraint seen twice:
 *   - at nb = 1 the ceiling is on m ALONE, at about 1200 rows, and it is nowhere near the tile's
 *     bytes (76 KB). nb = 2 never reaches any ceiling: the byte cap stops it at m = 1024 first, and
 *     it is clean there, so all that is known about nb = 2 is that it is NOT tighter than nb = 1;
 *   - at nb >= 3 the ceiling falls roughly as 1/nb and reaches m = 192 by nb = 8, far below it.
 * So the predicate is two bounds, each conservative against its own measurements:
 *   (1) mb <= 64, i.e. m <= 1024. The first fault at nb = 1 is at 1216, and 1152 and 1184 are
 *       clean, so this keeps two 16-row steps of margin.
 *   (2) at nb >= 3, mb * nb <= 64. That admits m <= 336 at nb = 3, 256 at nb = 4, 192 at nb = 5,
 *       160 at nb = 6, 128 at nb = 8 and 80 at nb = 11 -- at most 70% of the first faulting m at
 *       every measured nb, and every one of those ceilings was itself run clean.
 *
 * IT IS NOT A FIT AND MUST NOT BE READ AS ONE. Clean and faulting points OVERLAP in every product
 * of the two axes that was tried (mb*nb: clean at 104 for nb = 4, faulting at 96 for nb = 3), so no
 * curve separates them and this is an envelope UNDER all of them. Widening it needs new points on
 * the card, several runs each, not a tidier formula.
 *
 * THIS SUBSUMES THE OLD HALVING COMPLETELY, which is why `capL0C` below is back to CAP_L0C for
 * every width. `cElems * 4 <= CAP_L0C / 2` is mb * nb <= 128; (1) gives mb <= 64 and (2) gives
 * mb * nb <= 64, so the new predicate is at least as tight at every nb -- equal at nb = 2, strictly
 * tighter everywhere else. Keeping the halved cap as well would not change one decision.
 *
 * NO SHAPE CAN BE REFUSED BY THIS THAT WAS ACCEPTED BEFORE. Both callers search downwards and the
 * smallest candidate they reach is mStripe = 2 with tChunk = 1, i.e. mb = 1, which needs only
 * nb <= 64, i.e. hidden_size <= 1024 -- and hidden_size <= 1024 is already required by
 * SingleLayerLstmCube::BtFits on both paths. It costs chunk size, never acceptance.
 *
 * fp32 RETURNS TRUE UNCONDITIONALLY. No fp32 fault was observed at any footprint, including
 * CAP_L0C exactly; refusing there would refuse shapes that run.
 * ------------------------------------------------------------------------------------------- */
inline bool L0cFillFits(uint32_t m, uint32_t hid, uint32_t inBytes)
{
    if (m == 0 || hid == 0) {
        return false;
    }
    if (inBytes >= sizeof(float)) {
        return true;
    }
    const uint32_t mb = SingleLayerLstmCube::CeilDiv(m, SingleLayerLstmCube::CUBE_BLOCK);   // M fractal rows
    const uint32_t nb = SingleLayerLstmCube::CeilDiv(hid, SingleLayerLstmCube::CUBE_BLOCK); // L0C column blocks
    constexpr uint32_t MAX_M_BLOCKS = 64;
    if (mb > MAX_M_BLOCKS) {
        return false;
    }
    if (nb <= 2) {
        return true;
    }
    /* A DIVISION, NOT `mb * nb <= MAX_M_BLOCKS`. PickFusedTiling reaches hidden_size 16384, where
     * the product overflows uint32 and an overflowed product compares SMALL -- the check would pass
     * the one shape it exists to refuse. Same reason the capacity tests in that function are
     * written this way. */
    return mb <= MAX_M_BLOCKS / nb;
}

/* Phase A computes `igates = x @ w[0:I] + b` for the rows THIS cluster will recur over.
 * Per pass: A = [tChunk*mStripe, kChunk], B = w[k0:k0+kChunk, g*H:(g+1)*H] = [kChunk, H],
 * accumulating over k into one L0C tile [tChunk*mStripe, H], one gate at a time.
 *
 * `mStripe` IS THE ROWS ON CHIP AT ONCE, and it was the rows a cluster OWNS until a batch with no
 * small divisor made those two diverge. This function is why the split had to reach phase A as well:
 * its M is tChunk*mStripe, so an undivided block refuses on L0C no matter how far tChunk and kChunk
 * retreat -- at B=1009 H=8 that tile is 262144 bytes against a 131072 cap even at tChunk=1.
 * SingleLayerLstmBudget::PickRowStripe is what picks the value BOTH phases are then sized by.
 *
 * CHUNKED OVER TIME, NEVER OVER BATCH ROWS. A cluster must end up holding the projection for exactly
 * the rows it will then recur over. Chunking the other way makes phase B read another cluster's
 * bytes, and the single-launch design has no grid barrier to make that safe.
 *
 * K MUST BE BLOCKED TOO, AND THAT IS NOT OPTIONAL. The B operand is [I, H], so at I=256 H=128 it is
 * 128 KB against L0B's 64 KB -- and I is an INPUT dimension, not something the shapes that happen to
 * get tested keep small. A time-only chunking silently refuses (or worse, overflows) every shape
 * with a wide input.
 *
 * PHASE A AND PHASE B DO NOT OCCUPY L1 AT THE SAME TIME, so the budget is the MAX of the two, not
 * their sum: phase A's tiles are dead before phase B loads its resident W_hh^T. Summing them would
 * reject shapes that in fact run.
 *
 * ONE GATE AT A TIME through a single L0C tile and a single UB plane. Four L0C tiles are the phase-B
 * shape, but phase A's M is `tChunk*mStripe` rather than `mStripe`, so four of them exceed 256 KB.
 * Serialising the gates costs a PipeBarrier each and buys back 4x the M range.
 *
 * `inBytes` IS THE CALLER'S ELEMENT WIDTH, AND IT APPLIES TO PHASE A ONLY (see
 * single_layer_lstm_layout.h). It moves three things here, and not all the same way:
 *     C0 = 32 / inBytes    8 -> 16, so input_size's rule goes % 8 -> % 16 and `kChunk` steps by 16
 *     L0A / L0B            the same element count costs half the bytes
 *     L0C                  unchanged in bytes, but capped lower -- see `capL0C` below
 * hidden_size keeps its multiple-of-8 rule: it is the N axis here, and a partial fractal's pad
 * columns are computed and then not drained -- the same arrangement as the bias-table pad and the M
 * pad row MmadM's floor of 2 produces. This function must not tighten it to C0, because phase B
 * (which is fp32 regardless) would still accept the shape and the two would disagree.
 *
 * The kernel's counterpart is SingleLayerLstmProj::Layout<TIn>, which cannot be included here --
 * it reaches kernel_operator.h. THE TWO MUST BE READ TOGETHER: every extent below is that struct's,
 * with `inBytes` where it writes sizeof(TIn).
 *
 * Sets *tChunk and *kChunk and returns true, or returns false -- in which case the caller must
 * REFUSE. Clamping to something that does not fit is the failure this whole file exists to avoid.
 */
inline bool PickProjTiling(uint32_t mStripe, uint32_t inSize, uint32_t hid, uint32_t steps, uint32_t inBytes,
                           uint32_t* tChunk, uint32_t* kChunk, uint32_t nWideIn = 0)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    *tChunk = 0;
    *kChunk = 0;
    if (mStripe == 0 || inSize == 0 || hid == 0 || steps == 0 || inBytes == 0) {
        return false;
    }
    const uint32_t c0 = SingleLayerLstmCube::C0_BYTES / inBytes;
    /* THE N BLOCK, AND IT IS THE SAME ONE THE FUSED PATH ALREADY HAS -- see PickFusedTiling's
     * "FOUR CEILINGS, ONE AXIS". Here it lifts three: the 4 KB bias table (hidden_size <= 1024,
     * measured), the [kChunk, N] L0B tile, and the [m, N] L0C tile with its 2-byte fill bound.
     * `hid` itself is what every caller that does not block N passes, and at that value every
     * expression below is the one that was here. */
    const uint32_t nWide = (nWideIn == 0 || nWideIn > hid) ? hid : nWideIn;
    /* THE BYTE CAP IS THE FULL CAP AT EVERY WIDTH, AND THE 2-BYTE RESTRICTION IS L0cFillFits. An
     * earlier revision halved this cap at 2-byte operands instead. That was a byte threshold fitted
     * to a boundary that is not one -- see the sweep in L0cFillFits, where nb = 2 is clean at
     * 128 KB and nb = 1 faults at 76 KB -- and because this loop takes the LARGEST chunk the budget
     * allows, a cap that is not the real boundary hands back exactly the chunks that fault. The
     * halved cap is strictly weaker than L0cFillFits at every nb, so nothing is lost by dropping it.
     *
     * L0A, L0B, L1 and UB keep the real width. No fault was observed on any of them, and inflating
     * them would refuse shapes that run. */
    const uint32_t capL0C = SingleLayerLstmCube::CAP_L0C;
    /* input_size must be C0-aligned. `kChunk` NEED NOT DIVIDE IT: a multiple of c0 is what the
     * ADDRESSING needs -- the A tile's column blocks are c0 wide and a boundary inside one is not
     * expressible -- and a short LAST block costs nothing, because Mmad's k is honoured exactly and
     * pad lanes do not contribute (the K tail note in cube_helper.h) while the B tile is re-loaded
     * from GM at its own real height. That is the same licence the fused path has always run on, and
     * requiring a divisor here was a REFUSAL, not a safety margin: at I = 1032 the only candidates
     * that are multiples of 8 are 8, 24, 344 and 1032, so a shape whose L0A cannot hold 1032 columns
     * fell all the way to 8 -- 129 k blocks -- while I = 1040 next door ran in one. Worse, it is not
     * monotone in I: I = 1024 (fits in one block) was accepted where I = 1032 was refused.
     * hidden_size is checked against the FP32 fractal, which is phase B's and the epilogue's; see
     * the note above for why it is not raised to c0 here. */
    /* The bias table holds one N BLOCK of a gate's row and is 4 KB (SingleLayerLstmCube::BtFits). It
     * is asked of `nWide` rather than of `hid` for exactly that reason -- blocking N is what lets
     * hidden_size past 1024 on this path, as it already does on the fused one. */
    if (inSize % c0 != 0 || hid % SingleLayerLstmFwd::C0F != 0 || nWide % SingleLayerLstmFwd::C0F != 0 ||
        !SingleLayerLstmCube::BtFits(nWide)) {
        return false;
    }

    /* The bias tile in L1. It is fp32 and it is NOT part of the B tile, and it was missing from this
     * sum until the dtype width made every term here have to be named explicitly: the kernel's
     * SingleLayerLstmProj::Layout takes BtElems(nWide) floats of L1 after the A and B tiles, so a
     * budget without it accepts a shape whose L1 is that much over. It is 512 bytes at H=128 against
     * a 512 KB cap, which is exactly why it survived -- an under-count that only bites at the
     * boundary is the kind this file exists to keep out. */
    const uint32_t biasBytes = SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::BtElems(nWide) * FSZ, SingleLayerLstmCube::C0_BYTES);
    const uint32_t hBlocks = SingleLayerLstmCube::CeilDiv(nWide, c0);

    const uint32_t rows = SingleLayerLstmFwd::SPLIT ? SingleLayerLstmCube::CeilDiv(mStripe, 2) : mStripe; // rows one AIV drains
    /* tChunk must DIVIDE T exactly. The A tile lays row r's timesteps at NZ rows
     * [r*tChunk, r*tChunk + tc), so a short last chunk leaves GAPS between the batch rows -- the M
     * extent stops being tc*mStripe and the Fixpipe split stops matching. Restricting to divisors
     * removes the partial chunk instead of adding a second addressing path for it. */
    for (uint32_t tc = steps; tc >= 1; --tc) {
        if (steps % tc != 0) {
            continue;
        }
        const uint32_t m = tc * mStripe;
        const uint32_t mAl = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK);
        // A: the whole [m, I] stays in L1 for the chunk; only [m, kChunk] goes to L0A per k block.
        const uint32_t a1Elems = SingleLayerLstmCube::CeilDiv(inSize, c0) * mAl * c0;
        const uint32_t cElems = mAl * SingleLayerLstmCube::CeilAlign(nWide, SingleLayerLstmCube::CUBE_BLOCK);
        const uint32_t a1Bytes = SingleLayerLstmCube::CeilAlign(a1Elems * inBytes, SingleLayerLstmCube::C0_BYTES);
        const uint32_t ubBytes = SingleLayerLstmCube::CeilAlign(tc * rows * nWide * FSZ, SingleLayerLstmCube::C0_BYTES) // drained plane
                                 + SingleLayerLstmCube::CeilAlign(GATES * hid * FSZ, SingleLayerLstmCube::C0_BYTES);    // the bias row
        if (cElems * FSZ <= capL0C && L0cFillFits(m, nWide, inBytes) && ubBytes <= SingleLayerLstmCube::CAP_UB &&
            a1Bytes + biasBytes < SingleLayerLstmCube::CAP_L1) {
            /* THE K BLOCK IS SEARCHED PER tChunk, NOT ONCE FOR ALL OF THEM, and that is what the
             * divisor rule used to hide. L0A binds [m, kChunk] and m is tc*mStripe, so the largest
             * legal k block DEPENDS on tc -- picking it against L0B alone and then letting the tc
             * loop discover it does not fit L0A trades away chunk size on the TIME axis to buy it on
             * the K axis, which is the wrong direction: tc is what amortises the per-round handshake.
             * Largest-first on both axes, tc outer, so a shape whose whole K already fitted keeps the
             * (tc, kChunk) it always had. */
            for (uint32_t kb = inSize; kb >= c0; kb -= c0) {
                const uint32_t a2Elems = SingleLayerLstmCube::CeilDiv(kb, c0) * mAl * c0;
                if (a2Elems * inBytes > SingleLayerLstmCube::CAP_L0A) {
                    continue;
                }
                /* L0B AND L1 ARE TWO DIFFERENT COUNTS OF THE SAME TILE, AND THIS FILE USED TO MAKE
                 * ONE DO FOR BOTH. The L1 image is NZ, whose column blocks are c0 wide, so its
                 * footprint rounds N up to c0. L0B is ZN, and the transpose emits CeilDiv(n, 16)
                 * whole 16x16 blocks per k fractal (SingleLayerLstmCube::SplitBK), so ITS footprint
                 * rounds N up to CUBE_BLOCK. At fp32 those differ whenever n % 16 == 8 -- H = 72,
                 * 136, 216, ... -- and the c0 count is then 8 columns SHORT. At 2-byte operands c0
                 * IS CUBE_BLOCK and the two coincide, which is why only fp32 was ever exposed.
                 *
                 * MEASURED, on device, and it is why this is a separate expression rather than a
                 * reuse of `bElems`: at T=2 B=255 I=264 H=72 fp32 the relaxed K search takes
                 * kChunk = 224, whose true L0B is 224 * 80 * 4 = 71680 B against the 64 KB cap while
                 * the c0 count reads 64512 and passes -- 507015, on three separate shapes that share
                 * nothing but that kChunk. The under-count is older than this search; it stayed
                 * latent because the divisor rule kept kChunk too small for the gap to reach the cap.
                 * SingleLayerLstmFwd::L0bSliceElems is the one place that count lives, and phase B
                 * has read it all along. */
                if (SingleLayerLstmFwd::L0bSliceElems(nWide, kb) * inBytes > SingleLayerLstmCube::CAP_L0B) {
                    continue;
                }
                const uint32_t bElems = hBlocks * SingleLayerLstmCube::CeilAlign(kb, SingleLayerLstmCube::CUBE_BLOCK) * c0;
                const uint32_t bBytes = SingleLayerLstmCube::CeilAlign(bElems * inBytes, SingleLayerLstmCube::C0_BYTES);
                if (a1Bytes + bBytes + biasBytes <= SingleLayerLstmCube::CAP_L1) {
                    *tChunk = tc;
                    *kChunk = kb;
                    return true;
                }
            }
        }
        if (tc == 1) {
            break;
        }
    }
    return false;
}

/* Phase B: does the persistent recurrence itself fit? Reads SingleLayerLstmFwd::Layout -- the very object the
 * kernel builds -- rather than re-deriving its extents.
 *
 * THE ON-CHIP EXTENTS DO NOT DEPEND ON `inBytes` AND THE UB FOOTPRINT DOES. Phase B is fp32 for
 * every dtype, so L0A, L0B, L0C and L1 are what they always were. What the narrow dtypes add is
 * in UB: two staging planes for the outputs, and the chunk that widens W_hh^T. `inBytes` is passed
 * to Layout so that L.ubBytes accounts for both.
 *
 * L0A AND L0B ARE CHECKED AGAINST ONE K SLICE, NOT AGAINST THE L1 TILES. Phase B blocks K exactly
 * as phase A does -- SingleLayerLstmFwd::PickKChunk, derived inside the Layout so this function and
 * the kernel cannot end up holding different blocks -- so what the 64 KB caps bind is `aL0Elems` and
 * `bL0Elems`. The [m, H] tile stays resident in L1 and is counted by `l1Bytes`, which is the 512 KB
 * budget and a different one. Reading aElems / bElems here instead would leave phase B's hidden_size
 * ceiling at 128 with the K blocking compiled in and never reachable.
 *
 * L0C IS CHECKED AT FOUR TILES, NOT ONE, AND THAT IS A CORRECTION. The Layout allocates one L0C tile
 * PER GATE (`cOff[0..3]`), so the footprint is 4*cElems floats and this function tested cElems. It
 * never bit while W_hh^T was resident, and not by luck: with kChunk == hid the L0A cap says
 * CeilDiv(hid,8)*8 * CeilAlign(m,16) <= 16384 elements, which is the four-tile L0C bound to within
 * hid's 8-vs-16 alignment, so L0A always spoke first. The moment kChunk < hid -- which is exactly
 * what the streamed arm makes reachable -- L0A binds only the SLICE and stops implying anything
 * about the tile: at H = 1016 and kChunk = 16 the one-tile test admits m = 64, whose four tiles are
 * 1 MB against a 256 KB L0C. An under-counted L0C is an overflow with no diagnostic, which is the
 * failure this file exists to keep out.
 *
 * THE `hid` FLOOR IS THE A TILE'S OWN AND IT IS ALSO THE OVERFLOW GUARD. The [m, H] feedback tile is
 * at least CeilAlign(m,16) >= 16 rows of hid fp32 columns, so hid > CAP_L1 / (16*4) = 8192 cannot
 * hold its A tile at any stripe -- and refusing there keeps every extent the Layout multiplies below
 * uint32's range, where the [H, H] figure at hid = 65536 would wrap to zero and read as fitting. */
inline bool RecurrenceFits(uint32_t batch, uint32_t hid, uint32_t steps, uint32_t mStripe, uint32_t inBytes,
                           uint32_t nRec = 0)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    /* `mStripe` IS THE ROWS ON CHIP AT ONCE, NOT THE ROWS A CLUSTER OWNS, and it does NOT have to
     * divide the batch. That divisibility belongs to `rowsPerBlock` -- which the caller still picks
     * with PickRowsPerBlock and still checks -- and asking for it here as well is what made a batch
     * with no small divisor refuse: at B = 1009 one cluster owns all 1009 rows, and requiring the
     * footprint to divide 1009 leaves only 1009 itself. The one bound that IS still a bound is that
     * a stripe cannot be wider than the batch it comes out of. */
    if (hid == 0 || hid % SingleLayerLstmFwd::C0F != 0 || mStripe == 0 || inBytes == 0 || mStripe > batch) {
        return false;
    }
    if (hid > SingleLayerLstmCube::CAP_L1 / (SingleLayerLstmCube::CUBE_BLOCK * FSZ)) {
        return false;
    }
    /* `nWide` stays 0 -- the epilogue is NOT blocked on this path and cannot be: c and h live in UB
     * across the whole sweep, so their planes are the full hidden width whatever the cube does. What
     * `nRec` cuts is the cube alone. See SingleLayerLstmFwd::Layout::nRec. */
    const SingleLayerLstmFwd::Layout L(batch, hid, steps, mStripe, inBytes, 0, nRec);
    return L.aL0Elems * FSZ <= SingleLayerLstmCube::CAP_L0A && L.bL0Elems * FSZ <= SingleLayerLstmCube::CAP_L0B &&
           GATES * L.cElems * FSZ <= SingleLayerLstmCube::CAP_L0C && L.l1Bytes <= SingleLayerLstmCube::CAP_L1 &&
           L.ubBytes <= SingleLayerLstmCube::CAP_UB;
}

/* ---------------------------------------------------------------------------------------------
 * T == 1 IS NOT A RECURRENCE, AND THIS IS WHAT THAT SENTENCE BUYS.
 *
 * At one timestep h_1 depends only on h_0, which is an INPUT. So the operator degenerates to
 *
 *     gates = concat(x[0], h_0) [B, I+H]  @  w [I+H, 4H]  + b
 *
 * -- one GEMM, the very one phase A already computes, with its K axis extended from I to I+H and
 * the h_0 columns loaded into the same L1 tile straight from init_h. Phase B is then not run at
 * all, and the bound phase B imposes goes with it: W_hh^T no longer has to sit resident in L1 for
 * the sweep, so the 176-ish hidden_size ceiling that comes from four [H, H] fp32 tiles against
 * 512 KB simply does not apply. What is left binding is phase A's own N axis (one [m, H] L0C tile
 * and one [kChunk, H] L0B tile) and the elementwise epilogue's UB -- see FusedEpilogueFits.
 *
 * THE K BLOCK NEED NOT DIVIDE ANYTHING, AND THAT IS THE ONE RULE THIS PATH RELAXES. PickProjTiling
 * restricts kChunk to divisors of I so the innermost loop has no ragged tail; here the K axis is
 * I+H, whose divisors are an accident of two unrelated inputs (I=2064 H=4104 has none that is both
 * a multiple of c0 and small enough). A multiple of c0 is what the ADDRESSING needs -- the A tile's
 * column blocks are c0 wide and a block boundary inside one is not expressible -- and a short LAST
 * block costs nothing: Mmad's k is honoured exactly and pad lanes do not contribute (the K tail
 * note in cube_helper.h), and the B tile is re-loaded from GM per block at its own real height.
 * The ragged tail therefore IS the second code path PickProjTiling's comment declines to write, and
 * it is written once, in SingleLayerLstmFused::CubeFused, rather than grafted onto phase A.
 *
 * `inSize % c0 == 0` STAYS REQUIRED, and here it carries a second job: it is what puts the h_0
 * columns at [I, I+H) on a column-block boundary of the shared A tile, so the x half and the h_0
 * half never write into the same block. That is the same alignment argument RowStripe makes for two
 * writers sharing an NZ tile by column, one buffer up.
 *
 * THE N AXIS IS BLOCKED TOO, AND THAT IS WHAT LIFTS hidden_size PAST 1024. `nWide` is the columns of
 * ONE gate a pass computes, and it is the N extent of FOUR different buffers at once -- the bias
 * table, the L0B tile, the L0C tile and the epilogue's fifteen UB planes. Every one of those was a
 * separate hidden_size ceiling (1024 from SingleLayerLstmCube::BtFits, 1024 from L0B at fp32, 4096
 * from L0C, 3648 from UB), and they are ONE ceiling seen four times: they all bound the same N. So
 * one block removes all four, which is why this is a block and not four unrelated repairs.
 *
 * `nWide == hid` IS WHAT EVERY SHAPE THAT ALREADY RAN PASSES, and at that value every expression
 * below is the one that was here. See PickFusedNWide for how the value is chosen and
 * PickFusedRowStripe for why a shape is never offered a narrower one unless the full width fails at
 * every stripe.
 *
 * `*aStream` IS THE SECOND, INDEPENDENT DECISION, and it is independent because the A tile's extent
 * has no N in it at all: it is [m, I+H], so no N block can rescue it. At the floor stripe
 * (CeilAlign(m, 16) == 16) an fp32 tile at I+H = 32768 is 2 MB against L1's 512 KB, so the widest
 * shapes have no resident arm at ANY stripe. Streamed, the tile holds one k block and is re-read per
 * block -- and what that costs is small for a reason worth writing down rather than measuring twice:
 * the B tile is re-read per block already, so the extra traffic is in the RATIO m : nWide, i.e. at
 * most 16 : 1024 of what the weight already costs. The resident arm is searched FIRST and in full,
 * so a shape that has one takes it and pays nothing.
 *
 * Sets *kChunk and *aStream and returns true, or returns false -- in which case the caller must
 * REFUSE.
 * ------------------------------------------------------------------------------------------- */
inline bool PickFusedTiling(uint32_t mStripe, uint32_t inSize, uint32_t hid, uint32_t inBytes, uint32_t nWideIn,
                            uint32_t* kChunk, uint32_t* aStream)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    *kChunk = 0;
    *aStream = 0;
    if (mStripe == 0 || inSize == 0 || hid == 0 || inBytes == 0) {
        return false;
    }
    const uint32_t nWide = (nWideIn == 0 || nWideIn > hid) ? hid : nWideIn;
    const uint32_t c0 = SingleLayerLstmCube::C0_BYTES / inBytes;
    /* THE BIAS TABLE IS WHAT BOUNDS THE PASS WIDTH HERE, AND IT BINDS FOR REAL ON THIS PATH. Removing
     * W_hh^T's L1 residency lets the other extents reach hidden_size 2048 at 2-byte operands, and
     * the 4 KB table then overflows at the first legal value past 1024 -- measured, 507015. See
     * SingleLayerLstmCube::BtFits, which carries the sweep. It is asked of `nWide` rather than of
     * `hid` because the table now holds one N BLOCK of a gate's row, not the whole row. */
    if (inSize % c0 != 0 || hid % SingleLayerLstmFwd::C0F != 0 || nWide % SingleLayerLstmFwd::C0F != 0 ||
        !SingleLayerLstmCube::BtFits(nWide)) {
        return false;
    }
    /* This path drives the same Fixpipe out of the same L0C, so it takes the same fill bound. It is
     * asked at (mStripe, nWide) because THAT is the tile the Mmad fills and the Fixpipe drains -- the
     * predicate itself is untouched, and applying it to the real tile is the point of the block. */
    const uint32_t capL0C = SingleLayerLstmCube::CAP_L0C;
    if (!L0cFillFits(mStripe, nWide, inBytes)) {
        return false;
    }

    const uint32_t mAl = SingleLayerLstmCube::CeilAlign(mStripe, SingleLayerLstmCube::CUBE_BLOCK);
    /* EVERY CAPACITY TEST BELOW IS WRITTEN AS A DIVISION, NOT AS elems * width <= cap. This path is
     * reached at hidden_size 16384 and input_size 16384, where the intermediate products overflow
     * uint32 and an overflowed product compares SMALL -- i.e. the check would pass the one shape it
     * exists to refuse. PickProjTiling multiplies because a shape that reaches it has already been
     * through the H <= 176 recurrence gate; this one has not. */
    if (SingleLayerLstmCube::CeilAlign(nWide, SingleLayerLstmCube::CUBE_BLOCK) > (capL0C / FSZ) / mAl) {
        return false; // the L0C tile does not depend on the K block, so no block can rescue it
    }

    const uint32_t kFull = inSize + hid;
    const uint32_t biasBytes =
        SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::BtElems(nWide) * FSZ, SingleLayerLstmCube::C0_BYTES);
    if (biasBytes >= SingleLayerLstmCube::CAP_L1) {
        return false;
    }
    const uint32_t hBlocks = SingleLayerLstmCube::CeilDiv(nWide, c0);
    const uint32_t kbTop = SingleLayerLstmCube::CeilAlign(kFull, c0);

    /* THE RESIDENT ARM, SEARCHED FIRST AND IN FULL. The A tile is WHOLE and resident for the pass,
     * exactly as in phase A: all four gates and every k block read it, so re-loading it per block
     * would be 4*kBlocks times the GM traffic. Every shape that already ran takes this arm, and it
     * takes it with the same kChunk it always did -- the loop below is unchanged. */
    const uint32_t a1Blocks = SingleLayerLstmCube::CeilDiv(kFull, c0);
    if (a1Blocks <= ((SingleLayerLstmCube::CAP_L1 - biasBytes) / inBytes / c0) / mAl) {
        const uint32_t a1Bytes =
            SingleLayerLstmCube::CeilAlign(a1Blocks * mAl * c0 * inBytes, SingleLayerLstmCube::C0_BYTES);
        for (uint32_t kb = kbTop; kb >= c0; kb -= c0) {
            // L0A: one k slice of the A tile, [m, kb].
            if (SingleLayerLstmCube::CeilDiv(kb, c0) > (SingleLayerLstmCube::CAP_L0A / inBytes / c0) / mAl) {
                continue;
            }
            /* L0B: the [kb, nWide] tile transposed into ZN, where BOTH extents round to CUBE_BLOCK
             * -- the transpose emits whole 16x16 blocks. The L1 image beside it is NZ and rounds N
             * to c0 instead, so the two counts differ at fp32 whenever nWide % 16 == 8 and only the
             * ZN one bounds L0B. See the note at the same test in PickProjTiling, which carries the
             * device measurement. */
            const uint32_t kbAl = SingleLayerLstmCube::CeilAlign(kb, SingleLayerLstmCube::CUBE_BLOCK);
            if (SingleLayerLstmFwd::L0bSliceElems(nWide, kb) * inBytes > SingleLayerLstmCube::CAP_L0B) {
                continue;
            }
            const uint32_t bBytes =
                SingleLayerLstmCube::CeilAlign(hBlocks * kbAl * c0 * inBytes, SingleLayerLstmCube::C0_BYTES);
            if (a1Bytes + bBytes + biasBytes <= SingleLayerLstmCube::CAP_L1) {
                *kChunk = kb;
                *aStream = 0;
                return true;
            }
        }
    }

    /* THE STREAMED ARM. The L1 A tile is now ONE k block, so its footprint follows kb down with the
     * B tile's -- which is why this loop can succeed where the one above cannot at any kb. It is a
     * SECOND loop rather than a branch inside the first for one reason: a shape whose resident tile
     * fits must reach the resident answer at the kb the first loop picks, and a merged loop would
     * hand it the streamed arm at a LARGER kb instead. That would move a row that already runs. */
    for (uint32_t kb = kbTop; kb >= c0; kb -= c0) {
        const uint32_t kBlocks = SingleLayerLstmCube::CeilDiv(kb, c0);
        if (kBlocks > (SingleLayerLstmCube::CAP_L0A / inBytes / c0) / mAl) {
            continue; // L0A takes the whole streamed tile: it IS the slice
        }
        const uint32_t kbAl = SingleLayerLstmCube::CeilAlign(kb, SingleLayerLstmCube::CUBE_BLOCK);
        if (SingleLayerLstmFwd::L0bSliceElems(nWide, kb) * inBytes > SingleLayerLstmCube::CAP_L0B) {
            continue; // the ZN footprint, which rounds N to CUBE_BLOCK -- see the resident arm above
        }
        const uint32_t aBytes =
            SingleLayerLstmCube::CeilAlign(kBlocks * mAl * c0 * inBytes, SingleLayerLstmCube::C0_BYTES);
        const uint32_t bBytes =
            SingleLayerLstmCube::CeilAlign(hBlocks * kbAl * c0 * inBytes, SingleLayerLstmCube::C0_BYTES);
        if (aBytes + bBytes + biasBytes <= SingleLayerLstmCube::CAP_L1) {
            *kChunk = kb;
            *aStream = 1;
            return true;
        }
    }
    return false;
}

/* The elementwise epilogue's UB, and it is the SAME epilogue the persistent path runs -- the gate
 * planes, the cell update and the tanh all live in SingleLayerLstmFwd::VectorLoop, and
 * SingleLayerLstmProj::VectorProject contains not one activation. So the fast path inherits the
 * fifteen fp32 planes of SingleLayerLstmFwd::Layout and the hidden_size ceiling they carry
 * (3648 at fp32, 3904 at 2-byte outputs, both at one row per AIV), whatever T is.
 *
 * ONLY `ubBytes` IS READ. That object's L1 and L0 extents describe the resident W_hh^T this path
 * does not load, and at the hidden sizes this path reaches they overflow uint32 -- which is exactly
 * why they are not tested here rather than being tested and found to pass. */
inline bool FusedEpilogueFits(uint32_t batch, uint32_t hid, uint32_t mStripe, uint32_t inBytes, uint32_t nWide = 0)
{
    if (hid == 0 || hid % SingleLayerLstmFwd::C0F != 0 || mStripe == 0 || inBytes == 0 || mStripe > batch) {
        return false;
    }
    const SingleLayerLstmFwd::Layout L(batch, hid, 1, mStripe, inBytes, nWide);
    /* `epiBytes`, NOT `ubBytes`: this path runs the epilogue and does not widen W_hh^T at all -- the
     * fused cube takes narrow operands straight from GM. The two differ only above hidden_size 1820
     * at 2-byte operands, and the note on `epiBytes` carries the arithmetic showing they refuse the
     * same shapes everywhere the difference could matter at nWide == hid. */
    return L.epiBytes <= SingleLayerLstmCube::CAP_UB;
}

/* ---------------------------------------------------------------------------------------------
 * THE WIDEST N BLOCK THIS STRIPE CAN HOLD, or 0 if not even the narrowest fits.
 *
 * FOUR CEILINGS, ONE AXIS. `nWide` is the N extent of the bias table, the L0B tile, the L0C tile and
 * the epilogue's fifteen UB planes at once, so this function asks all four of the SAME number. They
 * used to be four separate hidden_size ceilings -- 1024 (BT), 1024 at fp32 (L0B), 4096 (L0C), 3648
 * (UB) -- and reading them as one axis is what turns four repairs into one block.
 *
 * THE FIRST CANDIDATE IS `hid` ITSELF, which is what makes the whole thing inert: a shape whose full
 * gate fits every one of the four gets nWide == hid back, the kernel's NumNChunks is then 1, and it
 * runs the single-pass code it always ran. Only a shape that is over one of the four steps down.
 *
 * THE STEP IS C0F (8), THE SAME GRANULARITY hidden_size ITSELF IS ON. Below that the bias slice's
 * GM read stops being a whole number of 32-byte blocks (SingleLayerLstmCube::CopyInFlat states
 * exactly that length rule), and the fp32 UB planes stop being 32-byte aligned per row.
 *
 * L0B IS ASKED AT ITS FRIENDLIEST k BLOCK, NOT AT THE ONE PickFusedTiling WILL PICK. One CUBE_BLOCK
 * of k is the smallest tile the loader can cut, so if [16, nWide] is already over 64 KB then no k
 * block rescues this width and it must come down. PickFusedTiling asks the real question afterwards;
 * this is the bound that decides the AXIS, and asking it here is what stops the stripe search from
 * walking every width down to 8 for nothing.
 * ------------------------------------------------------------------------------------------- */
inline uint32_t PickFusedNWide(uint32_t batch, uint32_t hid, uint32_t mStripe, uint32_t inBytes)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    if (hid == 0 || hid % SingleLayerLstmFwd::C0F != 0 || mStripe == 0 || inBytes == 0) {
        return 0;
    }
    const uint32_t c0 = SingleLayerLstmCube::C0_BYTES / inBytes;
    const uint32_t mAl = SingleLayerLstmCube::CeilAlign(mStripe, SingleLayerLstmCube::CUBE_BLOCK);
    /* The bias table is 4 KB of fp32 and holds ONE N block, so no candidate above that can pass
     * BtFits -- starting there rather than at `hid` is the same answer in far fewer steps at
     * hidden_size 16384. It is a starting point, not the test: BtFits below is the test. */
    const uint32_t btMax = SingleLayerLstmCube::CAP_BT / FSZ;
    uint32_t start = (hid <= btMax) ? hid : (btMax - (btMax % SingleLayerLstmFwd::C0F));
    for (uint32_t nw = start; nw >= SingleLayerLstmFwd::C0F; nw -= SingleLayerLstmFwd::C0F) {
        if (!SingleLayerLstmCube::BtFits(nw)) {
            continue;
        }
        if (SingleLayerLstmCube::CeilAlign(nw, SingleLayerLstmCube::CUBE_BLOCK) >
            (SingleLayerLstmCube::CAP_L0C / FSZ) / mAl) {
            continue;
        }
        if (!L0cFillFits(mStripe, nw, inBytes)) {
            continue;
        }
        /* The ZN footprint at the friendliest k block, so a width no k block can rescue comes down
         * here rather than making PickFusedTiling walk every one of them. Both extents round to
         * CUBE_BLOCK; counting N at c0 instead under-counts by 8 columns at fp32 when nw % 16 == 8. */
        if (SingleLayerLstmFwd::L0bSliceElems(nw, SingleLayerLstmCube::CUBE_BLOCK) * inBytes >
            SingleLayerLstmCube::CAP_L0B) {
            continue;
        }
        if (!FusedEpilogueFits(batch, hid, mStripe, inBytes, nw)) {
            continue;
        }
        return nw;
    }
    return 0;
}

/* PickRowStripe's counterpart for the fast path: same largest-first search over the stripe, same
 * floor of 2 (MmadM's m == 1 returns garbage), same balancing of the last pass. It is a separate
 * function rather than a flag on PickRowStripe because the two are sized by different objects --
 * this one never constructs the recurrence's L1 tiles -- and a flag would put the bound that does
 * not apply in the same expression as the bounds that do.
 *
 * TWO PASSES, AND THE SECOND ONE IS ONLY REACHED BY A SHAPE THE FIRST REFUSES OUTRIGHT. Pass one is
 * the search exactly as it was: full-width gate, and PickFusedTiling's own resident-first ordering
 * inside it. Pass two is the one that may hand back nWide < hid. Splitting them is not tidiness --
 * it is the only way to be SURE no shape that runs today moves. A merged search would offer a
 * narrower width at a LARGER stripe, and a larger stripe changes the drain partition, the pass count
 * and therefore the numbers, on rows that are already passing. The gate here is "did the full width
 * fail at EVERY stripe", which no currently-accepted shape can answer yes to.
 *
 * `nWide` and `aStream` are optional out-parameters so that the unit tests and any caller that only
 * wants the stripe keep compiling; a caller that does not ask for them gets the default arrangement
 * it always had, because pass two cannot be reached without nWide being read. */
inline uint32_t PickFusedRowStripe(uint32_t batch, uint32_t mBlk, uint32_t inSize, uint32_t hid, uint32_t inBytes,
                                   uint32_t* kChunk, uint32_t* nWide = nullptr, uint32_t* aStream = nullptr)
{
    *kChunk = 0;
    if (nWide != nullptr) {
        *nWide = hid;
    }
    if (aStream != nullptr) {
        *aStream = 0;
    }
    if (mBlk == 0 || mBlk > batch) {
        return 0;
    }
    const uint32_t floorRows = (mBlk < 2) ? mBlk : 2;

    // Pass one: the full-width gate. Character for character the search that was here.
    for (uint32_t s = mBlk; s >= floorRows; --s) {
        uint32_t kc = 0;
        uint32_t as = 0;
        if (FusedEpilogueFits(batch, hid, s, inBytes) && PickFusedTiling(s, inSize, hid, inBytes, hid, &kc, &as)) {
            uint32_t asEven = 0;
            const uint32_t passes = SingleLayerLstmCube::CeilDiv(mBlk, s);
            const uint32_t even = SingleLayerLstmCube::CeilDiv(mBlk, passes);
            if (even >= floorRows && even < s && FusedEpilogueFits(batch, hid, even, inBytes) &&
                PickFusedTiling(even, inSize, hid, inBytes, hid, kChunk, &asEven)) {
                if (aStream != nullptr) {
                    *aStream = asEven;
                }
                return even;
            }
            *kChunk = kc;
            if (aStream != nullptr) {
                *aStream = as;
            }
            return s;
        }
        if (s == floorRows) {
            break; // s is unsigned: decrementing past the floor would wrap
        }
    }

    /* Pass two: the N block. A caller that cannot receive `nWide` must not be given a tiling that
     * needs it -- the kernel would then run the full width against chunk-sized planes, which is a UB
     * overrun with no diagnostic. Refusing is the only safe answer there. */
    if (nWide == nullptr || aStream == nullptr) {
        return 0;
    }
    for (uint32_t s = mBlk; s >= floorRows; --s) {
        const uint32_t nw = PickFusedNWide(batch, hid, s, inBytes);
        uint32_t kc = 0;
        uint32_t as = 0;
        if (nw != 0 && PickFusedTiling(s, inSize, hid, inBytes, nw, &kc, &as)) {
            /* Balanced over the same pass count, re-tested rather than assumed -- and the WIDTH is
             * re-picked with it, because a narrower stripe can afford a wider N block and the two
             * must come from one decision or the kernel and the host hold different ones. */
            const uint32_t passes = SingleLayerLstmCube::CeilDiv(mBlk, s);
            const uint32_t even = SingleLayerLstmCube::CeilDiv(mBlk, passes);
            if (even >= floorRows && even < s) {
                const uint32_t nwEven = PickFusedNWide(batch, hid, even, inBytes);
                uint32_t kcEven = 0;
                uint32_t asEven = 0;
                if (nwEven != 0 && PickFusedTiling(even, inSize, hid, inBytes, nwEven, &kcEven, &asEven)) {
                    *kChunk = kcEven;
                    *nWide = nwEven;
                    *aStream = asEven;
                    return even;
                }
            }
            *kChunk = kc;
            *nWide = nw;
            *aStream = as;
            return s;
        }
        if (s == floorRows) {
            break;
        }
    }
    return 0;
}

/* ---------------------------------------------------------------------------------------------
 * THE WIDEST N BLOCK THE PERSISTENT PATH CAN RUN AT THIS STRIPE, or 0 if none fits.
 *
 * ONE WIDTH FOR BOTH PHASES, AND IT HAS TO BE ONE. Phase A's projection and phase B's recurrence are
 * different GEMMs with different operands, but the block is a property of the GATE -- the column
 * range of `w`, of `b` and of `igates` a pass touches -- and igates is the buffer the two phases
 * exchange. Two widths would be two independent chunkings of the same GM buffer, which is legal and
 * pointless: the tighter of the two bounds both, and one number is one thing to get wrong.
 *
 * WHAT IT LIFTS, BY PHASE. The measured ceilings at hidden_size 1032, stripe 6, fp32 are:
 *     phase A   4 KB bias table          4160 B  > 4096      SingleLayerLstmCube::BtFits
 *     phase A   [c0, N] L0B tile        66048 B  > 65536     at the NARROWEST k block
 *     phase B   [kChunk, N] L0B slice   66560 B  > 65536
 *     phase B   four [m, N] L0C tiles  266240 B  > 262144
 * All four are on the SAME axis and none of them has a usable m in it -- sweeping every one of the
 * 4096 legal stripes at that shape leaves the L0B and L0C counts unchanged -- so retreating on rows
 * cannot open any of them and one N block opens all four. What does NOT bind is UB: the epilogue's
 * fifteen full-width planes come to 75072 of 253952 bytes there, 29.6%, and UB alone would admit
 * hidden_size 3648 at one row per AIV. That is the whole reason this route exists.
 *
 * THE CANDIDATES ARE BALANCED, NOT "AS WIDE AS FITS". Taking the widest legal block at hidden_size
 * 1032 gives 1024 and a tail of 8, which costs a nearly empty second pass and, because each chunk's
 * drain area is allocated for the FULL width, 2 * 1024 columns of UB against 1032 of data. Dividing
 * the axis into `chunks` equal blocks instead gives 528 + 504 and allocates 1056 -- 0.8% over. So the
 * search is over the CHUNK COUNT, upward from 2, and the width follows from it.
 *
 * THE STEP IS CUBE_BLOCK (16), NOT C0F (8), AND THAT IS A HARDWARE RULE. On the resident arm phase B
 * reads this block as a column range of the whole [H, H] L1 tile, and at fp32 one
 * LoadDataWithTranspose repeat consumes TWO C0F column blocks (SingleLayerLstmCube::SplitBK) -- so a
 * block boundary that is not a multiple of 16 is not a repeat boundary and is not addressable. It is
 * also what keeps the L0C column blocks aligned.
 *
 * Sets *tChunk and *kChunk for the width it returns -- PickProjTiling is the thing that decides
 * whether phase A can run at that width at all, so its answer comes back with it.
 * ------------------------------------------------------------------------------------------- */
inline uint32_t PickCubeNWide(uint32_t batch, uint32_t inSize, uint32_t hid, uint32_t steps, uint32_t mStripe,
                              uint32_t inBytes, uint32_t* tChunk, uint32_t* kChunk)
{
    *tChunk = 0;
    *kChunk = 0;
    if (hid == 0 || hid % SingleLayerLstmFwd::C0F != 0 || mStripe == 0 || inBytes == 0 || mStripe > batch) {
        return 0;
    }
    if (hid > SingleLayerLstmCube::CAP_L1 / (SingleLayerLstmCube::CUBE_BLOCK * 4U)) {
        return 0; // the [m, H] feedback tile cannot hold at any stripe -- and the uint32 guard
    }
    /* THE STRIPE-BOUND TERM FIRST, ONCE, BEFORE THE WIDTH SEARCH. The epilogue's fifteen planes are
     * FULL WIDTH on this path, so their UB footprint does not fall with `nRec` -- and the drain area
     * is `recChunks * rowsMax * nRec`, which is `rowsMax * hid` to within one alignment step, so it
     * does not either. A stripe whose UB is over at the full width is over at every width, and
     * testing that here turns the search from O(stripes * widths) into O(stripes) on the stripes that
     * cannot work at all. It is the bound that actually decides this axis: at hidden_size 1032 the
     * epilogue is 29.6% of UB and the ceiling UB alone imposes is hidden_size 3648. */
    if (SingleLayerLstmFwd::Layout(batch, hid, steps, mStripe, inBytes).ubBytes > SingleLayerLstmCube::CAP_UB) {
        return 0;
    }
    const uint32_t maxChunks = SingleLayerLstmCube::CeilDiv(hid, SingleLayerLstmCube::CUBE_BLOCK);
    uint32_t prev = 0;
    for (uint32_t chunks = 2; chunks <= maxChunks; ++chunks) {
        const uint32_t nw = SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::CeilDiv(hid, chunks),
                                                           SingleLayerLstmCube::CUBE_BLOCK);
        /* `nw >= hid` is the full width, which pass one already tried and rejected; `nw == prev` is
         * a width the alignment collapsed onto the previous chunk count. Neither is a new candidate. */
        if (nw >= hid || nw == prev) {
            continue;
        }
        prev = nw;
        uint32_t tc = 0;
        uint32_t kc = 0;
        if (RecurrenceFits(batch, hid, steps, mStripe, inBytes, nw) &&
            PickProjTiling(mStripe, inSize, hid, steps, inBytes, &tc, &kc, nw)) {
            *tChunk = tc;
            *kChunk = kc;
            return nw;
        }
    }
    return 0;
}

/* ---------------------------------------------------------------------------------------------
 * THE ONE DECISION BOTH PHASES ARE SIZED BY: how many of the cluster's rows are on chip at once.
 *
 * PickRowsPerBlock answers a different question -- which rows a cluster OWNS -- and it answers it
 * without knowing anything about capacity, because the only legal answers are divisors of the batch.
 * When the batch has no divisor in [2, MAX_CLUSTERS] (163, 635, 799, 914, 1009, and every prime) it
 * has no choice but to hand one cluster the whole batch, and the shape was then refused for a
 * footprint nothing about H, I or T made necessary: B=163 with H=118 was turned down while B=164
 * with the same H ran.
 *
 * So the footprint gets its own number. The rows are independent, so a cluster may recur over them
 * in passes; W_hh^T is resident and row-independent, igates lives in the GM workspace, and h / c are
 * re-seeded per pass from init_h / init_c. Nothing is recomputed and no handshake is added.
 *
 * LARGEST FIRST, AND THE FIRST CANDIDATE IS mBlk ITSELF. That is what makes this change inert on
 * every shape that already ran: if the whole block fits, this returns mBlk and the same tChunk and
 * kChunk the old code picked, and the kernel runs exactly one pass. A shape can therefore not go
 * from accepted to refused here -- the old accept condition IS the first iteration.
 *
 * THE FLOOR IS 2, NOT 1. Mmad's mp.m == 1 silently returns garbage (SingleLayerLstmCube::MmadM), so
 * a one-row stripe is not a slower answer, it is a wrong one. B == 1 is the exception the whole
 * kernel already carries: there mBlk is 1, the floor follows it, and MmadM's own floor covers it.
 *
 * BALANCED, ONCE A SIZE IS FOUND. Taking the largest fitting stripe verbatim can leave a tail of one
 * row against a full-width pass (mBlk=1009 with a fitting 1008), and the cube computes the full
 * stripe whatever the tail carries -- so the waste would be a whole second sweep for one row.
 * Dividing the block evenly over the same number of passes costs nothing and removes that.
 *
 * Sets *tChunk and *kChunk for the stripe it returns, and returns 0 when nothing fits -- in which
 * case the caller must REFUSE.
 * ------------------------------------------------------------------------------------------- */
inline uint32_t PickRowStripe(uint32_t batch, uint32_t mBlk, uint32_t inSize, uint32_t hid, uint32_t steps,
                              uint32_t inBytes, uint32_t* tChunk, uint32_t* kChunk, uint32_t* nCube = nullptr)
{
    *tChunk = 0;
    *kChunk = 0;
    if (nCube != nullptr) {
        *nCube = hid;
    }
    if (mBlk == 0 || mBlk > batch) {
        return 0;
    }
    const uint32_t floorRows = (mBlk < 2) ? mBlk : 2;

    // Pass one: the full-width gate. Character for character the search that was here.
    for (uint32_t s = mBlk; s >= floorRows; --s) {
        uint32_t tc = 0;
        uint32_t kc = 0;
        if (RecurrenceFits(batch, hid, steps, s, inBytes) &&
            PickProjTiling(s, inSize, hid, steps, inBytes, &tc, &kc)) {
            /* Same pass count, evenly divided. Re-tested rather than assumed: `fits` is not
             * guaranteed monotone in the stripe width -- the L1 and L0C extents are aligned up, so a
             * narrower stripe can land in the same bucket -- and a balanced value that did not fit
             * would be an overflow with no diagnostic. Falling back to `s` is always safe. */
            const uint32_t passes = SingleLayerLstmCube::CeilDiv(mBlk, s);
            const uint32_t even = SingleLayerLstmCube::CeilDiv(mBlk, passes);
            if (even >= floorRows && even < s && RecurrenceFits(batch, hid, steps, even, inBytes) &&
                PickProjTiling(even, inSize, hid, steps, inBytes, tChunk, kChunk)) {
                return even;
            }
            *tChunk = tc;
            *kChunk = kc;
            return s;
        }
        if (s == floorRows) {
            break; // s is unsigned: decrementing past the floor would wrap
        }
    }

    /* Pass two: the N block. A caller that cannot receive the width must not be handed a tiling that
     * needs it -- the kernel would then run the full width against chunk-sized L0 tiles, which is an
     * overflow with no diagnostic -- so refusing is the only safe answer there. Same arrangement, and
     * the same reason, as PickFusedRowStripe's second pass: splitting the two searches is what makes
     * it ARITHMETIC rather than hope that no shape which runs today moves, because the gate here is
     * "did the full width fail at EVERY stripe", which no accepted shape can answer yes to. */
    if (nCube == nullptr) {
        return 0;
    }
    for (uint32_t s = mBlk; s >= floorRows; --s) {
        uint32_t tc = 0;
        uint32_t kc = 0;
        const uint32_t nw = PickCubeNWide(batch, inSize, hid, steps, s, inBytes, &tc, &kc);
        if (nw != 0) {
            /* Balanced over the same pass count, re-tested rather than assumed -- and the WIDTH is
             * re-picked with it, because a narrower stripe can afford a wider N block and the two
             * must come from one decision or the host and the kernel hold different ones. */
            const uint32_t passes = SingleLayerLstmCube::CeilDiv(mBlk, s);
            const uint32_t even = SingleLayerLstmCube::CeilDiv(mBlk, passes);
            if (even >= floorRows && even < s) {
                uint32_t tcEven = 0;
                uint32_t kcEven = 0;
                const uint32_t nwEven = PickCubeNWide(batch, inSize, hid, steps, even, inBytes, &tcEven, &kcEven);
                if (nwEven != 0) {
                    *tChunk = tcEven;
                    *kChunk = kcEven;
                    *nCube = nwEven;
                    return even;
                }
            }
            *tChunk = tc;
            *kChunk = kc;
            *nCube = nw;
            return s;
        }
        if (s == floorRows) {
            break;
        }
    }
    return 0;
}

} // namespace SingleLayerLstmBudget

#endif // OPS_RNN_SINGLE_LAYER_LSTM_BUDGET_H
