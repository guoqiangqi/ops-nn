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

#include <cstdlib>
#include "../../op_kernel/arch35/single_layer_lstm_layout.h"
#include "../../op_kernel/arch35/overflow_guard_math.h"

namespace SingleLayerLstmBudget {

constexpr uint32_t GATES = 4;

/* Upper bound on clusters. ascend950 has 36 AIC, so this leaves parallelism on the table on
 * purpose: a 32-cluster MIX configuration has been observed to hang intermittently on real
 * hardware, reproduced with two unrelated kernels, and the cause is not diagnosed. A hung device
 * needs a reset, so the bound stays where the observed configurations are stable. Raise it only
 * together with a diagnosis of that hang -- not because the part has more cores. */
constexpr uint32_t MAX_CLUSTERS = 16;

/* Phase A computes `igates = x @ w[0:I] + b` for the rows THIS cluster will recur over.
 * Per pass: A = [tChunk*mBlk, kChunk], B = w[k0:k0+kChunk, g*H:(g+1)*H] = [kChunk, H], accumulating
 * over k into one L0C tile [tChunk*mBlk, H], one gate at a time.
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
 * shape, but phase A's M is `tChunk*mBlk` rather than `mBlk`, so four of them exceed 256 KB.
 * Serialising the gates costs a PipeBarrier each and buys back 4x the M range.
 *
 * `inBytes` NO LONGER REACHES ANY EXTENT HERE. Phase A used to take the caller's width into the
 * cube, which moved the fractal (C0 = 32/inBytes), halved the L0A / L0B byte cost, and dragged two
 * measured narrow-operand bounds along with it. It now widens x and w[0:I] into workspace first and
 * computes at fp32 like phase B -- see SingleLayerLstmFwd::WidenInputs for why, and what it is
 * worth. The parameter stays because the caller still has one and the workspace sizing needs it.
 *
 * Both extents therefore keep a multiple-of-8 rule at every dtype. For hidden_size that is
 * unchanged: it is the N axis here, and a partial fractal's pad columns are computed and then not
 * drained -- the same arrangement as the bias-table pad and the M pad row MmadM's floor of 2
 * produces. For input_size it is a relaxation from the 16 the narrow dtypes used to need.
 *
 * The kernel's counterpart is SingleLayerLstmProj::Layout, which cannot be included here -- it
 * reaches kernel_operator.h. THE TWO MUST BE READ TOGETHER: every extent below is that struct's.
 *
 * Sets *tChunk, *kChunk and *nChunk and returns true, or returns false -- in which case the caller
 * must REFUSE. Clamping to something that does not fit is the failure this file exists to avoid.
 */
/* PHASE A ON THE VECTOR UNITS: is this shape one of them, and how many w rows fit a staging burst.
 *
 * THIS PATH IS TAKEN FOR ACCURACY, AND IT IS NOT FREE. The cube accumulates K in one fp32 chain
 * whose order is fixed in hardware; the vector path accumulates the same terms in groups and
 * compensates across them. What that is worth was measured on seven float32 backward shapes whose
 * only failure is the mare ratio, over three independent input draws (21 runs):
 *
 *   cube            16 of 21 fail
 *   vector          6 of 21 fail
 *
 * with the worst-element relative error on T12_B28_I254_H76 falling from 4.19e-04 to 1.11e-04
 * against a float64 reference (an exact projection would reach 4.96e-05, so this recovers most of
 * what is available). The residual six are shapes whose input_size is short enough that the
 * projection is no longer the dominant term.
 *
 * WHAT IT COSTS, measured on thirteen forward shapes, vector device time over cube:
 *
 *   steps*batch   shape                    cube      vector    ratio
 *        4        T4_B1_I953_H683         2697 us   2197 us    0.81x
 *        4        T4_B1_I705_H982         2354 us   2045 us    0.87x
 *        6        T2_B3_I1920_H534        2299 us   1980 us    0.86x
 *        6        T2_B3_I310_H875         2699 us   2638 us    0.98x
 *       12        T4_B3_I1842_H354        1537 us   2153 us    1.40x
 *       35        T7_B5_I831_H252          503 us    969 us    1.93x
 *       64        T4_B16_I512_H128          87 us    179 us    2.05x
 *       78        T13_B6_I116_H97          369 us    535 us    1.45x
 *      120        T30_B4_I367_H84          878 us   1770 us    2.02x
 *      310        T1_B310_I58_H105         103 us    139 us    1.35x
 *
 * The predictor is steps * batch, not the problem size: at or below 8 the cube's M is mostly
 * padding and the vector path is the faster of the two, above it the cube amortises and the vector
 * path costs up to 2.05x. THERE IS NO BAND WHERE THE ACCURACY IS FREE -- the four backward shapes
 * that needed it run at steps * batch between 228 and 486. The trade is taken deliberately: the
 * acceptance criterion is precision.
 *
 * WHAT STILL REFUSES A SHAPE.
 *   - The UB plan must fit, which is what the arithmetic below checks and which is the binding
 *     limit for everything large: acc and cmp are [m, cw] and x is [m, input_size].
 *   - PROJ_VEC_MAX_WORK caps steps * batch * input_size * 4 * hidden_size. This is a GUARD, not a
 *     tuned threshold: the vector path's instruction count is linear in that product, and a shape
 *     whose UB plan happens to fit could still spend arbitrarily long in it. The largest shape
 *     measured above sits at 3.13e7.
 *   - PROJ_VEC_MAX_W_BYTES caps blocks * input_size * cw * 4, the weight traffic. This path reads
 *     all of w once PER BATCH BLOCK, so a shape split into many blocks pays that read many times --
 *     measured at T=4 B=16 I=705 H=982, where rowsPerBlock is 1: the projection went from 2.792 ms
 *     to 3.504 ms before the accumulation was rewritten.
 *
 * SingleLayerLstmProj::VectorProjectDirect holds the accumulation's own measurements. */
constexpr uint64_t PROJ_VEC_MAX_WORK = 64000000ULL;
constexpr uint64_t PROJ_VEC_MAX_W_BYTES = 32ULL * 1024 * 1024;
constexpr uint32_t PROJ_VEC_MIN_KTILE = 8;
constexpr uint32_t PROJ_VEC_MAX_KTILE = 256;

inline bool PickVecProj(uint32_t mBlk, uint32_t batch, uint32_t inSize, uint32_t hid, uint32_t steps,
                        uint32_t* kTile)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    *kTile = 0;
    if (mBlk == 0 || batch == 0 || inSize == 0 || hid == 0 || steps == 0) {
        return false;
    }
    /* TEST SCAFFOLDING, INERT WHEN UNSET. LSTM_FWD_VECPROJ=2 skips the two size guards so a shape
     * this function would otherwise refuse can be run on the vector path anyway; the UB plan below
     * still has to fit. LSTM_FWD_VECPROJ=0 forces phase A back onto the cube for a shape this
     * function would otherwise take, so the two paths can be compared on one binary and one input
     * draw. No production path sets either. */
    bool force = false;
    if (const char* env = std::getenv("LSTM_FWD_VECPROJ")) {
        if (env[0] == '0') {
            return false;
        }
        if (env[0] == '2') {
            force = true;
        }
    }
    const uint32_t m = steps * mBlk;
    const uint32_t gw = GATES * hid;
    const uint32_t cw = SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::CeilDiv(gw, 2U), 8U);
    if (!force) {
        const uint64_t work = static_cast<uint64_t>(steps) * batch * inSize * gw;
        if (work > PROJ_VEC_MAX_WORK) {
            return false;
        }
        const uint64_t blocks = SingleLayerLstmCube::CeilDiv(batch, mBlk);
        const uint64_t wBytes = blocks * inSize * cw * FSZ;
        if (wBytes > PROJ_VEC_MAX_W_BYTES) {
            return false;
        }
    }
    /* The regions VectorProjectDirect allocates, in the order it allocates them; each is rounded to
     * the same 32 bytes Bump rounds to, so this total is the one the kernel will ask for. */
    auto region = [](uint32_t elems) {
        return SingleLayerLstmCube::CeilAlign(elems * FSZ, SingleLayerLstmCube::C0_BYTES);
    };
    /* acc and cmp are [m, cw]; the group accumulator is PROJ_VEC_NACC wide; yv, tmp and the guard's
     * zero plane are one row each; the guard's abs plane and mask are rounded to a whole number of
     * compare repeats. The list must track SingleLayerLstmProj::VecLayout -- the kernel asks for
     * what that struct computes, and a host that under-counts hands it a plan that does not fit. */
    const uint32_t cmpCw = SingleLayerLstmCube::CeilAlign(cw, SingleLayerLstmCube::CMP_REPEAT_ELEMS);
    const uint32_t fixed = region(m * cw) * 2 + region(SingleLayerLstmFwd::PROJ_VEC_NACC * cw) +
                           region(cw) * 3 + region(cmpCw) +
                           SingleLayerLstmCube::CeilAlign(
                               SingleLayerLstmCube::CeilAlign(cmpCw, SingleLayerLstmCube::C0_BYTES),
                               SingleLayerLstmCube::C0_BYTES) +
                           region(m * inSize);
    const uint32_t budget = SingleLayerLstmCube::CAP_UB - 8U * 1024;
    if (fixed >= budget) {
        return false;
    }
    for (uint32_t kt = PROJ_VEC_MAX_KTILE; kt >= PROJ_VEC_MIN_KTILE; kt /= 2) {
        if (fixed + region(kt * cw) <= budget) {
            *kTile = (kt < inSize) ? kt : inSize;
            return true;
        }
    }
    return false;
}

inline bool PickProjTiling(uint32_t mBlk, uint32_t inSize, uint32_t hid, uint32_t steps, uint32_t inBytes,
                           uint32_t* tChunk, uint32_t* kChunk, uint32_t* nChunk)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    *tChunk = 0;
    *kChunk = 0;
    *nChunk = 0;
    if (mBlk == 0 || inSize == 0 || hid == 0 || steps == 0 || inBytes == 0) {
        return false;
    }
    /* THE CUBE SEES FP32 IN THIS PHASE TOO, so the fractal is the fp32 one at every dtype and
     * `inBytes` no longer reaches any extent below. It still reaches the caller: the narrow slabs
     * are widened into workspace before the kernel's first Mmad, which is what this change bought
     * and what SingleLayerLstmFwd::WidenInputs does.
     *
     * WHAT THAT RETIRES. Two measured, unexplained narrow-operand bounds guarded this function:
     * capL0C halved to 128 KB, and capM capping the M extent at 1024. Both were keyed on the
     * OPERAND width, both were reproduced only with 2-byte operands, and neither can be reached now
     * that the operands are fp32 -- so they are gone rather than left as dead conditions. The
     * measurement tables that justified them are in this file's history; the shapes that exposed
     * them (T=448 B=8 I=16 H=64 fp16 for the first, T=704 B=8 I=16 H=16 fp16 for the second) are in
     * the device sweep and pass. Reinstate them only together with a fault seen at fp32 operands.
     *
     * `input_size` therefore keeps a multiple-of-8 rule at all three dtypes instead of doubling to
     * 16 at the narrow two -- a relaxation, and the same rule hidden_size already had. */
    const uint32_t c0 = SingleLayerLstmFwd::C0F;
    const uint32_t capL0C = SingleLayerLstmCube::CAP_L0C;
    /* input_size must be C0-aligned.
     * `kChunk` no longer has to divide it: a short last block is handled in the innermost loop. */
    if (inSize % c0 != 0 || hid % SingleLayerLstmFwd::C0F != 0) {
        return false;
    }
    (void)inBytes;

    /* THREE CHUNKS, PICKED OUTERMOST FIRST, AND ONLY ONE OF THEM IS FREE OF hidden_size.
     *
     * `tChunk` is how many timesteps share one cube pass, `kChunk` how much of input_size goes to
     * L0 at once, and `nChunk` how many columns of ONE GATE are computed per cross-core round. The
     * last one is why hidden_size no longer bounds this phase: the B tile is [kChunk, nChunk], the
     * L0C accumulator [m, nChunk] and the drained UB plane [rowsMax, nChunk], so H enters only as
     * the number of rounds. It used to cap H at 1024 in fp32 and, at batch 1024, at 512 in fp16.
     *
     * tChunk descends first because it is throughput: more timesteps per pass is fewer passes. For
     * each candidate the K block is the largest divisor of input_size that fits L0A and leaves L0B
     * room for at least one fractal of N, and N then takes what all four buffers allow. */
    const uint32_t hAl = SingleLayerLstmCube::CeilAlign(hid, SingleLayerLstmCube::CUBE_BLOCK);
    /* Headroom on the UB estimate for the Bump's 32-byte rounding on the one plane it allocates,
     * plus the bias row phase A reads. Small and fixed; the kernel's own L.ubBytes is the exact
     * figure and this only has to keep the estimate from over-picking. */
    constexpr uint32_t PROJ_SLACK = 8U * 1024;

    for (uint32_t tc = steps; tc >= 1; --tc) {
        if (steps % tc != 0) {
            if (tc == 1) {
                break;
            }
            continue;
        }
        const uint32_t m = tc * mBlk;
        const uint32_t mAl = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK);
        const uint32_t rowsMax = SingleLayerLstmFwd::SPLIT ? SingleLayerLstmCube::CeilDiv(m, 2) : m;
        /* A IN L1: the whole [m, I] when it fits ALONGSIDE the B tile and the bias table, so one
         * pass of x serves every gate and every column chunk; otherwise one [m, kChunk] block,
         * reloaded inside the k loop. The second form is what makes a large input_size runnable at
         * all -- at I=2056 with 80 aligned rows the whole tile is 658 KB against L1's 512.
         *
         * THE CHOICE IS NOT MADE HERE. It depends on nChunk, which is picked further down, so
         * SingleLayerLstmFwd::ProjAResident makes it from (m, inSize, kChunk, nChunk) and
         * SingleLayerLstmProj::Layout calls the same function with the same four numbers. This
         * function only has to make sure the STREAMED tile fits, because that is the smaller of the
         * two and therefore the binding constraint either way. */

        /* K NEEDS NO DIVISOR ANY MORE -- the last block is simply shorter, the way both of phase B's
         * axes already are. Requiring one made kChunk collapse to the fractal width whenever
         * input_size had no large factor: I=2056 (8 x 257) left only 8 and 2056, and 2056 does not
         * fit L0A, so the phase ran 257 blocks of 8 columns. That schedule is slow, and it is also
         * the one on which a ragged batch produced wrong results -- one row per cluster, one C0
         * block of columns, and not the same rows twice. The mechanism there is NOT diagnosed; what
         * is established is that the shapes reaching it now pick kChunk in the hundreds instead. */
        /* TEST SCAFFOLDING, INERT WHEN UNSET. LSTM_FWD_KCHUNK caps the K block so that one shape
         * can be run with a different number of k blocks while everything else stays fixed.
         *
         * LEGACY L0C-CONTINUATION PATH: its K-block count does not change the
         * NUMBERS AT ALL. Measured at T=1 B=1 input_size=840 hidden_size=847 float32, capping the
         * block at 512, 256, 128 and 64 moved the projection's device time from 1.613 ms to
         * 0.980 ms -- so the schedule really did change -- while `y` came back bit-identical in
         * every case, 3.1948e-07 from the float64 reference each time. The accumulation order over
         * K is the cube's and the L0C accumulation across blocks is exactly its continuation, so
         * there is no accuracy lever in blocking ALONE. The compensated path below instead
         * resets L0C and drains every partial, so changing its K cap does change the arithmetic.
         * Capping downward only. No production path sets this environment variable. */
        uint32_t kStart = SingleLayerLstmCube::CeilAlign(inSize, c0);
        const bool compensated = SingleLayerLstmFwd::CompensateCubeK(inSize);
        if (compensated && kStart > SingleLayerLstmFwd::CUBE_SUM_K_CHUNK) {
            kStart = SingleLayerLstmFwd::CUBE_SUM_K_CHUNK;
        }
        if (const char* env = std::getenv("LSTM_FWD_KCHUNK")) {
            const long v = std::atol(env);
            if (v >= static_cast<long>(c0)) {
                const uint32_t cap = static_cast<uint32_t>(v) / c0 * c0;
                if (cap < kStart) {
                    kStart = cap;
                }
            }
        }
        for (uint32_t k = kStart; k >= c0; k -= c0) {
            const uint32_t kAl = SingleLayerLstmCube::CeilAlign(k, SingleLayerLstmCube::CUBE_BLOCK);
            const uint32_t a2Elems = SingleLayerLstmCube::CeilDiv(k, c0) * mAl * c0;
            if (a2Elems * FSZ > SingleLayerLstmCube::CAP_L0A) {
                continue;
            }
            /* THE STREAMED TILE IS WHAT L1 HAS TO HOLD, WHICHEVER MODE IS CHOSEN. Residency is
             * decided by SingleLayerLstmFwd::ProjAResident once nChunk is known, and that function
             * returns true only when the WHOLE tile plus this chunk's B tile and bias table fit --
             * so the binding constraint is always the smaller of the two, [m, kChunk].
             *
             * Sizing this against the whole [m, I] tile instead is what refused I=8192 H=8192 B=2:
             * that tile is exactly L1's 512 KB, every k block was rejected here before any column
             * chunk was tried, and the operator turned a shape away that streams A perfectly well. */
            const uint32_t a1Bytes =
                SingleLayerLstmCube::CeilAlign(a2Elems * FSZ, SingleLayerLstmCube::C0_BYTES);
            if (a1Bytes >= SingleLayerLstmCube::CAP_L1) {
                continue;
            }
            /* N per buffer. L0B holds [kChunk, nChunk] at the caller's width, L0C holds [m, nChunk]
             * in fp32 under the halved cap, and one drained plane is [rowsMax, nChunk] in UB. */
            uint32_t n = SingleLayerLstmCube::CAP_L0B / (kAl * FSZ);
            const uint32_t byL0C = capL0C / (mAl * FSZ);
            /* Long-K projection retains sum, correction and two scratch planes
             * beside the drain; a byte-per-lane mask is conservative. Slack
             * covers compare-repeat padding of all five planes. */
            const uint32_t ubBytesPerLane = compensated ? (5U * FSZ + 1U) : FSZ;
            const uint32_t byUb = (SingleLayerLstmCube::CAP_UB - PROJ_SLACK) / (rowsMax * ubBytesPerLane);
            if (n > byL0C) {
                n = byL0C;
            }
            if (n > byUb) {
                n = byUb;
            }
            if (n > hAl) {
                n = hAl;
            }
            n = n / SingleLayerLstmCube::CUBE_BLOCK * SingleLayerLstmCube::CUBE_BLOCK;
            /* L1 last, and it can only make n smaller. The A tile sized above is the STREAMED
             * one; if the whole tile also fits alongside this B tile the kernel will hold it
             * resident instead, and SingleLayerLstmFwd::ProjAResident -- which the kernel's Layout
             * calls with these very numbers -- is what says so. Either way this total is the one
             * that has to fit. */
            while (n >= SingleLayerLstmCube::CUBE_BLOCK) {
                const uint32_t bElems = SingleLayerLstmCube::CeilDiv(n, c0) * kAl * c0;
                const uint32_t l1Bytes =
                    a1Bytes + SingleLayerLstmCube::CeilAlign(bElems * FSZ, SingleLayerLstmCube::C0_BYTES) +
                    SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::BtElems(n) * FSZ, SingleLayerLstmCube::C0_BYTES);
                if (l1Bytes <= SingleLayerLstmCube::CAP_L1) {
                    break;
                }
                n -= SingleLayerLstmCube::CUBE_BLOCK;
            }
            if (n < SingleLayerLstmCube::CUBE_BLOCK) {
                continue;
            }
            if (n > hid) {
                n = hid; // one chunk covers the gate; hid itself need only be a multiple of 8
            }
            *tChunk = tc;
            *kChunk = k;
            *nChunk = n;
            return true;
        }
        if (tc == 1) {
            break;
        }
    }
    return false;
}

/* Phase B: does the persistent recurrence itself fit? Reads SingleLayerLstmFwd::Layout -- the very
 * object the kernel builds -- rather than re-deriving its extents.
 *
 * WHAT THIS NO LONGER BOUNDS IS hidden_size. Both axes of the recurrence GEMM are tiled and the
 * weights fall back to streaming when L1 cannot hold them, so L0A, L0B, L0C and the weight side of
 * L1 are all fixed-size whatever H is. What still scales with H is the A tile -- h_{t-1} is
 * [mBlk, H] and stays whole in L1 because every k-chunk reads a column range of it -- and, at the
 * narrow dtypes, the UB staging the widening needs. Those are what a refusal now means.
 *
 * THE ON-CHIP EXTENTS DO NOT DEPEND ON `inBytes` AND THE UB FOOTPRINT DOES. Phase B is fp32 for
 * every dtype, so the cube-side budget is counted in fp32 bytes at fp16 and bf16 too. What the
 * narrow dtypes add is in UB: two staging planes for the outputs, and the chunk that widens
 * W_hh^T. `inBytes` is passed to Layout so that L.ubBytes accounts for both. */
inline bool RecurrenceFits(uint32_t batch, uint32_t hid, uint32_t steps, uint32_t mBlk, uint32_t inBytes)
{
    if (hid == 0 || hid % SingleLayerLstmFwd::C0F != 0 || mBlk == 0 || inBytes == 0 || mBlk > batch) {
        return false;
    }
    const SingleLayerLstmFwd::Layout L(batch, hid, steps, mBlk, inBytes);
    if (L.kChunk == 0 || L.nChunk == 0) {
        return false; // not even one fractal fits L0A or L0B -- the chunk pickers said so
    }
    /* L0B HOLDS ONE [kChunk, nChunk] TILE, NOT A WHOLE GATE. Checking L.bElems here is what capped
     * hidden_size at 128: bElems is the L1 region, which is a whole gate whenever the weights are
     * resident and is then four to sixteen times the L0 tile.
     *
     * L0A LIKEWISE HOLDS `aTileElems`, not `aElems`: the whole A tile when it is resident and one
     * [m, kChunk] chunk when it is streamed. The same number sizes the L1 tile -- the two buffers
     * are resident or streamed together, and single_layer_lstm_layout.h says why they must be.
     *
     * L0C IS FOUR TILES, NOT ONE. cOff[] takes four of them from the same bump, and this line
     * compared a single tile against the whole capacity -- an under-count by 4x that never bit
     * because a gate-sized tile at H=128 is 32 KB against 256 KB. It is spelled out now because the
     * chunking changes what cElems means and a stale factor here would be invisible. */
    return L.aTileElems * sizeof(float) <= SingleLayerLstmCube::CAP_L0A &&
           L.bChunkElems * sizeof(float) <= SingleLayerLstmCube::CAP_L0B &&
           GATES * L.cElems * sizeof(float) <= SingleLayerLstmCube::CAP_L0C &&
           L.l1Bytes <= SingleLayerLstmCube::CAP_L1 && L.ubBytes <= SingleLayerLstmCube::CAP_UB;
}

/* Batch rows one cluster puts on chip at a time -- AND THE STRIDE THE GRID WALKS THE BATCH WITH.
 *
 * SingleLayerLstmFwd::PickRowsPerBlock spreads the batch over at most MAX_CLUSTERS clusters, which
 * is the right number whenever the result fits on chip. IT DOES NOT ALWAYS FIT. Rows per cluster
 * grows without bound past 16 * MAX_CLUSTERS, and h_{t-1} is [rows, H] held whole in L1, so B=16384
 * gave 1024 rows and a 2 MB A tile against L1's 512 KB. The operator refused those shapes -- "the
 * persistent recurrence does not fit on chip at hidden_size 512", on a shape whose hidden_size is
 * small and whose batch is merely large. Five of them are in the forward case set.
 *
 * THE ANSWER IS A SECOND LOOP, NOT A BIGGER BUFFER. Batch rows carry no dependency on one another:
 * row r's h_t depends on row r's h_{t-1} and on nothing else. So a cluster can run the whole T-step
 * recurrence for one block of rows and then run it again for the next block, and phase A can be
 * lifted into the same loop because it is partitioned on exactly the same rows. This function
 * returns the block size; the kernel strides over the batch by blockDim * rowChunk, which keeps
 * every cluster's blocks disjoint and leaves the ragged tail to SingleLayerLstmFwd::RowsOfBlock
 * exactly as a short last cluster already did.
 *
 * WHAT THAT COSTS. The weights are re-read per block whenever they are not L1-resident, and the
 * widening prologue is NOT repeated -- it runs once per launch, before this loop, and both images
 * are whole-grid. So the cost is proportional to the number of blocks, and the number of blocks is
 * 1 for every shape that fitted before this function existed.
 *
 * Halving rather than decrementing: both feasibility tests are monotone in the row count, every
 * value visited is a multiple of CUBE_BLOCK until it falls below it, and the whole search is a
 * dozen calls. Returns 0 when even a single row does not fit -- the caller then re-runs the two
 * tests at one row so that the refusal names which of them failed. */
inline uint32_t PickRowChunk(uint32_t batch, uint32_t hid, uint32_t steps, uint32_t inSize, uint32_t inBytes)
{
    uint32_t rows = SingleLayerLstmFwd::PickRowsPerBlock(batch, MAX_CLUSTERS);
    while (rows != 0) {
        uint32_t tc = 0;
        uint32_t kc = 0;
        uint32_t nc = 0;
        if (RecurrenceFits(batch, hid, steps, rows, inBytes) &&
            PickProjTiling(rows, inSize, hid, steps, inBytes, &tc, &kc, &nc)) {
            return rows;
        }
        if (rows == 1) {
            break;
        }
        rows = SingleLayerLstmCube::CeilDiv(rows, 2);
    }
    return 0;
}

/* Workspace, in fp32 ELEMENTS, for the image the cube reads: the fused weight as [I+H, 4H]. IT IS
 * ZERO AT FP32, where the caller's own tensor already is fp32 and the kernel aliases it.
 *
 * x NO LONGER HAS AN IMAGE. It is fp32 at every operator width -- in a stacked LSTM layer l+1's x
 * is layer l's h, which this operator hands over at fp32, and narrowing it in between is an
 * intermediate rounding the reference does not do. ProjInputImageFloats is kept because the unit
 * tests pin its arithmetic, and both tiling paths now add zero for it.
 *
 * ONE COPY FOR THE WHOLE GRID. Every cluster reads all of w, so a per-cluster copy would multiply
 * this by blockDim and put a shape ceiling back into workspace. The weight
 * image is the larger of the two whenever 4H*(I+H) exceeds T*B*I, which is the usual case at small
 * T; it doubles the memory the weights occupy while the kernel runs.
 *
 * uint64 because these are element COUNTS of tensors the caller already holds -- 4H*(I+H) passes
 * 4 G elements before the caller's own weight does, and the sum is what the offsets are built
 * from. The caller narrows once, after the total is known. */
inline uint64_t ProjInputImageFloats(uint32_t steps, uint32_t batch, uint32_t inSize, uint32_t inBytes)
{
    if (inBytes == sizeof(float)) {
        return 0;
    }
    return static_cast<uint64_t>(steps) * batch * inSize;
}

inline uint64_t WeightImageFloats(uint32_t inSize, uint32_t hid, uint32_t inBytes)
{
    if (inBytes == sizeof(float)) {
        return 0;
    }
    return static_cast<uint64_t>(inSize + hid) * GATES * hid;
}

// Prototype: reserve both planes at 16-bit widths; FP16 does not execute repair.
inline uint64_t OverflowRepairPlaneFloats(uint32_t batch,uint32_t hid,uint32_t inBytes)
{
    return inBytes==2 ? static_cast<uint64_t>(batch)*GATES*hid : 0;
}
inline uint64_t OverflowGuardFloats(uint32_t inBytes)
{
    static_assert(MAX_CLUSTERS==SingleLayerLstmOverflow::GUARD_MAX_CLUSTERS,"guard cluster budget mismatch");
    return inBytes==2 ? 3ULL*MAX_CLUSTERS*SingleLayerLstmOverflow::GUARD_RECORD_FLOATS : 0;
}

} // namespace SingleLayerLstmBudget

#endif // OPS_RNN_SINGLE_LAYER_LSTM_BUDGET_H
