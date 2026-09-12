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
        /* A IN L1: the whole [m, I] when it fits, so one pass of x serves every gate and every
         * column chunk; otherwise one [m, kChunk] block, reloaded inside the k loop. The second
         * form is what makes a large input_size runnable at all -- at I=2056 with 80 aligned rows
         * the whole tile is 658 KB against L1's 512, and that shape used to be refused here.
         * SingleLayerLstmProj::Layout makes the same choice from the same expression. */
        const uint32_t aWhole = SingleLayerLstmCube::CeilDiv(inSize, c0) * mAl * c0;
        const bool aResident = (static_cast<uint64_t>(aWhole) * FSZ <= SingleLayerLstmCube::CAP_L1);

        /* K NEEDS NO DIVISOR ANY MORE -- the last block is simply shorter, the way both of phase B's
         * axes already are. Requiring one made kChunk collapse to the fractal width whenever
         * input_size had no large factor: I=2056 (8 x 257) left only 8 and 2056, and 2056 does not
         * fit L0A, so the phase ran 257 blocks of 8 columns. That schedule is slow, and it is also
         * the one on which a ragged batch produced wrong results -- one row per cluster, one C0
         * block of columns, and not the same rows twice. The mechanism there is NOT diagnosed; what
         * is established is that the shapes reaching it now pick kChunk in the hundreds instead. */
        for (uint32_t k = SingleLayerLstmCube::CeilAlign(inSize, c0); k >= c0; k -= c0) {
            const uint32_t kAl = SingleLayerLstmCube::CeilAlign(k, SingleLayerLstmCube::CUBE_BLOCK);
            const uint32_t a2Elems = SingleLayerLstmCube::CeilDiv(k, c0) * mAl * c0;
            if (a2Elems * FSZ > SingleLayerLstmCube::CAP_L0A) {
                continue;
            }
            /* The L1 A tile follows the same k block when it is not resident, so it is sized here
             * rather than outside the loop. */
            const uint32_t a1Bytes = SingleLayerLstmCube::CeilAlign((aResident ? aWhole : a2Elems) * FSZ,
                                                                    SingleLayerLstmCube::C0_BYTES);
            if (a1Bytes >= SingleLayerLstmCube::CAP_L1) {
                continue;
            }
            /* N per buffer. L0B holds [kChunk, nChunk] at the caller's width, L0C holds [m, nChunk]
             * in fp32 under the halved cap, and one drained plane is [rowsMax, nChunk] in UB. */
            uint32_t n = SingleLayerLstmCube::CAP_L0B / (kAl * FSZ);
            const uint32_t byL0C = capL0C / (mAl * FSZ);
            const uint32_t byUb = (SingleLayerLstmCube::CAP_UB - PROJ_SLACK) / (rowsMax * FSZ);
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
            /* L1 last, and it can only make n smaller. A is fixed for this tc, so the B tile and
             * the bias tile take what is left. */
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

/* Workspace, in fp32 ELEMENTS, for the two images the cube reads: x as [T, B, I] and the fused
 * weight as [I+H, 4H]. BOTH ARE ZERO AT FP32, where the caller's own tensors already are fp32 and
 * the kernel aliases them.
 *
 * ONE COPY FOR THE WHOLE GRID. Every cluster reads all of w and its own rows of x, so a per-cluster
 * copy would multiply this by blockDim and put a shape ceiling back into workspace. The weight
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

} // namespace SingleLayerLstmBudget

#endif // OPS_RNN_SINGLE_LAYER_LSTM_BUDGET_H
