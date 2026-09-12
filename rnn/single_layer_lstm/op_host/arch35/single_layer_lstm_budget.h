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
    const uint32_t c0 = SingleLayerLstmCube::C0_BYTES / inBytes;
    /* THE L0C CAP IS HALVED AT 2-BYTE OPERANDS, AND THAT IS A MEASURED BOUND WITH NO EXPLANATION
     * BEHIND IT YET.
     *
     * L0C is fp32 whatever the cube was fed, so on paper its capacity should not depend on the
     * operand width at all. Measured on Ascend950PR_9599 through the direct-launch testkit, it does:
     *
     *     L0C tile   operands   result
     *     112 KB     fp16       passes            (m=448 H=64, and m=896 H=32)
     *     128 KB     fp16       passes            (m=512 H=64)
     *     160 KB     fp16       passes            (m=640 H=64)
     *     168 KB     fp16       AICORE error 171  (m=896 H=48)
     *     192 KB     fp16       AICORE error 171  (m=768 H=64)
     *     224 KB     fp16       AICORE error 171  (m=896 H=64)
     *     224 KB     fp32       passes            (m=896 H=64)
     *
     * The message is "A multi-bit ECC error occurs when fixpipe reads L0C", raised on the AIC, at a
     * footprint the fp32 path runs clean. It is order-dependent across launches -- the same shape
     * can pass once and then fail three times in a row depending on what ran before -- which is what
     * reading never-written L0C looks like. THE RULE BEHIND THE 160/168 KB BOUNDARY IS NOT KNOWN,
     * and matching what fp32 would have chosen is not sufficient either: at input_size 16 the two
     * dtypes pick the SAME chunk, and only the narrow one faults.
     *
     * So the cap is set to half, which is under every measured-good point with margin and is one
     * rule rather than a fitted number. What it costs is phase A throughput at fp16 and bf16: half
     * the timesteps per cube pass, so twice the passes. Raise it only together with an explanation
     * of the boundary above -- not because L0C is fp32 and "should" not care, which is exactly the
     * reasoning the measurement contradicts.
     *
     * L0A, L0B, L1 and UB keep the real width. No fault was observed on any of them, and inflating
     * them would refuse shapes that run. */
    const uint32_t capL0C = (inBytes < FSZ) ? (SingleLayerLstmCube::CAP_L0C / 2) : SingleLayerLstmCube::CAP_L0C;
    /* AND A SECOND, SEPARATE NARROW-OPERAND BOUND: THE M EXTENT ITSELF. Same device error, same
     * absence of an explanation, and it is NOT the byte cap above wearing a different hat -- the
     * faults below sit well inside it.
     *
     *     m (aligned)  n (aligned)  operands  result
     *     1024         16           fp16      passes     (T=512 B=8 I=16 H=16)
     *     1344         16           fp16      passes     (T=672 B=8 I=16 H=16)
     *     1360         16           fp16      AICORE error 171   (T=680, 87 KB of L0C)
     *     1408 .. 1792 16           fp16      AICORE error 171
     *     2048         16           fp16      AICORE error 171   (T=1024 B=8 I=8 H=16)
     *     2048         16           fp32      passes             -- the same shape, fp32 operands
     *     1344         16           fp16      AICORE error 171   at mBlk=3, blockDim=1
     *
     * So the fault is not a function of the L0C footprint: 87 KB faults while 112 KB and 160 KB
     * pass, and one of the faulting points passes at fp32 with byte-for-byte the same L0C tile. It
     * does track the M extent, and at mBlk=3 it appears lower still, which is why the bound is set
     * at 1024 rather than just under the 1344 that passed: 1024 is measured good, is a third below
     * the lowest observed fault, and is the M the shipped kernel actually reached at H=32, where
     * the byte cap held m to 1024 on its own. That is why the bound was invisible until the N axis
     * was tiled -- once one gate no longer had to fit L0C whole, nothing kept M small.
     *
     * The last row is reproducible on the unmodified kernel as well, so it is a pre-existing defect
     * this bound also closes rather than one the tiling introduced.
     *
     * Raise it only together with an explanation of the boundary. "L0C is fp32 and should not care
     * about the operand width" is the reasoning the measurements above contradict twice. */
    const uint32_t capM = (inBytes < FSZ) ? 1024U : 0U; // 0 = no bound
    /* input_size must be C0-aligned, and `kChunk` must DIVIDE I exactly. A ragged K tail would need
     * a different fractal count on the last block, i.e. a second code path in the innermost loop --
     * the kind of asymmetry that is right on the shapes you tried and wrong on the rest.
     * hidden_size is checked against the FP32 fractal, which is phase B's and the epilogue's; see
     * the note above for why it is not raised to c0 here. */
    if (inSize % c0 != 0 || hid % SingleLayerLstmFwd::C0F != 0) {
        return false;
    }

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
        if (capM != 0 && mAl > capM) {
            if (tc == 1) {
                break; // mBlk alone is over the bound: no tChunk can fix it
            }
            continue;
        }
        const uint32_t rowsMax = SingleLayerLstmFwd::SPLIT ? SingleLayerLstmCube::CeilDiv(m, 2) : m;
        /* A: the whole [m, I] stays in L1 for the chunk; only [m, kChunk] goes to L0A per k block. */
        const uint32_t a1Elems = SingleLayerLstmCube::CeilDiv(inSize, c0) * mAl * c0;
        const uint32_t a1Bytes = SingleLayerLstmCube::CeilAlign(a1Elems * inBytes, SingleLayerLstmCube::C0_BYTES);
        if (a1Bytes >= SingleLayerLstmCube::CAP_L1) {
            if (tc == 1) {
                break;
            }
            continue;
        }

        for (uint32_t k = inSize; k >= c0; k -= c0) {
            if (inSize % k != 0) {
                continue;
            }
            const uint32_t kAl = SingleLayerLstmCube::CeilAlign(k, SingleLayerLstmCube::CUBE_BLOCK);
            const uint32_t a2Elems = SingleLayerLstmCube::CeilDiv(k, c0) * mAl * c0;
            if (a2Elems * inBytes > SingleLayerLstmCube::CAP_L0A) {
                continue;
            }
            /* N per buffer. L0B holds [kChunk, nChunk] at the caller's width, L0C holds [m, nChunk]
             * in fp32 under the halved cap, and one drained plane is [rowsMax, nChunk] in UB. */
            uint32_t n = SingleLayerLstmCube::CAP_L0B / (kAl * inBytes);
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
                    a1Bytes + SingleLayerLstmCube::CeilAlign(bElems * inBytes, SingleLayerLstmCube::C0_BYTES) +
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
    if (hid == 0 || hid % SingleLayerLstmFwd::C0F != 0 || mBlk == 0 || inBytes == 0 || batch % mBlk != 0) {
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

/* Workspace, in fp32 ELEMENTS, for the fp32 image of W_hh^T -- 0 in every case but one.
 *
 * It is needed only when the caller's dtype is narrow AND the four gates no longer stay resident in
 * L1. At fp32 the cube streams the caller's own `w`; when the gates are resident the AIVs widen
 * straight into L1 and memory is never involved. ONE copy for the whole grid: every cluster reads
 * all of W, so a per-cluster copy would multiply this by blockDim and reintroduce a hidden_size
 * ceiling in workspace instead of in L1.
 *
 * Call it with the SAME arguments RecurrenceFits was given. It builds the same Layout and reads the
 * same `wResident`, so the host cannot allocate for one mode while the kernel runs the other. */
inline uint32_t RecurrenceWeightImageFloats(uint32_t batch, uint32_t hid, uint32_t steps, uint32_t mBlk,
                                           uint32_t inBytes)
{
    if (inBytes == sizeof(float) || hid == 0 || mBlk == 0 || batch % mBlk != 0) {
        return 0;
    }
    const SingleLayerLstmFwd::Layout L(batch, hid, steps, mBlk, inBytes);
    return L.wResident ? 0U : GATES * hid * hid;
}

} // namespace SingleLayerLstmBudget

#endif // OPS_RNN_SINGLE_LAYER_LSTM_BUDGET_H
