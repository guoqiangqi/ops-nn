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
                           uint32_t* tChunk, uint32_t* kChunk)
{
    constexpr uint32_t FSZ = static_cast<uint32_t>(sizeof(float));
    *tChunk = 0;
    *kChunk = 0;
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
    /* input_size must be C0-aligned, and `kChunk` must DIVIDE I exactly. A ragged K tail would need
     * a different fractal count on the last block, i.e. a second code path in the innermost loop --
     * the kind of asymmetry that is right on the shapes you tried and wrong on the rest.
     * hidden_size is checked against the FP32 fractal, which is phase B's and the epilogue's; see
     * the note above for why it is not raised to c0 here. */
    if (inSize % c0 != 0 || hid % SingleLayerLstmFwd::C0F != 0) {
        return false;
    }

    // Largest K block whose [kChunk, H] B tile fits L0B, subject to dividing I exactly.
    uint32_t kb = 0;
    for (uint32_t k = inSize; k >= c0; k -= c0) {
        if (inSize % k != 0) {
            continue;
        }
        const uint32_t bElems = SingleLayerLstmCube::CeilDiv(hid, c0) * SingleLayerLstmCube::CeilAlign(k, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        if (bElems * inBytes <= SingleLayerLstmCube::CAP_L0B) {
            kb = k;
            break;
        }
    }
    if (kb == 0) {
        return false;
    }
    const uint32_t bElems = SingleLayerLstmCube::CeilDiv(hid, c0) * SingleLayerLstmCube::CeilAlign(kb, SingleLayerLstmCube::CUBE_BLOCK) * c0;
    const uint32_t bBytes = SingleLayerLstmCube::CeilAlign(bElems * inBytes, SingleLayerLstmCube::C0_BYTES);
    /* The bias tile in L1. It is fp32 and it is NOT part of the B tile, and it was missing from this
     * sum until the dtype width made every term here have to be named explicitly: the kernel's
     * SingleLayerLstmProj::Layout takes BtElems(hid) floats of L1 after the A and B tiles, so a
     * budget without it accepts a shape whose L1 is that much over. It is 512 bytes at H=128 against
     * a 512 KB cap, which is exactly why it survived -- an under-count that only bites at the
     * boundary is the kind this file exists to keep out. */
    const uint32_t biasBytes = SingleLayerLstmCube::CeilAlign(SingleLayerLstmCube::BtElems(hid) * FSZ, SingleLayerLstmCube::C0_BYTES);

    const uint32_t rows = SingleLayerLstmFwd::SPLIT ? SingleLayerLstmCube::CeilDiv(mBlk, 2) : mBlk; // rows one AIV drains
    /* tChunk must DIVIDE T exactly. The A tile lays row r's timesteps at NZ rows
     * [r*tChunk, r*tChunk + tc), so a short last chunk leaves GAPS between the batch rows -- the M
     * extent stops being tc*mBlk and the Fixpipe split stops matching. Restricting to divisors
     * removes the partial chunk instead of adding a second addressing path for it. */
    for (uint32_t tc = steps; tc >= 1; --tc) {
        if (steps % tc != 0) {
            continue;
        }
        const uint32_t m = tc * mBlk;
        // A: the whole [m, I] stays in L1 for the chunk; only [m, kChunk] goes to L0A per k block.
        const uint32_t a1Elems = SingleLayerLstmCube::CeilDiv(inSize, c0) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t a2Elems = SingleLayerLstmCube::CeilDiv(kb, c0) * SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * c0;
        const uint32_t cElems = SingleLayerLstmCube::CeilAlign(m, SingleLayerLstmCube::CUBE_BLOCK) * SingleLayerLstmCube::CeilAlign(hid, SingleLayerLstmCube::CUBE_BLOCK);
        const uint32_t l1Bytes = SingleLayerLstmCube::CeilAlign(a1Elems * inBytes, SingleLayerLstmCube::C0_BYTES) + bBytes + biasBytes;
        const uint32_t ubBytes = SingleLayerLstmCube::CeilAlign(tc * rows * hid * FSZ, SingleLayerLstmCube::C0_BYTES) // drained plane
                                 + SingleLayerLstmCube::CeilAlign(GATES * hid * FSZ, SingleLayerLstmCube::C0_BYTES);  // the bias row
        if (a2Elems * inBytes <= SingleLayerLstmCube::CAP_L0A && cElems * FSZ <= capL0C && l1Bytes <= SingleLayerLstmCube::CAP_L1 &&
            ubBytes <= SingleLayerLstmCube::CAP_UB) {
            *tChunk = tc;
            *kChunk = kb;
            return true;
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
 * every dtype, so L0A, L0B, L0C and L1 are what they always were -- which is why hidden_size's
 * ceiling stays near 128 at fp16 and bf16 instead of rising to 176. What the narrow dtypes add is
 * in UB: two staging planes for the outputs, and the chunk that widens W_hh^T. `inBytes` is passed
 * to Layout so that L.ubBytes accounts for both. */
inline bool RecurrenceFits(uint32_t batch, uint32_t hid, uint32_t steps, uint32_t mBlk, uint32_t inBytes)
{
    if (hid == 0 || hid % SingleLayerLstmFwd::C0F != 0 || mBlk == 0 || inBytes == 0 || batch % mBlk != 0) {
        return false;
    }
    const SingleLayerLstmFwd::Layout L(batch, hid, steps, mBlk, inBytes);
    return L.aElems * sizeof(float) <= SingleLayerLstmCube::CAP_L0A && L.bElems * sizeof(float) <= SingleLayerLstmCube::CAP_L0B &&
           L.cElems * sizeof(float) <= SingleLayerLstmCube::CAP_L0C && L.l1Bytes <= SingleLayerLstmCube::CAP_L1 && L.ubBytes <= SingleLayerLstmCube::CAP_UB;
}

} // namespace SingleLayerLstmBudget

#endif // OPS_RNN_SINGLE_LAYER_LSTM_BUDGET_H
