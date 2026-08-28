/*!
 * \file proj_budget.h
 * \brief Phase A (input projection) on-chip budget: the time chunk and the K block.
 *
 * Its own header so `TilingFunc` and a host-side test can call THE SAME function. A tiling that
 * hands back a chunk one step too large overflows L0A/L0B/L0C on chip with no error anywhere -- so
 * "it looked right" is not an acceptable level of assurance for this arithmetic. `test_budget.cpp`
 * checks it against the capacities independently, including the shapes that must be REFUSED.
 *
 * Plain C++ (fwd_layout.h -> onchip_budget.h, no AscendC), so it builds under g++ with op_host.
 *
 *   L1  : 512 KB  per AIV          CAP_L1
 *   L0A :  64 KB                   CAP_L0A
 *   L0B :  64 KB                   CAP_L0B
 *   L0C :  64 KB                   CAP_L0C
 *   UB  : 256 KB  per AIV          CAP_UB
 *
 * The fractal is always 512 BYTES: 16x8 at fp32, 16x16 at fp16. dtypeSize (2 or 4) lets the
 * same budget math serve both data types.
 */
#ifndef PROJ_BUDGET_H
#define PROJ_BUDGET_H
#include <cstdint>
#include "block_lstm_tiling.h"

namespace blv2 {

constexpr uint32_t MAX_CLUSTERS = 32;

/* Phase A: does the input projection ([x, h_prev] @ W) fit, and how to tile it?
 *
 * The projection GEMM is [m, I+H] x [I+H, 4H], run tile-by-tile (tile = [m, kChunk] x [kChunk, H]).
 * `m` grows with tChunk: one timestep adds one row per batch-in-cluster. We need the largest tChunk
 * that fits and divides T, and the largest kChunk that fits and divides I.
 *
 * Sets *tChunk and *kChunk and returns true, or returns false -- in which case the caller must
 * REFUSE. Clamping to something that does not fit is the failure this whole file exists to avoid.
 */
inline bool PickProjTiling(uint32_t mBlk, uint32_t inSize, uint32_t hid, uint32_t steps,
                           uint32_t* tChunk, uint32_t* kChunk, uint32_t dtypeSize = 4)
{
    const uint32_t FSZ = dtypeSize;
    const uint32_t c0 = ch::C0_BYTES / dtypeSize;
    *tChunk = 0;
    *kChunk = 0;
    if (mBlk == 0 || inSize == 0 || hid == 0 || steps == 0) {
        return false;
    }
    /* ⚠ THE C0 GATE IS GONE: callers pass I/H ALREADY PADDED (padI = CeilAlign(I, c0),
     * padH = CeilAlign(H, c0)) -- see block_lstm_tiling.cpp. The budget arithmetic below was
     * already CeilDiv-based and therefore pad-correct; the old `inSize % c0` refusal moved
     * into the caller, which now pads instead of refusing (TF parity: BlockLSTM accepts any
     * I/H). `kChunk` must still DIVIDE padI exactly -- a ragged K tail would need a second
     * addressing path in the innermost loop. The last K block simply runs with a dirty tail:
     * Mmad honours mp.k exactly and pad lanes do not contribute (measured, cube_helper.h). */

    // Largest K block whose [kChunk, H] B tile fits L0B, subject to dividing padI exactly.
    uint32_t kb = 0;
    for (uint32_t k = inSize; k >= c0; k -= c0) {
        if (inSize % k != 0) {
            continue;
        }
        const uint32_t bElems = ch::CeilDiv(hid, c0) * ch::CeilAlign(k, ch::CUBE_BLOCK) * c0;
        if (bElems * FSZ <= ch::CAP_L0B) {
            kb = k;
            break;
        }
    }
    if (kb == 0) {
        return false;
    }
    const uint32_t bElems = ch::CeilDiv(hid, c0) * ch::CeilAlign(kb, ch::CUBE_BLOCK) * c0;
    const uint32_t bBytes = ch::CeilAlign(bElems * FSZ, ch::C0_BYTES);

    const uint32_t rows = fwd::SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk;   // rows one AIV drains

    /* ⚠ tChunk must DIVIDE T exactly. The A tile lays row r's timesteps at NZ rows
     * [r*tChunk, r*tChunk + tc), so a short last chunk leaves GAPS between the batch rows -- the
     * M extent stops being tc*mBlk and the Fixpipe split stops matching. Restricting to divisors
     * removes the partial chunk instead of adding a second addressing path for it. */
    for (uint32_t tc = steps; tc >= 1; --tc) {
        if (steps % tc != 0) {
            continue;
        }
        const uint32_t m = tc * mBlk;
        // A: the whole [m, I] stays in L1 for the chunk; only [m, kChunk] goes to L0A per k block.
        const uint32_t a1Elems = ch::CeilDiv(inSize, c0) * ch::CeilAlign(m, ch::CUBE_BLOCK) * c0;
        const uint32_t a2Elems = ch::CeilDiv(kb, c0) * ch::CeilAlign(m, ch::CUBE_BLOCK) * c0;
        const uint32_t cElems = ch::CeilAlign(m, ch::CUBE_BLOCK) * ch::CeilAlign(hid, ch::CUBE_BLOCK);
        const uint32_t l1Bytes = ch::CeilAlign(a1Elems * FSZ, ch::C0_BYTES) + bBytes;
        const uint32_t ubBytes = ch::CeilAlign(tc * rows * hid * FSZ, ch::C0_BYTES)   // drained plane
                                 + ch::CeilAlign(fwd::GATES * hid * FSZ, ch::C0_BYTES);    // the bias row
        if (a2Elems * FSZ <= ch::CAP_L0A && cElems * FSZ <= ch::CAP_L0C &&
            l1Bytes <= ch::CAP_L1 && ubBytes <= ch::CAP_UB) {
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

/* Phase B: does the persistent recurrence itself fit? Reads `fwd::Layout` -- the very object the
 * kernel builds -- rather than re-deriving its extents. */
inline bool RecurrenceFits(uint32_t B, uint32_t H, uint32_t T, uint32_t mBlk, uint32_t dtypeSize = 4)
{
    const uint32_t c0 = ch::C0_BYTES / dtypeSize;
    if (H == 0 || mBlk == 0 || B % mBlk != 0) {
        return false;
    }
    /* H is the PADDED extent here (caller passes padH). The Layout math itself is
     * CeilDiv-based and needs no gate. */
    const fwd::Layout L(B, H, T, mBlk, dtypeSize);
    return L.aElems * dtypeSize <= ch::CAP_L0A && L.bElems * dtypeSize <= ch::CAP_L0B &&
           L.cElems * dtypeSize <= ch::CAP_L0C && L.l1Bytes <= ch::CAP_L1 &&
           L.ubBytes <= ch::CAP_UB;
}

}   // namespace blv2

#endif   // PROJ_BUDGET_H
