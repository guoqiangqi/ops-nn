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
 */
#ifndef PROJ_BUDGET_H
#define PROJ_BUDGET_H

#include "../op_kernel/arch35/fwd_layout.h"

namespace blv2 {

constexpr uint32_t GATES = 4;
constexpr uint32_t MAX_CLUSTERS = 32;

/* Phase A computes `igates = x @ w[0:I] + b` for the rows THIS cluster will recur over.
 * Per pass: A = [tChunk*mBlk, kChunk], B = w[k0:k0+kChunk, g*H:(g+1)*H] = [kChunk, H],
 * accumulating over k into one L0C tile [tChunk*mBlk, H], one gate at a time.
 *
 * ⚠ CHUNKED OVER TIME, NEVER OVER BATCH ROWS. A cluster must end up holding the projection for
 * exactly the rows it will then recur over. Chunking the other way makes phase B read another
 * cluster's bytes, and the single-launch design has no grid barrier to make that safe.
 *
 * ⚠⚠ K MUST BE BLOCKED TOO, AND THAT IS NOT OPTIONAL. The B operand is [I, H], so at I=256 H=128
 * it is 128 KB against L0B's 64 KB -- and I is an INPUT dimension, not something the shapes we
 * happen to test keep small. A time-only chunking silently refuses (or worse, overflows) every
 * shape with a wide input. This was caught by test_budget.cpp, not by inspection.
 *
 * ⚠ PHASE A AND PHASE B DO NOT OCCUPY L1 AT THE SAME TIME, so the budget is the MAX of the two,
 * not their sum: phase A's tiles are dead before phase B loads its resident `W_hh^T`. Summing
 * them would reject shapes that in fact run.
 *
 * ⚠ ONE GATE AT A TIME through a single L0C tile and a single UB plane. Four L0C tiles are the
 * phase-B shape, but phase A's M is `tChunk*mBlk` rather than `mBlk`, so four of them blow the
 * 256 KB. Serialising the gates costs a PipeBarrier each and buys back 4x the M range.
 *
 * Sets *tChunk and *kChunk and returns true, or returns false -- in which case the caller must
 * REFUSE. Clamping to something that does not fit is the failure this whole file exists to avoid.
 */
inline bool PickProjTiling(uint32_t mBlk, uint32_t inSize, uint32_t hid, uint32_t steps,
                           uint32_t* tChunk, uint32_t* kChunk)
{
    constexpr uint32_t FSZ = (uint32_t)sizeof(float);
    const uint32_t c0 = fwd::C0F;
    *tChunk = 0;
    *kChunk = 0;
    if (mBlk == 0 || inSize == 0 || hid == 0 || steps == 0) {
        return false;
    }
    /* ⚠ Both extents must be C0-aligned, and `kChunk` must DIVIDE I exactly. A ragged K tail would
     * need a different fractal count on the last block, i.e. a second code path in the innermost
     * loop -- the kind of asymmetry that is right on the shapes you tried and wrong on the rest. */
    if (inSize % c0 != 0 || hid % c0 != 0) {
        return false;
    }

    // Largest K block whose [kChunk, H] B tile fits L0B, subject to dividing I exactly.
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
                                 + ch::CeilAlign(GATES * hid * FSZ, ch::C0_BYTES);    // the bias row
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
inline bool RecurrenceFits(uint32_t B, uint32_t H, uint32_t T, uint32_t mBlk)
{
    if (H == 0 || H % fwd::C0F != 0 || mBlk == 0 || B % mBlk != 0) {
        return false;
    }
    const fwd::Layout L(B, H, T, mBlk);
    return L.aElems * sizeof(float) <= ch::CAP_L0A && L.bElems * sizeof(float) <= ch::CAP_L0B &&
           L.cElems * sizeof(float) <= ch::CAP_L0C && L.l1Bytes <= ch::CAP_L1 &&
           L.ubBytes <= ch::CAP_UB;
}

}   // namespace blv2

#endif   // PROJ_BUDGET_H
