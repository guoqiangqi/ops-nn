/*!
 * \file grad_budget.h
 * \brief BlockLstmGradV2's four tiling parameters, picked on the host over the kernel's own layout.
 *
 * Its own header so `TilingFunc`, the raw-launch probe and a host-side test all call THE SAME
 * function. A tiling one step too large overflows L0A/L0B/L0C on chip with no error anywhere, so
 * "it looked right" is not an acceptable level of assurance for this arithmetic.
 *
 * ⚠ THE SEARCH IS ORDERED, NOT JOINT, AND THAT IS SOUND ONLY BECAUSE THE PHASES SHARE L1/L0/UB BY
 * **MAX** RATHER THAN BY SUM. Shrinking one phase can never make another infeasible, so phase B is
 * fixed first against a minimal phase C and phase C is then searched against the real phase B. The
 * final `Layout` is re-checked as a whole regardless -- the check is cheap and the invariant is not
 * obvious enough to leave implicit.
 *
 * Plain C++ (blstm_grad_layout.h -> onchip_budget.h, no AscendC), so it builds under g++.
 */
#ifndef GRAD_BUDGET_H
#define GRAD_BUDGET_H

#include "block_lstm_grad_tiling.h"

namespace blg {

/* Sets the four chunk parameters and returns true, or returns false -- in which case the caller
 * must REFUSE. Clamping to something that does not fit is the failure this file exists to avoid.
 *
 * ⚠ THE C0 GATE IS GONE: callers pass I/H ALREADY PADDED to the dtype's c0 (padI/padH,
 * block_lstm_grad_tiling.cpp). `c0Step` is that same c0: the iChunk search steps by it so a
 * chunk is always expressible in whole fractals of the ACTUAL dtype (16 at fp16, 8 at fp32).
 * The element counts this file derives use blg::C0F (=8) regardless -- safe because a value
 * padded to 16 is also a multiple of 8, and any 8-granular count of a 16-padded extent equals
 * the 16-granular one exactly. */
inline bool PickGradTiling(uint32_t B, uint32_t I, uint32_t H, uint32_t T, uint32_t seqMax,
                           uint32_t mBlk, uint32_t* tcX, uint32_t* iChunk, uint32_t* tcW,
                           uint32_t* jChunk, uint32_t c0Step = C0F)
{
    *tcX = 0; *iChunk = 0; *tcW = 0; *jChunk = 0;
    if (B == 0 || I == 0 || H == 0 || T == 0 || mBlk == 0 || B % mBlk != 0) {
        return false;
    }
    if (I % c0Step != 0 || H % c0Step != 0) {
        return false;
    }

    /* ---- phase B: (tcX, iChunk), largest first ------------------------------------------------
     * ⚠ iChunk must DIVIDE padI. It need not -- a short last chunk is handled -- but the L0B tile is
     * allocated for the full iChunk and the drain's UB pitch changes with the chunk, so allowing a
     * ragged one adds a second addressing case for no gain: I is a model constant, not a shape the
     * caller varies. */
    bool foundB = false;
    for (uint32_t ic = I; ic >= c0Step && !foundB; ic -= c0Step) {
        if (I % ic != 0) {
            continue;
        }
        for (uint32_t tc = T; tc >= 1; --tc) {
            const Layout probe(B, I, H, T, seqMax, mBlk, tc, ic, 1, C0F);
            if (probe.ok) {
                *tcX = tc;
                *iChunk = ic;
                foundB = true;
                break;
            }
        }
    }
    if (!foundB) {
        return false;
    }

    /* ---- phase C: (tcW, jChunk), largest first ------------------------------------------------
     * jChunk walks down in whole fractals: below 16 the transposed A load still works, but every
     * step buys back a fraction of one Mmad and costs a whole extra pass over K. */
    const uint32_t jMax = (I > H) ? I : H;
    for (uint32_t jc = ch::CeilAlign(jMax, ch::CUBE_BLOCK); jc >= C0F; jc -= C0F) {
        for (uint32_t tc = T; tc >= 1; --tc) {
            const Layout probe(B, I, H, T, seqMax, mBlk, *tcX, *iChunk, tc, jc);
            if (probe.ok) {
                *tcW = tc;
                *jChunk = jc;
                return true;
            }
        }
    }
    return false;
}

/* Does phase A -- the part with no tiling knob at all -- fit? Split out so a refusal can say WHICH
 * thing is too big: phase A streams W_hh in K chunks from fp32 H=144 up (see the Layout), so its
 * ceiling is the narrowest chunk tile, not W_hh residency. */
inline bool RecurrenceFits(uint32_t B, uint32_t I, uint32_t H, uint32_t T, uint32_t mBlk)
{
    const Layout probe(B, I, H, T, T, mBlk, 1, (I >= C0F) ? C0F : I, 1, C0F);
    return probe.ok;
}

/* ---- v1.1: row-chunked large-B support ------------------------------------------------
 *
 * The grad kernel is ragged-tail native (blockBase..min(blockBase+mBlk, B) everywhere), so the
 * ONLY thing the host has to do for B beyond the resident capacity is pick a SMALLER per-cluster
 * row count: every phase then addresses through the same Layout with mBlk' rows and the last
 * cluster simply owns fewer. This picker walks mBlk down the powers of two and returns the first
 * value whose full Layout (rec + dX + dW, all three phases) fits. It mirrors the forward's
 * PickRecurWave row-chunking, minus the slab half (the grad recurrence keeps full-width planes;
 * large H is served by phase A's W_hh K-streaming inside the Layout itself). */
inline bool PickGradRowChunk(uint32_t B, uint32_t I, uint32_t H, uint32_t T, uint32_t seqMax,
                             uint32_t mBlkFull, uint32_t* mBlkOut, uint32_t* tcX, uint32_t* iChunk,
                             uint32_t* tcW, uint32_t* jChunk, uint32_t c0Step = C0F)
{
    uint32_t m = mBlkFull;
    while (m >= 1) {
        if (PickGradTiling(B, I, H, T, seqMax, m, tcX, iChunk, tcW, jChunk, c0Step)) {
            *mBlkOut = m;
            return true;
        }
        if (m == 1) {
            break;
        }
        m /= 2;
    }
    return false;
}

}   // namespace blg

#endif   // GRAD_BUDGET_H
