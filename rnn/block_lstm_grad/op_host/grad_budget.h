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
 * thing is too big: phase A is bounded by `W_hh` resident in L1 (H <= 168 at fp32), and no choice
 * of chunk sizes can move that. */
inline bool RecurrenceFits(uint32_t B, uint32_t I, uint32_t H, uint32_t T, uint32_t mBlk)
{
    const Layout probe(B, I, H, T, T, mBlk, 1, (I >= C0F) ? C0F : I, 1, C0F);
    return probe.ok;
}

}   // namespace blg

#endif   // GRAD_BUDGET_H
