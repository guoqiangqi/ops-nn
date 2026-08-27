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
 * \file lstm_grad_budget.h
 * \brief LstmGrad's four chunk parameters, picked on the host over the kernel's own layout.
 *
 * Its own header so LstmGradTilingFunc and the host-side unit test call THE SAME function. A tiling
 * one step too large overflows L0A/L0B/L0C on chip with no error anywhere, so "it looked right" is
 * not an acceptable level of assurance for this arithmetic.
 *
 * THE SEARCH IS ORDERED, NOT JOINT, AND THAT IS SOUND ONLY BECAUSE THE PHASES SHARE L1/L0/UB BY
 * **MAX** RATHER THAN BY SUM. Shrinking one phase can never make another infeasible, so phase B is
 * fixed first against a minimal phase C and phase C is then searched against the real phase B. The
 * final Layout is re-checked as a whole regardless -- the check is cheap and the invariant is not
 * obvious enough to leave implicit.
 *
 * `fwd::PickRowsPerBlock` and `lstmtiling::MAX_CLUSTERS` are reused from the forward's budget header
 * rather than restated: the two operators MUST agree on the row split, because the backward reads
 * archive planes the forward wrote and the whole no-grid-barrier argument rests on both partitioning
 * the batch the same way. Two copies of that rule are free to drift.
 *
 * Plain C++ (no AscendC), so it builds under g++ with op_host.
 */
#ifndef OPS_RNN_LSTM_GRAD_BUDGET_H
#define OPS_RNN_LSTM_GRAD_BUDGET_H

#include "../../op_kernel/arch35/lstm_grad_layout.h"
#include "../../../lstm/op_host/arch35/lstm_budget.h"

namespace lgradtiling {

using lgrad::C0F;
using lgrad::Layout;

/* Sets the four chunk parameters and returns true, or returns false -- in which case the caller must
 * REFUSE. Clamping to something that does not fit is the failure this file exists to avoid. */
inline bool PickGradTiling(uint32_t batch, uint32_t inSize, uint32_t hid, uint32_t steps, uint32_t seqMax,
                           uint32_t mBlk, uint32_t* tcX, uint32_t* iChunk, uint32_t* tcW, uint32_t* jChunk)
{
    *tcX = 0;
    *iChunk = 0;
    *tcW = 0;
    *jChunk = 0;
    if (batch == 0 || inSize == 0 || hid == 0 || steps == 0 || mBlk == 0 || batch % mBlk != 0) {
        return false;
    }
    if (inSize % C0F != 0 || hid % C0F != 0) {
        return false;
    }

    /* ---- phase B: (tcX, iChunk), largest first ------------------------------------------------
     * iChunk must DIVIDE I. A short last chunk is handled by the kernel, but the L0B tile is
     * allocated for the full iChunk and the drain's UB pitch changes with the chunk, so allowing a
     * ragged one adds a second addressing case for no gain: I is a model constant, not a shape the
     * caller varies. */
    bool foundB = false;
    for (uint32_t ic = inSize; ic >= C0F && !foundB; ic -= C0F) {
        if (inSize % ic != 0) {
            continue;
        }
        for (uint32_t tc = steps; tc >= 1; --tc) {
            const Layout probe(batch, inSize, hid, steps, seqMax, mBlk, tc, ic, 1, C0F);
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
     * jChunk walks down in whole fractals: below 16 the transposed A load still works, but every step
     * buys back a fraction of one Mmad and costs a whole extra pass over K. */
    const uint32_t jMax = (inSize > hid) ? inSize : hid;
    for (uint32_t jc = ch::CeilAlign(jMax, ch::CUBE_BLOCK); jc >= C0F; jc -= C0F) {
        for (uint32_t tc = steps; tc >= 1; --tc) {
            const Layout probe(batch, inSize, hid, steps, seqMax, mBlk, *tcX, *iChunk, tc, jc);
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
 * thing is too big: phase A is bounded by W_hh resident in L1, and no choice of chunk sizes can move
 * that. */
inline bool RecurrenceFits(uint32_t batch, uint32_t inSize, uint32_t hid, uint32_t steps, uint32_t mBlk)
{
    const Layout probe(batch, inSize, hid, steps, steps, mBlk, 1, (inSize >= C0F) ? C0F : inSize, 1, C0F);
    return probe.ok;
}

} // namespace lgradtiling

#endif // OPS_RNN_LSTM_GRAD_BUDGET_H
