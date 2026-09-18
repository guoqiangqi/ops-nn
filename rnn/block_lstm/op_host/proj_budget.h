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

/* Phase A: does the input projection ([x, h_prev] @ W) fit, and how to tile it?. */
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
    /* ⚠ THE C0 GATE IS GONE: callers pass I/H ALREADY PADDED (padI = CeilAlign(I, c0),.
     * ⚠ THE C0 GATE IS GONE: callers pass I/H ALREADY PADDED (padI = CeilAlign(I, c0),.
     */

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

    /* ⚠ tChunk must DIVIDE T exactly.
     * ⚠ tChunk must DIVIDE T exactly. The A tile lays row r's timesteps at NZ rows
     */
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
    /* NOTE: the historical B % mBlk != 0 gate is gone -- the batch split is now. */
    if (H == 0 || mBlk == 0) {
        return false;
    }
    /* H is the PADDED extent here (caller passes padH). The Layout math itself is
     * CeilDiv-based and needs no gate. */
    const fwd::Layout L = fwd::MakeLayout(B, H, T, mBlk, dtypeSize);
    return L.aElems * dtypeSize <= ch::CAP_L0A && L.bElems * dtypeSize <= ch::CAP_L0B &&
           L.cElems * dtypeSize <= ch::CAP_L0C && L.l1Bytes <= ch::CAP_L1 &&
           L.ubBytes <= ch::CAP_UB;
}

/* v1.1 wave pickers: the B/I/H decoupling ------------------------------------------. */

/* Phase A waves: M (batch rows per wave, ONE timestep per wave) x K (streamed blocks of. */
inline bool PickProjWave(uint32_t mBlk, uint32_t padI, uint32_t padH, uint32_t dtypeSize,
                         uint32_t* mWave, uint32_t* kTile, uint32_t* nTile)
{
    const uint32_t c0 = ch::C0_BYTES / dtypeSize;
    const uint32_t esz = dtypeSize;
    *mWave = *kTile = *nTile = 0;
    if (mBlk == 0 || padI < c0 || padH < c0) {
        return false;
    }
    /* N slab from padH DOWN: the first (widest) slab that yields a feasible (m, k) wins --.
     * ⚠ nt TOP AT 64 (isolation-verified envelope): wave is clean iff
     */
    uint32_t ntTop = padH;
    if (ntTop > 64) {
        ntTop = 64;
    }
    for (uint32_t nt = ntTop; nt >= c0; nt -= c0) {
        const uint32_t colBlocks = ch::CeilDiv(nt, c0);
        /* K bound from L0B: [kTile, nTile] NZ tile = colBlocks * CeilAlign(k,16) * c0 * esz.
         * ⚠ HALF the physical L0B: at a full 64 KB tile (H=64/c0=8/kt=256 measures exactly
         */
        uint32_t ktCap = (ch::CAP_L0B / 2 / esz) / (colBlocks * c0);
        ktCap = (ktCap / ch::CUBE_BLOCK) * ch::CUBE_BLOCK;   // CeilAlign(k,16) bound
        if (ktCap < c0) {
            continue;
        }
        /* K block from its cap DOWN by halving, re-floored to the c0 multiple every step. */
        uint32_t kt = (padI < ktCap ? padI : ktCap);
        kt = kt / c0 * c0;
        for (; kt >= c0; kt = kt / 2 / c0 * c0) {
            /* M bounds. L0C: four gate slots, all live: 4 * CeilAlign(m,16) *
             * CeilAlign(nt,16) * 4B (fp32 accum) <= CAP_L0C. L0A/L1: the [m, kt] A tile. */
            const uint32_t nAl = ch::CeilAlign(nt, ch::CUBE_BLOCK);
            uint32_t mCapC = (ch::CAP_L0C / 4) / (4 * nAl);
            mCapC = (mCapC / ch::CUBE_BLOCK) * ch::CUBE_BLOCK;
            uint32_t mCapA = (ch::CAP_L0A / esz) / (ch::CeilDiv(kt, c0) * c0);
            uint32_t m = mBlk < (mCapA < mCapC ? mCapA : mCapC)
                                   ? mBlk : (mCapA < mCapC ? mCapA : mCapC);
            /* ⚠ mWave CAP AT 128 (restored): mWave=256 traps the AIC at B=8192.
             * ⚠ mWave CAP AT 128 (restored): mWave=256 traps the AIC at B=8192.
             */
            if (m > 128) {
                m = 128;
            }
            if (m < 1) {
                continue;
            }
            const uint32_t aBytes = ch::CeilDiv(kt, c0) * ch::CeilAlign(m, ch::CUBE_BLOCK) * c0 * esz;
            const uint32_t bBytes = colBlocks * ch::CeilAlign(kt, ch::CUBE_BLOCK) * c0 * esz;
            const uint32_t biasBytes = ch::CeilAlign(4 * nt * esz, ch::C0_BYTES);
            /* UB: the drain plane rowsMax * nTile fp32 (+ slop) -- binding only at silly
             * (m, nTile) products, checked for completeness. */
            const uint32_t ubPlane = ch::CeilDiv(m, 2) * nt * 4;
            if (aBytes + bBytes + biasBytes <= ch::CAP_L1 && ubPlane <= ch::CAP_UB) {
                *mWave = m;
                *kTile = kt;
                *nTile = nt;
                return true;
            }
        }
    }
    return false;
}

/* Phase B slab mode: reads fwd::SlabLayout (the object the kernel builds). */
inline bool RecurrenceSlabFits(uint32_t mC, uint32_t padH, uint32_t hSlab, uint32_t kTile,
                               uint32_t dtypeSize)
{
    const uint32_t c0 = ch::C0_BYTES / dtypeSize;
    if (mC == 0 || hSlab < c0 || kTile < c0 || padH < c0) {
        return false;
    }
    const fwd::SlabLayout L = fwd::MakeSlabLayout(mC, padH, 0, hSlab, kTile, dtypeSize, 0);
    /* FOUR L0C slots live simultaneously (one per gate -- the kb loop accumulates into. */
    const uint32_t l0cBytes = 4 * ch::CeilAlign(mC, ch::CUBE_BLOCK) *
                              ch::CeilAlign(hSlab, ch::CUBE_BLOCK) * 4;
    return L.aElems * dtypeSize <= ch::CAP_L0A && L.bElems * dtypeSize <= ch::CAP_L0B &&
           l0cBytes <= ch::CAP_L0C && L.l1Bytes <= ch::CAP_L1 && L.ubBytes <= ch::CAP_UB;
}

/* Phase B tiling: the largest per-chunk row count mC <= mBlk across BOTH loop bodies. */
inline bool PickRecurWave(uint32_t mBlk, uint32_t padH, uint32_t dtypeSize,
                          uint32_t* rowChunk, uint32_t* hSlab, uint32_t* kTile)
{
    const uint32_t c0 = ch::C0_BYTES / dtypeSize;
    const uint32_t esz = dtypeSize;
    *rowChunk = *hSlab = *kTile = 0;
    if (mBlk == 0 || padH < c0) {
        return false;
    }
    /* Can the v1.0 resident loop EVER run at this H? Its L1 gate-tile bill is fixed:
     * 4 * [padH, padH] NZ tiles. If that alone overflows L1 no mC will rescue it. */
    const bool residentPossible = 4 * ch::CeilDiv(padH, c0) * ch::CeilAlign(padH, ch::CUBE_BLOCK)
                                      * c0 * esz <= ch::CAP_L1;
    {
        uint32_t bestCost = 0xFFFFFFFFu;
        bool found = false;
        uint32_t bRc = 0, bHs = 0, bKt = 0;
        /* v1.2: hs TOP LIFTED from 64, but capped at 128 -- SplitB's VERIFIED N list. */
        const auto wedgedN = [](uint32_t w) { return w == 96; };
        uint32_t hsTop = (padH > 128) ? 128 : padH;
        for (; hsTop >= c0; hsTop = hsTop / 2 / c0 * c0) {
            if (wedgedN(hsTop) || wedgedN(padH - (padH / hsTop) * hsTop)) {
                continue;   // skip blacklisted slab widths (and tails that land on them)
            }
            uint32_t hs = hsTop;
            uint32_t mC = mBlk;
            while (true) {
                if (residentPossible && hs == padH &&
                    RecurrenceFits(0, padH, 0, mC, esz)) {
                    /* the resident loop at full width is always the cheapest */
                    *rowChunk = mC;
                    *hSlab = padH;
                    *kTile = padH;
                    return true;
                }
                uint32_t ktCap = (ch::CAP_L0B / 2 / esz) /
                                 (ch::CeilDiv(hs, c0) * c0);
                ktCap = (ktCap / ch::CUBE_BLOCK) * ch::CUBE_BLOCK;
                if (ktCap > 128) {
                    ktCap = 128;   // SplitB's verified kFrac tops at 8 (K=128)
                }
                if (ktCap > padH) {
                    ktCap = padH / c0 * c0;
                }
                for (uint32_t kt = ktCap; kt >= c0; kt = kt / 2 / c0 * c0) {
                    if (kt == 64 || kt == 96) {
                        continue;   // the grad kernel's measured K-chunk blacklist
                    }
                    if (RecurrenceSlabFits(mC, padH, hs, kt, esz)) {
                        const uint32_t cost = ch::CeilDiv(mBlk, mC) *
                                              ch::CeilDiv(padH, hs) *
                                              ch::CeilDiv(padH, kt);
                        if (cost < bestCost) {
                            bestCost = cost;
                            found = true;
                            bRc = mC; bHs = hs; bKt = kt;
                        }
                        break;   /* widest kt for this (hs, mC): bigger kt only helps */
                    }
                }
                if (mC == 1) {
                    break;
                }
                mC /= 2;
            }
            if (hs == c0) {
                break;
            }
        }
        if (found) {
            *rowChunk = bRc;
            *hSlab = bHs;
            *kTile = bKt;
            return true;
        }
        return false;
    }
}

}   // namespace blv2

#endif   // PROJ_BUDGET_H
