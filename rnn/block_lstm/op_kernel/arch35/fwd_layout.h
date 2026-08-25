/* fwd_layout.h -- the persistent FORWARD kernel's on-chip layout, and the row split that feeds it.
 *
 * Split out of fwd_loop_impl.h so a host compiled by **g++** (an operator's `op_host`) can compute
 * the same layout the kernel will use and REFUSE a shape that does not fit, instead of launching a
 * kernel that overflows a buffer on chip. Only onchip_budget.h is needed for that -- no AscendC.
 *
 * ⚠ The `fits` decision must read THIS layout, never a re-derivation of it. Two copies of a
 * capacity formula drifting apart is a silent on-chip overflow, the one failure mode that produces
 * no error message anywhere.
 */
#ifndef FWD_LAYOUT_H
#define FWD_LAYOUT_H

#include "onchip_budget.h"

#ifndef SPLITM
#define SPLITM 1
#endif

namespace fwd {

static constexpr bool SPLIT = (SPLITM != 0);
static constexpr uint32_t GATES = 4;
static constexpr uint32_t C0F = ch::C0_BYTES / sizeof(float);   // 8 for fp32

/* Rows per cluster: the largest divisor of B that keeps the cluster count at or below `maxBlocks`
 * and leaves at least 2 rows (one per AIV under SplitM). Exact division on purpose -- see Layout. */
CH_BOTH uint32_t PickRowsPerBlock(uint32_t b, uint32_t maxBlocks)
{
    if (b < 2) {
        return b;
    }
    uint32_t hi = (b / 2 < maxBlocks) ? (b / 2) : maxBlocks;
    for (uint32_t nb = hi; nb >= 1; --nb) {
        if (b % nb == 0) {
            return b / nb;
        }
    }
    return b;
}

/* ---------------------------------------------------------------------------------------------
 * Layout. Both cores construct this from the same scalars, which is how they agree on every
 * address without exchanging any.
 * ------------------------------------------------------------------------------------------- */
struct Layout {
    uint32_t b, hid, steps;
    uint32_t mAll;             // FULL batch -- GM row stride. Distinct from `m` on purpose.
    uint32_t m, k, n;          // the per-gate GEMM as ONE CLUSTER sees it: [mBlk, H] x [H, H]
    uint32_t rowsMax, plane;   // per-AIV allocation
    uint32_t aElems, bElems, cElems;
    uint32_t bOff[GATES], cOff[GATES], l1Bytes;
    uint32_t cub[GATES];
    uint32_t gi, gf, gg, go, cc, hh, co, t1, t2, t3, t4, msk, ubBytes;
    uint32_t wci, wcf, wco;  // peephole weights [H], loaded once

    /* ⚠ `mBlk` is the rows ONE CLUSTER owns, and every on-chip extent below is built from it, not
     * from the batch. blockDim=1 was measured first on the backward and cost 666 us against the
     * 268 us of per-step launches it replaced, because it used 1 of 36 clusters. Removing launches
     * does not pay if it also removes the machine.
     * ⚠ mBlk MUST divide the batch exactly: a ragged tail would make SplitA's srcStride differ
     * between the full blocks and the last one. The host picks a divisor instead. */
    CH_BOTH Layout(uint32_t bIn, uint32_t hIn, uint32_t tIn, uint32_t mBlk)
        : b(bIn), hid(hIn), steps(tIn), mAll(bIn), m(mBlk), k(hIn), n(hIn),
          rowsMax(SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk),
          plane((SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk) * hIn)
    {
        aElems = ch::CeilDiv(hid, C0F) * ch::CeilAlign(m, ch::CUBE_BLOCK) * C0F;   // [m, H]
        bElems = ch::CeilDiv(n, C0F) * ch::CeilAlign(hid, ch::CUBE_BLOCK) * C0F;   // [H, H] per gate
        cElems = ch::CeilAlign(m, ch::CUBE_BLOCK) * ch::CeilAlign(n, ch::CUBE_BLOCK);

        ch::Bump l1;
        l1.TakeT<float>(aElems);                      // the shared A tile, h_{t-1}, at offset 0
        for (uint32_t g = 0; g < GATES; ++g) {
            bOff[g] = l1.TakeT<float>(bElems);        // W_hh^T, gate by gate, resident
        }
        l1Bytes = l1.cur;

        /* Four L0C tiles rather than one [m, 4H]: writing gate g at a column offset inside a single
         * NZ accumulator would depend on L0C's internal blocking, and four separate tiles have the
         * SAME shape as the call the backward already verifies. */
        ch::Bump l0c;
        for (uint32_t g = 0; g < GATES; ++g) {
            cOff[g] = l0c.TakeT<float>(cElems);
        }

        ch::Bump ub;
        for (uint32_t g = 0; g < GATES; ++g) {
            cub[g] = ub.TakeT<float>(plane);          // drain destinations, one per gate
        }
        gi = ub.TakeT<float>(plane);
        gf = ub.TakeT<float>(plane);
        gg = ub.TakeT<float>(plane);
        go = ub.TakeT<float>(plane);
        cc = ub.TakeT<float>(plane);                  // carried across the whole sweep
        hh = ub.TakeT<float>(plane);                  // ditto -- neither ever leaves UB
        /* tanh(c_t). A REAL plane rather than an alias of the dead `t4`: the bump allocator exists
         * to make silent aliasing unrepresentable, and 1 plane of 15 is not worth giving that up. */
        co = ub.TakeT<float>(plane);
        t1 = ub.TakeT<float>(plane);
        t2 = ub.TakeT<float>(plane);
        t3 = ub.TakeT<float>(plane);
        t4 = ub.TakeT<float>(plane);
        msk = ub.TakeT<uint8_t>(plane);
        wci = ub.TakeT<float>(hid);
        wcf = ub.TakeT<float>(hid);
        wco = ub.TakeT<float>(hid);
        ubBytes = ub.cur;
    }
};

}   // namespace fwd

#endif   // FWD_LAYOUT_H
