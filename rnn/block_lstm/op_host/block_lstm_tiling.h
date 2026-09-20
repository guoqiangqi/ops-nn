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
 * \file block_lstm_tiling.h
 * \brief TilingData + on-chip budget + forward Layout. Ascend 950PR (dav_3510).
 * Merged from onchip_budget.h, fwd_layout.h, block_lstm_tiling.h.
 * No AscendC dependency -- safe for op_host (g++) and op_kernel (bisheng).
 */
#ifndef BLOCK_LSTM_TILING_H
#define BLOCK_LSTM_TILING_H

#include <cstdint>

/* onchip_budget.h -- the on-chip capacities and the pure-scalar layout arithmetic built on them.
 * ⚠ But an operator's `op_host` is compiled by **g++**, not by bisheng, and cube_helper.h includes
 */


#ifndef CH_NAMESPACE_DEFINED
#define CH_NAMESPACE_DEFINED
namespace ch {

/* ⚠ HOW ONE PIECE OF ARITHMETIC SERVES BOTH THE KERNEL AND THE HOST.
 * ⚠ HOW ONE PIECE OF ARITHMETIC SERVES BOTH THE KERNEL AND THE HOST.
 */
#ifdef __CCE_AICORE__
#define CH_BOTH __aicore__ inline
#else
#define CH_BOTH inline
#endif

constexpr uint32_t CUBE_BLOCK = 16;     // the M-side fractal edge -- NOT type dependent
constexpr uint32_t C0_BYTES = 32;       // ⚠ BYTES. AscendC also has a `C0_SIZE = 16` in
                                        // matmul_tiling_base.h which is in ELEMENTS and assumes
                                        // a 2-byte type. Always annotate the unit.
constexpr uint32_t BT_ALIGN = 64;       // bias-table burst granularity

/* On-chip capacities for dav_3510, from the toolkit's own header rather than from memory.
 * ⚠ L0C is 256KB on Ascend 950PR but only 128KB on A2/A3 -- one more thing that does not port backwards.
 */
constexpr uint32_t CAP_L1 = 512 * 1024;
constexpr uint32_t CAP_L0A = 64 * 1024;
constexpr uint32_t CAP_L0B = 64 * 1024;
constexpr uint32_t CAP_L0C = 256 * 1024;
constexpr uint32_t CAP_BT = 4 * 1024;
constexpr uint32_t CAP_UB = 248 * 1024;   // per AIV, and there are two of them

CH_BOTH uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
CH_BOTH uint32_t CeilAlign(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }

/* C0 in ELEMENTS for T. This is the one place the fractal's type dependence lives. */
template <typename T>
CH_BOTH constexpr uint32_t C0() { return C0_BYTES / sizeof(T); }


/* Bump -- runtime layout of one on-chip buffer.
 * ⚠ Every allocation is rounded up to 32 BYTES. The DataCopy family expresses lengths and strides
 */
struct Bump {
    uint32_t cur;

    CH_BOTH explicit Bump(uint32_t base = 0) : cur(base) {}
    CH_BOTH uint32_t Take(uint32_t bytes)
    {
        uint32_t o = cur;
        cur += CeilAlign(bytes, C0_BYTES);
        return o;
    }
    // convenience: `elems` of T
    template <typename T>
    CH_BOTH uint32_t TakeT(uint32_t elems)
    {
        return Take(elems * sizeof(T));
    }
};

/* Elements in a bias-table row of n columns: BT rows are float and burst-aligned to BT_ALIGN. */
CH_BOTH uint32_t BtElems(uint32_t n)
{
    return CeilAlign(n * sizeof(float), BT_ALIGN) / sizeof(float);
}

/* Rows the drain hands to ONE AIV -- the ALLOCATION bound for that core's UB planes. */
CH_BOTH uint32_t DrainRowsMax(uint32_t m, bool splitM)
{
    return splitM ? CeilDiv(m, 2) : m;
}

/* The NZ (fractal) address arithmetic for one on-chip matrix: rows x cols packed in column. */
struct NzLayout {
    uint32_t rows;          // logical rows written by THIS access
    uint32_t cols;          // logical columns
    uint32_t c0;            // elements per fractal column-block = 32 / sizeof(T)
    uint32_t rowsAligned;   // the PARENT tile's aligned rows -- the outer stride

    /* POD on purpose: TilingData embeds NzLayout (fwd::Layout::aLay) and the tiling. */

    // element offset, in elements
    CH_BOTH uint32_t At(uint32_t m, uint32_t k) const
    {
        return (k / c0) * rowsAligned * c0 + m * c0 + (k % c0);
    }
    // start of column-block kb, in elements
    CH_BOTH uint32_t ColBlock(uint32_t kb) const { return kb * rowsAligned * c0; }
};

CH_BOTH NzLayout MakeNzLayout(uint32_t r, uint32_t c, uint32_t c0In, uint32_t parentRows)
{
    NzLayout l;
    l.rows = r;
    l.cols = c;
    l.c0 = c0In;
    l.rowsAligned = CeilAlign(parentRows, CUBE_BLOCK);
    return l;
}
}   // namespace ch
#endif  // CH_NAMESPACE_DEFINED


/* fwd_layout.h -- the persistent FORWARD kernel's on-chip layout, and the row split that feeds it.
 * ⚠ The `fits` decision must read THIS layout, never a re-derivation of it. Two copies of a
 */


#ifndef SPLITM
#define SPLITM 1
#endif

namespace fwd {

static constexpr bool SPLIT = (SPLITM != 0);
static constexpr uint32_t GATES = 4;
/* C0F / ELEM_SZ (the old KERNEL_USE_FP16 macro pair) are RETIRED: fwd::Layout now takes. */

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

/* Layout. */
struct Layout {
    uint32_t b, hid, steps;
    uint32_t mAll;             // FULL batch -- GM row stride. Distinct from `m` on purpose.
    uint32_t m, k, n;          // the per-gate GEMM as ONE CLUSTER sees it: [mBlk, H] x [H, H]
    uint32_t kTot;             // A-tile K extent: 2*hid for fp16 (split-A dual capture), hid else
    uint32_t rowsMax, plane;   // per-AIV allocation
    uint32_t aElems, bElems, cElems;
    uint32_t bOff[GATES], cOff[GATES], l1Bytes;
    uint32_t cub[GATES];
    uint32_t gi, gf, gg, go, cc, hh, co, t1, t2, t3, t4, msk, ubBytes;
    uint32_t tBuf;           // dtype-T staging plane: GM<->fp32 chain boundary.
                             /* // A SEPARATE slot: Cast cannot cross element sizes. */
    uint32_t wci, wcf, wco;  // peephole weights [H], loaded once (fp32 chain planes)
    ch::NzLayout aLay;      // the A-tile's NZ address arithmetic (ATileLayout, precomputed:
                            // c0 is dtype-dependent, so it rides with the layout)

    /* ⚠ `mBlk` is the rows ONE CLUSTER owns, and every on-chip extent below is built from it, not.
     * ⚠ `mBlk` is the rows ONE CLUSTER owns, and every on-chip extent below is built from it, not
     * ⚠ mBlk MUST divide the batch exactly: a ragged tail would make SplitA's srcStride differ
     */
    /* dtypeSize personalises the L1 (cube-side) footprint to the OPERAND dtype (4 = fp32,. */
    /* THE VECTOR CHAIN IS ALWAYS FP32 (repo convention: bidirection_lstm fp16 and. */
};

/* Factory for Layout. */
CH_BOTH Layout MakeLayout(uint32_t bIn, uint32_t hIn, uint32_t tIn, uint32_t mBlkIn,
                          uint32_t dtypeSize)
{
    Layout l{};
    l.b = bIn;
    l.hid = hIn;
    l.steps = tIn;
    l.mAll = bIn;
    l.m = mBlkIn;
    l.k = hIn;
    l.n = hIn;
    l.kTot = (dtypeSize == 2) ? 2 * hIn : hIn;
    l.rowsMax = SPLIT ? ch::CeilDiv(mBlkIn, 2) : mBlkIn;
    l.plane = l.rowsMax * hIn;
    {
        const uint32_t m = l.m;          // the ctor body's original local names, kept
        const uint32_t hid = l.hid;
        const uint32_t n = l.n;
        const uint32_t kTot = l.kTot;
        const uint32_t plane = l.plane;
        uint32_t& aElems = l.aElems;
        uint32_t& bElems = l.bElems;
        uint32_t& cElems = l.cElems;
        uint32_t* bOff = l.bOff;
        uint32_t& l1Bytes = l.l1Bytes;
        uint32_t* cOff = l.cOff;
        uint32_t* cub = l.cub;
        uint32_t& gi = l.gi; uint32_t& gf = l.gf; uint32_t& gg = l.gg; uint32_t& go = l.go;
        uint32_t& cc = l.cc; uint32_t& hh = l.hh; uint32_t& co = l.co;
        uint32_t& t1 = l.t1; uint32_t& t2 = l.t2; uint32_t& t3 = l.t3; uint32_t& t4 = l.t4;
        uint32_t& msk = l.msk; uint32_t& tBuf = l.tBuf;
        uint32_t& wci = l.wci; uint32_t& wcf = l.wcf; uint32_t& wco = l.wco;
        uint32_t& ubBytes = l.ubBytes;
        const uint32_t c0f = ch::C0_BYTES / dtypeSize;   // fractal width IN ELEMENTS
        l.aLay = ch::MakeNzLayout(m, hid, c0f, m);
        const uint32_t esz = dtypeSize;                  // operand dtype: L1 / tBuf only
        /* fp16 SPLIT-A: the A tile carries h as TWO fp16 captures (hi + lo residual),. */
        aElems = ch::CeilDiv(kTot, c0f) * ch::CeilAlign(m, ch::CUBE_BLOCK) * c0f;  // [m, kTot]
        bElems = ch::CeilDiv(n, c0f) * ch::CeilAlign(hid, ch::CUBE_BLOCK) * c0f;   // [H, H] per gate
        cElems = ch::CeilAlign(m, ch::CUBE_BLOCK) * ch::CeilAlign(n, ch::CUBE_BLOCK);

        ch::Bump l1;
        l1.Take(aElems * esz);                       // the shared A tile, h_{t-1}, at offset 0
        for (uint32_t g = 0; g < GATES; ++g) {
            bOff[g] = l1.Take(bElems * esz);         // W_hh^T, gate by gate, resident
        }
        l1Bytes = l1.cur;

        /* Four L0C tiles rather than one [m, 4H]: writing gate g at a column offset inside a single. */
        ch::Bump l0c;
        for (uint32_t g = 0; g < GATES; ++g) {
            cOff[g] = l0c.TakeT<float>(cElems);          // L0C accumulator is always float
        }

        ch::Bump ub;
        for (uint32_t g = 0; g < GATES; ++g) {
            cub[g] = ub.Take(plane * 4);             // drain destinations, one per gate (fp32)
        }
        gi = ub.Take(plane * 4);
        gf = ub.Take(plane * 4);
        gg = ub.Take(plane * 4);
        go = ub.Take(plane * 4);
        cc = ub.Take(plane * 4);                     // carried across the whole sweep
        hh = ub.Take(plane * 4);                     // ditto -- neither ever leaves UB
        /* tanh(c_t). A REAL plane rather than an alias of the dead `t4`: the bump allocator exists
         * to make silent aliasing unrepresentable, and 1 plane of 15 is not worth giving that up. */
        co = ub.Take(plane * 4);
        t1 = ub.Take(plane * 4);
        t2 = ub.Take(plane * 4);
        t3 = ub.Take(plane * 4);
        t4 = ub.Take(plane * 4);
        msk = ub.TakeT<uint8_t>(plane);
        /* +16 elements: the odd-shape chunk reader stages an up-to-32B-extended chunk here
         * (rowElems + 16 in the worst fp16 case), which exceeds a bare plane at small mBlk. */
        tBuf = ub.Take(plane * esz + 16 * esz);   // T-sized staging: GM<->fp32 chain boundary
        wci = ub.Take(hid * 4);        // fp32 chain planes
        wcf = ub.Take(hid * 4);
        wco = ub.Take(hid * 4);
        ubBytes = ub.cur;
    }
    return l;
}

/* v1.1 slab layout for the tiled recurrence (H beyond resident capacity, and/or W_hh. */
struct SlabLayout {
    uint32_t m, mAll, hid, steps, hSlab, kTile;
    uint32_t rowsMax;             // per-AIV rows (SPLIT halves the cluster's m)
    uint32_t nSlabs;              // CeilDiv(hid, hSlab)
    uint32_t slab;                // one slab plane in fp32 elements (rowsMax * hSlab)
    uint32_t kTot;                // A-tile K extent: 2*hid for fp16 (split-A dual capture)
    uint32_t aElems;              // L1: A BLOCK [m, kTile] at offset 0 (K-streamed like B)
    uint32_t bOffG[GATES], bElems; // L1: FOUR B staging slots [kTile, hSlab], one per gate,
                                   // loaded as a batch at each (ns, kb) round head -- the
                                   // v1.0 CubeLoop shape (per-gate tiles, no in-loop reload)
    uint32_t l1Bytes;
    uint32_t gi, gf, gg, go;      // slab-transient gate planes (fp32)
    uint32_t cc;                  // ONE cell-state slab plane [rowsMax, hSlab] fp32 --
                                   // v1.2: the carry crosses through the cAll WS plane per
                                   // round (the old slab-major array scaled with rowsMax*H)
    uint32_t ccRes;               // PARADIGM (recurrence §3.3 "c 从不离开 UB"): the RESIDENT
                                   // c-carry plane [rowsMax, ccPitch] fp32 -- loaded ONCE at
                                   // entry, carried across ALL t. The v1.2 WS round-trip
                                   // exposed the carry to L2 dirty-line loss mid-round.
    uint32_t ccPitch;             // 32B-aligned row pitch (fp32 elements) so UB<->UB
                                   // strided gathers express srcStride/dstStride in 32B units
    uint32_t hh;                  // ONE h staging slab [rowsMax, hSlab] fp32 (seed staging)
    uint32_t co;                  // co output plane (slab, fp32)
    uint32_t cub[GATES];          // drain destinations, one per gate (fp32 slabs)
    uint32_t t1, t2, t3, t4, msk; // slab temps (t4 doubles as the h-slab staging)
    uint32_t tBuf;                // T-sized SLAB staging (fp16 cast boundary; v1.2:
                                  // was rowsMax*hid -- the full-width wall)
    uint32_t wci, wcf, wco;       // peephole slab staging [hSlab] fp32 each
    uint32_t ubBytes;

};

/* Factory (POD rule: see fwd::MakeLayout). */
CH_BOTH SlabLayout MakeSlabLayout(uint32_t mIn, uint32_t hIn, uint32_t tIn, uint32_t hsIn,
                                  uint32_t ktIn, uint32_t dtypeSize, uint32_t mAllIn)
{
    SlabLayout l{};
    l.m = mIn;
    l.mAll = mAllIn ? mAllIn : mIn;
    l.hid = hIn;
    l.steps = tIn;
    l.hSlab = hsIn;
    l.kTile = ktIn;
    l.rowsMax = SPLIT ? ch::CeilDiv(mIn, 2) : mIn;
    l.nSlabs = ch::CeilDiv(hIn, hsIn);
    l.slab = l.rowsMax * hsIn;
    l.kTot = (dtypeSize == 2) ? 2 * hIn : hIn;
    {
        const uint32_t m = l.m;
        const uint32_t hSlab = l.hSlab;
        const uint32_t kTile = l.kTile;
        const uint32_t slab = l.slab;
        const uint32_t rowsMax = l.rowsMax;
        uint32_t& aElems = l.aElems;
        uint32_t& bElems = l.bElems;
        uint32_t* bOffG = l.bOffG;
        uint32_t& l1Bytes = l.l1Bytes;
        uint32_t& gi = l.gi; uint32_t& gf = l.gf; uint32_t& gg = l.gg; uint32_t& go = l.go;
        uint32_t& cc = l.cc; uint32_t& hh = l.hh; uint32_t& co = l.co;
        uint32_t& ccRes = l.ccRes; uint32_t& ccPitch = l.ccPitch;
        uint32_t* cub = l.cub;
        uint32_t& t1 = l.t1; uint32_t& t2 = l.t2; uint32_t& t3 = l.t3; uint32_t& t4 = l.t4;
        uint32_t& msk = l.msk; uint32_t& tBuf = l.tBuf;
        uint32_t& wci = l.wci; uint32_t& wcf = l.wcf; uint32_t& wco = l.wco;
        uint32_t& ubBytes = l.ubBytes;
        const uint32_t c0f = ch::C0_BYTES / dtypeSize;
        /* A is a K-BLOCK, not the whole K: [m, kTile] NZ, swapped in every (ns, kb) round. */
        aElems = ch::CeilDiv(kTile, c0f) * ch::CeilAlign(m, ch::CUBE_BLOCK) * c0f;
        bElems = ch::CeilDiv(hSlab, c0f) * ch::CeilAlign(kTile, ch::CUBE_BLOCK) * c0f;
        ch::Bump l1;
        l1.Take(aElems * dtypeSize);                    // A tile, h_{t-1}, full-K
        for (uint32_t g = 0; g < GATES; ++g) {
            bOffG[g] = l1.Take(bElems * dtypeSize);     // W_hh^T, gate by gate, per (ns, kb)
        }
        l1Bytes = l1.cur;

        ch::Bump ub;
        gi = ub.Take(slab * 4);
        gf = ub.Take(slab * 4);
        gg = ub.Take(slab * 4);
        go = ub.Take(slab * 4);
        cc = ub.Take(slab * 4);                          // ONE slab plane (WS carry)
        hh = ub.Take(slab * 4);                          // ONE slab staging
        co = ub.Take(slab * 4);
        for (uint32_t g = 0; g < GATES; ++g) {
            cub[g] = ub.Take(slab * 4);                 // one drain plane per gate
        }
        t1 = ub.Take(slab * 4);
        t2 = ub.Take(slab * 4);
        t3 = ub.Take(slab * 4);
        t4 = ub.Take(slab * 4);
        msk = ub.TakeT<uint8_t>(slab);
        tBuf = ub.Take((rowsMax * hSlab + 16) * dtypeSize);
        ccPitch = ch::CeilAlign(l.hid * 4, 32) / 4;
        ccRes = ub.Take(rowsMax * ccPitch * 4);
        wci = ub.Take(hSlab * 4);
        wcf = ub.Take(hSlab * 4);
        wco = ub.Take(hSlab * 4);
        ubBytes = ub.cur;
    }
    return l;
}

}   // namespace fwd

/* proj::Layout / proj::WaveLayout -- the PROJECTION phase's on-chip layouts. */
namespace proj {

/* On-chip layout for one projection chunk.
 * ⚠ inSize/hid here are the PADDED extents (padI/padH): every NZ tile on chip runs in padded
 */
struct Layout {
    uint32_t mBlk, tChunk, kChunk, inSize, hid, batch, steps;
    uint32_t m;                       // rows in one chunk = tChunk * mBlk
    uint32_t a1Elems, bElems, cElems;
    uint32_t rowsMax, plane;
    uint32_t bOff, biasL1Off, btOff;  // L1 / BT offsets
    uint32_t cubOff;                  // UB
    uint32_t l1Bytes, ubBytes;

};

/* Factory (POD rule: see fwd::MakeLayout). */
CH_BOTH Layout MakeLayout(uint32_t mBlkIn, uint32_t tcIn, uint32_t kcIn, uint32_t iIn,
                          uint32_t hIn, uint32_t bIn, uint32_t tIn, uint32_t dtypeSize)
{
    Layout l{};
    l.mBlk = mBlkIn; l.tChunk = tcIn; l.kChunk = kcIn; l.inSize = iIn;
    l.hid = hIn; l.batch = bIn; l.steps = tIn; l.m = tcIn * mBlkIn;
    {
        const uint32_t m = l.m;
        const uint32_t inSize = l.inSize;
        const uint32_t hid = l.hid;
        const uint32_t kChunk = l.kChunk;
        uint32_t& a1Elems = l.a1Elems; uint32_t& bElems = l.bElems; uint32_t& cElems = l.cElems;
        uint32_t& rowsMax = l.rowsMax; uint32_t& plane = l.plane;
        uint32_t& bOff = l.bOff; uint32_t& biasL1Off = l.biasL1Off; uint32_t& btOff = l.btOff;
        uint32_t& cubOff = l.cubOff;
        uint32_t& l1Bytes = l.l1Bytes; uint32_t& ubBytes = l.ubBytes;
        const uint32_t c0 = ch::C0_BYTES / dtypeSize;
        a1Elems = ch::CeilDiv(inSize, c0) * ch::CeilAlign(m, ch::CUBE_BLOCK) * c0;   // [m, I]
        bElems = ch::CeilDiv(hid, c0) * ch::CeilAlign(kChunk, ch::CUBE_BLOCK) * c0;  // [kChunk, H]
        cElems = ch::CeilAlign(m, ch::CUBE_BLOCK) * ch::CeilAlign(hid, ch::CUBE_BLOCK);
        rowsMax = ch::DrainRowsMax(m, fwd::SPLIT);
        plane = rowsMax * hid;

        ch::Bump l1;
        l1.Take(a1Elems * dtypeSize);                    // A tile at offset 0
        bOff = l1.Take(bElems * dtypeSize);
        biasL1Off = l1.Take(ch::BtElems(hid) * dtypeSize);
        l1Bytes = l1.cur;

        ch::Bump bt;
        btOff = bt.TakeT<float>(ch::BtElems(hid));

        ch::Bump ub;
        cubOff = ub.Take(plane * 4);   // drain destination is ALWAYS fp32 (DrainToF32):
                                       // igates live in an fp32 workspace region
        ubBytes = ub.cur;
    }
    return l;
}

struct WaveLayout {
    uint32_t mWave, kTile, nTile, inSize, hid;
    uint32_t mAl;          // ch::CeilAlign(mWave, 16): the A/B/L0C tile row pitch
    uint32_t nAl;          // ch::CeilAlign(nTile, 16)
    uint32_t aElems, bElems, cElems;
    uint32_t b1Off, biasOff, l1Bytes;
    uint32_t btOffArr[4];       // C2: per-gate BT slots
    uint32_t cubOff[fwd::GATES];  // ONE drain plane PER GATE -- four gates drain before
                                  /* // the round's single signal, so a shared plane would. */
    uint32_t cubBytes, ubBytes;

};

/* Factory (POD rule: see fwd::MakeLayout). */
CH_BOTH WaveLayout MakeWaveLayout(uint32_t mw, uint32_t kt, uint32_t nt, uint32_t iIn,
                                  uint32_t hIn, uint32_t dtypeSize)
{
    WaveLayout l{};
    l.mWave = mw; l.kTile = kt; l.nTile = nt; l.inSize = iIn; l.hid = hIn;
    l.mAl = ch::CeilAlign(mw, ch::CUBE_BLOCK);
    l.nAl = ch::CeilAlign(nt, ch::CUBE_BLOCK);
    {
        const uint32_t kt_ = kt;
        const uint32_t nt_ = nt;
        const uint32_t mAl = l.mAl;
        const uint32_t nAl = l.nAl;
        uint32_t& aElems = l.aElems; uint32_t& bElems = l.bElems; uint32_t& cElems = l.cElems;
        uint32_t& b1Off = l.b1Off; uint32_t& biasOff = l.biasOff; uint32_t& l1Bytes = l.l1Bytes;
        uint32_t* btOffArr = l.btOffArr;
        uint32_t* cubOff = l.cubOff;
        uint32_t& cubBytes = l.cubBytes; uint32_t& ubBytes = l.ubBytes;
        const uint32_t c0 = ch::C0_BYTES / dtypeSize;
        aElems = ch::CeilDiv(kt, c0) * mAl * c0;
        bElems = ch::CeilDiv(nt, c0) * ch::CeilAlign(kt, ch::CUBE_BLOCK) * c0;
        cElems = mAl * nAl;
        b1Off = aElems;
        biasOff = b1Off + bElems;
        /* FOUR C2 BT slots (fractal-aligned), one per gate. */
        uint32_t btOffG = 0;
        for (uint32_t g = 0; g < 4; ++g) {
            btOffArr[g] = btOffG;
            btOffG += ch::CeilAlign(ch::BtElems(nt) * 4, ch::C0_BYTES);
        }
        l1Bytes = (aElems + bElems) * dtypeSize + ch::CeilAlign(4 * nt * dtypeSize, ch::C0_BYTES);
        /* UB: FOUR drain planes (one per gate), rowsMax * nTile fp32 each. */
        const uint32_t rowsMax = ch::DrainRowsMax(mw, fwd::SPLIT);
        cubBytes = ch::CeilAlign(rowsMax * nt_ * 4, ch::C0_BYTES);
        for (uint32_t g = 0; g < fwd::GATES; ++g) {
            cubOff[g] = g * cubBytes;
        }
        ubBytes = 4 * cubBytes;
    }
    return l;
}

}   // namespace proj

/*!
 * \file block_lstm_tiling.h
 * \brief TilingData for unified BlockLSTM (V1+V2) -- forward, fp32, Ascend 950PR (dav_3510).
 */

struct BlockLstmTilingData {
    uint32_t batch;        // B
    uint32_t inputSize;    // I (REAL, as the API contract states)
    uint32_t hiddenSize;   // H (REAL)
    uint32_t padI;         // I rounded up to C0F -- the extent every on-chip NZ tile uses
    uint32_t padH;         // H rounded up to C0F -- ditto
    uint32_t timeStep;     // T
    uint32_t seqLenMax;    // <= T

    uint32_t rowsPerBlock; // batch rows owned by one cluster (mBlk)
    uint32_t blockDim;     // ceil(B / rowsPerBlock)

    uint32_t tChunk;
    uint32_t kChunk;

    // V1+V2 unified attributes
    float forgetBias;      // V1 default 1.0, V2 default 0.0
    float cellClip;        // V1 default 3.0, V2 default 0.0 (0 = no clip)
    uint32_t usePeephole;  // 0 or 1
    uint32_t gateOrder;    // 0=IFCO (V2), 1=ICFO (V1)

    /* // Workspace offsets in BYTES from the start of the user area.
     * // ⚠ igates/store strides are in units of padH (4*padH per row), NOT 4*H: the
     * // ⚠ offIgates is ALWAYS an fp32 region for BOTH operand dtypes (no fp16
     */
    uint64_t offPadX;      // [T, B, padI]      x restaged with zero-filled pad columns
    uint64_t offPadW;      // [padI+padH, 4*padH] w restaged, rows AND columns padded
    uint64_t offPadB;      // [4*padH]          b restaged, each gate row padded
    uint64_t offIgates;    // [T, B, 4*padH]    fp32 for both dtypes
    uint64_t offHAll;      // [T+1, B, padH]   slot 0 = h_prev
    uint64_t offCAll;      // [T+1, B, padH]   slot 0 = cs_prev
    uint64_t offStore;     // [T, B, 4*padH]   i, f, ci(g), o post-activation
    uint64_t offCo;        // [T+1, B, padH]   co post-activation (slot t+1, odd-shape
                           //                   scatter source; T+1 matches hAll/cAll)

    /* // ---- v1.1 wave tiling: decouples B/I/H from whole-operand on-chip residency ----. */
    uint32_t tiledA;       // 1 = Phase A runs the wave path (M waves x K stream x N slabs)
    uint32_t mWaveA;       // Phase A: batch rows per wave (one timestep per wave)
    uint32_t kTileA;       // Phase A: K block width  (c0-mult; tail block exact-k, free)
    uint32_t nTileA;       // Phase A: N slab width   (c0-mult; tail slab exact-n)
    uint32_t xDirect;      // 1 = padI == I: waves read x from GM directly (no padX restage)
    uint32_t wDirect;      // 1 = padI == I && padH == H: padW skipped, w read directly
    uint32_t bDirect;      // 1 = padH == H: padB skipped, b read directly
    uint32_t tiledB;       // 1 = Phase B runs chunked (and slabbed, when hSlabB < padH)
    uint32_t rowChunkB;    // Phase B: batch rows per chunk (chunks tile the cluster stripe)
    uint32_t hSlabB;       // Phase B: hidden slab width (< padH -> slabbed recurrence)
    uint32_t kTileB;       // Phase B: K block for the W_hh B-tiles (< padH -> streamed)

    /* // ---- v1.2: PRECOMPUTED on-chip layouts. */
    fwd::Layout fwdL;        // phase B resident recurrence (valid when tiledB == 0)
    proj::Layout projL;      // phase A resident projection (valid when tiledA == 0)
    fwd::SlabLayout slabL;   // phase B chunk/slab layout (valid when tiledB != 0;
                             // identity extents otherwise, never read)
    proj::WaveLayout waveL;  // phase A wave layout (valid when tiledA != 0; all-zero
                             // fields otherwise, never read)
};

#endif  // BLOCK_LSTM_TILING_H
