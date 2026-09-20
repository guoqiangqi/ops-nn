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
 * \file block_lstm_impl.h
 * \brief BlockLSTM forward: AIC datapath, AIV helpers, sync, time loop, input projection.
 * Merged from cube_helper.h, vec_helper.h, sync_helper.h, fwd_loop_impl.h, proj_impl.h.
 */
#ifndef BLOCK_LSTM_IMPL_H
#define BLOCK_LSTM_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
/* ⚠ NO GLOBAL T HERE.
 * ⚠ NO GLOBAL T HERE. This impl is TEMPLATE-ONLY: every dtype-dependent
 */
#include "block_lstm_tiling.h"

/* cube_helper.h -- the AIC-side datapath of the raw Ascend 950PR (dav_3510) kernels. */


namespace ch {

/* Capacities, CH_BOTH, CeilDiv/CeilAlign, C0<T>() and Bump now live in their own header.
 * ⚠ THEY MOVED FOR A REASON: an operator's `op_host` is compiled by g++, not by bisheng, so it
 */

/* Bias-table footprint. Defined with the rest of the BT plumbing far below, but declared here
 * because MakePassSlots needs it and it is NOT a dependent name -- an out-of-order use compiles
 * to 'use of undeclared identifier', not to a template-instantiation error. */


/* StepDims -- the shape of ONE recurrent step, derived once from the runtime scalars. */
struct StepDims {
    uint32_t b, in, hid, gates;   // the inputs
    uint32_t m, k, n;             // matmul extents: m = b, k = in + hid, n = gates * hid
    uint32_t rowsMax;             // rows Fixpipe hands ONE AIV -- the ALLOCATION bound
    uint32_t plane;               // elements of one per-AIV [rowsMax, hid] plane

    CH_BOTH StepDims(uint32_t bIn, uint32_t inIn, uint32_t hidIn, uint32_t gatesIn, bool splitM)
        : b(bIn), in(inIn), hid(hidIn), gates(gatesIn), m(bIn), k(inIn + hidIn),
          n(gatesIn * hidIn), rowsMax(splitM ? CeilDiv(bIn, 2) : bIn),
          plane((splitM ? CeilDiv(bIn, 2) : bIn) * hidIn)
    {}

    // NZ tile footprints, in ELEMENTS of the operand type
    /* Per-pass variants. GRU's two passes have DIFFERENT K (I then H), so the shared `k` (= in +
     * hid, the concat extent) is MEANINGLESS for it and its cube half must use these. */
    CH_BOTH uint32_t ATileElemsK(uint32_t kk, uint32_t c0) const
    {
        return CeilDiv(kk, c0) * CeilAlign(m, CUBE_BLOCK) * c0;
    }
    CH_BOTH uint32_t BTileElemsK(uint32_t kk, uint32_t c0) const
    {
        return CeilDiv(n, c0) * CeilAlign(kk, CUBE_BLOCK) * c0;
    }
    CH_BOTH uint32_t L0CElems() const
    {
        return CeilAlign(m, CUBE_BLOCK) * CeilAlign(n, CUBE_BLOCK);
    }
};

/* PassSlots -- the cube pipeline run N times, with L0 double-buffered.
 * ⚠ WHAT PING-PONGS AND WHAT DOES NOT. Getting this backwards either overflows L0 or loses data:
 * ⚠ Slots are sized at the MAX over passes, not per pass. A stride taken from pass 0 alone
 */
constexpr uint32_t NSLOT = 2;   // ping-pong depth. Pass COUNT is a per-kernel constant (NPASS),
                                // so there is no shared MAX_PASS to keep in sync.

/* ⚠⚠ TWO UNITS LIVE HERE AND CONFUSING THEM IS SILENT.
 * ⚠⚠ TWO UNITS LIVE HERE AND CONFUSING THEM IS SILENT. `LocalTensor(pos, offset, size)` takes the
 */
struct PassSlots {
    uint32_t nPass;
    uint32_t elemsA, elemsB;      // ELEMENTS of the operand type -- the LocalTensor SIZE argument
    uint32_t elemsC, elemsBt;     // ELEMENTS of float
    uint32_t bytesA, bytesB;      // BYTES -- the slot STRIDE, i.e. the offset argument
    uint32_t bytesC, bytesBt;

    /* PHYSICAL slots actually allocated. ⚠ min(nPass, NSLOT), NOT NSLOT: at nPass=1 only one slot
     * exists, and charging the capacity check for two would newly REJECT shapes that fit today --
     * lstm_cell at I=H=64 needs exactly 64KB of L0B, the entire buffer. */
    CH_BOTH uint32_t Depth() const { return (nPass < NSLOT) ? nPass : NSLOT; }

    // BYTE offsets, to be passed straight to LocalTensor's second argument.
    CH_BOTH uint32_t A(uint32_t p) const { return (p % NSLOT) * bytesA; }
    CH_BOTH uint32_t B(uint32_t p) const { return (p % NSLOT) * bytesB; }
    CH_BOTH uint32_t C(uint32_t p) const { return (p % NSLOT) * bytesC; }
    CH_BOTH uint32_t Bt(uint32_t p) const { return (p % NSLOT) * bytesBt; }
};

template <typename TOp>
CH_BOTH PassSlots MakePassSlots(uint32_t nPass, const uint32_t* kPass, uint32_t m, uint32_t n)
{
    PassSlots s;
    s.nPass = nPass;
    s.elemsA = 0;
    s.elemsB = 0;
    const uint32_t c0 = C0<TOp>();
    for (uint32_t p = 0; p < nPass; ++p) {
        const uint32_t a = CeilDiv(kPass[p], c0) * CeilAlign(m, CUBE_BLOCK) * c0;
        const uint32_t b = CeilDiv(n, c0) * CeilAlign(kPass[p], CUBE_BLOCK) * c0;
        if (a > s.elemsA) {
            s.elemsA = a;
        }
        if (b > s.elemsB) {
            s.elemsB = b;
        }
    }
    /* m and n are shared by every pass, so L0C and BT need no max. Every stride here is already a
     * whole number of 32-byte blocks, so each slot starts aligned without further rounding. */
    s.elemsC = CeilAlign(m, CUBE_BLOCK) * CeilAlign(n, CUBE_BLOCK);
    s.elemsBt = BtElems(n);
    s.bytesA = s.elemsA * sizeof(TOp);
    s.bytesB = s.elemsB * sizeof(TOp);
    s.bytesC = s.elemsC * sizeof(float);    // L0C / bias table are ALWAYS fp32
    s.bytesBt = s.elemsBt * sizeof(float);
    return s;
}

/* Fits -- does this shape fit on chip, and if not, WHICH buffer ran out?.
 * ⚠⚠ THIS IS THE REAL CEILING ON HIDDEN SIZE, AND IT IS MUCH LOWER THAN IT LOOKS.
 */
/* ⚠ HOST ONLY, deliberately -- and not merely because it is the host that must decide. On the
 * device pass a string literal has type `const __gm__ char[N]`, so a plain `const char*` member
 * will not even compile there. The check has to run BEFORE the launch anyway: a kernel that has
 * already overflowed L0B cannot report it. */
#ifndef __CCE_AICORE__
struct FitReport {
    bool ok;
    const char* buf;   // first buffer that overflows, or nullptr
    uint32_t need, cap;
};

template <typename TOp>
inline FitReport FitsPass(const PassSlots& s, uint32_t l1Bytes, uint32_t ubBytes)
{
    FitReport r;
    r.ok = false;
    const uint32_t depth = s.Depth();
    r.buf = "L0A";
    r.need = depth * s.bytesA;
    r.cap = CAP_L0A;
    if (r.need > r.cap) {
        return r;
    }
    r.buf = "L0B";
    r.need = depth * s.bytesB;
    r.cap = CAP_L0B;
    if (r.need > r.cap) {
        return r;
    }
    r.buf = "L0C";
    r.need = depth * s.bytesC;
    r.cap = CAP_L0C;
    if (r.need > r.cap) {
        return r;
    }
    r.buf = "BT";
    r.need = depth * s.bytesBt;
    r.cap = CAP_BT;
    if (r.need > r.cap) {
        return r;
    }
    r.buf = "L1";
    r.need = l1Bytes;
    r.cap = CAP_L1;
    if (r.need > r.cap) {
        return r;
    }
    r.buf = "UB";
    r.need = ubBytes;
    r.cap = CAP_UB;
    if (r.need > r.cap) {
        return r;
    }
    r.ok = true;
    r.buf = nullptr;
    return r;
}

/* The nPass=1 case, unchanged for its callers. Delegating rather than duplicating is the whole
 * point: two capacity formulas that drift apart is a silent on-chip overflow, and an overflow has
 * no diagnostic at all. */
template <typename TOp>
inline FitReport Fits(const StepDims& d, uint32_t l1Bytes, uint32_t ubBytes)
{
    const uint32_t kOne[1] = {d.k};
    return FitsPass<TOp>(MakePassSlots<TOp>(1, kOne, d.m, d.n), l1Bytes, ubBytes);
}

#endif   // __CCE_AICORE__

/* NzLayout -- the fractal layout as (Shape, Stride), CuTe-style.
 * ⚠ `rowsAligned` IS A SEPARATE FIELD FROM `rows` ON PURPOSE. It is the *parent* tile's aligned
 */

/* ---------------------------------------------------------------------------------------------
 * GM -> L1
 * ------------------------------------------------------------------------------------------- */

/* ND [rows, cols] in GM -> NZ tile in L1. `parentRows` is normally just `rows`; pass a larger
 * value when this access fills part of a taller tile. */
template <typename T>
__aicore__ inline void CopyInNd2Nz(const AscendC::LocalTensor<T>& l1,
                                   const AscendC::GlobalTensor<T>& gm, uint32_t rows, uint32_t cols,
                                   uint32_t srcRowStride, uint32_t parentRows)
{
    AscendC::Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = cols;
    p.srcNdMatrixStride = 0;
    p.srcDValue = srcRowStride;
    p.dstNzC0Stride = CeilAlign(parentRows, CUBE_BLOCK);
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    AscendC::DataCopy(l1, gm, p);
}

/* Flat byte copy GM -> L1, no layout reinterpretation. Used for bias rows, and by probes that
 * need L1 to contain exactly what the host laid out. */
template <typename T>
__aicore__ inline void CopyInFlat(const AscendC::LocalTensor<T>& l1,
                                  const AscendC::GlobalTensor<T>& gm, uint32_t elems)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = 1;
    cp.blockLen = (uint16_t)(elems * sizeof(T) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = 0;
    AscendC::DataCopy(l1, gm, cp);
}

/* ---------------------------------------------------------------------------------------------
 * L1 -> L0
 * ------------------------------------------------------------------------------------------- */

/* L1 (NZ) -> L0A (NZ). A STRAIGHT COPY -- no transpose -- because both sides are NZ.
 * Verified by measurement; do not add a transpose here to "match" SplitB. */
template <typename T>
__aicore__ inline void SplitA(const AscendC::LocalTensor<T>& l0a, const AscendC::LocalTensor<T>& l1,
                              uint32_t m, uint32_t k)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStep = CeilDiv(m, CUBE_BLOCK);
    p.kStep = CeilDiv(k, C0<T>());
    p.srcStride = CeilDiv(m, CUBE_BLOCK);
    p.dstStride = CeilDiv(m, CUBE_BLOCK);
    AscendC::LoadData(l0a, l1, p);
}

/* L1 (NZ) -> L0B (ZN).
 * ⚠⚠ THE TWO WIDTHS NEED DIFFERENT INSTRUCTIONS, AND THE 4-BYTE ONE IS NOT A GENERALISATION.
 * ⚠ DO NOT "unify" these two branches. The fp32 form run at fp16 scores bad=512/1024: it asserts
 */
template <typename T>
__aicore__ inline void SplitB(const AscendC::LocalTensor<T>& l0b, const AscendC::LocalTensor<T>& l1,
                              uint32_t k, uint32_t n)
{
    const uint32_t kFrac = CeilDiv(k, CUBE_BLOCK);
    const uint32_t nRep = CeilDiv(n, CUBE_BLOCK);
    const uint32_t dstOffset = nRep * CUBE_BLOCK * CUBE_BLOCK;
    const uint32_t srcOffset = CUBE_BLOCK * C0<T>();   // one fractal, 512B for every T
    if constexpr (sizeof(T) == 4) {
        AscendC::LoadData2dTransposeParamsV2 p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)nRep;
        p.srcStride = 2 * kFrac;     // a repeat eats two 512B units, so step by two n-blocks
        p.dstGap = 0;
        p.dstFracGap = nRep - 1;     // its two destination halves are nRep-1 units apart
        p.srcFracGap = kFrac - 1;    // ... and its two SOURCE fractals kFrac-1, not adjacent
        p.addrMode = 0;
        for (uint32_t i = 0; i < kFrac; ++i) {
            AscendC::LoadDataWithTranspose(l0b[i * dstOffset], l1[i * srcOffset], p);
        }
    } else {
        AscendC::LoadData2DParams p;
        p.startIndex = 0;
        p.repeatTimes = (uint8_t)nRep;
        p.srcStride = kFrac;
        p.dstGap = 0;
        p.ifTranspose = true;
        for (uint32_t i = 0; i < kFrac; ++i) {
            AscendC::LoadData(l0b[i * dstOffset], l1[i * srcOffset], p);
        }
    }
}

/* A THIRD CORNER: an operand that is ALREADY TRANSPOSED IN GM.
 * ⚠⚠ THERE IS NO `SplitAFromKM`, AND ONE WAS MEASURED BEFORE IT WAS BELIEVED. Writing the same
 * ⚠⚠ HOW THE FIRST PROBE "PROVED" IT WORKED, because this is the trap and not the fact: the four
 */

/* L1 holds the NZ image of an [n, k] matrix -> L0B, as the B operand of A[m,k] x B[k,n].
 * ⚠ NO transpose: the parameters are SplitA's, with the first extent named `n`. Picking SplitB here
 */
template <typename T>
__aicore__ inline void SplitBFromNK(const AscendC::LocalTensor<T>& l0b,
                                    const AscendC::LocalTensor<T>& l1, uint32_t n, uint32_t k)
{
    AscendC::LoadData2DParamsV2 p;
    p.mStep = CeilDiv(n, CUBE_BLOCK);
    p.kStep = CeilDiv(k, C0<T>());
    p.srcStride = CeilDiv(n, CUBE_BLOCK);
    p.dstStride = CeilDiv(n, CUBE_BLOCK);
    AscendC::LoadData(l0b, l1, p);
}

/* L1 -> BT (bias table). The Ascend 950PR replacement for a unified-core kernel's UB -> L0C bias seed: the
 * table broadcasts one bias row over all M rows in hardware, so the "replicate bias across baseM
 * rows in UB" block of a 310P kernel gets DELETED, not translated.
 * ⚠ `copy_cbuf_to_bt` asserts blockLen is EVEN for 4-byte types. */
template <typename T>
__aicore__ inline void LoadBiasToBT(const AscendC::LocalTensor<float>& bt,
                                     const AscendC::LocalTensor<T>& l1Bias, uint32_t n)
{
    AscendC::DataCopyParams cp;
    cp.blockLen = CeilAlign(n * sizeof(T), BT_ALIGN) / AscendC::ONE_BLK_SIZE;
    cp.srcStride = 0;
    cp.dstStride = 0;
    AscendC::DataCopy(bt, l1Bias, cp);
}

/* ch::BtElems moved to block_lstm_tiling.h. */

/* MMAD.
 * ⚠ THE K TAIL IS FREE. `mp.k` is honoured exactly: lanes of A's last column block and rows of B's
 * ⚠ That measurement only means anything because both pads were poisoned AT ONCE. Poisoning one
 */

/* ⚠⚠ mp.m == 1 RETURNS GARBAGE.
 * ⚠⚠ mp.m == 1 RETURNS GARBAGE. THE M AXIS HAS A FLOOR OF 2.
 * ⚠ This is worth more than its size suggests. BATCH 1 IS A COMMON INFERENCE-TIME SHAPE, the
 */
/* The floor-at-2 is REMOVED. */
CH_BOTH uint32_t MmadM(uint32_t m) { return m; }

/* With a bias table.
 * ⚠ cmatrixInitVal must be false: MmadCal computes `cmatrixInitVal && !isBias`, and a true value
 */
template <typename TC, typename TA, typename TB>
__aicore__ inline void MmadBias(const AscendC::LocalTensor<TC>& l0c,
                                const AscendC::LocalTensor<TA>& l0a,
                                const AscendC::LocalTensor<TB>& l0b,
                                const AscendC::LocalTensor<float>& bt, uint32_t m, uint32_t n,
                                uint32_t k)
{
    AscendC::MmadParams mp;
    mp.m = MmadM(m);   // floor of 2 -- see the note above; m=1 is silently wrong
    /* ⚠ CUBE_BLOCK (16 ELEMENTS), not C0_BYTES (32 BYTES).
     * ⚠ CUBE_BLOCK (16 ELEMENTS), not C0_BYTES (32 BYTES). The old code aligned an ELEMENT count to
     */
    mp.n = CeilAlign(n, CUBE_BLOCK);
    mp.k = k;
    mp.cmatrixInitVal = false;
    mp.unitFlag = 0;
    mp.disableGemv = true;
    AscendC::Mmad(l0c, l0a, l0b, bt, mp);
}

/* Without bias: L0C is initialised from the product alone. */
template <typename TC, typename TA, typename TB>
__aicore__ inline void MmadPlain(const AscendC::LocalTensor<TC>& l0c,
                                 const AscendC::LocalTensor<TA>& l0a,
                                 const AscendC::LocalTensor<TB>& l0b, uint32_t m, uint32_t n,
                                 uint32_t k)
{
    AscendC::MmadParams mp;
    mp.m = MmadM(m);   // floor of 2 -- see the note above; m=1 is silently wrong
    /* ⚠ CUBE_BLOCK (16 ELEMENTS), not C0_BYTES (32 BYTES).
     * ⚠ CUBE_BLOCK (16 ELEMENTS), not C0_BYTES (32 BYTES). The old code aligned an ELEMENT count to
     */
    mp.n = CeilAlign(n, CUBE_BLOCK);
    mp.k = k;
    mp.cmatrixSource = false;
    mp.cmatrixInitVal = true;
    mp.unitFlag = 0;
    mp.disableGemv = true;
    AscendC::Mmad(l0c, l0a, l0b, mp);
}

/* K-accumulating: cmatrixInitVal=false WITH cmatrixSource=false means "add into whatever L0C.
 * ⚠ The three differ only in two boolean fields, and picking the wrong one is not a build error --
 */
template <typename TC, typename TA, typename TB>
__aicore__ inline void MmadAccum(const AscendC::LocalTensor<TC>& l0c,
                                 const AscendC::LocalTensor<TA>& l0a,
                                 const AscendC::LocalTensor<TB>& l0b, uint32_t m, uint32_t n,
                                 uint32_t k)
{
    AscendC::MmadParams mp;
    mp.m = MmadM(m);
    mp.n = CeilAlign(n, CUBE_BLOCK);
    mp.k = k;
    mp.cmatrixSource = false;
    mp.cmatrixInitVal = false;
    mp.unitFlag = 0;
    mp.disableGemv = true;
    AscendC::Mmad(l0c, l0a, l0b, mp);
}

/* ---------------------------------------------------------------------------------------------
 * L0C -> UB
 * ------------------------------------------------------------------------------------------- */

/* ⚠ isToUB=true is what tells the dispatcher the destination is a UB address.
 * ⚠ isToUB=true is what tells the dispatcher the destination is a UB address. The predefined
 * ⚠ WHAT THE HARDWARE ACTUALLY DELIVERS AT ODD m, measured on hardware with a
 */
constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

template <typename T>
/* ⚠⚠ QUANT AND DUAL-DST ARE MUTUALLY EXCLUSIVE ON THE L0C->UB PATH (measured.
 * ⚠⚠ QUANT AND DUAL-DST ARE MUTUALLY EXCLUSIVE ON THE L0C->UB PATH (measured
 */
__aicore__ inline void DrainToUB(const AscendC::LocalTensor<T>& ub,
                                 const AscendC::LocalTensor<float>& l0c, uint32_t m, uint32_t n,
                                 bool splitM)
{
    const uint32_t rowsAlign = CeilAlign(m, CUBE_BLOCK);
    const uint32_t half = ch::CeilDiv(m, 2);
    if constexpr (sizeof(T) == 4) {
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
        fp.nSize = n;
        fp.srcStride = rowsAlign;
        fp.dstStride = n;
        if (splitM) {
            fp.mSize = CeilAlign(m, 2);
            fp.dualDstCtl = 0b01;
        } else {
            fp.mSize = m;
            fp.dualDstCtl = 0b00;
            fp.subBlockId = false;
        }
        AscendC::Fixpipe<T, float, CFG_ROW_MAJOR_UB>(ub, l0c, fp);
    } else {
        (void)splitM;   /* fp16 always splits by construction below */
        AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
        fp.nSize = n;
        fp.srcStride = rowsAlign;
        fp.dstStride = n;
        fp.quantPre = QuantMode_t::F322F16;
        fp.dualDstCtl = 0b00;
        fp.mSize = half;
        fp.subBlockId = false;
        AscendC::Fixpipe<T, float, CFG_ROW_MAJOR_UB>(ub, l0c, fp);
        /* rows [half, m) -> subcore 1's VECOUT. ⚠ DST OFFSET IS ZERO: each
         * subcore's VECOUT is a SEPARATE physical buffer -- `ub` names "my own
         * VECOUT" from whichever subcore reads it. Only the L0C SOURCE advances
         * by `half` rows. */
        if (m > half) {
            AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp1;
            fp1.nSize = n;
            fp1.srcStride = rowsAlign;
            fp1.dstStride = n;
            fp1.quantPre = QuantMode_t::F322F16;
            fp1.dualDstCtl = 0b00;
            fp1.mSize = m - half;
            fp1.subBlockId = true;
            AscendC::Fixpipe<T, float, CFG_ROW_MAJOR_UB>(ub, l0c[half * rowsAlign], fp1);
        }
    }
}

/* The MAIN-LOOP drain: fp32 destination, no quant, hardware M-split (dualDstCtl=0b01). */
__aicore__ inline void DrainToF32(const AscendC::LocalTensor<float>& ub,
                                  const AscendC::LocalTensor<float>& l0c, uint32_t m, uint32_t n,
                                  bool splitM)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
    fp.nSize = n;
    fp.srcStride = CeilAlign(m, CUBE_BLOCK);
    fp.dstStride = n;
    /* ⚠ subBlockId MUST be set in BOTH branches.
     * ⚠ subBlockId MUST be set in BOTH branches. The splitM branch left it
     */
    fp.subBlockId = false;
    if (splitM) {
        fp.mSize = CeilAlign(m, 2);
        fp.dualDstCtl = 0b01;
    } else {
        fp.mSize = m;
        fp.dualDstCtl = 0b00;
    }
    AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(ub, l0c, fp);
}

/* Ragged-M drain: IDENTICAL to DrainToF32 -- the Fixpipe srcStride is derived from. */
__aicore__ inline void DrainToF32Ragged(const AscendC::LocalTensor<float>& ub,
                                        const AscendC::LocalTensor<float>& l0c, uint32_t m,
                                        uint32_t n, bool splitM)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
    fp.nSize = n;
    fp.srcStride = CeilAlign(m, CUBE_BLOCK);
    fp.dstStride = n;
    fp.subBlockId = false;
    if (splitM) {
        fp.mSize = CeilAlign(m, 2);
        fp.dualDstCtl = 0b01;
    } else {
        fp.mSize = m;
        fp.dualDstCtl = 0b00;
    }
    AscendC::Fixpipe<float, float, CFG_ROW_MAJOR_UB>(ub, l0c, fp);
}

/* RowStripe -- the rows of a shared tile that ONE AIV exclusively owns.
 * ⚠ Related constraint, same cause: when two writers share an NZ tile by COLUMN (e.g. the cube
 */
struct RowStripe {
    uint32_t base;    // first row of the shared tile that this core owns
    uint32_t count;   // how many rows
};

/* ch::DrainRowsMax moved to block_lstm_tiling.h (with the layouts it serves). */

/* The stripe `DrainToUB` hands to this AIV.
 * ⚠⚠ THE ODD-m SPLIT IS CeilDiv, NOT m/2 (m/2 was the original, wrong choice). Measured on hardware with a tagged
 * ⚠ Under !splitM the drain has a SINGLE destination (subBlockId=false), so subcore 0 owns every
 */
CH_BOTH RowStripe DrainStripe(uint32_t m, bool splitM, uint32_t subBlockIdx)
{
    RowStripe s;
    if (splitM) {
        const uint32_t half = CeilDiv(m, 2);
        s.base = subBlockIdx * half;
        // The tail AIV may own fewer rows than it was handed, or none at all when m == 1.
        s.count = (s.base >= m) ? 0 : ((m - s.base < half) ? (m - s.base) : half);
    } else {
        s.base = 0;
        s.count = (subBlockIdx == 0) ? m : 0;
    }
    return s;
}

}   // namespace ch

using namespace ch;

/* ODD-SHAPE GM ACCESS (Scheme A, all-MTE). */
namespace odda {

using ch::CeilDiv;
using ch::CeilAlign;
constexpr uint32_t BLK = 32;   // MTE addressing granularity, in BYTES

/* True when a [*, n] GM tensor's rows are legal per-row MTE targets (row stride a 32B multiple).
 * All odd-shape machinery keys off this single predicate. */
CH_BOTH bool RowsAligned(uint32_t n, uint32_t esz) { return (n * esz) % BLK == 0; }

/* ---- Fix class 1: aligned-chunk read + vector shift-extract ------------------------------ */
/* Reads rowElems elements of dtype T from `gm + start` (byte address `byteStart`, possibly. */
/* ⚠ THE SLIDE IS ALWAYS ELEMENT-ALIGNED: GM tensor bases are esz-aligned and every row.
 * ⚠ THE SLIDE IS ALWAYS ELEMENT-ALIGNED: GM tensor bases are esz-aligned and every row
 */
template <typename T>
__aicore__ inline void ReadRowUnaligned(const AscendC::GlobalTensor<T>& gm, uint64_t byteStart,
                                        uint32_t rowElems, uint64_t tensorByteEnd,
                                        const AscendC::LocalTensor<T>& dst,
                                        const AscendC::LocalTensor<T>& stage,
                                        const AscendC::LocalTensor<T>& zero)
{
    const uint32_t esz = sizeof(T);
    const uint32_t want = rowElems * esz;
    /* Clamp BOTH edges to the tensor's own byte extent: the runtime guarantees 32B. */
    const uint64_t lo = byteStart & ~static_cast<uint64_t>(BLK - 1u);
    uint64_t end = byteStart + want;
    if (end > tensorByteEnd) {
        end = tensorByteEnd;
    }
    (void)zero;   /* scalar slide: no zero plane needed anymore */
    if (end <= lo || byteStart >= tensorByteEnd) {
        return;
    }
    const uint32_t headSkip = static_cast<uint32_t>(byteStart - lo);   // bytes into chunk
    const uint32_t burst = static_cast<uint32_t>(end - lo);
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = burst;       // byte-granular, from an ALIGNED base => legal
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(stage, gm[lo / esz], p, AscendC::DataCopyPadExtParams<T>());
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint32_t shiftE = headSkip / esz;           // element-aligned (esz | headSkip)
    const uint32_t n = (want < static_cast<uint32_t>(end - byteStart))
                           ? want / esz : static_cast<uint32_t>(end - byteStart) / esz;
    /* ⚠ BOTH branches are scalar.
     * ⚠ BOTH branches are scalar. A vector Add with an unaligned src base raises an
     */
    for (uint32_t i = 0; i < n; ++i) {
        dst.SetValue(i, stage.GetValue(shiftE + i));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/* ---- Fix class 2: 32B-segment scatter write ------------------------------------------------ */
/* Writes a real-H GM plane [rows, H] (row stride H*esz, possibly odd) from a PADDED UB source. */
template <typename T>
__aicore__ inline void ScatterPlaneOdd(const AscendC::LocalTensor<T>& src,
                                       const AscendC::GlobalTensor<T>& gm,
                                       uint32_t rowStart, uint32_t rows,
                                       uint32_t hidReal, uint32_t hidPad,
                                       const AscendC::LocalTensor<T>& staging,
                                       const AscendC::LocalTensor<T>& zero,
                                       uint32_t totalRowsOfTensor)
{
    const uint32_t esz = sizeof(T);
    const uint32_t rowB = hidReal * esz;              // GM row stride in bytes
    if (rowB % BLK == 0) {
        /* aligned rows: per-row strided copy (one call) -- the historical fast path */
        AscendC::DataCopyExtParams p;
        p.blockCount = (uint16_t)rows;
        p.blockLen = rowB;
        p.srcStride = (hidPad - hidReal) * esz / BLK;  // UB gap, 32B units
        p.dstStride = 0;                                // GM rows contiguous
        AscendC::DataCopyPad(gm[rowStart * hidReal], src, p);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
    /* Odd rows: byte-partition. Segment k covers tensor bytes [k*32, k*32+32) of the plane
     * region [rowStart*rowB, rowStart*rowB + rows*rowB). */
    const uint32_t planeB = rows * rowB;
    const uint32_t seg0 = rowStart * rowB;             // region start byte (may be unaligned)
    const uint32_t segEnd = seg0 + planeB;
    const uint32_t k0 = seg0 / BLK;                    // first segment covering the region
    const uint32_t k1 = (segEnd + BLK - 1) / BLK;      // one past last
    for (uint32_t k = k0; k < k1; ++k) {
        if (k % 2 != 0) {                              // owner parity: 2 AIVs per cluster
            continue;
        }
        const uint32_t s = k * BLK;                    // segment start (32B-aligned GLOBAL byte)
        uint32_t len = BLK;
        if (s + len > segEnd) {
            len = segEnd - s;
        }
        if (len == 0) {
            continue;
        }
        /* Fill staging[0..len) from the source rows. A segment spans rows
         * [ (s - seg0)/rowB , ((s + len - 1) - seg0)/rowB ] -- at most 2. */
        uint32_t rel = s - seg0;
        uint32_t r = rel / rowB;
        uint32_t coff = rel - r * rowB;                // byte offset within row r
        uint32_t done = 0;
        while (done < len) {
            const uint32_t take = ((coff + (len - done) <= rowB) ? (len - done) : (rowB - coff));
            const uint32_t takeE = take / esz;         // esz-divisible: rowB and 32 both mult of esz
            const uint32_t coffE = coff / esz;
            /* scalar gather: src[r*hidPad + coffE] sits at an arbitrary byte offset --
             * a vector Add on it violates the 32B operand-base rule (see ReadRowUnaligned) */
            for (uint32_t i = 0; i < takeE; ++i) {
                staging.SetValue(done / esz + i, src.GetValue(r * hidPad + coffE + i));
            }
            done += take;
            ++r;
            coff = 0;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        /* one aligned burst; the tail segment may be shorter than 32B */
        AscendC::DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = len;
        p.srcStride = 0;
        p.dstStride = 0;
        AscendC::DataCopyPad(gm[s / esz], staging, p);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    (void)totalRowsOfTensor;
}

}   // namespace odda

using namespace odda;

/* vec_helper.h -- the AIV-side half of the raw Ascend 950PR (dav_3510) RNN kernels. */


namespace vh {

/* Activations.
 * ⚠⚠ NO `PipeBarrier<PIPE_V>` BETWEEN THE CHAINED OPS -- THAT IS Ascend 950PR-ONLY, AND IT IS MEASURED.
 * ⚠ THIS HEADER IS THEREFORE NOT PORTABLE BACKWARDS. Retargeting any of it to 910B/A2 or A3 needs
 */

/* sigmoid(x) = 1/(1+exp(-x)), IN PLACE on dst[0:n]; t1, t2 are scratch (>= n each). */
template <typename T>
__aicore__ inline void SigmoidVec(const AscendC::LocalTensor<T>& dst,
                                  const AscendC::LocalTensor<T>& t1,
                                  const AscendC::LocalTensor<T>& t2, uint32_t n)
{
    AscendC::Muls(t1, dst, (float)-1.0, n);
    if constexpr (sizeof(T) == 2) {
        AscendC::Maxs(t1, t1, (float)-11.0, n);          // clip: exp overflows fp16 past ~11.09
    }
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, (float)1.0, n);
    AscendC::Duplicate<T>(t2, static_cast<T>(1.0), n);
    AscendC::Div(dst, t2, t1, n);
}

/* tanh(x), RANGE-SPLIT.
 * ⚠⚠ THE OBVIOUS FORMULA IS CATASTROPHICALLY WRONG NEAR ZERO, AND WE SHIPPED IT.
 * ⚠ AND `AscendC::Tanh` IS NOT AN ESCAPE. impl/adv_api/detail/math/tanh/tanh_3510_impl.h ships two
 */
template <typename T>
__aicore__ inline void TanhVec(const AscendC::LocalTensor<T>& dst,
                               const AscendC::LocalTensor<T>& src,
                               const AscendC::LocalTensor<T>& t1,
                               const AscendC::LocalTensor<T>& t2,
                               const AscendC::LocalTensor<T>& t3,
                               const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    // --- near zero: tanh(x) = x + x^3 * P(x^2), minimax P (tanh_3510_impl.h's constants) --------
    AscendC::Mul(t1, src, src, n);                          // t1 = x^2
    AscendC::Muls(t2, t1, (float)0.0157296831, n);
    AscendC::Adds(t2, t2, (float)-0.0523029624, n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, (float)0.133152977, n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, (float)-0.333327681, n);
    AscendC::Mul(t2, t2, t1, n);                            // t2 = x^2 * P
    AscendC::Mul(t2, t2, src, n);                           // t2 = x^3 * P
    AscendC::Add(t2, t2, src, n);                           // t2 = x + x^3 * P

    // --- away from zero: the exp form, which is fine because the answer is not near zero --------
    AscendC::Muls(t3, src, (float)2.0, n);
    if constexpr (sizeof(T) == 2) {
        AscendC::Mins(t3, t3, (float)11.0, n);              // fp16: exp overflows past ~11.09
    } else {
        AscendC::Mins(t3, t3, (float)20.0, n);              // fp32: e^{2x} overflows past ~44
    }
    AscendC::Exp(t3, t3, n);
    AscendC::Adds(t1, t3, (float)1.0, n);                   // t1 is free again
    AscendC::Adds(t3, t3, (float)-1.0, n);
    AscendC::Div(t3, t3, t1, n);

    // --- join ---------------------------------------------------------------------------------
    AscendC::Abs(t1, src, n);
    AscendC::Compares(msk, t1, (float)0.55, AscendC::CMPMODE::LT, n);
    AscendC::Select(dst, msk, t2, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
}

/* ---------------------------------------------------------------------------------------------
 * Gate extraction
 * ------------------------------------------------------------------------------------------- */


/* LSTM gate epilogue -- PyTorch order i, f, g, o. */
/* `co` receives tanh(c_t) and SURVIVES the call.
 * ⚠ Passing `hh` for `co` is legal and is exactly what the 11-argument overload below does: h is
 */
template <typename T>
__aicore__ inline void LstmGates(const AscendC::LocalTensor<T>& gi,
                                 const AscendC::LocalTensor<T>& gf,
                                 const AscendC::LocalTensor<T>& gg,
                                 const AscendC::LocalTensor<T>& go,
                                 const AscendC::LocalTensor<T>& cc,
                                 const AscendC::LocalTensor<T>& hh,
                                 const AscendC::LocalTensor<T>& co,
                                 const AscendC::LocalTensor<T>& t1,
                                 const AscendC::LocalTensor<T>& t2,
                                 const AscendC::LocalTensor<T>& t3,
                                 const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    SigmoidVec(gi, t1, t2, n);              // i
    SigmoidVec(gf, t1, t2, n);              // f
    TanhVec(gg, gg, t1, t2, t3, msk, n);    // g
    SigmoidVec(go, t1, t2, n);              // o
    AscendC::Mul(t1, gi, gg, n);            // i*g
    AscendC::Mul(cc, gf, cc, n);            // f*c_prev
    AscendC::Add(cc, cc, t1, n);            // c = f*c_prev + i*g
    TanhVec(co, cc, t1, t2, t3, msk, n);    // co = tanh(c)
    AscendC::Mul(hh, go, co, n);            // h = o*tanh(c)
}

/* Unified LSTM gate epilogue with peephole, forget_bias, cell_clip. */
template <typename T>
__aicore__ inline void LstmGatesFull(const AscendC::LocalTensor<T>& gi,
                                     const AscendC::LocalTensor<T>& gf,
                                     const AscendC::LocalTensor<T>& gg,
                                     const AscendC::LocalTensor<T>& go,
                                     const AscendC::LocalTensor<T>& cc,
                                     const AscendC::LocalTensor<T>& hh,
                                     const AscendC::LocalTensor<T>& co,
                                     const AscendC::LocalTensor<T>& wciUB,
                                     const AscendC::LocalTensor<T>& wcfUB,
                                     const AscendC::LocalTensor<T>& wcoUB,
                                     float forgetBias, float cellClip,
                                     uint32_t usePeephole,
                                     const AscendC::LocalTensor<T>& t1,
                                     const AscendC::LocalTensor<T>& t2,
                                     const AscendC::LocalTensor<T>& t3,
                                     const AscendC::LocalTensor<uint8_t>& msk, uint32_t n,
                                     uint32_t rows = 1)
{
    const uint32_t nRow = (rows > 0) ? (n / rows) : n;
    if (forgetBias != 0.0f) {
        AscendC::Adds(gf, gf, forgetBias, n);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (usePeephole) {
        /* ⚠ peep weights are ONE [nRow] vector; the gate/state operands are.
         * ⚠ peep weights are ONE [nRow] vector; the gate/state operands are
         */
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::Mul(t1[r * nRow], wciUB, cc[r * nRow], nRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(gi[r * nRow], gi[r * nRow], t1[r * nRow], nRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(t1[r * nRow], wcfUB, cc[r * nRow], nRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(gf[r * nRow], gf[r * nRow], t1[r * nRow], nRow);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    SigmoidVec(gi, t1, t2, n);
    SigmoidVec(gf, t1, t2, n);
    TanhVec(gg, gg, t1, t2, t3, msk, n);
    AscendC::Mul(t1, gi, gg, n);
    AscendC::Mul(cc, gf, cc, n);
    AscendC::Add(cc, cc, t1, n);
    AscendC::PipeBarrier<PIPE_ALL>();
    if (cellClip > 0.0f) {
        AscendC::Mins(cc, cc, cellClip, n);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Muls(t1, cc, -1.0f, n);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Mins(t1, t1, cellClip, n);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Muls(cc, t1, -1.0f, n);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (usePeephole) {
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::Mul(t1[r * nRow], wcoUB, cc[r * nRow], nRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(go[r * nRow], go[r * nRow], t1[r * nRow], nRow);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    SigmoidVec(go, t1, t2, n);
    TanhVec(co, cc, t1, t2, t3, msk, n);
    AscendC::Mul(hh, go, co, n);
}

/* The form that does NOT keep tanh(c): it lands in `hh` and is immediately consumed. Bit-identical
 * to the above with co == hh, which is how it is implemented rather than said. */
template <typename T>
__aicore__ inline void LstmGates(const AscendC::LocalTensor<T>& gi,
                                 const AscendC::LocalTensor<T>& gf,
                                 const AscendC::LocalTensor<T>& gg,
                                 const AscendC::LocalTensor<T>& go,
                                 const AscendC::LocalTensor<T>& cc,
                                 const AscendC::LocalTensor<T>& hh,
                                 const AscendC::LocalTensor<T>& t1,
                                 const AscendC::LocalTensor<T>& t2,
                                 const AscendC::LocalTensor<T>& t3,
                                 const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    LstmGates(gi, gf, gg, go, cc, hh, hh, t1, t2, t3, msk, n);
}

/* Recurrence feedback: UB -> L1, placing NZ column blocks BY HAND.
 * ⚠ NOT `DataCopy(l1, ub, Nd2NzParams)`: that overload builds a COMPACT NZ tile through
 * ⚠ `srcCols` MUST be a MULTIPLE OF c0: `cp.srcStride` counts 32-BYTE BLOCKS, and a
 */
template <typename T>
__aicore__ inline void FeedbackToL1(const AscendC::LocalTensor<T>& l1,
                                    const AscendC::LocalTensor<T>& src, const NzLayout& dstTile,
                                    uint32_t srcCols, uint32_t dstColBlock0,
                                    const ch::RowStripe& stripe)
{
    const uint32_t c0 = dstTile.c0;
    const uint32_t srcBlocks = srcCols / c0;
    for (uint32_t j = 0; j < srcBlocks; ++j) {
        AscendC::DataCopyParams cp;
        cp.blockCount = (uint16_t)stripe.count;      // one 32B block per row I own
        cp.blockLen = 1;                             // c0 elements == 32B exactly
        cp.srcStride = (uint16_t)(srcBlocks - 1);    // skip this row's other SOURCE column blocks
        cp.dstStride = 0;                            // rows are contiguous in an NZ block
        AscendC::DataCopy(l1[dstTile.ColBlock(dstColBlock0 + j) + stripe.base * c0], src[j * c0],
                          cp);
    }
}

}   // namespace vh

/* sync_helper.h -- ALL synchronization for the raw Ascend 950PR (dav_3510) kernels, in one place. */


namespace sh {

/* BATCH SCHEDULING (`__schedmode__` / `SetScheduleMode`) is NOT set here. */

/* Intra-core: order one pipe against another, within a single core. */
template <AscendC::HardEvent E>
__aicore__ inline void PipeWait(event_t id = EVENT_ID0)
{
    AscendC::SetFlag<E>(id);
    AscendC::WaitFlag<E>(id);
}

__aicore__ inline void WaitMte2ToMte1() { PipeWait<AscendC::HardEvent::MTE2_MTE1>(); }  // GM->L1 before L1->L0
__aicore__ inline void WaitMte1ToM()    { PipeWait<AscendC::HardEvent::MTE1_M>(); }     // L1->L0/BT before Mmad
__aicore__ inline void WaitMToFix()     { PipeWait<AscendC::HardEvent::M_FIX>(); }      // Mmad before the drain


/* M-pipe reads (Mmad, incl. */
__aicore__ inline void WaitMToMte1()    { PipeWait<AscendC::HardEvent::M_MTE1>(); }

/* MTE1 reads (SplitA/SplitB pulling L1 into L0A/L0B) before the NEXT MTE2 write that
 * overwrites the same L1 staging bytes. The wave loop re-issues CopyInNd2Nz(a1/b1)
 * every kb / every gate; v1.0 loads A once per chunk and never hits this pairing. */
__aicore__ inline void WaitMte1ToMte2() { PipeWait<AscendC::HardEvent::MTE1_MTE2>(); }

/* ---------------------------------------------------------------------------------------------
 * Cross-core. Both ends of each protocol are adjacent ON PURPOSE.
 * ------------------------------------------------------------------------------------------- */
constexpr uint16_t FLAG_C2V = 8;
constexpr uint16_t FLAG_V2C = 9;

/* ---- CUBE -> VECTOR ----------------------------------------------------------------------
 * Plain set / wait. The cube raises it from the FIX pipe once the drain has landed; both AIVs
 * wait. Nothing subtle here.
 */
__aicore__ inline void CubeSignalVec() { AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_C2V); }
__aicore__ inline void VecWaitCube() { AscendC::CrossCoreWaitFlag(FLAG_C2V); }

/* VECTOR -> CUBE ------------------------------------------------------------------------.
 * ⚠⚠ THIS IS A BARRIER, NOT A COUNTING SEMAPHORE. Measured empirically (one build per
 * ⚠ The cube's wait sits in the M pipe, but its next read of the fed-back data is on MTE2/MTE1,
 */
__aicore__ inline void VecSignalCube() { AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_V2C); }
__aicore__ inline void CubeWaitVec()
{
    AscendC::CrossCoreWaitFlag<0x2, PIPE_M>(FLAG_V2C);
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace sh

/* fwd_loop_impl.h -- device half of the persistent LSTM FORWARD sweep, the mirror of.
 * ⚠ Compile with -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert
 */


/* Its own namespace, like gru::. bwd_loop_impl.h defines Layout / CubeLoop / VectorLoop too, with
 * different bodies; unqualified names would let the linker silently pick one.
 * ⚠ SPLIT / GATES / C0F / PickRowsPerBlock / Layout are in fwd_layout.h -- the host needs them. */
namespace fwd {

/* Dtype-aware constants for the INSTANTIATED operand type. */
template <typename T>
struct DtypeTraits {
    static constexpr uint32_t C0F = ch::C0_BYTES / sizeof(T);
    static constexpr uint32_t ELEM_SZ = sizeof(T);
};

/* One [rows, H] plane of a gate-minor [rows, GATES*H] block in GM, and its inverse. Strided rather
 * than "load the whole [rows, 4H] then gather": the interleaved staging buffer would cost four
 * extra planes of UB in each direction, and the budget below has no room for eight. */
template <typename T>
__aicore__ inline void LoadGatePlane(const AscendC::LocalTensor<T>& dst,
                                     const AscendC::GlobalTensor<T>& gm, uint32_t rows,
                                     uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(hid * sizeof(T) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = (uint16_t)((GATES * hid - hid) * sizeof(T) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm[g * hid], cp);
}

template <typename T>
__aicore__ inline void StoreGatePlane(const AscendC::GlobalTensor<T>& gm,
                                      const AscendC::LocalTensor<T>& src, uint32_t rows,
                                      uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(hid * sizeof(T) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = (uint16_t)((GATES * hid - hid) * sizeof(T) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm[g * hid], src, cp);
}

/* GM/WS(T) <-> fp32-chain crossing wrapper. fp32: plain move, no cast. fp16: Cast through
 * the T-sized tBuf plane (gru_grad's idiom). A named template function because the device
 * compiler does not accept lambdas in __aicore__ code. (Gate LOADS need no staging: igates
 * live in an fp32 workspace region for both dtypes.) */
template <typename T>
__aicore__ inline void StoreGateX(const AscendC::LocalTensor<float>& src,
                                  const AscendC::LocalTensor<T>& tBuf,
                                  const AscendC::GlobalTensor<T>& storeGM, uint32_t sOff,
                                  uint32_t rows, uint32_t hid, uint32_t work, uint32_t g)
{
    if constexpr (sizeof(T) == 2) {
        AscendC::Cast(tBuf, src, AscendC::RoundMode::CAST_RINT, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        StoreGatePlane(storeGM[sOff], tBuf, rows, hid, g);
        /* tBuf is REWRITTEN by the very next Cast -- the MTE3 read above must land
         * first. PIPE_ALL was demonstrably NOT sufficient for this V->MTE3->V WAR
         * on real 950PR (the 2nd/4th gate of the fp16 4-call chain corrupted);
         * the named MTE3_V event names the exact hazard (paradigm K2). */
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();
    } else {
        StoreGatePlane(storeGM[sOff], src, rows, hid, g);
    }
}

/* ATileLayout retired: the A-tile NZ layout is precomputed as fwd::Layout::aLay
 * (TilingFunc fills it; c0 is dtype-dependent and rides with the layout). */

/* ---------------------------------------------------------------------------------------------
 * Cube half
 * ------------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void CubeLoop(AscendC::GlobalTensor<T> wtGM, uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.bElems);
    /* Ragged batch: clamp the recurrence M to this cluster's actual rows. SplitA keeps L.m
     * (the PARENT L1 tile's row stride); only the Mmad/drain extents shrink. */
    const uint32_t blockRows = (blockBase + L.m <= L.mAll) ? L.m : (L.mAll - blockBase);

    /* Hoisted out of the timestep loop: W_hh^T reaches L1 once for the whole sequence. This is the
     * entire point of the kernel being persistent. Gate g is the column range [g*H, (g+1)*H) of
     * [H, 4H], so each tile is a compact [k=H, n=H] load carrying the parent's row stride. */
    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
        ch::CopyInNd2Nz<T>(b1, wtGM[g * L.hid], L.hid, L.n, GATES * L.hid, L.hid);
    }
    sh::WaitMte2ToMte1();

    for (uint32_t s = 0; s < L.steps; ++s) {
        sh::CubeWaitVec();   // h_{t-1} has landed in L1 (and the AIVs are done reading the drain)

        /* ⚠ fp16 SPLIT-A: the hi SplitA is INSIDE the gate loop. The lo SplitA of gate
         * g-1 leaves LO in a2, so hoisting the hi load out of the loop (as fp32 does)
         * would feed every gate-after-the-first a residual-only A -- measured: gate0
         * exact, gates 1-3 collapsed. fp32 keeps the hoisted single load. */
        if constexpr (sizeof(T) != 2) {
            ch::SplitA<T>(a2, a1, L.m, L.hid);
        }

        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            if constexpr (sizeof(T) == 2) {
                ch::SplitA<T>(a2, a1, L.m, L.hid);        // hi capture (per gate)
            }
            ch::SplitB<T>(b2, b1, L.hid, L.n);
            sh::WaitMte1ToM();
            ch::MmadPlain(c, a2, b2, blockRows, L.n, L.hid);
            if constexpr (sizeof(T) == 2) {
                /* second capture: consume the lo blocks into the SAME L0C. The barrier
                 * is load-bearing: the lo SplitA rewrites a2 on MTE1 while the hi Mmad
                 * reads it on the M pipe. */
                AscendC::PipeBarrier<PIPE_ALL>();
                const NzLayout& aLay2 = L.aLay;
                ch::SplitA<T>(a2, a1[aLay2.ColBlock(L.hid / DtypeTraits<T>::C0F)], L.m, L.hid);
                sh::WaitMte1ToM();
                ch::MmadAccum(c, a2, b2, blockRows, L.n, L.hid);
            }
            /* ⚠ The next gate reuses L0B (and fp16 reuses a2), so its MTE1 loads must
             * not overtake this Mmad's reads. Without this the last gate silently wins
             * parts of the earlier ones. */
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        sh::WaitMToFix();
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, L.cub[g], L.plane);
            ch::DrainToF32Ragged(cUB, c, blockRows, L.n, SPLIT);
        }
        /* The signal must not pass while FIX drains are still in flight: it would
         * release the AIVs to read VECOUT planes the Fixpipe has not landed yet. */
        AscendC::PipeBarrier<PIPE_ALL>();
        sh::CubeSignalVec();
    }
}

/* Vector half.
 * ⚠ hidReal: the GM tensors h_prev/cs_prev keep the REAL H, so their seed reads and the co
 */
/* Scoped per-line write-back: makes JUST-WRITTEN WS rows GM-resident so later
 * readers cannot lose them to an L2 dirty-line drop (measured repeatedly: rows
 * verified correct at the write site, stale/garbage at the read site -- seeds,
 * carries, and the store's first gate-blocks all showed it).
 * ⚠⚠ THREE-ARGUMENT form with DcciDst::CACHELINE_OUT is MANDATORY: the
 * two-argument template compiles to a DIFFERENT (two-operand) dcci instruction
 * that is a NO-OP for GM lines on arch35 -- every per-line clean before this
 * fix silently did nothing, and the WS lines survived (or not) purely on
 * L2-dirty-line eviction luck. The repo's arch35 kernels (scatter_add,
 * embedding_dense_grad, ...) all use the DcciDst form. */
template <typename DT>
__aicore__ inline void CleanWsLines(const AscendC::GlobalTensor<DT>& gm,
                                    uint64_t elemStart, uint32_t elems) {
    const uint64_t bytes = static_cast<uint64_t>(elems) * sizeof(DT);
    for (uint64_t off = 0; off < bytes; off += 32) {
        AscendC::DataCacheCleanAndInvalid<DT, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(
            gm[elemStart + off / sizeof(DT)]);
    }
}

template <typename T>
__aicore__ inline void VectorLoop(const ch::RowStripe& stripe, uint32_t blockBase,
                                  AscendC::GlobalTensor<float> igGM,
                                  AscendC::GlobalTensor<T> coAllGM,
                                  AscendC::GlobalTensor<T> h0GM,
                                  AscendC::GlobalTensor<T> c0GM, AscendC::GlobalTensor<T> hAllGM,
                                  AscendC::GlobalTensor<float> cAllGM,
                                  AscendC::GlobalTensor<float> storeGM,
                                  AscendC::GlobalTensor<T> coGM, uint32_t wantCo, const Layout& L,
                                  AscendC::GlobalTensor<T> wciGM, AscendC::GlobalTensor<T> wcfGM,
                                  AscendC::GlobalTensor<T> wcoGM,
                                  float forgetBias, float cellClip, uint32_t usePeephole,
                                  uint32_t gateOrder, uint32_t hidReal)
{
    /* ⚠ THE VECTOR CHAIN IS ALWAYS FP32 (repo convention: bidirection_lstm's fp16 kernel and.
     * ⚠ THE VECTOR CHAIN IS ALWAYS FP32 (repo convention: bidirection_lstm's fp16 kernel and
     */
    AscendC::LocalTensor<float> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<float> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<float> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<float> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<float> cc(AscendC::TPosition::VECCALC, L.cc, L.plane);
    AscendC::LocalTensor<float> hh(AscendC::TPosition::VECCALC, L.hh, L.plane);
    AscendC::LocalTensor<float> co(AscendC::TPosition::VECCALC, L.co, L.plane);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<float> t4(AscendC::TPosition::VECCALC, L.t4, L.plane);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, L.msk, L.plane);
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.aElems);
    /* One T-sized staging plane, REUSED SEQUENTIALLY per crossing (load -> barrier -> cast ->
     * barrier): a single slot sized `plane` T-elements covers every individual crossing, while
     * batching several planes through it at once could overflow at small mBlk. */
    AscendC::LocalTensor<T> tBufT(AscendC::TPosition::VECCALC, L.tBuf, L.plane);

    const uint32_t work = stripe.count * L.hid;          // padded plane work size
    const uint32_t workReal = stripe.count * hidReal;    // REAL elements in a GM row-block
    const uint32_t gRow = blockBase + stripe.base;    // GLOBAL row this AIV starts at
    const uint32_t rowOff = gRow * L.hid;             // padded WS row stride
    const uint32_t rowOffReal = gRow * hidReal;       // REAL GM row stride
    const NzLayout& aLay = L.aLay;

    AscendC::LocalTensor<float> wciUB(AscendC::TPosition::VECCALC, L.wci, L.hid);
    AscendC::LocalTensor<float> wcfUB(AscendC::TPosition::VECCALC, L.wcf, L.hid);
    AscendC::LocalTensor<float> wcoUB(AscendC::TPosition::VECCALC, L.wco, L.hid);

    /* ⚠ A subcore that owns no rows still has to ride EVERY round: the V2C flag is a barrier and
     * needs both subcores, or the cube waits forever -- measured: a subcore that skips the barrier stalls its partner. */
    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.steps; ++s) {
            sh::VecSignalCube();
            sh::VecWaitCube();
        }
        return;
    }

    // h and c are seeded once and then carried in UB for the whole sweep -- no GM round trip.
    /* Seeds are REAL-length PER ROW (byte-granular, isPad=true -- a non-32B blockLen with
     * isPad=false is an MTE violation, measured as an AICORE_EXCEPTION on odd H). The plane
     * is pre-zeroed so every row's pad columns start at 0 and stay 0 forever (weights' pad
     * columns are 0). fp16 stages each row through tBufT and Casts; fp32 lands directly. */
    {
        AscendC::Duplicate<float>(hh, 0.0f, work);
        AscendC::Duplicate<float>(cc, 0.0f, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        /* ⚠ ODD H: seed row bases r*H*esz are NOT 32B-aligned. Aligned-chunk read + element
         * slide (odda::ReadRowUnaligned); fp16 stages through tBufT then Casts, fp32 lands
         * directly. The plane is pre-zeroed so clamped/unread pad columns stay 0. */
        const bool oddH = !odda::RowsAligned(hidReal, sizeof(T));
        const uint64_t hTensEnd = static_cast<uint64_t>(L.mAll) * hidReal * sizeof(T);
        if (oddH) {
            AscendC::Duplicate<T>(t2.template ReinterpretCast<T>(), static_cast<T>(0),
                                  L.plane * 2);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t r = 0; r < stripe.count; ++r) {
            if constexpr (sizeof(T) == 2) {
                if (oddH) {
                    odda::ReadRowUnaligned<T>(h0GM, (rowOffReal + r * hidReal) * sizeof(T),
                                              hidReal, hTensEnd, tBufT,
                                              t1.template ReinterpretCast<T>(),
                                              t2.template ReinterpretCast<T>());
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(hh[r * L.hid], tBufT, AscendC::RoundMode::CAST_NONE, hidReal);
                } else {
                    AscendC::DataCopyExtParams pe;
                    pe.blockCount = 1;
                    pe.blockLen = hidReal * sizeof(T);
                    pe.srcStride = 0;
                    pe.dstStride = 0;
                    AscendC::DataCopyPad(tBufT, h0GM[rowOffReal + r * hidReal], pe,
                                         AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                         static_cast<T>(0)));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(hh[r * L.hid], tBufT, AscendC::RoundMode::CAST_NONE, hidReal);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                if (oddH) {
                    odda::ReadRowUnaligned<T>(h0GM, (rowOffReal + r * hidReal) * sizeof(T),
                                              hidReal, hTensEnd, hh[r * L.hid],
                                              tBufT, t2.template ReinterpretCast<T>());
                } else {
                    AscendC::DataCopyExtParams pe;
                    pe.blockCount = 1;
                    pe.blockLen = hidReal * sizeof(T);
                    pe.srcStride = 0;
                    pe.dstStride = 0;
                    AscendC::DataCopyPad(hh[r * L.hid], h0GM[rowOffReal + r * hidReal], pe,
                                         AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                         static_cast<T>(0)));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        for (uint32_t r = 0; r < stripe.count; ++r) {
            if constexpr (sizeof(T) == 2) {
                if (oddH) {
                    odda::ReadRowUnaligned<T>(c0GM, (rowOffReal + r * hidReal) * sizeof(T),
                                              hidReal, hTensEnd, tBufT,
                                              t1.template ReinterpretCast<T>(),
                                              t2.template ReinterpretCast<T>());
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(cc[r * L.hid], tBufT, AscendC::RoundMode::CAST_NONE, hidReal);
                } else {
                    AscendC::DataCopyExtParams pe;
                    pe.blockCount = 1;
                    pe.blockLen = hidReal * sizeof(T);
                    pe.srcStride = 0;
                    pe.dstStride = 0;
                    AscendC::DataCopyPad(tBufT, c0GM[rowOffReal + r * hidReal], pe,
                                         AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                         static_cast<T>(0)));
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(cc[r * L.hid], tBufT, AscendC::RoundMode::CAST_NONE, hidReal);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                if (oddH) {
                    odda::ReadRowUnaligned<T>(c0GM, (rowOffReal + r * hidReal) * sizeof(T),
                                              hidReal, hTensEnd, cc[r * L.hid],
                                              tBufT, t2.template ReinterpretCast<T>());
                } else {
                    AscendC::DataCopyExtParams pe;
                    pe.blockCount = 1;
                    pe.blockLen = hidReal * sizeof(T);
                    pe.srcStride = 0;
                    pe.dstStride = 0;
                    AscendC::DataCopyPad(cc[r * L.hid], c0GM[rowOffReal + r * hidReal], pe,
                                         AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                         static_cast<T>(0)));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    if (usePeephole) {
        /* peephole weights: REAL length, zero tail into the padded plane.
         * ⚠ Zero the FULL plane first, then load hidReal real elements on top:
         */
        AscendC::Duplicate<float>(wciUB, 0.0f, L.hid);
        AscendC::Duplicate<float>(wcfUB, 0.0f, L.hid);
        AscendC::Duplicate<float>(wcoUB, 0.0f, L.hid);
        AscendC::PipeBarrier<PIPE_ALL>();
        /* peephole weights: REAL length load */
        AscendC::DataCopyExtParams pe;
        pe.blockCount = 1;
        pe.blockLen = hidReal * sizeof(T);
        pe.srcStride = 0;
        pe.dstStride = 0;
        if constexpr (sizeof(T) == 2) {
            AscendC::DataCopyPad(tBufT, wciGM, pe,
                                 AscendC::DataCopyPadExtParams<T>(true, 0, 0, static_cast<T>(0)));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(wciUB, tBufT, AscendC::RoundMode::CAST_NONE, hidReal);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(tBufT, wcfGM, pe,
                                 AscendC::DataCopyPadExtParams<T>(true, 0, 0, static_cast<T>(0)));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(wcfUB, tBufT, AscendC::RoundMode::CAST_NONE, hidReal);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(tBufT, wcoGM, pe,
                                 AscendC::DataCopyPadExtParams<T>(true, 0, 0, static_cast<T>(0)));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(wcoUB, tBufT, AscendC::RoundMode::CAST_NONE, hidReal);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            AscendC::DataCopyPad(wciUB, wciGM, pe,
                                 AscendC::DataCopyPadExtParams<T>(true, 0, 0, static_cast<T>(0)));
            AscendC::DataCopyPad(wcfUB, wcfGM, pe,
                                 AscendC::DataCopyPadExtParams<T>(true, 0, 0, static_cast<T>(0)));
            AscendC::DataCopyPad(wcoUB, wcoGM, pe,
                                 AscendC::DataCopyPadExtParams<T>(true, 0, 0, static_cast<T>(0)));
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        /* tail already zeroed by the full-plane Duplicate above */
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    /* Slot 0 of the [T+1, B, H] histories IS h_0 / c_0. Writing it here is what lets the caller
     * take h_prev / c_prev as `[:-1]` and y / c_cur as `[1:]` -- views, not copies. */
    if constexpr (sizeof(T) == 2) {
        AscendC::Cast(tBufT, hh, AscendC::RoundMode::CAST_RINT, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(hAllGM[rowOff], tBufT, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        /* cAll is an ALWAYS-fp32 plane: the fp32 cell state lands unquantised. */
        AscendC::DataCopy(cAllGM[rowOff], cc, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        /* SPLIT-A feedback: hi capture to blocks [0, hid/c0), then lo = h - hi captured to
         * blocks [hid/c0, 2*hid/c0). The cube sums both Mmads -> fp32-grade precision. */
        AscendC::Cast(tBufT, hh, AscendC::RoundMode::CAST_RINT, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        vh::FeedbackToL1<T>(a1, tBufT, aLay, L.hid, 0, stripe);
        /* ⚠ tBufT is REWRITTEN by the very next Cast: the MTE3 read above must land
         * first (cross-pipe, submission order != completion order). */
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(t1, tBufT, AscendC::RoundMode::CAST_NONE, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Sub(t1, hh, t1, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(tBufT, t1, AscendC::RoundMode::CAST_RINT, work);
        AscendC::PipeBarrier<PIPE_ALL>();
        vh::FeedbackToL1<T>(a1, tBufT, aLay, L.hid, L.hid / DtypeTraits<T>::C0F, stripe);
    } else {
        AscendC::DataCopy(hAllGM[rowOff], hh, work);
        AscendC::DataCopy(cAllGM[rowOff], cc, work);
        /* The SAME stripe the drain will hand back -- L1 has no write arbitration, so that identity is
         * the only thing keeping the two AIVs off each other's bytes (ch::RowStripe). */
        vh::FeedbackToL1<T>(a1, hh, aLay, L.hid, 0, stripe);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t t = 0; t < L.steps; ++t) {
        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();

        /* u64: plane offsets are element products
         * T*B*GATES*padH that exceed 2^32 elements on large-B/H shapes. */
        const uint64_t sOff = static_cast<uint64_t>(t) * L.mAll * GATES * L.hid
                            + static_cast<uint64_t>(gRow) * GATES * L.hid;   // igates / store, step t
        const uint64_t oOff = static_cast<uint64_t>(t + 1) * L.mAll * L.hid
                            + static_cast<uint64_t>(gRow) * L.hid;           // history slot t+1

        AscendC::LocalTensor<float> u0(AscendC::TPosition::VECOUT, L.cub[0], L.plane);
        AscendC::LocalTensor<float> u1(AscendC::TPosition::VECOUT, L.cub[1], L.plane);
        AscendC::LocalTensor<float> u2(AscendC::TPosition::VECOUT, L.cub[2], L.plane);
        AscendC::LocalTensor<float> u3(AscendC::TPosition::VECOUT, L.cub[3], L.plane);
        AscendC::DataCopy(gi, u0, work);
        AscendC::DataCopy(go, u3, work);
        if (gateOrder == 1) {
            // ICFO (V1): plane 1 = g(ci), plane 2 = f
            AscendC::DataCopy(gg, u1, work);
            AscendC::DataCopy(gf, u2, work);
            LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
            LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 1);
            LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 2);
            LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
        } else {
            // IFCO (V2): plane 1 = f, plane 2 = g(ci)
            AscendC::DataCopy(gf, u1, work);
            AscendC::DataCopy(gg, u2, work);
            LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
            LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 1);
            LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 2);
            LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Add(gi, gi, t1, work);
        AscendC::Add(gf, gf, t2, work);
        AscendC::Add(gg, gg, t3, work);
        AscendC::Add(go, go, t4, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        vh::LstmGatesFull(gi, gf, gg, go, cc, hh, co, wciUB, wcfUB, wcoUB,
                          forgetBias, cellClip, usePeephole, t1, t2, t3, msk, work,
                          stripe.count);
        AscendC::PipeBarrier<PIPE_ALL>();

        if constexpr (sizeof(T) == 2) {
            AscendC::Cast(tBufT, hh, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(hAllGM[oOff], tBufT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(cAllGM[oOff], cc, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            /* store is an ALWAYS-fp32 plane: write the float gates directly. */
            StoreGatePlane<float>(storeGM[sOff], gi, stripe.count, L.hid, 0);
            StoreGatePlane<float>(storeGM[sOff], gf, stripe.count, L.hid, 1);
            StoreGatePlane<float>(storeGM[sOff], gg, stripe.count, L.hid, 2);
            StoreGatePlane<float>(storeGM[sOff], go, stripe.count, L.hid, 3);
        } else {
            AscendC::DataCopy(hAllGM[oOff], hh, work);
            AscendC::DataCopy(cAllGM[oOff], cc, work);
            StoreGatePlane(storeGM[sOff], gi, stripe.count, L.hid, 0);
            StoreGatePlane(storeGM[sOff], gf, stripe.count, L.hid, 1);
            StoreGatePlane(storeGM[sOff], gg, stripe.count, L.hid, 2);
            StoreGatePlane(storeGM[sOff], go, stripe.count, L.hid, 3);
        }
        /* ⚠ OPT-IN, and the branch is the point. `co` is TF BlockLSTM's seventh output and this
         * extension's own LSTM does not want it -- paying an unconditional [rows,H] store per step
         * for a plane one caller uses is the sort of cost that should be asked for. The scalar
         * branch is free next to the store it guards. GM store is REAL-length (byte-granular). */
        /* co: rows hid-strided (padded) -> GM rows hidReal-strided. RowsAligned fast path
         * is one per-row copy (aligned base + byte length); odd rows go through the 32B
         * SEGMENT scatter (odda::ScatterPlaneOdd), which is legal for any H. fp16 stages
         * the T plane in tBufT first. */
        /* co lands in the GLOBAL aligned WS plane [T, B, padH]; the odd-shape output
         * scatter (ScatterPlanes, after the grid barrier) reads it from there. The
         * aligned fast path could write GM directly, but a single code path through WS
         * keeps the store ordering simple: everything the scatter needs is in WS. */
        if (wantCo != 0) {
            if constexpr (sizeof(T) == 2) {
                AscendC::Cast(tBufT, co, AscendC::RoundMode::CAST_RINT, work);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(coAllGM[((t + 1) * L.mAll + gRow) * L.hid], tBufT, work);
            } else {
                AscendC::DataCopy(coAllGM[((t + 1) * L.mAll + gRow) * L.hid], co, work);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* h_t for the NEXT round's cube.
         * harmless. ⚠ THE BARRIER IS LOAD-BEARING: the L1 write rides MTE3 while the
         */
        if constexpr (sizeof(T) == 2) {
            AscendC::Cast(tBufT, hh, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            vh::FeedbackToL1<T>(a1, tBufT, aLay, L.hid, 0, stripe);
            /* ⚠ same MTE3->V fence as the slot-0 site: tBufT is rewritten next. */
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(t1, tBufT, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            /* PARADIGM RULE 5: producer cleans the GM carry planes it wrote this
             * round BEFORE the next round's VecSignalCube (the flag does no flush). */
            CleanWsLines<T>(hAllGM, oOff, work);
            CleanWsLines<float>(cAllGM, oOff, work);
            AscendC::Sub(t1, hh, t1, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(tBufT, t1, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            vh::FeedbackToL1<T>(a1, tBufT, aLay, L.hid, L.hid / DtypeTraits<T>::C0F, stripe);
        } else {
            vh::FeedbackToL1<T>(a1, hh, aLay, L.hid, 0, stripe);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

/* v1.1 CHUNK + SLAB recurrence ------------------------------------------------------. */
template <typename T>
__aicore__ inline void CubeLoopSlab(AscendC::GlobalTensor<T> wtGM,
                                    AscendC::GlobalTensor<T> hAllGM, const SlabLayout& L,
                                    uint32_t steps, uint32_t mBlk, uint32_t blockBase)
{
    /* v1.2 A-SOURCE IS GM, NOT L1 FEEDBACK (the grad kernel's proven pattern): the AIV. */
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.bElems);
    const uint32_t kBlocks = ch::CeilDiv(L.hid, L.kTile);
    const uint32_t nSlabs = ch::CeilDiv(L.hid, L.hSlab);
    const uint32_t cElems = ch::CeilAlign(L.m, ch::CUBE_BLOCK) *
                            ch::CeilAlign(L.hSlab, ch::CUBE_BLOCK);
    ch::Bump l0c;
    uint32_t cOff[GATES];
    for (uint32_t g = 0; g < GATES; ++g) {
        cOff[g] = l0c.TakeT<float>(cElems);
    }
    const uint32_t nChunks = ch::CeilDiv(mBlk, L.m);

    for (uint32_t ck = 0; ck < nChunks; ++ck) {
        /* the chunk's first GLOBAL row (blockBase = the cluster's first row -- the
         * A-side GM reads are chunk-relative and live HERE now that the cube reads
         * GM; the L1-feedback era kept this offset on the AIV side). */
        const uint32_t chunkBase = blockBase + ck * L.m;
        /* ⚠ TAIL-CHUNK CLAMP: mBlk need not be a multiple of the row chunk (the.
         * ⚠ TAIL-CHUNK CLAMP: mBlk need not be a multiple of the row chunk (the
         * ⚠ mWork BORROWS A ROW when the tail chunk is a single row: a 1-row
         */
        const uint32_t mChunk = (ck + 1 < nChunks) ? L.m : (mBlk - ck * L.m);
        const uint32_t mWork = (mChunk < 2) ? 2 : mChunk;
        /* Chunk-entry wait: consumes THIS chunk's seed signal (the AIVs store h_0/c_0
         * to their WS slots before raising it). Waits per chunk: this one plus
         * (steps*nSlabs - 1) round preambles = steps*nSlabs, matching the AIVs' seed +
         * (steps*nSlabs - 1) round-end signals. */
        sh::CubeWaitVec();
        for (uint32_t t = 0; t < steps; ++t) {
            for (uint32_t ns = 0; ns < nSlabs; ++ns) {
                /* Round preamble: the AIVs finished the previous round's epilogue AND.
                 * much as data-ready). ⚠ ROUND 0 HAS NO PREAMBLE WAIT: its WARs (the
                 */
                if (t != 0 || ns != 0) {
                    sh::CubeWaitVec();
                }
            const uint32_t n0 = ns * L.hSlab;
            const uint32_t n = (n0 + L.hSlab <= L.hid) ? L.hSlab : (L.hid - n0);
            for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                const uint32_t k0 = kb * L.kTile;
                const uint32_t k = (k0 + L.kTile <= L.hid) ? L.kTile : (L.hid - k0);
                /* A BLOCK from GM: h_{t-1} rows [chunkBase, +m), columns [k0, k0+k) --
                 * slot t of the [T+1, B, padH] hAll plane (slot 0 = h_0, slot t+1 =
                 * h_t written by the AIVs' round-t stores). */
                ch::CopyInNd2Nz<T>(a1,
                                   hAllGM[((size_t)t * L.mAll + chunkBase) * L.hid + k0],
                                   mWork, k, L.hid, mWork);
                /* B tile: w_hh rows [k0, k0+k) (the K/hidden axis -- ⚠ the base MUST.
                 * B tile: w_hh rows [k0, k0+k) (the K/hidden axis -- ⚠ the base MUST
                 */
                for (uint32_t g = 0; g < GATES; ++g) {
                    AscendC::LocalTensor<T> b1g(AscendC::TPosition::B1, L.bOffG[g], L.bElems);
                    /* parentRows = k, the ACTUAL block width -- NEVER kTile: SplitB's. */
                    ch::CopyInNd2Nz<T>(b1g,
                                          wtGM[(size_t)k0 * (GATES * L.hid) + g * L.hid +
                                               n0],
                                          k, n, GATES * L.hid, k);
                }
                sh::WaitMte2ToMte1();
                /* ⚠ SplitA MUST take mWork -- the SAME m the CopyIn used as dstM.
                 * ⚠ SplitA MUST take mWork -- the SAME m the CopyIn used as dstM
                 */
                ch::SplitA<T>(a2, a1, mWork, k);
                sh::WaitMte1ToM();
                for (uint32_t g = 0; g < GATES; ++g) {
                    AscendC::LocalTensor<T> b1g(AscendC::TPosition::B1, L.bOffG[g], L.bElems);
                    ch::SplitB<T>(b2, b1g, k, n);
                    sh::WaitMte1ToM();
                    #define SLAB_CG(g) AscendC::LocalTensor<float>(AscendC::TPosition::CO1, cOff[g], cElems)
                    if (kb == 0) {
                        ch::MmadPlain(SLAB_CG(g), a2, b2, mWork, n, k);
                    } else {
                        ch::MmadAccum(SLAB_CG(g), a2, b2, mWork, n, k);
                    }
                    #undef SLAB_CG
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            sh::WaitMToFix();
            /* ns==0/t==0 needs no extra wait: the round-start CubeWaitVec above already
             * covers the WAR on the shared drain planes (1 wait : 1 signal per round). */
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, cOff[g], cElems);
                AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, L.cub[g], L.slab);
                ch::DrainToF32(cUB, c, mWork, n, SPLIT);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            sh::CubeSignalVec();
            }
        }
    }
}

/* Slab vector half. */
template <typename T>
__aicore__ inline void VectorLoopSlab(const ch::RowStripe& stripe, uint32_t blockBase,
                                      AscendC::GlobalTensor<float> igGM,
                                      AscendC::GlobalTensor<T> coAllGM,
                                      AscendC::GlobalTensor<T> h0GM,
                                      AscendC::GlobalTensor<T> c0GM,
                                      AscendC::GlobalTensor<T> hAllGM,
                                      AscendC::GlobalTensor<float> cAllGM,
                                      AscendC::GlobalTensor<float> storeGM,
                                      AscendC::GlobalTensor<T> coGM, uint32_t wantCo,
                                      const SlabLayout& L, uint32_t mBlk,
                                      AscendC::GlobalTensor<T> wciGM,
                                      AscendC::GlobalTensor<T> wcfGM,
                                      AscendC::GlobalTensor<T> wcoGM,
                                      float forgetBias, float cellClip, uint32_t usePeephole,
                                      uint32_t gateOrder, uint32_t hidReal)
{
    AscendC::LocalTensor<float> gi(AscendC::TPosition::VECCALC, L.gi, L.slab);
    AscendC::LocalTensor<float> gf(AscendC::TPosition::VECCALC, L.gf, L.slab);
    AscendC::LocalTensor<float> gg(AscendC::TPosition::VECCALC, L.gg, L.slab);
    AscendC::LocalTensor<float> go(AscendC::TPosition::VECCALC, L.go, L.slab);
    /* v1.2: ONE cc plane + ONE hh plane, both [rowsMax, hSlab] -- the cell/hidden
     * carries cross through their own WS planes (cAll/hAll) per (t, ns) round, the
     * grad kernel's dc/dh pattern. The old full-width hh and the slab-major cc array
     * each scaled with rowsMax*H and capped the whole loop at H ~ 2K. */
    AscendC::LocalTensor<float> ccS(AscendC::TPosition::VECCALC, L.cc, L.slab);
    /* PARADIGM (recurrence §3.3): the c-carry NEVER leaves UB. [rowsMax, ccPitch]
     * fp32, loaded once at entry (the quiet seed window), gathered/scattered per
     * (t, ns) slab round -- replaces the v1.2 cAll WS round-trip whose reloads
     * lost dirty L2 lines mid-round (the 431/005 partial-slab family). */
    AscendC::LocalTensor<float> ccRes(AscendC::TPosition::VECCALC, L.ccRes,
                                      L.rowsMax * L.ccPitch);
    AscendC::LocalTensor<float> hh(AscendC::TPosition::VECCALC, L.hh, L.slab);
    AscendC::LocalTensor<float> co(AscendC::TPosition::VECCALC, L.co, L.slab);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, L.t1, L.slab);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, L.t2, L.slab);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, L.t3, L.slab);
    AscendC::LocalTensor<float> t4(AscendC::TPosition::VECCALC, L.t4, L.slab);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, L.msk, L.slab);
    AscendC::LocalTensor<T> tBufT(AscendC::TPosition::VECCALC, L.tBuf, L.slab + 16);
    AscendC::LocalTensor<float> wciUB(AscendC::TPosition::VECCALC, L.wci, L.hSlab);
    AscendC::LocalTensor<float> wcfUB(AscendC::TPosition::VECCALC, L.wcf, L.hSlab);
    AscendC::LocalTensor<float> wcoUB(AscendC::TPosition::VECCALC, L.wco, L.hSlab);

    const uint32_t nSlabs = L.nSlabs;
    const uint32_t nChunks = ch::CeilDiv(mBlk, L.m);

    for (uint32_t ck = 0; ck < nChunks; ++ck) {
    /* Every chunk is a full independent recurrence over its own rows: seeds, all t.
     * ⚠ TAIL-CHUNK STRIPE: mBlk need not divide the row chunk (the picker halves
     */
    const uint32_t chunkBase = blockBase + ck * L.m;
    const uint32_t mChunk = (ck + 1 < nChunks) ? L.m : (mBlk - ck * L.m);
    const ch::RowStripe stripe = ch::DrainStripe(mChunk, fwd::SPLIT,
                                                 AscendC::GetSubBlockIdx());
    if (stripe.count == 0) {
        sh::VecSignalCube();
        for (uint32_t t = 0; t < L.steps; ++t) {
            for (uint32_t ns = 0; ns < nSlabs; ++ns) {
                sh::VecWaitCube();
                if (t != L.steps - 1 || ns != nSlabs - 1) {
                    sh::VecSignalCube();
                }
            }
        }
        continue;
    }

    /* SEEDS (v1.2): h_0 / c_0 go STRAIGHT to their WS slot-0 column windows -- the
     * cube reads h_0 from GM now, and the c carry reloads per round, so nothing needs
     * a full-width or multi-slab UB image. Each slab's window: nr REAL columns from
     * the h_prev/cs_prev tensors, byte-granular on both ends (odd H), padded tail. */
    {
        /* ⚠ hTensEnd must span the WHOLE [B, H] tensors: the seed row bases below are.
         * ⚠ hTensEnd must span the WHOLE [B, H] tensors: the seed row bases below are
         */
        const uint64_t hTensEnd = static_cast<uint64_t>(L.mAll) * hidReal * sizeof(T);
        const uint32_t rowOff = (chunkBase + stripe.base) * L.hid;
        AscendC::Duplicate<float>(ccS, 0.0f, L.slab);
        AscendC::Duplicate<float>(hh, 0.0f, L.slab);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t ns = 0; ns < nSlabs; ++ns) {
            const uint32_t n0 = ns * L.hSlab;
            const uint32_t nr = (n0 + L.hSlab <= hidReal) ? L.hSlab : (hidReal - n0);
            /* ⚠ PADDED store width: the cube's feedback A-tile reads the FULL [0, padH).
             * ⚠ PADDED store width: the cube's feedback A-tile reads the FULL [0, padH)
             */
            const uint32_t n = (n0 + L.hSlab <= L.hid) ? L.hSlab : (L.hid - n0);
            if (nr <= 0) {
                break;
            }
            /* ⚠ ROW-BASE alignment criterion: the GM.
             * ⚠ ROW-BASE alignment criterion: the GM
             */
            const bool oddH = !odda::RowsAligned(hidReal, sizeof(T));
            AscendC::DataCopyExtParams pw;
            pw.blockCount = 1;
            pw.blockLen = nr * sizeof(T);
            pw.srcStride = 0;
            pw.dstStride = 0;
            for (uint32_t r = 0; r < stripe.count; ++r) {
                const uint32_t gRowReal = (chunkBase + stripe.base + r) * hidReal;
                /* h_0 slab -> hAll slot 0 (staged through cc/hh? no: fp16 stages
                 * through tBufT; fp32 lands straight in the fp32 planes, then ONE
                 * T-typed slice store per row). */
                if constexpr (sizeof(T) == 2) {
                    if (oddH) {
                        odda::ReadRowUnaligned<T>(h0GM, (gRowReal + n0) * sizeof(T), nr,
                                                  hTensEnd, tBufT,
                                                  t1.template ReinterpretCast<T>(),
                                                  t2.template ReinterpretCast<T>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(tBufT, h0GM[gRowReal + n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t e = nr; e < n; ++e) {
                        tBufT.SetValue(e, static_cast<T>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyExtParams ps;
                    ps.blockCount = 1;
                    ps.blockLen = n * sizeof(T);
                    ps.srcStride = 0;
                    ps.dstStride = 0;
                    AscendC::DataCopyPad(hAllGM[rowOff + r * L.hid + n0], tBufT, ps);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (oddH) {
                        odda::ReadRowUnaligned<T>(c0GM, (gRowReal + n0) * sizeof(T), nr,
                                                  hTensEnd, tBufT,
                                                  t1.template ReinterpretCast<T>(),
                                                  t2.template ReinterpretCast<T>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(tBufT, c0GM[gRowReal + n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t e = nr; e < n; ++e) {
                        tBufT.SetValue(e, static_cast<T>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(ccS, tBufT, AscendC::RoundMode::CAST_NONE, n);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyExtParams psC;
                    psC.blockCount = 1;
                    psC.blockLen = n * 4;
                    psC.srcStride = 0;
                    psC.dstStride = 0;
                    AscendC::DataCopyPad(cAllGM[rowOff + r * L.hid + n0], ccS, psC);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    if (oddH) {
                        odda::ReadRowUnaligned<T>(h0GM, (gRowReal + n0) * sizeof(T), nr,
                                                  hTensEnd, hh,
                                                  t1.template ReinterpretCast<T>(),
                                                  t2.template ReinterpretCast<T>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(hh, h0GM[gRowReal + n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    /* fp32: hh/ccS were zeroed at chunk entry, but EARLIER slabs' row
                     * staging re-dirtied [nr, n) -- re-zero the tail per row so the
                     * padded store ships finite zeros, not stale slab data. */
                    for (uint32_t e = nr; e < n; ++e) {
                        hh.SetValue(e, static_cast<T>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyExtParams ps;
                    ps.blockCount = 1;
                    ps.blockLen = n * sizeof(T);
                    ps.srcStride = 0;
                    ps.dstStride = 0;
                    AscendC::DataCopyPad(hAllGM[rowOff + r * L.hid + n0], hh, ps);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (oddH) {
                        odda::ReadRowUnaligned<T>(c0GM, (gRowReal + n0) * sizeof(T), nr,
                                                  hTensEnd, ccS,
                                                  t1.template ReinterpretCast<T>(),
                                                  t2.template ReinterpretCast<T>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(ccS, c0GM[gRowReal + n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t e = nr; e < n; ++e) {
                        ccS.SetValue(e, static_cast<T>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyExtParams psC;
                    psC.blockCount = 1;
                    psC.blockLen = n * 4;
                    psC.srcStride = 0;
                    psC.dstStride = 0;
                    AscendC::DataCopyPad(cAllGM[rowOff + r * L.hid + n0], ccS, psC);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    /* PARADIGM carry load: the resident c-carry plane takes its initial value
     * ONCE per chunk, here -- the same quiet entry window and per-slab-window
     * read shape as the seed block above (both proven race-free at this point;
     * the IN-ROUND reload this replaces is where the L2 races lived). */
    {
        const uint64_t cTensEnd = static_cast<uint64_t>(L.mAll) * hidReal * sizeof(T);
        const bool oddH = !odda::RowsAligned(hidReal, sizeof(T));
        AscendC::DataCopyExtParams pw;
        pw.blockCount = 1;
        pw.blockLen = 0;
        pw.srcStride = 0;
        pw.dstStride = 0;
        for (uint32_t ns = 0; ns < nSlabs; ++ns) {
            const uint32_t n0 = ns * L.hSlab;
            const uint32_t nr = (n0 + L.hSlab <= hidReal) ? L.hSlab : (hidReal - n0);
            const uint32_t n = (n0 + L.hSlab <= L.hid) ? L.hSlab : (L.hid - n0);
            if (nr == 0) {
                break;
            }
            pw.blockLen = nr * sizeof(T);
            for (uint32_t r = 0; r < stripe.count; ++r) {
                const uint32_t gRowReal = (chunkBase + stripe.base + r) * hidReal;
                if constexpr (sizeof(T) == 4) {
                    /* fp32: read straight into the resident plane -- the resident
                     * loop's proven shape (no staging, no fp32->fp32 Cast). */
                    if (oddH) {
                        odda::ReadRowUnaligned<T>(
                            c0GM, (static_cast<uint64_t>(gRowReal) + n0) * sizeof(T), nr,
                            cTensEnd, ccRes[r * L.ccPitch + n0],
                            t1.template ReinterpretCast<T>(),
                            t2.template ReinterpretCast<T>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(ccRes[r * L.ccPitch + n0], c0GM[gRowReal + n0],
                                             pw, AscendC::DataCopyPadExtParams<T>(
                                                      true, 0, 0, static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t e = nr; e < n; ++e) {
                        ccRes.SetValue(r * L.ccPitch + n0 + e, 0.0f);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    /* fp16: stage through tBufT, widen into the FULL ccS plane (the
                     * seed's proven Cast shape -- fp32->fp32/into-view Cast measured
                     * silently dead), then scalar-copy into the resident plane. */
                    if (oddH) {
                        odda::ReadRowUnaligned<T>(
                            c0GM, (static_cast<uint64_t>(gRowReal) + n0) * sizeof(T), nr,
                            cTensEnd, tBufT,
                            t1.template ReinterpretCast<T>(),
                            t2.template ReinterpretCast<T>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(tBufT, c0GM[gRowReal + n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(
                                                 true, 0, 0, static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t e = nr; e < n; ++e) {
                        tBufT.SetValue(e, static_cast<T>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(ccS, tBufT, AscendC::RoundMode::CAST_NONE, n);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t e = 0; e < n; ++e) {
                        ccRes.SetValue(r * L.ccPitch + n0 + e, ccS.GetValue(e));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
        /* pad columns [hidReal, hid) beyond the last slab window: never read by a
         * gather (all windows stop at hid), so no init needed -- ccPitch's own tail
         * likewise stays dead. */
    }

    /* ⚠ SIGNAL ACCOUNTING under row chunks (unchanged): per chunk the cube waits.
     * ⚠ SIGNAL ACCOUNTING under row chunks (unchanged): per chunk the cube waits
     */
    sh::VecSignalCube();

    for (uint32_t t = 0; t < L.steps; ++t) {
        /* ⚠ GLOBAL row addressing: igates/hAll/cAll/store are [T, B=mAll, ...] planes,
         * so the timestep stride is mAll (the FULL batch), never L.m (the chunk width).
         * Using L.m here read/wrote 64x-wrong rows at B=8192 (chunk=128) -- the
         * out-of-bounds GM traffic is what hung the kernel for 20+ minutes. */
        const uint64_t sOff = (static_cast<uint64_t>(t) * L.mAll + chunkBase + stripe.base) * GATES * L.hid;
        const uint64_t oOff = (static_cast<uint64_t>(t + 1) * L.mAll + chunkBase + stripe.base) * L.hid;
        for (uint32_t ns = 0; ns < nSlabs; ++ns) {
            sh::VecWaitCube();
            /* ⚠⚠ CROSS-CORE FIX LANDING: the cube's C2V flag rides the FIX
             * pipe's ISSUE point (ffts_cross_core_sync) -- the drain data's
             * physical landing in THIS core's VECOUT lags it. The single
             * barrier was not enough: the LAST drain plane (o-gate, u3)
             * measured as a LIVE race (different values across identical
             * runs). Drain repeatedly to let the in-flight cross-core writes
             * land before the u-plane reads. */
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint32_t n0 = ns * L.hSlab;
            const uint32_t n = (n0 + L.hSlab <= L.hid) ? L.hSlab : (L.hid - n0);
            const uint32_t work = stripe.count * n;

            /* PARADIGM carry gather: this slab's c_{t-1} window comes from the
             * RESIDENT UB plane (loaded once per chunk above) -- the carry never
             * touches GM. Scalar view ops only: vector Cast/DataCopy into an
             * offset view measured silently dead, while scalar view ops are the
             * resident loop's proven shape. This REPLACES the v1.2 cAll WS
             * reload, whose in-round reads lost dirty L2 lines nondeterministically
             * (the 431/005 partial-slab family: implied c_prev read back as
             * garbage mid-round). */
            {
                for (uint32_t r = 0; r < stripe.count; ++r) {
                    for (uint32_t e = 0; e < n; ++e) {
                        ccS.SetValue(r * n + e,
                                     ccRes.GetValue(r * L.ccPitch + n0 + e));
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            AscendC::LocalTensor<float> u0(AscendC::TPosition::VECOUT, L.cub[0], L.slab);
            AscendC::LocalTensor<float> u1(AscendC::TPosition::VECOUT, L.cub[1], L.slab);
            AscendC::LocalTensor<float> u2(AscendC::TPosition::VECOUT, L.cub[2], L.slab);
            AscendC::LocalTensor<float> u3(AscendC::TPosition::VECOUT, L.cub[3], L.slab);
            AscendC::DataCopy(gi, u0, work);
            AscendC::DataCopy(go, u3, work);
            if (gateOrder == 1) {
                AscendC::DataCopy(gg, u1, work);
                AscendC::DataCopy(gf, u2, work);
            } else {
                AscendC::DataCopy(gf, u1, work);
                AscendC::DataCopy(gg, u2, work);
            }


            /* x-side igates for THIS slab: the [n0, n0+n) columns of each gate row, laid. */
            {
                AscendC::LocalTensor<float> xg[4];
                if (gateOrder == 1) {
                    xg[0] = t1; xg[1] = t3; xg[2] = t2; xg[3] = t4;   // ICFO: plane1=g, plane2=f
                } else {
                    xg[0] = t1; xg[1] = t2; xg[2] = t3; xg[3] = t4;   // IFCO: plane1=f, plane2=g
                }
                for (uint32_t g = 0; g < GATES; ++g) {
                    AscendC::DataCopyParams px;
                    px.blockCount = (uint16_t)stripe.count;
                    px.blockLen = (uint16_t)(n * 4 / AscendC::ONE_BLK_SIZE);
                    px.srcStride = (uint16_t)((GATES * L.hid - n) * 4 / AscendC::ONE_BLK_SIZE);
                    px.dstStride = 0;
                    AscendC::DataCopy(xg[g], igGM[(size_t)sOff + g * L.hid + n0], px);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }

            if (ns != nSlabs - 1) {
                /* WAR release: the drain planes are read; the cube may refill them. */
                sh::VecSignalCube();
            }

            /* gate epilogue on the slab columns (peephole weights staged per round). */
            if (usePeephole) {
                AscendC::Duplicate<float>(wciUB, 0.0f, L.hSlab);
                AscendC::Duplicate<float>(wcfUB, 0.0f, L.hSlab);
                AscendC::Duplicate<float>(wcoUB, 0.0f, L.hSlab);
                AscendC::PipeBarrier<PIPE_ALL>();
                const uint32_t nr = (n0 + L.hSlab <= hidReal) ? L.hSlab : (hidReal - n0);
                if (nr > 0) {
                    AscendC::DataCopyExtParams pw;
                    pw.blockCount = 1;
                    pw.blockLen = nr * sizeof(T);
                    pw.srcStride = 0;
                    pw.dstStride = 0;
                    if constexpr (sizeof(T) == 2) {
                        AscendC::DataCopyPad(tBufT, wciGM[n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(wciUB, tBufT, AscendC::RoundMode::CAST_NONE, nr);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopyPad(tBufT, wcfGM[n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(wcfUB, tBufT, AscendC::RoundMode::CAST_NONE, nr);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopyPad(tBufT, wcoGM[n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Cast(wcoUB, tBufT, AscendC::RoundMode::CAST_NONE, nr);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::DataCopyPad(wciUB, wciGM[n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::DataCopyPad(wcfUB, wcfGM[n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::DataCopyPad(wcoUB, wcoGM[n0], pw,
                                             AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                              static_cast<T>(0)));
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }

            /* assemble the four gate planes for this slab: u* (hidden side) + x side.
             * By gateOrder the x planes t1..t4 are already aligned with gi/gf/gg/go
             * (the xg[] mapping above), so a plain contiguous Add per gate is right. */
            AscendC::Add(gi, gi, t1, work);
            AscendC::Add(gf, gf, t2, work);
            AscendC::Add(gg, gg, t3, work);
            AscendC::Add(go, go, t4, work);
            AscendC::PipeBarrier<PIPE_ALL>();

            /* ⚠ hh-slot and co-slot MUST be distinct planes: LstmGatesFull writes.
             * ⚠ hh-slot and co-slot MUST be distinct planes: LstmGatesFull writes
             */
            vh::LstmGatesFull(gi, gf, gg, go, ccS, t4, co, wciUB, wcfUB, wcoUB,
                              forgetBias, cellClip, usePeephole, t1, t2, t3, msk, work,
                              stripe.count);
            AscendC::PipeBarrier<PIPE_ALL>();

            /* PARADIGM carry scatter-back: ccS just became c_t in place (the
             * gates' Add(cc, cc, t1)); write this slab's window back into the
             * resident plane so the NEXT round's gather reads it from UB. The
             * cAll GM write below stays -- it feeds the OUTPUT scatter only. */
            {
                for (uint32_t r = 0; r < stripe.count; ++r) {
                    for (uint32_t e = 0; e < n; ++e) {
                        ccRes.SetValue(r * L.ccPitch + n0 + e,
                                       ccS.GetValue(r * n + e));
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            /* outputs: the h/c slabs go STRAIGHT to their WS column windows (slot. */
            {
                {
                    /* FULL slabs: the original strided copy (n == hSlab, so the. */
                    if (n == L.hSlab) {
                        AscendC::DataCopyParams pc;
                        pc.blockCount = (uint16_t)stripe.count;
                        pc.blockLen = (uint16_t)(n * sizeof(T) / AscendC::ONE_BLK_SIZE);
                        pc.srcStride = 0;
                        pc.dstStride = (uint16_t)((L.hid - n) * sizeof(T) /
                                                  AscendC::ONE_BLK_SIZE);
                        /* DEFENSIVE DRAIN before the round's first state MTE3:
                         * the state planes' first write block measurably raced the
                         * preceding c-carry MTE2 reload / gate-math vector traffic
                         * (slot-1 row-0 corruption that shifted with every build).
                         * One PIPE_ALL here fully orders MTE2/V -> MTE3. */
                        AscendC::PipeBarrier<PIPE_ALL>();
                        if constexpr (sizeof(T) == 2) {
                            AscendC::Cast(tBufT, t4, AscendC::RoundMode::CAST_RINT, work);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(hAllGM[oOff + n0], tBufT, pc);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        } else {
                            AscendC::DataCopy(hAllGM[oOff + n0], t4, pc);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }

                        AscendC::DataCopyParams pcC;
                        pcC.blockCount = (uint16_t)stripe.count;
                        pcC.blockLen = (uint16_t)(n * 4 / AscendC::ONE_BLK_SIZE);
                        pcC.srcStride = 0;
                        pcC.dstStride = (uint16_t)((L.hid - n) * 4 /
                                                   AscendC::ONE_BLK_SIZE);
                        AscendC::DataCopy(cAllGM[oOff + n0], ccS, pcC);
                        AscendC::PipeBarrier<PIPE_ALL>();

                    } else {
                        if constexpr (sizeof(T) == 2) {
                            AscendC::Cast(tBufT, t4, AscendC::RoundMode::CAST_RINT, work);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                        AscendC::DataCopyExtParams ps;
                        ps.blockCount = 1;
                        ps.blockLen = n * sizeof(T);
                        ps.srcStride = 0;
                        ps.dstStride = 0;
                        for (uint32_t r = 0; r < stripe.count; ++r) {
                            if constexpr (sizeof(T) == 2) {
                                AscendC::DataCopyPad(hAllGM[oOff + n0 + r * L.hid],
                                                     tBufT[r * n], ps);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            } else {
                                AscendC::DataCopyPad(hAllGM[oOff + n0 + r * L.hid],
                                                     t4[r * n], ps);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
                        }
                        AscendC::DataCopyExtParams psC;
                        psC.blockCount = 1;
                        psC.blockLen = n * 4;
                        psC.srcStride = 0;
                        psC.dstStride = 0;
                        for (uint32_t r = 0; r < stripe.count; ++r) {
                            AscendC::DataCopyPad(cAllGM[oOff + n0 + r * L.hid],
                                                 ccS[r * n], psC);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
                /* store slab: column-slice writes into the [rows, GATES*hid] store
                 * planes -- gate g's [n0, n0+n) columns, per row. fp16 stages the slab
                 * through tBufT (Cast cannot cross element sizes in place). */
                {
                    /* ⚠ NO LocalTensor ARRAY: a device-side local array of tensor
                     * handles materializes through local memory and measured
                     * misbehaving for the even-indexed loads (f/o gate blocks
                     * silently unwritten). Explicit selection instead. */
#define BLSTM_SG(g) ((g) == 0 ? gi : ((g) == 1 ? gf : ((g) == 2 ? gg : go)))
                    /* store is an ALWAYS-fp32 plane (paradigm 10.2): write the
                     * float gates directly, no dtype Cast at all. */
                    for (uint32_t g = 0; g < GATES; ++g) {
                        const AscendC::LocalTensor<float> sgCur = BLSTM_SG(g);
                        for (uint32_t r = 0; r < stripe.count; ++r) {
                            AscendC::DataCopyExtParams ps;
                            ps.blockCount = 1;
                            ps.blockLen = n * 4;
                            ps.srcStride = 0;
                            ps.dstStride = 0;
                            AscendC::DataCopyPad(
                                storeGM[(size_t)sOff + r * GATES * L.hid + g * L.hid + n0],
                                sgCur[r * n], ps);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            /* MTE2 LANDING FENCE + immediate clean: a same-address
                             * MTE2 read orders against the MTE3 write in L2, so
                             * the write is certainly resident when the clean
                             * runs; the clean then makes the line GM-resident
                             * and immune to the eviction-drops that kill young
                             * dirty store lines within one round (431 row-zero
                             * measured surviving NO clean placement). */
                            AscendC::DataCopyExtParams pf;
                            pf.blockCount = 1;
                            pf.blockLen = 32;
                            pf.srcStride = 0;
                            pf.dstStride = 0;
                            AscendC::DataCopyPad(
                                t1, storeGM[(size_t)sOff + r * GATES * L.hid +
                                            g * L.hid + n0],
                                pf, AscendC::DataCopyPadExtParams<float>());
                            AscendC::PipeBarrier<PIPE_ALL>();
                            CleanWsLines<float>(
                                storeGM,
                                static_cast<uint64_t>(sOff) + r * GATES * L.hid +
                                    g * L.hid + n0, n);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (wantCo != 0) {
                /* co: same full/partial split as the hAll/cAll store above -- full
                 * slabs keep the strided copy, the odd-H tail slab goes per-row
                 * (packed source + blockLen==1 strided copy is both wrong-data and
                 * an MTE hang, see the hAll/cAll note). */
                if (n == L.hSlab) {
                    AscendC::DataCopyParams po2;
                    po2.blockCount = (uint16_t)stripe.count;
                    po2.blockLen = (uint16_t)(n * sizeof(T) / AscendC::ONE_BLK_SIZE);
                    po2.srcStride = 0;
                    po2.dstStride = (uint16_t)((L.hid - n) * sizeof(T) /
                                               AscendC::ONE_BLK_SIZE);
                    if constexpr (sizeof(T) == 2) {
                        AscendC::Cast(tBufT, co, AscendC::RoundMode::CAST_RINT, L.slab);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(coAllGM[oOff + ns * L.hSlab], tBufT, po2);
                    } else {
                        AscendC::DataCopy(coAllGM[oOff + ns * L.hSlab], co, po2);
                    }
                } else {
                    if constexpr (sizeof(T) == 2) {
                        AscendC::Cast(tBufT, co, AscendC::RoundMode::CAST_RINT, work);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    AscendC::DataCopyExtParams ps2;
                    ps2.blockCount = 1;
                    ps2.blockLen = n * sizeof(T);
                    ps2.srcStride = 0;
                    ps2.dstStride = 0;
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        if constexpr (sizeof(T) == 2) {
                            AscendC::DataCopyPad(
                                coAllGM[oOff + ns * L.hSlab + r * L.hid], tBufT[r * n], ps2);
                        } else {
                            AscendC::DataCopyPad(
                                coAllGM[oOff + ns * L.hSlab + r * L.hid], co[r * n], ps2);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (ns == nSlabs - 1) {
                /* LAST slab of the timestep: h_t is fully stored in hAll (every slab
                 * wrote its column window above). PARADIGM RULE 5: the flag itself
                 * does no flushing -- the PRODUCER (this AIV) must clean the GM
                 * buffer it wrote BEFORE signalling, or the cube's next-round A-tile
                 * reads see stale L2. Flush this round's hAll/cAll rows now. */
                for (uint32_t r = 0; r < stripe.count; ++r) {
                    CleanWsLines<T>(hAllGM,
                                    oOff + static_cast<uint64_t>(r) * L.hid, L.hid);
                }
                for (uint32_t r = 0; r < stripe.count; ++r) {
                    CleanWsLines<float>(cAllGM,
                                        oOff + static_cast<uint64_t>(r) * L.hid,
                                        L.hid);
                }
                /* DELAYED store clean: round (t-1)'s rows, one FULL round after
                 * their writes. A barrier-then-dcci does NOT order the MTE3
                 * data landing (measured: write read-back 1.0 at the site, the
                 * same-round clean still left the line dirty -- the dcci had
                 * flushed the pre-write line and the write re-dirtied it). The
                 * re-dirtied line is then DROPPED by eviction under the next
                 * rounds' igates streaming -- the store and igates planes share
                 * the [T, mAll, GATES, hid] layout, so every round's xg loads
                 * set-conflict the earliest-written store lines (the i-gate
                 * block losses: 431 row-zero / 014 scattered preact leftovers).
                 * One round of delay makes the clean land on certainly-written
                 * data. The LAST round's rows stay dirty on purpose: they are
                 * the youngest lines (minimal eviction exposure) and the
                 * scatter-prep ENTIRE flush -- after the grid barrier has
                 * drained every queue -- owns them. */
                if (t > 0) {
                    const uint64_t sOffPrev =
                        (static_cast<uint64_t>(t - 1) * L.mAll + chunkBase +
                         stripe.base) *
                        GATES * L.hid;
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        CleanWsLines<float>(
                            storeGM,
                            sOffPrev + static_cast<uint64_t>(r) * GATES * L.hid,
                            GATES * L.hid);
                    }
                }
                if (t != L.steps - 1) {
                    sh::VecSignalCube();
                }
            }
        }
    }
    /* LAST round's store rows: fence the landing with a scalar read-back (a
     * scalar read sees the MTE3 write within one barrier -- measured [SW]),
     * then clean. Riding dirty into the scatter window measured a t=T-1
     * line loss (026). */
    {
        const uint64_t sOffLast =
            (static_cast<uint64_t>(L.steps - 1) * L.mAll + chunkBase + stripe.base) *
            GATES * L.hid;
        (void)storeGM.GetValue(sOffLast);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 0; r < stripe.count; ++r) {
            CleanWsLines<float>(storeGM,
                                sOffLast + static_cast<uint64_t>(r) * GATES * L.hid,
                                GATES * L.hid);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    }   // ck (row chunks)
}

}   // namespace fwd

/* ------------------------------------------------------------------------------------------- */

/* ⚠ THE STANDALONE ENTRY IS OPTIONAL, AND THAT IS NOT TIDINESS.
 * ⚠ THE STANDALONE ENTRY IS OPTIONAL, AND THAT IS NOT TIDINESS. This header is included both by
 */
/* proj_impl.h -- phase A of BlockLstmV2: the input projection, written by hand.
 * ⚠⚠ PARTITIONED ON BATCH ROWS, LIKE THE RECURRENCE, AND FOR THE SAME REASON. Each cluster
 * ⚠ THE A TILE IS ORDERED (r, t), NOT (t, r): row index = r*tChunk + t. That makes each row's
 */


namespace proj {

/* proj::Layout moved to block_lstm_tiling.h (shared host/kernel truth;
 * TilingFunc precomputes it into TilingData::projL). */

/* Cube half. `xGM`/`wGM` here are the PADDED workspace copies laid out [T, B, padI] and
 * [padI+padH, 4*padH] (see PadInputsToWs in block_lstm.cpp): every extent is a multiple of
 * C0F, so the original Nd2Nz loads apply untouched. iReal/hReal are only needed by the
 * pad pass itself, not here. */
template <typename T>
__aicore__ inline void CubeProject(AscendC::GlobalTensor<T> xGM,
                                   AscendC::GlobalTensor<T> wGM,
                                   AscendC::GlobalTensor<T> bGM, uint32_t blockBase,
                                   const Layout& L)
{
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.a1Elems);
    AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.bOff, L.bElems);
        AscendC::LocalTensor<T> bl1(AscendC::TPosition::B1, L.biasL1Off, BtElems(L.hid));
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.a1Elems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.cElems);
        AscendC::LocalTensor<float> bt(AscendC::TPosition::C2, L.btOff, BtElems(L.hid));
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    const uint32_t nChunk = CeilDiv(L.steps, L.tChunk);
    const uint32_t kBlocks = L.inSize / L.kChunk;
    const uint32_t gw = fwd::GATES * L.hid;            // row stride of w, in elements
    /* Ragged batch: the last cluster owns fewer than L.mBlk rows. */
    const uint32_t blockRows = (blockBase + L.mBlk <= L.batch) ? L.mBlk : (L.batch - blockBase);

    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;   /* parent extent: the MMAD/drain run at the PARENT M (proven geometry); a shrunken m corrupts the tail cluster's drain ( */

        /* A tile: one CopyInNd2Nz per batch row, laying that row's `tc` timesteps contiguously at
         * NZ row offset r*tChunk. Consecutive timesteps of one row are B*I apart in x. */
        for (uint32_t r = 0; r < blockRows; ++r) {   /* real rows only: phantom A rows stay stale, their C rows are never scattered */
            /* ⚠ THE OFFSET IS IN ELEMENTS, AND ONE NZ ROW IS c0 OF THEM.
             * ⚠ THE OFFSET IS IN ELEMENTS, AND ONE NZ ROW IS c0 OF THEM. Inside a C0 block, row i
             */
            ch::CopyInNd2Nz<T>(a1[r * L.tChunk * (ch::C0_BYTES / sizeof(T))],
                                   xGM[(t0 * L.batch + blockBase + r) * L.inSize],
                                   tc, L.inSize, L.batch * L.inSize, L.m);
        }
        sh::WaitMte2ToMte1();

        for (uint32_t g = 0; g < fwd::GATES; ++g) {
            ch::CopyInFlat<T>(bl1, bGM[g * L.hid], BtElems(L.hid));
            sh::WaitMte2ToMte1();
            ch::LoadBiasToBT(bt, bl1, L.hid);

            for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                /* w rows [kb*kChunk, +kChunk), columns [g*H, +H). Row range of a [I+H, 4H]
                 * matrix -- contiguous rows, stride 4H. */
                ch::CopyInNd2Nz<T>(b1, wGM[(kb * L.kChunk) * gw + g * L.hid], L.kChunk, L.hid,
                                       gw, L.kChunk);
                sh::WaitMte2ToMte1();
                /* ⚠ L.m, not mNow: SplitA derives its srcStride from the `m` it is given, and
                 * that stride belongs to the PARENT L1 tile, which is always allocated for L.m
                 * rows. Handing it a smaller m makes it stride by the wrong amount and read the
                 * wrong rows -- silently. Mmad below is the one that gets the real extent. */
                ch::SplitA<T>(a2, a1[CeilAlign(L.m, CUBE_BLOCK) * kb * L.kChunk], L.m,
                                  L.kChunk);
                ch::SplitB<T>(b2, b1, L.kChunk, L.hid);
                sh::WaitMte1ToM();
                if (kb == 0) {
                    ch::MmadBias(c, a2, b2, bt, mNow, L.hid, L.kChunk);   // bias seeds L0C
                } else {
                    ch::MmadAccum(c, a2, b2, mNow, L.hid, L.kChunk);
                }
                /* The next k block reuses L0A/L0B, so its MTE1 loads must not overtake this
                 * Mmad's reads. Without this the last block silently wins parts of the earlier. */
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            sh::WaitMToFix();
            /* ⚠ Not before the FIRST drain of all: nothing has been handed to the AIVs yet, so
             * there is no round to wait for. Every later drain must wait, or it overwrites a UB
             * tile the AIVs are still reading -- the V2C round is a WAR barrier as much as a
             * data-ready signal. */
            if (!(ci == 0 && g == 0)) {
                sh::CubeWaitVec();
            }
            ch::DrainToF32Ragged(cub, c, mNow, L.hid, fwd::SPLIT);
            sh::CubeSignalVec();
        }
    }
}

/* Vector half: take each drained gate plane and scatter it into `igates[t, row, g*H : (g+1)*H]`.
 * Not a template: nothing in it depends on the operand dtype (igates are fp32 for both). */
__aicore__ inline void VectorProject(AscendC::GlobalTensor<float> igGM, uint32_t blockBase,
                                     const Layout& L)
{
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff, L.plane);

    const uint32_t nChunk = CeilDiv(L.steps, L.tChunk);
    const uint32_t gw = fwd::GATES * L.hid;
    const uint32_t blockRows = (blockBase + L.mBlk <= L.batch) ? L.mBlk : (L.batch - blockBase);

    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;   /* parent stripe matches the parent drain (see CubeProject) */
        const ch::RowStripe stripe = ch::DrainStripe(mNow, fwd::SPLIT, AscendC::GetSubBlockIdx());

        for (uint32_t g = 0; g < fwd::GATES; ++g) {
            sh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            /* ⚠ A subcore owning no rows still rides EVERY round: the V2C flag is a barrier and
             * needs both subcores, or the cube waits forever. */
            for (uint32_t i = 0; i < stripe.count; ++i) {
                const uint32_t row = stripe.base + i;         // (r, t) flattened, r-major
                const uint32_t r = row / L.tChunk;
                const uint32_t t = row % L.tChunk;
                if (t >= tc || r >= blockRows) {
                    continue;                                 // L0C padding at odd m
                }
                AscendC::DataCopy(igGM[(static_cast<uint64_t>(t0 + t) * L.batch + blockBase + r) * gw + g * L.hid],
                                  cub[i * L.hid], L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            if (!(ci == nChunk - 1 && g == fwd::GATES - 1)) {
                sh::VecSignalCube();
            }
        }
    }
    /* ⚠ Flush on the PRODUCER, for the buffer this core wrote. Phase B's row split is not this
     * phase's M split, so an AIV can read igates rows a DIFFERENT core produced. Doing this on the
     * consumer instead has been measured, repeatedly, to be worse than doing nothing.
     * ⚠⚠ SCOPED per cache line over THIS core's written rows: the ENTIRE_DATA_CACHE form
     * ignores its tensor argument and invalidates the WHOLE (cluster-shared) cache,
     * collaterally dropping the partner subcore's in-flight dirty lines -- measured as
     * the state-plane first-block loss (slot-1 row-0 scattered corruption). */
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t ci2 = 0; ci2 < nChunk; ++ci2) {
        const uint32_t t02 = ci2 * L.tChunk;
        const uint32_t tc2 = (t02 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t02);
        const uint32_t mNow2 = tc2 * L.mBlk;
        const ch::RowStripe st2 =
            ch::DrainStripe(mNow2, fwd::SPLIT, AscendC::GetSubBlockIdx());
        for (uint32_t i = 0; i < st2.count; ++i) {
            const uint32_t row = st2.base + i;
            const uint32_t r = row / L.tChunk;
            const uint32_t t = row % L.tChunk;
            if (t >= tc2 || r >= blockRows) {
                continue;
            }
            const uint64_t rowBase =
                (static_cast<uint64_t>(t02 + t) * L.batch + blockBase + r) * gw;
            for (uint64_t off = 0; off < static_cast<uint64_t>(gw) * 4; off += 32) {
                AscendC::DataCacheCleanAndInvalid<
                    float, AscendC::CacheLine::SINGLE_CACHE_LINE>(igGM[rowBase + off / 4]);
            }
        }
    }
}

/* The phase A -> phase B boundary. One full round, used purely as an AIV <-> AIV barrier: the two
 * subcores of a cluster have no direct handshake, so they synchronise THROUGH the cube. Needed
 * because phase A splits M by (r, t) while phase B splits by r, and at mBlk == 1 those differ. */
__aicore__ inline void CubeBoundary()
{
    sh::CubeWaitVec();
    sh::CubeSignalVec();
}

__aicore__ inline void VectorBoundary()
{
    sh::VecSignalCube();
    sh::VecWaitCube();
    AscendC::PipeBarrier<PIPE_ALL>();
}

/* v1.1 WAVE Phase A ---------------------------------------------------------------. */

template <typename T>
__aicore__ inline void CubeProjectWaves(AscendC::GlobalTensor<T> xGM,
                                        AscendC::GlobalTensor<T> wGM,
                                        AscendC::GlobalTensor<T> bGM,
                                        uint32_t blockBase, uint32_t batch, uint32_t steps,
                                        uint32_t mBlk, const WaveLayout& L)
{
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.b1Off, L.bElems);
    AscendC::LocalTensor<T> bl1(AscendC::TPosition::B1, L.biasOff,
                                ch::BtElems(L.nTile));
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c0_(AscendC::TPosition::CO1, 0, L.cElems);
    AscendC::LocalTensor<float> c1_(AscendC::TPosition::CO1, L.cElems, L.cElems);
    AscendC::LocalTensor<float> c2_(AscendC::TPosition::CO1, 2 * L.cElems, L.cElems);
    AscendC::LocalTensor<float> c3_(AscendC::TPosition::CO1, 3 * L.cElems, L.cElems);
    /* ONE bias-table slot, reloaded per gate at kb==0 (lazy): the wave loop runs the. */
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff[0],
                                    ch::DrainRowsMax(L.mWave, fwd::SPLIT) * L.nTile);

    const uint32_t gw = fwd::GATES * L.hid;            // w row stride (padded layout)
    const uint32_t kBlocks = ch::CeilDiv(L.inSize, L.kTile);
    const uint32_t nSlabs = ch::CeilDiv(L.hid, L.nTile);
    bool firstDrain = true;

    /* Cold-start hygiene, take 2: the cross-core flags survive a launch boundary. */
    sh::CubeWaitVec();   // released by VectorProjectWaves' preamble signal

    for (uint32_t t = 0; t < steps; ++t) {
        for (uint32_t r0 = 0; r0 < mBlk; r0 += L.mWave) {
            /* The cluster's own stripe only: [blockBase, blockBase + mBlk). The old
             * `r0 < batch` walk redid the whole tail on every early cluster (32x
             * redundant Mmads + duplicate igGM writes at blockDim=32). */
            const uint32_t mNow = (L.mWave < mBlk - r0) ? L.mWave : (mBlk - r0);
            const uint32_t gmRow0 = blockBase + r0;
            if (gmRow0 >= batch) {
                break;
            }
            const uint32_t mReal = (gmRow0 + mNow <= batch) ? mNow : (batch - gmRow0);
            if (mReal == 0) {
                break;
            }
            /* ⚠ TAIL m==1 GUARD: Mmad with mp.m == 1.
             * ⚠ TAIL m==1 GUARD: Mmad with mp.m == 1
             */
            const uint32_t m = (mReal == 1) ? 2 : mReal;
            for (uint32_t ns = 0; ns < nSlabs; ++ns) {
                const uint32_t n0 = ns * L.nTile;
                const uint32_t n = (n0 + L.nTile <= L.hid) ? L.nTile : (L.hid - n0);
                /* ⚠ v1.0 PROJECTION PROTOCOL: the gate loop is OUTER and each gate.
                 * ⚠ v1.0 PROJECTION PROTOCOL: the gate loop is OUTER and each gate
                 */
                for (uint32_t g = 0; g < fwd::GATES; ++g) {
                for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                    /* : conservative fence at every kb boundary -- the wave
                     * path corrupts data non-deterministically at padI >= 4096 and the
                     * suspect is an M/MTE1/MTE2 ordering hole around the A-block
                     * reload. Fence everything until the culprit is pinned. */
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const uint32_t k0 = kb * L.kTile;
                    /* K tail: read a c0-ALIGNED column count (kRd) so CopyInNd2Nz never. */
                    const uint32_t kRd = ch::CeilAlign(
                        (k0 + L.kTile <= L.inSize) ? L.kTile : (L.inSize - k0),
                        ch::C0_BYTES / sizeof(T));
                    const uint32_t k = (k0 + L.kTile <= L.inSize) ? L.kTile : (L.inSize - k0);
                    /* A block: [m, k] rows of x[t] -- contiguous GM rows, parent stride.
                     * ⚠ Two fences: WaitMToMte1 stops the previous kb's Mmad reading
                     */
                    sh::WaitMToMte1();
                    sh::WaitMte1ToMte2();
                    ch::CopyInNd2Nz<T>(a1, xGM[(size_t)(t * batch + gmRow0) * L.inSize + k0],
                                       m, k, L.inSize, m);   /* dstM = m: the A1 tile is
                                       written at the LIVE row count's pitch so SplitA(m)
                                       reads it back consistently; the L1 allocation stays
                                       sized for the full mWave tile, a compact [m, k]
                                       copy always fits. */
                    sh::WaitMte2ToMte1();
                    /* ⚠ SplitA keeps the SAME m the CopyInNd2Nz used as dstM (the live.
                     * ⚠ SplitA keeps the SAME m the CopyInNd2Nz used as dstM (the live
                     */
                    ch::SplitA<T>(a2, a1, m, k);
                    {   /* per-gate body (loop header folded into the outer g) */
                    /* B block: w rows [k0, k0+k), columns [g*hid + n0, +n).
                     * ⚠ parentRows = k, the ACTUAL width -- NEVER kTile: SplitB's
                     * ⚠ Two fences: WaitMToMte1 stops the previous gate's Mmad
                     */
                        sh::WaitMToMte1();
                        sh::WaitMte1ToMte2();
                        ch::CopyInNd2Nz<T>(b1, wGM[(size_t)k0 * gw + g * L.hid + n0],
                                           k, n, gw, k);
                        sh::WaitMte2ToMte1();
                        ch::SplitB<T>(b2, b1, k, n);
                        sh::WaitMte1ToM();
                        if (kb == 0) {
                            /* Per-gate bias: load gate g's row into gate g's OWN BT
                             * slot right before its seeding Mmad. The single shared
                             * slot bled hi-halves between gates (measured); the
                             * fences stay for the shared bl1 staging row. */
                            AscendC::LocalTensor<float> btg(
                                AscendC::TPosition::C2, L.btOffArr[g], ch::BtElems(n));
                            sh::WaitMToMte1();
                            sh::WaitMte1ToMte2();
                            ch::CopyInFlat<T>(bl1, bGM[g * L.hid + n0], ch::BtElems(n));
                            sh::WaitMte2ToMte1();
                            ch::LoadBiasToBT(btg, bl1, n);
                            sh::WaitMte1ToM();
                            ch::MmadBias(c0_, a2, b2, btg, m, n, k);
                        } else {
                            ch::MmadAccum(c0_, a2, b2, m, n, k);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
                /* drain gate g's finished accumulator (see the loop-order note). */
                sh::WaitMToFix();
                if (!firstDrain) {
                    sh::CubeWaitVec();
                }
                {
                    AscendC::LocalTensor<float> cubG(
                        AscendC::TPosition::VECOUT, L.cubOff[0],
                        ch::DrainRowsMax(L.mWave, fwd::SPLIT) * L.nTile);
                    ch::DrainToF32(cubG, c0_, m, n, fwd::SPLIT);
                    firstDrain = false;
                    sh::CubeSignalVec();
                }
                }
            }
        }
    }
}

/* Wave Phase A vector half: scatter each drained [m, nTile] gate block into
 * igates[t, row, g*hid + n0 : +n]. Same V2C/C2V discipline as the resident version. */
__aicore__ inline void VectorProjectWaves(AscendC::GlobalTensor<float> igGM,
                                          uint32_t blockBase, uint32_t batch, uint32_t steps,
                                          uint32_t mBlk, const WaveLayout& L)
{
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff[0],
                                    ch::DrainRowsMax(L.mWave, fwd::SPLIT) * L.nTile);
    const uint32_t gw = fwd::GATES * L.hid;
    const uint32_t nSlabs = ch::CeilDiv(L.hid, L.nTile);
    bool last = false;

    /* Preamble: the cube's cold-start CubeWaitVec consumes exactly this. Without it the
     * V2C ledger is short by one (the last round skips its signal) and BOTH cores
     * deadlock at the final wave round -- every tiledA launch timed out on this. */
    sh::VecSignalCube();

    for (uint32_t t = 0; t < steps; ++t) {
        for (uint32_t r0 = 0; r0 < mBlk; r0 += L.mWave) {
            const uint32_t gmRow0 = blockBase + r0;
            if (gmRow0 >= batch) {
                break;
            }
            const uint32_t mNow = (L.mWave < mBlk - r0) ? L.mWave : (mBlk - r0);
            const uint32_t m = (gmRow0 + mNow <= batch) ? mNow : (batch - gmRow0);
            if (m == 0) {
                break;
            }
            const ch::RowStripe stripe = ch::DrainStripe(m, fwd::SPLIT,
                                                         AscendC::GetSubBlockIdx());
            for (uint32_t ns = 0; ns < nSlabs; ++ns) {
                const uint32_t n0 = ns * L.nTile;
                const uint32_t n = (n0 + L.nTile <= L.hid) ? L.nTile : (L.hid - n0);
                /* v1.0 protocol, verbatim: one wait/scatter/signal round PER GATE,
                 * all reading the SINGLE drain plane (see the cube side). */
                for (uint32_t g = 0; g < fwd::GATES; ++g) {
                    sh::VecWaitCube();
                    AscendC::PipeBarrier<PIPE_ALL>();
                    /* A subcore owning no rows still rides EVERY round (V2C is a barrier). */
                    for (uint32_t i = 0; i < stripe.count; ++i) {
                        const uint32_t row = stripe.base + i;
                        if (row >= m) {
                            continue;
                        }
                        const uint32_t gr = gmRow0 + row;
                        AscendC::LocalTensor<float> cubG(
                            AscendC::TPosition::VECOUT, L.cubOff[0],
                            ch::DrainRowsMax(L.mWave, fwd::SPLIT) * L.nTile);
                        /* ⚠ src pitch is the drain's ACTUAL row pitch `n`, never the.
                         * ⚠ src pitch is the drain's ACTUAL row pitch `n`, never the
                         */
                        AscendC::DataCopy(
                            igGM[((size_t)t * batch + gr) * gw + g * L.hid + n0],
                            cubG[i * n], n);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    last = (t == steps - 1) && (r0 + L.mWave >= mBlk) &&
                           (ns == nSlabs - 1) && (g == fwd::GATES - 1);
                    if (!last) {
                        sh::VecSignalCube();
                    }
                }
            }
        }
    }
    /* Scoped per-line producer flush (see VectorProject: the ENTIRE_DATA_CACHE form
     * drops the partner subcore's in-flight dirty lines). This core wrote the
     * block's rows [blockBase, blockBase+mBlk) for every t: flush exactly those. */
    AscendC::PipeBarrier<PIPE_ALL>();
    {
        const uint32_t gwW = fwd::GATES * L.hid;
        for (uint32_t t = 0; t < steps; ++t) {
            for (uint32_t r = 0; r < mBlk; ++r) {
                if (blockBase + r >= batch) {
                    break;
                }
                const uint64_t rowBase =
                    (static_cast<uint64_t>(t) * batch + blockBase + r) * gwW;
                for (uint64_t off = 0; off < static_cast<uint64_t>(gwW) * 4; off += 32) {
                    AscendC::DataCacheCleanAndInvalid<
                        float, AscendC::CacheLine::SINGLE_CACHE_LINE>(
                        igGM[rowBase + off / 4]);
                }
            }
        }
    }
}

}   // namespace proj

#endif  // BLOCK_LSTM_IMPL_H
