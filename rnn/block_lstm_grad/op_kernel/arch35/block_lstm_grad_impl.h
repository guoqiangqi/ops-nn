/*!
 * \file block_lstm_grad_impl.h
 * \brief BlockLSTMGrad backward: AIC datapath, AIV helpers, sync, reverse loop, grad phases.
 * Merged from cube_helper.h, vec_helper.h, sync_helper.h, bwd_loop_impl.h, blstm_grad_impl.h.
 */
#ifndef BLOCK_LSTM_GRAD_IMPL_H
#define BLOCK_LSTM_GRAD_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#ifdef KERNEL_USE_FP16
using DTYPE = half;
#else
using DTYPE = float;
#endif
#include "block_lstm_grad_tiling.h"

/* cube_helper.h -- the AIC-side datapath of the raw Ascend 950PR (dav_3510) kernels.
 *
 * Everything the CUBE core issues: GM -> L1 -> L0A/L0B/BT -> MMAD -> L0C -> UB. Vector-side
 * helpers live in vec_helper.h, split by WHO ISSUES the instruction, which is how the kernels are
 * structured (`if ASCEND_IS_AIC` / `if ASCEND_IS_AIV`).
 *
 * No `TPipe`, no `Matmul<>`, no `REGIST_MATMUL_OBJ`. Buffers are named by construction and every
 * sync is an explicit typed hardware event, so nothing is implicit and nothing can be silently
 * lost.
 *
 * Shapes are runtime `uint32_t` parameters, not template arguments: bisheng constant-folds when
 * callers pass constants, and the same code then serves a dynamic-shape op later.
 *
 * MEASURED FACTS THIS HEADER ENCODES (see paradigms/rnn/references/rnn-fractal-layouts-and-cute.md)
 *   - the cube has exactly ONE native layout per operand: L0A = NZ, L0B = ZN, L0C = NZ
 *     (a targeted on-device measurement, 16 combinations, one winner, the other 15 structurally wrong)
 *   - therefore SplitA is a STRAIGHT COPY and SplitB must TRANSPOSE. That asymmetry is not
 *     arbitrary and must not be "cleaned up".
 *   - C0 is TYPE DEPENDENT: 32 BYTES fixed, so 32/sizeof(T) elements. The 16x16 fractal is an
 *     fp16-only fact; fp32 is 16x8, int8 is 16x32.
 *
 * THE TAIL CONTRACT (measured by a targeted on-device measurement; the asymmetry is not a shortcut)
 * ------------------------------------------------------------------------------
 *   M  (batch)         ARBITRARY, including odd and 1. Handled entirely in-kernel by TWO separate
 *                      corrections, both measured, neither obvious: `DrainStripe` encodes the
 *                      hardware's real CeilDiv(m,2) split (not m/2), and `MmadM` floors mp.m at 2
 *                      because mp.m == 1 silently returns garbage. Beyond those, every M-direction
 *                      parameter is a `blockCount` -- an element count with no alignment rule.
 *   K  (= I+H)         ARBITRARY as far as Mmad is concerned -- `mp.k` is honoured exactly and pad
 *                      lanes do not contribute, so no zero-fill discipline is needed.
 *   I, H  individually MUST BE MULTIPLES OF C0<T>(). Two independent hardware reasons:
 *                      (a) x and h are written into DISJOINT NZ column blocks of one shared L1
 *                          tile by different cores, so their boundary has to fall on a block edge
 *                          or the two writers collide inside a block (see RowStripe);
 *                      (b) every strided UB copy in the epilogue expresses its row pitch in
 *                          32-BYTE BLOCKS, and c0 elements is exactly one block.
 *                      These are MODEL CONSTANTS, fixed at construction -- so the host pads the
 *                      weights once with zeros and slices the output. At most 15 wasted columns,
 *                      decided once, versus a per-call constraint on batch that would be real.
 */


namespace ch {

/* Capacities, CH_BOTH, CeilDiv/CeilAlign, C0<T>() and Bump now live in their own header.
 * ⚠ THEY MOVED FOR A REASON: an operator's `op_host` is compiled by g++, not by bisheng, so it
 * cannot include this file (kernel_operator.h below is bisheng-only) and would otherwise need its
 * own copy of the capacity arithmetic. onchip_budget.h has no AscendC dependency, so both kinds
 * of host reach the SAME formulas. Do not move anything back. */

/* Bias-table footprint. Defined with the rest of the BT plumbing far below, but declared here
 * because MakePassSlots needs it and it is NOT a dependent name -- an out-of-order use compiles
 * to 'use of undeclared identifier', not to a template-instantiation error. */
CH_BOTH uint32_t BtElems(uint32_t n);


/* ---------------------------------------------------------------------------------------------
 * StepDims -- the shape of ONE recurrent step, derived once from the runtime scalars.
 *
 * Everything downstream reads from here rather than recomputing. With compile-time shapes a stray
 * `M/2` was merely wrong once; with runtime shapes it is wrong differently on every call, which is
 * much harder to see in a single failing run.
 * ------------------------------------------------------------------------------------------- */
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
    CH_BOTH uint32_t ATileElems(uint32_t c0) const { return ATileElemsK(k, c0); }
    CH_BOTH uint32_t BTileElems(uint32_t c0) const { return BTileElemsK(k, c0); }
    CH_BOTH uint32_t L0CElems() const
    {
        return CeilAlign(m, CUBE_BLOCK) * CeilAlign(n, CUBE_BLOCK);
    }
};

/* ---------------------------------------------------------------------------------------------
 * PassSlots -- the cube pipeline run N times, with L0 double-buffered.
 *
 * A PASS is one trip through A[m,k] x B[k,n] -> L0C -> one UB tile. GRU is nPass=2 (K=I then K=H,
 * because the concat trick is illegal for its n gate), LSTM/RNN are nPass=1, and N-tiling would be
 * nPass=P. One abstraction, three uses.
 *
 * ⚠ WHAT PING-PONGS AND WHAT DOES NOT. Getting this backwards either overflows L0 or loses data:
 *
 *   L0A/L0B/L0C/BT    NSLOT slots, indexed p % NSLOT.  WORKING SET -- only the current pass needs
 *                     them, which is exactly what keeps L0 from growing with P when tiling lands.
 *   L1                nPass slots.  REUSE CACHE -- the weight tiles are hoisted out of the
 *                     timestep loop and must all stay resident.
 *   drained UB tiles  nPass slots.  GRU's epilogue reads BOTH at once: n_raw = XG_n + r * HG_n.
 *
 * L1 and UB are laid out by each kernel's own ch::Bump, not here; this type owns only the L0 side.
 *
 * ⚠ Slots are sized at the MAX over passes, not per pass. A stride taken from pass 0 alone
 * under-sizes pass 1 whenever H > I -- which is the nominal shape (I=32, H=64). The hand-written
 * `L0B_H = 16 * 1024` this replaces cleared I*N only because I happened to be 32.
 * ------------------------------------------------------------------------------------------- */
constexpr uint32_t NSLOT = 2;   // ping-pong depth. Pass COUNT is a per-kernel constant (NPASS),
                                // so there is no shared MAX_PASS to keep in sync.

/* ⚠⚠ TWO UNITS LIVE HERE AND CONFUSING THEM IS SILENT. `LocalTensor(pos, offset, size)` takes the
 * OFFSET IN BYTES and the SIZE IN ELEMENTS, so this type carries both and says which is which in
 * the name. Returning element counts from A()/B()/C()/Bt() and using them as
 * byte offsets: every slot-1 address came out short by sizeof(T).
 *
 * It did not fail everywhere, which is the dangerous part. gru_cell_raw was BYTE-IDENTICAL to its
 * baseline anyway, because each pass drains L0C before the next pass's Mmad reaches the overlap.
 * gru_loop_raw hoists both bias tables OUT of the timestep loop, so btH at byte 192 landed inside
 * btX's [0, 768) and corrupted it before step 0 -- 3995/4096 wrong at t=0.
 *
 * Same units confusion as `mp.n = CeilAlign(n, C0_BYTES)` (an element count aligned to 32 BYTES).
 * Annotate the unit in the name, every time. */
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
    s.bytesC = s.elemsC * sizeof(DTYPE);
    s.bytesBt = s.elemsBt * sizeof(DTYPE);
    return s;
}

/* ---------------------------------------------------------------------------------------------
 * Fits -- does this shape fit on chip, and if not, WHICH buffer ran out?
 *
 * ⚠⚠ THIS IS THE REAL CEILING ON HIDDEN SIZE, AND IT IS MUCH LOWER THAN IT LOOKS.
 * These kernels are SINGLE-TILE: L0B holds the entire [K, N] operand at once, so
 *     (I + H) * gates * H * sizeof(T)  <=  64 KB
 * At I == H that is  H <= 64 for LSTM (4 gates), 73 for GRU (3), 128 for a vanilla RNN (1).
 * The corpus runs H = 64 -- i.e. exactly AT the LSTM ceiling.
 *
 * So dynamic shapes do NOT unlock realistic models: real LSTMs use H = 256..2048, and no value of
 * a runtime parameter makes a single tile hold them. What unlocks them is N/K TILING, which is a
 * separate piece of work. Making I and H runtime is worth doing anyway -- it is the same
 * arithmetic, and it turns "unsupported shape" into a clean error instead of an overflow -- but it
 * should not be mistaken for the thing that lifts this limit.
 *
 * An on-chip overflow has NO error message: it reads as wrong numbers or a hang. Hence a check
 * that runs on the host, before the launch, over the SAME layout the kernel builds.
 * ------------------------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------------------------
 * NzLayout -- the fractal layout as (Shape, Stride), CuTe-style.
 *
 * In CuTe terms this is `((m0,M1),(k0,K1))` with the NZ stride assignment; element (m, k) maps to
 *     (k / c0) * rowsAligned * c0  +  m * c0  +  (k % c0)
 *
 * ⚠ `rowsAligned` IS A SEPARATE FIELD FROM `rows` ON PURPOSE. It is the *parent* tile's aligned
 * row count, and it is what distinguishes "a compact tile" from "a column-block slice of a bigger
 * tile" -- two things with the SAME SHAPE and different outer strides. That distinction is
 * exactly what `Nd2NzParams` cannot express (it derives the column stride from `nValue` and never
 * reads `dstNzC0Stride`), and getting it wrong cost a full debugging round. Keeping it in the
 * type makes the mistake unrepresentable.
 * ------------------------------------------------------------------------------------------- */
struct NzLayout {
    uint32_t rows;          // logical rows written by THIS access
    uint32_t cols;          // logical columns
    uint32_t c0;            // elements per fractal column-block = 32 / sizeof(T)
    uint32_t rowsAligned;   // the PARENT tile's aligned rows -- the outer stride

    CH_BOTH NzLayout(uint32_t r, uint32_t c, uint32_t c0In, uint32_t parentRows)
        : rows(r), cols(c), c0(c0In), rowsAligned(CeilAlign(parentRows, CUBE_BLOCK))
    {}

    // element offset, in elements
    CH_BOTH uint32_t At(uint32_t m, uint32_t k) const
    {
        return (k / c0) * rowsAligned * c0 + m * c0 + (k % c0);
    }
    // start of column-block kb, in elements
    CH_BOTH uint32_t ColBlock(uint32_t kb) const { return kb * rowsAligned * c0; }
    CH_BOTH uint32_t NumColBlocks() const { return CeilDiv(cols, c0); }
};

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
 * Verified by a targeted on-device measurement; do not add a transpose here to "match" SplitB. */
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

/* L1 (NZ) -> L0B (ZN). MUST transpose: L0B's native layout is ZN, not NZ.
 * Verified by a targeted on-device measurement (L0A=NZ / L0B=ZN was the single winner of 16).
 *
 * ⚠⚠ THE TWO WIDTHS NEED DIFFERENT INSTRUCTIONS, AND THE 4-BYTE ONE IS NOT A GENERALISATION.
 * A fractal is 512 BYTES, so it is 16x16 at fp16 and 16x8 at fp32 (C0 = 32/sizeof(T)). But the
 * hardware's transpose granule is 16x16 ELEMENTS either way -- so at fp32 one repeat consumes TWO
 * source fractals, and the pair it needs is the same k-block in the NEXT n-block, i.e. `kFrac`
 * fractals apart. `LoadData2DParams` cannot say that: the V1 forwarding constructor hardcodes
 * srcFracGap to 0 (kernel_operator_mm_impl.h:282), so it grabs the ADJACENT pair. Only
 * LoadData2dTransposeParamsV2 has the field. Measured on real Ascend 950PR (a targeted on-device measurement, tagged readout):
 * C[0][8..15] came back as B[16..23][0..7] -- exactly the adjacent pair.
 *
 * ⚠ DO NOT "unify" these two branches. The fp32 form run at fp16 scores bad=512/1024: it asserts
 * two-fractals-per-repeat, which is false at fp16. Unifying trades a broken fp32 path for a broken
 * fp16 one.
 *
 * ⚠ The two gaps are FORMULAS, and both were first pinned as constants that happened to be right
 * at one shape: srcFracGap == kFrac-1 reads as `1` when kFrac == 2, and dstFracGap == nRep-1 reads
 * as `1` when nRep == 2 (i.e. N == 32). Each was only separated from its constant by re-running at
 * a second and third value. A wrong gap writes one destination half outside the k-block's region,
 * so the Mmad reads L0B bytes THIS launch never wrote -- which is why the wrong settings gave
 * three different scores for one command (1024/1024, 0/1024, 1014/1024) depending on what ran
 * before. Verified bad=0 on silicon AND camodel at N = 16/32/48/64/128 and kFrac = 2/4/8. */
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

/* ---------------------------------------------------------------------------------------------
 * A THIRD CORNER: an operand that is ALREADY TRANSPOSED IN GM. Only ONE of the two directions
 * exists on this part.
 *
 * L0A is NZ and L0B is ZN, and those two layouts are each other's transpose, so an L1 tile that is
 * the NZ image of a [p, q] matrix looks like it should serve four roles. It serves three:
 *
 *   direct   (LoadData2DParamsV2)    -> L0A : A of [M=p, K=q]     SplitA          ✅
 *   transpose(LoadDataWithTranspose) -> L0B : B of [K=p, N=q]     SplitB          ✅
 *   direct                           -> L0B : B of [K=q, N=p]     SplitBFromNK    ✅ below
 *   transpose                        -> L0A : A of [M=q, K=p]     -- DOES NOT WORK, see below
 *
 * ⚠⚠ THERE IS NO `SplitAFromKM`, AND ONE WAS MEASURED BEFORE IT WAS BELIEVED. Writing the same
 * LoadDataWithTranspose to an L0A destination compiles, runs, raises nothing, and leaves L0A
 * UNCHANGED -- the Mmad then multiplies whatever the previous launch left there. Measured on real
 * Ascend 950PR at fp32 (probes/transop, arms 1 and 3): the product is INDEPENDENT OF THE OPERANDS.
 * This agrees with the reference delivery `deliver_blocklstm_grad`, which reports
 * `ifSupportLoad2dTranspose = false` and materialises its transposed A in workspace instead.
 *
 * ⚠⚠ HOW THE FIRST PROBE "PROVED" IT WORKED, because this is the trap and not the fact: the four
 * arms ran back to back over ONE set of operands. L0A survives between launches, so the arm whose
 * loader is a no-op inherited the correctly loaded tile from the arm before it and returned the
 * right answer. All four arms passed, at eight shapes. A probe whose arms share state cannot test a
 * loader at all -- the operands must be regenerated PER ARM, and that one change turned two of the
 * four arms red.
 *
 * So an A operand stored [K, M] has to be re-laid-out somewhere. It cannot be done in GM -> L1
 * either (`Nd2NzParams` reads rows contiguously; a column of the source is not a row of anything).
 * ------------------------------------------------------------------------------------------- */

/* L1 holds the NZ image of an [n, k] matrix -> L0B, as the B operand of A[m,k] x B[k,n].
 * ⚠ NO transpose: the parameters are SplitA's, with the first extent named `n`. Picking SplitB here
 * instead compiles, runs, and returns wrong numbers.
 * Verified at fp32 on real Ascend 950PR (probes/transop arm 2, per-arm operands) and independently
 * by BlockLstmGradV2's phases A and B, both of which agree with a CPU oracle to ~5e-07. */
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
__aicore__ inline void LoadBiasToBT(const AscendC::LocalTensor<DTYPE>& bt,
                                    const AscendC::LocalTensor<DTYPE>& l1Bias, uint32_t n)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = 1;
    cp.blockLen = CeilAlign(n * sizeof(DTYPE), BT_ALIGN) / AscendC::ONE_BLK_SIZE;
    cp.srcStride = 0;
    cp.dstStride = 0;
    AscendC::DataCopy(bt, l1Bias, cp);
}

CH_BOTH uint32_t BtElems(uint32_t n)
{
    return CeilAlign(n * sizeof(DTYPE), BT_ALIGN) / sizeof(DTYPE);
}

/* ---------------------------------------------------------------------------------------------
 * MMAD
 *
 * ⚠ THE K TAIL IS FREE. `mp.k` is honoured exactly: lanes of A's last column block and rows of B's
 * last row block that lie beyond k DO NOT contribute. Measured on real Ascend 950PR (a targeted on-device measurement, K=100 =
 * 6 full fp16 blocks + 4 real lanes): filling BOTH pads with 64.0 leaves the result BIT-IDENTICAL
 * to a zero-filled pad, against an expected contamination of 12*64*64 = 49152 per element. So no
 * zero-fill discipline is needed on the K axis, and callers may leave pad lanes dirty.
 *
 * ⚠ That measurement only means anything because both pads were poisoned AT ONCE. Poisoning one
 * side while the other is zero makes every pad term 0*x and reads "no difference" whether the
 * hardware masks or not -- a probe that poisons only one side does exactly that, and its verdict is
 * vacuous. A pad experiment must contaminate every factor of the product.
 * ------------------------------------------------------------------------------------------- */

/* ⚠⚠ mp.m == 1 RETURNS GARBAGE. THE M AXIS HAS A FLOOR OF 2.
 *
 * Measured on real Ascend 950PR (a targeted on-device measurement, production shape K=96 N=256, random operands against a CPU
 * oracle): at m=1 the shipped `mp.m = m` gives 251 of 256 elements wrong with deviations of O(2)
 * on outputs of O(0.5), while `mp.m = 2` over the SAME single valid row is exact to 2.4e-07. Every
 * other m measured -- 2, 3, 16, 64, 65 -- is correct untouched. So this is a degenerate case at
 * exactly 1, NOT a general "round M up to a fractal" rule.
 *
 * The extra output row is computed from whatever L0A row 1 holds and lands in L0C row 1, which the
 * drain never reads (Fixpipe is given the REAL m). Zeroing that pad row is NOT required -- the
 * probe ran pad-only and pad-plus-zero arms and they are bit-identical.
 *
 * ⚠ This is worth more than its size suggests. BATCH 1 IS A COMMON INFERENCE-TIME SHAPE, the
 * backend, the failure is silent, and it hid behind a corpus in which every shape was 64. It also
 * hid from a targeted on-device measurement, which measured m=1 as CORRECT -- at K=16, N=32. One fp16 column block
 * was not enough to expose it; the production K/N was. A tail probe has to run the real shape. */
CH_BOTH uint32_t MmadM(uint32_t m) { return (m < 2) ? 2 : m; }

/* With a bias table. Uses the 4-operand overload, which DERIVES cmatrixSource from the bias
 * tensor's position (`TPosition::C2` -> read the table) and takes the BT ADDRESS FROM THE TENSOR,
 * so the table is addressed per-call rather than implicitly at offset 0. That is what makes two
 * independent bias tables in one kernel possible (GRU needs exactly that).
 * ⚠ cmatrixInitVal must be false: MmadCal computes `cmatrixInitVal && !isBias`, and a true value
 * discards the seed. */
template <typename TC, typename TA, typename TB>
__aicore__ inline void MmadBias(const AscendC::LocalTensor<TC>& l0c,
                                const AscendC::LocalTensor<TA>& l0a,
                                const AscendC::LocalTensor<TB>& l0b,
                                const AscendC::LocalTensor<DTYPE>& bt, uint32_t m, uint32_t n,
                                uint32_t k)
{
    AscendC::MmadParams mp;
    mp.m = MmadM(m);   // floor of 2 -- see the note above; m=1 is silently wrong
    /* ⚠ CUBE_BLOCK (16 ELEMENTS), not C0_BYTES (32 BYTES). The old code aligned an ELEMENT count to
     * 32 -- the exact units confusion flagged at the top of this header -- and got away with it
     * only because every N the corpus ran (256, 192, 64, 32) is already a multiple of 32. The
     * first N that is not, vanilla RNN at H=16, scored 2985x of limit: Mmad wrote 32 columns into
     * an L0C tile laid out for 16, so the drain then read the wrong addresses. L0CElems() aligns
     * N to CUBE_BLOCK, and mp.n must agree with it. */
    mp.n = CeilAlign(n, CUBE_BLOCK);
    mp.k = k;
    mp.cmatrixInitVal = false;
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
    /* ⚠ CUBE_BLOCK (16 ELEMENTS), not C0_BYTES (32 BYTES). The old code aligned an ELEMENT count to
     * 32 -- the exact units confusion flagged at the top of this header -- and got away with it
     * only because every N the corpus ran (256, 192, 64, 32) is already a multiple of 32. The
     * first N that is not, vanilla RNN at H=16, scored 2985x of limit: Mmad wrote 32 columns into
     * an L0C tile laid out for 16, so the drain then read the wrong addresses. L0CElems() aligns
     * N to CUBE_BLOCK, and mp.n must agree with it. */
    mp.n = CeilAlign(n, CUBE_BLOCK);
    mp.k = k;
    mp.cmatrixSource = false;
    mp.cmatrixInitVal = true;
    AscendC::Mmad(l0c, l0a, l0b, mp);
}

/* K-accumulating: cmatrixInitVal=false WITH cmatrixSource=false means "add into whatever L0C
 * already holds". MmadPlain is the k-block-0 form (cmatrixInitVal=true, i.e. seed from the product
 * alone) and MmadBias is the k-block-0 form when a bias seeds it instead.
 * ⚠ The three differ only in two boolean fields, and picking the wrong one is not a build error --
 * it silently keeps only the last k block, or adds the bias once per block instead of once. */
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
    AscendC::Mmad(l0c, l0a, l0b, mp);
}

/* ---------------------------------------------------------------------------------------------
 * L0C -> UB
 * ------------------------------------------------------------------------------------------- */

/* ⚠ isToUB=true is what tells the dispatcher the destination is a UB address. The predefined
 * CFG_NZ / CFG_ROW_MAJOR / CFG_COLUMN_MAJOR all carry isToUB=false and must NOT be used here.
 * (adv_api's matmul_config_utils.h:117 defines an identical CFG_ROW_MAJOR_UB, but that is an
 * adv_api header the raw style does not include.)
 *
 * L0C is natively NZ; ROW_MAJOR is a transform applied on the way out -- every
 * TransformParams<...>::PARAMS is named Nz2<something>. ROW_MAJOR is the variant verified here.
 *
 * splitM=true sets dualDstCtl=0b01: the tile is split by M and each AIV receives its own half.
 *
 * ⚠ WHAT THE HARDWARE ACTUALLY DELIVERS AT ODD m, measured on real Ascend 950PR (a targeted on-device measurement, tagged
 * L0C so every element names its own logical row): each AIV gets CeilDiv(m, 2) rows, AIV k
 * starting at logical row k*CeilDiv(m,2). For odd m that means AIV0 gets ONE MORE REAL ROW than
 * AIV1, and AIV1's last delivered row is L0C PADDING carrying no valid data. `ch::DrainStripe`
 * encodes exactly this; the two must be read together. */
constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

__aicore__ inline void DrainToUB(const AscendC::LocalTensor<DTYPE>& ub,
                                 const AscendC::LocalTensor<float>& l0c, uint32_t m, uint32_t n,
                                 bool splitM)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
    fp.nSize = n;
    fp.srcStride = CeilAlign(m, CUBE_BLOCK);
    fp.dstStride = n;
    if (splitM) {
        fp.mSize = CeilAlign(m, 2);
        fp.dualDstCtl = 0b01;
    } else {
        fp.mSize = m;
        fp.dualDstCtl = 0b00;
        fp.subBlockId = false;
    }
    AscendC::Fixpipe<DTYPE, float, CFG_ROW_MAJOR_UB>(ub, l0c, fp);
}

/* ---------------------------------------------------------------------------------------------
 * RowStripe -- the rows of a shared tile that ONE AIV exclusively owns.
 *
 * WHY THIS IS A TYPE. L1 is a SINGLE buffer shared by the whole cluster, and both AIVs can write
 * it (`copy_ubuf_to_cbuf`). There is NO hardware arbitration: two AIVs writing the same address
 * is last-writer-wins, silently. Safety comes only from the addresses being disjoint by
 * construction.
 *
 * And the invariant is sharper than "disjoint": THE WRITE-BACK PARTITION MUST BE THE SAME
 * PARTITION THE DRAIN USED. `DrainToUB(splitM=true)` hands AIV k rows [k*m/2, (k+1)*m/2); the
 * feedback must write back exactly those rows. Passing one `RowStripe` to both the epilogue and
 * `FeedbackToL1` makes that a shared value rather than two places that must agree.
 *
 * What a violation looks like: a mis-computed offset puts AIV0's
 * column blocks 1..3 landed on AIV1's 0..2 -- 1008 duplicate tags, 1536 of AIV0's lost, no error
 * anywhere.
 *
 * ⚠ Related constraint, same cause: when two writers share an NZ tile by COLUMN (e.g. the cube
 * writing x into blocks [0, I/c0) while the AIVs write h into [I/c0, K/c0)), `I` must be a
 * multiple of c0 -- otherwise the two halves share a column block and collide inside it.
 * ------------------------------------------------------------------------------------------- */
struct RowStripe {
    uint32_t base;    // first row of the shared tile that this core owns
    uint32_t count;   // how many rows

    CH_BOTH uint32_t End() const { return base + count; }
};

/* Rows the drain hands to ONE AIV -- the ALLOCATION bound for that core's UB planes. Distinct
 * from `RowStripe::count`, which is how many of them carry real data: at odd m under splitM the
 * two differ by one for AIV1, and sizing a buffer by `count` would then under-allocate AIV0. */
CH_BOTH uint32_t DrainRowsMax(uint32_t m, bool splitM)
{
    return splitM ? CeilDiv(m, 2) : m;
}

/* The stripe `DrainToUB` hands to this AIV. `splitM` MUST match the value passed to DrainToUB;
 * that is the whole point of getting the stripe from one place.
 *
 * ⚠⚠ THE ODD-m SPLIT IS CeilDiv, NOT m/2, AND WE SHIPPED m/2. Measured on real Ascend 950PR with a tagged
 * L0C (a targeted on-device measurement): Fixpipe gives each AIV CeilDiv(m,2) rows starting at k*CeilDiv(m,2). The
 * old `count = m/2; base = sub*count` disagreed on 7 of 12 measured (m, aiv) pairs, and the
 * failures were silent:
 *     m=65   AIV1 held logical rows 33..64 but claimed base 32 -- EVERY row off by one, and row
 *            32 processed by nobody
 *     m=63   same shape, one row of the batch dropped
 *     m=1    BOTH subcores got count = 1/2 = 0, so the kernel computed nothing at all
 * Even m was correct throughout, which is why a corpus in which every shape divides never saw it.
 *
 * ⚠ Under !splitM the drain has a SINGLE destination (subBlockId=false), so subcore 0 owns every
 * row and subcore 1 owns NONE -- count == 0. Callers must test `stripe.count`, and a kernel that
 * uses the vector->cube barrier must still let the count==0 core PARTICIPATE in every round:
 * that flag needs BOTH subcores to set or the cube hangs -- measured: skipping it stalls the partner. The same is
 * now true of AIV1 at m == 1. */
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


/* vec_helper.h -- the AIV-side half of the raw Ascend 950PR (dav_3510) RNN kernels.
 *
 * Everything the VECTOR cores issue: reading the drained tile out of UB, the gate arithmetic, and
 * the recurrence feedback into L1. The split from cube_helper.h is by WHO ISSUES the instruction,
 * which is how the kernels are structured (`if ASCEND_IS_AIC` / `if ASCEND_IS_AIV`) -- note that
 * UB -> L1 lives HERE despite targeting L1, because `CopyUbufToCbuf` is AIV-issued (PIPE_MTE3).
 */


namespace vh {

/* ---------------------------------------------------------------------------------------------
 * Activations
 *
 * Div, not Reciprocal: `vrec` is a ~4e-3 fast approximation. These match AscendC::Sigmoid's own
 * implementation (Duplicate(1) + Div), and host_helper.h's references use the SAME formula shapes,
 * so a comparison measures device ULP rather than a definitional gap.
 *
 * ⚠⚠ NO `PipeBarrier<PIPE_V>` BETWEEN THE CHAINED OPS -- THAT IS Ascend 950PR-ONLY, AND IT IS MEASURED.
 *
 * Every link below is a same-pipe V write->read RAW (`Muls` writes t1, `Exp` reads it, `Adds`
 * rewrites it, `Div` reads it). On A2/A3 that is a REAL RACE needing `pipe_barrier(PIPE_V)`
 * universally -- device-probed to fail 100% at REP=1, with a sharp crossover near REP=16. And the
 * HL API does NOT cover for you: dav_3510's kernel_operator_vec_{binary,unary,duplicate}_impl.h
 * contain ZERO PipeBarrier. (The vendor's own Ascend 950PR Sigmoid, sigmoid_3510_impl.h:53-58, is on the
 * `Reg::` REGISTER path where dependencies are interlocked -- not evidence about these
 * buffer-to-buffer ops either way.)
 *
 * This exact chain was run on real Ascend 950PR at REP = 1,2,4,8,16,32, with and
 * without barriers: bad=0 everywhere, both ways, maxerr ~1.5e-07 (plain fp32 ULP). Because the
 * A2/A3 failure at REP=1 is DETERMINISTIC, a clean REP=1 here is evidence of a hardware interlock
 * rather than a lucky run.
 *
 * ⚠ THIS HEADER IS THEREFORE NOT PORTABLE BACKWARDS. Retargeting any of it to 910B/A2 or A3 needs
 * a PipeBarrier<PIPE_V> between every chained V op, or it yields wrong numbers that still look
 * fine at large REP -- the kernels here run at REP=32, comfortably inside the region where the
 * A2/A3 race does not show.
 *
 * Scope of the measurement: contiguous fp32 buffer-to-buffer ops of equal length. Strided /
 * repeat-param forms, fp16, and mixed-length chains are NOT covered.
 * ------------------------------------------------------------------------------------------- */

/* sigmoid(x) = 1/(1+exp(-x)), IN PLACE on dst[0:n]; t1, t2 are scratch (>= n each). */
__aicore__ inline void SigmoidVec(const AscendC::LocalTensor<DTYPE>& dst,
                                  const AscendC::LocalTensor<DTYPE>& t1,
                                  const AscendC::LocalTensor<DTYPE>& t2, uint32_t n)
{
    AscendC::Muls(t1, dst, static_cast<DTYPE>(-1.0), n);
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, static_cast<DTYPE>(1.0), n);
    AscendC::Duplicate<DTYPE>(t2, static_cast<DTYPE>(1.0), n);
    AscendC::Div(dst, t2, t1, n);
}

/* tanh(x), RANGE-SPLIT.  dst <- tanh(src).  In-place (dst == src) is safe.
 * t1, t2, t3 are fp32 scratch (>= n each); msk is a uint8 mask tensor (>= n/8 bytes).
 *
 * ⚠⚠ THE OBVIOUS FORMULA IS CATASTROPHICALLY WRONG NEAR ZERO, AND WE SHIPPED IT.
 * `(e^{2x} - 1)/(e^{2x} + 1)` subtracts two numbers that are both ~1 as x -> 0, so the numerator's
 * relative error is ~eps/(2x). Below |x| ~ 6e-8, `e^{2x}` rounds to exactly 1.0f and tanh returns
 * a HARD ZERO. Measured on real Ascend 950PR against a double-precision oracle: **1.67e7 ULP**.
 *
 * ⚠ AND `AscendC::Tanh` IS NOT AN ESCAPE. impl/adv_api/detail/math/tanh/tanh_3510_impl.h ships two
 * implementations and DEFAULTS TO THE BROKEN ONE:
 *     TanhAlgo::INTRINSIC (default)     == exactly the formula above
 *     TanhAlgo::SUBSECTION_COMPENSATION == the correct split, reachable only by passing a
 *                                          TanhConfig template arg nobody would guess
 * That default is also why adv_api tanh is reported as "flushing small |x| to 0" -- the flush IS
 * the cancellation, not a separate design choice. You cannot see any of this without reading the
 * devkit source.
 *
 * ⚠ A single BRANCHLESS rational cannot replace the split: tanh(x)/x ~ 1/x for large x (ODD-order
 * decay) while a rational in x^2 can only decay at even order. Fits over [0,9] get WORSE with
 * degree -- measured P3/Q3 405 ULP, P4/Q4 1.3e6, P5/Q5 3.2e7. The split is a necessity.
 *
 * So: odd polynomial near zero (result is x*(1 + O(x^2)), so relative precision survives), exp
 * form away from it (no cancellation there -- the answer is not near zero), joined by a Select.
 * Coefficients are the vendor's own minimax set with their 0.55 cutoff: the numerics were already
 * solved in the devkit, just not wired to the default. Measured 2 ULP on real Ascend 950PR. */
__aicore__ inline void TanhVec(const AscendC::LocalTensor<DTYPE>& dst,
                               const AscendC::LocalTensor<DTYPE>& src,
                               const AscendC::LocalTensor<DTYPE>& t1,
                               const AscendC::LocalTensor<DTYPE>& t2,
                               const AscendC::LocalTensor<DTYPE>& t3,
                               const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    // --- near zero: tanh(x) = x + x^3 * P(x^2), minimax P (tanh_3510_impl.h's constants) --------
    AscendC::Mul(t1, src, src, n);                          // t1 = x^2
    AscendC::Muls(t2, t1, static_cast<DTYPE>(0.0157296831), n);
    AscendC::Adds(t2, t2, static_cast<DTYPE>(-0.0523029624), n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, static_cast<DTYPE>(0.133152977), n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, static_cast<DTYPE>(-0.333327681), n);
    AscendC::Mul(t2, t2, t1, n);                            // t2 = x^2 * P
    AscendC::Mul(t2, t2, src, n);                           // t2 = x^3 * P
    AscendC::Add(t2, t2, src, n);                           // t2 = x + x^3 * P

    // --- away from zero: the exp form, which is fine because the answer is not near zero --------
    AscendC::Muls(t3, src, static_cast<DTYPE>(2.0), n);
    AscendC::Mins(t3, t3, static_cast<DTYPE>(20.0), n);                  // e^{2x} overflows fp32 past ~44
    AscendC::Exp(t3, t3, n);
    AscendC::Adds(t1, t3, static_cast<DTYPE>(1.0), n);                   // t1 is free again
    AscendC::Adds(t3, t3, static_cast<DTYPE>(-1.0), n);
    AscendC::Div(t3, t3, t1, n);

    // --- join ---------------------------------------------------------------------------------
    AscendC::Abs(t1, src, n);
    AscendC::Compares(msk, t1, static_cast<DTYPE>(0.55), AscendC::CMPMODE::LT, n);
    AscendC::Select(dst, msk, t2, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
}

/* ---------------------------------------------------------------------------------------------
 * Gate extraction
 * ------------------------------------------------------------------------------------------- */

/* Pull gate `k`'s [rows, width] plane out of a row-major [rows, gates*width] tile.
 *
 * The drain (CO2Layout::ROW_MAJOR) interleaves the gates within each row, so gate k of row r lives
 * at tile[r*gates*width + k*width]. One strided UB->UB copy per gate makes a whole plane
 * contiguous, after which every downstream op runs at full rows*width width -- `gates` copies
 * instead of `ops*rows` narrow ones.
 *
 * ⚠ Not removable by switching to CO2Layout::NZ, despite gate planes being contiguous there: the
 * accumulator is fp32 (C0 = 8) while the recurrent operand is fp16 (C0 = 16), so the feedback
 * re-blocking grows from 4 copies to 8 and eats the saving exactly. See
 * paradigms/rnn/references/rnn-fractal-layouts-and-cute.md. */
__aicore__ inline void GatherPlane(const AscendC::LocalTensor<DTYPE>& dst,
                                   const AscendC::LocalTensor<DTYPE>& tile, uint32_t k,
                                   uint32_t rows, uint32_t width, uint32_t gates)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(width * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = (uint16_t)((gates * width - width) * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, tile[k * width], cp);
}

/* ---------------------------------------------------------------------------------------------
 * LSTM gate epilogue -- PyTorch order i, f, g, o
 *
 *     c = sigmoid(f) * c_prev + sigmoid(i) * tanh(g)
 *     h = sigmoid(o) * tanh(c)
 *
 * `cc` is updated IN PLACE and carries the cell state; in a loop it never has to leave UB.
 * All buffers are [n] fp32 planes. gi/gf/gg/go are consumed.
 * ------------------------------------------------------------------------------------------- */
/* `co` receives tanh(c_t) and SURVIVES the call. That plane is TF `BlockLSTM`'s seventh output and
 * the one thing an LSTM cache cannot reconstruct cheaply -- the backward otherwise recomputes it,
 * which is a whole TanhVec (a dozen vector ops plus a Select) per timestep.
 *
 * ⚠ Passing `hh` for `co` is legal and is exactly what the 11-argument overload below does: h is
 * written last, so tanh(c) may live in it until then. A caller that wants to KEEP tanh(c) must pass
 * a distinct plane -- with `co == hh` the `Mul` overwrites it. */
__aicore__ inline void LstmGates(const AscendC::LocalTensor<DTYPE>& gi,
                                 const AscendC::LocalTensor<DTYPE>& gf,
                                 const AscendC::LocalTensor<DTYPE>& gg,
                                 const AscendC::LocalTensor<DTYPE>& go,
                                 const AscendC::LocalTensor<DTYPE>& cc,
                                 const AscendC::LocalTensor<DTYPE>& hh,
                                 const AscendC::LocalTensor<DTYPE>& co,
                                 const AscendC::LocalTensor<DTYPE>& t1,
                                 const AscendC::LocalTensor<DTYPE>& t2,
                                 const AscendC::LocalTensor<DTYPE>& t3,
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

/* The form that does NOT keep tanh(c): it lands in `hh` and is immediately consumed. Bit-identical
 * to the above with co == hh, which is how it is implemented rather than said. */
__aicore__ inline void LstmGates(const AscendC::LocalTensor<DTYPE>& gi,
                                 const AscendC::LocalTensor<DTYPE>& gf,
                                 const AscendC::LocalTensor<DTYPE>& gg,
                                 const AscendC::LocalTensor<DTYPE>& go,
                                 const AscendC::LocalTensor<DTYPE>& cc,
                                 const AscendC::LocalTensor<DTYPE>& hh,
                                 const AscendC::LocalTensor<DTYPE>& t1,
                                 const AscendC::LocalTensor<DTYPE>& t2,
                                 const AscendC::LocalTensor<DTYPE>& t3,
                                 const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    LstmGates(gi, gf, gg, go, cc, hh, hh, t1, t2, t3, msk, n);
}

/* ---------------------------------------------------------------------------------------------
 * Recurrence feedback: UB -> L1, placing NZ column blocks BY HAND
 *
 * ⚠⚠ NOT `DataCopy(l1, ub, Nd2NzParams)`. That overload builds a COMPACT NZ tile via
 * `TransND2NZ` into a stack buffer and then issues ONE flat contiguous burst
 * (dav_3510/kernel_operator_data_copy_impl.h:733-742), so its column-block stride is `nValue` and
 * `dstNzC0Stride` never reaches the addressing. It therefore cannot write into a column-block
 * SLICE of a larger NZ tile -- which is exactly what a feedback edge needs. It also asserts
 * `GetTPipePtr() != nullptr`, making it unusable in this no-TPipe style regardless.
 *
 * The flat overload goes straight to `CopyUbufToCbuf` with no TPipe and no staging, so the layout
 * is ours to state. Same shape either way; only the OUTER stride differs -- compact tile vs slice
 * of a bigger tile, which is why NzLayout keeps `rowsAligned` separate from `rows`.
 *
 * ⚠⚠ IS THIS A DIRECT HARDWARE PATH? Yes -- but ONLY because of the SSBUF macros.
 * `CopyUbufToCbuf` bottoms out in `copy_ubuf_to_cbuf`, a bare CCE intrinsic with no definition in
 * the devkit, i.e. ONE hardware instruction (MTE3, AIV-issued, on-chip, no GM). But
 * `DataCopyUB2L1Impl` (dav_3510/kernel_operator_data_copy_impl.h:579-615) has TWO branches behind
 * that same API:
 *
 *     #if KFC_C310_SSBUF == 1 || __MIX_CORE_AIC_RATION__ != 1
 *         CopyUbufToCbuf(...)                    // one instruction, on-chip
 *     #else
 *         GM_ADDR gm = GetKfcClient()->AllocUB(...);
 *         CopyUbufToGmAlignV2(gm, src, ...);     // UB -> GM
 *         ScmDataCopyND2NZMsg(dst, gm, ...);     // ... then RPC the AIC to do GM -> L1
 *     #endif
 *
 * We build with -D__MIX_CORE_AIC_RATION__=2, so we take the direct path. Drop the SSBUF macros
 * and this identical source line silently becomes a GM round trip plus a cross-core RPC. That is
 * a SECOND reason those macros are load-bearing, independent of IsSupportL0CToUB() -- and it is
 * what the macro's own description means by "data ub2l1" vs "data gm".
 *
 * PARAMETERS -- each has exactly one job, because conflating two of them is a real bug I shipped
 * once: passing the whole tile's layout made `srcCols` come out as K instead of H, so the loop ran
 * 6 column blocks instead of 4 with the wrong srcStride. Row 0 was right and every later row wrong.
 *
 *   dstTile       geometry of the WHOLE destination L1 tile (its c0 and its parent row stride)
 *   srcCols       width of the SOURCE plane in UB -- NOT dstTile.cols
 *   dstColBlock0  first destination NZ column block to write
 *   stripe        the row range THIS core owns, and it must be the SAME stripe the drain handed
 *                 it (ch::DrainStripe). L1 has no write arbitration, so that identity is the only
 *                 thing keeping the two AIVs off each other's bytes.
 *
 * `src` is [stripe.count, srcCols] row-major in UB.
 *
 * ⚠⚠ `srcCols` MUST BE A MULTIPLE OF c0, AND THAT IS A HARDWARE CONSTRAINT, NOT A SHORTCUT.
 * `cp.srcStride` counts 32-BYTE BLOCKS, so the source plane's row pitch has to be a whole number
 * of them -- c0 elements is exactly 32 bytes, so pitch % c0 != 0 is not expressible at all. It
 * cannot be patched with a CeilDiv: a non-multiple pitch makes the stride wrong for EVERY row, not
 * just the last block, so row 0 comes out right and everything after it is garbage -- which is
 * precisely the signature of the srcCols/dstTile.cols conflation this signature was split to stop.
 *
 * The M axis has no such constraint (it is `blockCount`, an element count), which is the whole
 * reason the tail policy is asymmetric: BATCH is handled exactly in-kernel, while I and H are
 * padded to a multiple of c0 on the HOST. That costs at most 15 columns of a model constant and is
 * decided once at construction; see the tail contract in cube_helper.h.
 * ------------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void FeedbackToL1(const AscendC::LocalTensor<T>& l1,
                                    const AscendC::LocalTensor<T>& src, const ch::NzLayout& dstTile,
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


/* sync_helper.h -- ALL synchronization for the raw Ascend 950PR (dav_3510) kernels, in one place.
 *
 * WHY THIS IS ITS OWN HEADER, against the "split by who issues it" rule the other headers follow:
 *
 *   A HANDSHAKE IS A PROTOCOL, AND A PROTOCOL HAS TWO ENDS. The thing that goes wrong is not one
 *   side or the other -- it is the PAIRING. A dedicated cross-core measurement pins the pairing rule, because the three plausible
 *   pairings do not all work (1 set : 1 consume deadlocks, 2 : 2 deadlocks, 2 : 1 runs). Putting
 *   the two ends in two different files would separate exactly the thing that must be read
 *   together.
 *
 * So cube_helper.h and vec_helper.h are pure dataflow, and every ordering question lives here.
 *
 * TWO KINDS OF ORDERING, DO NOT CONFUSE THEM
 *   intra-core   between PIPES of one core (MTE2 / MTE1 / M / FIX / V / MTE3). Set+Wait on a
 *                typed HardEvent. Cheap, and purely local.
 *   cross-core   between the AIC and its two AIVs. CrossCoreSetFlag / CrossCoreWaitFlag.
 *                Semantics differ BY DIRECTION -- see below, this is the part that bites.
 */


namespace sh {

/* ---------------------------------------------------------------------------------------------
 * BATCH SCHEDULING (`__schedmode__` / `SetScheduleMode`) -- WHAT IT IS, AND WHY IT IS OFF HERE
 *
 * A reference note on another team's recurrent operator states that `ctx->SetScheduleMode(1)` is
 * REQUIRED, not an optimisation: a cross-core wait only holds if the AIC and its two AIVs are
 * dispatched as a BATCH, and without it the wait can be posted with nobody to answer it. Their
 * measurement: 3 hangs in 49 runs (~6%) without, 0 in 240 with -- concentrated on SMALL shapes,
 * where both AIVs reach the barrier at nearly the same moment.
 *
 * TWO SEPARATE LEVERS, AND ONLY ONE OF THEM EXISTS ON EACH PATH:
 *   op framework   `gert::TilingContext::SetScheduleMode(uint32_t)` -- tiling_context.h:226. It is
 *                  an OUTPUT SLOT of tiling, so it only exists when tiling runs.
 *   raw <<<>>>     `__schedmode__(N)` -- __clang_cce_defines.h:41, i.e.
 *                  `__attribute__((cce_schedule_mode(N)))`. There is no TilingContext on a raw
 *                  launch, so this attribute is the only lever there.
 *
 * ⚠ NOTHING ELSE IN THE TOOLKIT USES THE ATTRIBUTE -- a grep over the whole of $ASCEND_HOME_PATH
 * returns its own #define and nothing more. So its semantics are undocumented and unexercised.
 *
 * IT IS REAL, THOUGH. Measured: putting `__schedmode__(1)` on a `__global__ __mix__(1,2)` kernel
 * compiles clean and makes the object grow by 352 bytes, carrying `.ScheduleMode_<kernel>_mix_aic`
 * and `_mix_aiv` metadata that is absent without it.
 *
 * ⚠⚠ AND WE DO NOT SET IT, ANYWHERE. Measured on the BlockLstmV2 probe (a MIX(1,2) kernel whose
 * every timestep rides this exact handshake), three SMALL shapes x 60 runs x {with, without}:
 *
 *     4 8 16 32 / 5 1 16 32 / 1 8 16 64      0 hangs in all six cells, 360 runs total
 *
 * ⚠ READ THAT BOUND CORRECTLY. 0/60 excludes a ~6%-per-run rate (that would give 0 with
 * probability 0.94^60 ~ 2.4%). It says almost NOTHING about a rare one: those shapes ride roughly
 * 20 rounds per run, so 360 runs is ~7000 rounds, and the per-barrier hazard measured for the GRID
 * barrier (probes/gridbar: ~1.2e-5) would predict ~0.09 hangs over the whole experiment. "It
 * passed" is not "it does not need it" -- that is the reference note's own argument, and it applies
 * to this measurement too.
 * ------------------------------------------------------------------------------------------- */

/* ---------------------------------------------------------------------------------------------
 * Intra-core: order one pipe against another, within a single core.
 *
 * Each is a Set immediately followed by a Wait on the same event id -- a full stop rather than
 * true overlap. That is deliberate for a functional reference: correctness first, and the pipe
 * pair stays legible at the call site. Software-pipelining these (Set early, Wait late, multiple
 * event ids) is a later optimisation, not a cleanup.
 * ------------------------------------------------------------------------------------------- */
template <AscendC::HardEvent E>
__aicore__ inline void PipeWait(event_t id = EVENT_ID0)
{
    AscendC::SetFlag<E>(id);
    AscendC::WaitFlag<E>(id);
}

__aicore__ inline void WaitMte2ToMte1() { PipeWait<AscendC::HardEvent::MTE2_MTE1>(); }  // GM->L1 before L1->L0
__aicore__ inline void WaitMte1ToM()    { PipeWait<AscendC::HardEvent::MTE1_M>(); }     // L1->L0/BT before Mmad
__aicore__ inline void WaitMToFix()     { PipeWait<AscendC::HardEvent::M_FIX>(); }      // Mmad before the drain
__aicore__ inline void WaitFixToM()     { PipeWait<AscendC::HardEvent::FIX_M>(); }      // drain read before reusing L0C
__aicore__ inline void WaitVToMte3()    { PipeWait<AscendC::HardEvent::V_MTE3>(); }     // vector math before UB->GM/L1

/* ⚠ Needed when the cube pushes L1 -> UB (MTE1) and then raises the cross-core flag, which is
 * raised FROM THE FIX PIPE and therefore orders only FIX work. Without this the AIV reads the UB
 * before the MTE1 copy lands -- measured at bad=4035/4096 on exactly that. */
__aicore__ inline void WaitMte1ToFix()  { PipeWait<AscendC::HardEvent::MTE1_FIX>(); }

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

/* ---- VECTOR -> CUBE ------------------------------------------------------------------------
 * ⚠⚠ THIS IS A BARRIER, NOT A COUNTING SEMAPHORE. Measured empirically (one build per
 * variant, because a wrong pairing DEADLOCKS and a deadlocked kernel cannot report -- so "did the
 * process exit at all" IS the measurement):
 *
 *     AIV0 only sets, cube waits x1   -> DEADLOCK
 *     both AIVs set,  cube waits x1   -> COMPLETES        <- the intended shape
 *     both AIVs set,  cube waits x2   -> DEADLOCK
 *
 * So BOTH subcores must set, and the cube consumes the round exactly ONCE. "2 producers, 1
 * consume" is not an imbalance to be fixed; the counting rules that govern the cube->vector
 * direction do NOT carry over.
 *
 * ⚠ The cube's wait sits in the M pipe, but its next read of the fed-back data is on MTE2/MTE1,
 * and a later instruction on a different pipe can issue past the wait. Hence the full barrier.
 * Blunt and correct; narrow it only once the numbers are established.
 *
 * In a recurrent loop this pair does DOUBLE DUTY: besides "h_t has landed", it is also what stops
 * the cube's step-(t+1) drain from overwriting the UB tile while the AIVs still read step t.
 */
__aicore__ inline void VecSignalCube() { AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_V2C); }
__aicore__ inline void CubeWaitVec()
{
    AscendC::CrossCoreWaitFlag<0x2, PIPE_M>(FLAG_V2C);
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace sh


/* bwd_loop_impl.h -- device half of the persistent LSTM backward sweep, shared by two callers.
 *
 * Split out of lstm_bwd_loop_raw.asc so a consumer outside this paradigm can launch the SAME kernel the
 * probe verifies, rather than a copy of it. `<<<>>>` is bisheng-only sugar and requires kernel and
 * launcher in one translation unit, so each caller supplies its own host half and includes this.
 *
 * ⚠ Compile with -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert AIC:AIV==2,
 * i.e. they are part of BEING a __mix__(1,2) kernel, not a tuning knob. Without them the L0C->UB
 * drain silently no-ops AND CopyUbufToCbuf degrades to a GM round trip plus a cross-core RPC --
 * both of which read as "the fusion bought nothing", not as an error.
 */

/* THE KERNEL. Originally and still verified by lstm_bwd_loop_raw.asc -- the LSTM BACKWARD sweep as ONE persistent __mix__(1,2) kernel on Ascend 950PR.
 *
 * WHY THIS EXISTS
 * ---------------
 * A per-timestep dispatch of this backward spends 38% of its device time in 68 T-serial GEMMs of ~4 us each, and they
 * cannot be batched away: `dh_{t-1} = dG_t @ W_hh` is the recurrence. The only way to remove them
 * is to stop launching them -- put the whole reverse sweep in one kernel with W_hh resident.
 *
 * PERSISTENCE IS THE PRECONDITION, NOT THE OPTIMISATION. Keeping W_hh in L1 only pays if the L1
 * tile survives across timesteps; a per-step launch re-stages it every time and gains nothing. The
 * same goes for dc, which here never leaves UB.
 *
 * ⚠ It is only LEGAL to do this because the recurrence is per-row independent: dh_t[b] depends
 * only on dh_{t+1}[b], and W_hh is read-only and shared. So no cross-block barrier is ever needed
 * -- and the cheapest synchronisation is the kind that never happens. ⚠ An earlier version of this
 * note said `AscendC::SyncAll()` was a measured no-op under a raw <<<>>> launch; that was WRONG and
 * is corrected in ../references/rnn-launch-economics.md. It is a real grid barrier (~0.30 us). The
 * conclusion is unchanged and the reason is different: a design partitioned on any other axis would
 * need one of those PER TIMESTEP, so its cost would scale with T. This file keeps blockDim=1 to isolate the recurrence from the multicore axis, the
 * same way lstm_loop_raw.asc does; batch-row partitioning is the separate, sync-free step.
 *
 * WHAT STAYS OUTSIDE, AND WHY
 * ---------------------------
 * dW_ih / dW_hh / dX are ONE GEMM each over all T, and db one reduction (proved as an identity in
 * a double-precision CPU reference). They reduce across batch AND time, i.e. across blocks -- exactly
 * the barrier that does not exist. They stay as 4 aten calls. Only dG_t is written to GM here.
 *
 * OPERANDS ARE FP32, AND THAT COST A WHOLE PROBE
 * ----------------------------------------------
 * This kernel agrees with a CPU reference to ~2e-07; fp16 cube operands would take that to ~1e-03. Everything in
 * this directory is fp16 operands, and fp32 did not work on the raw path until ch::SplitB was
 * fixed to dispatch on sizeof(T). ⚠ Both of that dispatch's frac-gap parameters are FORMULAS (`kFrac-1` and `nRep-1`), and each
 * first read as the constant 1 because it is 1 at the shape it was pinned on -- see cube_helper.h.
 *
 * SHAPE, AND WHY K IS TILED BY GATE
 * ---------------------------------
 * The GEMM is dG_t[B, 4H] @ W_hh[4H, H]: M=B, K=4H, N=H. At fp32, L0A would need B*4H*4 and L0B
 * 4H*H*4 -- 128 KB and 256 KB at B=64/H=128, against 64 KB each. So K is tiled, and the natural
 * tile is ONE GATE (K=H): dh = sum_g dG_t[:, gH:(g+1)H] @ W_hh[gH:(g+1)H, :]. Four Mmads
 * accumulating into one L0C.
 *
 * Both slices are free, which is why this tiling and no other:
 *   A  the gate is a COLUMN range of [B,4H], i.e. whole NZ column blocks -> a plain sub-tensor
 *   B  the gate is a ROW range of [4H,H], which is NOT contiguous in NZ -- so W_hh is staged as
 *      FOUR compact [H,H] NZ tiles, one per gate, and each SplitB is then a self-contained call.
 *      Slicing rows out of one big NZ tile instead would need the PARENT's srcStride, which
 *      ch::SplitB derives from its own `k` argument and would therefore get wrong.
 *
 * SYNC (the AIV leads, as it does in the forward)
 * -------------------------------------------------------------------------
 *   AIV   compute dG_t -> feed back to L1 -> VecSignalCube -> VecWaitCube -> read dh from cUB
 *   AIC   CubeWaitVec -> SplitA/SplitB/Mmad x4 -> drain L0C->UB -> CubeSignalVec
 * Both AIVs must set the V2C flag (it is a barrier, not a counter) and the cube consumes it once.
 * A subcore owning no rows still rides every round.
 *
 *   ./build_raw.sh --npu lstm_bwd_loop_raw            # then run the binary with B I H T as argv
 */

#ifndef SPLITM
#define SPLITM 1
#endif
#ifndef DEFB
#define DEFB 64
#endif
#ifndef DEFH
#define DEFH 128
#endif
#ifndef DEFT
#define DEFT 4
#endif
static constexpr bool SPLIT = (SPLITM != 0);
static constexpr uint32_t GATES = 4;
static constexpr uint32_t C0F = ch::C0_BYTES / sizeof(DTYPE);   // 8 for fp32

/* One [rows, H] plane of a gate-minor [rows, GATES*H] block in GM, and its inverse. Doing this
 * with a strided DataCopy rather than a contiguous load plus vh::GatherPlane is what keeps the UB
 * budget in range: the interleaved [rows, 4H] staging buffer would cost 4 planes on the way in and
 * 4 more on the way out, and the budget below has no room for eight. */
__aicore__ inline void LoadGatePlane(const AscendC::LocalTensor<DTYPE>& dst,
                                     const AscendC::GlobalTensor<DTYPE>& gm, uint32_t rows,
                                     uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(hid * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = (uint16_t)((GATES * hid - hid) * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm[g * hid], cp);
}

__aicore__ inline void StoreGatePlane(const AscendC::GlobalTensor<DTYPE>& gm,
                                      const AscendC::LocalTensor<DTYPE>& src, uint32_t rows,
                                      uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(hid * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = (uint16_t)((GATES * hid - hid) * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm[g * hid], src, cp);
}


/* Rows per cluster: the largest divisor of B that keeps the cluster count at or below `maxBlocks`
 * and leaves at least 2 rows (one per AIV under SplitM). Exact division on purpose -- see the
 * Layout note. */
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
    uint32_t m, k, n;          // the GEMM as ONE BLOCK sees it: [mBlk, 4H] x [4H, H]
    uint32_t rowsMax, plane;   // per-AIV allocation
    uint32_t aElems, bElems, cElems;
    uint32_t bOff[GATES], l1Bytes;
    uint32_t dh, dc, cprev, ccur, gi, gf, gg, go, tc, t1, t2, t3, msk, ubBytes;

    /* ⚠ `mBlk` is the rows ONE CLUSTER owns, and every on-chip extent below is built from it, not
     * from the batch. Getting blockDim=1 measured first was the point: the persistent kernel at
     * one cluster cost 666 us against the 268 us of per-step launches it replaced, because it used
     * 1 of 36 clusters. Removing launches does not pay if it also removes the machine.
     * ⚠ mBlk MUST divide the batch exactly. A ragged tail would make SplitA's srcStride differ
     * between the full blocks and the last one -- the same parent-vs-child stride confusion that
     * broke ch::SplitB for fp32; the host picks a divisor instead. */
    CH_BOTH Layout(uint32_t bIn, uint32_t hIn, uint32_t tIn, uint32_t mBlk)
        : b(bIn), hid(hIn), steps(tIn), mAll(bIn), m(mBlk), k(GATES * hIn), n(hIn),
          rowsMax(SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk),
          plane((SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk) * hIn)
    {
        // per-gate chunk footprints (K = hid), NOT the full K -- see the header note on tiling
        aElems = ch::CeilDiv(hid, C0F) * ch::CeilAlign(m, ch::CUBE_BLOCK) * C0F;
        bElems = ch::CeilDiv(n, C0F) * ch::CeilAlign(hid, ch::CUBE_BLOCK) * C0F;
        cElems = ch::CeilAlign(m, ch::CUBE_BLOCK) * ch::CeilAlign(n, ch::CUBE_BLOCK);

        ch::Bump l1;
        l1.TakeT<DTYPE>(ch::CeilDiv(k, C0F) * ch::CeilAlign(m, ch::CUBE_BLOCK) * C0F);   // A at 0
        for (uint32_t g = 0; g < GATES; ++g) {
            bOff[g] = l1.TakeT<DTYPE>(bElems);
        }
        l1Bytes = l1.cur;

        ch::Bump ub(ch::CeilAlign(rowsMax * n * sizeof(DTYPE), ch::C0_BYTES));   // cUB sits at 0
        dh = ub.TakeT<DTYPE>(plane);
        dc = ub.TakeT<DTYPE>(plane);
        cprev = ub.TakeT<DTYPE>(plane);
        ccur = ub.TakeT<DTYPE>(plane);
        gi = ub.TakeT<DTYPE>(plane);
        gf = ub.TakeT<DTYPE>(plane);
        gg = ub.TakeT<DTYPE>(plane);
        go = ub.TakeT<DTYPE>(plane);
        tc = ub.TakeT<DTYPE>(plane);
        t1 = ub.TakeT<DTYPE>(plane);
        t2 = ub.TakeT<DTYPE>(plane);
        t3 = ub.TakeT<DTYPE>(plane);
        msk = ub.TakeT<uint8_t>(plane);
        ubBytes = ub.cur;
    }
};

/* The shared L1 A-tile, [B, 4H] NZ. Gate g owns column blocks [g*H/C0F, (g+1)*H/C0F).
 * ⚠ H must be a multiple of C0F or two gates share a column block and the writers collide. */
__aicore__ inline ch::NzLayout ATileLayout(const Layout& L)
{
    return ch::NzLayout(L.m, L.k, C0F, L.m);
}

/* ---------------------------------------------------------------------------------------------
 * Cube half
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void CubeLoop(AscendC::GlobalTensor<DTYPE> wGM, AscendC::LocalTensor<DTYPE> cUB,
                                const Layout& L)
{
    AscendC::LocalTensor<DTYPE> a1(AscendC::TPosition::A1, 0, ch::CeilDiv(L.k, C0F) * ch::CeilAlign(L.m, ch::CUBE_BLOCK) * C0F);
    AscendC::LocalTensor<DTYPE> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<DTYPE> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.cElems);
    const ch::NzLayout aLay = ATileLayout(L);

    /* Hoisted out of the timestep loop: W_hh reaches L1 once for the whole sequence. This is the
     * entire point of the kernel being persistent. Four compact [H,H] NZ tiles, because a gate is
     * a ROW range of [4H,H] and row ranges are not contiguous in NZ. */
    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::LocalTensor<DTYPE> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
        ch::CopyInNd2Nz<DTYPE>(b1, wGM[g * L.hid * L.n], L.hid, L.n, L.n, L.hid);
    }
    sh::WaitMte2ToMte1();

    for (uint32_t s = 0; s < L.steps; ++s) {
        sh::CubeWaitVec();   // dG_t has landed in L1 (and the AIVs are done reading cUB)

        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<DTYPE> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
            ch::SplitA<DTYPE>(a2, a1[aLay.ColBlock(g * L.hid / C0F)], L.m, L.hid);
            ch::SplitB<DTYPE>(b2, b1, L.hid, L.n);
            sh::WaitMte1ToM();
            if (g == 0) {
                ch::MmadPlain(c, a2, b2, L.m, L.n, L.hid);
            } else {
                ch::MmadAccum(c, a2, b2, L.m, L.n, L.hid);
            }
            /* ⚠ The next gate reuses L0A/L0B, so its MTE1 loads must not overtake this Mmad's
             * reads. Without this the last gate silently wins parts of the earlier ones. */
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        sh::WaitMToFix();
        ch::DrainToUB(cUB, c, L.m, L.n, SPLIT);
        sh::CubeSignalVec();
    }
}

/* ---------------------------------------------------------------------------------------------
 * Vector half. Gate order is PyTorch's i, f, g, o; `store` holds them POST-activation.
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void VectorLoop(AscendC::LocalTensor<DTYPE> cUB, const ch::RowStripe& stripe,
                                  uint32_t blockBase,
                                  AscendC::GlobalTensor<DTYPE> gyGM, AscendC::GlobalTensor<DTYPE> ghnGM,
                                  AscendC::GlobalTensor<DTYPE> gcnGM, AscendC::GlobalTensor<DTYPE> cPrevGM,
                                  AscendC::GlobalTensor<DTYPE> cCurGM, AscendC::GlobalTensor<DTYPE> storeGM,
                                  AscendC::GlobalTensor<DTYPE> dgGM, AscendC::GlobalTensor<DTYPE> dh0GM,
                                  AscendC::GlobalTensor<DTYPE> dc0GM, AscendC::GlobalTensor<DTYPE> gcsGM,
                                  AscendC::GlobalTensor<DTYPE> coGM,
                                  uint32_t wantCsGrad, uint32_t haveCo, const Layout& L)
{
    AscendC::LocalTensor<DTYPE> dh(AscendC::TPosition::VECCALC, L.dh, L.plane);
    AscendC::LocalTensor<DTYPE> dc(AscendC::TPosition::VECCALC, L.dc, L.plane);
    AscendC::LocalTensor<DTYPE> cprev(AscendC::TPosition::VECCALC, L.cprev, L.plane);
    AscendC::LocalTensor<DTYPE> ccur(AscendC::TPosition::VECCALC, L.ccur, L.plane);
    AscendC::LocalTensor<DTYPE> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<DTYPE> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<DTYPE> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<DTYPE> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<DTYPE> tc(AscendC::TPosition::VECCALC, L.tc, L.plane);
    AscendC::LocalTensor<DTYPE> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<DTYPE> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<DTYPE> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, L.msk, L.plane);
    AscendC::LocalTensor<DTYPE> a1(AscendC::TPosition::A1, 0, ch::CeilDiv(L.k, C0F) * ch::CeilAlign(L.m, ch::CUBE_BLOCK) * C0F);

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;    // GLOBAL row this AIV starts at
    const uint32_t rowOff = gRow * L.hid;
    const ch::NzLayout aLay = ATileLayout(L);

    /* ⚠ A subcore that owns no rows still has to ride EVERY round: the V2C flag is a barrier and
     * needs both subcores, or the cube waits forever -- measured: a subcore that skips the barrier stalls its partner. */
    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.steps; ++s) {
            sh::VecSignalCube();
            sh::VecWaitCube();
        }
        return;
    }

    // dh and dc are seeded once and then carried in UB for the whole sweep -- no GM round trip.
    AscendC::DataCopy(dh, ghnGM[rowOff], work);
    AscendC::DataCopy(dc, gcnGM[rowOff], work);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t s = 0; s < L.steps; ++s) {
        const uint32_t t = L.steps - 1 - s;            // REVERSE sweep
        const uint32_t gOff = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid;

        AscendC::DataCopy(t1, gyGM[gOff], work);
        /* ⚠ PER-STEP grad on c, distinct from the `gcn` SEED. torch only ever hands a gradient at
         * the far end (`grad_cy`), so dc is seeded once and carried; TF's BlockLSTMGrad instead
         * takes a whole `cs_grad[T,B,H]` and does `dcs_in = carry + cs_grad[t]` every step. That
         * is not expressible through the seed, hence this arm. Loaded HERE, in the same MTE2 group
         * as gy, so it costs one barrier-free extra copy rather than a stall in the middle of the
         * vector chain. `t2` is free until TanhVec below reuses it. */
        if (wantCsGrad != 0) {
            AscendC::DataCopy(t2, gcsGM[gOff], work);
        }
        AscendC::DataCopy(cprev, cPrevGM[gOff], work);
        /* ⚠ STORE-vs-RECOMPUTE, and it is NOT a trade of bandwidth for arithmetic. `c_t` is loaded
         * for exactly one purpose -- feeding the tanh below -- so when the forward already saved
         * `co = tanh(c_t)`, reading it REPLACES the `c_t` load rather than adding to it. Same bytes
         * on MTE2, minus the whole TanhVec. The cost sits on the forward, which then has to write
         * the `co` plane every step; both halves have to be weighed together. */
        if (haveCo != 0) {
            AscendC::DataCopy(tc, coGM[gOff], work);
        } else {
            AscendC::DataCopy(ccur, cCurGM[gOff], work);
        }
        LoadGatePlane(gi, storeGM[sOff], stripe.count, L.hid, 0);
        LoadGatePlane(gf, storeGM[sOff], stripe.count, L.hid, 1);
        LoadGatePlane(gg, storeGM[sOff], stripe.count, L.hid, 2);
        LoadGatePlane(go, storeGM[sOff], stripe.count, L.hid, 3);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Add(dh, dh, t1, work);                       // dh_t = dh_carry + gy[t]
        if (wantCsGrad != 0) {
            AscendC::Add(dc, dc, t2, work);                   // dcs_in = dc_carry + cs_grad[t]
        }
        if (haveCo == 0) {
            vh::TanhVec(tc, ccur, t1, t2, t3, msk, work);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        /* dc_t = dc + dh * o * (1 - tanh(c_t)^2).  Must happen BEFORE `go` is overwritten. */
        AscendC::Mul(t1, tc, tc, work);
        AscendC::Muls(t1, t1, -1.0f, work);
        AscendC::Adds(t1, t1, 1.0f, work);
        AscendC::Mul(t1, t1, go, work);
        AscendC::Mul(t1, t1, dh, work);
        AscendC::Add(dc, dc, t1, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* dGo = dh * tanh(c_t) * o * (1-o)  -- lands in `go`, whose o is dead afterwards. */
        AscendC::Mul(t1, dh, tc, work);
        AscendC::Muls(t2, go, -1.0f, work);
        AscendC::Adds(t2, t2, 1.0f, work);
        AscendC::Mul(t2, t2, go, work);
        AscendC::Mul(go, t1, t2, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* dGg = dc_t * i * (1 - g^2)  -> t1     and     dGi = dc_t * g * i * (1-i)  -> t2.
         * ⚠ Both read i AND g, so neither may be written in place; that is why these two need
         * temporaries while dGo and dGf do not. */
        AscendC::Mul(t1, gg, gg, work);
        AscendC::Muls(t1, t1, -1.0f, work);
        AscendC::Adds(t1, t1, 1.0f, work);
        AscendC::Mul(t1, t1, gi, work);
        AscendC::Mul(t1, t1, dc, work);
        AscendC::Muls(t2, gi, -1.0f, work);
        AscendC::Adds(t2, t2, 1.0f, work);
        AscendC::Mul(t2, t2, gi, work);
        AscendC::Mul(t2, t2, gg, work);
        AscendC::Mul(t2, t2, dc, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* dGf = dc_t * c_prev * f * (1-f) -> t3, then dc_{t-1} = dc_t * f. Order matters: `gf`
         * still has to hold f for the second line. */
        AscendC::Muls(t3, gf, -1.0f, work);
        AscendC::Adds(t3, t3, 1.0f, work);
        AscendC::Mul(t3, t3, gf, work);
        AscendC::Mul(t3, t3, cprev, work);
        AscendC::Mul(t3, t3, dc, work);
        AscendC::Mul(dc, dc, gf, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        // dG_t in gate order i, f, g, o -> t2, t3, t1, go
        StoreGatePlane(dgGM[sOff], t2, stripe.count, L.hid, 0);
        StoreGatePlane(dgGM[sOff], t3, stripe.count, L.hid, 1);
        StoreGatePlane(dgGM[sOff], t1, stripe.count, L.hid, 2);
        StoreGatePlane(dgGM[sOff], go, stripe.count, L.hid, 3);

        /* The SAME stripe the drain handed us -- L1 has no write arbitration, so that identity is
         * the only thing keeping the two AIVs off each other's bytes (ch::RowStripe). */
        vh::FeedbackToL1<DTYPE>(a1, t2, aLay, L.hid, 0 * L.hid / C0F, stripe);
        vh::FeedbackToL1<DTYPE>(a1, t3, aLay, L.hid, 1 * L.hid / C0F, stripe);
        vh::FeedbackToL1<DTYPE>(a1, t1, aLay, L.hid, 2 * L.hid / C0F, stripe);
        vh::FeedbackToL1<DTYPE>(a1, go, aLay, L.hid, 3 * L.hid / C0F, stripe);

        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(dh, cUB, work);   // dh for the next (earlier) timestep
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // After the last round dh holds dG_0 @ W_hh (= grad of h0) and dc holds grad of c0.
    AscendC::DataCopy(dh0GM[rowOff], dh, work);
    AscendC::DataCopy(dc0GM[rowOff], dc, work);
}

/* ------------------------------------------------------------------------------------------- */

#ifndef BWD_LOOP_NO_ENTRY
__global__ __mix__(1, 2) void lstm_bwd_loop_raw(__gm__ uint8_t* gy, __gm__ uint8_t* ghn,
                                                __gm__ uint8_t* gcn, __gm__ uint8_t* cPrev,
                                                __gm__ uint8_t* cCur, __gm__ uint8_t* store,
                                                __gm__ uint8_t* w, __gm__ uint8_t* dg,
                                                __gm__ uint8_t* dh0, __gm__ uint8_t* dc0,
                                                __gm__ uint8_t* gcs, __gm__ uint8_t* co,
                                                uint32_t bSz, uint32_t hSz,
                                                uint32_t tSz, uint32_t mBlk, uint32_t wantCsGrad,
                                                uint32_t haveCo)
{
    const Layout L(bSz, hSz, tSz, mBlk);
    AscendC::InitSocState();

    /* ⚠ Ascend 950PR core-index convention, NOT the A2 one. On Ascend 950PR an AIV's GetBlockIdx() is ALREADY the flat
     * subcore index, so the A2 idiom blockIdx*subBlockNum + subBlockIdx yields {0,3,4,7,...} and
     * half the clusters silently process nothing measured on this part. */
    /* ⚠ ASCEND_IS_AIV expands to `constexpr(g_coreType == AscendC::AIV)`, so it is ONLY usable as
     * `if ASCEND_IS_AIV`. Writing `ASCEND_IS_AIV ? a : b` does not compile. */
    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * mBlk;
    if (blockBase >= bSz) {
        return;   // no rows: this cluster shares no flag with any other, so leaving is safe
    }

    AscendC::GlobalTensor<DTYPE> gyGM, ghnGM, gcnGM, cPrevGM, cCurGM, storeGM, wGM, dgGM, dh0GM,
        dc0GM, gcsGM, coGM;
    gyGM.SetGlobalBuffer((__gm__ DTYPE*)gy);
    ghnGM.SetGlobalBuffer((__gm__ DTYPE*)ghn);
    gcnGM.SetGlobalBuffer((__gm__ DTYPE*)gcn);
    cPrevGM.SetGlobalBuffer((__gm__ DTYPE*)cPrev);
    cCurGM.SetGlobalBuffer((__gm__ DTYPE*)cCur);
    storeGM.SetGlobalBuffer((__gm__ DTYPE*)store);
    wGM.SetGlobalBuffer((__gm__ DTYPE*)w);
    dgGM.SetGlobalBuffer((__gm__ DTYPE*)dg);
    dh0GM.SetGlobalBuffer((__gm__ DTYPE*)dh0);
    dc0GM.SetGlobalBuffer((__gm__ DTYPE*)dc0);
    gcsGM.SetGlobalBuffer((__gm__ DTYPE*)gcs);
    coGM.SetGlobalBuffer((__gm__ DTYPE*)co);

    AscendC::LocalTensor<DTYPE> cUB(AscendC::TPosition::VECOUT, 0, L.rowsMax * L.n);

    if ASCEND_IS_AIC {
        CubeLoop(wGM, cUB, L);
    }
    if ASCEND_IS_AIV {
        VectorLoop(cUB, ch::DrainStripe(L.m, SPLIT, AscendC::GetSubBlockIdx()), blockBase, gyGM,
                   ghnGM, gcnGM, cPrevGM, cCurGM, storeGM, dgGM, dh0GM, dc0GM, gcsGM, coGM,
                   wantCsGrad, haveCo, L);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif  // BWD_LOOP_NO_ENTRY

/* blstm_grad_impl.h -- the three phases of BlockLstmGradV2, device side.
 *
 *   A  reverse recurrence     dG[t] per step; the dh / dcs carries; db accumulated in UB
 *   B  dX = dG @ w[0:I]^T     per-row, no reduction
 *   C  dW += xh^T @ dG        ⚠ the ONE cross-cluster reduction -- GM atomic add
 *
 * ⚠⚠ ALL THREE ARE PARTITIONED ON BATCH ROWS, so there is no grid barrier anywhere. Phase A's
 * recurrence is per-row by construction; phase B's `dX[t,b,:]` depends only on `dG[t,b,:]`; phase C
 * reduces over (t, b) and therefore DOES cross clusters -- which is why it, and only it, ends in an
 * atomic add rather than a plain store.
 *
 * ⚠ THE OPERATOR IS NOT DETERMINISTIC AND MUST NOT BE CALLED SO. Atomic add fixes no summation
 * order, so dW and db move in their last bits run to run (measured ~1.9e-06 absolute / 3.6e-07
 * relative, i.e. the same order as fp32 reduction itself). Floating-point addition is not
 * associative; this is normal. What would be wrong is a caller building an equivalence check on a
 * determinism claim we never made.
 *
 * ⚠⚠ w_grad AND b_grad MUST BE ZERO ON ENTRY. They are accumulated into, not written. The host
 * allocates them zeroed; a kernel-side zeroing pass would need a grid barrier between the zeroing
 * and the first atomic, which is exactly the thing this design does not have.
 *
 * THE HANDSHAKE IS ONE SHAPE, USED IN ALL THREE PHASES
 *   AIC   CubeWaitVec  -> compute -> drain L0C->UB -> CubeSignalVec
 *   AIV   (prepare)    -> VecSignalCube -> VecWaitCube -> consume UB
 * ⚠ V2C is a BARRIER, not a counter: BOTH AIVs must set and the cube consumes the round exactly
 * once. A subcore that owns no rows still has to ride every round or its partner stalls.
 *
 * Compile with -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert AIC:AIV == 2,
 * i.e. they are part of BEING a __mix__(1,2) kernel, not a tuning knob.
 */


namespace blg {

/* C0K -- the fractal width IN ELEMENTS for the ACTUAL dtype (16 at fp16, 8 at fp32).
 * ⚠ This is NOT blg::C0F: C0F (=8) is the BUDGET granularity, kept dtype-blind because an
 * extent padded to 16 has identical 8-granular and 16-granular element counts. ADDRESSING --
 * every NzLayout, ColBlock index and NZ row offset -- must use the real fractal width or the
 * fp16 TU reads the wrong bytes while still passing every budget check. */
static constexpr uint32_t C0K = ch::C0_BYTES / sizeof(DTYPE);

/* One [rows, H] plane of a gate-minor [rows, 4H] block in GM. Same pair as the torch-side backward
 * uses; a strided DataCopy rather than a contiguous load plus a gather, because the interleaved
 * staging buffer would cost four planes in and four out and the UB budget has no room for eight. */
__aicore__ inline void StoreGatePlane(const AscendC::GlobalTensor<DTYPE>& gm,
                                      const AscendC::LocalTensor<DTYPE>& src, uint32_t rows,
                                      uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(hid * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = (uint16_t)((GATES * hid - hid) * sizeof(DTYPE) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm[g * hid], src, cp);
}

/* The shared L1 A-tile of phase A: [mBlk, 4H] NZ, gate g owning column blocks [gH/c0, (g+1)H/c0).
 * ⚠ H must be a multiple of c0 or two gates share a column block and their writers collide. */
__aicore__ inline ch::NzLayout RecATile(const Layout& L)
{
    return ch::NzLayout(L.mBlk, L.n4, C0K, L.mBlk);
}
/* ⚠ Parameterised by the CHUNK's row count, not the allocation's: see the note at phase C's
 * SplitA. mNow < mX whenever tChunkX does not divide seqLenMax, and the mismatch is silent. */
__aicore__ inline ch::NzLayout DxATile(uint32_t mNow, const Layout& L)
{
    return ch::NzLayout(mNow, L.n4, C0K, mNow);
}

/* =============================================================================================
 * Phase A -- the reverse recurrence.
 * =========================================================================================== */

/* ⚠ B IS TF's OWN `w[I:]`, READ AS [N=H, K=H] PER GATE -- NOT a transposed copy of it.
 * The recurrence needs `dh[b,h] = sum_n dG[b,n] * w[I+h, n]`, whose B operand is the TRANSPOSE of
 * the [H, 4H] block TF hands us. `ch::SplitBFromNK` takes that transpose inside the L1 -> L0B move,
 * so `w` is read where it lies and no workspace copy exists to go stale. */
__aicore__ inline void RecCube(AscendC::GlobalTensor<DTYPE> wGM, AscendC::LocalTensor<DTYPE> cUB,
                               const Layout& L, uint32_t gateOrder)
{
    (void)gateOrder;
    AscendC::LocalTensor<DTYPE> a1(AscendC::TPosition::A1, 0, L.recA1);
    AscendC::LocalTensor<DTYPE> a2(AscendC::TPosition::A2, 0, L.recA2);
    AscendC::LocalTensor<DTYPE> b2(AscendC::TPosition::B2, 0, L.recB);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.recC);
    const ch::NzLayout aLay = RecATile(L);
    const uint32_t wHhBase = L.in * L.n4;

    // dG is stored in our internal order [i, f, g, o].
    // w's columns follow gate_order: IFCO=[i,f,g,o] (identity), ICFO=[i,g,f,o] (swap 1,2).
    // So when reading w's column for gate g, map to w's physical column:
    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::LocalTensor<DTYPE> b1(AscendC::TPosition::B1, L.recBOff[g], L.recB);
        ch::CopyInNd2Nz<DTYPE>(b1, wGM[wHhBase + gCol[g] * L.hid], L.hid, L.hid, L.n4, L.hid);
    }
    sh::WaitMte2ToMte1();

    for (uint32_t s = 0; s < L.seqMax; ++s) {
        sh::CubeWaitVec();   // dG_t has landed in L1 (and the AIVs are done reading cUB)
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<DTYPE> b1(AscendC::TPosition::B1, L.recBOff[g], L.recB);
            ch::SplitA<DTYPE>(a2, a1[aLay.ColBlock(g * L.hid / C0K)], L.mBlk, L.hid);
            ch::SplitBFromNK<DTYPE>(b2, b1, L.hid, L.hid);
            sh::WaitMte1ToM();
            if (g == 0) {
                ch::MmadPlain(c, a2, b2, L.mBlk, L.hid, L.hid);
            } else {
                ch::MmadAccum(c, a2, b2, L.mBlk, L.hid, L.hid);
            }
            /* The next gate reuses L0A/L0B, so its MTE1 loads must not overtake this Mmad's reads.
             * Without this the last gate silently wins parts of the earlier ones. */
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        sh::WaitMToFix();
        ch::DrainToUB(cUB, c, L.mBlk, L.hid, SPLIT);
        sh::CubeSignalVec();
    }
}

/* The equations, upstream's numbering (lstm_ops.h, BlockLSTMBprop::operator()):
 *   (B1) do  = o*(1-o)*dh*co               (B2) dcs = (1-co*co)*dh*o + dcs_in
 *   (B4) dci = (1-ci*ci)*dcs*i             (B5) df  = f*(1-f)*dcs*cs_prev
 *   (B6) di  = i*(1-i)*dcs*ci              (B8) dcs_carry = dcs*f
 *   (B14) b_grad += sum over t and b of dgates
 *
 * ⚠ NO cell_clip DERIVATIVE, AND THAT IS CORRECT. Upstream's grad op reads only `use_peephole`; the
 * forward clip is treated as an identity and gradients flow unattenuated where cs saturated. That
 * is an inconsistency in TF itself, and reproducing it is the point -- do not "complete" it.
 *
 * ⚠ dh AND dcs ARE SEEDED AT ZERO, NOT FROM THE LAST STEP'S GRADIENT. TF adds the external
 * gradient INSIDE the loop every step (`dh = carry + h_grad[t]`); the final step is not a special
 * case. Seeding from `h_grad[T-1]` instead would double-count it.
 */
__aicore__ inline void RecVector(AscendC::LocalTensor<DTYPE> cUB, const ch::RowStripe& stripe,
                                 uint32_t blockBase, AscendC::GlobalTensor<DTYPE> fiGM,
                                 AscendC::GlobalTensor<DTYPE> fcsGM, AscendC::GlobalTensor<DTYPE> ffGM,
                                 AscendC::GlobalTensor<DTYPE> foGM, AscendC::GlobalTensor<DTYPE> fciGM,
                                 AscendC::GlobalTensor<DTYPE> fcoGM, AscendC::GlobalTensor<DTYPE> csPrevGM,
                                 AscendC::GlobalTensor<DTYPE> csGradGM, AscendC::GlobalTensor<DTYPE> hGradGM,
                                 AscendC::GlobalTensor<DTYPE> dgGM, AscendC::GlobalTensor<DTYPE> oCspGM,
                                 AscendC::GlobalTensor<DTYPE> oHpGM, const Layout& L,
                                 AscendC::GlobalTensor<DTYPE> wciGM, AscendC::GlobalTensor<DTYPE> wcfGM,
                                 AscendC::GlobalTensor<DTYPE> wcoGM,
                                 AscendC::GlobalTensor<DTYPE> oWciG, AscendC::GlobalTensor<DTYPE> oWcfG,
                                 AscendC::GlobalTensor<DTYPE> oWcoG,
                                 uint32_t usePeephole, uint32_t gateOrder, uint32_t hidReal)
{
    AscendC::LocalTensor<DTYPE> dbAcc(AscendC::TPosition::VECCALC, L.db, L.n4);
    AscendC::LocalTensor<DTYPE> dh(AscendC::TPosition::VECCALC, L.dh, L.plane);
    AscendC::LocalTensor<DTYPE> dc(AscendC::TPosition::VECCALC, L.dc, L.plane);
    AscendC::LocalTensor<DTYPE> cprev(AscendC::TPosition::VECCALC, L.cprev, L.plane);
    AscendC::LocalTensor<DTYPE> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<DTYPE> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<DTYPE> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<DTYPE> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<DTYPE> gco(AscendC::TPosition::VECCALC, L.gco, L.plane);
    AscendC::LocalTensor<DTYPE> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<DTYPE> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<DTYPE> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<DTYPE> dwciAcc(AscendC::TPosition::VECCALC, L.dwci, L.hid);
    AscendC::LocalTensor<DTYPE> dwcfAcc(AscendC::TPosition::VECCALC, L.dwcf, L.hid);
    AscendC::LocalTensor<DTYPE> dwcoAcc(AscendC::TPosition::VECCALC, L.dwco, L.hid);
    AscendC::LocalTensor<DTYPE> wciUB(AscendC::TPosition::VECCALC, L.wciUB, L.hid);
    AscendC::LocalTensor<DTYPE> wcfUB(AscendC::TPosition::VECCALC, L.wcfUB, L.hid);
    AscendC::LocalTensor<DTYPE> wcoUB(AscendC::TPosition::VECCALC, L.wcoUB, L.hid);
    AscendC::LocalTensor<DTYPE> a1(AscendC::TPosition::A1, 0, L.recA1);

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;
    const ch::NzLayout aLay = RecATile(L);

    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.seqMax; ++s) {
            sh::VecSignalCube();
            sh::VecWaitCube();
        }
        return;
    }

    AscendC::Duplicate<DTYPE>(dh, static_cast<DTYPE>(0), work);
    AscendC::Duplicate<DTYPE>(dc, static_cast<DTYPE>(0), work);
    if (usePeephole) {
        AscendC::DataCopy(wciUB, wciGM, L.hid);
        AscendC::DataCopy(wcfUB, wcfGM, L.hid);
        AscendC::DataCopy(wcoUB, wcoGM, L.hid);
        AscendC::Duplicate<DTYPE>(dwciAcc, static_cast<DTYPE>(0), L.hid);
        AscendC::Duplicate<DTYPE>(dwcfAcc, static_cast<DTYPE>(0), L.hid);
        AscendC::Duplicate<DTYPE>(dwcoAcc, static_cast<DTYPE>(0), L.hid);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t s = 0; s < L.seqMax; ++s) {
        const uint32_t t = L.seqMax - 1 - s;                     // REVERSE sweep
        const uint32_t gOff = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid;

        AscendC::DataCopy(gi, fiGM[gOff], work);
        AscendC::DataCopy(gf, ffGM[gOff], work);
        AscendC::DataCopy(gg, fciGM[gOff], work);
        AscendC::DataCopy(go, foGM[gOff], work);
        AscendC::DataCopy(gco, fcoGM[gOff], work);
        /* cs_{t-1}: the `cs_prev` input at t == 0, the saved `cs` plane afterwards. */
        if (t == 0) {
            AscendC::DataCopy(cprev, csPrevGM[gRow * L.hid], work);
        } else {
            AscendC::DataCopy(cprev, fcsGM[((t - 1) * L.mAll + gRow) * L.hid], work);
        }
        AscendC::DataCopy(t1, hGradGM[gOff], work);
        AscendC::DataCopy(t2, csGradGM[gOff], work);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Add(dh, dh, t1, work);                          // dh   = carry + h_grad[t]
        AscendC::Add(dc, dc, t2, work);                          // dcs  = carry + cs_grad[t]
        AscendC::PipeBarrier<PIPE_ALL>();

        /* (B2) dcs += (1 - co^2) * dh * o.  ⚠ BEFORE `go` is overwritten by (B1).
         * (1-co^2) = (1-co)*(1+co) — avoids catastrophic cancellation when co≈±1
         * (i.e. when |cell state| is large, tanh saturates and co*co rounds to 1.0f). */
        AscendC::Adds(t1, gco, -1.0f, work);
        AscendC::Muls(t1, t1, -1.0f, work);          // t1 = 1 - co
        AscendC::Adds(t2, gco, 1.0f, work);           // t2 = 1 + co
        AscendC::Mul(t1, t1, t2, work);               // t1 = (1-co)*(1+co)
        AscendC::Mul(t1, t1, go, work);
        AscendC::Mul(t1, t1, dh, work);
        AscendC::Add(dc, dc, t1, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* (B1) dO = dh * co * o * (1-o) -> `go`, whose o is dead afterwards. */
        AscendC::Mul(t1, dh, gco, work);
        AscendC::Muls(t2, go, -1.0f, work);
        AscendC::Adds(t2, t2, 1.0f, work);
        AscendC::Mul(t2, t2, go, work);
        AscendC::Mul(go, t1, t2, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* Peephole feedback from output gate: dcs += wco*do.
         * MUST come before B4/B6 (chain rule: do depends on c_t).
         * Broadcast wco to full plane via t1 (dead after B1, B4 will overwrite).
         * ⚠ Do NOT use gg — it holds ci values needed by B4/B6. */
        if (usePeephole) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::DataCopy(t1[r * L.hid], wcoUB, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(gco, t1, go, work);
            AscendC::Add(dc, dc, gco, work);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* (B4) dci -> t1  and  (B6) di -> t2. ⚠ Both read i AND ci, so neither may be written in
         * place -- which is why these two need temporaries while dO and df do not.
         * (1-ci^2) = (1-ci)*(1+ci) — same cancellation fix as (B2). */
        AscendC::Adds(t1, gg, -1.0f, work);
        AscendC::Muls(t1, t1, -1.0f, work);          // t1 = 1 - ci
        AscendC::Adds(t3, gg, 1.0f, work);            // t3 = 1 + ci  (t3 is dead here)
        AscendC::Mul(t1, t1, t3, work);               // t1 = (1-ci)*(1+ci)
        AscendC::Mul(t1, t1, gi, work);
        AscendC::Mul(t1, t1, dc, work);
        AscendC::Muls(t2, gi, -1.0f, work);
        AscendC::Adds(t2, t2, 1.0f, work);
        AscendC::Mul(t2, t2, gi, work);
        AscendC::Mul(t2, t2, gg, work);
        AscendC::Mul(t2, t2, dc, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* (B5) df -> t3, then (B8) dcs_carry = dcs * f. Order matters: `gf` must still hold f. */
        AscendC::Muls(t3, gf, -1.0f, work);
        AscendC::Adds(t3, t3, 1.0f, work);
        AscendC::Mul(t3, t3, gf, work);
        AscendC::Mul(t3, t3, cprev, work);
        AscendC::Mul(t3, t3, dc, work);

        AscendC::Mul(dc, dc, gf, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* Peephole feedback from input/forget gates: dcs_carry += wci*di + wcf*df.
         * This is a correction to the CARRY (after B8), not to dc itself.
         * wco*do was already added before B4/B6 (it affects dci/di/df computation).
         * Broadcast wci/wcf to full plane via gg (dead after B4/B6, reloaded for c_t later). */
        if (usePeephole) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::DataCopy(gg[r * L.hid], wciUB, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(gco, gg, t2, work);
            AscendC::Add(dc, dc, gco, work);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::DataCopy(gg[r * L.hid], wcfUB, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(gco, gg, t3, work);
            AscendC::Add(dc, dc, gco, work);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* Peephole gradient accumulation: dwci += di*c_prev, dwcf += df*c_prev, dwco += do*c_t.
         * di=t2, df=t3, do=go. c_t (cell state value) = fcsGM[t].
         * Must be BEFORE FeedbackToL1 overwrites t2/t3/go.
         * ⚠ Use gi for c_t load (gi is dead after B4/B6). Do NOT use t1 — it holds dci. */
        if (usePeephole) {
            AscendC::DataCopy(gg, fcsGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::Mul(gco, t2[r * L.hid], cprev[r * L.hid], L.hid);
                AscendC::Add(dwciAcc, dwciAcc, gco, L.hid);
                AscendC::Mul(gco, t3[r * L.hid], cprev[r * L.hid], L.hid);
                AscendC::Add(dwcfAcc, dwcfAcc, gco, L.hid);
                AscendC::Mul(gco, go[r * L.hid], gg[r * L.hid], L.hid);
                AscendC::Add(dwcoAcc, dwcoAcc, gco, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* dG_t in our internal order I F G O -> t2, t3, t1, go.
         * w's columns follow the same gate_order, so the cube's B-side read
         * at g*H matches dG's slot g by construction. */
        StoreGatePlane(dgGM[sOff], t2, stripe.count, L.hid, 0);
        StoreGatePlane(dgGM[sOff], t3, stripe.count, L.hid, 1);
        StoreGatePlane(dgGM[sOff], t1, stripe.count, L.hid, 2);
        StoreGatePlane(dgGM[sOff], go, stripe.count, L.hid, 3);

        /* (B14) db += sum over rows, accumulated in UB for the whole sweep and flushed ONCE at the
         * end. A per-step atomic add would be 4*T*blockDim round trips for the same answer. */
        for (uint32_t r = 0; r < stripe.count; ++r) {
            AscendC::Add(dbAcc[0 * L.hid], dbAcc[0 * L.hid], t2[r * L.hid], L.hid);
            AscendC::Add(dbAcc[1 * L.hid], dbAcc[1 * L.hid], t3[r * L.hid], L.hid);
            AscendC::Add(dbAcc[2 * L.hid], dbAcc[2 * L.hid], t1[r * L.hid], L.hid);
            AscendC::Add(dbAcc[3 * L.hid], dbAcc[3 * L.hid], go[r * L.hid], L.hid);
        }

        /* The SAME stripe the drain handed us -- L1 has no write arbitration, so that identity is
         * the only thing keeping the two AIVs off each other's bytes. */
        vh::FeedbackToL1<DTYPE>(a1, t2, aLay, L.hid, 0 * L.hid / C0K, stripe);
        vh::FeedbackToL1<DTYPE>(a1, t3, aLay, L.hid, 1 * L.hid / C0K, stripe);
        vh::FeedbackToL1<DTYPE>(a1, t1, aLay, L.hid, 2 * L.hid / C0K, stripe);
        vh::FeedbackToL1<DTYPE>(a1, go, aLay, L.hid, 3 * L.hid / C0K, stripe);

        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(dh, cUB, work);   // dh for the next (earlier) timestep
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /* h_prev_grad / cs_prev_grad keep the REAL H in GM: one byte-granular burst per row,
     * slicing the padded UB plane down to hidReal elements. */
    for (uint32_t r = 0; r < stripe.count; ++r) {
        AscendC::DataCopyExtParams po;
        po.blockCount = 1;
        po.blockLen = hidReal * sizeof(DTYPE);
        po.srcStride = 0;
        po.dstStride = 0;
        AscendC::DataCopyPad(oHpGM[(gRow + r) * hidReal], dh[r * L.hid], po);
        AscendC::DataCopyPad(oCspGM[(gRow + r) * hidReal], dc[r * L.hid], po);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    /* Write peephole gradient partials to workspace (deterministic reduction after SyncAll). */
    if (usePeephole) {
        AscendC::DataCopy(oWciG, dwciAcc, L.hid);
        AscendC::DataCopy(oWcfG, dwcfAcc, L.hid);
        AscendC::DataCopy(oWcoG, dwcoAcc, L.hid);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    /* ⚠ FLUSH ON THE PRODUCER, for the buffer this core WROTE. Phases B and C re-read dG from the
     * CUBE's MTE2, and the cube's tiles do not follow this AIV's row split. Doing this on the
     * consumer instead has been measured, repeatedly, to be worse than doing nothing. */
    AscendC::DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dgGM);
}

/* =============================================================================================
 * Phase B -- dX[t, b, :] = dG[t, b, :] @ w[0:I]^T
 *
 * ⚠ B IS `w[0:I]` READ AS [N=I, K=4H]. TF's fused weight is already in exactly the layout the
 * transposing-free loader wants; `ch::SplitBFromNK` does the rest. K is blocked BY GATE, so the
 * four B tiles of one i-chunk stay resident across the entire time loop.
 *
 * ⚠ A's rows are (t, r) flattened T-MAJOR -- row = (t - t0)*mBlk + r. The forward's projection uses
 * the opposite order for a reason that does not apply here (it needs its Fixpipe M split to line up
 * with the recurrence's row split), and t-major has the property that a SHORT LAST CHUNK leaves no
 * holes -- so tChunk need not divide T.
 * =========================================================================================== */
__aicore__ inline void DxCube(AscendC::GlobalTensor<DTYPE> wGM, AscendC::GlobalTensor<DTYPE> dgGM,
                              uint32_t blockBase, const Layout& L, uint32_t gateOrder)
{
    (void)gateOrder;
    AscendC::LocalTensor<DTYPE> a1(AscendC::TPosition::A1, 0, L.dxA1);
    AscendC::LocalTensor<DTYPE> a2(AscendC::TPosition::A2, 0, L.dxA2);
    AscendC::LocalTensor<DTYPE> b2(AscendC::TPosition::B2, 0, L.dxB);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.dxC);
    AscendC::LocalTensor<DTYPE> cub(AscendC::TPosition::VECOUT, L.dxCub, L.rowsMaxX * L.iChunk);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    for (uint32_t i0 = 0; i0 < L.in; i0 += L.iChunk) {
        const uint32_t iSz = (L.in - i0 < L.iChunk) ? (L.in - i0) : L.iChunk;
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<DTYPE> b1(AscendC::TPosition::B1, L.dxBOff[g], L.dxB);
            ch::CopyInNd2Nz<DTYPE>(b1, wGM[i0 * L.n4 + gCol[g] * L.hid], iSz, L.hid, L.n4, L.iChunk);
        }
        sh::WaitMte2ToMte1();

        for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcX) {
            const uint32_t tc = (L.seqMax - t0 < L.tcX) ? (L.seqMax - t0) : L.tcX;
            const uint32_t mNow = tc * L.mBlk;
            /* ⚠⚠ THE WAIT COMES BEFORE THE A-TILE LOAD, NOT BEFORE THE DRAIN. `dG` is written by
             * the AIVs, so the cube's MTE2 read of it must be ordered against them -- putting the
             * wait next to the drain (where the only hazard is the UB tile) would let the very
             * first A-tile load race the tail of phase A. One round covers both: the AIVs signal
             * only after flushing dG AND after finishing the previous drained tile. */
            sh::CubeWaitVec();
            for (uint32_t t = 0; t < tc; ++t) {
                /* ⚠ THE ROW OFFSET IS IN ELEMENTS AND ONE NZ ROW IS c0 OF THEM. Writing
                 * `t * mBlk` here (a row count used as an element offset) folds every chunk onto
                 * the first 1/c0 of its slot: it builds, it runs, and dX is wrong by O(1). */
                ch::CopyInNd2Nz<DTYPE>(a1[t * L.mBlk * C0K],
                                       dgGM[((t0 + t) * L.mAll + blockBase) * L.n4], L.mBlk, L.n4,
                                       L.n4, mNow);
            }
            sh::WaitMte2ToMte1();
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::LocalTensor<DTYPE> b1(AscendC::TPosition::B1, L.dxBOff[g], L.dxB);
                /* ⚠ mNow on ALL THREE of: the tile's parent extent above, SplitA, and Mmad. */
                ch::SplitA<DTYPE>(a2, a1[DxATile(mNow, L).ColBlock(g * L.hid / C0K)], mNow, L.hid);
                ch::SplitBFromNK<DTYPE>(b2, b1, iSz, L.hid);
                sh::WaitMte1ToM();
                if (g == 0) {
                    ch::MmadPlain(c, a2, b2, mNow, iSz, L.hid);
                } else {
                    ch::MmadAccum(c, a2, b2, mNow, iSz, L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            sh::WaitMToFix();
            ch::DrainToUB(cub, c, mNow, iSz, SPLIT);
            sh::CubeSignalVec();
        }
    }
}

__aicore__ inline void DxVector(AscendC::GlobalTensor<DTYPE> oXGM, uint32_t blockBase,
                                uint32_t subIdx, const Layout& L, uint32_t iReal)
{
    AscendC::LocalTensor<DTYPE> cub(AscendC::TPosition::VECOUT, L.dxCub, L.rowsMaxX * L.iChunk);

    for (uint32_t i0 = 0; i0 < L.in; i0 += L.iChunk) {
        const uint32_t iSz = (L.in - i0 < L.iChunk) ? (L.in - i0) : L.iChunk;
        for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcX) {
            const uint32_t tc = (L.seqMax - t0 < L.tcX) ? (L.seqMax - t0) : L.tcX;
            const uint32_t mNow = tc * L.mBlk;
            const ch::RowStripe st = ch::DrainStripe(mNow, SPLIT, subIdx);
            sh::VecSignalCube();
            sh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < st.count; ++r) {
                const uint32_t row = st.base + r;             // (t, rr) flattened, t-major
                const uint32_t t = row / L.mBlk;
                const uint32_t rr = row % L.mBlk;
                if (t >= tc) {
                    continue;                                 // L0C padding at odd mNow
                }
                /* x_grad keeps the REAL I: byte-granular burst, columns clamped to the
                 * real extent (the last i-chunk may reach into pad columns). */
                const uint32_t len = (i0 + iSz <= iReal) ? iSz : (iReal > i0 ? (iReal - i0) : 0);
                if (len == 0) {
                    continue;
                }
                AscendC::DataCopyExtParams px;
                px.blockCount = 1;
                px.blockLen = len * sizeof(DTYPE);
                px.srcStride = 0;
                px.dstStride = 0;
                AscendC::DataCopyPad(oXGM[((t0 + t) * L.mAll + blockBase + rr) * iReal + i0],
                                    cub[r * iSz], px);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}


/* xhT[j][t*mBlk + r] = xh[t, base+r][j], for the rows THIS AIV owns. Written once, after phase A.
 *
 * ⚠ THE GATHER IS SCALAR, IN UB, AND THAT IS THE CHEAP PART. Only whole runs of `count` floats
 * cross to GM. The first instinct -- one `DataCopy` per element -- moves ZERO BYTES: DataCopy
 * truncates to floor(count*sizeof(T)/32)*32, so a 4-byte transfer is silently a no-op. Anything
 * whose length comes from a user shape goes through DataCopyPad, which takes an exact BYTE count.
 *
 * ⚠ A strided DataCopyPad cannot replace the gather either: its source stride counts 32-BYTE
 * blocks, and the source pitch here is `I` floats, which is not a whole number of them in general.
 */
__aicore__ inline void BuildXhT(AscendC::GlobalTensor<DTYPE> xGM, AscendC::GlobalTensor<DTYPE> hPrevGM,
                                AscendC::GlobalTensor<DTYPE> fhGM, AscendC::GlobalTensor<DTYPE> xhTGM,
                                const ch::RowStripe& stripe, uint32_t blockBase, const Layout& L)
{
    if (stripe.count == 0) {
        return;
    }
    AscendC::LocalTensor<DTYPE> tmp(AscendC::TPosition::VECCALC, L.xtmp,
                                    L.rowsMax * Max2(L.in, L.hid));
    AscendC::LocalTensor<DTYPE> gat(AscendC::TPosition::VECCALC, L.xgat, L.rowsMax);
    const uint32_t gRow = blockBase + stripe.base;

    AscendC::DataCopyExtParams cp;
    cp.blockCount = 1;
    cp.blockLen = (uint32_t)(stripe.count * sizeof(DTYPE));   // exact bytes, not 32B multiples
    cp.srcStride = 0;
    cp.dstStride = 0;

    for (uint32_t t = 0; t < L.seqMax; ++t) {
        AscendC::DataCopy(tmp, xGM[(t * L.mAll + gRow) * L.in], stripe.count * L.in);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = 0; j < L.in; ++j) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                gat.SetValue(r, tmp.GetValue(r * L.in + j));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(xhTGM[j * L.kTot + t * L.mBlk + stripe.base], gat, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        /* h_{t-1}: the `h_prev` INPUT at t == 0, the forward's saved `h` plane afterwards. */
        if (t == 0) {
            AscendC::DataCopy(tmp, hPrevGM[gRow * L.hid], stripe.count * L.hid);
        } else {
            AscendC::DataCopy(tmp, fhGM[((t - 1) * L.mAll + gRow) * L.hid], stripe.count * L.hid);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = 0; j < L.hid; ++j) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                gat.SetValue(r, tmp.GetValue(r * L.hid + j));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(xhTGM[(L.in + j) * L.kTot + t * L.mBlk + stripe.base], gat, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    /* ⚠ Flush on the PRODUCER, for the buffer this core wrote -- the cube reads it next, and its
     * tiles do not follow this AIV's row split. */
    AscendC::DataCacheCleanAndInvalid<DTYPE, AscendC::CacheLine::ENTIRE_DATA_CACHE>(xhTGM);
}

/* =============================================================================================
 * Phase C -- dW[j, n] += sum over (t, b) of xh[t,b,j] * dG[t,b,n]
 *
 * ⚠⚠ THE A SIDE IS THE TRANSPOSED ONE, AND IT HAS TO BE MATERIALISED. Mmad's A operand must come
 * from an L1 tile that is the NZ image of [M, K], and both candidates (xh and dG) are stored
 * [K, ...]. The mirror of `ch::SplitBFromNK` -- LoadDataWithTranspose into L0A -- DOES NOT EXIST on
 * this part; it leaves L0A untouched and the Mmad silently multiplies the previous launch's tile.
 * So `BuildXhT` below writes xh^T into workspace and the A side is then an ordinary straight load.
 * ⚠ The slice is PER CLUSTER and its k axis is (t, b) with b restricted to this cluster's rows, so
 * consecutive timesteps are CONTIGUOUS in it. A global [I+H, T*B] buffer would put mBlk-wide runs
 * B apart, and mBlk < c0 would then straddle NZ column blocks -- the tile could not be loaded at
 * all. Same total bytes either way.
 *
 * ⚠ K IS THE FLATTENED (t, b) AXIS. The reduction over time happens inside the cube's K loop --
 * there is no per-timestep accumulator, and none would fit: a resident [I+H, 4H] L0C tile is 512 KB
 * at I=H=128 against L0C's 256 KB.
 *
 * ⚠ THE TWO HALVES OF `w` TAKE DIFFERENT A SOURCES. Rows [0, I) pair with `x`; rows [I, I+H) pair
 * with `h_{t-1}`, which is the `h_prev` INPUT at t == 0 and the saved `h` plane afterwards. There
 * is no concatenated `xh` buffer anywhere, and there does not need to be -- the halves are two
 * independent GEMMs over the same B operand.
 * =========================================================================================== */
__aicore__ inline void DwCube(AscendC::GlobalTensor<DTYPE> xhTGM, AscendC::GlobalTensor<DTYPE> dgGM,
                              uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<DTYPE> a1(AscendC::TPosition::A1, 0, L.dwA1);
    AscendC::LocalTensor<DTYPE> b1(AscendC::TPosition::B1, L.dwBOff, L.dwB1);
    AscendC::LocalTensor<DTYPE> a2(AscendC::TPosition::A2, 0, L.dwA2);
    AscendC::LocalTensor<DTYPE> b2(AscendC::TPosition::B2, 0, L.dwB2);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.dwC);
    AscendC::LocalTensor<DTYPE> cub(AscendC::TPosition::VECOUT, L.dwCub,
                                    ch::CeilDiv(L.jChunk, 2) * L.hid);

    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        for (uint32_t j0 = 0; j0 < jTot; j0 += L.jChunk) {
            const uint32_t jSz = (jTot - j0 < L.jChunk) ? (jTot - j0) : L.jChunk;
            for (uint32_t g = 0; g < GATES; ++g) {
                bool first = true;
                /* ⚠ THE WAIT OPENS THE ROUND, before the A tile is read: xh^T is written by the
                 * AIVs, so the cube's MTE2 read of it must be ordered against them. It also serves
                 * as the WAR guard on the drained UB tile -- the AIVs signal only after finishing
                 * the previous one. */
                sh::CubeWaitVec();
                for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcW) {
                    const uint32_t tc = (L.seqMax - t0 < L.tcW) ? (L.seqMax - t0) : L.tcW;
                    const uint32_t kNow = tc * L.mBlk;
                    /* A comes out of the materialised xh^T -- ONE copy, because this cluster's
                     * (t, b) columns are contiguous there by construction. The B side still needs
                     * one copy per timestep: dG is [T, B, 4H] and only mBlk of its rows are ours. */
                    ch::CopyInNd2Nz<DTYPE>(a1, xhTGM[(jBase + j0) * L.kTot + t0 * L.mBlk], jSz,
                                           kNow, L.kTot, jSz);
                    for (uint32_t t = 0; t < tc; ++t) {
                        const uint32_t tt = t0 + t;
                        ch::CopyInNd2Nz<DTYPE>(b1[t * L.mBlk * C0K],
                                               dgGM[(tt * L.mAll + blockBase) * L.n4 + g * L.hid],
                                               L.mBlk, L.hid, L.n4, L.kW);
                    }
                    sh::WaitMte2ToMte1();
                    /* ⚠ THE PARENT EXTENT, NOT THE CHUNK, IN BOTH SPLITS (L.jChunk and L.kW): the
                     * fractal stride they walk belongs to the tile as ALLOCATED. Mmad below is the
                     * one that gets the real extent, and the K tail is free -- `mp.k` is honoured
                     * exactly and pad lanes do not contribute. */
                    /* ⚠⚠ `jSz`, NOT `L.jChunk`, AND THE L1 TILE ABOVE IS BUILT AT `jSz` TOO.
                     * `ch::SplitA` derives BOTH strides from the one `m` it is given: srcStride
                     * (how the L1 tile is blocked) and dstStride (how L0A will be blocked). Mmad
                     * then reads L0A with a stride implied by `mp.m`. So the tile's parent extent,
                     * SplitA's `m` and Mmad's `m` must ALL be the same number -- giving SplitA the
                     * ALLOCATED extent while Mmad gets the real one lays L0A out for 4 row blocks
                     * and reads it as 2. Measured: with I=32 and jChunk=64 the h half (jSz == 64 ==
                     * jChunk) was exact to 1.9e-07 while the x half (jSz == 32) was off by 62%.
                     * ⚠ `ch::SplitB` is NOT symmetric here -- its L0B block stride is nRep*256,
                     * independent of k -- so passing it the parent `L.kW` is correct. */
                    ch::SplitA<DTYPE>(a2, a1, jSz, kNow);
                    ch::SplitB<DTYPE>(b2, b1, L.kW, L.hid);
                    sh::WaitMte1ToM();
                    if (first) {
                        ch::MmadPlain(c, a2, b2, jSz, L.hid, kNow);
                        first = false;
                    } else {
                        ch::MmadAccum(c, a2, b2, jSz, L.hid, kNow);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                sh::WaitMToFix();
                ch::DrainToUB(cub, c, jSz, L.hid, SPLIT);
                /* ⚠ WITHOUT THIS THE NEXT ROUND'S Mmad OVERWRITES L0C WHILE THIS DRAIN IS STILL
                 * READING IT. Phases A and B get away without it only because their next round
                 * opens with `CubeWaitVec`, which is a full PipeBarrier; phase C's wait sits just
                 * before the drain, so nothing separates the drain from the following Mmad. */
                sh::WaitFixToM();
                sh::CubeSignalVec();
            }
        }
    }
}

__aicore__ inline void DwVector(AscendC::GlobalTensor<DTYPE> wParGM, uint32_t subIdx, const Layout& L,
                                uint32_t gateOrder)
{
    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    AscendC::LocalTensor<DTYPE> cub(AscendC::TPosition::VECOUT, L.dwCub,
                                    ch::CeilDiv(L.jChunk, 2) * L.hid);

    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        for (uint32_t j0 = 0; j0 < jTot; j0 += L.jChunk) {
            const uint32_t jSz = (jTot - j0 < L.jChunk) ? (jTot - j0) : L.jChunk;
            const ch::RowStripe st = ch::DrainStripe(jSz, SPLIT, subIdx);
            for (uint32_t g = 0; g < GATES; ++g) {
                sh::VecSignalCube();
                sh::VecWaitCube();
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < st.count; ++r) {
                    AscendC::DataCopy(wParGM[(jBase + j0 + st.base + r) * L.n4 + gCol[g] * L.hid],
                                      cub[r * L.hid], L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

/* =============================================================================================
 * Deterministic reduction helpers -- called by cluster 0's AIV-0 after SyncAll<true>().
 * Each reads per-cluster partials from workspace and sums them in a fixed order.
 * =========================================================================================== */

__aicore__ inline void ReduceWGrad(AscendC::GlobalTensor<DTYPE> oWGM,
                                    AscendC::GlobalTensor<DTYPE> wsGM,
                                    const BlockLstmGradTilingData& tdp, const Layout& L)
{
    AscendC::LocalTensor<DTYPE> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<DTYPE> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (tdp.gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    /* w_grad keeps the REAL layout [I+H, 4H]: pad rows of the padded sum are skipped,
     * and each written row is one byte-granular burst of hidReal elements at the REAL
     * row/column strides. (Pad rows sum to zero anyway; skipping them just avoids
     * writing past the output tensor's end.) */
    const uint32_t iReal = tdp.inputSize;
    const uint32_t hReal = tdp.hiddenSize;
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        const uint32_t jReal = (half == 0) ? iReal : hReal;
        for (uint32_t j = 0; j < jTot; ++j) {
            if (j >= jReal) {
                continue;                                  // pad row: no GM row exists
            }
            const uint32_t outRow = (half == 0) ? j : (iReal + j);
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::Duplicate<DTYPE>(acc, static_cast<DTYPE>(0), L.hid);
                for (uint32_t c = 0; c < tdp.blockDim; ++c) {
                    AscendC::DataCopy(tmp, wsGM[tdp.offWPar + (size_t)c * (L.in + L.hid) * L.n4 +
                                               (jBase + j) * L.n4 + gCol[g] * L.hid], L.hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Add(acc, acc, tmp, L.hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = hReal * sizeof(DTYPE);
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(oWGM[(size_t)outRow * GATES * hReal + gCol[g] * hReal],
                                    acc, pw);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ReduceBGrad(AscendC::GlobalTensor<DTYPE> oBGM,
                                    AscendC::GlobalTensor<DTYPE> wsGM,
                                    const BlockLstmGradTilingData& tdp, const Layout& L)
{
    AscendC::LocalTensor<DTYPE> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<DTYPE> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (tdp.gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::Duplicate<DTYPE>(acc, static_cast<DTYPE>(0), L.hid);
        for (uint32_t c = 0; c < tdp.blockDim * 2; ++c) {
            AscendC::DataCopy(tmp, wsGM[tdp.offBPar + (size_t)c * L.n4 + g * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(acc, acc, tmp, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyExtParams pb;
        pb.blockCount = 1;
        pb.blockLen = tdp.hiddenSize * sizeof(DTYPE);
        pb.srcStride = 0;
        pb.dstStride = 0;
        AscendC::DataCopyPad(oBGM[gCol[g] * tdp.hiddenSize], acc, pb);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void ReducePeepGrad(__gm__ DTYPE* wciOut, __gm__ DTYPE* wcfOut,
                                      __gm__ DTYPE* wcoOut,
                                      AscendC::GlobalTensor<DTYPE> wsGM,
                                      const BlockLstmGradTilingData& tdp, const Layout& L)
{
    AscendC::LocalTensor<DTYPE> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<DTYPE> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    __gm__ DTYPE* peepOut[3] = {wciOut, wcfOut, wcoOut};

    for (uint32_t p = 0; p < 3; ++p) {
        AscendC::Duplicate<DTYPE>(acc, static_cast<DTYPE>(0), L.hid);
        for (uint32_t c = 0; c < tdp.blockDim * 2; ++c) {
            AscendC::DataCopy(tmp, wsGM[tdp.offPeepPar + (size_t)c * 3 * L.hid + p * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(acc, acc, tmp, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::GlobalTensor<DTYPE> outGT;
        outGT.SetGlobalBuffer(peepOut[p]);
        AscendC::DataCopyExtParams pp;
        pp.blockCount = 1;
        pp.blockLen = tdp.hiddenSize * sizeof(DTYPE);
        pp.srcStride = 0;
        pp.dstStride = 0;
        AscendC::DataCopyPad(outGT, acc, pp);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace blg

#endif  // BLOCK_LSTM_GRAD_IMPL_H
