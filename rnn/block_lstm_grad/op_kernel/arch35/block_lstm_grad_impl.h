/*!
 * \file block_lstm_grad_impl.h
 * \brief BlockLSTMGrad backward: AIC datapath, AIV helpers, sync, reverse loop, grad phases.
 * Merged from cube_helper.h, vec_helper.h, sync_helper.h, bwd_loop_impl.h, blstm_grad_impl.h.
 */
#ifndef BLOCK_LSTM_GRAD_IMPL_H
#define BLOCK_LSTM_GRAD_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <limits>
/* ⚠ NO GLOBAL T. Single-TU dual-dtype: blg:: functions are templates on the operand
 * type; the entry (block_lstm_grad.cpp) instantiates <float> / <half> by tiling key --
 * the layer_norm_v3 / dynamic_rnn style. No build-system dtype macros. */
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
    s.bytesC = s.elemsC * sizeof(float);    // L0C / bias table are ALWAYS fp32
    s.bytesBt = s.elemsBt * sizeof(float);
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
template <typename T>
__aicore__ inline void LoadBiasToBT(const AscendC::LocalTensor<float>& bt,
                                    const AscendC::LocalTensor<T>& l1Bias, uint32_t n)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = 1;
    cp.blockLen = CeilAlign(n * sizeof(T), BT_ALIGN) / AscendC::ONE_BLK_SIZE;
    cp.srcStride = 0;
    cp.dstStride = 0;
    AscendC::DataCopy(bt, l1Bias, cp);
}

CH_BOTH uint32_t BtElems(uint32_t n)
{
    return CeilAlign(n * sizeof(float), BT_ALIGN) / sizeof(float);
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
                                const AscendC::LocalTensor<float>& bt, uint32_t m, uint32_t n,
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

template <typename T>
/* ⚠⚠ QUANT AND DUAL-DST ARE MUTUALLY EXCLUSIVE ON THE L0C->UB PATH (measured on the
 * fwd twin as an AICORE_EXCEPTION; asserted in the toolchain's FixpipeL0cToUB).
 *
 * fp32: one Fixpipe with dualDstCtl=0b01 (hardware M-split), no quant.
 * fp16: quantPre=F322F16 is MANDATORY (L0C is fp32; draining to a half tensor without
 *       it yields garbage/NaN -- measured: every real grad output was NaN) so
 *       dualDstCtl is forbidden; the cube issues TWO single-destination Fixpipes, one
 *       per M half, each targeting the owning subcore's VECOUT via subBlockId. Stripe
 *       math UNCHANGED (CeilDiv halves) -- cross-core flag rounds stay paired. */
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

/* The fp32-destination drain: no quant, hardware M-split (dualDstCtl=0b01) -- always
 * legal because the quant/dual-dst exclusion never applies. The fp16 phase-C path uses
 * this + a vector-side Cast instead of the quantizing drain (the fwd kernel's verified
 * pattern for its fp32 vector chain). */
__aicore__ inline void DrainToF32(const AscendC::LocalTensor<float>& ub,
                                  const AscendC::LocalTensor<float>& l0c, uint32_t m,
                                  uint32_t n, bool splitM)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
    fp.nSize = n;
    fp.srcStride = CeilAlign(m, CUBE_BLOCK);
    fp.dstStride = n;
    /* ⚠ subBlockId MUST be set in BOTH branches. The splitM branch left it
     * UNINITIALISED -- the identical bug fwd's DrainToF32 carried (the dual-dst
     * subcore routing read stack garbage; fwd fixed it and the wave's one-gate
     * subcore shift vanished). */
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

}   // namespace ch

/* =============================================================================================
 * ODD-SHAPE GM ACCESS (Scheme A, all-MTE) -- the grad twin of block_lstm_impl.h's odda.
 *
 * Measured hardware rules this works around (see the fwd kernel's notes):
 *   1. An MTE burst's GM start address must be 32B-aligned (length may be byte-granular).
 *   2. A VECTOR instruction's operand base must be 32B-aligned (scalar moves are exempt).
 *   3. UB->UB DataCopy with a non-32B-multiple element count silently corrupts data.
 * Odd I / odd H make per-row GM bases unaligned, so odd rows go through aligned-chunk
 * reads + scalar slides, and odd-H/I OUTPUT rows go through a global 32B-segment scatter
 * whose sources are padded, aligned WS planes. Aligned shapes take none of these paths.
 * ------------------------------------------------------------------------------------------ */
namespace odda {

using ch::CeilDiv;
using ch::CeilAlign;
constexpr uint32_t BLK = 32;   // MTE / vector addressing granularity, in BYTES

CH_BOTH bool RowsAligned(uint32_t n, uint32_t esz) { return (n * esz) % BLK == 0; }

/* Aligned-chunk read of one row (element-aligned scalar slide). `stage` must hold
 * rowElems + 16 elements; `zero` is unused (kept for signature parity with the fwd). */
template <typename T>
__aicore__ inline void ReadRowUnaligned(const AscendC::GlobalTensor<T>& gm, uint32_t byteStart,
                                        uint32_t rowElems, uint32_t tensorByteEnd,
                                        const AscendC::LocalTensor<T>& dst,
                                        const AscendC::LocalTensor<T>& stage)
{
    const uint32_t esz = sizeof(T);
    const uint32_t want = rowElems * esz;
    uint32_t lo = byteStart & ~(BLK - 1u);
    uint32_t end = byteStart + want;
    if (end > tensorByteEnd) {
        end = tensorByteEnd;
    }
    if (end <= lo || byteStart >= tensorByteEnd) {
        return;
    }
    const uint32_t headSkip = (byteStart > lo) ? (byteStart - lo) : 0;   // bytes, esz-aligned
    const uint32_t burst = end - lo;
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = burst;       // byte-granular, from an ALIGNED base => legal
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(stage, gm[lo / esz], p, AscendC::DataCopyPadExtParams<T>());
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint32_t shiftE = headSkip / esz;
    const uint32_t n = (want / esz < (end - byteStart) / esz) ? want / esz
                                                             : (end - byteStart) / esz;
    /* SCALAR slide on both branches: a vector Add with an unaligned src base raises an
     * AIV exception, and UB->UB DataCopy with an odd element count corrupts data. */
    for (uint32_t i = 0; i < n; ++i) {
        dst.SetValue(i, stage.GetValue(shiftE + i));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/* Global 32B-segment scatter with dtype conversion: real GM tensor [rowsReal, wReal]
 * (contiguous, type IT) from a PADDED WS plane [rowsWs, wPad] (aligned rows, type CT --
 * the compute dtype, always fp32 now). `gapAt`/`gapSize` skip WS rows [gapAt, gapAt+
 * gapSize) (the w restage's I->padI row gap; pass 0,0 when the WS has no gap). Ownership
 * is global and disjoint (segment k -> worker k % workers); every write is one aligned
 * burst. `buf` is a UB scratch of >= 8 elements (CT-typed; the IT view is derived in
 * place). The CT->IT cast rides the staged copies: the odd path is scalar already, and
 * the aligned path has wPad == wReal == a 16-multiple (wReal*esz(IT)%32==0 forces
 * wReal%16==0 at half), so an in-place vector Cast is legal there. */
template <typename CT, typename IT>
__aicore__ inline void ScatterTensor(const AscendC::GlobalTensor<IT>& gm,
                                     const AscendC::GlobalTensor<CT>& ws,
                                     uint32_t rowsReal, uint32_t wReal, uint32_t wPad,
                                     uint32_t gapAt, uint32_t gapSize,
                                     uint32_t workerId, uint32_t workers,
                                     const AscendC::LocalTensor<CT>& buf,
                                     uint32_t bufElems = 0)
{
    const uint32_t esz = sizeof(IT);
    if (RowsAligned(wReal, esz)) {
        /* aligned rows: WS row -> UB (CT), in-place Cast down to IT, -> GM. `buf` must
         * hold wPad CT elements (the IT view needs only wPad*esz(IT) bytes of them).
         * v1.5: when the row is wider than the staging region (the slab layouts' w_grad
         * / b_grad legs at 16K hidden -- a [4H] row is UB-sized on its own), the row
         * moves in bufElems-wide column segments; every segment base stays 32B-aligned
         * because both widths are C0F multiples, and each write carries only the REAL
         * bytes of its segment. */
        AscendC::LocalTensor<IT> ibuf = buf.template ReinterpretCast<IT>();
        /* v1.5 segment sizing: HALF the staging region per segment from here on --
         * the fp32->fp16 overflow correction below needs the other half as scratch
         * (see the cast block). */
        const uint32_t segCap = (bufElems > 0) ? bufElems : wPad;
        const uint32_t segW = (wPad > segCap / 2) ? segCap / 2 : wPad;
        for (uint32_t r = workerId; r < rowsReal; r += workers) {
            const uint32_t wsRow = (r < gapAt) ? r : (r + gapSize);
            for (uint32_t s0 = 0; s0 < wPad; s0 += segW) {
                const uint32_t sn = (wPad - s0 < segW) ? (wPad - s0) : segW;
                const uint32_t realLeft = (wReal > s0) ? (wReal - s0) : 0;
                const uint32_t snR = (realLeft < sn) ? realLeft : sn;
                if (snR == 0) {
                    continue;
                }
                AscendC::DataCopy(buf, ws[(size_t)wsRow * wPad + s0], sn);
                AscendC::PipeBarrier<PIPE_ALL>();
                if constexpr (sizeof(CT) != sizeof(IT)) {
                    /* ⚠ 2026-09-07: TF/numpy fp32->fp16 maps out-of-range sources to
                     * +/-inf, but hardware CAST_RINT saturates to +/-65504. Align with
                     * TF: after the saturating cast, add back the clamp residual
                     * re-cast to fp16 -- a saturated dst (65504) plus its residual
                     * (>= 96) overflows fp16 addition to +inf, a non-overflowed point
                     * has residual exactly 0 and is untouched. All-vector, scalar
                     * Min/Max only.
                     * ⚠ ORDER: the residual MUST be extracted from buf BEFORE the
                     * in-place Cast -- ibuf aliases buf's front half bytes, so casting
                     * first leaves Sub reading half-overwritten fp16 garbage (the
                     * 2026-09-07 v5 regression: 13 previously-PASS cases turned FAIL). */
                    AscendC::LocalTensor<float> scr = buf[segCap / 2];
                    AscendC::LocalTensor<IT> dd = ibuf[sn];
                    AscendC::Maxs(scr, buf, -65504.0f, sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Mins(scr, scr, 65504.0f, sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Sub(scr, buf, scr, sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(ibuf, buf, AscendC::RoundMode::CAST_RINT, sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(dd, scr, AscendC::RoundMode::CAST_RINT, sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Add(ibuf, ibuf, dd, sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams p;
                p.blockCount = 1;
                p.blockLen = snR * esz;
                p.srcStride = 0;
                p.dstStride = 0;
                AscendC::DataCopyPad(gm[(size_t)r * wReal + s0], ibuf, p);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }
    /* Odd rows: byte-partition the whole tensor into 32B segments. */
    const uint32_t rowB = wReal * esz;
    const uint32_t totalB = (size_t)rowsReal * rowB;
    const uint32_t segs = (totalB + 31) / 32;
    AscendC::LocalTensor<IT> ibuf = buf.template ReinterpretCast<IT>();
    for (uint32_t k = workerId; k < segs; k += workers) {
        const uint32_t s = k * 32;
        uint32_t len = 32;
        if (s + len > totalB) {
            len = totalB - s;
        }
        uint32_t done = 0;
        while (done < len) {
            const uint32_t absByte = s + done;
            const uint32_t row = absByte / rowB;
            const uint32_t coff = absByte - row * rowB;
            const uint32_t take = ((coff + (len - done) <= rowB) ? (len - done) : (rowB - coff));
            const uint32_t takeE = take / esz;
            const uint32_t coffE = coff / esz;
            const uint32_t wsRow = (row < gapAt) ? row : (row + gapSize);
            for (uint32_t i = 0; i < takeE; ++i) {
                const float v = ws.GetValue((size_t)wsRow * wPad + coffE + i);
                /* ⚠ 2026-09-07 (2nd attempt): TF/numpy fp32->fp16 maps out-of-range to
                 * +/-inf; plain static_cast saturates to +/-65504. Build the fp16
                 * infinities ARITHMETICALLY (65504+65504 overflows fp16 addition to
                 * +inf) -- numeric_limits<__fp16>::infinity() miscompiled on device. */
                IT cv;
                if constexpr (sizeof(IT) == 2) {
                    const IT lim = static_cast<IT>(65504.0f);
                    const IT infP = static_cast<IT>(lim + lim);
                    cv = (v > 65504.0f) ? infP
                         : (v < -65504.0f) ? static_cast<IT>(-infP)
                                           : static_cast<IT>(v);
                } else {
                    cv = static_cast<IT>(v);
                }
                ibuf.SetValue(done / esz + i, cv);
            }
            done += take;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = len;
        p.srcStride = 0;
        p.dstStride = 0;
        AscendC::DataCopyPad(gm[s / esz], ibuf, p);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}


/* ---- ORIGINAL single-type variants (fp32 path / bisect) ---- */
template <typename T>
__aicore__ inline void ScatterTensor(const AscendC::GlobalTensor<T>& gm,
                                     const AscendC::GlobalTensor<T>& ws,
                                     uint32_t rowsReal, uint32_t wReal, uint32_t wPad,
                                     uint32_t gapAt, uint32_t gapSize,
                                     uint32_t workerId, uint32_t workers,
                                     const AscendC::LocalTensor<T>& buf)
{
    const uint32_t esz = sizeof(T);
    if (RowsAligned(wReal, esz)) {
        /* aligned rows: WS row -> UB -> GM, rows striped across workers. `buf` must
         * hold wPad elements. */
        for (uint32_t r = workerId; r < rowsReal; r += workers) {
            const uint32_t wsRow = (r < gapAt) ? r : (r + gapSize);
            AscendC::DataCopy(buf, ws[(size_t)wsRow * wPad], wPad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyExtParams p;
            p.blockCount = 1;
            p.blockLen = wReal * esz;
            p.srcStride = 0;
            p.dstStride = 0;
            AscendC::DataCopyPad(gm[(size_t)r * wReal], buf, p);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }
    /* Odd rows: byte-partition the whole tensor into 32B segments. */
    const uint32_t rowB = wReal * esz;
    const uint32_t totalB = (size_t)rowsReal * rowB;
    const uint32_t segs = (totalB + 31) / 32;
    for (uint32_t k = workerId; k < segs; k += workers) {
        const uint32_t s = k * 32;
        uint32_t len = 32;
        if (s + len > totalB) {
            len = totalB - s;
        }
        uint32_t done = 0;
        while (done < len) {
            const uint32_t absByte = s + done;
            const uint32_t row = absByte / rowB;
            const uint32_t coff = absByte - row * rowB;
            const uint32_t take = ((coff + (len - done) <= rowB) ? (len - done) : (rowB - coff));
            const uint32_t takeE = take / esz;
            const uint32_t coffE = coff / esz;
            const uint32_t wsRow = (row < gapAt) ? row : (row + gapSize);
            for (uint32_t i = 0; i < takeE; ++i) {
                buf.SetValue(done / esz + i, ws.GetValue((size_t)wsRow * wPad + coffE + i));
            }
            done += take;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = len;
        p.srcStride = 0;
        p.dstStride = 0;
        AscendC::DataCopyPad(gm[s / esz], buf, p);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void ReduceBGrad(AscendC::GlobalTensor<T> oBGM,
                                    AscendC::GlobalTensor<T> wsGM,
                                    const BlockLstmGradTilingData& tdp, const blg::Layout& L)
{
    AscendC::LocalTensor<T> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<T> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (tdp.gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    /* ONE contiguous [4H] write from an assembled staging row: per-gate writes would
     * base at g*H*esz -- NOT 32B-aligned for odd H. The tensor base is aligned and the
     * byte-granular length is legal. */
    AscendC::LocalTensor<T> all(AscendC::TPosition::VECCALC, L.t3, L.n4);
    const uint32_t hReal = tdp.hiddenSize;
    for (uint32_t g = 0; g < blg::GATES; ++g) {
        AscendC::Duplicate<T>(acc, static_cast<T>(0), L.hid);
        for (uint32_t c = 0; c < tdp.blockDim * 2; ++c) {
            AscendC::DataCopy(tmp, wsGM[tdp.offBPar + (size_t)c * L.n4 + g * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(acc, acc, tmp, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t j = 0; j < hReal; ++j) {
            all.SetValue(gCol[g] * hReal + j, acc.GetValue(j));
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams pb;
    pb.blockCount = 1;
    pb.blockLen = blg::GATES * hReal * sizeof(T);
    pb.srcStride = 0;
    pb.dstStride = 0;
    AscendC::DataCopyPad(oBGM, all, pb);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void ReducePeepGrad(__gm__ T* wciOut, __gm__ T* wcfOut,
                                      __gm__ T* wcoOut,
                                      AscendC::GlobalTensor<T> wsGM,
                                      const BlockLstmGradTilingData& tdp, const blg::Layout& L)
{
    AscendC::LocalTensor<T> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<T> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    __gm__ T* peepOut[3] = {wciOut, wcfOut, wcoOut};

    for (uint32_t p = 0; p < 3; ++p) {
        AscendC::Duplicate<T>(acc, static_cast<T>(0), L.hid);
        for (uint32_t c = 0; c < tdp.blockDim * 2; ++c) {
            AscendC::DataCopy(tmp, wsGM[tdp.offPeepPar + (size_t)c * 3 * L.hid + p * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(acc, acc, tmp, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::GlobalTensor<T> outGT;
        outGT.SetGlobalBuffer(peepOut[p]);
        AscendC::DataCopyExtParams pp;
        pp.blockCount = 1;
        pp.blockLen = tdp.hiddenSize * sizeof(T);
        pp.srcStride = 0;
        pp.dstStride = 0;
        AscendC::DataCopyPad(outGT, acc, pp);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace odda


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
template <typename T>
__aicore__ inline void SigmoidVec(const AscendC::LocalTensor<T>& dst,
                                  const AscendC::LocalTensor<T>& t1,
                                  const AscendC::LocalTensor<T>& t2, uint32_t n)
{
    AscendC::Muls(t1, dst, static_cast<T>(-1.0), n);
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, static_cast<T>(1.0), n);
    AscendC::Duplicate<T>(t2, static_cast<T>(1.0), n);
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
    AscendC::Muls(t2, t1, static_cast<T>(0.0157296831), n);
    AscendC::Adds(t2, t2, static_cast<T>(-0.0523029624), n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, static_cast<T>(0.133152977), n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, static_cast<T>(-0.333327681), n);
    AscendC::Mul(t2, t2, t1, n);                            // t2 = x^2 * P
    AscendC::Mul(t2, t2, src, n);                           // t2 = x^3 * P
    AscendC::Add(t2, t2, src, n);                           // t2 = x + x^3 * P

    // --- away from zero: the exp form, which is fine because the answer is not near zero --------
    AscendC::Muls(t3, src, static_cast<T>(2.0), n);
    AscendC::Mins(t3, t3, static_cast<T>(20.0), n);                  // e^{2x} overflows fp32 past ~44
    AscendC::Exp(t3, t3, n);
    AscendC::Adds(t1, t3, static_cast<T>(1.0), n);                   // t1 is free again
    AscendC::Adds(t3, t3, static_cast<T>(-1.0), n);
    AscendC::Div(t3, t3, t1, n);

    // --- join ---------------------------------------------------------------------------------
    AscendC::Abs(t1, src, n);
    AscendC::Compares(msk, t1, static_cast<T>(0.55), AscendC::CMPMODE::LT, n);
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
template <typename T>
__aicore__ inline void GatherPlane(const AscendC::LocalTensor<T>& dst,
                                   const AscendC::LocalTensor<T>& tile, uint32_t k,
                                   uint32_t rows, uint32_t width, uint32_t gates)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(width * sizeof(T) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = (uint16_t)((gates * width - width) * sizeof(T) / AscendC::ONE_BLK_SIZE);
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
    LstmGates<T>(gi, gf, gg, go, cc, hh, hh, t1, t2, t3, msk, n);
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



/* blstm_grad_impl.h -- the three phases of BlockLstmGradV2, device side.
 *
 *   A  reverse recurrence     dG[t] per step; the dh / dcs carries; db accumulated in UB
 *   B  dX = dG @ w[0:I]^T     per-row, no reduction
 *   C  dW += xh^T @ dG        ⚠ the ONE cross-cluster reduction -- partials + fixed-order sum
 *
 * ⚠⚠ ALL THREE ARE PARTITIONED ON BATCH ROWS, so there is no grid barrier inside the phases.
 * Phase A's recurrence is per-row by construction; phase B's `dX[t,b,:]` depends only on
 * `dG[t,b,:]`; phase C reduces over (t, b) and therefore DOES cross clusters -- which is why
 * it, and only it, goes through per-cluster WS partials + SyncAll + the deterministic
 * ReduceWGrad (see block_lstm_grad.cpp's DETERMINISTIC REDUCTION note). The atomic-add
 * scheme that used to live here was replaced.
 *
 * ⚠ RESIDUAL NON-DETERMINISM IS STILL ~ULP-SCALE, AND BILATERAL. The fixed-order cluster
 * sum removed the ordering noise, but (a) Mmad's L0C accumulation still carries
 * run-to-run last-bit wobble (dirty-pad dependent), and (b) the cross_check counterpart
 * (TF on GPU) is itself non-deterministic. Measured on blstm_bwd_v1_peep_t1 out[3]:
 * small-value error counts (NPU:GPU) = 13:8 / 7:3 / 9:6 across three identical runs --
 * a small-denominator ratio near the L0 line 2.0 can flip PASS/FAIL on ANY side's wobble.
 * The absolute error stays ≤ a few fp32 ULP; this is noise, not a defect.
 *
 * ⚠⚠ w_grad AND b_grad ARE WRITTEN (not accumulated) by the reduce, so no zero-on-entry
 * contract exists anymore; the old "host must allocate zeroed" requirement died with the
 * atomic-add scheme.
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
template <typename T>
struct DtypeTraits {
    static constexpr uint32_t C0K = ch::C0_BYTES / sizeof(T);   // fractal width IN ELEMENTS
};

/* One [rows, H] plane of a gate-minor [rows, 4H] block in GM. Same pair as the torch-side backward
 * uses; a strided DataCopy rather than a contiguous load plus a gather, because the interleaved
 * staging buffer would cost four planes in and four out and the UB budget has no room for eight. */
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

/* One [rows, ns] column window of a [*, rowW] GM plane <-> a contiguous [rows, ns] UB
 * slab (rows packed at ns stride). The v1.5 slab recurrence's every plane crossing;
 * same 32-byte-block discipline as StoreGatePlane. ns and rowW are C0F-aligned by the
 * Layout (recHS % 16 == 0, hid % 8 == 0), so both strides stay whole blocks. */
template <typename T>
__aicore__ inline void Slab2D(const AscendC::GlobalTensor<T>& gm, uint32_t rowW,
                              const AscendC::LocalTensor<T>& ub, uint32_t rows, uint32_t ns,
                              bool toUb)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(ns * sizeof(T) / AscendC::ONE_BLK_SIZE);
    if (toUb) {
        cp.srcStride = (uint16_t)((rowW - ns) * sizeof(T) / AscendC::ONE_BLK_SIZE);
        cp.dstStride = 0;
        AscendC::DataCopy(ub, gm, cp);
    } else {
        cp.srcStride = 0;
        cp.dstStride = (uint16_t)((rowW - ns) * sizeof(T) / AscendC::ONE_BLK_SIZE);
        AscendC::DataCopy(gm, ub, cp);
    }
}

/* The shared L1 A-tile of phase A: [mBlk, 4H] NZ, gate g owning column blocks [gH/c0, (g+1)H/c0).
 * ⚠ H must be a multiple of c0 or two gates share a column block and their writers collide. */
template <typename T>
__aicore__ inline ch::NzLayout RecATile(const Layout& L)
{
    return ch::NzLayout(L.mBlk, L.n4, DtypeTraits<T>::C0K, L.mBlk);
}
/* ⚠ Parameterised by the CHUNK's row count, not the allocation's: see the note at phase C's
 * SplitA. mNow < mX whenever tChunkX does not divide seqLenMax, and the mismatch is silent. */
template <typename T>
__aicore__ inline ch::NzLayout DxATile(uint32_t mNow, const Layout& L)
{
    return ch::NzLayout(mNow, L.n4, DtypeTraits<T>::C0K, mNow);
}

/* =============================================================================================
 * v1.5 H-SLABBED RECURRENCE -- IMPLEMENTATION SPEC (Layout side is DONE and probed; this
 * block is the kernel-side blueprint. Gate: L.recSlab. Shapes: hs=L.recHS, kc=L.recKC2,
 * rowsMax*hs planes, db [4,hs], cUB DOUBLE-BUFFERED [2][rowsMax,hs] (Layout: recCub must
 * be taken as rowsMax*recHS*2 when recSlab).
 *
 * DATA PATH (nothing on either side scales with H):
 *   dG crosses through the WS plane [T,B,4H]; the L1 feedback tile is GONE.
 *   dc-carry lives in oCspGM [B,padH] (its own final-destination plane; written per
 *   (s,slab) after B8, read back at (s>0, slab) start -- last writer wins == t=0 value).
 *   dh-carry comes from the cube through the double-buffered cUB.
 *
 * RecCubeSlab (needs dgGM + blockBase passed in -- the call site in block_lstm_grad.cpp
 * must pass ckBase when L.recSlab):
 *   per s (t = seqMax-1-s):
 *     CubeWaitVec()                       // ONE V2C consume per s: dG[t] fully in WS.
 *     for hs0 in slabs (ns = min(hs, hid-hs0)), bank ^= 1:
 *       bool first = true
 *       for g, for kc0 (kNow = min(kc, hid-kc0)):
 *         CopyInNd2Nz(a1, dgGM[(t*mAll+blockBase)*n4 + gCol[g]*hid + kc0], mBlk, kNow, n4, mBlk)
 *         CopyInNd2Nz(b1, wGM[wHhBase + hs0*n4 + gCol[g]*hid + kc0], ns, kNow, n4, ns)
 *         WaitMte2ToMte1; SplitA(a2,a1,mBlk,kNow); SplitBFromNK(b2,b1,ns,kNow); WaitMte1ToM
 *         first ? MmadPlain(c,a2,b2,mBlk,ns,kNow) : MmadAccum(...); first=false; PipeBarrier
 *       WaitMToFix; DrainToF32(cUB[bank*rowsMax*recHS], c, mBlk, ns, SPLIT); PipeBarrier;
 *       WaitFixToM; CubeSignalVec()       // ONE C2V set per (s, slab).
 *   Bank reuse race (slab j+2 overwrites bank of j) is closed by work asymmetry: one slab
 *   of cube work (4 gates x hid/kc loads+mmads) vastly exceeds the AIV's single [rowsMax,ns]
 *   MTE3 copy -- the same speed-gap argument the v1.0 per-gate barrier rests on.
 *
 * RecVectorSlab (inside RecVector, early branch):
 *   per s, per slab j (hs0, ns, w = stripe.count*ns):
 *     [s>0: dc slab read-back: 2D copy dc <- oCspGM[rows, +hs0]]
 *     loads: 2D strided (blockCount=stripe.count, blockLen=ns*esz/32, srcStride=(hid-ns)*esz/32)
 *       of gi/gf/gg/go/gco (+hs0), cprev (cs_prev at t==0 else fcs plane), t1<-h_grad, t2<-cs_grad;
 *       fp16 first stages through io (xtmp region, slab-sized) + Cast.
 *     B1..B8 verbatim with work -> w (per-column independence is what makes slabs legal).
 *     peep: wci/wcf/wco slab reads [hs0,+ns); dwci/dwcf/dwco accumulate per slab; flush per
 *       (ck,s,j) via RMW into the fp32 WS partials (oWciG/oWcfG/oWcoG, zero-init at entry).
 *     db: dbAcc[4,ns] accumulate, then per-(ck,s,j) RMW into bPar[worker, g*hid+hs0] --
 *       bPar MUST be zero-initialised by each worker at entry (main, recSlab only), and the
 *       post-loop bflush in main MUST be skipped for recSlab.
 *     dG store: StoreGatePlane per gate with column window [g*hid+hs0, +ns) (same 2D copy
 *       discipline), fp16: one Cast per (gate, slab).
 *     after ALL slabs of s: VecSignalCube()  // ONE V2C set per s (per AIV).
 *     then per slab j: VecWaitCube() (C2V(s,j)); DataCopy dh-slab <- cUB[bank*rowsMax*recHS];
 *       immediately write dh-slab to oHpGM[rows, +hs0] (last writer == final h_prev_grad).
 *   oHpGM/oCspGM per-(s,slab) writes replace the post-loop tail stores (recSlab only).
 *
 * Satellite slabbing (B=2-class shapes mostly fit already; these close the rest):
 *   - BuildXhT: x half loads [count,in] once (in <= xtmp width always); h half loops
 *     [count, ns] slabs through the same tmp region.
 *   - PadGradInputs: the w row restage ([4padH] staging) loops [4*ns] column blocks.
 *   - ReduceWGrad/ReduceBGrad/ReducePeepGrad: accumulate directly on the WS planes
 *     (wRed / bPar / peepPar) with read-modify-add per cluster -- no [hid]/[n4] UB
 *     accumulator survives at H=16k; finish with one DataCacheCleanAndInvalid.
 *   - ScatterTensor: the w_grad row copies loop [ns] segments through the zbuf staging.
 * =========================================================================================== */

/* =============================================================================================
 * Phase A -- the reverse recurrence.
 * =========================================================================================== */



/* ⚠ B IS TF's OWN `w[I:]`, READ AS [N=H, K=H] PER GATE -- NOT a transposed copy of it.
 * The recurrence needs `dh[b,h] = sum_n dG[b,n] * w[I+h, n]`, whose B operand is the TRANSPOSE of
 * the [H, 4H] block TF hands us. `ch::SplitBFromNK` takes that transpose inside the L1 -> L0B move,
 * so `w` is read where it lies and no workspace copy exists to go stale. */
template <typename T>
__aicore__ inline void RecCube(AscendC::GlobalTensor<T> wGM, AscendC::GlobalTensor<T> dgGM,
                               AscendC::LocalTensor<float> cUB, uint32_t blockBase,
                               const Layout& L, uint32_t gateOrder)
{
    (void)gateOrder;
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.recA1);
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.recA2);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.recB);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.recC);
    const ch::NzLayout aLay = RecATile<T>(L);
    const uint32_t wHhBase = L.in * L.n4;

#if BLG_DBG_PHASE == 4 || BLG_DBG_PHASE == 6
    /* DEBUG ablation: protocol only, no compute. */
    for (uint32_t s = 0; s < L.seqMax; ++s) {
        sh::CubeWaitVec();
        if (L.recSlab) {
            for (uint32_t hs0 = 0; hs0 < L.hid; hs0 += L.recHS) {
                sh::CubeSignalVec();
            }
        } else {
            sh::CubeSignalVec();
        }
    }
    return;
#endif

    // dG is stored in our internal order [i, f, g, o].
    // w's columns follow gate_order: IFCO=[i,f,g,o] (identity), ICFO=[i,g,f,o] (swap 1,2).
    // So when reading w's column for gate g, map to w's physical column:
    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    if (L.recSlab) {
        /* v1.5 H-slabbed recurrence: the [mBlk, 4H] dG L1 feedback tile was the L1 wall at
         * large H, so it is GONE -- dG crosses through the WS plane and the cube stages
         * its OWN A chunks [mBlk, kNow] straight from GM (the phase-B streamed discipline).
         * The output h axis is split into recHS slabs: per (s, slab) the W pairs stream as
         * [ns, kNow] rectangles K-chunked at recKC2, the K reduction accumulates into ONE
         * [mBlk, ns] L0C tile, and the fp32 drain lands in the DOUBLE-BUFFERED cUB bank
         * (bank = slab parity) so the cube may run one slab ahead of the AIV consumption.
         * Rounds: ONE V2C consume per s (the AIV signals after storing dG[t] for every
         * slab), ONE C2V set per (s, slab). A-side reads dG at INTERNAL slot g*H (dG is
         * internal-ordered); B-side reads w at PHYSICAL column gCol[g]*H -- the same
         * pairing as the resident path, where the feedback tile's gate-g column block
         * multiplies w's gate-gCol[g] column. */
        AscendC::LocalTensor<T> b1s(AscendC::TPosition::B1, L.recBOff[0], L.recB);
        uint32_t bank = 0;
        for (uint32_t s = 0; s < L.seqMax; ++s) {
            const uint32_t t = L.seqMax - 1 - s;
            sh::CubeWaitVec();
            for (uint32_t hs0 = 0; hs0 < L.hid; hs0 += L.recHS) {
                const uint32_t ns = (L.hid - hs0 < L.recHS) ? (L.hid - hs0) : L.recHS;
                bool first = true;
                for (uint32_t g = 0; g < GATES; ++g) {
                    for (uint32_t kc0 = 0; kc0 < L.hid; kc0 += L.recKC2) {
                        const uint32_t kNow =
                            (L.hid - kc0 < L.recKC2) ? (L.hid - kc0) : L.recKC2;
                        ch::CopyInNd2Nz<T>(
                            a1, dgGM[((size_t)t * L.mAll + blockBase) * L.n4 + g * L.hid + kc0],
                            L.mBlk, kNow, L.n4, L.mBlk);
                        ch::CopyInNd2Nz<T>(b1s,
                                           wGM[wHhBase + (size_t)hs0 * L.n4 +
                                               gCol[g] * L.hid + kc0],
                                           ns, kNow, L.n4, ns);
                        sh::WaitMte2ToMte1();
                        ch::SplitA<T>(a2, a1, L.mBlk, kNow);
                        ch::SplitBFromNK<T>(b2, b1s, ns, kNow);
                        sh::WaitMte1ToM();
                        if (first) {
                            ch::MmadPlain(c, a2, b2, L.mBlk, ns, kNow);
                            first = false;
                        } else {
                            ch::MmadAccum(c, a2, b2, L.mBlk, ns, kNow);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
                sh::WaitMToFix();
                ch::DrainToF32(cUB[bank * L.rowsMax * L.recHS], c, L.mBlk, ns, SPLIT);
                /* L0C is reused by the NEXT slab's first Mmad -- the Fixpipe read must
                 * complete first (FIX_M is exactly that fence). */
                sh::WaitFixToM();
                sh::CubeSignalVec();
                bank ^= 1;
            }
        }
        return;
    }

    if (!L.recStream && L.recSplit == 1) {
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.recBOff[g], L.recB);
            ch::CopyInNd2Nz<T>(b1, wGM[wHhBase + gCol[g] * L.hid], L.hid, L.hid, L.n4, L.hid);
        }
        sh::WaitMte2ToMte1();

        for (uint32_t s = 0; s < L.seqMax; ++s) {
            sh::CubeWaitVec();   // dG_t has landed in L1 (and the AIVs are done reading cUB)
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.recBOff[g], L.recB);
                ch::SplitA<T>(a2, a1[aLay.ColBlock(g * L.hid / DtypeTraits<T>::C0K)], L.mBlk, L.hid);
                ch::SplitBFromNK<T>(b2, b1, L.hid, L.hid);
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
            /* fp32 drain: the recurrence carry NEVER sees a fp16 quantisation -- the only
             * roundings left anywhere in phase A are the dG store and the output stores. */
            ch::DrainToF32(cUB, c, L.mBlk, L.hid, SPLIT);
            sh::CubeSignalVec();
        }
        return;
    }

    /* v1.3 K-streamed recurrence: W_hh does not fit L0B (fp32 H > 128), so it is NOT hoisted
     * at all. Per (timestep, gate, K-chunk) one [H, kNow] rectangle of w comes in from GM, is
     * split into L0B, and its partial product ACCUMULATES into the same L0C tile -- the K
     * reduction is spread over the chunk loop exactly like phase C's (t, b) axis, and the
     * extent discipline is phase C's measured rule: the CopyIn, BOTH splits and the Mmad all
     * state the chunk's own extents (kNow), never the parent's.
     * ⚠ The A side slices the SHARED [mBlk, 4H] dG tile at a narrower column-block window than
     * the resident path's per-gate window -- the same ColBlock arithmetic, fewer blocks read;
     * the first kNow blocks of a wider read are these blocks, so the mapping cannot differ.
     * W is re-read once per (gate, chunk) PER TIMESTEP -- TF's own access pattern, and the
     * price of not holding 4 * [H, H] anywhere on chip. */
    AscendC::LocalTensor<T> b1s(AscendC::TPosition::B1, L.recBOff[0], L.recB);
    /* v1.5.2 split-K: the flat K range [0, 4H) is walked in recSplit contiguous segments
     * (segW = ceil(4H/S) rounded UP to a fractal multiple, so every chunk stays >= C0K and
     * the ragged tail lands only in the LAST segment, whose width is 4H - k0, also
     * fractal-aligned because both 4H and segW are). Per segment: MmadPlain on its first
     * chunk, MmadAccum on the rest, then ONE drain into cUB[seg] -- the AIV tree-adds. */
    const uint32_t kTotR = GATES * L.hid;
    const uint32_t segWR =
        (L.recSplit > 1) ? ch::CeilAlign(ch::CeilDiv(kTotR, L.recSplit), C0F) : kTotR;
    const uint32_t segStrideR = L.rowsMax * L.hid;
    for (uint32_t s = 0; s < L.seqMax; ++s) {
        sh::CubeWaitVec();   // dG_t has landed in L1 (and the AIVs are done reading cUB)
        bool first = true;
        uint32_t drained = 0;
        uint32_t k = 0;
        while (k < kTotR) {
            const uint32_t segEnd = (drained + 1 == L.recSplit)
                                        ? kTotR
                                        : ((kTotR < k + segWR) ? kTotR : (k + segWR));
            for (; k < segEnd;) {
                const uint32_t g = k / L.hid;
                const uint32_t kc0 = k % L.hid;
                const uint32_t kNowA = (segEnd - k < L.hid - kc0) ? (segEnd - k) : (L.hid - kc0);
                const uint32_t kNow = (kNowA < L.recKC) ? kNowA : L.recKC;
                ch::CopyInNd2Nz<T>(b1s, wGM[wHhBase + gCol[g] * L.hid + kc0], L.hid, kNow,
                                   L.n4, L.hid);
                sh::WaitMte2ToMte1();
                ch::SplitA<T>(a2, a1[aLay.ColBlock((g * L.hid + kc0) / DtypeTraits<T>::C0K)],
                              L.mBlk, kNow);
                ch::SplitBFromNK<T>(b2, b1s, L.hid, kNow);
                sh::WaitMte1ToM();
                if (first) {
                    ch::MmadPlain(c, a2, b2, L.mBlk, L.hid, kNow);
                    first = false;
                } else {
                    ch::MmadAccum(c, a2, b2, L.mBlk, L.hid, kNow);
                }
                /* The next chunk reuses L0A/L0B AND overwrites b1s, so its MTE2/MTE1 loads must
                 * not overtake this Mmad's reads. */
                AscendC::PipeBarrier<PIPE_ALL>();
                k += kNow;
            }
            if (L.recSplit > 1) {
                sh::WaitMToFix();
                /* fp32 drain: the recurrence carry NEVER sees a fp16 quantisation -- the only
                 * roundings left anywhere in phase A are the dG store and the output stores. */
                ch::DrainToF32(cUB[(size_t)drained * segStrideR], c, L.mBlk, L.hid, SPLIT);
                sh::WaitFixToM();
                first = true;   // the next segment restarts its own L0C chain
            }
            ++drained;
        }
        if (L.recSplit == 1) {
            sh::WaitMToFix();
            ch::DrainToF32(cUB, c, L.mBlk, L.hid, SPLIT);
        }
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
template <typename T>
__aicore__ inline void RecVector(AscendC::LocalTensor<float> cUB, const ch::RowStripe& stripe,
                                 uint32_t blockBase, AscendC::GlobalTensor<T> fiGM,
                                 AscendC::GlobalTensor<T> fcsGM, AscendC::GlobalTensor<T> ffGM,
                                 AscendC::GlobalTensor<T> foGM, AscendC::GlobalTensor<T> fciGM,
                                 AscendC::GlobalTensor<T> fcoGM, AscendC::GlobalTensor<T> csPrevGM,
                                 AscendC::GlobalTensor<T> csGradGM, AscendC::GlobalTensor<T> hGradGM,
                                 AscendC::GlobalTensor<T> dgGM, AscendC::GlobalTensor<T> oCspGM,
                                 AscendC::GlobalTensor<T> oHpGM, const Layout& L,
                                 AscendC::GlobalTensor<T> wciGM, AscendC::GlobalTensor<T> wcfGM,
                                 AscendC::GlobalTensor<T> wcoGM,
                                 AscendC::GlobalTensor<T> bParGM,
                                 AscendC::GlobalTensor<float> oWciG, AscendC::GlobalTensor<float> oWcfG,
                                 AscendC::GlobalTensor<float> oWcoG,
                                 uint32_t usePeephole, uint32_t gateOrder, uint32_t hidReal,
                                 bool peepAccum = false, uint32_t workers = 0,
                                 uint32_t chunkIdx = 0)
{
    /* THE WHOLE CHAIN IS fp32 FOR BOTH DTYPES (the fwd's proven pattern): every plane is a
     * float and the only roundings left are the dG store, the output stores, and the fp16 Mmad
     * operands. The fp16 planes used to squat in the first half of each reserved region; the
     * float views use the whole region, which the budget reserved all along (every TakeT<float>
     * in the Layout) -- nothing to re-budget. */
    AscendC::LocalTensor<float> dbAcc(AscendC::TPosition::VECCALC, L.db, L.n4);
    AscendC::LocalTensor<float> dh(AscendC::TPosition::VECCALC, L.dh, L.plane);
    AscendC::LocalTensor<float> dc(AscendC::TPosition::VECCALC, L.dc, L.plane);
    AscendC::LocalTensor<float> cprev(AscendC::TPosition::VECCALC, L.cprev, L.plane);
    AscendC::LocalTensor<float> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<float> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<float> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<float> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<float> gco(AscendC::TPosition::VECCALC, L.gco, L.plane);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<float> dwciAcc(AscendC::TPosition::VECCALC, L.dwci, L.hid);
    AscendC::LocalTensor<float> dwcfAcc(AscendC::TPosition::VECCALC, L.dwcf, L.hid);
    AscendC::LocalTensor<float> dwcoAcc(AscendC::TPosition::VECCALC, L.dwco, L.hid);
    AscendC::LocalTensor<float> wciUB(AscendC::TPosition::VECCALC, L.wciUB, L.hid);
    AscendC::LocalTensor<float> wcfUB(AscendC::TPosition::VECCALC, L.wcfUB, L.hid);
    AscendC::LocalTensor<float> wcoUB(AscendC::TPosition::VECCALC, L.wcoUB, L.hid);
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.recA1);
    /* Shared T-typed staging for every fp32-chain <-> GM(T) crossing, aliased onto the xtmp
     * region (phase-B/C scratch, idle while phase A owns this core; per-core UB, so the sibling
     * AIV is not a party). LocalTensor offsets are BYTES (the Layout's Bump is byte-based), so
     * the T view at the SAME byte offset L.xtmp covers the whole float region as halves.
     * Only touched in the sizeof(T)==2 paths -- fp32 goes straight through. */
    AscendC::LocalTensor<T> io(AscendC::TPosition::VECCALC, L.xtmp,
                               2 * L.rowsMax * Max2(L.in, L.hid));

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;
    const ch::NzLayout aLay = RecATile<T>(L);

#if BLG_DBG_PHASE == 4 || BLG_DBG_PHASE == 5
    /* DEBUG ablation: protocol only, no compute (the stripe.count==0 shape). */
    for (uint32_t s = 0; s < L.seqMax; ++s) {
        sh::VecSignalCube();
        if (L.recSlab) {
            for (uint32_t hs0 = 0; hs0 < L.hid; hs0 += L.recHS) {
                sh::VecWaitCube();
            }
        } else {
            sh::VecWaitCube();
        }
    }
    (void)work;
    (void)gRow;
    return;
#endif

    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.seqMax; ++s) {
            sh::VecSignalCube();
            if (L.recSlab) {
                for (uint32_t hs0 = 0; hs0 < L.hid; hs0 += L.recHS) {
                    sh::VecWaitCube();
                }
            } else {
                sh::VecWaitCube();
            }
        }
        return;
    }

    if (L.recSlab) {
        /* v1.5 H-slabbed recurrence (vector side). Every [rowsMax, H] plane becomes a
         * [rowsMax, recHS] slab window, so nothing on this side scales with H: the dh /
         * dc CARRIES live in their own final-destination WS planes (oHpGM / oCspGM) and
         * are reloaded per (s, slab) -- a slab's carry could not survive the next slab's
         * pass through the same UB region. dG stores land straight in the fp32 WS plane
         * every later phase reads; the cube answers through the banked cUB. Rounds
         * mirror RecCube exactly: ONE V2C set per s (after ALL slabs' dG stores -- the
         * cube consumes one dG[t] per s), ONE C2V wait per (s, slab).
         * db / peep accumulate per slab over the whole sweep, then flush ONCE per
         * (chunk, slab) as a read-modify-add into the per-worker fp32 WS partials (the
         * entry zeroes them; the LAST s is the flush point). T is the COMPUTE dtype and
         * is always fp32 here -- phase 0 upcast every input -- so there is no staging
         * cast anywhere in this branch. */
        const uint32_t hs = L.recHS;
        const uint32_t cnt = stripe.count;
        AscendC::LocalTensor<float> dbAccS(AscendC::TPosition::VECCALC, L.db, GATES * hs);
        AscendC::LocalTensor<float> dwciS(AscendC::TPosition::VECCALC, L.dwci, hs);
        AscendC::LocalTensor<float> dwcfS(AscendC::TPosition::VECCALC, L.dwcf, hs);
        AscendC::LocalTensor<float> dwcoS(AscendC::TPosition::VECCALC, L.dwco, hs);
        AscendC::LocalTensor<float> wciS(AscendC::TPosition::VECCALC, L.wciUB, hs);
        AscendC::LocalTensor<float> wcfS(AscendC::TPosition::VECCALC, L.wcfUB, hs);
        AscendC::LocalTensor<float> wcoS(AscendC::TPosition::VECCALC, L.wcoUB, hs);
        AscendC::LocalTensor<float> accT(AscendC::TPosition::VECCALC, L.t3, hs);
        for (uint32_t s = 0; s < L.seqMax; ++s) {
            const uint32_t t = L.seqMax - 1 - s;                     // REVERSE sweep
            const size_t gOff = (size_t)(t * L.mAll + gRow) * L.hid;
            const size_t sOff = (size_t)(t * L.mAll + gRow) * GATES * L.hid;
            for (uint32_t hs0 = 0; hs0 < L.hid; hs0 += hs) {
                const uint32_t ns = (L.hid - hs0 < hs) ? (L.hid - hs0) : hs;
                const uint32_t w = cnt * ns;
                /* Carries: seeded at s == 0 (TF adds the external grads INSIDE the loop,
                 * so the seed is zero, not the last step's grad), reloaded from the WS
                 * planes afterwards -- the slab's own pass below overwrites the region. */
                if (s == 0) {
                    AscendC::Duplicate<float>(dh, 0.0f, w);
                    AscendC::Duplicate<float>(dc, 0.0f, w);
                } else {
                    Slab2D<T>(oHpGM[(size_t)gRow * L.hid + hs0], L.hid, dh, cnt, ns, true);
                    Slab2D<T>(oCspGM[(size_t)gRow * L.hid + hs0], L.hid, dc, cnt, ns, true);
                }
                /* db / peep accumulate WITHIN one (s, slab) pass and flush at its end:
                 * the [GATES, recHS] region is shared by every slab, so a slab's running
                 * sum cannot survive the next slab's pass -- the per-(s, slab) RMW into
                 * the per-worker WS partial is the whole reduction.
                 * ⚠ dbAccS's slots sit at stride recHS (the flush reads dbAccS[g*hs]),
                 * so the zero is PER GATE -- one flat GATES*ns Duplicate only covers
                 * [0, GATES*ns) and leaves the last gate's tail holding the previous
                 * slab's values (measured: exactly the 192-wide wrong window at
                 * B=2/H=2048's b_grad tail). */
                for (uint32_t g = 0; g < GATES; ++g) {
                    AscendC::Duplicate<float>(dbAccS[g * hs], 0.0f, ns);
                }
                if (usePeephole) {
                    AscendC::Duplicate<float>(dwciS, 0.0f, ns);
                    AscendC::Duplicate<float>(dwcfS, 0.0f, ns);
                    AscendC::Duplicate<float>(dwcoS, 0.0f, ns);
                }
                Slab2D<T>(fiGM[gOff + hs0], L.hid, gi, cnt, ns, true);
                Slab2D<T>(ffGM[gOff + hs0], L.hid, gf, cnt, ns, true);
                Slab2D<T>(fciGM[gOff + hs0], L.hid, gg, cnt, ns, true);
                Slab2D<T>(foGM[gOff + hs0], L.hid, go, cnt, ns, true);
                Slab2D<T>(fcoGM[gOff + hs0], L.hid, gco, cnt, ns, true);
                if (t == 0) {
                    Slab2D<T>(csPrevGM[(size_t)gRow * L.hid + hs0], L.hid, cprev, cnt, ns, true);
                } else {
                    Slab2D<T>(fcsGM[((size_t)(t - 1) * L.mAll + gRow) * L.hid + hs0], L.hid,
                              cprev, cnt, ns, true);
                }
                Slab2D<T>(hGradGM[gOff + hs0], L.hid, t1, cnt, ns, true);
                Slab2D<T>(csGradGM[gOff + hs0], L.hid, t2, cnt, ns, true);
                if (usePeephole) {
                    AscendC::DataCopy(wciS, wciGM[hs0], ns);
                    AscendC::DataCopy(wcfS, wcfGM[hs0], ns);
                    AscendC::DataCopy(wcoS, wcoGM[hs0], ns);
                }
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::Add(dh, dh, t1, w);                          // dh   = carry + h_grad[t]
                AscendC::Add(dc, dc, t2, w);                          // dcs  = carry + cs_grad[t]
                AscendC::PipeBarrier<PIPE_ALL>();

                /* (B2) dcs += (1 - co^2) * dh * o, BEFORE `go` is overwritten by (B1). */
                AscendC::Adds(t1, gco, -1.0f, w);
                AscendC::Muls(t1, t1, -1.0f, w);
                AscendC::Adds(t2, gco, 1.0f, w);
                AscendC::Mul(t1, t1, t2, w);
                AscendC::Mul(t1, t1, go, w);
                AscendC::Mul(t1, t1, dh, w);
                AscendC::Add(dc, dc, t1, w);
                AscendC::PipeBarrier<PIPE_ALL>();

                /* (B1) dO -> `go`. */
                AscendC::Mul(t1, dh, gco, w);
                AscendC::Muls(t2, go, -1.0f, w);
                AscendC::Adds(t2, t2, 1.0f, w);
                AscendC::Mul(t2, t2, go, w);
                AscendC::Mul(go, t1, t2, w);
                AscendC::PipeBarrier<PIPE_ALL>();

                if (usePeephole) {
                    for (uint32_t r = 0; r < cnt; ++r) {
                        AscendC::DataCopy(t1[r * ns], wcoS, ns);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Mul(gco, t1, go, w);
                    AscendC::Add(dc, dc, gco, w);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                /* (B4) dci -> t1  and  (B6) di -> t2 (both read i AND ci). */
                AscendC::Adds(t1, gg, -1.0f, w);
                AscendC::Muls(t1, t1, -1.0f, w);
                AscendC::Adds(t3, gg, 1.0f, w);
                AscendC::Mul(t1, t1, t3, w);
                AscendC::Mul(t1, t1, gi, w);
                AscendC::Mul(t1, t1, dc, w);
                AscendC::Muls(t2, gi, -1.0f, w);
                AscendC::Adds(t2, t2, 1.0f, w);
                AscendC::Mul(t2, t2, gi, w);
                AscendC::Mul(t2, t2, gg, w);
                AscendC::Mul(t2, t2, dc, w);
                AscendC::PipeBarrier<PIPE_ALL>();

                /* (B5) df -> t3, then (B8) dcs_carry = dcs * f. */
                AscendC::Muls(t3, gf, -1.0f, w);
                AscendC::Adds(t3, t3, 1.0f, w);
                AscendC::Mul(t3, t3, gf, w);
                AscendC::Mul(t3, t3, cprev, w);
                AscendC::Mul(t3, t3, dc, w);
                AscendC::Mul(dc, dc, gf, w);
                AscendC::PipeBarrier<PIPE_ALL>();

                /* Peephole feedback from input/forget gates: dcs_carry += wci*di + wcf*df.
                 * ⚠ MUST come AFTER B8 (the ×f multiply), exactly like the non-slab path
                 * below: TF's cs_prev_grad = (dc + wco*do)*f + wci*di + wcf*df. The v1.5
                 * slab code used to add wci/wcf BEFORE B8, folding them into the ×f and
                 * corrupting cs_prev_grad on every peephole H-slabbed case (measured:
                 * B=513/H=4104, 5106-point deviation vs TF, 2026-09-07). */
                if (usePeephole) {
                    for (uint32_t r = 0; r < cnt; ++r) {
                        AscendC::DataCopy(gg[r * ns], wciS, ns);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Mul(gco, gg, t2, w);
                    AscendC::Add(dc, dc, gco, w);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < cnt; ++r) {
                        AscendC::DataCopy(gg[r * ns], wcfS, ns);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Mul(gco, gg, t3, w);
                    AscendC::Add(dc, dc, gco, w);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                /* Peephole gradient accumulation (c_t via gg; di=t2, df=t3, do=go). */
                if (usePeephole) {
                    Slab2D<T>(fcsGM[gOff + hs0], L.hid, gg, cnt, ns, true);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < cnt; ++r) {
                        AscendC::Mul(gco, t2[r * ns], cprev[r * ns], ns);
                        AscendC::Add(dwciS, dwciS, gco, ns);
                        AscendC::Mul(gco, t3[r * ns], cprev[r * ns], ns);
                        AscendC::Add(dwcfS, dwcfS, gco, ns);
                        AscendC::Mul(gco, go[r * ns], gg[r * ns], ns);
                        AscendC::Add(dwcoS, dwcoS, gco, ns);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                /* (B14) db += sum over rows, fp32, per-slab accumulators. */
                for (uint32_t r = 0; r < cnt; ++r) {
                    AscendC::Add(dbAccS[0 * hs], dbAccS[0 * hs], t2[r * ns], ns);
                    AscendC::Add(dbAccS[1 * hs], dbAccS[1 * hs], t3[r * ns], ns);
                    AscendC::Add(dbAccS[2 * hs], dbAccS[2 * hs], t1[r * ns], ns);
                    AscendC::Add(dbAccS[3 * hs], dbAccS[3 * hs], go[r * ns], ns);
                }

                /* dG_t in our internal order I F G O -> t2, t3, t1, go (slot g*H). */
                Slab2D<T>(dgGM[sOff + 0 * L.hid + hs0], L.n4, t2, cnt, ns, false);
                Slab2D<T>(dgGM[sOff + 1 * L.hid + hs0], L.n4, t3, cnt, ns, false);
                Slab2D<T>(dgGM[sOff + 2 * L.hid + hs0], L.n4, t1, cnt, ns, false);
                Slab2D<T>(dgGM[sOff + 3 * L.hid + hs0], L.n4, go, cnt, ns, false);
                /* dc carry -> its own final-destination plane; the last sweep's write IS
                 * cs_prev_grad. */
                Slab2D<T>(oCspGM[(size_t)gRow * L.hid + hs0], L.hid, dc, cnt, ns, false);
                AscendC::PipeBarrier<PIPE_ALL>();

                /* Per-(s, slab) flush: a DIRECT write into this worker's (s, slab)
                 * disjoint row -- v1.5.1, replacing the read-modify-add. Measured
                 * (2026-09-08): the RMW's read could return a pre-write state across
                 * the s boundary (same-core MTE2/MTE3 coherence is not guaranteed by
                 * PipeBarrier alone) and silently drop an earlier s's flush; with one
                 * row per (s, worker) every write is effect-free and the reduce sums
                 * the whole [workers * steps] row set. */
                /* v1.5.1.1: the row index carries the CHUNK dimension too -- a row-chunked
                 * shape flushes once per (chunk, s, slab) and the (s, worker)-only layout
                 * made every chunk overwrite the same row (f_141, B=2049 -> 683 chunks:
                 * 682/683 of db lost, measured 2026-09-08). Rows are (s, ck, worker). */
                const uint32_t rowStr = workers * L.rowChunks;
                const size_t ckOff = (size_t)chunkIdx * workers * L.n4;
                for (uint32_t g = 0; g < GATES; ++g) {
                    AscendC::DataCopy(
                        bParGM[(size_t)s * rowStr * L.n4 + ckOff + g * L.hid + hs0],
                        dbAccS[g * hs], ns);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                if (usePeephole) {
                    const size_t pOff = (size_t)s * workers * L.rowChunks * 3 * L.hid +
                                        (size_t)chunkIdx * workers * 3 * L.hid;
                    AscendC::DataCopy(oWciG[pOff + hs0], dwciS, ns);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(oWcfG[pOff + hs0], dwcfS, ns);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(oWcoG[pOff + hs0], dwcoS, ns);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* dG[t] for every slab is in WS -- ONE V2C round per s. The signal rides
             * PIPE_MTE3, so it is ordered after the stores. */
            sh::VecSignalCube();
            uint32_t bank = 0;
            for (uint32_t hs0 = 0; hs0 < L.hid; hs0 += hs) {
                const uint32_t ns = (L.hid - hs0 < hs) ? (L.hid - hs0) : hs;
                sh::VecWaitCube();
                AscendC::PipeBarrier<PIPE_ALL>();
                /* The drain is M-SPLIT (dualDstCtl): each AIV's half lands at THE SAME
                 * tensor offset in ITS OWN UB -- no stripe offset here (the non-slab
                 * path's `DataCopy(dh, cUB, work)` is the same rule). */
                AscendC::DataCopy(dh, cUB[bank * L.rowsMax * L.recHS], cnt * ns);
                AscendC::PipeBarrier<PIPE_ALL>();
                /* dh carry -> its own final-destination plane; the last sweep's write IS
                 * h_prev_grad. */
                Slab2D<T>(oHpGM[(size_t)gRow * L.hid + hs0], L.hid, dh, cnt, ns, false);
                bank ^= 1;
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        /* FLUSH ON THE PRODUCER (the measured rule): phases B and C re-read dG from the
         * CUBE's MTE2 and its tiles do not follow this AIV's row split. */
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dgGM);
        return;
    }

    AscendC::Duplicate<float>(dh, 0.0f, work);
    AscendC::Duplicate<float>(dc, 0.0f, work);
    if (usePeephole) {
        if constexpr (sizeof(T) == 2) {
            AscendC::DataCopy(io, wciGM, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(wciUB, io, AscendC::RoundMode::CAST_NONE, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, wcfGM, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(wcfUB, io, AscendC::RoundMode::CAST_NONE, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, wcoGM, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(wcoUB, io, AscendC::RoundMode::CAST_NONE, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            AscendC::DataCopy(wciUB, wciGM, L.hid);
            AscendC::DataCopy(wcfUB, wcfGM, L.hid);
            AscendC::DataCopy(wcoUB, wcoGM, L.hid);
        }
        AscendC::Duplicate<float>(dwciAcc, 0.0f, L.hid);
        AscendC::Duplicate<float>(dwcfAcc, 0.0f, L.hid);
        AscendC::Duplicate<float>(dwcoAcc, 0.0f, L.hid);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t s = 0; s < L.seqMax; ++s) {
        const uint32_t t = L.seqMax - 1 - s;                     // REVERSE sweep
        const uint32_t gOff = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid;

        /* Every GM(T) input crosses into the fp32 chain exactly once, through the shared
         * staging (CAST_NONE widening is lossless). fp32 copies land directly. */
        if constexpr (sizeof(T) == 2) {
            AscendC::DataCopy(io, fiGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(gi, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, ffGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(gf, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, fciGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(gg, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, foGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(go, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, fcoGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(gco, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (t == 0) {
                AscendC::DataCopy(io, csPrevGM[gRow * L.hid], work);
            } else {
                AscendC::DataCopy(io, fcsGM[((t - 1) * L.mAll + gRow) * L.hid], work);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(cprev, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, hGradGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(t1, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(io, csGradGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(t2, io, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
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
        }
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
            if constexpr (sizeof(T) == 2) {
                AscendC::DataCopy(io, fcsGM[gOff], work);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(gg, io, AscendC::RoundMode::CAST_NONE, work);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                AscendC::DataCopy(gg, fcsGM[gOff], work);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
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
        /* (B14) db += sum over rows -- fp32 accumulation over the whole sweep, ONE cast per
         * gate at the flush. A per-step atomic add would be 4*T*blockDim round trips. */
        for (uint32_t r = 0; r < stripe.count; ++r) {
            AscendC::Add(dbAcc[0 * L.hid], dbAcc[0 * L.hid], t2[r * L.hid], L.hid);
            AscendC::Add(dbAcc[1 * L.hid], dbAcc[1 * L.hid], t3[r * L.hid], L.hid);
            AscendC::Add(dbAcc[2 * L.hid], dbAcc[2 * L.hid], t1[r * L.hid], L.hid);
            AscendC::Add(dbAcc[3 * L.hid], dbAcc[3 * L.hid], go[r * L.hid], L.hid);
        }

        /* dG_t in our internal order I F G O -> t2, t3, t1, go. ONE Cast per gate (the only
         * rounding dG ever gets); the GM store and the L1 feedback tile read the SAME staging
         * image, so the two consumers are bit-identical by construction. The per-gate barrier
         * pairs are load-bearing: Cast is VECTOR, store/feedback are MTE3, and cross-pipe
         * submission order is not completion order in EITHER direction (the measured
         * constant-866.5 L1 contamination lesson).
         * The SAME stripe the drain handed us -- L1 has no write arbitration, so that identity
         * is the only thing keeping the two AIVs off each other's bytes. */
        if constexpr (sizeof(T) == 2) {
            AscendC::Cast(io, t2, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreGatePlane(dgGM[sOff], io, stripe.count, L.hid, 0);
            vh::FeedbackToL1<T>(a1, io, aLay, L.hid, 0 * L.hid / DtypeTraits<T>::C0K, stripe);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(io, t3, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreGatePlane(dgGM[sOff], io, stripe.count, L.hid, 1);
            vh::FeedbackToL1<T>(a1, io, aLay, L.hid, 1 * L.hid / DtypeTraits<T>::C0K, stripe);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(io, t1, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreGatePlane(dgGM[sOff], io, stripe.count, L.hid, 2);
            vh::FeedbackToL1<T>(a1, io, aLay, L.hid, 2 * L.hid / DtypeTraits<T>::C0K, stripe);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(io, go, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreGatePlane(dgGM[sOff], io, stripe.count, L.hid, 3);
            vh::FeedbackToL1<T>(a1, io, aLay, L.hid, 3 * L.hid / DtypeTraits<T>::C0K, stripe);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            StoreGatePlane(dgGM[sOff], t2, stripe.count, L.hid, 0);
            StoreGatePlane(dgGM[sOff], t3, stripe.count, L.hid, 1);
            StoreGatePlane(dgGM[sOff], t1, stripe.count, L.hid, 2);
            StoreGatePlane(dgGM[sOff], go, stripe.count, L.hid, 3);
            AscendC::PipeBarrier<PIPE_ALL>();

            vh::FeedbackToL1<T>(a1, t2, aLay, L.hid, 0 * L.hid / DtypeTraits<T>::C0K, stripe);
            vh::FeedbackToL1<T>(a1, t3, aLay, L.hid, 1 * L.hid / DtypeTraits<T>::C0K, stripe);
            vh::FeedbackToL1<T>(a1, t1, aLay, L.hid, 2 * L.hid / DtypeTraits<T>::C0K, stripe);
            vh::FeedbackToL1<T>(a1, go, aLay, L.hid, 3 * L.hid / DtypeTraits<T>::C0K, stripe);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        /* MTE3 completion fence before the V2C signal: the signal rides PIPE_FIX, which does
         * not wait for in-flight MTE3 data -- the cube could read the A tile before the
         * feedback lands (the fwd twin's measured lesson). */
        AscendC::PipeBarrier<PIPE_ALL>();

        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
        if (L.recSplit > 1) {
            /* v1.5.2 split-K consume: the cube drained recSplit segment partials into
             * cUB[seg]; fold them into dh. Sequential adds over <=16 partials whose
             * magnitude is the (already-cancelled) segment sums -- the deep sequential-K
             * rounding lived inside the segments, not here. */
            const uint32_t segStride = L.rowsMax * L.hid;
            AscendC::DataCopy(dh, cUB, work);   // dh for the next (earlier) timestep
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t seg = 1; seg < L.recSplit; ++seg) {
                AscendC::Add(dh, dh, cUB[(size_t)seg * segStride], work);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        } else {
            AscendC::DataCopy(dh, cUB, work);   // dh for the next (earlier) timestep
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /* h_prev_grad / cs_prev_grad land in the PADDED WS planes (aligned rows); the
     * global segment scatter in the entry moves them to the REAL GM tensors -- a
     * per-row GM write is illegal when H*esz is not a 32B multiple (odd H). */
    /* ONE cast per output row at the boundary (CAST_RINT); fp32 lands directly. */
    for (uint32_t r = 0; r < stripe.count; ++r) {
        if constexpr (sizeof(T) == 2) {
            AscendC::Cast(io, dh[r * L.hid], AscendC::RoundMode::CAST_RINT, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oHpGM[(size_t)(gRow + r) * L.hid], io, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(io, dc[r * L.hid], AscendC::RoundMode::CAST_RINT, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oCspGM[(size_t)(gRow + r) * L.hid], io, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            AscendC::DataCopy(oHpGM[(size_t)(gRow + r) * L.hid], dh[r * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oCspGM[(size_t)(gRow + r) * L.hid], dc[r * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    /* Peephole gradient partials go to WS as FP32 for BOTH dtypes -- the accumulators
     * never round on the way out (deterministic reduction after SyncAll).
     * v1.2 row chunks: with several chunks per cluster the flush ACCUMULATES into the
     * per-worker FP32 partial (the entry zeroes it once before the chunk loop) instead
     * of overwriting -- otherwise only the last chunk's peep grads survive. */
    if (usePeephole) {
        if (peepAccum) {
            AscendC::LocalTensor<float> accT(AscendC::TPosition::VECCALC, L.t2, L.hid);
            AscendC::DataCopy(accT, oWciG, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(accT, accT, dwciAcc, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oWciG, accT, L.hid);
            AscendC::DataCopy(accT, oWcfG, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(accT, accT, dwcfAcc, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oWcfG, accT, L.hid);
            AscendC::DataCopy(accT, oWcoG, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(accT, accT, dwcoAcc, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oWcoG, accT, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            AscendC::DataCopy(oWciG, dwciAcc, L.hid);
            AscendC::DataCopy(oWcfG, dwcfAcc, L.hid);
            AscendC::DataCopy(oWcoG, dwcoAcc, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    /* ⚠ FLUSH ON THE PRODUCER, for the buffer this core WROTE. Phases B and C re-read dG from the
     * CUBE's MTE2, and the cube's tiles do not follow this AIV's row split. Doing this on the
     * consumer instead has been measured, repeatedly, to be worse than doing nothing. */
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dgGM);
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
template <typename T>
__aicore__ inline void DxCube(AscendC::GlobalTensor<T> wGM, AscendC::GlobalTensor<T> dgGM,
                              uint32_t blockBase, const Layout& L, uint32_t gateOrder)
{
    (void)gateOrder;
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.dxA1);
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.dxA2);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.dxB);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.dxC);
    AscendC::LocalTensor<T> cub(AscendC::TPosition::VECOUT, L.dxCub, L.rowsMaxX * L.iChunk);

    /* mNow == 1 (T == 1 row-chunked) runs the PLAIN cube path: the Mmad's M is
     * floored to 2, so the product carries one garbage row past the single real
     * one, but the drain takes exactly mBlk rows and the garbage is never read
     * (measured 2026-09-07, B=2049/H=2049 fp32/fp16: dX exact to 3e-4 relative).
     * The historical "Mmad unreliable at m == 1" early-return + AIV GEMV detour
     * was a misdiagnosis, and the GEMV staging does not fit the H-slabbed UB
     * layout anyway (t1/t2/t3 shrink to [., recHS] there). */

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    if (L.dxStream || L.dxSplit > 1) {
        /* v1.4 K-streamed dX: neither side is resident. Per (i-chunk, t-chunk, gate,
         * K-chunk) BOTH operands come from GM: the B side is a [iSz, kNow] column slice of
         * w and the A side a [mBlk, kNow] column slice of dG (loaded per t into the shared
         * [mNow, kNow] tile at the SAME row offsets the resident path used). Extent
         * discipline unchanged: the CopyIn, both splits and the Mmad all state kNow; the
         * K reduction accumulates across the whole (g, kc) loop into ONE L0C tile per
         * (i0, t0) round -- the round count and the drain are the resident path's, so
         * DxVector needs no changes. */
        AscendC::LocalTensor<T> b1s(AscendC::TPosition::B1, L.dxBOff[0], L.dxB);
        /* v1.5.2 split-K: the streamed (g, kc) loop walks the flat K range [0, 4H) in
         * dxSplit contiguous segments (segW fractal-aligned; the ragged tail lands in the
         * LAST segment). Per segment: one Mmad chain into L0C, ONE drain into cub[seg];
         * DxVector tree-adds the segments. Same discipline as the streamed recurrence. */
        const uint32_t kTotD = GATES * L.hid;
        const uint32_t segWD =
            (L.dxSplit > 1) ? ch::CeilAlign(ch::CeilDiv(kTotD, L.dxSplit), C0F) : kTotD;
        const uint32_t segStrideD = L.rowsMaxX * L.iChunk;
        for (uint32_t i0 = 0; i0 < L.in; i0 += L.iChunk) {
            const uint32_t iSz = (L.in - i0 < L.iChunk) ? (L.in - i0) : L.iChunk;
            for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcX) {
                const uint32_t tc = (L.seqMax - t0 < L.tcX) ? (L.seqMax - t0) : L.tcX;
                 const uint32_t mNow = tc * L.mBlk;
                 sh::CubeWaitVec();
                  bool first = true;
                  uint32_t drained = 0;
                  uint32_t k = 0;
                  while (k < kTotD) {
                      const uint32_t segEnd = (drained + 1 == L.dxSplit)
                                                  ? kTotD
                                                  : ((kTotD < k + segWD) ? kTotD : (k + segWD));
                      for (; k < segEnd;) {
                          const uint32_t g = k / L.hid;
                          const uint32_t kc0 = k % L.hid;
                          const uint32_t kNowA =
                              (segEnd - k < L.hid - kc0) ? (segEnd - k) : (L.hid - kc0);
                          /* dxKC is only budgeted when dxStream; 0 on resident shapes that
                           * the split re-routes here -- clamp only when set, else kNow=0
                           * deadlocks the walk (measured: f_003 hung OnGeirExecute). */
                          const uint32_t kNow =
                              (L.dxKC > 0 && kNowA > L.dxKC) ? L.dxKC : kNowA;
                          ch::CopyInNd2Nz<T>(b1s, wGM[i0 * L.n4 + gCol[g] * L.hid + kc0],
                                             iSz, kNow, L.n4, iSz);
                          for (uint32_t t = 0; t < tc; ++t) {
                            /* ⚠ dG is INTERNAL-ordered [i,f,g,o] -- its gate g segment is
                             * at g*hid, NEVER at gCol[g]*hid. The gCol swap belongs to w
                             * only (physical gate_order columns). Routing the A side through
                             * gCol swapped dG's f/g segments under icfo and corrupted every
                             * streamed-dX icfo case (measured 2026-09-06: 044/012/027...,
                             * 45 of the 51 real overruns; the resident path above was always
                             * correct because its A tile starts at the plain segment base). */
                            ch::CopyInNd2Nz<T>(
                                a1[t * L.mBlk * DtypeTraits<T>::C0K],
                                dgGM[((t0 + t) * L.mAll + blockBase) * L.n4 + g * L.hid +
                                     kc0],
                                L.mBlk, kNow, L.n4, mNow);
                        }
                        sh::WaitMte2ToMte1();
                        /* DEBUG PROBE removed (DumpTensor on A1 hangs the kernel). */
                        ch::SplitA<T>(a2, a1, mNow, kNow);
                        ch::SplitBFromNK<T>(b2, b1s, iSz, kNow);
                        sh::WaitMte1ToM();
                        if (first) {
                            ch::MmadPlain(c, a2, b2, mNow, iSz, kNow);
                            first = false;
                        } else {
                            ch::MmadAccum(c, a2, b2, mNow, iSz, kNow);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        k += kNow;
                    }
                    if (L.dxSplit > 1) {
                        sh::WaitMToFix();
                        if constexpr (sizeof(T) == 2) {
                            AscendC::LocalTensor<float> cubF(AscendC::TPosition::VECOUT,
                                                             L.dxCub,
                                                             L.rowsMaxX * L.iChunk);
                            ch::DrainToF32(cubF[(size_t)drained * segStrideD], c, mNow, iSz,
                                           SPLIT);
                        } else {
                            ch::DrainToUB(cub[(size_t)drained * segStrideD], c, mNow, iSz,
                                          SPLIT);
                        }
                        sh::WaitFixToM();
                        first = true;   // the next segment restarts its own L0C chain
                    }
                    ++drained;
                  }
                if (L.dxSplit == 1) {
                    sh::WaitMToFix();
                    if constexpr (sizeof(T) == 2) {
                        /* fp16 drains RAW fp32 through the dual-dst path and the AIV casts once at
                         * the WS write. The quantised two-Fixpipe branch is what corrupted the
                         * mNow=74 tile (T=64/slm): rows past 36 drained as stale L0C garbage and
                         * quantised to inf, while every even-mNow shape never noticed. Same single
                         * rounding as before, one less broken path. */
                        AscendC::LocalTensor<float> cubF(AscendC::TPosition::VECOUT, L.dxCub,
                                                         L.rowsMaxX * L.iChunk);
                        ch::DrainToF32(cubF, c, mNow, iSz, SPLIT);
                    } else {
                        ch::DrainToUB(cub, c, mNow, iSz, SPLIT);
                    }
                }
                sh::CubeSignalVec();
            }
        }
        return;
    }

    for (uint32_t i0 = 0; i0 < L.in; i0 += L.iChunk) {
        const uint32_t iSz = (L.in - i0 < L.iChunk) ? (L.in - i0) : L.iChunk;
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.dxBOff[g], L.dxB);
            ch::CopyInNd2Nz<T>(b1, wGM[i0 * L.n4 + gCol[g] * L.hid], iSz, L.hid, L.n4, L.iChunk);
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
                ch::CopyInNd2Nz<T>(a1[t * L.mBlk * DtypeTraits<T>::C0K],
                                       dgGM[((t0 + t) * L.mAll + blockBase) * L.n4], L.mBlk, L.n4,
                                       L.n4, mNow);
            }
            sh::WaitMte2ToMte1();
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.dxBOff[g], L.dxB);
                /* ⚠ mNow on ALL THREE of: the tile's parent extent above, SplitA, and Mmad. */
                ch::SplitA<T>(a2, a1[DxATile<T>(mNow, L).ColBlock(g * L.hid / DtypeTraits<T>::C0K)], mNow, L.hid);
                ch::SplitBFromNK<T>(b2, b1, iSz, L.hid);
                sh::WaitMte1ToM();
                if (g == 0) {
                    ch::MmadPlain(c, a2, b2, mNow, iSz, L.hid);
                } else {
                    ch::MmadAccum(c, a2, b2, mNow, iSz, L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            sh::WaitMToFix();
            if constexpr (sizeof(T) == 2) {
                AscendC::LocalTensor<float> cubF(AscendC::TPosition::VECOUT, L.dxCub,
                                                 L.rowsMaxX * L.iChunk);
                ch::DrainToF32(cubF, c, mNow, iSz, SPLIT);
            } else {
                ch::DrainToUB(cub, c, mNow, iSz, SPLIT);
            }
            sh::CubeSignalVec();
        }
    }
}



template <typename T>
__aicore__ inline void DxVector(AscendC::GlobalTensor<T> oXGM, uint32_t blockBase,
                                uint32_t subIdx, const Layout& L, uint32_t iReal,
                                AscendC::GlobalTensor<T> dgGMV,
                                AscendC::GlobalTensor<T> wGMV,
                                uint32_t gateOrderV)
{
    (void)iReal;   /* x_grad now lands in the padded WS plane; the scatter slices real I */
    (void)dgGMV;
    (void)wGMV;
    (void)gateOrderV;

    AscendC::LocalTensor<T> cub(AscendC::TPosition::VECOUT, L.dxCub, L.rowsMaxX * L.iChunk);

    for (uint32_t i0 = 0; i0 < L.in; i0 += L.iChunk) {
        const uint32_t iSz = (L.in - i0 < L.iChunk) ? (L.in - i0) : L.iChunk;
        for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcX) {
            const uint32_t tc = (L.seqMax - t0 < L.tcX) ? (L.seqMax - t0) : L.tcX;
            const uint32_t mNow = tc * L.mBlk;
            const ch::RowStripe st = ch::DrainStripe(mNow, SPLIT, subIdx);
            sh::VecSignalCube();
            sh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            if (L.dxSplit > 1) {
                /* v1.5.2 split-K consume: fold the dxSplit segment partials (fp32 view
                 * for BOTH dtypes -- fp16's drain is already fp32) into cub[0]. */
                const uint32_t segStrideD = L.rowsMaxX * L.iChunk;
                AscendC::LocalTensor<float> cubF(AscendC::TPosition::VECOUT, L.dxCub,
                                                 L.rowsMaxX * L.iChunk);
                const uint32_t foldN = L.rowsMaxX * iSz;
                for (uint32_t seg = 1; seg < L.dxSplit; ++seg) {
                    AscendC::Add(cubF, cubF, cubF[(size_t)seg * segStrideD], foldN);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            for (uint32_t r = 0; r < st.count; ++r) {
                const uint32_t row = st.base + r;             // (t, rr) flattened, t-major
                const uint32_t t = row / L.mBlk;
                const uint32_t rr = row % L.mBlk;
                if (t >= tc) {
                    continue;                                 // L0C padding at odd mNow
                }
                /* x_grad lands in the PADDED WS plane (aligned rows/columns; the pad
                 * columns' tile values are never read by the scatter). A per-row REAL-I
                 * GM write is illegal for odd I (unaligned row bases). */
                AscendC::DataCopyExtParams px;
                px.blockCount = 1;
                px.blockLen = iSz * sizeof(T);
                px.srcStride = 0;
                px.dstStride = 0;
                if constexpr (sizeof(T) == 2) {
                    /* fp32 drain view + ONE cast per row at the WS write (CAST_RINT); the
                     * cast staging lives on the zbuf region (idle here, byte offset). */
                    AscendC::LocalTensor<float> cubF(AscendC::TPosition::VECOUT, L.dxCub,
                                                     L.rowsMaxX * L.iChunk);
                    AscendC::LocalTensor<T> zst(AscendC::TPosition::VECCALC, L.zbuf,
                                                L.iChunk * 2);
                    AscendC::Cast(zst, cubF[r * iSz], AscendC::RoundMode::CAST_RINT, iSz);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyPad(oXGM[((size_t)(t0 + t) * L.mAll + blockBase + rr) *
                                                  L.in + i0],
                                         zst, px);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::DataCopyPad(oXGM[((size_t)(t0 + t) * L.mAll + blockBase + rr) *
                                                  L.in + i0],
                                         cub[r * iSz], px);
                }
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
template <typename T>
__aicore__ inline void BuildXhT(AscendC::GlobalTensor<T> xGM, AscendC::GlobalTensor<T> hPrevGM,
                                AscendC::GlobalTensor<T> fhGM, AscendC::GlobalTensor<T> xhTGM,
                                const ch::RowStripe& stripe, uint32_t blockBase, const Layout& L)
{
    if (stripe.count == 0) {
        return;
    }
    AscendC::LocalTensor<T> tmp(AscendC::TPosition::VECCALC, L.xtmp,
                                    L.rowsMax * Max2(L.in, L.hid));
    AscendC::LocalTensor<T> gat(AscendC::TPosition::VECCALC, L.xgat, L.rowsMax);
    const uint32_t gRow = blockBase + stripe.base;
    /* v1.2 row chunks: xhT's k axis is (t, cluster-row) over the CLUSTER's full row
     * set (kTot = T*mClus), so a chunk's rows start at `clusRel` within each t's
     * column span and the t-stride is mClus, not mBlk. */
    const uint32_t clusRel = blockBase % L.mClus;

    AscendC::DataCopyExtParams cp;
    cp.blockCount = 1;
    cp.blockLen = (uint32_t)(stripe.count * sizeof(T));   // exact bytes, not 32B multiples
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
            AscendC::DataCopyPad(xhTGM[j * L.kTot + t * L.mClus + clusRel + stripe.base], gat, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        /* h_{t-1}: the `h_prev` INPUT at t == 0, the forward's saved `h` plane afterwards.
         * v1.5: at slab scale the [count, H] load would overflow the [count, recHS]-sized
         * staging region, so the h half moves in recHS-wide slabs (the x half always fit
         * -- in <= the region by construction). Same gather, slab-local row pitch. */
        if (L.recSlab) {
            for (uint32_t hs0 = 0; hs0 < L.hid; hs0 += L.recHS) {
                const uint32_t ns = (L.hid - hs0 < L.recHS) ? (L.hid - hs0) : L.recHS;
                if (t == 0) {
                    Slab2D<T>(hPrevGM[(size_t)gRow * L.hid + hs0], L.hid, tmp, stripe.count, ns,
                              true);
                } else {
                    Slab2D<T>(fhGM[((size_t)(t - 1) * L.mAll + gRow) * L.hid + hs0], L.hid, tmp,
                              stripe.count, ns, true);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t jj = 0; jj < ns; ++jj) {
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        gat.SetValue(r, tmp.GetValue(r * ns + jj));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyPad(xhTGM[(L.in + hs0 + jj) * L.kTot + t * L.mClus + clusRel +
                                               stripe.base],
                                         gat, cp);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        } else {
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
                AscendC::DataCopyPad(xhTGM[(L.in + j) * L.kTot + t * L.mClus + clusRel + stripe.base], gat, cp);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    /* ⚠ Flush on the PRODUCER, for the buffer this core wrote -- the cube reads it next, and its
     * tiles do not follow this AIV's row split. */
    AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(xhTGM);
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
template <typename T>
__aicore__ inline void DwCube(AscendC::GlobalTensor<T> xhTGM, AscendC::GlobalTensor<T> dgGM,
                              uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.dwA1);
    AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.dwBOff, L.dwB1);
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.dwA2);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.dwB2);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.dwC);
    AscendC::LocalTensor<T> cub(AscendC::TPosition::VECOUT, L.dwCub,
                                    ch::CeilDiv(L.jChunk, 2) * (L.dwSlab ? L.dwNS : L.hid));

    if (L.dwSlab) {
        /* v1.4 N-slabbed dW: the per-gate B tile [kW, H] and the L0C tile [jChunk, H]
         * both scale with H and overflow from fp32 H=1536 up. The gate-N axis is split
         * into dwNS slabs; each (j0, g, ns) is ONE handshake round -- the cube drains a
         * [jSz, ns] tile and the AIV consumes exactly that slab (DwVector runs the same
         * ns loop). The xh^T A tile is ns-independent and simply reloads per round.
         * Everything else -- the K accumulation over the (t, b) axis, the extent
         * discipline, the drain fences -- is the resident path's. */
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t jTot = (half == 0) ? L.in : L.hid;
            const uint32_t jBase = (half == 0) ? 0 : L.in;
            for (uint32_t j0 = 0; j0 < jTot; j0 += L.jChunk) {
                const uint32_t jSz = (jTot - j0 < L.jChunk) ? (jTot - j0) : L.jChunk;
                const uint32_t clusRelS = blockBase % L.mClus;
                for (uint32_t g = 0; g < GATES; ++g) {
                    for (uint32_t ns0 = 0; ns0 < L.hid; ns0 += L.dwNS) {
                        const uint32_t ns = (L.hid - ns0 < L.dwNS) ? (L.hid - ns0) : L.dwNS;
                        bool first = true;
                        sh::CubeWaitVec();
                        for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcW) {
                            const uint32_t tc = (L.seqMax - t0 < L.tcW) ? (L.seqMax - t0) : L.tcW;
                            for (uint32_t t = 0; t < tc; ++t) {
                                const uint32_t tt = t0 + t;
                                for (uint32_t r0 = 0; r0 < L.mClus;) {
                                    uint32_t rem = L.mClus - r0;
                                    uint32_t kNow = (rem > L.kRow) ? L.kRow : rem;
                                    if (rem > kNow && rem - kNow < DtypeTraits<T>::C0K) {
                                        kNow = rem - DtypeTraits<T>::C0K;
                                    }
                                    if (kNow < DtypeTraits<T>::C0K || kNow > L.kRow) {
                                        kNow = rem;   /* cannot split fractal-safely: one round */
                                    }
                                    ch::CopyInNd2Nz<T>(
                                        a1, xhTGM[(jBase + j0) * L.kTot + t0 * L.mClus +
                                                      t * L.mClus + clusRelS + r0],
                                        jSz, kNow, L.kTot, jSz);
                                    ch::CopyInNd2Nz<T>(
                                        b1, dgGM[(tt * L.mAll + blockBase + r0) * L.n4 +
                                                     g * L.hid + ns0],
                                        kNow, ns, L.n4, L.kRow);
                                    sh::WaitMte2ToMte1();
                                    ch::SplitA<T>(a2, a1, jSz, kNow);
                                    ch::SplitB<T>(b2, b1, L.kRow, ns);
                                    sh::WaitMte1ToM();
                                    if (first) {
                                        ch::MmadPlain(c, a2, b2, jSz, ns, kNow);
                                        first = false;
                                    } else {
                                        ch::MmadAccum(c, a2, b2, jSz, ns, kNow);
                                    }
                                    AscendC::PipeBarrier<PIPE_ALL>();
                                    r0 += kNow;
                                }
                            }
                        }
                        sh::WaitMToFix();
                        if constexpr (sizeof(T) == 2) {
                            AscendC::LocalTensor<float> cubF(
                                cub.template ReinterpretCast<float>());
                            ch::DrainToF32(cubF, c, jSz, ns, SPLIT);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            const uint32_t halfR = ch::CeilDiv(jSz, 2);
                            AscendC::Cast(cub[0], cubF[0], AscendC::RoundMode::CAST_RINT,
                                          halfR * ns);
                        } else {
                            ch::DrainToUB(cub, c, jSz, ns, SPLIT);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        sh::WaitFixToM();
                        sh::CubeSignalVec();
                    }
                }
            }
        }
        return;
    }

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
                    /* v1.3: dW runs ONCE per cluster (row-independent output), so the K
                     * extent is the CLUSTER's rows, walked per (t, row-segment): a
                     * segment never crosses a t boundary (dG rows are contiguous only
                     * inside one t), and the greedy shrink keeps every segment at or
                     * above the fractal width so no Mmad sees a sub-fractal K tail
                     * (19 -> 11+8, 41 -> 16+16+9). The per-chunk tc*mBlk form corrupted
                     * w_grad below C0F, measured 2026-09-05. */
                    const uint32_t clusRel = blockBase % L.mClus;
                    for (uint32_t t = 0; t < tc; ++t) {
                        const uint32_t tt = t0 + t;
                        for (uint32_t r0 = 0; r0 < L.mClus;) {
                            uint32_t rem = L.mClus - r0;
                            uint32_t kNow = (rem > L.kRow) ? L.kRow : rem;
                            if (rem > kNow && rem - kNow < DtypeTraits<T>::C0K) {
                                kNow = rem - DtypeTraits<T>::C0K;
                            }
                            if (kNow < DtypeTraits<T>::C0K || kNow > L.kRow) {
                                kNow = rem;   /* cannot split fractal-safely: one round */
                            }
                            ch::CopyInNd2Nz<T>(a1, xhTGM[(jBase + j0) * L.kTot + t0 * L.mClus +
                                                             t * L.mClus + clusRel + r0],
                                                   jSz, kNow, L.kTot, jSz);
                            ch::CopyInNd2Nz<T>(b1, dgGM[(tt * L.mAll + blockBase + r0) * L.n4 +
                                                             g * L.hid],
                                                   kNow, L.hid, L.n4, L.kRow);
                            sh::WaitMte2ToMte1();
                            ch::SplitA<T>(a2, a1, jSz, kNow);
                            ch::SplitB<T>(b2, b1, L.kRow, L.hid);
                            sh::WaitMte1ToM();
                            if (first) {
                                ch::MmadPlain(c, a2, b2, jSz, L.hid, kNow);
                                first = false;
                            } else {
                                ch::MmadAccum(c, a2, b2, jSz, L.hid, kNow);
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                            r0 += kNow;
                        }
                    }
                }
                sh::WaitMToFix();
                if constexpr (sizeof(T) == 2) {
                    /* fp16 phase-C: fp32 drain (quant-free, dual-legal) + vector Cast.
                     * The quantizing dual-drain left the second M half's columns NaN
                     * from col hReal/2 on every h-feature row (measured); the fwd's
                     * fp32-drain+Cast pattern sidesteps the fp16 Fixpipe entirely. */
                    AscendC::LocalTensor<float> cubF(
                        cub.template ReinterpretCast<float>());
                    ch::DrainToF32(cubF, c, jSz, L.hid, SPLIT);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const uint32_t half = ch::CeilDiv(jSz, 2);
                    /* each subcore casts ITS OWN half (VECOUT is per-subcore; the base
                     * address `cub` names this core's own buffer) */
                    AscendC::Cast(cub[0], cubF[0], AscendC::RoundMode::CAST_RINT,
                                  half * L.hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    ch::DrainToUB(cub, c, jSz, L.hid, SPLIT);
                }
                /* ⚠ WITHOUT THIS THE NEXT ROUND'S Mmad OVERWRITES L0C WHILE THIS DRAIN IS STILL
                 * READING IT. Phases A and B get away without it only because their next round
                 * opens with `CubeWaitVec`, which is a full PipeBarrier; phase C's wait sits just
                 * before the drain, so nothing separates the drain from the following Mmad.
                 * ⚠ The PIPE_ALL fence is the fwd-verified form: fp16 issues TWO Fixpipes
                 * per drain, and WaitFixToM fences only the LAST FIX event -- the first
                 * Fixpipe (subcore 0's half) could still be in flight when the AIVs wake
                 * (measured: exactly sub0's rows correct, sub1's garbage, on jSz==jChunk
                 * chunks). */
                AscendC::PipeBarrier<PIPE_ALL>();
                sh::WaitFixToM();
                sh::CubeSignalVec();
            }
        }
    }
}

template <typename T>
__aicore__ inline void DwVector(AscendC::GlobalTensor<T> wParGM,
                                AscendC::GlobalTensor<float> wParFGM, uint32_t subIdx,
                                const Layout& L, uint32_t gateOrder, bool accum = false)
{
    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    AscendC::LocalTensor<T> cub(AscendC::TPosition::VECOUT, L.dwCub,
                                    ch::CeilDiv(L.jChunk, 2) * (L.dwSlab ? L.dwNS : L.hid));
    /* v1.2 row chunks: with several chunks per cluster, every chunk after the first
     * ACCUMULATES into the cluster's wPar partial (read-modify-add) instead of
     * overwriting it -- otherwise only the last chunk's dW survives. L.t1 is free
     * here (ReduceWGrad uses it only after the SyncAll). */
    AscendC::LocalTensor<T> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);

    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        for (uint32_t j0 = 0; j0 < jTot; j0 += L.jChunk) {
            const uint32_t jSz = (jTot - j0 < L.jChunk) ? (jTot - j0) : L.jChunk;
            const ch::RowStripe st = ch::DrainStripe(jSz, SPLIT, subIdx);
            /* v1.4 N-slabbing: the round is per (j0, g, ns) on BOTH sides -- DwCube drains
             * one [jSz, ns] slab per round, this loop consumes exactly that slab. Every
             * store below addresses the [ns0, ns0+ns) window of the gate's segment. */
            const uint32_t nW = L.dwSlab ? L.dwNS : L.hid;
            for (uint32_t g = 0; g < GATES; ++g) {
                for (uint32_t ns0 = 0; ns0 < L.hid; ns0 += nW) {
                    const uint32_t ns = (L.hid - ns0 < nW) ? (L.hid - ns0) : nW;
                sh::VecSignalCube();
                sh::VecWaitCube();
                AscendC::PipeBarrier<PIPE_ALL>();
                if (L.seqMax == 0) {
                    /* Degenerate seq_len_max == 0: DwCube's t0 loop never ran, so the
                     * L0C tile (and the drained cub) hold UNINITIALISED data -- w_grad
                     * must be exactly zero (no timestep contributes). Write zeros
                     * (fp16: into the fp32-view partial plane). */
                    if constexpr (sizeof(T) == 2) {
                        AscendC::LocalTensor<float> zrowF(AscendC::TPosition::VECCALC,
                                                         L.t3, ns);
                        AscendC::Duplicate<float>(zrowF, 0.0f, ns);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint32_t n4F = GATES * L.hid;
                        for (uint32_t r = 0; r < st.count; ++r) {
                            AscendC::DataCopy(wParFGM[(size_t)(jBase + j0 + st.base + r) * n4F +
                                                       gCol[g] * L.hid + ns0],
                                              zrowF, ns);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    } else {
                        AscendC::LocalTensor<T> zrow(AscendC::TPosition::VECCALC, L.t3, ns);
                        AscendC::Duplicate<T>(zrow, static_cast<T>(0), ns);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (uint32_t r = 0; r < st.count; ++r) {
                            AscendC::DataCopy(wParGM[(jBase + j0 + st.base + r) * L.n4 +
                                                      gCol[g] * L.hid + ns0],
                                              zrow, ns);
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    continue;
                }
                /* fp16 stores the w_grad partials in WS as FP32 (2x elements per fp16
                 * row -- the region is sized for it in the tiling): the fp32->fp16
                 * vector Cast on this path produced NaN/inf garbage (measured: every
                 * fp16 case, all fractals, while a scalar copy of the same fp32 values
                 * was clean), and fp32 partials also remove the reduce's fp16 rounding.
                 * The row stride in FP32 elements is L.n4/2. */
                if constexpr (sizeof(T) == 2) {
                    AscendC::LocalTensor<float> cubF2(cub.template ReinterpretCast<float>());
                    /* fp32 partial row stride: GATES*hid FP32 elements (one gate segment
                     * per hid values) -- NOT n4/2 (n4 counts fp16 elements incl. pad
                     * columns; n4/2 halved the true stride and made rows overlap:
                     * measured 4000+ drifting inf). */
                    const uint32_t n4F = GATES * L.hid;
                    AscendC::DataCopyExtParams pf;
                    pf.blockCount = 1;
                    pf.blockLen = ns * sizeof(float);
                    pf.srcStride = 0;
                    pf.dstStride = 0;
                    for (uint32_t r = 0; r < st.count; ++r) {
                        const size_t dstF = (size_t)(jBase + j0 + st.base + r) * n4F +
                                            gCol[g] * L.hid + ns0;
                        if (accum) {
                            AscendC::LocalTensor<float> accF(
                                AscendC::TPosition::VECCALC, L.t1, ns);
                            AscendC::DataCopy(accF, wParFGM[dstF], ns);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Add(accF, accF, cubF2[r * ns], ns);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(wParFGM[dstF], accF, ns);
                        } else {
                            AscendC::DataCopyPad(wParFGM[dstF], cubF2[r * ns], pf);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    for (uint32_t r = 0; r < st.count; ++r) {
                        const size_t dst = (size_t)(jBase + j0 + st.base + r) * L.n4 +
                                           gCol[g] * L.hid + ns0;
                        if (accum) {
                            AscendC::DataCopy(acc, wParGM[dst], ns);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Add(acc, acc, cub[r * ns], ns);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::DataCopy(wParGM[dst], acc, ns);
                        } else {
                            AscendC::DataCopy(wParGM[dst], cub[r * ns], ns);
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                }
            }
        }
    }
}

/* =============================================================================================
 * Deterministic reduction helpers -- called by cluster 0's AIV-0 after SyncAll<true>().
 * Each reads per-cluster partials from workspace and sums them in a fixed order.
 * =========================================================================================== */

template <typename T>
__aicore__ inline void ReduceWGrad(AscendC::GlobalTensor<T> oWRedGM,
                                    AscendC::GlobalTensor<T> wsGM,
                                    AscendC::GlobalTensor<float> wParFGM,
                                    const BlockLstmGradTilingData& tdp, const Layout& L)
{
    AscendC::LocalTensor<T> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<T> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);
    AscendC::LocalTensor<float> accF(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<float> tmpF(AscendC::TPosition::VECCALC, L.t2, L.hid);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (tdp.gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    /* w_grad lands in a PACKED WS plane [padI+padH, 4*hReal]: each row's REAL columns
     * are CONTIGUOUS (gate g at g*hReal -- no per-gate pad gaps). The odd-shape segment
     * scatter in the entry assumes packed real columns; a per-gate padded layout
     * (g*padH) would make it read the inter-gate gap garbage at odd H (measured:
     * w_grad mare 4e6-8e7 on every odd-H case). Real Wx row j -> WS row j; real Whh
     * row q -> WS row padI+q (the I->padI gap rows are never written; the scatter
     * skips them by construction).
     * ⚠ DataCopyPad on BOTH moves: hReal can be ODD (68/100 bytes, not 32B multiples)
     * and plain DataCopy silently truncates sub-32B counts. */
    const uint32_t iReal = tdp.inputSize;
    const uint32_t hReal = tdp.hiddenSize;
    const uint32_t rowW = GATES * hReal;                   // packed real row width

    if (L.recSlab) {
        /* v1.5: the [hid]-wide accumulators do not survive at slab scale (t1/t2 are
         * [rowsMax, recHS] slabs now). The reduce runs in column segments out of
         * offset-0 scratch -- everything is dead after SyncAll -- reading the fp32
         * partials directly and writing the packed real row per (row, gate, segment)
         * with the same byte-granular PadOut form the non-slab path uses per gate. */
        const uint32_t segW = (L.hid < 8192) ? L.hid : 8192;
        AscendC::LocalTensor<float> accF(AscendC::TPosition::VECCALC, 0, segW);
        AscendC::LocalTensor<float> tmpF(AscendC::TPosition::VECCALC, segW * sizeof(float),
                                         segW);
        const uint32_t n4F = GATES * L.hid;
        const size_t cStride = (size_t)(L.in + L.hid) * n4F;
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t jTot = (half == 0) ? L.in : L.hid;
            const uint32_t jBase = (half == 0) ? 0 : L.in;
            const uint32_t jReal = (half == 0) ? iReal : hReal;
            for (uint32_t j = 0; j < jTot; ++j) {
                if (j >= jReal) {
                    continue;                              // pad row: no GM row exists
                }
                const uint32_t wsRow = (half == 0) ? j : (L.in + j);
                for (uint32_t g = 0; g < GATES; ++g) {
                    for (uint32_t s0 = 0; s0 < L.hid; s0 += segW) {
                        const uint32_t sn = (L.hid - s0 < segW) ? (L.hid - s0) : segW;
                        const uint32_t snR =
                            (hReal > s0) ? ((hReal - s0 < sn) ? (hReal - s0) : sn) : 0;
                        if (snR == 0) {
                            continue;                      // pad-only segment
                        }
                        AscendC::DataCopy(
                            accF, wParFGM[(jBase + j) * n4F + gCol[g] * L.hid + s0], sn);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        for (uint32_t c = 1; c < tdp.blockDim; ++c) {
                            AscendC::DataCopy(
                                tmpF,
                                wParFGM[(size_t)c * cStride + (jBase + j) * n4F +
                                        gCol[g] * L.hid + s0],
                                sn);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Add(accF, accF, tmpF, sn);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                        AscendC::DataCopyExtParams po;
                        po.blockCount = 1;
                        po.blockLen = snR * sizeof(float);
                        po.srcStride = 0;
                        po.dstStride = 0;
                        AscendC::DataCopyPad(
                            oWRedGM[(size_t)wsRow * rowW + gCol[g] * hReal + s0], accF, po);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    AscendC::DataCopyExtParams pr;
    pr.blockCount = 1;
    pr.blockLen = hReal * sizeof(T);
    pr.srcStride = 0;
    pr.dstStride = 0;
    AscendC::DataCopyExtParams prF;
    prF.blockCount = 1;
    prF.blockLen = L.hid * sizeof(float);
    prF.srcStride = 0;
    prF.dstStride = 0;
    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        const uint32_t jReal = (half == 0) ? iReal : hReal;
        for (uint32_t j = 0; j < jTot; ++j) {
            if (j >= jReal) {
                continue;                                  // pad row: no GM row exists
            }
            const uint32_t wsRow = (half == 0) ? j : (L.in + j);
            for (uint32_t g = 0; g < GATES; ++g) {
                if constexpr (sizeof(T) == 2) {
                    /* fp16: partials are stored FP32 (n4/2-strided rows); reduce in
                     * fp32, single Cast on the packed-T write below. */
                    AscendC::Duplicate<float>(accF, 0.0f, L.hid);
                    const uint32_t n4F = GATES * L.hid;   // fp32 partial row stride
                    const uint32_t cStride = (size_t)(L.in + L.hid) * n4F;
                    for (uint32_t c = 0; c < tdp.blockDim; ++c) {
                        AscendC::DataCopyPad(tmpF,
                                             wParFGM[(size_t)c * cStride +
                                                     (jBase + j) * n4F + gCol[g] * L.hid],
                                             prF, AscendC::DataCopyPadExtParams<float>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Add(accF, accF, tmpF, L.hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    AscendC::Cast(acc, accF, AscendC::RoundMode::CAST_RINT, L.hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::Duplicate<T>(acc, static_cast<T>(0), L.hid);
                    for (uint32_t c = 0; c < tdp.blockDim; ++c) {
                        AscendC::DataCopyPad(tmp, wsGM[tdp.offWPar + (size_t)c * (L.in + L.hid) * L.n4 +
                                                        (jBase + j) * L.n4 + gCol[g] * L.hid],
                                             pr, AscendC::DataCopyPadExtParams<T>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::Add(acc, acc, tmp, L.hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
                AscendC::DataCopyPad(oWRedGM[(size_t)wsRow * rowW + gCol[g] * hReal], acc,
                                     pr);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename CT, typename IT>
__aicore__ inline void ReduceBGrad(AscendC::GlobalTensor<IT> oBGM,
                                    AscendC::GlobalTensor<float> bParFGM,
                                    const BlockLstmGradTilingData& tdp, const Layout& L)
{
    /* b_grad partials are FP32 in WS for both dtypes; fp32 adds all the way down and the
     * ONLY rounding is the scalar cast into the [4H] staging row. */
    AscendC::LocalTensor<float> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<float> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (tdp.gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    if (L.recSlab) {
        /* v1.5: the [4H] packed staging row cannot exist at slab scale (it alone is
         * UB-sized). The reduce sums the per-worker fp32 partials IN SEGMENTS straight
         * back into worker 0's row -- the entry's scatter then moves that row to the
         * real tensor through the same (segmented, odd-tolerant) ScatterTensor the
         * w_grad leg uses. */
        const uint32_t segW = (L.hid < 8192) ? L.hid : 8192;
        AscendC::LocalTensor<float> accS(AscendC::TPosition::VECCALC, 0, segW);
        AscendC::LocalTensor<float> tmpS(AscendC::TPosition::VECCALC, segW * sizeof(float),
                                         segW);
        const uint32_t cStrideS = GATES * L.hid;       // fp32 partial row stride
        /* v1.5.1.1: rows are (s, chunk, worker)-disjoint -- sum the whole
         * [workers * steps * rowChunks] set. */
        const uint32_t rows = tdp.blockDim * 2 * L.steps * L.rowChunks;
        for (uint32_t s0 = 0; s0 < L.n4; s0 += segW) {
            const uint32_t sn = (L.n4 - s0 < segW) ? (L.n4 - s0) : segW;
            AscendC::DataCopy(accS, bParFGM[s0], sn);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t c = 1; c < rows; ++c) {
                AscendC::DataCopy(tmpS, bParFGM[(size_t)c * cStrideS + s0], sn);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Add(accS, accS, tmpS, sn);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopy(bParFGM[s0], accS, sn);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        (void)gCol;
        return;
    }

    /* ONE contiguous [4H] write from an assembled staging row: per-gate writes would
     * base at g*H*esz -- NOT 32B-aligned for odd H. The tensor base is aligned and the
     * byte-granular length is legal. (The staging row is IT-typed via a byte
     * reinterpret of the L.t3 float region: ReinterpretCast keeps the BYTE position,
     * unlike a fresh LocalTensor<IT> whose offset would be in IT elements.) */
    AscendC::LocalTensor<CT> allF(AscendC::TPosition::VECCALC, L.t3, L.n4);
    AscendC::LocalTensor<IT> all = allF.template ReinterpretCast<IT>();
    const uint32_t hReal = tdp.hiddenSize;
    const uint32_t cStride = GATES * L.hid;           // fp32 partial row stride
    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::Duplicate<float>(acc, 0.0f, L.hid);
        for (uint32_t c = 0; c < tdp.blockDim * 2; ++c) {
            AscendC::DataCopy(tmp, bParFGM[(size_t)c * cStride + g * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(acc, acc, tmp, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t j = 0; j < hReal; ++j) {
            all.SetValue(gCol[g] * hReal + j, static_cast<IT>(acc.GetValue(j)));
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams pb;
    pb.blockCount = 1;
    pb.blockLen = GATES * hReal * sizeof(IT);
    pb.srcStride = 0;
    pb.dstStride = 0;
    AscendC::DataCopyPad(oBGM, all, pb);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename CT, typename IT>
__aicore__ inline void ReducePeepGrad(__gm__ IT* wciOut, __gm__ IT* wcfOut,
                                      __gm__ IT* wcoOut,
                                      AscendC::GlobalTensor<float> peepFGM,
                                      const BlockLstmGradTilingData& tdp, const Layout& L)
{
    /* Peep partials are FP32 in WS for both dtypes; fp32 adds all the way down and the
     * ONLY rounding is the one cast (fp16) into the output staging. */

    __gm__ IT* peepOut[3] = {wciOut, wcfOut, wcoOut};

    if (L.recSlab) {
        /* v1.5: same segment discipline as ReduceWGrad -- offset-0 scratch, fp32 adds
         * over the padded plane, one Cast + byte-granular PadOut per (plane, segment)
         * for the packed real output row (its base is the aligned tensor base, so odd
         * real lengths stay legal). */
        const uint32_t segW = (L.hid < 8192) ? L.hid : 8192;
        AscendC::LocalTensor<float> accS(AscendC::TPosition::VECCALC, 0, segW);
        AscendC::LocalTensor<float> tmpS(AscendC::TPosition::VECCALC, segW * sizeof(float),
                                         segW);
        AscendC::LocalTensor<CT> ostF(AscendC::TPosition::VECCALC, 2 * segW * sizeof(float),
                                      segW + 16);
        AscendC::LocalTensor<IT> ost = ostF.template ReinterpretCast<IT>();
        const uint32_t workers = tdp.blockDim * 2 * L.steps * L.rowChunks;   /* v1.5.1.1: (s, ck, worker) rows */
        for (uint32_t p = 0; p < 3; ++p) {
            AscendC::GlobalTensor<IT> outGT;
            outGT.SetGlobalBuffer(peepOut[p]);
            AscendC::DataCopyExtParams pp;
            pp.blockCount = 1;
            pp.srcStride = 0;
            pp.dstStride = 0;
            for (uint32_t s0 = 0; s0 < L.hid; s0 += segW) {
                const uint32_t sn = (L.hid - s0 < segW) ? (L.hid - s0) : segW;
                const uint32_t snR =
                    (tdp.hiddenSize > s0)
                        ? ((tdp.hiddenSize - s0 < sn) ? (tdp.hiddenSize - s0) : sn)
                        : 0;
                AscendC::DataCopy(accS, peepFGM[(size_t)p * L.hid + s0], sn);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t c = 1; c < workers; ++c) {
                    AscendC::DataCopy(tmpS,
                                      peepFGM[(size_t)c * 3 * L.hid + p * L.hid + s0], sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Add(accS, accS, tmpS, sn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                if (snR == 0) {
                    continue;                      // pad-only segment: no output columns
                }
                pp.blockLen = snR * sizeof(IT);
                if constexpr (sizeof(CT) != sizeof(IT)) {
                    const uint32_t cn = (sn + 15) & ~15u;
                    AscendC::Cast(ost, accS, AscendC::RoundMode::CAST_RINT, cn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyPad(outGT[s0], ost, pp);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::DataCopyPad(outGT[s0], accS, pp);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    for (uint32_t p = 0; p < 3; ++p) {
        /* v1.5.2: tree-structured worker sum. The sequential chain over up to 64 fp32
         * rows amplified rounding on the peep grads (measured 2026-09-08: f_062/f_082
         * dwcf/dwci rmse_ratio 1.7-1.8 vs the GPU third party, L1 gate 1.5). Four
         * interleaved accumulators plus a pairwise combine cut the sum depth by 4x;
         * everything stays in UB (no WS read-modify-write). */
        AscendC::LocalTensor<float> a0(AscendC::TPosition::VECCALC, L.t1, L.hid);
        AscendC::LocalTensor<float> a1(AscendC::TPosition::VECCALC, L.t2, L.hid);
        AscendC::LocalTensor<float> a2(AscendC::TPosition::VECCALC, L.t3, L.hid);
        AscendC::LocalTensor<float> a3(AscendC::TPosition::VECCALC, L.gco, L.hid);
        AscendC::LocalTensor<float> row(AscendC::TPosition::VECCALC, L.zbuf, L.hid);
        AscendC::Duplicate<float>(a0, 0.0f, L.hid);
        AscendC::Duplicate<float>(a1, 0.0f, L.hid);
        AscendC::Duplicate<float>(a2, 0.0f, L.hid);
        AscendC::Duplicate<float>(a3, 0.0f, L.hid);
        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t nRows = tdp.blockDim * 2;
        for (uint32_t c = 0; c < nRows; ++c) {
            AscendC::DataCopy(row, peepFGM[(size_t)c * 3 * L.hid + p * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            if ((c & 3) == 0) {
                AscendC::Add(a0, a0, row, L.hid);
            } else if ((c & 3) == 1) {
                AscendC::Add(a1, a1, row, L.hid);
            } else if ((c & 3) == 2) {
                AscendC::Add(a2, a2, row, L.hid);
            } else {
                AscendC::Add(a3, a3, row, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::Add(a0, a0, a1, L.hid);
        AscendC::Add(a2, a2, a3, L.hid);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(a0, a0, a2, L.hid);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<IT> outGT;
        outGT.SetGlobalBuffer(peepOut[p]);
        AscendC::DataCopyExtParams pp;
        pp.blockCount = 1;
        pp.blockLen = tdp.hiddenSize * sizeof(IT);
        pp.srcStride = 0;
        pp.dstStride = 0;
        if constexpr (sizeof(CT) != sizeof(IT)) {
            /* fp16 output: one vector Cast off the fp32 accumulator. Count rounded to
             * 16 so the half-sized destination stays on 32B boundaries (the float
             * layout only guarantees padH % 8 == 0). The tail past hReal is never
             * written -- DataCopyPad below moves exactly hReal*esz bytes. */
            AscendC::LocalTensor<CT> ostF(AscendC::TPosition::VECCALC, L.t3, L.hid);
            AscendC::LocalTensor<IT> ost = ostF.template ReinterpretCast<IT>();
            const uint32_t cn = (L.hid + 15) & ~15u;
            AscendC::Cast(ost, a0, AscendC::RoundMode::CAST_RINT, cn);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(outGT, ost, pp);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            AscendC::DataCopyPad(outGT, a0, pp);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace blg

#endif  // BLOCK_LSTM_GRAD_IMPL_H
