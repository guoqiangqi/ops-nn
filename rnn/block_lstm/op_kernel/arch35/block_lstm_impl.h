/*!
 * \file block_lstm_impl.h
 * \brief BlockLSTM forward: AIC datapath, AIV helpers, sync, time loop, input projection.
 * Merged from cube_helper.h, vec_helper.h, sync_helper.h, fwd_loop_impl.h, proj_impl.h.
 */
#ifndef BLOCK_LSTM_IMPL_H
#define BLOCK_LSTM_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
/* ⚠ NO GLOBAL T HERE. This impl is TEMPLATE-ONLY: every dtype-dependent
 * function lives in a `template <typename T> namespace ...` (see below) and the
 * single kernel entry (block_lstm.cpp) dispatches <float> / <half> at runtime by
 * tiling key -- the same single-TU style as dynamic_rnn / layer_norm_v3, so no
 * build-system dtype macros are needed. `T` must be half or float. */
#include "block_lstm_tiling.h"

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
 * L1 and UB are laid out by each kernel's own Bump, not here; this type owns only the L0 side.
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
/* 2026-09-05: the floor-at-2 is REMOVED. The forward only ever calls this with m >= 2
 * (PickRowsPerBlock leaves >= 2 rows per cluster), so the floor only ever fired on the
 * GRAD's row-chunked dX rounds with mNow == 1 -- where "floor at 2" makes the Mmad read
 * a phantom second M row of stale L0A and the measured x_grad came back wrong on every
 * T=1/seqMax=1 chunked case. m is now passed through as-is; if the hardware ever
 * rejects m==1 outright that shape is refused by the grad tiling's minM=2 gate
 * (grad_budget.h), never silently corrupted here. */
CH_BOTH uint32_t MmadM(uint32_t m) { return m; }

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
    mp.unitFlag = 0;
    mp.disableGemv = true;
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
    mp.unitFlag = 0;
    mp.disableGemv = true;
    mp.unitFlag = 0;
    mp.disableGemv = true;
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
    mp.unitFlag = 0;
    mp.disableGemv = true;
    mp.unitFlag = 0;
    mp.disableGemv = true;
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
/* ⚠⚠ QUANT AND DUAL-DST ARE MUTUALLY EXCLUSIVE ON THE L0C->UB PATH (measured
 * as an AICORE_EXCEPTION on real Ascend 950PR; asserted in the toolchain's
 * FixpipeL0cToUB: "Dual destination mode can be enabled only when normal DMA or
 * NZ2ND is enabled with any other Fixpipe functions bypassed").
 *
 * This is the T-DST QUANT drain -- used ONLY by the projection, whose igates
 * workspace is T-typed. fp32 rides the no-quant M-split; fp16 needs
 * quantPre=F322F16 (L0C is fp32) so dualDstCtl is forbidden, and the cube
 * issues TWO single-destination Fixpipes, one per M half, each targeting the
 * owning subcore's VECOUT via subBlockId. Stripe math UNCHANGED (CeilDiv
 * halves) -- cross-core flag rounds stay paired.
 * The main loop uses ch::DrainToF32 instead: the vector chain is fp32 for
 * BOTH dtypes, so it never quantizes and dualDstCtl is always legal. */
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

/* The MAIN-LOOP drain: fp32 destination, no quant, hardware M-split (dualDstCtl=0b01).
 * The vector chain is fp32 for both dtypes (repo convention -- bidirection_lstm fp16 and
 * dynamic_rnn LstmFP16 compute gates/state in fp32; L0C already accumulates fp32), so the
 * quant/dualDst exclusion never applies here and the fp16 two-Fixpipe hack is not needed.
 * fp32 output is bit-identical to DrainToUB<T=float>; fp16 gains the un-quantized chain. */
__aicore__ inline void DrainToF32(const AscendC::LocalTensor<float>& ub,
                                  const AscendC::LocalTensor<float>& l0c, uint32_t m, uint32_t n,
                                  bool splitM)
{
    AscendC::FixpipeParamsArch3510<AscendC::CO2Layout::ROW_MAJOR> fp;
    fp.nSize = n;
    fp.srcStride = CeilAlign(m, CUBE_BLOCK);
    fp.dstStride = n;
    /* ⚠ subBlockId MUST be set in BOTH branches. The splitM branch left it
     * UNINITIALISED -- reading whatever the caller's stack frame happened to
     * leave there. v1.0's call sites lucked into a benign value; the wave
     * projection's did not: the AIV1 half of every gate's drain landed one drain
     * plane off, so subcore-1's scatter wrote gate g's rows with gate g+1's data
     * (measured, x=0 isolation: sub1's plane[g] == sub0's plane[g+1], exact to
     * 1e-7 -- a deterministic one-plane shift, invariant to every fence, BT-slot
     * and loop-structure change attempted). */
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

using namespace ch;

/* =============================================================================================
 * ODD-SHAPE GM ACCESS (Scheme A, all-MTE)
 *
 * The MTE rule, measured on real Ascend 950PR (see the probe series that closed this): a burst
 * copy's GM START ADDRESS must be 32B-aligned; the LENGTH may be byte-granular; the UB side is
 * hardware-managed. Row-major GM tensors with H*esz % 32 != 0 (odd H fp32 / H%16 fp16) or odd I
 * therefore have UNALIGNED row bases that no per-row DataCopyPad can touch -- the crash was an
 * AICORE_EXCEPTION with MTE error info set, on exactly and only those shapes.
 *
 * Two fix classes below, both pure MTE + vector (no unproven intrinsics):
 *   1. ALIGNED-CHUNK READ + vector shift-extract: read [start & ~31, end | 31] (neighbour-row
 *      bytes are legal to READ -- they are inside the same tensor allocation, clamped at the
 *      tensor's own edges), then shift the payload left by (start & 31) bytes in the vector unit.
 *   2. 32B-SEGMENT SCATTER WRITE: partition the OUTPUT tensor by global 32B segments; each
 *      segment has exactly one owner AIV (seg % workers); the owner vector-gathers the segment's
 *      content -- a segment spans at most 2 adjacent rows -- and writes it with ONE aligned
 *      burst whose length is 32B (byte-tail for the tensor's last segment).
 *
 * Aligned shapes (rowEszt % 32 == 0) take NONE of this: every helper early-outs, so the aligned
 * path's generated code and cost are unchanged.
 * ------------------------------------------------------------------------------------------ */
namespace odda {

using ch::CeilDiv;
using ch::CeilAlign;
constexpr uint32_t BLK = 32;   // MTE addressing granularity, in BYTES

/* True when a [*, n] GM tensor's rows are legal per-row MTE targets (row stride a 32B multiple).
 * All odd-shape machinery keys off this single predicate. */
CH_BOTH bool RowsAligned(uint32_t n, uint32_t esz) { return (n * esz) % BLK == 0; }

/* ---- Fix class 1: aligned-chunk read + vector shift-extract ------------------------------ */
/* Reads rowElems elements of dtype T from `gm + start` (byte address `byteStart`, possibly
 * unaligned) into `dst` (UB, dstIdx elements already positioned). `stage` must hold
 * rowElems + 8 elements of T (the chunk overshoot). Clamps reads to [tensorByteBase,
 * tensorByteEnd): the caller passes the tensor's byte extent so edge chunks never touch
 * bytes outside the user allocation (the runtime only guarantees alignment at the BASE).
 *
 * Implementation: the covering aligned chunk [a0, a1) is copied with ONE DataCopyPad
 * (a0 32B-aligned inside the tensor, length a1-a0 bytes, byte-granular). The payload then
 * sits at byte offset (byteStart - a0) inside `stage`; one vector-shift right by that many
 * BYTES moves it to the front. The shift uses element-width moves: for fp32/fp16 the byte
 * offset is not a multiple of esz, so the shift is a strided Gather with byte-granular
 * source addressing -- on this vector unit the portable form is a 2-step lane slide:
 * slide whole elements, then a sub-element byte fixup is IMPOSSIBLE in element space.
 * => We instead slide BYTES via uint8 reinterpretation (esz-agnostic, exact): src offset in
 *    uint8 units, dst offset 0. Vector uint8 adds with byte offset are exact. */
/* ⚠ THE SLIDE IS ALWAYS ELEMENT-ALIGNED: GM tensor bases are esz-aligned and every row
 * offset is a multiple of esz, so `shift = byteStart & 31` is a multiple of esz (fp32: 4/8/...
 * fp16: 2/4/...). dst[i] = stage[i + shiftE] is therefore an element-indexed copy with a
 * small constant source offset -- one vectorized elementwise Add against a zero plane, no
 * byte games. `stage` must hold rowElems + 32 bytes (the chunk overshoot); `zero` is a UB
 * scratch of >= rowElems + 8 elements, zeroed by the caller once. */
template <typename T>
__aicore__ inline void ReadRowUnaligned(const AscendC::GlobalTensor<T>& gm, uint32_t byteStart,
                                        uint32_t rowElems, uint32_t tensorByteEnd,
                                        const AscendC::LocalTensor<T>& dst,
                                        const AscendC::LocalTensor<T>& stage,
                                        const AscendC::LocalTensor<T>& zero)
{
    const uint32_t esz = sizeof(T);
    const uint32_t want = rowElems * esz;
    /* Clamp BOTH edges to the tensor's own byte extent: the runtime guarantees 32B
     * alignment only at the tensor BASE, so a chunk reaching before 0 or past the end
     * would touch foreign memory. Head-clamping means the payload no longer starts at
     * `shift` inside the chunk -- recompute it from the actual chunk start. */
    uint32_t lo = byteStart & ~(BLK - 1u);
    uint32_t end = byteStart + want;
    if (end > tensorByteEnd) {
        end = tensorByteEnd;
    }
    (void)zero;   /* scalar slide: no zero plane needed anymore */
    if (end <= lo || byteStart >= tensorByteEnd) {
        return;
    }
    const uint32_t headSkip = (byteStart > lo) ? (byteStart - lo) : 0;   // bytes into chunk
    const uint32_t burst = end - lo;
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = burst;       // byte-granular, from an ALIGNED base => legal
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(stage, gm[lo / esz], p, AscendC::DataCopyPadExtParams<T>());
    AscendC::PipeBarrier<PIPE_ALL>();

    const uint32_t shiftE = headSkip / esz;           // element-aligned (esz | headSkip)
    const uint32_t n = (want / esz < (end - byteStart) / esz) ? want / esz : (end - byteStart) / esz;
    /* ⚠ BOTH branches are scalar. A vector Add with an unaligned src base raises an
     * AIV exception (measured), and UB->UB DataCopy with a non-32B-multiple element
     * count silently corrupts data (measured: only the shiftE==0 rows came out wrong
     * while the scalar-slid rows were exact). SCALAR moves have neither constraint --
     * GetValue/SetValue, the idiom block_lstm_grad already uses. Cost is bounded by
     * rowElems and only the odd-shape path pays it. */
    for (uint32_t i = 0; i < n; ++i) {
        dst.SetValue(i, stage.GetValue(shiftE + i));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

/* ---- Fix class 2: 32B-segment scatter write ------------------------------------------------ */
/* Writes a real-H GM plane [rows, H] (row stride H*esz, possibly odd) from a PADDED UB source
 * plane [rows, padH] (padH*esz 32B-aligned, per-row copy impossible when H*esz%32 != 0).
 *
 * The GM tensor, viewed as a flat byte array, is partitioned into 32B segments; segment k
 * starts at planeByteBase + k*32 (planeByteBase is the caller's 32B-aligned GM base offset).
 * Each segment spans at most 2 adjacent rows; its single owner (this AIV, segments k with
 * k % workers == myId) vector-gathers both fragments from the padded source and writes ONE
 * aligned burst (32B, or the byte-tail for the last segment).
 *
 * src       padded UB plane [rows, padH]
 * gm        the OUTPUT tensor's GlobalTensor (base = tensor start)
 * rowStart  first row this plane covers (GLOBAL row index in the tensor)
 * rows      number of rows
 * hidReal   H (real columns)
 * hidPad    padH (padded plane stride)
 * staging   UB scratch >= 8 T-elements (the segment assembly buffer)
 * zero      UB scratch >= 8 T-elements, zeroed (vector ops scratch)
 */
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
    AscendC::Muls(t1, dst, (float)-1.0, n);
    if constexpr (sizeof(T) == 2) {
        AscendC::Maxs(t1, t1, (float)-11.0, n);          // clip: exp overflows fp16 past ~11.09
    }
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, (float)1.0, n);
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

/* ---------------------------------------------------------------------------------------------
 * Unified LSTM gate epilogue with peephole, forget_bias, cell_clip
 *
 *   if usePeephole:
 *     gi += wci * c_prev;  gf += wcf * c_prev
 *   gf += forgetBias
 *   i = sigmoid(gi);  f = sigmoid(gf);  g = tanh(gg)
 *   c = f * c_prev + i * g
 *   if cellClip > 0: c = clamp(c, -cellClip, cellClip)
 *   if usePeephole: go += wco * c  (uses NEW c)
 *   o = sigmoid(go)
 *   co = tanh(c);  h = o * co
 *
 * When usePeephole=0, forgetBias=0, cellClip=0: bit-identical to LstmGates above.
 * ------------------------------------------------------------------------------------------- */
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
        /* ⚠ peep weights are ONE [nRow] vector; the gate/state operands are
         * [rows, nRow] planes. AscendC::Mul is PURE ELEMENTWISE (no broadcast,
         * kernel_operator_vec_binary_intf.h) -- a flat Mul over the whole span
         * both reads wciUB past its slot (UB overrun, measured AIC_ERROR at
         * B=241 peep) and applies row r's column j the weight of row 0's column
         * r*nRow+j. Multiply ROW BY ROW: wci[j] * cc[r][j]. */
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

/* M-pipe reads (Mmad, incl. the bias table in C2) before the NEXT MTE1 write (SplitA/
 * SplitB / LoadBiasToBT) that reuses the same L0A/L0B/BT bytes. The wave loop reloads
 * the bias table INSIDE the per-gate body -- without this pairing the next gate's
 * LoadBiasToBT can overwrite the BT row the previous gate's MmadBias is still reading
 * (intermittent, data-dependent: only large-kb shapes expose it). */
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

/* fwd_loop_impl.h -- device half of the persistent LSTM FORWARD sweep, the mirror of
 * bwd_loop_impl.h. Same shape of file for the same reason: `<<<>>>` is bisheng-only sugar that
 * needs kernel and launcher in ONE translation unit, so the kernel lives in a header and each
 * caller supplies its own host half.
 *
 * ⚠ Compile with -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert AIC:AIV==2,
 * i.e. they are part of BEING a __mix__(1,2) kernel, not a tuning knob. Without them the L0C->UB
 * drain silently no-ops AND CopyUbufToCbuf degrades to a GM round trip plus a cross-core RPC --
 * both of which read as "the fusion bought nothing", not as an error.
 *
 * WHY THIS EXISTS -- and it is the same argument as the backward's, run in the other direction.
 * -------------------------------------------------------------------------------------------
 * Measured device-time attribution of a whole fwd+bwd (T=32 B=64 I=128 H=128): the persistent
 * BACKWARD does more arithmetic than the forward and costs 176.7 us in ONE launch, while the
 * per-timestep forward costs ~248 us in 64 (an `addmm` plus a cell kernel per step). The only
 * structural difference between the two halves of that same profile is persistence.
 *
 * So: W_hh^T resident in L1 for the whole sequence, c and h resident in UB, and h_t drained
 * L0C->UB then fed back UB->L1 without ever reaching GM. `2T` launches become 1.
 *
 * ⚠ It is only LEGAL to do this because the recurrence is per-row independent: h_t[b] depends only
 * on h_{t-1}[b], and W_hh is read-only and shared. No cross-block barrier is ever needed -- which
 * matters -- ⚠ an earlier note here called `AscendC::SyncAll()` a measured no-op under a raw
 * <<<>>> launch, which was WRONG (corrected in ../references/rnn-launch-economics.md: it is a real
 * grid barrier, ~0.30 us). The conclusion stands for a different reason: any other partitioning
 * would need one PER TIMESTEP, so its cost would scale with T. Batch rows
 * are therefore the ONLY legal partitioning axis, exactly as in the backward.
 *
 * WHAT STAYS OUTSIDE, AND WHY
 * ---------------------------
 * The input projection `igates = x @ W_ih^T + b` is ONE GEMM over all T and is not part of the
 * recurrence; it stays a single aten call, and BOTH biases are folded into it by the caller so the
 * kernel never touches a bias (no BT, no bias tile).
 *
 * THE HISTORY BUFFERS ARE [T+1, B, H], AND THAT IS THE POINT OF THE SHAPE
 * ----------------------------------------------------------------------
 * Slot 0 holds h_0 / c_0 and slot t+1 holds h_t / c_t. The backward wants FOUR tensors --
 * y, h_prev, c_prev, c_cur -- and all four are then contiguous SLICES of these two:
 *     y = c_cur's sibling = hAll[1:]      h_prev = hAll[:-1]
 *     c_cur = cAll[1:]                    c_prev = cAll[:-1]
 * No `torch.stack`, no `cat`, no copy. In the profile this deletes the 22 us (T=32) / 85 us
 * (T=100) of `aclnnStack` outright -- a second saving, independent of the launch count.
 *
 * `co = tanh(c_t)` is a SEPARATE [T, B, H] output with no slot 0 -- there is no co_{-1} -- and it is
 * written only when `wantCo`. Together with the four gate planes in `store` and h/c above, that is
 * all seven of TF BlockLSTM's per-timestep outputs. It is opt-in because this extension's own LSTM
 * does not want it: the backward recomputes tanh(c_t), and whether READING it beats recomputing is
 * a separate measurement, not something to presume by making the store unconditional.
 *
 * SHAPE, AND WHY N IS TILED BY GATE (the transpose of the backward's reason)
 * -------------------------------------------------------------------------
 * The GEMM is h[B, H] @ W_hh^T[H, 4H]: M=B, K=H, N=4H. At fp32 L0B would need H*4H*4 = 256 KB
 * against a 64 KB cap, so N is tiled, and the natural tile is ONE GATE (N=H): four independent
 * [m,H] products, one per gate, each into its own L0C tile and drained to its own UB plane. That
 * is strictly cheaper than the backward's K tiling -- A is the SAME for all four gates, so
 * `SplitA` is issued ONCE per timestep rather than four times -- and it hands the vector half four
 * separate gate planes, which is exactly the layout the elementwise epilogue wants.
 *
 * ⚠ THE OPERAND IS W_hh TRANSPOSED, AND THE CALLER MATERIALISES IT. Gate g of `hgates = h @ W_hh^T`
 * needs B[k][n] = W_hh[g*H+n][k], i.e. a COLUMN range of [H, 4H]. `CopyInNd2Nz` cannot transpose,
 * and whether `SplitB` (which does transpose, L1-NZ -> L0B-ZN) would absorb it is exactly the kind
 * of layout guess that yields plausible wrong numbers, so it is not guessed here. One
 * `w_hh.t().contiguous()` per layer per forward is 4H^2 elements -- about 1.5% of the work of ONE
 * of the T steps it replaces.
 *
 * SYNC (the AIV leads, as in the backward)
 * ----------------------------------------
 *   AIV   feed h_{t-1} to L1 -> VecSignalCube -> VecWaitCube -> read 4 gate planes from UB
 *   AIC   CubeWaitVec -> SplitA once, SplitB/Mmad x4 -> drain L0C->UB x4 -> CubeSignalVec
 * Both AIVs must set the V2C flag (it is a barrier, not a counter) and the cube consumes it once.
 * A subcore owning no rows still rides every round.
 */


/* Its own namespace, like gru::. bwd_loop_impl.h defines Layout / CubeLoop / VectorLoop too, with
 * different bodies; unqualified names would let the linker silently pick one.
 * ⚠ SPLIT / GATES / C0F / PickRowsPerBlock / Layout are in fwd_layout.h -- the host needs them. */
namespace fwd {

/* Dtype-aware constants for the INSTANTIATED operand type. SPLIT/GATES are dtype-blind;
 * C0F/ELEM_SZ come from the traits. The MACRO-driven fwd::C0F that used to come from
 * block_lstm_tiling.h served the two-TU scheme and is now HOST-ONLY (it feeds the budget
 * search in fp32 element units); the kernel's addressing must use the real fractal width
 * of T or fp16 reads the wrong bytes. */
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
        /* tBuf is REWRITTEN by the very next Cast -- the MTE3 read above must land first. */
        AscendC::PipeBarrier<PIPE_ALL>();
    } else {
        StoreGatePlane(storeGM[sOff], src, rows, hid, g);
    }
}

/* The L1 A-tile, [mBlk, H] NZ, compact -- so `rowsAligned` is its own aligned row count.
 * ⚠ H must be a multiple of C0F or the feedback's column blocks do not line up. */
template <typename T>
__aicore__ inline NzLayout ATileLayout(const Layout& L)
{
    return NzLayout(L.m, L.hid, DtypeTraits<T>::C0F, L.m);
}

/* ---------------------------------------------------------------------------------------------
 * Cube half
 * ------------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void CubeLoop(AscendC::GlobalTensor<T> wtGM, const Layout& L)
{
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.bElems);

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
            ch::MmadPlain(c, a2, b2, L.m, L.n, L.hid);
            if constexpr (sizeof(T) == 2) {
                /* second capture: consume the lo blocks into the SAME L0C. The barrier
                 * is load-bearing: the lo SplitA rewrites a2 on MTE1 while the hi Mmad
                 * reads it on the M pipe. */
                AscendC::PipeBarrier<PIPE_ALL>();
                const NzLayout aLay2 = ATileLayout<T>(L);
                ch::SplitA<T>(a2, a1[aLay2.ColBlock(L.hid / DtypeTraits<T>::C0F)], L.m, L.hid);
                sh::WaitMte1ToM();
                ch::MmadAccum(c, a2, b2, L.m, L.n, L.hid);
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
            ch::DrainToF32(cUB, c, L.m, L.n, SPLIT);
        }
        /* The signal must not pass while FIX drains are still in flight: it would
         * release the AIVs to read VECOUT planes the Fixpipe has not landed yet. */
        AscendC::PipeBarrier<PIPE_ALL>();
        sh::CubeSignalVec();
    }
}

/* ---------------------------------------------------------------------------------------------
 * EXPERIMENT (temporary, TF-structure alignment for the 305 investigation): the merged
 * Phase A/B. Per timestep ONE concat GEMM [x_t | h_{t-1}] @ W + b with K = padI + padH --
 * exactly TF's per-step xh*W, accumulated in ONE L0C tile per gate (x segment in kChunk
 * blocks, then the h segment as a single padH block), so the old "A + B" vector Add (the
 * NaN birthplace in the +-1e30 domain) no longer exists. The AIV half is unchanged
 * (VectorLoop with concatAB=1 skips the igates load + Add); the h tile still arrives via
 * the same FeedbackToL1 / round handshake. B tiles stream per (step, gate, k-block) from
 * the padded w copy (or the user w under wDirect) -- same addressing as proj::CubeProject,
 * with the h segment reading rows [padI, padI+padH). Revert together with the host flag.
 * ------------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void CubeLoopConcat(AscendC::GlobalTensor<T> xSrc,
                                      AscendC::GlobalTensor<T> wSrc,
                                      AscendC::GlobalTensor<T> bSrc,
                                      const Layout& L, uint32_t padI, uint32_t kChunk,
                                      uint32_t blockBase)
{
    const uint32_t m = L.m;          /* mBlk: rows per cluster, same as CubeLoop */
    const uint32_t hid = L.hid;      /* padH */
    const uint32_t inX = padI;
    const uint32_t kBlocksX = inX / kChunk;
    const uint32_t gw = GATES * L.hid;
    const uint32_t c0f = ch::C0<T>();

    /* ⚠ A1/B1 SHARE ONE PHYSICAL L1 -- the B tile must sit AFTER both A tiles
     * (the proven proj/fwd Layouts Bump-allocate exactly this way). The v1 of
     * this loop put b1 at B1:0 and the B-tile copy silently overwrote a1h/a1x
     * (measured: z degenerated to bias + W-fractal noise, 92.7% row*col
     * interaction, uncorrelated with every input). */
    const uint32_t a1hElems = L.aElems;
    const uint32_t a1xElems = CeilDiv(inX, c0f) * CeilAlign(m, CUBE_BLOCK) * c0f;
    const uint32_t b1Elems = CeilDiv(hid, c0f) * CeilAlign(kChunk, CUBE_BLOCK) * c0f;
    const uint32_t hB1Elems = CeilDiv(hid, c0f) * CeilAlign(hid, CUBE_BLOCK) * c0f;
    const uint32_t b1Alloc = b1Elems > hB1Elems ? b1Elems : hB1Elems;
    const uint32_t sliceElems = CeilDiv((kChunk > hid ? kChunk : hid), c0f) *
                                CeilAlign(m, CUBE_BLOCK) * c0f;
    const uint32_t a1hBytes = a1hElems * sizeof(T);
    const uint32_t a1xBytes = a1xElems * sizeof(T);
    const uint32_t b1Bytes = b1Alloc * sizeof(T);
    AscendC::LocalTensor<T> a1h(AscendC::TPosition::A1, 0, a1hElems);
    AscendC::LocalTensor<T> a1x(AscendC::TPosition::A1, a1hBytes, a1xElems);
    AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, a1hBytes + a1xBytes, b1Alloc);
    AscendC::LocalTensor<T> bl1(AscendC::TPosition::B1, a1hBytes + a1xBytes + b1Bytes,
                                BtElems(hid));
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, sliceElems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, hB1Elems);
    AscendC::LocalTensor<float> bt(AscendC::TPosition::C2, 0, BtElems(hid));

    for (uint32_t s = 0; s < L.steps; ++s) {
        sh::CubeWaitVec();   /* h_{t-1} landed in a1h; AIVs done reading the planes */

        /* x_t rows for this cluster: [s*B + blockBase, +mBlk) -- contiguous in
         * [T, B, padI], so one Nd2Nz covers the whole x segment of the A tile. */
        ch::CopyInNd2Nz<T>(a1x, xSrc[(size_t)(s * L.mAll + blockBase) * inX], m, inX, inX, m);
        sh::WaitMte2ToMte1();

        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            ch::CopyInFlat<T>(bl1, bSrc[g * hid], BtElems(hid));
            sh::WaitMte2ToMte1();
            ch::LoadBiasToBT(bt, bl1, hid);

            /* x segment: kBlocksX blocks of kChunk, sliced out of a1x. */
            for (uint32_t kb = 0; kb < kBlocksX; ++kb) {
                ch::CopyInNd2Nz<T>(b1, wSrc[(size_t)(kb * kChunk) * gw + g * hid],
                                   kChunk, hid, gw, kChunk);
                sh::WaitMte2ToMte1();
                ch::SplitA<T>(a2, a1x[CeilAlign(m, CUBE_BLOCK) * kb * kChunk], m, kChunk);
                ch::SplitB<T>(b2, b1, kChunk, hid);
                sh::WaitMte1ToM();
                if (kb == 0) {
                    ch::MmadBias(c, a2, b2, bt, m, hid, kChunk);
                } else {
                    ch::MmadAccum(c, a2, b2, m, hid, kChunk);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            /* h segment: ONE padH block, sourced from the AIV-fed a1h tile and the
             * W rows [padI, padI+padH). Same L0C accumulator -- the concat is the
             * K-axis sequence, not a physical contiguous A tile. */
            ch::CopyInNd2Nz<T>(b1, wSrc[(size_t)inX * gw + g * hid], hid, hid, gw, hid);
            sh::WaitMte2ToMte1();
            ch::SplitA<T>(a2, a1h, m, hid);
            ch::SplitB<T>(b2, b1, hid, hid);
            sh::WaitMte1ToM();
            ch::MmadAccum(c, a2, b2, m, hid, hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        sh::WaitMToFix();
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, L.cub[g], L.plane);
            ch::DrainToF32(cUB, c, m, L.n, SPLIT);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        sh::CubeSignalVec();
    }
}

/* ---------------------------------------------------------------------------------------------
 * Vector half. Gate order is PyTorch's i, f, g, o; `store` holds them POST-activation, which is
 * exactly what bwd_loop_impl.h reads back.
 * ⚠ hidReal: the GM tensors h_prev/cs_prev keep the REAL H, so their seed reads and the co
 * GM store are byte-granular DataCopyPad of workReal elements. Everything on UB/L1 runs in
 * padded planes (work = count * padH); the pad columns of cc/hh are seeded ZERO and stay
 * zero through the recurrence (the weights' pad columns are zero too, so the gates' pad
 * lanes receive sigmoid(0+0)=0.5 but never touch the real lanes: every plane op is
 * elementwise and the feedback Mmad's pad columns multiply by zero weights).
 * ------------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void VectorLoop(const ch::RowStripe& stripe, uint32_t blockBase,
                                  AscendC::GlobalTensor<float> igGM,
                                  AscendC::GlobalTensor<T> coAllGM,
                                  AscendC::GlobalTensor<T> h0GM,
                                  AscendC::GlobalTensor<T> c0GM, AscendC::GlobalTensor<T> hAllGM,
                                  AscendC::GlobalTensor<float> cAllGM,
                                  AscendC::GlobalTensor<T> storeGM,
                                  AscendC::GlobalTensor<T> coGM, uint32_t wantCo, const Layout& L,
                                  AscendC::GlobalTensor<T> wciGM, AscendC::GlobalTensor<T> wcfGM,
                                  AscendC::GlobalTensor<T> wcoGM,
                                  float forgetBias, float cellClip, uint32_t usePeephole,
                                  uint32_t gateOrder, uint32_t hidReal, uint32_t concatAB)
{
    /* ⚠ THE VECTOR CHAIN IS ALWAYS FP32 (repo convention: bidirection_lstm's fp16 kernel and
     * dynamic_rnn's LstmFP16 compute gates/state in fp32; L0C already accumulates fp32). GM, WS
     * and L1 operands stay T; every fp16 crossing goes through the T-sized tBuf staging plane
     * with an explicit Cast -- NEVER in place: Cast cannot cross element sizes on the same bytes
     * (fp16 writes clobber fp32 data still being read). For T=float the casts compile out and
     * the code is byte-identical to the historical fp32 path. */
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
    const NzLayout aLay = ATileLayout<T>(L);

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
        const uint32_t hTensEnd = (uint32_t)((size_t)L.mAll * hidReal * sizeof(T));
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
         * a tail Duplicate of (L.hid - hidReal) elements is 1..7 at odd H -- a
         * non-block-multiple vector count that traps the AIV and deadlocks the
         * AIC<->AIV sync (measured: peep x odd H hung in timeout/trap, i33h33
         * et al). L.hid is always a multiple of the c0 block, so the full-plane
         * Duplicate is always legal. */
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

        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid;   // igates / store, step t
        const uint32_t oOff = ((t + 1) * L.mAll + gRow) * L.hid;     // history slot t+1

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
            if (!concatAB) {
                LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
                LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 1);
                LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 2);
                LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
            }
        } else {
            // IFCO (V2): plane 1 = f, plane 2 = g(ci)
            AscendC::DataCopy(gf, u1, work);
            AscendC::DataCopy(gg, u2, work);
            if (!concatAB) {
                LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
                LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 1);
                LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 2);
                LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        /* EXPERIMENT (concatAB): the drained planes already hold the FULL z
         * ([x|h]@W+b in one L0C) -- the old A+B merge (NaN birthplace in the
         * +-1e30 domain) is skipped entirely. */
        if (!concatAB) {
            AscendC::Add(gi, gi, t1, work);
            AscendC::Add(gf, gf, t2, work);
            AscendC::Add(gg, gg, t3, work);
            AscendC::Add(go, go, t4, work);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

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
            StoreGateX<T>(gi, tBufT, storeGM, sOff, stripe.count, L.hid, work, 0);
            StoreGateX<T>(gf, tBufT, storeGM, sOff, stripe.count, L.hid, work, 1);
            StoreGateX<T>(gg, tBufT, storeGM, sOff, stripe.count, L.hid, work, 2);
            StoreGateX<T>(go, tBufT, storeGM, sOff, stripe.count, L.hid, work, 3);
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

        /* h_t for the NEXT round's cube. On the last round nobody consumes it, which is
         * harmless. ⚠ THE BARRIER IS LOAD-BEARING: the L1 write rides MTE3 while the
         * next round's V2C signal is raised from PIPE_FIX -- submission order on one
         * pipe is not completion order across pipes, and without this fence the cube
         * can read a half-landed A-tile (measured as per-run-VARYING wrong gates from
         * t>=1 on odd shapes, where the scalar-slide path widens the race window). */
        if constexpr (sizeof(T) == 2) {
            AscendC::Cast(tBufT, hh, AscendC::RoundMode::CAST_RINT, work);
            AscendC::PipeBarrier<PIPE_ALL>();
            vh::FeedbackToL1<T>(a1, tBufT, aLay, L.hid, 0, stripe);
            /* ⚠ same MTE3->V fence as the slot-0 site: tBufT is rewritten next. */
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(t1, tBufT, AscendC::RoundMode::CAST_NONE, work);
            AscendC::PipeBarrier<PIPE_ALL>();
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

/* ---- v1.1 CHUNK + SLAB recurrence ------------------------------------------------------
 *
 * The resident loops above demand all four W_hh gate tiles in L1 and fifteen full-width
 * UB planes -- the H<=128|176 and m*H<=~8K walls. This variant runs the SAME per-round
 * handshake but tiles the recurrence two ways:
 *
 *   rowChunkB: the cluster's mBlk rows run in chunks of rowChunkB (the recurrence is
 *              per-row independent, so chunks are pure extra loops -- invariant #9).
 *   hSlabB   : the hidden width runs in column slabs. Per (t, chunk, ns) round:
 *              cube:  for kb { A block [m,kt] + 4 gate B blocks [kt, hs]; MmadAccum x4 }
 *                     drain the four gate slots -> one CubeSignalVec
 *              AIV :  gate epilogue on the slab columns; cc is SLAB-MAJOR (per-slab
 *                     planes); hh stays FULL-WIDTH (the next round's A operand feeds
 *                     back whole rows, one MTE3 block per column block, same as v1.0).
 *
 * SPLIT-A note: the fp16 dual capture doubles the A K-extent (kTot = 2*hid). Under
 * slabs the A BLOCK K-extent is kTile (a slice of hid, not of kTot) and the lo capture
 * occupies the SECOND half of the hid column blocks -- the block mapping is identical
 * to v1.0, just per-kb.
 * --------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void CubeLoopSlab(AscendC::GlobalTensor<T> wtGM,
                                    AscendC::GlobalTensor<T> hAllGM, const SlabLayout& L,
                                    uint32_t steps, uint32_t mBlk, uint32_t blockBase)
{
    /* v1.2 A-SOURCE IS GM, NOT L1 FEEDBACK (the grad kernel's proven pattern): the AIV
     * stores h_{t-1} to the hAll WS plane anyway (slot t; slot 0 = h_0), and the V2C
     * round signal rides PIPE_MTE3, so it is ordered after that store -- the cube's
     * CopyInNd2Nz of the [m, k] K-slice reads landed data with no L1 feedback tile at
     * all. That removes the [m, H] L1 wall (1 MB at H=16K fp32), lets ONE loop serve
     * every H, and keeps the round accounting byte-identical (chunk entry wait +
     * steps*nSlabs - 1 preambles).
     * B stays the ORIGINAL w view read as [K=k, N=n] rectangles through the
     * transposing SplitB -- unchanged since the slab loop's first cut.
     * L1 still holds the A staging block [m, kTile] at offset 0 (written by the cube's
     * own MTE2 now) and the four B slots. */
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
        /* ⚠ TAIL-CHUNK CLAMP: mBlk need not be a multiple of the row chunk (the
         * picker halves mBlk: 241 -> 120+120+1). An unclamped last chunk reads
         * rows PAST this cluster's own mBlk block -- for the LAST cluster that is
         * past B itself (measured at B=4097/mBlk=241/chunk=120: rows [4336,4456)
         * read against B=4097 -> AIC_ERROR), and for middle clusters it
         * double-processes the NEXT cluster's rows. Clamp every m that flows into
         * the tile copy / split / mmad / drain; the NZ dst pitch stays L.m (the
         * allocation), only the LIVE row count shrinks.
         * ⚠ mWork BORROWS A ROW when the tail chunk is a single row: a 1-row
         * Nd2Nz fractal copy is not a validated configuration (measured at
         * B=241/chunk 120+120+1: the tail row's gates come out garbage under real
         * weights while the all-zero probe stays clean), so the cube works
         * CeilAlign(mChunk, 2) rows and the VECTOR's stripe still stores only
         * mChunk. The borrowed row's product lands in the other subcore's drain
         * half, which nobody reads; its A-side GM read stays inside the tensor
         * (the worst case crosses into the next hAll slot's row 0, which the
         * [T+1, B, padH] plane always owns). */
        const uint32_t mChunk = (ck + 1 < nChunks) ? L.m : (mBlk - ck * L.m);
        const uint32_t mWork = (mChunk < 2) ? 2 : mChunk;
        /* Chunk-entry wait: consumes THIS chunk's seed signal (the AIVs store h_0/c_0
         * to their WS slots before raising it). Waits per chunk: this one plus
         * (steps*nSlabs - 1) round preambles = steps*nSlabs, matching the AIVs' seed +
         * (steps*nSlabs - 1) round-end signals. */
        sh::CubeWaitVec();
        for (uint32_t t = 0; t < steps; ++t) {
            for (uint32_t ns = 0; ns < nSlabs; ++ns) {
                /* Round preamble: the AIVs finished the previous round's epilogue AND
                 * their UB reads of the drain planes (the V2C pair is a WAR barrier as
                 * much as data-ready). ⚠ ROUND 0 HAS NO PREAMBLE WAIT: its WARs (the
                 * hAll slot-0 store vs the seed feedback, drain planes vs the previous
                 * chunk's reads) are all covered by the chunk-entry wait above. A
                 * preamble wait here would need the vector's END-of-round-0 signal,
                 * which cannot fire before the cube's round-0 C2V, which cannot fire
                 * before this wait -- a circular wait (measured: every tiledB launch
                 * deadlocked at chunk 0 round 0). */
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
                /* B tile: w_hh rows [k0, k0+k) (the K/hidden axis -- ⚠ the base MUST
                 * carry k0: this multi-kb read was never green before the v1.2
                 * rewrite (the old guard refused every kBlocks > 1 shape) and its
                 * base had no k0, silently re-reading rows [0, k) every round),
                 * gate-g columns [n0, n0+n) of the PHYSICAL gate layout. */
                for (uint32_t g = 0; g < GATES; ++g) {
                    AscendC::LocalTensor<T> b1g(AscendC::TPosition::B1, L.bOffG[g], L.bElems);
                    /* parentRows = k, the ACTUAL block width -- NEVER kTile: SplitB's
                     * transpose gap math assumes the L1 NZ pitch is exactly
                     * CeilAlign(k, 16); a taller parent tile misplaces every source
                     * fractal past the first (measured: gate columns 8+ wrong
                     * whenever kTile > k). Allocation stays [kTile, hSlab]. */
                    ch::CopyInNd2Nz<T>(b1g,
                                          wtGM[(size_t)k0 * (GATES * L.hid) + g * L.hid +
                                               n0],
                                          k, n, GATES * L.hid, k);
                }
                sh::WaitMte2ToMte1();
                /* ⚠ SplitA MUST take mWork -- the SAME m the CopyIn used as dstM
                 * and the mmad will use. SplitA derives its A1 fractal srcStride
                 * from the m it is given, and the mmad derives its L0A read pitch
                 * from ITS m: any mismatch between the three reads the tile at the
                 * wrong fractal pitch and the mmad consumes a fresh/stale mix
                 * (measured B=241 chunk 120+120+1: the 1-row tail's gates came out
                 * as h_0-blended garbage, decoded analytically with constant w).
                 * Full chunks have mWork == L.m, which is why only ragged tails
                 * ever showed it. The A1/A2 allocations are sized for L.m rows, so
                 * a compact [mWork, k] tile always fits. */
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

/* Slab vector half. Same contract as VectorLoop, per (t, ns) round:
 *   VecWaitCube -> copy the four drain slabs out of VECOUT -> gate epilogue on the
 *   slab's columns (cc is slab-major: cc + ns*slab plane) -> store outputs -> and at
 *   ns == nSlabs-1, feed h_t back into L1 (whole rows, all column blocks) BEFORE the
 *   round's VecSignalCube, so the next timestep's cube round sees a landed A tile.
 * Non-last rounds signal right after the drain reads (the WAR half of the pair).
 * seed: h_0/c_0 into UB, h_0 feedback into L1, then the FIRST VecSignalCube. */
template <typename T>
__aicore__ inline void VectorLoopSlab(const ch::RowStripe& stripe, uint32_t blockBase,
                                      AscendC::GlobalTensor<float> igGM,
                                      AscendC::GlobalTensor<T> coAllGM,
                                      AscendC::GlobalTensor<T> h0GM,
                                      AscendC::GlobalTensor<T> c0GM,
                                      AscendC::GlobalTensor<T> hAllGM,
                                      AscendC::GlobalTensor<float> cAllGM,
                                      AscendC::GlobalTensor<T> storeGM,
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
    const bool oddH = !odda::RowsAligned(hidReal, sizeof(T));
    (void)oddH;

    for (uint32_t ck = 0; ck < nChunks; ++ck) {
    /* Every chunk is a full independent recurrence over its own rows: seeds, all t
     * steps, all slabs, and its own seed-signal / round-signal sequence. The chunk's
     * first global row is chunkBase.
     * ⚠ TAIL-CHUNK STRIPE: mBlk need not divide the row chunk (the picker halves
     * mBlk: 241 -> 120+120+1). The stripe is PER-CHUNK now -- an unclamped one made
     * every subcore work L.m rows of the last chunk too, reading/writing rows past
     * the cluster's mBlk block (measured at B=4097: last cluster ran [4336,4456)
     * against B=4097 -> AIC_ERROR, and mid clusters double-processed the next
     * cluster's rows). A subcore whose per-chunk count is 0 rides that chunk's
     * rounds -- the V2C barrier must be served regardless. */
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
        /* ⚠ hTensEnd must span the WHOLE [B, H] tensors: the seed row bases below are
         * GLOBAL (chunkBase + ...), so a per-chunk extent (the old L.m * hidReal, a
         * copy-paste slip from the resident loop's L.mAll) makes every chunk but the
         * first clamp its ReadRowUnaligned to "already past end" and seed c_prev (and
         * h_prev) as ZERO in the odd tail-slab window -- measured: cs's last REAL
         * column (col 1024 of H=1025) wrong on 875/1025 rows, |err| = f*cs_prev,
         * analytic-probe-provable with w=b=x=0. Only the odd tail slab rides
         * ReadRowUnaligned (earlier slabs' windows are 32B-aligned DataCopyPad, which
         * carries no clamp), which is why the damage was invisible on aligned shapes
         * and on small B (single chunk). */
        const uint32_t hTensEnd = (uint32_t)((size_t)L.mAll * hidReal * sizeof(T));
        const uint32_t rowOff = (chunkBase + stripe.base) * L.hid;
        AscendC::Duplicate<float>(ccS, 0.0f, L.slab);
        AscendC::Duplicate<float>(hh, 0.0f, L.slab);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t ns = 0; ns < nSlabs; ++ns) {
            const uint32_t n0 = ns * L.hSlab;
            const uint32_t nr = (n0 + L.hSlab <= hidReal) ? L.hSlab : (hidReal - n0);
            /* ⚠ PADDED store width: the cube's feedback A-tile reads the FULL [0, padH)
             * K extent of hAll slot 0 and the wPad rows are zero, so a slot-0 pad column
             * left UNWRITTEN multiplies leftover WS garbage into NaN*0=NaN for the WHOLE
             * row (measured: 12 full rows NaN at B=1025/H=1025, the row set varying per
             * run -- a garbage-content race, not a logic error). The seed stores must
             * cover [n0, n0+n), zero-filling the tail beyond nr. */
            const uint32_t n = (n0 + L.hSlab <= L.hid) ? L.hSlab : (L.hid - n0);
            if (nr <= 0) {
                break;
            }
            const bool oddN = !odda::RowsAligned(nr, sizeof(T));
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
                    if (oddN) {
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
                    if (oddN) {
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
                    if (oddN) {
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
                    if (oddN) {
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

    /* ⚠ SIGNAL ACCOUNTING under row chunks (unchanged): per chunk the cube waits
     * steps*nSlabs times (one entry wait + steps*nSlabs - 1 round preambles) and the
     * AIV emits exactly that (this seed + one signal per round EXCEPT the chunk's
     * final round). The final round's signal is skipped on every chunk: the next
     * chunk's entry wait is released by ITS OWN seed (fired after its slot-0 stores
     * land -- an earlier signal would race the cube's A-side GM reads), and at exit
     * no unmatched set may remain (a stale V2C flag poisons the next launch's wave
     * cold-start). The signal rides PIPE_MTE3, so it is ordered after the stores. */
    sh::VecSignalCube();

    for (uint32_t t = 0; t < L.steps; ++t) {
        /* ⚠ GLOBAL row addressing: igates/hAll/cAll/store are [T, B=mAll, ...] planes,
         * so the timestep stride is mAll (the FULL batch), never L.m (the chunk width).
         * Using L.m here read/wrote 64x-wrong rows at B=8192 (chunk=128) -- the
         * out-of-bounds GM traffic is what hung the kernel for 20+ minutes. */
        const uint32_t sOff = (t * L.mAll + chunkBase + stripe.base) * GATES * L.hid;
        const uint32_t iOff = (t * L.mAll + chunkBase + stripe.base) * L.hid;
        const uint32_t oOff = ((t + 1) * L.mAll + chunkBase + stripe.base) * L.hid;
        for (uint32_t ns = 0; ns < nSlabs; ++ns) {
            sh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            const uint32_t n0 = ns * L.hSlab;
            const uint32_t n = (n0 + L.hSlab <= L.hid) ? L.hSlab : (L.hid - n0);
            const uint32_t work = stripe.count * n;

            /* v1.2 c-carry reload: c_{t-1}'s slab window from its own WS plane
             * (slot t; slot 0 was seeded). ONE strided 2D copy, the h-carry pattern
             * from the grad kernel -- the multi-slab UB array is gone. fp16 stages
             * through tBufT (T-typed) and widens once; fp32 lands directly. */
            {
                /* ⚠ FULL vs PARTIAL slab: the block-units copy only works while
                 * n*sizeof(T) is a whole 32B block. The fp16 tail slab of an odd H
                 * (n = 8) gives 16/32 = 0 BLOCKS -- an empty load, leaving ccS stale
                 * and corrupting cs's last real column (measured B=2049/H=2049 fp16:
                 * only col 2048 of cs wrong on ~100 rows, i/f/o/ci/co clean). The
                 * partial slab goes per-row with byte-granular DataCopyPad, the seed
                 * store's own pattern; full slabs keep the strided copy. */
                if (n == L.hSlab) {
                    /* cAll is an ALWAYS-fp32 plane: plain fp32 strided read. */
                    AscendC::DataCopyParams pcIn;
                    pcIn.blockCount = (uint16_t)stripe.count;
                    pcIn.blockLen = (uint16_t)(n * 4 / AscendC::ONE_BLK_SIZE);
                    pcIn.srcStride = (uint16_t)((L.hid - n) * 4 /
                                                AscendC::ONE_BLK_SIZE);
                    pcIn.dstStride = 0;
                    AscendC::DataCopy(ccS, cAllGM[(size_t)iOff + n0], pcIn);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::DataCopyExtParams pr;
                    pr.blockCount = 1;
                    pr.blockLen = n * 4;
                    pr.srcStride = 0;
                    pr.dstStride = 0;
                    for (uint32_t r = 0; r < stripe.count; ++r) {
                        AscendC::DataCopyPad(ccS[r * n], cAllGM[(size_t)iOff + n0 + r * L.hid], pr,
                                             AscendC::DataCopyPadExtParams<float>());
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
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
            AscendC::PipeBarrier<PIPE_ALL>();


            /* x-side igates for THIS slab: the [n0, n0+n) columns of each gate row, laid
             * out plane-major (one [count, n] plane per gate) so the epilogue's Add is a
             * plain contiguous op. Gate plane g lands in t1..t4 by gateOrder.
             * ONE strided DataCopy per gate (blockCount=count rows) instead of a
             * per-row/per-gate DataCopyPad loop -- at count=64 x 4 gates x nSlabs x T
             * x nChunks the element-wise loop dominated the wall clock (B=16384 timed
             * out at 21 min). Strides are 32B blocks: n is a c0 multiple so each row
             * slice is whole blocks; the source rows are (GATES*hid - n) blocks apart,
             * the destination rows contiguous (n blocks). */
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

            /* ⚠ hh-slot and co-slot MUST be distinct planes: LstmGatesFull writes
             * tanh(c) into `co` FIRST and o*tanh(c) into `hh` SECOND -- sharing one
             * plane left o*tanh(c) there, so the coAll store shipped o*tanh(c) as
             * the co output (measured: cs exact to 2e-8, co off by ~0.5*tanh(c)).
             * t4 is free here (xg[3] consumed by the Adds above; LstmGatesFull's
             * own scratch is t1/t2/t3/msk). */
            vh::LstmGatesFull(gi, gf, gg, go, ccS, t4, co, wciUB, wcfUB, wcoUB,
                              forgetBias, cellClip, usePeephole, t1, t2, t3, msk, work,
                              stripe.count);
            AscendC::PipeBarrier<PIPE_ALL>();

            /* outputs: the h/c slabs go STRAIGHT to their WS column windows (slot
             * t+1); store slab; co slab. All column-slice stores -- a contiguous
             * write would smear slab-row r onto GM row r*hSlab/hid whenever
             * hSlab < hid (measured at H=64/hs=32: cs 98% wrong incl. NaNs).
             * hAll/cAll carry the NEXT round's A operand / c carry -- the cube and
             * this loop re-read them from GM (the grad kernel's carry pattern). */
            {
                {
                    /* FULL slabs: the original strided copy (n == hSlab, so the
                     * (hSlab - n) source gap is 0 and the packed/pitch question is
                     * moot). PARTIAL (tail) slab of an odd H: the epilogue chain is
                     * PACKED [count, n] (drain dstStride=n, reload/x-side dstStride=0,
                     * LstmGatesFull over the contiguous work span), so a pitch-hSlab
                     * source gap gathers stale UB rows into hAll/cAll (measured:
                     * only col 1024 of H=1025 wrong, saturated values) -- and a
                     * zero-gap multi-block copy with blockLen==1 hung the MTE
                     * outright (measured: G1 B=1025/H=1025 AIC spin, kernel never
                     * completes). Per-row byte-granular DataCopyPad, the exact
                     * pattern the gate stores below already use. */
                    if (n == L.hSlab) {
                        AscendC::DataCopyParams pc;
                        pc.blockCount = (uint16_t)stripe.count;
                        pc.blockLen = (uint16_t)(n * sizeof(T) / AscendC::ONE_BLK_SIZE);
                        pc.srcStride = 0;
                        pc.dstStride = (uint16_t)((L.hid - n) * sizeof(T) /
                                                  AscendC::ONE_BLK_SIZE);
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
                    AscendC::LocalTensor<float> sg[4] = {gi, gf, gg, go};
                    for (uint32_t g = 0; g < GATES; ++g) {
                        if constexpr (sizeof(T) == 2) {
                            AscendC::Cast(tBufT, sg[g], AscendC::RoundMode::CAST_RINT, work);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            for (uint32_t r = 0; r < stripe.count; ++r) {
                                AscendC::DataCopyExtParams ps;
                                ps.blockCount = 1;
                                ps.blockLen = n * sizeof(T);
                                ps.srcStride = 0;
                                ps.dstStride = 0;
                                AscendC::DataCopyPad(
                                    storeGM[(size_t)sOff + r * GATES * L.hid + g * L.hid + n0],
                                    tBufT[r * n], ps);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
                        } else {
                            for (uint32_t r = 0; r < stripe.count; ++r) {
                                AscendC::DataCopyExtParams ps;
                                ps.blockCount = 1;
                                ps.blockLen = n * 4;
                                ps.srcStride = 0;
                                ps.dstStride = 0;
                                AscendC::DataCopyPad(
                                    storeGM[(size_t)sOff + r * GATES * L.hid + g * L.hid + n0],
                                    sg[g][r * n], ps);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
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
                 * wrote its column window above) -- the cube's next-round A reads are
                 * GM, so there is no L1 feedback anymore, only the release signal
                 * (PIPE_MTE3: ordered after the stores). */
                if (t != L.steps - 1) {
                    sh::VecSignalCube();
                }
            }
        }
    }
    }   // ck (row chunks)
}

}   // namespace fwd

/* ------------------------------------------------------------------------------------------- */

/* ⚠ THE STANDALONE ENTRY IS OPTIONAL, AND THAT IS NOT TIDINESS. This header is included both by
 * `ops/a5rnn_fwd_loop.asc` (which launches this entry) and, through `aclnn/op_kernel/
 * block_lstm_v2.cpp`, by `ops/a5rnn_blv2.asc` (which launches the BlockLstmV2 entry and only wants
 * fwd::CubeLoop / fwd::VectorLoop). Two TUs in one .so both defining a `__global__` is a hard
 * `multiple definition` link error -- the good kind, but it has to be resolved somewhere. */
#ifndef FWD_LOOP_NO_ENTRY
/* The standalone raw <<<>>> entry was REMOVED with the aclnn/probe path: its only consumers
 * were probes that never landed in-tree, and a __global__ in the impl header forces every
 * including TU to define it (or guard with FWD_LOOP_NO_ENTRY, as the op entry does). The op
 * path builds its own entry in block_lstm.cpp. */
#endif   // FWD_LOOP_NO_ENTRY

/* proj_impl.h -- phase A of BlockLstmV2: the input projection, written by hand.
 *
 *     igates[t, r, :] = x[t, r, :] @ w[0:I, :] + b            for the rows THIS cluster owns
 *
 * This is the FIRST of the four batched GEMMs that a pure C ABI has to own: with no torch and no
 * aclnn there is nothing to call. Its acceptance criterion is PARITY with the aten matmul it
 * replaces, not speed -- we are trading a heavily exercised vendor kernel for new surface of our
 * own, and anything short of parity is a net loss.
 *
 * ⚠⚠ PARTITIONED ON BATCH ROWS, LIKE THE RECURRENCE, AND FOR THE SAME REASON. Each cluster
 * projects exactly the rows it will then recur over, so phase B never reads another cluster's
 * bytes and the single-launch design needs no grid barrier. Partitioning the projection over
 * `T*B` instead -- the obvious choice, since the projection has no time dependence at all -- would
 * put phase B's input under another cluster's pen.
 *
 * ⚠ THE A TILE IS ORDERED (r, t), NOT (t, r): row index = r*tChunk + t. That makes each row's
 * destination in `igates` a constant stride apart, and it lines the Fixpipe M-split up with the
 * recurrence's row split whenever mBlk is even.
 *
 * ⚠ BIAS RIDES THE BIAS TABLE, NOT A VECTOR ADD. The BT broadcasts one row over all M rows in
 * hardware, so there is no "replicate b across m rows in UB" block at all -- and no broadcast-add
 * primitive is needed, which is just as well because AscendC has none at this shape.
 *
 * ⚠ K IS BLOCKED. B is [I, H] and I is an input dimension: at I=256 H=128 that tile is 128 KB
 * against L0B's 64 KB. `kChunk` divides I exactly (see op_host/proj_budget.h).
 */


namespace proj {

/* On-chip layout for one projection chunk. Same discipline as fwd::Layout: both cores build it
 * from the same scalars, which is how they agree on every address without exchanging any.
 * ⚠ inSize/hid here are the PADDED extents (padI/padH): every NZ tile on chip runs in padded
 * units. The REAL extents are carried separately by CubeProject (iReal/hReal) for the GM-side
 * reads of x/w/b, which keep the true strides and zero-fill the pad columns. */
struct Layout {
    uint32_t mBlk, tChunk, kChunk, inSize, hid, batch, steps;
    uint32_t m;                       // rows in one chunk = tChunk * mBlk
    uint32_t a1Elems, bElems, cElems;
    uint32_t rowsMax, plane;
    uint32_t bOff, biasL1Off, btOff;  // L1 / BT offsets
    uint32_t cubOff;                  // UB
    uint32_t l1Bytes, ubBytes;

    __aicore__ inline Layout(uint32_t mBlkIn, uint32_t tcIn, uint32_t kcIn, uint32_t iIn,
                             uint32_t hIn, uint32_t bIn, uint32_t tIn,
                             uint32_t dtypeSize = sizeof(float))
        : mBlk(mBlkIn), tChunk(tcIn), kChunk(kcIn), inSize(iIn), hid(hIn), batch(bIn), steps(tIn),
          m(tcIn * mBlkIn)
    {
        const uint32_t c0 = ch::C0_BYTES / dtypeSize;
        a1Elems = CeilDiv(inSize, c0) * CeilAlign(m, CUBE_BLOCK) * c0;   // [m, I]
        bElems = CeilDiv(hid, c0) * CeilAlign(kChunk, CUBE_BLOCK) * c0;  // [kChunk, H]
        cElems = CeilAlign(m, CUBE_BLOCK) * CeilAlign(hid, CUBE_BLOCK);
        rowsMax = ch::DrainRowsMax(m, fwd::SPLIT);
        plane = rowsMax * hid;

        Bump l1;
        l1.Take(a1Elems * dtypeSize);                    // A tile at offset 0
        bOff = l1.Take(bElems * dtypeSize);
        biasL1Off = l1.Take(BtElems(hid) * dtypeSize);
        l1Bytes = l1.cur;

        Bump bt;
        btOff = bt.TakeT<float>(BtElems(hid));

        Bump ub;
        cubOff = ub.Take(plane * 4);   // drain destination is ALWAYS fp32 (DrainToF32):
                                       // igates live in an fp32 workspace region
        ubBytes = ub.cur;
    }
};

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

    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;

        /* A tile: one CopyInNd2Nz per batch row, laying that row's `tc` timesteps contiguously at
         * NZ row offset r*tChunk. Consecutive timesteps of one row are B*I apart in x. */
        for (uint32_t r = 0; r < L.mBlk; ++r) {
            /* ⚠ THE OFFSET IS IN ELEMENTS, AND ONE NZ ROW IS c0 OF THEM. Inside a C0 block, row i
             * sits at i*c0 -- which is why NzLayout::ColBlock multiplies by c0 as well.
             * Writing r*tChunk here (a ROW count used as an ELEMENT offset) overlaps every batch
             * row onto the first 1/c0 of its slot: it builds fine, runs fine, and the projection
             * comes out wrong by O(1). */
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
            ch::DrainToF32(cub, c, mNow, L.hid, fwd::SPLIT);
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

    for (uint32_t ci = 0; ci < nChunk; ++ci) {
        const uint32_t t0 = ci * L.tChunk;
        const uint32_t tc = (t0 + L.tChunk <= L.steps) ? L.tChunk : (L.steps - t0);
        const uint32_t mNow = tc * L.mBlk;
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
                if (t >= tc || r >= L.mBlk) {
                    continue;                                 // L0C padding at odd m
                }
                AscendC::DataCopy(igGM[((t0 + t) * L.batch + blockBase + r) * gw + g * L.hid],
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
     * consumer instead has been measured, repeatedly, to be worse than doing nothing. */
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(igGM);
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

/* ---- v1.1 WAVE Phase A ---------------------------------------------------------------
 *
 * The resident CubeProject above holds the A tile WHOLE-K in L1 and all four gate B-tiles
 * resident -- legal only while m*padI and padH stay small, which is where the tested
 * B<=256 / I<=2048 / H<=128 ceilings came from. This variant streams EVERYTHING:
 *
 *   for t: for wave r0 (mWaveA rows): for ns (nTileA cols): for kb (kTileA rows of W):
 *       CopyIn A block [m, kb] ; SplitA ONCE
 *       for g: CopyIn B block [kTile, nTile] of gate g ; SplitB ; MmadBias/Accum
 *       drain 4 gate slots [m, nTile] -> UB ; CubeSignalVec
 *
 * - L1 holds the A block [m, kTile] and ONE B block [kTile, nTile] at a time (plus the
 *   bias row): every extent is picked by PickProjWave against the real capacities.
 * - L0C holds all four gate slots [m, nTile] simultaneously -- the A block is loaded
 *   once per (ns, kb) and reused across the four gates (the v1.0 loop's economy,
 *   preserved).
 * - The M axis moves INSIDE t: one wave covers mWave rows of ONE timestep, so the A
 *   block's CopyIn is a plain contiguous [m, kTile] slab of x[t] rows (no (r,t)
 *   interleave, no L.m == SplitA m invariant to defend -- each block is its own tile).
 * - Tails are exact: the last wave of a step carries mNow < mWave rows (Mmad's m is the
 *   real extent; the L1/L0A tile is allocated for the full mWave and the tail block
 *   simply uses fewer of its rows); the last K block carries kNow <= kTile (mp.k is
 *   honoured exactly, pad lanes do not contribute -- measured); the last N slab carries
 *   nNow <= nTile (the drain and the scatter both take the real n).
 * - Sync: identical to the resident loop -- the V2C flag is a round barrier; the first
 *   drain of all needs no CubeWaitVec, every later one does (WAR on the shared UB tile).
 *   One signal per (t, r0, ns) drain round, both AIVs ride every round.
 * - Sources: xDirect ? user x (rows already padI-wide, 32B-aligned) : ws padX. Same
 *   for w (per-gate column offset g*padH inside a 4*padH row) and b. */
struct WaveLayout {
    uint32_t mWave, kTile, nTile, inSize, hid;
    uint32_t mAl;          // CeilAlign(mWave, 16): the A/B/L0C tile row pitch
    uint32_t nAl;          // CeilAlign(nTile, 16)
    uint32_t aElems, bElems, cElems;
    uint32_t b1Off, biasOff, l1Bytes;
    uint32_t btOffArr[4];       // C2: per-gate BT slots
    uint32_t cubOff[fwd::GATES];  // ONE drain plane PER GATE -- four gates drain before
                                  // the round's single signal, so a shared plane would
                                  // leave all four reads returning gate 3's data
                                  // (v1.0's cub[g] rule)
    uint32_t cubBytes, ubBytes;

    __aicore__ inline WaveLayout(uint32_t mw, uint32_t kt, uint32_t nt, uint32_t iIn,
                                 uint32_t hIn, uint32_t dtypeSize)
        : mWave(mw), kTile(kt), nTile(nt), inSize(iIn), hid(hIn),
          mAl(ch::CeilAlign(mw, ch::CUBE_BLOCK)), nAl(ch::CeilAlign(nt, ch::CUBE_BLOCK))
    {
        const uint32_t c0 = ch::C0_BYTES / dtypeSize;
        aElems = ch::CeilDiv(kt, c0) * mAl * c0;
        bElems = ch::CeilDiv(nt, c0) * ch::CeilAlign(kt, ch::CUBE_BLOCK) * c0;
        cElems = mAl * nAl;
        b1Off = aElems;
        biasOff = b1Off + bElems;
        /* FOUR C2 BT slots (fractal-aligned), one per gate. A single shared slot
         * with a lazy per-gate reload produced hi-half bias bleed between gates
         * (measured, x=0 isolation: gate g's columns 16-31 carried gate g+2's LOW
         * half -- deterministic, fences changed nothing). The 4-operand Mmad takes
         * the table address from the tensor, so per-gate slots need no protocol
         * change. BtElems is already C0/fractal-aligned; 4x is a few hundred bytes. */
        uint32_t btOffG = 0;
        for (uint32_t g = 0; g < 4; ++g) {
            btOffArr[g] = btOffG;
            btOffG += ch::CeilAlign(ch::BtElems(nt) * 4, ch::C0_BYTES);
        }
        l1Bytes = (aElems + bElems) * dtypeSize + ch::CeilAlign(4 * nt * dtypeSize, ch::C0_BYTES);
        /* UB: FOUR drain planes (one per gate), rowsMax * nTile fp32 each. */
        const uint32_t rowsMax = ch::DrainRowsMax(mw, fwd::SPLIT);
        cubBytes = ch::CeilAlign(rowsMax * nt * 4, ch::C0_BYTES);
        for (uint32_t g = 0; g < fwd::GATES; ++g) {
            cubOff[g] = g * cubBytes;
        }
        ubBytes = 4 * cubBytes;
    }
};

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
    /* ONE bias-table slot, reloaded per gate at kb==0 (lazy): the wave loop runs the
     * four gates' kb==0 Mmads strictly in order, and each gate's LoadBiasToBT is
     * issued before its own Mmad and after the previous gate's -- so a single slot
     * stays correct as long as the load is NOT hoisted above the gate loop. Eager
     * pre-loading of all four (an earlier draft) left every gate reading gate 3's
     * bias out of this same slot. */
    /* per-gate BT slots -- see WaveLayout. btOffArr[g] replaces the single slot. */
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.cubOff[0],
                                    ch::DrainRowsMax(L.mWave, fwd::SPLIT) * L.nTile);

    const uint32_t gw = fwd::GATES * L.hid;            // w row stride (padded layout)
    const uint32_t kBlocks = ch::CeilDiv(L.inSize, L.kTile);
    const uint32_t nSlabs = ch::CeilDiv(L.hid, L.nTile);
    bool firstDrain = true;

    /* Cold-start hygiene, take 2: the cross-core flags survive a launch boundary. If
     * the previous launch left V2C set, this kernel's FIRST CubeWaitVec passes
     * immediately and the cube races its first drain against the AIVs' reads. Emit one
     * empty handshake round before the loop: cube waits once, AIVs signal once -- the
     * flag state is then known-clean on both sides. (Duplicate-based L1 zeroing is NOT
     * possible here: the AIC has no vector pipe.) */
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
            const uint32_t m = (gmRow0 + mNow <= batch) ? mNow : (batch - gmRow0);
            if (m == 0) {
                break;
            }
            for (uint32_t ns = 0; ns < nSlabs; ++ns) {
                const uint32_t n0 = ns * L.nTile;
                const uint32_t n = (n0 + L.nTile <= L.hid) ? L.nTile : (L.hid - n0);
                /* ⚠ v1.0 PROJECTION PROTOCOL: the gate loop is OUTER and each gate
                 * drains into the ONE shared C tile / ONE VECOUT plane right after
                 * its own kb accumulation -- the batch-drain form handed every gate
                 * gate-3's product, and the 4-tile form shuffled the n>=16 halves
                 * (see the drain site note). The A copy is gate-independent and
                 * rides inside (g, kb) redundantly; correctness first. */
                for (uint32_t g = 0; g < fwd::GATES; ++g) {
                for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                    /* BISECT-E: conservative fence at every kb boundary -- the wave
                     * path corrupts data non-deterministically at padI >= 4096 and the
                     * suspect is an M/MTE1/MTE2 ordering hole around the A-block
                     * reload. Fence everything until the culprit is pinned. */
                    AscendC::PipeBarrier<PIPE_ALL>();
                    const uint32_t k0 = kb * L.kTile;
                    /* K tail: read a c0-ALIGNED column count (kRd) so CopyInNd2Nz never
                     * pulls past-the-end GM bytes into the A tile's pad lanes; Mmad is
                     * still given the EXACT k (pad lanes multiply the B block's zero
                     * rows... they do not: B reads the same aligned width, and beyond
                     * padI there is nothing owned. The B side is loaded with cols=n
                     * exactly and rows=kRd; the extra A lanes meet B rows the Mmad's
                     * exact-k masks out). */
                    const uint32_t kRd = ch::CeilAlign(
                        (k0 + L.kTile <= L.inSize) ? L.kTile : (L.inSize - k0),
                        ch::C0_BYTES / sizeof(T));
                    const uint32_t k = (k0 + L.kTile <= L.inSize) ? L.kTile : (L.inSize - k0);
                    /* A block: [m, k] rows of x[t] -- contiguous GM rows, parent stride
                     * inSize. parentRows = mWave (the ALLOCATED tile) -- never the tail
                     * m: SplitA's srcStride belongs to the parent L1 tile and a ragged
                     * tail must keep the full-tile stride (invariant #10).
                     * ⚠ Two fences: WaitMToMte1 stops the previous kb's Mmad reading
                     * a2 (L0A); WaitMte1ToMte2 stops the previous kb's SplitA reading
                     * a1 (L1) before THIS CopyIn overwrites it. v1.0 never re-loads
                     * A inside a chunk, so this pairing only exists on the wave path. */
                    sh::WaitMToMte1();
                    sh::WaitMte1ToMte2();
                    ch::CopyInNd2Nz<T>(a1, xGM[(size_t)(t * batch + gmRow0) * L.inSize + k0],
                                       m, k, L.inSize, m);   /* dstM = m: the A1 tile is
                                       written at the LIVE row count's pitch so SplitA(m)
                                       reads it back consistently; the L1 allocation stays
                                       sized for the full mWave tile, a compact [m, k]
                                       copy always fits. */
                    sh::WaitMte2ToMte1();
                    /* ⚠ SplitA keeps the SAME m the CopyInNd2Nz used as dstM (the live
                     * row count): SplitA derives its L1 srcStride from the m it is given
                     * (srcStride = CeilDiv(m, 16)), so dstM and SplitA's m MUST agree or
                     * the fractals are read at the wrong pitch and the mmad consumes
                     * stale A1 content (measured B=2049/mWave=128/last wave m=43: exactly
                     * that wave's rows came out as one stale row's data broadcast; a tail
                     * with m in (112,128] hides it because CeilDiv(m,16) still = 8). */
                    ch::SplitA<T>(a2, a1, m, k);
                    {   /* per-gate body (loop header folded into the outer g) */
                    /* B block: w rows [k0, k0+k), columns [g*hid + n0, +n).
                         * ⚠ parentRows = k, the ACTUAL width -- NEVER kTile: SplitB's
                         * transpose gap math (srcFracGap = kFrac-1, srcStride =
                         * 2*kFrac) assumes the L1 NZ row pitch is exactly
                         * CeilAlign(k, 16); a taller parent misplaces every source
                         * fractal past the first (measured: kTileA=128 over padI=32
                         * left gate columns 8+ wrong, 0-7 exact). Alloc stays
                         * [kTile, nTile] -- only the per-block pitch changes.
                         * ⚠ Two fences: WaitMToMte1 stops the previous gate's Mmad
                         * reading b2 (L0B); WaitMte1ToMte2 stops the previous gate's
                         * SplitB reading b1 (L1) before THIS CopyIn overwrites it. */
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
    const ch::RowStripe stripeAll = ch::DrainStripe(L.mWave, fwd::SPLIT,
                                                    AscendC::GetSubBlockIdx());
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
                        /* ⚠ src pitch is the drain's ACTUAL row pitch `n`, never the
                         * allocated nTile: DrainToF32 lands [m, n] PACKED (dstStride=n),
                         * so a partial last n-slab (odd H) read at pitch nTile gathers
                         * stale rows -- measured at H=1025/nTile=64: only each gate's
                         * last REAL column (col 1024) came out garbage on every gate.
                         * Full slabs have n == nTile and are unchanged. */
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
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(igGM);
    (void)stripeAll;
}

}   // namespace proj

#endif  // BLOCK_LSTM_IMPL_H
