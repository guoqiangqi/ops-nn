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
#ifndef CUBE_HELPER_H
#define CUBE_HELPER_H

#include "kernel_operator.h"
#include "onchip_budget.h"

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
    s.bytesC = s.elemsC * sizeof(float);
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
__aicore__ inline void LoadBiasToBT(const AscendC::LocalTensor<float>& bt,
                                    const AscendC::LocalTensor<float>& l1Bias, uint32_t n)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = 1;
    cp.blockLen = CeilAlign(n * sizeof(float), BT_ALIGN) / AscendC::ONE_BLK_SIZE;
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

__aicore__ inline void DrainToUB(const AscendC::LocalTensor<float>& ub,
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

#endif   // CUBE_HELPER_H
