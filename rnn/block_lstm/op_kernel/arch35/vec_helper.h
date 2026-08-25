/* vec_helper.h -- the AIV-side half of the raw Ascend 950PR (dav_3510) RNN kernels.
 *
 * Everything the VECTOR cores issue: reading the drained tile out of UB, the gate arithmetic, and
 * the recurrence feedback into L1. The split from cube_helper.h is by WHO ISSUES the instruction,
 * which is how the kernels are structured (`if ASCEND_IS_AIC` / `if ASCEND_IS_AIV`) -- note that
 * UB -> L1 lives HERE despite targeting L1, because `CopyUbufToCbuf` is AIV-issued (PIPE_MTE3).
 */
#ifndef VEC_HELPER_H
#define VEC_HELPER_H

#include "kernel_operator.h"
#include "cube_helper.h"   // NzLayout, CUBE_BLOCK, C0<T>()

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
__aicore__ inline void SigmoidVec(const AscendC::LocalTensor<float>& dst,
                                  const AscendC::LocalTensor<float>& t1,
                                  const AscendC::LocalTensor<float>& t2, uint32_t n)
{
    AscendC::Muls(t1, dst, (float)-1.0, n);
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, (float)1.0, n);
    AscendC::Duplicate(t2, (float)1.0, n);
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
__aicore__ inline void TanhVec(const AscendC::LocalTensor<float>& dst,
                               const AscendC::LocalTensor<float>& src,
                               const AscendC::LocalTensor<float>& t1,
                               const AscendC::LocalTensor<float>& t2,
                               const AscendC::LocalTensor<float>& t3,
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
    AscendC::Mins(t3, t3, (float)20.0, n);                  // e^{2x} overflows fp32 past ~44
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
__aicore__ inline void GatherPlane(const AscendC::LocalTensor<float>& dst,
                                   const AscendC::LocalTensor<float>& tile, uint32_t k,
                                   uint32_t rows, uint32_t width, uint32_t gates)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(width * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = (uint16_t)((gates * width - width) * sizeof(float) / AscendC::ONE_BLK_SIZE);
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
__aicore__ inline void LstmGates(const AscendC::LocalTensor<float>& gi,
                                 const AscendC::LocalTensor<float>& gf,
                                 const AscendC::LocalTensor<float>& gg,
                                 const AscendC::LocalTensor<float>& go,
                                 const AscendC::LocalTensor<float>& cc,
                                 const AscendC::LocalTensor<float>& hh,
                                 const AscendC::LocalTensor<float>& co,
                                 const AscendC::LocalTensor<float>& t1,
                                 const AscendC::LocalTensor<float>& t2,
                                 const AscendC::LocalTensor<float>& t3,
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
__aicore__ inline void LstmGatesFull(const AscendC::LocalTensor<float>& gi,
                                     const AscendC::LocalTensor<float>& gf,
                                     const AscendC::LocalTensor<float>& gg,
                                     const AscendC::LocalTensor<float>& go,
                                     const AscendC::LocalTensor<float>& cc,
                                     const AscendC::LocalTensor<float>& hh,
                                     const AscendC::LocalTensor<float>& co,
                                     const AscendC::LocalTensor<float>& wciUB,
                                     const AscendC::LocalTensor<float>& wcfUB,
                                     const AscendC::LocalTensor<float>& wcoUB,
                                     float forgetBias, float cellClip,
                                     uint32_t usePeephole,
                                     const AscendC::LocalTensor<float>& t1,
                                     const AscendC::LocalTensor<float>& t2,
                                     const AscendC::LocalTensor<float>& t3,
                                     const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    if (forgetBias != 0.0f) {
        AscendC::Adds(gf, gf, forgetBias, n);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if (usePeephole) {
        AscendC::Mul(t1, wciUB, cc, n);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(gi, gi, t1, n);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Mul(t1, wcfUB, cc, n);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(gf, gf, t1, n);
        AscendC::PipeBarrier<PIPE_ALL>();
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
        AscendC::Mul(t1, wcoUB, cc, n);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Add(go, go, t1, n);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    SigmoidVec(go, t1, t2, n);
    TanhVec(co, cc, t1, t2, t3, msk, n);
    AscendC::Mul(hh, go, co, n);
}

/* The form that does NOT keep tanh(c): it lands in `hh` and is immediately consumed. Bit-identical
 * to the above with co == hh, which is how it is implemented rather than said. */
__aicore__ inline void LstmGates(const AscendC::LocalTensor<float>& gi,
                                 const AscendC::LocalTensor<float>& gf,
                                 const AscendC::LocalTensor<float>& gg,
                                 const AscendC::LocalTensor<float>& go,
                                 const AscendC::LocalTensor<float>& cc,
                                 const AscendC::LocalTensor<float>& hh,
                                 const AscendC::LocalTensor<float>& t1,
                                 const AscendC::LocalTensor<float>& t2,
                                 const AscendC::LocalTensor<float>& t3,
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

#endif   // VEC_HELPER_H
