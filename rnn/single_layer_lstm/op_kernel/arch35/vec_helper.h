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
 * \file vec_helper.h
 * \brief AIV-side half of the dav_3510 LSTM kernels: gate arithmetic and the L1 feedback edge.
 *
 * The split from cube_helper.h is by WHO ISSUES the instruction, which is how the kernels are
 * structured (`if ASCEND_IS_AIC` / `if ASCEND_IS_AIV`) -- note that UB -> L1 lives HERE despite
 * targeting L1, because CopyUbufToCbuf is AIV-issued (PIPE_MTE3).
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_VEC_HELPER_H
#define OPS_RNN_SINGLE_LAYER_LSTM_VEC_HELPER_H

#include "kernel_operator.h"
#include "cube_helper.h" // NzLayout, RowStripe, CUBE_BLOCK, C0<T>()

/* 命名空间用算子全名。它们原先叫 ch / vh / sh (cube / vector / sync helper)、fwd、proj --
 * 按范式取的短名, 读起来顺, 但摆在顶层是抢地盘: 同名的 fwd::Layout 在另一份 RNN 实现里也
 * 存在过, 两者一旦被同一次编译收进来就是 struct 重定义, 而报错只会说 "redefinition of
 * struct fwd::Layout", 不会告诉你是哪两个算子撞了。仓内的同类都用全名 (LstmGradRegbase、
 * ThnnFusedLstmCellNS), 这里照办。 */
namespace SingleLayerLstmVec {

/* Defined in onchip_budget.h so the host's UB planner can see it too. The check it exists for is
 * compiled out on device, so a violating call runs on hardware and only fails under
 * ASCENDC_CPU_DEBUG -- exactly the kind of contract breach that survives a hardware-only test
 * campaign. TanhVec therefore rounds its compare length up, and its callers must allocate the
 * tensors to at least that rounded length. */
using SingleLayerLstmCube::CMP_REPEAT_ELEMS;

/* ---------------------------------------------------------------------------------------------
 * Activations
 *
 * Div, not Reciprocal: vrec is a ~4e-3 fast approximation. These match AscendC::Sigmoid's own
 * implementation (Duplicate(1) + Div), so a comparison against a CPU reference measures device ULP
 * rather than a definitional gap.
 *
 * NO PipeBarrier<PIPE_V> BETWEEN THE CHAINED OPS -- THAT IS dav_3510-ONLY, AND IT IS MEASURED.
 *
 * Every link below is a same-pipe V write->read hazard (Muls writes t1, Exp reads it, Adds
 * rewrites it, Div reads it). On Atlas A2/A3 that is a REAL RACE needing pipe_barrier(PIPE_V)
 * universally -- device-probed to fail 100% at REP=1, with a sharp crossover near REP=16. And the
 * high-level API does NOT cover for you: dav_3510's
 * kernel_operator_vec_{binary,unary,duplicate}_impl.h contain ZERO PipeBarrier.
 *
 * This exact chain was run on dav_3510 at REP = 1,2,4,8,16,32, with and without barriers: bad=0
 * everywhere, both ways, maxerr ~1.5e-07 (plain fp32 ULP). Because the A2/A3 failure at REP=1 is
 * DETERMINISTIC, a clean REP=1 here is evidence of a hardware interlock rather than a lucky run.
 *
 * THIS HEADER IS THEREFORE NOT PORTABLE BACKWARDS. Retargeting any of it to ascend910b or
 * ascend910_93 needs a PipeBarrier<PIPE_V> between every chained V op, or it yields wrong numbers
 * that still look fine at large REP -- these kernels run at REP=32, comfortably inside the region
 * where the A2/A3 race does not show.
 *
 * Scope of the measurement: contiguous fp32 buffer-to-buffer ops of equal length. Strided /
 * repeat-param forms, fp16, and mixed-length chains are NOT covered.
 * ------------------------------------------------------------------------------------------- */

/* sigmoid(x) = 1/(1+exp(-x)), IN PLACE on dst[0:n]; t1, t2 are scratch (>= n each). */
__aicore__ inline void SigmoidVec(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& t1,
                                  const AscendC::LocalTensor<float>& t2, uint32_t n)
{
    AscendC::Muls(t1, dst, static_cast<float>(-1.0), n);
    AscendC::Exp(t1, t1, n);
    AscendC::Adds(t1, t1, static_cast<float>(1.0), n);
    AscendC::Duplicate(t2, static_cast<float>(1.0), n);
    AscendC::Div(dst, t2, t1, n);
}

/* tanh(x), RANGE-SPLIT. dst <- tanh(src). In-place (dst == src) is safe.
 * t1, t2, t3 are fp32 scratch (>= n each); msk is a uint8 mask tensor (>= n/8 bytes).
 *
 * THE OBVIOUS FORMULA IS CATASTROPHICALLY WRONG NEAR ZERO.
 * (e^{2x} - 1)/(e^{2x} + 1) subtracts two numbers that are both ~1 as x -> 0, so the numerator's
 * relative error is ~eps/(2x). Below |x| ~ 6e-8, e^{2x} rounds to exactly 1.0f and tanh returns a
 * HARD ZERO. Measured on dav_3510 against a double-precision oracle: 1.67e7 ULP.
 *
 * AND AscendC::Tanh IS NOT AN ESCAPE. impl/adv_api/detail/math/tanh/tanh_3510_impl.h ships two
 * implementations and DEFAULTS TO THE BROKEN ONE:
 *     TanhAlgo::INTRINSIC (default)     == exactly the formula above
 *     TanhAlgo::SUBSECTION_COMPENSATION == the correct split, reachable only by passing a
 *                                          TanhConfig template argument
 * That default is also why the high-level tanh is reported as "flushing small |x| to 0" -- the
 * flush IS the cancellation, not a separate design choice.
 *
 * A single BRANCHLESS rational cannot replace the split: tanh(x)/x ~ 1/x for large x (ODD-order
 * decay) while a rational in x^2 can only decay at even order. Fits over [0,9] get WORSE with
 * degree -- measured P3/Q3 405 ULP, P4/Q4 1.3e6, P5/Q5 3.2e7. The split is a necessity.
 *
 * So: odd polynomial near zero (the result is x*(1 + O(x^2)), so relative precision survives), exp
 * form away from it (no cancellation there -- the answer is not near zero), joined by a Select.
 * The 0.55 cutoff is the devkit's; THE COEFFICIENTS ARE NOT -- see the block inside TanhVec for the
 * measurement that replaced them and for what that did and did not buy on silicon.
 *
 * ALL SIX TENSORS MUST BE ALLOCATED TO AT LEAST CeilAlign(n, CMP_REPEAT_ELEMS) ELEMENTS. Only the
 * Compares call needs the rounded length, but it reads `t1` and writes `msk` over it, so the
 * allocation bound is on the caller. SingleLayerLstmFwd::Layout pads every plane for exactly this reason. */
__aicore__ inline void TanhVec(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                               const AscendC::LocalTensor<float>& t1, const AscendC::LocalTensor<float>& t2,
                               const AscendC::LocalTensor<float>& t3, const AscendC::LocalTensor<uint8_t>& msk,
                               uint32_t n)
{
    /* --- near zero: tanh(x) = x + x^3 * P(x^2), P degree 4 in x^2, minimax in RELATIVE error -----
     *
     * NOT tanh_3510_impl.h's SUBSECTION_COMPENSATION set, AND THE REASON IS MEASURED. That set is a
     * degree-3 minimax in x^2 whose worst RELATIVE error over [0, 0.55] is 1.21e-07 -- 1.02x fp32
     * eps, so THE FIT ALONE costs up to 2 ULP before a single rounding happens. (Evaluating it in
     * infinite precision and rounding once still leaves 0.797 rms: the error is the polynomial, not
     * the arithmetic.) The set below is a fresh minimax fit of the relative error of the WHOLE
     * expression -- not of P, and not of the absolute error -- carried to degree 4, then refined by
     * coordinate descent on the fp32 constants against the emulated instruction sequence.
     *
     *      |x| in        devkit ULP (rms/max)    this set (rms/max)
     *      [0.00,0.05)       0.231 / 1              0.039 / 1
     *      [0.05,0.30)       0.674 / 1              0.109 / 1
     *      [0.30,0.45)       0.963 / 2              0.186 / 1
     *      [0.45,0.55)       0.977 / 3              0.279 / 1
     *      [0.55,9.00)       unchanged -- that is the exp branch, bit-identical either way
     *      whole range       0.617 / 3              0.282 / 2
     *
     * THE GAIN IS NOT AT x -> 0, which is where one expects it. Both sets are max 1 ULP in
     * [0, 0.05): there the `Add(t2, t2, src)` below returns `x` exactly once x^3*P underflows
     * against x, whatever the coefficients are. The gain is in [0.30, 0.55) -- an O(1) interval --
     * where it is 3 ULP -> 1 ULP.
     *
     * Degree 4 costs two vector ops (one Adds, one Mul) over degree 3. Degree 5 was measured and
     * buys nothing (0.1684 vs 0.1706 rms): past degree 4 the fp32 evaluation, not the fit, is the
     * floor.
     *
     * HISTORICAL DONOR EVIDENCE (9773c1745), NOT VALIDATION OF THIS INTEGRATED MR TREE:
     * WHAT IT BOUGHT ON SILICON, UNDER THE SHIPPING CRITERION, AS A SINGLE-VARIABLE A/B (these
     * coefficients the only edit, one binary, two cases): idx416 (T5 B15 I79 H229 fp32) went
     * 2.3591 FAIL -> 1.8238 PASS, its binding slot moving c_n 2.3591 -> 0.9403 so that y (unchanged
     * at 1.8238) became the row maximum -- reproducing the other branch's number exactly.
     * AND WHAT IT DID NOT BUY: idx75 (T1 B2 I8192 H8192 fp32) stayed at 12.5288, unchanged to four
     * decimals, because its deciding element sits where both polynomials round alike. That row is
     * the K-axis reduction order, not tanh. Do not come back here for it. */
    AscendC::Mul(t1, src, src, n); // t1 = x^2
    AscendC::Muls(t2, t1, static_cast<float>(-0.006274179), n);
    AscendC::Adds(t2, t2, static_cast<float>(0.021071639), n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, static_cast<float>(-0.0538523), n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, static_cast<float>(0.13332586), n);
    AscendC::Mul(t2, t2, t1, n);
    AscendC::Adds(t2, t2, static_cast<float>(-0.33333316), n);
    AscendC::Mul(t2, t2, t1, n);  // t2 = x^2 * P
    AscendC::Mul(t2, t2, src, n); // t2 = x^3 * P
    AscendC::Add(t2, t2, src, n); // t2 = x + x^3 * P

    // --- away from zero: the exp form, which is fine because the answer is not near zero --------
    AscendC::Muls(t3, src, static_cast<float>(2.0), n);
    AscendC::Mins(t3, t3, static_cast<float>(20.0), n); // e^{2x} overflows fp32 past ~44
    AscendC::Exp(t3, t3, n);
    AscendC::Adds(t1, t3, static_cast<float>(1.0), n); // t1 is free again
    AscendC::Adds(t3, t3, static_cast<float>(-1.0), n);
    AscendC::Div(t3, t3, t1, n);

    // --- join ---------------------------------------------------------------------------------
    AscendC::Abs(t1, src, n);
    /* The rounded length applies to Compares ALONE, and the lanes it reads beyond `n` are ZEROED
     * first. Leaving them at whatever the plane last held would feed the comparator denormals or
     * NaNs from an unrelated step -- the mask bits produced there are read by nobody (Select runs at
     * the real `n`), but the vector engine still has to execute over them. */
    const uint32_t cmpCount = SingleLayerLstmCube::CeilAlign(n, CMP_REPEAT_ELEMS);
    if (cmpCount > n) {
        AscendC::Duplicate(t1[n], static_cast<float>(0.0), cmpCount - n);
    }
    /* NaN NEEDS NO SPECIAL ROUTING HERE, AND THAT WAS MEASURED RATHER THAN ASSUMED. A NaN input
     * compares false against 0.55 and so takes the exp arm, whose clamp is Mins(2x, 20) -- which
     * looks like it would turn NaN into 20 (IEEE minNum returns the non-NaN operand) and hand back
     * tanh(NaN) = 1.0. It does not: this Mins PROPAGATES NaN. Built both spellings of the join and
     * ran c_0 = NaN with the gates arranged so o is finite -- 64 of 64 elements of c_n and of y
     * came back NaN either way. Do not "fix" this by swapping the arms; there is nothing to fix,
     * and the swap is what a plausible-sounding IEEE argument leads to. */
    AscendC::Compares(msk, t1, static_cast<float>(0.55), AscendC::CMPMODE::LT, cmpCount);
    AscendC::Select(dst, msk, t2, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
}

/* ---------------------------------------------------------------------------------------------
 * LSTM gate epilogue -- gate order i, f, j, o (ops-nn `gate_order` "ifjo"; j is the cell-input
 * gate, called g in the PyTorch formulation)
 *
 *     c = sigmoid(f) * c_prev + sigmoid(i) * tanh(j)
 *     h = sigmoid(o) * tanh(c)
 *
 * `cc` is updated IN PLACE and carries the cell state; in a loop it never has to leave UB.
 * All buffers are [n] fp32 planes. gi/gf/gg/go are consumed and come back POST-activation, which
 * is exactly what the archive outputs and the backward want.
 *
 * `co` receives tanh(c_t) and SURVIVES the call. That plane is the `tanhc` output and the one thing
 * an LSTM cache cannot reconstruct cheaply -- the backward otherwise recomputes it, which is a
 * whole TanhVec (a dozen vector ops plus a Select) per timestep.
 *
 * Passing `hh` for `co` is legal and is what the 11-argument overload below does: h is written
 * last, so tanh(c) may live in it until then. A caller that wants to KEEP tanh(c) must pass a
 * distinct plane -- with co == hh the final Mul overwrites it.
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void SingleLayerLstmGates(const AscendC::LocalTensor<float>& gi, const AscendC::LocalTensor<float>& gf,
                                 const AscendC::LocalTensor<float>& gg, const AscendC::LocalTensor<float>& go,
                                 const AscendC::LocalTensor<float>& cc, const AscendC::LocalTensor<float>& hh,
                                 const AscendC::LocalTensor<float>& co, const AscendC::LocalTensor<float>& t1,
                                 const AscendC::LocalTensor<float>& t2, const AscendC::LocalTensor<float>& t3,
                                 const AscendC::LocalTensor<uint8_t>& msk, uint32_t n)
{
    SigmoidVec(gi, t1, t2, n);           // i
    SigmoidVec(gf, t1, t2, n);           // f
    TanhVec(gg, gg, t1, t2, t3, msk, n); // j
    SigmoidVec(go, t1, t2, n);           // o
    AscendC::Mul(t1, gi, gg, n);         // i*j
    AscendC::Mul(cc, gf, cc, n);         // f*c_prev
    AscendC::Add(cc, cc, t1, n);         // c = f*c_prev + i*j
    TanhVec(co, cc, t1, t2, t3, msk, n); // co = tanh(c)
    AscendC::Mul(hh, go, co, n);         // h = o*tanh(c)
}

/* The form that does NOT keep tanh(c): it lands in `hh` and is immediately consumed. Bit-identical
 * to the above with co == hh, which is how it is implemented rather than said. */
__aicore__ inline void SingleLayerLstmGates(const AscendC::LocalTensor<float>& gi, const AscendC::LocalTensor<float>& gf,
                                 const AscendC::LocalTensor<float>& gg, const AscendC::LocalTensor<float>& go,
                                 const AscendC::LocalTensor<float>& cc, const AscendC::LocalTensor<float>& hh,
                                 const AscendC::LocalTensor<float>& t1, const AscendC::LocalTensor<float>& t2,
                                 const AscendC::LocalTensor<float>& t3, const AscendC::LocalTensor<uint8_t>& msk,
                                 uint32_t n)
{
    SingleLayerLstmGates(gi, gf, gg, go, cc, hh, hh, t1, t2, t3, msk, n);
}

/* ---------------------------------------------------------------------------------------------
 * Recurrence feedback: UB -> L1, placing NZ column blocks BY HAND
 *
 * NOT DataCopy(l1, ub, Nd2NzParams). That overload builds a COMPACT NZ tile via TransND2NZ into a
 * stack buffer and then issues ONE flat contiguous burst
 * (dav_3510/kernel_operator_data_copy_impl.h:733-742), so its column-block stride is `nValue` and
 * dstNzC0Stride never reaches the addressing. It therefore cannot write into a column-block SLICE
 * of a larger NZ tile -- which is exactly what a feedback edge needs. It also asserts
 * GetTPipePtr() != nullptr, making it unusable in this no-TPipe style regardless.
 *
 * The flat overload goes straight to CopyUbufToCbuf with no TPipe and no staging, so the layout is
 * ours to state. Same shape either way; only the OUTER stride differs -- compact tile vs slice of a
 * bigger tile, which is why NzLayout keeps `rowsAligned` separate from `rows`.
 *
 * IS THIS A DIRECT HARDWARE PATH? Yes -- but ONLY because of the SSBUF macros. CopyUbufToCbuf
 * bottoms out in copy_ubuf_to_cbuf, a bare CCE intrinsic with no definition in the devkit, i.e. ONE
 * hardware instruction (MTE3, AIV-issued, on-chip, no GM). But DataCopyUB2L1Impl
 * (dav_3510/kernel_operator_data_copy_impl.h:579-615) has TWO branches behind that same API:
 *
 *     #if KFC_C310_SSBUF == 1 || __MIX_CORE_AIC_RATION__ != 1
 *         CopyUbufToCbuf(...)                    // one instruction, on-chip
 *     #else
 *         GM_ADDR gm = GetKfcClient()->AllocUB(...);
 *         CopyUbufToGmAlignV2(gm, src, ...);     // UB -> GM
 *         ScmDataCopyND2NZMsg(dst, gm, ...);     // ... then RPC the AIC to do GM -> L1
 *     #endif
 *
 * The kernel CMake passes -D__MIX_CORE_AIC_RATION__=2, so this takes the direct path. Drop that
 * macro and this identical source line silently becomes a GM round trip plus a cross-core RPC.
 * That is a SECOND reason the macro is load-bearing, independent of the L0C->UB drain.
 *
 * PARAMETERS -- each has exactly one job, because conflating two of them is a real bug: passing the
 * whole tile's layout makes `srcCols` come out as K instead of H, so the loop runs 6 column blocks
 * instead of 4 with the wrong srcStride. Row 0 is right and every later row wrong.
 *
 *   dstTile       geometry of the WHOLE destination L1 tile (its c0 and its parent row stride)
 *   srcCols       width of the SOURCE plane in UB -- NOT dstTile.cols
 *   dstColBlock0  first destination NZ column block to write
 *   stripe        the row range THIS core owns, and it must be the SAME stripe the drain handed it
 *                 (SingleLayerLstmCube::DrainStripe). L1 has no write arbitration, so that identity is the only
 *                 thing keeping the two AIVs off each other's bytes.
 *   srcPitch      row pitch of the source plane, in elements. 0 means "the same as srcCols", which
 *                 is the compact case every h_t feedback uses. It is a SEPARATE parameter because a
 *                 caller may own a COLUMN RANGE of a wider plane: the W_hh^T widening reads gate g
 *                 out of a [rows, 4H] slab, so its pitch is 4H while its width is H. Deriving the
 *                 pitch from srcCols there would stride by a quarter of a row and return row 0
 *                 correct with everything after it wrong -- the same failure the note above
 *                 describes for a non-multiple pitch.
 *
 * `src` is [stripe.count, srcPitch] row-major in UB, of which the first `srcCols` columns are read.
 *
 * `srcCols` MUST BE A MULTIPLE OF c0, AND THAT IS A HARDWARE CONSTRAINT, NOT A SHORTCUT.
 * cp.srcStride counts 32-BYTE BLOCKS, so the source plane's row pitch has to be a whole number of
 * them -- c0 elements is exactly 32 bytes, so pitch % c0 != 0 is not expressible at all. It cannot
 * be patched with a CeilDiv: a non-multiple pitch makes the stride wrong for EVERY row, not just
 * the last block, so row 0 comes out right and everything after it is garbage.
 *
 * The M axis has no such constraint (it is blockCount, an element count), which is the whole reason
 * the tail policy is asymmetric: BATCH is handled exactly in-kernel, while I and H are required to
 * be multiples of c0 by op_host. See the tail contract in cube_helper.h.
 * ------------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void FeedbackToL1(const AscendC::LocalTensor<T>& l1, const AscendC::LocalTensor<T>& src,
                                    const SingleLayerLstmCube::NzLayout& dstTile, uint32_t srcCols, uint32_t dstColBlock0,
                                    const SingleLayerLstmCube::RowStripe& stripe, uint32_t srcPitch = 0)
{
    const uint32_t c0 = dstTile.c0;
    const uint32_t pitch = (srcPitch == 0) ? srcCols : srcPitch;
    const uint32_t srcBlocks = srcCols / c0;
    const uint32_t pitchBlocks = pitch / c0;
    for (uint32_t j = 0; j < srcBlocks; ++j) {
        AscendC::DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(stripe.count);   // one 32B block per row I own
        cp.blockLen = 1;                                       // c0 elements == 32B exactly
        cp.srcStride = static_cast<uint16_t>(pitchBlocks - 1); // skip this row's other SOURCE blocks
        cp.dstStride = 0;                                      // rows are contiguous in an NZ block
        AscendC::DataCopy(l1[dstTile.ColBlock(dstColBlock0 + j) + stripe.base * c0], src[j * c0], cp);
    }
}


/* ---------------------------------------------------------------------------------------------
 * THE DTYPE BOUNDARY, VECTOR SIDE.
 *
 * Everything this kernel computes is fp32. The caller's x, w, init_h, init_c and the eight outputs
 * may be fp16 or bf16 instead, and these three helpers are the only places the vector half crosses
 * that width. The CUBE crosses it differently and does not come through here: phase A hands its
 * narrow operands straight to Mmad, which accumulates into an fp32 L0C either way -- see
 * single_layer_lstm_proj_impl.h.
 *
 * DataCopyPad, NOT DataCopy, on the narrow side. Its length is in BYTES, so a run of `count`
 * narrow elements need not be a whole number of 32-byte blocks. Insisting that it were would raise
 * hidden_size's alignment rule from 8 to 16 for the narrow dtypes only -- a caller-visible
 * narrowing bought for nothing, since every one of these runs is contiguous.
 *
 * THE TWO DIRECTIONS ROUND DIFFERENTLY, AND THE ASYMMETRY IS NOT AN OVERSIGHT. Widening is exact,
 * so CAST_NONE names the absence of a decision. Narrowing has to choose, and CAST_NONE there
 * TRUNCATES -- a half-ulp bias on every output, in one direction, on every timestep. CAST_RINT is
 * what the rest of rnn/ narrows with (rnn/gru_grad/op_kernel/gru_grad_vector.h:85,
 * rnn/dynamic_rnn/op_kernel/LstmFP16.cpp:87).
 *
 * At fp32 all three collapse to the plain copy they wrap and the staging planes are never touched.
 * ------------------------------------------------------------------------------------------- */

/* GM (caller's width) -> UB, as fp32. `stage` is scratch and is unread at fp32. */
template <typename T>
__aicore__ inline void WidenFromGm(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<T>& stage,
                                   const AscendC::GlobalTensor<T>& gm, uint32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        AscendC::DataCopy(dst, gm, count);
    } else {
        AscendC::DataCopyExtParams cp(1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0);
        AscendC::DataCopyPadExtParams<T> pp(true, 0, 0, 0);
        AscendC::DataCopyPad(stage, gm, cp, pp);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(dst, stage, AscendC::RoundMode::CAST_NONE, count);
    }
}

/* The plane a store should read from: `stage`, holding the narrowed values, at fp16 and bf16; `src`
 * itself at fp32, where there is nothing to narrow.
 *
 * Returning the tensor rather than storing here is what lets a CONSTANT plane be narrowed once and
 * written on many timesteps -- the zero tail of every output does exactly that, and re-narrowing a
 * constant per write would be pure vector traffic. The caller must order the Cast against its own
 * store; every caller in this operator does it with the same PipeBarrier<PIPE_ALL> it uses
 * everywhere else. */
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> Narrowed(const AscendC::LocalTensor<T>& stage,
                                                   const AscendC::LocalTensor<float>& src, uint32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        (void)stage;
        (void)count;
        return src.template ReinterpretCast<T>();
    } else {
        AscendC::Cast(stage, src, AscendC::RoundMode::CAST_RINT, count);
        return stage;
    }
}

/* UB (already at the caller's width) -> GM. */
template <typename T>
__aicore__ inline void StoreToGm(const AscendC::GlobalTensor<T>& gm, const AscendC::LocalTensor<T>& src,
                                 uint32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        AscendC::DataCopy(gm, src, count);
    } else {
        AscendC::DataCopyExtParams cp(1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0);
        AscendC::DataCopyPad(gm, src, cp);
    }
}

/* ---------------------------------------------------------------------------------------------
 * A COLUMN RANGE OF A [rows, pitch] BLOCK IN GM, AGAINST A COMPACT [rows, cols] PLANE IN UB.
 *
 * These exist because the vector half is tiled on the H axis: a plane it holds is `cols` wide while
 * the GM block it came from is `pitch` wide, and the two stop being the same number the moment H is
 * chunked. Every gate plane, history slot and output tile in this operator is one of these.
 *
 * cols MUST BE A MULTIPLE OF 8, which every chunk here is: nChunk is a multiple of 16 and the tail
 * is hidden_size minus a multiple of 16, with hidden_size a multiple of 8. At fp32 that makes every
 * row length and every gap a whole number of 32-byte blocks, which is what DataCopyParams states
 * them in.
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void LoadStripe(const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& gm,
                                  uint32_t rows, uint32_t cols, uint32_t pitch)
{
    /* ONE BURST WHEN THE CHUNK IS THE WHOLE ROW, which is the common case: at hidden_size up to 128
     * there is a single column chunk and this whole family degenerates to the flat copies that were
     * here before the H axis was tiled. Expressing it as `rows` bursts of zero stride is not the
     * same instruction and was measured 3% slower end to end on T=32 B=64 I=128 H=128. */
    if (cols == pitch) {
        AscendC::DataCopy(dst, gm, rows * cols);
        return;
    }
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(cols * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = static_cast<uint16_t>((pitch - cols) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm, cp);
}

__aicore__ inline void StoreStripe(const AscendC::GlobalTensor<float>& gm, const AscendC::LocalTensor<float>& src,
                                   uint32_t rows, uint32_t cols, uint32_t pitch)
{
    if (cols == pitch) {
        AscendC::DataCopy(gm, src, rows * cols); // see LoadStripe
        return;
    }
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(cols * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = static_cast<uint16_t>((pitch - cols) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm, src, cp);
}

/* The mirror of StoreStripeNarrowed: read a column range at the caller's width and widen it.
 * Same two arms, same reason -- see below. GM-side gaps are in BYTES here and UB-side gaps in
 * 32-byte blocks, which is the opposite assignment from the store; both are the hardware's. */
template <typename T>
__aicore__ inline void LoadStripeWidened(const AscendC::LocalTensor<float>& dst,
                                         const AscendC::LocalTensor<T>& stage,
                                         const AscendC::GlobalTensor<T>& gm, uint32_t rows, uint32_t cols,
                                         uint32_t pitch)
{
    constexpr uint32_t NARROW_ROW_ALIGN = AscendC::ONE_BLK_SIZE / 2;
    if constexpr (sizeof(T) == sizeof(float)) {
        (void)stage;
        LoadStripe(dst, gm.template ReinterpretCast<float>(), rows, cols, pitch);
    } else if (cols == pitch) {
        WidenFromGm<T>(dst, stage, gm, rows * cols); // one burst -- see LoadStripe
    } else if (cols % NARROW_ROW_ALIGN == 0) {
        AscendC::DataCopyExtParams cp(static_cast<uint16_t>(rows), cols * static_cast<uint32_t>(sizeof(T)),
                                      (pitch - cols) * static_cast<uint32_t>(sizeof(T)), 0, 0);
        AscendC::DataCopyPadExtParams<T> pp(true, 0, 0, 0);
        AscendC::DataCopyPad(stage, gm, cp, pp);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(dst, stage, AscendC::RoundMode::CAST_NONE, rows * cols);
    } else {
        AscendC::DataCopyExtParams cp(1, cols * static_cast<uint32_t>(sizeof(T)), 0, 0, 0);
        AscendC::DataCopyPadExtParams<T> pp(true, 0, 0, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::DataCopyPad(stage, gm[r * pitch], cp, pp);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(dst[r * cols], stage, AscendC::RoundMode::CAST_NONE, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

/* The same store at the caller's width: narrow `src` through `stage`, then write the column range.
 *
 * WHY THE TWO ARMS, AND WHY THE SLOW ONE IS NOT AVOIDABLE. DataCopyPad states the UB-side gap
 * between rows in 32-BYTE BLOCKS, so it can only skip a row of `cols` 2-byte elements when cols is
 * a multiple of 16 -- and hidden_size is only guaranteed a multiple of 8, so the LAST column chunk
 * can be exactly 8 short of that. Its rows then go one at a time, each narrowed into the staging
 * plane at offset 0 so both the fp32 source (cols*4 is a multiple of 32) and the narrow source (the
 * plane's own base) are aligned. Only the instruction count differs between the arms; the bytes
 * written are the same. At fp32 `Narrowed` hands back `src` itself and this is one plain store. */
template <typename T>
__aicore__ inline void StoreStripeNarrowed(const AscendC::GlobalTensor<T>& gm,
                                           const AscendC::LocalTensor<T>& stage,
                                           const AscendC::LocalTensor<float>& src, uint32_t rows, uint32_t cols,
                                           uint32_t pitch)
{
    constexpr uint32_t NARROW_ROW_ALIGN = AscendC::ONE_BLK_SIZE / 2; // 16 two-byte elements per block
    if constexpr (sizeof(T) == sizeof(float)) {
        (void)stage;
        StoreStripe(gm.template ReinterpretCast<float>(), src, rows, cols, pitch);
    } else if (cols == pitch) {
        const AscendC::LocalTensor<T> n = Narrowed<T>(stage, src, rows * cols);
        AscendC::PipeBarrier<PIPE_ALL>();
        StoreToGm<T>(gm, n, rows * cols); // one burst -- see LoadStripe
    } else if (cols % NARROW_ROW_ALIGN == 0) {
        const AscendC::LocalTensor<T> n = Narrowed<T>(stage, src, rows * cols);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp(static_cast<uint16_t>(rows), cols * static_cast<uint32_t>(sizeof(T)), 0,
                                      (pitch - cols) * static_cast<uint32_t>(sizeof(T)), 0);
        AscendC::DataCopyPad(gm, n, cp);
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            const AscendC::LocalTensor<T> n = Narrowed<T>(stage, src[r * cols], cols);
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreToGm<T>(gm[r * pitch], n, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

} // namespace SingleLayerLstmVec

#endif // OPS_RNN_SINGLE_LAYER_LSTM_VEC_HELPER_H
