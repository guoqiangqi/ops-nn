/* vec_helper.h -- the AIV-side activation numerics of the raw Ascend 950PR (dav_3510) kernels.
 *
 * The range-split tanh and the measured no-barrier V-chain discipline that carries it.
 * Split from cube_helper.h by WHO ISSUES the instruction, which is how the kernels are
 * structured (`if ASCEND_IS_AIC` / `if ASCEND_IS_AIV`).
 */
#ifndef VEC_HELPER_H
#define VEC_HELPER_H

#include "kernel_operator.h"

/* LSTM_TANH_BACKEND -- selectable tanh implementation for small-value precision A/B:
 *   0: legacy 4-coefficient split (x + x^3*P(x^2) near zero, (e^2x-1)/(e^2x+1) away)
 *   1: vendor AscendC::Tanh with TanhAlgo::SUBSECTION_COMPENSATION (devkit's own
 *      high-precision path; same 4 coefficients but the last three multiply-adds
 *      are fused via vmadd/FusedMulDstAdd)
 *   2 (DEFAULT): ten-coefficient series Horner fused via vmadd + expm1 branch
 *      t/(t+2), t = exp(2x)-1, join at |x|=0.55, y clamped to +-20 (== the +-10
 *      saturation clip). Host-simulated worst 1.48 ULP / 0.45% lanes > 1 ULP over
 *      312k points (legacy: 2.64 ULP / 4.52%); glibc-tanhf mismatch 43.6% -> 35.1%.
 */
#ifndef LSTM_TANH_BACKEND
#define LSTM_TANH_BACKEND 1
#endif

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

/* tanh(x), dst <- tanh(src), in-place (dst == src) safe on every backend.
 * t1, t2, t3 are fp32 scratch (>= n each); msk is a uint8 mask tensor (>= n/8 bytes).
 * (Backend 1 stages through t1 because the vendor API forbids src/dst overlap;
 *  backends 0/2 only write dst at the final Select/Store.)
 *
 * ⚠⚠ THE OBVIOUS FORMULA IS CATASTROPHICALLY WRONG NEAR ZERO.
 * `(e^{2x} - 1)/(e^{2x} + 1)` subtracts two numbers that are both ~1 as x -> 0, so the numerator's
 * relative error is ~eps/(2x). Below |x| ~ 6e-8, `e^{2x}` rounds to exactly 1.0f and tanh returns
 * a HARD ZERO. Measured on real Ascend 950PR against a double-precision oracle: **1.67e7 ULP**.
 * `AscendC::Tanh`'s DEFAULT algo (INTRINSIC) is exactly that formula; only
 * TanhAlgo::SUBSECTION_COMPENSATION (backend 1) or an explicit split (backends 0/2) fixes it.
 * A single branchless rational cannot replace the split (odd-order decay), and higher-degree
 * SINGLE fits get worse, not better. The split is a necessity.
 *
 * BACKEND 2 (small-value precision program): the near-zero branch is the series
 *   tanh(x) = x + x^3 * r(x^2),  r(s) = -1/3 + 2s/15 - 17s^2/315 + ... + x^21/10 terms,
 * evaluated in Horner form with every step FUSED (`vmadd`, one rounding per step) and the
 * input pre-clamped to +-0.55 so the polynomial never sees out-of-domain lanes (the join's
 * Select discards them anyway -- clamping only kills inf/NaN hazards). The away-from-zero
 * branch is the expm1 form t/(t+2) with t = exp(2x)-1: no cancellation for either sign of x
 * (t+2 lies in [1,2) for x<0; t is large for x>0), and the +-20 clamp on 2x IS the |x|>10
 * saturation clip (fp32 tanh is exactly +-1 there -- lossless). Join: hard Select at |x|=0.55.
 * All in VF registers (one LoadAlign, one StoreAlign per repeat; 8 reg tensors + 2 masks). */
/* TanhHPVF is now compiled unconditionally: the TanhVec backend is selected
 * at RUNTIME (td->tanhBk, host 默认填 1), so all three bodies must exist
 * in the single bisheng TU that includes this header. */
template <typename T>
__simd_vf__ inline void TanhHPVF(__ubuf__ T* dstAddr, __ubuf__ T* srcAddr,
                                 uint32_t count, uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> x, xp, s, r, ck, poly, y, u;
    AscendC::Reg::MaskReg mask, cmp, cmp2;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        const uint32_t off = i * oneRepeatSize;
        uint32_t rem = count - off;
        mask = AscendC::Reg::UpdateMask<T>(rem);

        AscendC::Reg::LoadAlign(x, srcAddr + off);

        /* --- poly branch on xp = clamp(x, +-0.55) --- */
        AscendC::Reg::Maxs(xp, x, static_cast<T>(-0.55), mask);
        AscendC::Reg::Mins(xp, xp, static_cast<T>(0.55), mask);
        AscendC::Reg::Mul(s, xp, xp, mask);                                  /* s = xp^2 */
        AscendC::Reg::Muls(r, s, static_cast<T>(9.6915377071e-05), mask);    /* c9*s */
        /* Horner: r = r*s + ck, fused (vmadd, single rounding per step) */
        AscendC::Reg::Duplicate(ck, static_cast<T>(-2.3912912002e-04));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(5.9002742637e-04));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(-1.4558343682e-03));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(3.5921279341e-03));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(-8.8632358238e-03));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(2.1869488060e-02));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(-5.3968254477e-02));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(1.3333334029e-01));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);
        AscendC::Reg::Duplicate(ck, static_cast<T>(-3.3333334327e-01));
        AscendC::Reg::FusedMulDstAdd(r, s, ck, mask);                        /* r(s) done */
        AscendC::Reg::Mul(r, r, s, mask);                                    /* r*s */
        AscendC::Reg::Mul(r, r, xp, mask);                                   /* x^3 * r */
        AscendC::Reg::Add(poly, r, xp, mask);                                /* poly = x + x^3*r */

        /* --- expm1 branch: tanh = t/(t+2), t = exp(2x)-1, y clamped to +-20 --- */
        AscendC::Reg::Muls(y, x, static_cast<T>(2.0), mask);
        AscendC::Reg::Mins(y, y, static_cast<T>(20.0), mask);
        AscendC::Reg::Maxs(y, y, static_cast<T>(-20.0), mask);
        AscendC::Reg::Exp(y, y, mask);
        AscendC::Reg::Adds(y, y, static_cast<T>(-1.0), mask);                /* t */
        AscendC::Reg::Adds(u, y, static_cast<T>(2.0), mask);                 /* u = t+2 */
        AscendC::Reg::Div(y, y, u, mask);                                    /* ev = t/u */

        /* --- join: |x| < 0.55 -> poly, else expm1 form (u is dead -> reuse) --- */
        AscendC::Reg::Abs(u, x, mask);
        AscendC::Reg::CompareScalar<T, AscendC::CMPMODE::LT>(cmp, u, static_cast<T>(0.55), mask);
        AscendC::Reg::Select(poly, poly, y, cmp);

        /* --- saturation flush (CUDA/Eigen 对齐): TF-CPU (Eigen
         * ptanh) returns exactly +-1.0 for |x| >= 7.9053111 (bisection-measured
         * on TF 2.17.1) and CUDA tanhf flushes within [7.9, 8.0]. Emitting the
         * 1-ulp-correct value (1 - 2.4e-7) there instead of 1.0 leaks a 6e-8
         * difference into cancelling cs sums that the cross_check small-value
         * atol (2^-30) counts -- golden AND third both flush, only an unflushed
         * NPU pays. Match the golden's threshold bit-for-bit: flushed lanes
         * become sign(x). --- */
        AscendC::Reg::CompareScalar<T, AscendC::CMPMODE::GE>(cmp, u, static_cast<T>(7.9053111), mask);
        AscendC::Reg::CompareScalar<T, AscendC::CMPMODE::GE>(cmp2, x, static_cast<T>(0.0), mask);
        AscendC::Reg::Duplicate(y, static_cast<T>(1.0));
        AscendC::Reg::Duplicate(u, static_cast<T>(-1.0));
        AscendC::Reg::Select(y, y, u, cmp2);          /* y = x >= 0 ? +1 : -1 */
        AscendC::Reg::Select(poly, y, poly, cmp);     /* flushed lanes -> +-1 */
        AscendC::Reg::StoreAlign(dstAddr + off, poly, mask);
    }
}

__aicore__ inline void TanhVec(const AscendC::LocalTensor<float>& dst,
                               const AscendC::LocalTensor<float>& src,
                               const AscendC::LocalTensor<float>& t1,
                               const AscendC::LocalTensor<float>& t2,
                               const AscendC::LocalTensor<float>& t3,
                               const AscendC::LocalTensor<uint8_t>& msk, uint32_t n,
                               uint32_t bk)
{
    if (n == 0) { return; }
    if (bk == 0) {
    /* legacy: 4-coefficient minimax split (kept verbatim for A/B regression) */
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
    AscendC::Muls(t3, src, (float)2.0, n);
    AscendC::Mins(t3, t3, (float)20.0, n);
    AscendC::Maxs(t3, t3, (float)-20.0, n);
    AscendC::Exp(t3, t3, n);
    AscendC::Adds(t1, t3, (float)1.0, n);
    AscendC::Adds(t3, t3, (float)-1.0, n);
    AscendC::Div(t3, t3, t1, n);
    AscendC::Abs(t1, src, n);
    AscendC::Compares(msk, t1, (float)0.55, AscendC::CMPMODE::LT, n);
    AscendC::Select(dst, msk, t2, t3, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
    } else if (bk == 1) {
    /* vendor high-precision Tanh (SUBSECTION_COMPENSATION). Stage src through t1:
     * the vendor API asserts src/dst do not overlap, and this codebase's call
     * sites alias (dst == src). The staged copy rides the V pipe like the ops it
     * replaces. msk is passed as the (unused-by-impl) sharedTmpBuffer slot. */
    AscendC::DataCopy(t1, src, n);
    AscendC::PipeBarrier<PIPE_ALL>();
    static constexpr AscendC::TanhConfig kTanhHpCfg = {AscendC::TanhAlgo::SUBSECTION_COMPENSATION};
    AscendC::Tanh<float, false, kTanhHpCfg>(dst, t1, msk, n);
    AscendC::PipeBarrier<PIPE_ALL>();
    } else {
    /* backend 2: VF-register Horner + expm1 (see TanhHPVF header note) */
    __ubuf__ float* dstAddr = (__ubuf__ float*)dst.GetPhyAddr();
    __ubuf__ float* srcAddr = (__ubuf__ float*)src.GetPhyAddr();
    constexpr uint32_t oneRep = AscendC::GetVecLen() / sizeof(float);
    const uint16_t repTimes = AscendC::CeilDivision(static_cast<uint64_t>(n), oneRep);
    asc_vf_call<TanhHPVF<float>>(dstAddr, srcAddr, n, oneRep, repTimes);
    }
    (void)t2; (void)t3;   /* backends 1/2 leave t2/t3 untouched (kept: ABI of the split) */
}

}   // namespace vh

#endif   // VEC_HELPER_H
