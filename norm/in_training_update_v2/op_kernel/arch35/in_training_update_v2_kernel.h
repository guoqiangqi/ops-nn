/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// in_training_update_v2_package/op_kernel/arch35/in_training_update_v2_kernel.h
// =============================================================================
//
// ROLE: Ascend C device-side kernel for INTrainingUpdateV2 on arch35 (Ascend 950).
//
//   Broadcast paradigm (Standard scene) + NumericalStable modifier, per
//   design/Kernel.md (VF chains §9) and
//   design/branches/DESIGN-BRANCH-0.md §3–§5 (rank4-broadcast, tilingKey=0).
//
//   Per tile:
//     CopyInBrc(NDDMA, MTE2)  ->  VF chains (V)  ->  CopyOutOne(DataCopyPad, MTE3)
//
//   - 7 inputs: x (T), sum/square_sum/gamma/beta/mean/variance (always fp32).
//     The class is templated on T = DTYPE_X (fp16/fp32) for x and y only; the
//     statistical inputs/outputs are always float (OpDef dtype columns).
//   - 8 TBuf slots (PHYS_NODES), single-buffered, no TQue, no double buffer.
//     B0 x (T) | B1 sum | B2 square_sum | B3 gamma | B4 beta |
//     B5 mean->batch_mean | B6 variance->batch_variance | B7 fp32 x / result / y.
//   - fp16 path: Cast(CAST_NONE) B0->B7 before the VF chain, and
//     Cast(CAST_RINT) B0->B7 afterwards; fp32 path needs no Cast.
//   - Three VF chains (shared with tilingKey=1, instantiated only for <float>):
//     INTrainingUpdateV2BatchStatsVF / NormVF / AffineVF, all launched through
//     asc_vf_call (never __VEC_SCOPE__).
//
// =============================================================================

#pragma once

#include "kernel_operator.h"
#include "in_training_update_v2_tiling_struct.h" // INTrainingUpdateV2TilingData<RANK>, constants
#include "in_training_update_v2_struct.h"        // IN_TRAINING_UPDATE_V2_RANK_4/8

// fp32 max finite value: a RegTensor element strictly greater than this is +inf
// (all finite fp32 values are <= FLT_MAX), used by the IEEE inf repair in the
// statistics chains to distinguish an overflowed cm^2 from a true +inf.
constexpr float FLT_MAX_F = 3.4028234663852886e38f;

// ===========================================================================
// Scheduling helpers (design/Kernel.md §3; shared by both RANK branches)
// ===========================================================================

__aicore__ inline void GetCoreRange(int64_t coreId, int64_t tilesMain, int64_t coresTail, int64_t& start, int64_t& end)
{
    if (coreId < coresTail) {
        start = coreId * (tilesMain + 1);
        end = start + tilesMain + 1;
    } else {
        start = coresTail * (tilesMain + 1) + (coreId - coresTail) * tilesMain;
        end = start + tilesMain;
    }
}

__aicore__ inline int64_t GetUBSplitRange(int64_t aOOff, int64_t aO, int64_t aI, int64_t aITail)
{
    return (aOOff == aO - 1) ? aITail : aI;
}

__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* maxBroShape, int64_t rank, int64_t splitAxis,
                                            int64_t aI, int64_t aO, int64_t* effCoord)
{
    for (int64_t d = 0; d < rank; d++) {
        effCoord[d] = 0;
    }
    int64_t aOOff = flat % aO;
    int64_t outer = flat / aO;
    for (int64_t d = splitAxis - 1; d >= 0; d--) {
        effCoord[d] = outer % maxBroShape[d];
        outer /= maxBroShape[d];
    }
    effCoord[splitAxis] = aOOff * aI;
    return true;
}

// CalcOffset: returns GM ELEMENT index (never bytes) — broadcast axes have stride 0.
__aicore__ inline int64_t CalcOffset(const int64_t* effCoord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++) {
        offset += effCoord[d] * strides[d];
    }
    return offset;
}

// CalcTransferCount: actual elements moved for one output (broadcast output axes move 1).
__aicore__ inline int64_t CalcTransferCount(const int64_t* normalShape, int64_t rank, int64_t splitAxis, int64_t aISeg)
{
    int64_t splitElems = (normalShape[splitAxis] == 1) ? 1 : aISeg;
    int64_t innerElems = 1;
    for (int64_t d = splitAxis + 1; d < rank; d++) {
        innerElems *= normalShape[d];
    }
    return splitElems * innerElems;
}

// ===========================================================================
// VF1: INTrainingUpdateV2BatchStatsVF — current-batch statistics + momentum update
// (design/Kernel.md §9.2; longest dependency 6 <= 7, no Cast, no runtime branch)
//
//   cur_mean = sum * numRec
//   cur_var  = max(square_sum * numRec - cur_mean^2, 0)
//   bvu      = cur_var * besselScale            (num==1 -> 0 via host-fold)
//   batch_mean     = wNew*cur_mean + wOld*old_mean
//   batch_variance = wNew*bvu      + wOld*old_variance
//
// The old variance MUST be kept in its own register (oldVarReg): cur_var reuses a
// fresh register so the running-statistic update reads the untouched input.
// Both bmeanAddr/bvarAddr are overwritten in place.
// ===========================================================================
template <typename T>
__simd_vf__ inline void INTrainingUpdateV2BatchStatsVF(__ubuf__ T* bmeanAddr, __ubuf__ T* bvarAddr, __ubuf__ T* sumAddr,
                                                       __ubuf__ T* ssAddr, T numRec, T besselScale, T wNew, T wOld,
                                                       uint32_t totalElems, uint16_t repeatTime)
{
    constexpr int32_t kVlElems = 256 / static_cast<int32_t>(sizeof(T)); // float: 64
    AscendC::Reg::RegTensor<T> sumReg, ssReg, oldMeanReg, oldVarReg, cmReg, tmpReg, sqReg, curVarReg, bvuReg, accReg;
    AscendC::Reg::MaskReg mask, mTmpInf, mA, mB, mC, mFinite, mReplace;
    uint32_t remaining = totalElems; // UpdateMask decrements in place — never subtract manually
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * kVlElems;
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(sumReg, sumAddr + off);
        AscendC::Reg::LoadAlign(ssReg, ssAddr + off);
        AscendC::Reg::LoadAlign(oldMeanReg, bmeanAddr + off);
        AscendC::Reg::LoadAlign(oldVarReg, bvarAddr + off);
        // --- rebuild batch statistics from raw sums (spec formula part 1) ---
        AscendC::Reg::Muls(cmReg, sumReg, numRec, mask);   // cur_mean
        AscendC::Reg::Muls(tmpReg, ssReg, numRec, mask);   // square_sum/num
        AscendC::Reg::Mul(sqReg, cmReg, cmReg, mask);      // cur_mean^2
        AscendC::Reg::Sub(curVarReg, tmpReg, sqReg, mask); // cur_var
        // IEEE inf repair: the fp64 oracle computes cur_var = ss/num - cm^2 in
        // float64, so ss=+inf with finite cm yields +inf.  In fp32 cm^2 may
        // overflow to +inf, making the subtraction NaN.  When tmp is +inf and cm
        // is finite the true result is +inf, so restore it (cm=+-inf is left as
        // NaN by design: +inf - +inf).  Compares GT with FLT_MAX detects +inf.
        AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mTmpInf, tmpReg, static_cast<T>(FLT_MAX_F), mask);
        AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mA, cmReg, static_cast<T>(FLT_MAX_F), mask);
        AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mB, cmReg, static_cast<T>(-FLT_MAX_F), mask);
        AscendC::Reg::Or(mC, mA, mB, mask);
        AscendC::Reg::Not(mFinite, mC, mask);
        AscendC::Reg::And(mReplace, mTmpInf, mFinite, mask);
        AscendC::Reg::Select(curVarReg, tmpReg, curVarReg, mReplace);      // +inf stays +inf
        AscendC::Reg::Maxs(curVarReg, curVarReg, static_cast<T>(0), mask); // NumericalStable clamp
        AscendC::Reg::Muls(bvuReg, curVarReg, besselScale, mask);          // bvu (0 when num==1)
        // --- momentum update (formula part 4) ---
        AscendC::Reg::Muls(accReg, oldMeanReg, wOld, mask);
        AscendC::Reg::Muls(cmReg, cmReg, wNew, mask);
        AscendC::Reg::Add(accReg, accReg, cmReg, mask);
        AscendC::Reg::StoreAlign(bmeanAddr + off, accReg, mask); // batch_mean
        AscendC::Reg::Muls(accReg, oldVarReg, wOld, mask);
        AscendC::Reg::Muls(bvuReg, bvuReg, wNew, mask);
        AscendC::Reg::Add(accReg, accReg, bvuReg, mask);
        AscendC::Reg::StoreAlign(bvarAddr + off, accReg, mask); // batch_variance
    }
}

// ===========================================================================
// VF2: INTrainingUpdateV2NormVF — normalization chain
// (design/Kernel.md §9.3; longest dependency 7 == paradigm upper bound)
//
//   cur_mean = sum * numRec
//   cur_var  = max(square_sum*numRec - cur_mean^2, 0)
//   t        = (x - cur_mean) / sqrt(cur_var + epsilon)
//
// tAddr is the result slot; xAddr is the fp32 x (Cast IN result on the fp16 path).
// ===========================================================================
template <typename T>
__simd_vf__ inline void INTrainingUpdateV2NormVF(__ubuf__ T* tAddr, __ubuf__ T* xAddr, __ubuf__ T* sumAddr,
                                                 __ubuf__ T* ssAddr, T numRec, T epsilon, uint32_t totalElems,
                                                 uint16_t repeatTime)
{
    constexpr int32_t kVlElems = 256 / static_cast<int32_t>(sizeof(T));
    AscendC::Reg::RegTensor<T> xReg, sumReg, ssReg, cmReg, tmpReg, sqReg, denReg, diffReg, dstReg;
    AscendC::Reg::MaskReg mask, mTmpInf, mA, mB, mC, mFinite, mReplace;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * kVlElems;
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(xReg, xAddr + off);
        AscendC::Reg::LoadAlign(sumReg, sumAddr + off);
        AscendC::Reg::LoadAlign(ssReg, ssAddr + off);
        // --- cur_mean / cur_var, bitwise-identical to BatchStatsVF ---
        AscendC::Reg::Muls(cmReg, sumReg, numRec, mask);
        AscendC::Reg::Muls(tmpReg, ssReg, numRec, mask);
        AscendC::Reg::Mul(sqReg, cmReg, cmReg, mask);
        AscendC::Reg::Sub(denReg, tmpReg, sqReg, mask);
        // IEEE inf repair, identical to BatchStatsVF: ss=+inf + finite cm -> +inf.
        AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mTmpInf, tmpReg, static_cast<T>(FLT_MAX_F), mask);
        AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mA, cmReg, static_cast<T>(FLT_MAX_F), mask);
        AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mB, cmReg, static_cast<T>(-FLT_MAX_F), mask);
        AscendC::Reg::Or(mC, mA, mB, mask);
        AscendC::Reg::Not(mFinite, mC, mask);
        AscendC::Reg::And(mReplace, mTmpInf, mFinite, mask);
        AscendC::Reg::Select(denReg, tmpReg, denReg, mReplace);
        AscendC::Reg::Maxs(denReg, denReg, static_cast<T>(0), mask);
        // --- rstd = 1 / sqrt(cur_var + epsilon) (T2 denominator guard, epsilon from TilingData) ---
        AscendC::Reg::Adds(denReg, denReg, epsilon, mask);
        AscendC::Reg::Sqrt(denReg, denReg, mask);
        AscendC::Reg::Sub(diffReg, xReg, cmReg, mask);
        AscendC::Reg::Div(dstReg, diffReg, denReg, mask);
        AscendC::Reg::StoreAlign(tAddr + off, dstReg, mask);
    }
}

// ===========================================================================
// VF3: INTrainingUpdateV2AffineVF — optional affine chain (design/Kernel.md §9.4)
//
//   y = t * gamma + beta  =>  Reg::MulAddDst(betaReg, tReg, gammaReg) = beta + t*gamma
// (MulAddDst(dst,src0,src1) = dst + src0*src1; loading dst=beta is what yields y.)
// Called only when gamma AND beta are both present (call-site switch, no VF branch).
// ===========================================================================
template <typename T>
__simd_vf__ inline void INTrainingUpdateV2AffineVF(__ubuf__ T* yAddr, __ubuf__ T* gammaAddr, __ubuf__ T* betaAddr,
                                                   uint32_t totalElems, uint16_t repeatTime)
{
    constexpr int32_t kVlElems = 256 / static_cast<int32_t>(sizeof(T));
    AscendC::Reg::RegTensor<T> tReg, gReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * kVlElems;
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(tReg, yAddr + off); // t (in place)
        AscendC::Reg::LoadAlign(gReg, gammaAddr + off);
        AscendC::Reg::LoadAlign(bReg, betaAddr + off);
        // MulAddDst(dst, src0, src1) = dst + src0*src1 => bReg = beta + t*gamma = t*gamma + beta
        AscendC::Reg::MulAddDst(bReg, tReg, gReg, mask);
        AscendC::Reg::StoreAlign(yAddr + off, bReg, mask);
    }
}

// ===========================================================================
// VF3b: INTrainingUpdateV2DirectNormAffineVF — IEEE-faithful fallback for a
// uniform (N,C) tile whose per-instance scalars are non-finite / extreme.
//
//     y = A * (x - cm) + beta_eff        (A already includes gamma)
//
// A (= gamma/den, or 1/den when gamma is absent) and cm are pre-computed in
// plain fp32 on the scalar unit.  Folding gamma into A (instead of computing the
// intermediate t = (x-cm)/den and then t*gamma) avoids the subnormal underflow
// that would turn a tiny-but-nonzero t into 0 and then 0*inf into NaN, while the
// fp64 oracle keeps t normal and yields +-inf.  Plain fp32 arithmetic
// propagates +-inf/NaN exactly like the fp64 oracle for these extreme scalars.
// ===========================================================================
template <typename T>
__simd_vf__ inline void INTrainingUpdateV2DirectNormAffineVF(__ubuf__ T* yAddr, __ubuf__ T* xAddr, T cm, T aScale,
                                                             T betaEff, uint32_t totalElems, uint16_t repeatTime)
{
    constexpr int32_t kVlElems = 256 / static_cast<int32_t>(sizeof(T));
    AscendC::Reg::RegTensor<T> xReg, yReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * kVlElems;
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(xReg, xAddr + off);
        AscendC::Reg::Adds(yReg, xReg, -cm, mask);     // x - cm
        AscendC::Reg::Muls(yReg, yReg, aScale, mask);  // * A
        AscendC::Reg::Adds(yReg, yReg, betaEff, mask); // + beta_eff
        AscendC::Reg::StoreAlign(yAddr + off, yReg, mask);
    }
}

// ===========================================================================
// VF3c: INTrainingUpdateV2BetaInfVF — y = A*(x - cm) + beta for a finite
// gamma and a non-finite beta (+-inf / NaN), with cm and rstd finite.
//
// In fp64, every factor of the product term is finite and x is fp16/fp32, so
// A*(x-cm) is finite for finite x and +-inf only for x = +-inf.  Hence:
//   * finite x  -> y == beta (a finite value + +-inf = +-inf);
//   * x = +-inf -> y = A*(x-cm) + beta (the product keeps its sign).
// Evaluating A*(x-cm)+beta directly for every element would overflow fp32 for
// the (finite) huge products (e.g. A*(x-cm) ~ 1e45) and turn finite+(-inf) into
// inf-inf = NaN, so the finite-x result is selected from beta directly.  The
// mask is false for NaN x as well, giving NaN.
// ===========================================================================
template <typename T>
__simd_vf__ inline void INTrainingUpdateV2BetaInfVF(__ubuf__ T* yAddr, __ubuf__ T* xAddr, T cm, T aScale, T beta,
                                                    uint32_t totalElems, uint16_t repeatTime)
{
    constexpr int32_t kVlElems = 256 / static_cast<int32_t>(sizeof(T));
    AscendC::Reg::RegTensor<T> xReg, yReg, bReg;
    AscendC::Reg::MaskReg mask, mLe, mGe, mFiniteX;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * kVlElems;
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(xReg, xAddr + off);
        AscendC::Reg::Adds(yReg, xReg, -cm, mask);    // x - cm
        AscendC::Reg::Muls(yReg, yReg, aScale, mask); // A*(x-cm)
        AscendC::Reg::Adds(yReg, yReg, beta, mask);   // + beta (correct at x=+-inf)
        AscendC::Reg::Compares<T, AscendC::CMPMODE::LE>(mLe, xReg, static_cast<T>(FLT_MAX_F), mask);
        AscendC::Reg::Compares<T, AscendC::CMPMODE::GE>(mGe, xReg, static_cast<T>(-FLT_MAX_F), mask);
        AscendC::Reg::And(mFiniteX, mLe, mGe, mask);
        AscendC::Reg::Duplicate(bReg, beta);
        AscendC::Reg::Select(yReg, bReg, yReg, mFiniteX); // finite x -> beta
        AscendC::Reg::StoreAlign(yAddr + off, yReg, mask);
    }
}

// ===========================================================================
// VF4: INTrainingUpdateV2PreciseNormVF — cancellation-free normalization +
// optional affine (precision path; tiles whose (N,C) instance is uniform).
//
// The design chain  t = (x - cur_mean) * rstd ; y = t * gamma + beta  is
// ill-conditioned when |gamma * rstd| is large but y is small: the fp32
// rounding of the O(1e7) product t*gamma is O(1e-3), which dominates the
// O(1e-2) result and can even flip the fp16 overflow boundary.
//
// Fold cur_mean and beta into the per-(N,C) scalar
//     x0 = cur_mean - beta / A,      A = rstd * gamma
// so that                     y = A * (x - x0)
// is cancellation-free element-wise. A and x0 are pre-computed in fp64 on the
// scalar unit (once per tile; (N,C) is uniform when split.axis >= 2) and split
// as A = Ah + Al and x0 = x0h + x0l (double-float). The VF then evaluates
//     y = A * (x - x0) + C                  (C == 0, or beta when gamma == 0)
// entirely as a double-float error-free transform:
//   * d = x - x0 is carried as (dh + dl) via two chained 2Sum's: a plain fp32
//     d rounds at ~ulp(d), which the large |A| amplifies to ~ulp(y) and can
//     flip the fp16 overflow boundary;
//   * the product residual fma(Ah,dh,-p) + Ah*dl + Al*dh makes y the correctly
//     rounded fp32 value of the full double-float expression.
// ===========================================================================
template <typename T, bool IS_FP16>
__simd_vf__ inline void INTrainingUpdateV2PreciseNormVF(__ubuf__ T* yAddr, __ubuf__ T* xAddr, T cmh, T cml, T rh, T rl,
                                                        T gA, T beta, int32_t gFirst, uint32_t totalElems,
                                                        uint16_t repeatTime)
{
    constexpr int32_t kVlElems = 256 / static_cast<int32_t>(sizeof(T));
    AscendC::Reg::RegTensor<T> xReg, sReg, bbReg, tReg, eReg, dhReg, dlReg, uhReg, ulReg, phReg, plReg, shReg, tmpReg,
        ahReg, gReg, cReg, yReg;
    AscendC::Reg::MaskReg mask, mUInf, mPInf, mSInf, mTmp;
    uint32_t remaining = totalElems; // UpdateMask decrements in place
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * kVlElems;
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(xReg, xAddr + off);

        // ===== d = x - cm carried as the double-float (dh + dl) ============
        // x and the pre-halved cm are both at half scale here, so the
        // subtraction cannot overflow fp32; dl/dh are therefore d/2 and the
        // unhalved gOut below restores the correct product magnitude.
        AscendC::Reg::Muls(xReg, xReg, static_cast<T>(0.5), mask);
        AscendC::Reg::Adds(sReg, xReg, -cmh, mask); // s = x/2 - cm/2
        AscendC::Reg::Sub(bbReg, sReg, xReg, mask); // bb = s - x
        AscendC::Reg::Sub(tReg, sReg, bbReg, mask); // t  = s - bb
        AscendC::Reg::Sub(eReg, xReg, tReg, mask);  // e1 = x - t
        AscendC::Reg::Muls(bbReg, bbReg, static_cast<T>(-1), mask);
        AscendC::Reg::Adds(bbReg, bbReg, -cmh, mask); // (-cm) - bb
        AscendC::Reg::Add(eReg, eReg, bbReg, mask);   // e1 complete
        AscendC::Reg::Adds(dhReg, sReg, -cml, mask);  // dh = s - cm_lo
        AscendC::Reg::Sub(bbReg, dhReg, sReg, mask);  // bb = dh - s
        AscendC::Reg::Sub(tReg, dhReg, bbReg, mask);  // t  = dh - bb
        AscendC::Reg::Sub(dlReg, sReg, tReg, mask);   // e2 = s - t
        AscendC::Reg::Muls(bbReg, bbReg, static_cast<T>(-1), mask);
        AscendC::Reg::Adds(bbReg, bbReg, -cml, mask); // (-cm_lo) - bb
        AscendC::Reg::Add(dlReg, dlReg, bbReg, mask); // e2 complete
        AscendC::Reg::Add(dlReg, eReg, dlReg, mask);  // dl = e1 + e2

        // ===== y = gamma * rstd * d + beta ================================
        // A = rstd*gamma is never materialised (it can overflow fp32 while the
        // final value is finite).  The two scalar factors are applied in the
        // order chosen at scalar time (smaller magnitude first) so both staged
        // products stay in range whenever y is finite; beta is then added with a
        // 2Sum so a large product cancelling against beta keeps full accuracy.
        AscendC::Reg::Duplicate(ahReg, rh);
        AscendC::Reg::Duplicate(gReg, gA);
        if (gFirst != 0) {
            // u = gamma * d (gamma exact), then p = rstd * u (rstd double-float)
            AscendC::Reg::Mul(uhReg, dhReg, gReg, mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mUInf, uhReg, static_cast<T>(FLT_MAX_F), mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mTmp, uhReg, static_cast<T>(-FLT_MAX_F), mask);
            AscendC::Reg::Or(mUInf, mUInf, mTmp, mask);
            AscendC::Reg::Muls(ulReg, uhReg, static_cast<T>(-1), mask);
            AscendC::Reg::MulAddDst(ulReg, gReg, dhReg, mask); // ul = g*dh - uh
            AscendC::Reg::Muls(tmpReg, dlReg, gA, mask);       // g*dl
            AscendC::Reg::Add(ulReg, ulReg, tmpReg, mask);
            AscendC::Reg::Mul(phReg, uhReg, ahReg, mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mPInf, phReg, static_cast<T>(FLT_MAX_F), mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mTmp, phReg, static_cast<T>(-FLT_MAX_F), mask);
            AscendC::Reg::Or(mPInf, mPInf, mTmp, mask);
            AscendC::Reg::Muls(plReg, phReg, static_cast<T>(-1), mask);
            AscendC::Reg::MulAddDst(plReg, ahReg, uhReg, mask); // pl = rh*uh - ph
            AscendC::Reg::Muls(tmpReg, ulReg, rh, mask);
            AscendC::Reg::Add(plReg, plReg, tmpReg, mask);
            AscendC::Reg::Muls(tmpReg, uhReg, rl, mask);
            AscendC::Reg::Add(plReg, plReg, tmpReg, mask);
        } else {
            // u = rstd * d (rstd double-float), then p = gamma * u (gamma exact)
            AscendC::Reg::Mul(uhReg, dhReg, ahReg, mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mUInf, uhReg, static_cast<T>(FLT_MAX_F), mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mTmp, uhReg, static_cast<T>(-FLT_MAX_F), mask);
            AscendC::Reg::Or(mUInf, mUInf, mTmp, mask);
            AscendC::Reg::Muls(ulReg, uhReg, static_cast<T>(-1), mask);
            AscendC::Reg::MulAddDst(ulReg, ahReg, dhReg, mask); // ul = rh*dh - uh
            AscendC::Reg::Muls(tmpReg, dlReg, rh, mask);        // rh*dl
            AscendC::Reg::Add(ulReg, ulReg, tmpReg, mask);
            AscendC::Reg::Muls(tmpReg, dhReg, rl, mask); // rl*dh
            AscendC::Reg::Add(ulReg, ulReg, tmpReg, mask);
            AscendC::Reg::Mul(phReg, uhReg, gReg, mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mPInf, phReg, static_cast<T>(FLT_MAX_F), mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mTmp, phReg, static_cast<T>(-FLT_MAX_F), mask);
            AscendC::Reg::Or(mPInf, mPInf, mTmp, mask);
            AscendC::Reg::Muls(plReg, phReg, static_cast<T>(-1), mask);
            AscendC::Reg::MulAddDst(plReg, gReg, uhReg, mask); // pl = g*uh - ph
            AscendC::Reg::Muls(tmpReg, ulReg, gA, mask);       // g*ul
            AscendC::Reg::Add(plReg, plReg, tmpReg, mask);
        }

        // ===== y = fl(product + beta) via 2Sum(ph, beta) ==================
        AscendC::Reg::Duplicate(cReg, beta);
        AscendC::Reg::Add(shReg, phReg, cReg, mask);  // sh = ph + beta
        AscendC::Reg::Sub(bbReg, shReg, phReg, mask); // bb = sh - ph
        AscendC::Reg::Sub(tReg, shReg, bbReg, mask);  // t  = sh - bb
        AscendC::Reg::Sub(eReg, phReg, tReg, mask);   // e1 = ph - t
        AscendC::Reg::Sub(bbReg, cReg, bbReg, mask);  // bb = beta - bb
        AscendC::Reg::Add(eReg, eReg, bbReg, mask);   // e = e1 + (beta - bb)
        AscendC::Reg::Add(plReg, plReg, eReg, mask);  // low = product_low + e
        // Overflow guards: a saturated intermediate means the exact value is out
        // of fp32 range, so drop the low part (which is inf-inf = NaN) and keep
        // the signed +-inf high part.
        AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mSInf, shReg, static_cast<T>(FLT_MAX_F), mask);
        AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mTmp, shReg, static_cast<T>(-FLT_MAX_F), mask);
        AscendC::Reg::Or(mSInf, mSInf, mTmp, mask);
        AscendC::Reg::Or(mSInf, mSInf, mUInf, mask);
        AscendC::Reg::Or(mSInf, mSInf, mPInf, mask);
        AscendC::Reg::Duplicate(tmpReg, static_cast<T>(0));
        AscendC::Reg::Select(plReg, tmpReg, plReg, mSInf);
        // Undo the half-scale of the whole chain (exact power of two).
        AscendC::Reg::Muls(shReg, shReg, static_cast<T>(2), mask);
        AscendC::Reg::Muls(plReg, plReg, static_cast<T>(2), mask);
        AscendC::Reg::Add(yReg, shReg, plReg, mask);
        if constexpr (IS_FP16) {
            // fp16 overflow rounds at |y| == 65520 (fp64 oracle).  The fp32
            // intermediate can land exactly on 65520 while the true DD value is
            // still below it, which would wrongly produce Inf.  Re-decide from
            // the exact residual (sh + pl) - y: when y == +-65520 and the true
            // value is on the finite side, snap to the neighbouring fp32 below.
            AscendC::Reg::Sub(bbReg, yReg, shReg, mask);  // bb = y - sh
            AscendC::Reg::Sub(tReg, yReg, bbReg, mask);   // t  = y - bb
            AscendC::Reg::Sub(eReg, shReg, tReg, mask);   // e1 = sh - t
            AscendC::Reg::Sub(plReg, plReg, bbReg, mask); // e2 = pl - bb
            AscendC::Reg::Add(plReg, eReg, plReg, mask);  // ylo residual
            AscendC::Reg::Duplicate(gReg, static_cast<T>(65519.9921875f));
            AscendC::Reg::Compares<T, AscendC::CMPMODE::EQ>(mUInf, yReg, static_cast<T>(65520.0f), mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::LT>(mTmp, plReg, static_cast<T>(0), mask);
            AscendC::Reg::And(mUInf, mUInf, mTmp, mask);
            AscendC::Reg::Select(yReg, gReg, yReg, mUInf);
            AscendC::Reg::Duplicate(gReg, static_cast<T>(-65519.9921875f));
            AscendC::Reg::Compares<T, AscendC::CMPMODE::EQ>(mUInf, yReg, static_cast<T>(-65520.0f), mask);
            AscendC::Reg::Compares<T, AscendC::CMPMODE::GT>(mTmp, plReg, static_cast<T>(0), mask);
            AscendC::Reg::And(mUInf, mUInf, mTmp, mask);
            AscendC::Reg::Select(yReg, gReg, yReg, mUInf);
        }
        AscendC::Reg::StoreAlign(yAddr + off, yReg, mask);
    }
}

// ===========================================================================
// Double-float (two fp32) scalar helpers.
//
// The AIV scalar unit rejects fp64 ("double precision operation is not allowed
// in aicore function"), but the per-(N,C) statistics below need more than the
// 24-bit fp32 mantissa: x0 = cur_mean - beta/A must be known to ~2^-35 so that
// the per-element cancellation-free product A*(x - x0) keeps the tiny result y
// within the fp32 rounding budget.  These helpers implement a minimal
// double-float library (add/sub/mul/div/sqrt/reciprocal), each accurate to
// ~2^-48 relative.  The exact two-product residual uses a Dekker split (scalar
// `fmaf` is not available in AICore); the split is scaled by an exact power of
// two for operands above FLT_MAX/4097 so it never overflows on the full-range
// scale factors produced by the whitebox `inf` inputs.
// ===========================================================================
struct DDFloat {
    float hi;
    float lo;
};

__aicore__ inline DDFloat DDFFrom(float x)
{
    DDFloat r;
    r.hi = x;
    r.lo = 0.0f;
    return r;
}

__aicore__ inline DDFloat DDFTwoSum(float a, float b)
{
    DDFloat r;
    r.hi = a + b;
    const float bb = r.hi - a;
    r.lo = (a - (r.hi - bb)) + (b - bb);
    return r;
}

// Dekker split a = hi + lo with hi carrying the top 12 mantissa bits.
// The naive `c = 4097*a` overflows for |a| > FLT_MAX/4097 (~8.3e34), which
// happens for the large gamma/statistic scale factors produced by the
// full-range exponential whitebox inputs.  When |a| is that large the operand
// is scaled by the exact power of two 2^-32 first (no rounding), split, and the
// two parts are scaled back by 2^+32; the result is identical to the direct
// split but never overflows.
__aicore__ inline void DDFSplit(float a, float& hi, float& lo)
{
    const float kSplit = 4097.0f;                     // 2^12 + 1
    const float kScaleDown = 2.3283064365386963e-10f; // 2^-32 (exact)
    const float kScaleUp = 4.294967296e9f;            // 2^+32 (exact)
    if ((a > FLT_MAX_F / kSplit) || (a < -FLT_MAX_F / kSplit)) {
        const float as = a * kScaleDown;
        const float c = kSplit * as;
        const float big = c - as;
        hi = (c - big) * kScaleUp;
        lo = (as - (c - big)) * kScaleUp;
    } else {
        const float c = kSplit * a;
        const float big = c - a;
        hi = c - big;
        lo = a - hi;
    }
}

__aicore__ inline DDFloat DDFTwoProd(float a, float b)
{
    const float kSplit = 4097.0f;                // 2^12 + 1
    const float kDown = 2.3283064365386963e-10f; // 2^-32 (exact)
    const float kUp = 4.294967296e9f;            // 2^+32 (exact)
    const float aAbs = (a < 0.0f) ? -a : a;
    const float bAbs = (b < 0.0f) ? -b : b;
    const bool aFin = (a == a) && (aAbs <= FLT_MAX_F);
    const bool bFin = (b == b) && (bAbs <= FLT_MAX_F);
    const float p = a * b;
    // Overflow-safe split/product: DDFSplit overflows for |a| > FLT_MAX/kSplit
    // (its scale-back rounds above FLT_MAX), and the rounded product can
    // overflow to +-inf even when both operands are below that threshold (e.g.
    // square_sum == FLT_MAX).  Scale an operand into range, take the exact DD
    // product there, and scale the result back (power-of-two scaling is exact).
    const bool over = aFin && bFin &&
                      ((p > FLT_MAX_F) || (p < -FLT_MAX_F) || (aAbs > FLT_MAX_F / kSplit) ||
                       (bAbs > FLT_MAX_F / kSplit));
    if (over) {
        float as = a;
        float bs = b;
        int32_t nUp;
        if (aAbs >= bAbs) {
            as = a * kDown;
        } else {
            bs = b * kDown;
        }
        nUp = 1;
        const float p2 = as * bs;
        if ((p2 > FLT_MAX_F) || (p2 < -FLT_MAX_F)) {
            as = a * kDown * kDown;
            bs = b * kDown * kDown;
            nUp = 4;
        }
        DDFloat r;
        r.hi = as * bs;
        float ah, al, bh, bl;
        DDFSplit(as, ah, al);
        DDFSplit(bs, bh, bl);
        r.lo = ((ah * bh - r.hi) + ah * bl + al * bh) + al * bl;
        for (int32_t i = 0; i < nUp; ++i) {
            r.hi *= kUp;
            r.lo *= kUp;
        }
        return r;
    }
    DDFloat r;
    r.hi = p;
    float ah, al, bh, bl;
    DDFSplit(a, ah, al);
    DDFSplit(b, bh, bl);
    r.lo = ((ah * bh - r.hi) + ah * bl + al * bh) + al * bl; // exact residual
    return r;
}

__aicore__ inline DDFloat DDFAdd(DDFloat a, DDFloat b)
{
    DDFloat s = DDFTwoSum(a.hi, b.hi);
    const float e = s.lo + a.lo + b.lo;
    const float hi = s.hi + e;
    DDFloat r;
    r.hi = hi;
    r.lo = e - (hi - s.hi);
    return r;
}

__aicore__ inline DDFloat DDFSub(DDFloat a, DDFloat b)
{
    DDFloat nb;
    nb.hi = -b.hi;
    nb.lo = -b.lo;
    return DDFAdd(a, nb);
}

__aicore__ inline DDFloat DDFMul(DDFloat a, DDFloat b)
{
    DDFloat p = DDFTwoProd(a.hi, b.hi);
    const float e = p.lo + a.hi * b.lo + a.lo * b.hi;
    const float hi = p.hi + e;
    DDFloat r;
    r.hi = hi;
    r.lo = e - (hi - p.hi);
    return r;
}

__aicore__ inline DDFloat DDFRecip(DDFloat a); // defined below; used for the overflow fallback

__aicore__ inline DDFloat DDFDiv(DDFloat a, DDFloat b)
{
    const float q = a.hi / b.hi;
    const float qb = q * b.hi;
    const bool qFin = (q == q) && (qb == qb) && (qb <= FLT_MAX_F) && (qb >= -FLT_MAX_F);
    if (qFin) {
        DDFloat qd = DDFFrom(q);
        DDFloat r = DDFSub(a, DDFMul(qd, b));
        const float q1 = r.hi / b.hi;
        return DDFAdd(qd, DDFFrom(q1));
    }
    // The residual a - q*b cannot be formed when q*b overflows fp32 (a near
    // FLT_MAX, e.g. square_sum = FLT_MAX): fall back to reciprocal-multiply,
    // which never materialises a product larger than a.
    return DDFMul(a, DDFRecip(b));
}

__aicore__ inline DDFloat DDFSqrt(DDFloat a)
{
    const float s0 = sqrt(a.hi);
    DDFloat sd = DDFFrom(s0);
    DDFloat diff = DDFSub(a, DDFMul(sd, sd));
    DDFloat twoS = DDFMul(DDFFrom(2.0f), sd);
    return DDFAdd(sd, DDFDiv(diff, twoS));
}

__aicore__ inline DDFloat DDFRecip(DDFloat a)
{
    const float q0 = 1.0f / a.hi;
    DDFloat qd = DDFFrom(q0);
    DDFloat r = DDFSub(DDFFrom(1.0f), DDFMul(a, qd));
    return DDFAdd(qd, DDFMul(qd, r));
}

// ===========================================================================
// ComputePreciseNormAffineScalars — per-(N,C) double-float pre-computation:
//     rstd = 1 / sqrt(max(square_sum/num - cur_mean^2, 0) + epsilon)
//     A    = rstd * gamma
//     x0   = cur_mean - beta / A      (or 0 when gamma == 0, with C = beta)
// Outputs Ah = fp32(A), (x0h, x0l) = double-float(x0), C (additive constant).
// Runs on the scalar unit, once per tile whose (N,C) instance is uniform.
// ===========================================================================
__aicore__ inline bool IsFiniteF(float x)
{
    // fp32 finite test that is false for both +-inf and NaN.
    return (x == x) && (x <= FLT_MAX_F) && (x >= -FLT_MAX_F);
}

// `safe` reports whether the cancellation-free reformulation
// y = A*(x - x0) + C is numerically valid for this (N,C) instance:
// every input is finite, cur_var/rstd/A/x0 stay finite, and beta/A does not
// overflow the fp32/DD range.  When it is false the caller must use the direct
// design chain (NormVF [+ AffineVF]), which propagates +-inf/NaN per IEEE and
// matches the fp64 oracle (the reformulation would turn +-inf beta/A into NaN).
__aicore__ inline void ComputePreciseNormAffineScalars(float sumV, float ssV, float gammaV, float betaV, bool hasAffine,
                                                       int64_t num, float epsilonHi, float epsilonLo, float& cmh,
                                                       float& cml, float& rh, float& rl, float& gOut, float& betaOut,
                                                       int32_t& gFirst, bool& safe)
{
    // num as a double-float (num is an exact integer; split the high fp32 part
    // and its integer residual so the division keeps full precision).
    DDFloat dnum;
    dnum.hi = static_cast<float>(num);
    dnum.lo = static_cast<float>(num - static_cast<int64_t>(dnum.hi));

    // epsilon is the fp32 TilingData field (design/TilingData.md §1); carried as
    // the high part of a double-float so the same DD helper chain is reused.
    DDFloat epsDd;
    epsDd.hi = epsilonHi;
    epsDd.lo = epsilonLo;

    // square_sum may legitimately be +-inf while the clamping/repair below yields a
    // finite cur_var (e.g. ss=-inf -> cv clamped to 0), and the fold then stays exact.
    // Non-finite sum/gamma/beta are still caught by the finite checks on cm / Ad / q.
    safe = IsFiniteF(sumV) && IsFiniteF(gammaV) && IsFiniteF(betaV);

    const DDFloat cm = DDFDiv(DDFFrom(sumV), dnum);
    const DDFloat ssOverNum = DDFDiv(DDFFrom(ssV), dnum);
    // sqrt(FLT_MAX): above this |cm| the fp32 square overflows.  For finite ss,
    // |ss/num| <= FLT_MAX for any fp32 ss and num >= 1, so cur_var = ss/num - cm^2
    // is negative and the oracle clamps it to 0.  Computing cm^2 through the DD
    // helpers would produce inf/NaN and wrongly abandon the precise path.
    constexpr float kSqrtFltMax = 1.8446744073709552e+19f;
    DDFloat cv;
    cv.hi = 0.0f;
    cv.lo = 0.0f;
    if (ssV > FLT_MAX_F || ssV != ssV) {
        // ss=+inf / NaN need the inf-propagating fp32 fallback chain.
        safe = false;
    } else if (ssV < -FLT_MAX_F) {
        // ss=-inf clamps to 0 (cv already 0, precise path stays valid).
    } else if ((cm.hi > kSqrtFltMax) || (cm.hi < -kSqrtFltMax)) {
        // finite ss, cm^2 overflows fp32 -> clamp to 0 (cv already 0)
    } else {
        cv = DDFSub(ssOverNum, DDFMul(cm, cm));
        if (cv.hi < 0.0f) {
            cv.hi = 0.0f;
            cv.lo = 0.0f;
        }
        safe = safe && IsFiniteF(cv.hi);
    }
    safe = safe && IsFiniteF(cm.hi);

    const DDFloat rstd = DDFRecip(DDFSqrt(DDFAdd(cv, epsDd)));
    safe = safe && IsFiniteF(rstd.hi);

    float gPrec = 1.0f;    // per-element multiplier applied by the VF
    float betaPrec = 0.0f; // additive beta (only when affine)
    if (hasAffine) {
        gPrec = gammaV;
        betaPrec = betaV;
    }
    safe = safe && IsFiniteF(rstd.hi) && IsFiniteF(cm.hi);

    // The elementwise d = x - cur_mean is carried at half scale (both x and cm
    // halved in the VF): when |x| + |cm| > FLT_MAX the fp32 subtraction
    // x - cm overflows even though exact y is still representable, and the DD
    // error terms then degrade to NaN.  The factor applied to d is used
    // unhalved (gOut = gPrec), so the staged products -- and thus every normal
    // intermediate -- are numerically identical to the unhalved chain; beta
    // stays half-scaled because the VF doubles the whole (product + beta) sum.
    cmh = cm.hi * 0.5f;
    cml = cm.lo * 0.5f;
    rh = rstd.hi;
    rl = rstd.lo;
    gOut = gPrec;
    betaOut = betaPrec * 0.5f;
    // Apply the scalar factor of smaller magnitude first so neither staged product
    // overflows fp32 when the final value is finite.
    const float ar = (rstd.hi < 0.0f) ? -rstd.hi : rstd.hi;
    const float ag = (gPrec < 0.0f) ? -gPrec : gPrec;
    gFirst = (ag < ar) ? 1 : 0;
}

// ===========================================================================
// ComputeBatchStatsDD — per-tile double-float batch statistics.
//
// The per-element fp32 VF1 chain loses too many bits when
//     cur_var = square_sum/num - cur_mean^2
// cancels (e.g. square_sum/num ~ cur_mean^2), because both operands are fp32
// and their difference can be far below one ulp of either.  The fp64 oracle
// keeps the difference exactly, so a host-pinned single-(N,C) tile (where the
// statistics inputs are tile-uniform) computes the whole chain in the scalar
// double-float domain instead.  All inputs must be finite (non-finite scalars
// keep the IEEE-faithful VF1 path).
//
// Mirrors golden.py exactly: cur_var = max(ss/num - cm^2, 0);
// bessel = num/(num-1) (0 for num==1); batch_mean = m*cm + (1-m)*mean (or cm);
// batch_variance = m*cur_var*bessel + (1-m)*variance (or cur_var*bessel).
// Returns false when the tile must fall back to VF1 (non-finite scalars).
// ===========================================================================
__aicore__ inline bool ComputeBatchStatsDD(float sumV, float ssV, float meanV, float varianceV, bool hasRunning,
                                           float momentum, int64_t num, float& batchMeanOut, float& batchVarOut)
{
    if (!IsFiniteF(sumV)) {
        return false;
    }
    if (hasRunning && (!IsFiniteF(meanV) || !IsFiniteF(varianceV))) {
        return false;
    }
    // cur_var uses the same clamp / inf-repair rules as the norm scalar path.
    DDFloat dnum;
    dnum.hi = static_cast<float>(num);
    dnum.lo = static_cast<float>(num - static_cast<int64_t>(dnum.hi));
    DDFloat cm = DDFDiv(DDFFrom(sumV), dnum);
    if (!IsFiniteF(cm.hi)) {
        return false;
    }
    constexpr float kSqrtFltMax = 1.8446744073709552e+19f;
    DDFloat cv;
    cv.hi = 0.0f;
    cv.lo = 0.0f;
    if (ssV != ssV) {
        return false; // ss = NaN -> VF1
    }
    if (ssV > FLT_MAX_F) {
        return false; // ss = +inf -> +inf/NaN -> VF1
    }
    if (!(ssV < -FLT_MAX_F) && (cm.hi <= kSqrtFltMax) && (cm.hi >= -kSqrtFltMax)) {
        DDFloat ssOverNum = DDFDiv(DDFFrom(ssV), dnum);
        cv = DDFSub(ssOverNum, DDFMul(cm, cm));
        if (cv.hi < 0.0f) {
            cv.hi = 0.0f;
            cv.lo = 0.0f;
        }
    }
    if (!IsFiniteF(cv.hi)) {
        return false;
    }
    // Unbiased (Bessel-corrected) variance; num == 1 -> 0.
    DDFloat bvu;
    bvu.hi = 0.0f;
    bvu.lo = 0.0f;
    if (num > 1) {
        DDFloat dn = DDFFrom(static_cast<float>(num));
        DDFloat bessel = DDFDiv(dn, DDFSub(dn, DDFFrom(1.0f)));
        bvu = DDFMul(cv, bessel);
    }
    float bm;
    float bv;
    if (hasRunning) {
        DDFloat mom = DDFFrom(momentum);
        DDFloat wOld = DDFSub(DDFFrom(1.0f), mom);
        DDFloat bmd = DDFAdd(DDFMul(mom, cm), DDFMul(wOld, DDFFrom(meanV)));
        DDFloat bvd = DDFAdd(DDFMul(mom, bvu), DDFMul(wOld, DDFFrom(varianceV)));
        bm = bmd.hi + bmd.lo;
        bv = bvd.hi + bvd.lo;
    } else {
        bm = cm.hi + cm.lo;
        bv = bvu.hi + bvu.lo;
    }
    batchMeanOut = bm;
    batchVarOut = bv;
    return true;
}

// ===========================================================================
// class INTrainingUpdateV2Kernel<T, RANK>
//
// T    = DTYPE_X (half for fp16 inputs, float for fp32 inputs)
// RANK = 4 (tilingKey 0, coordinate rank <= 4) or 8 (tilingKey 1, rank 5..8)
//
// x/y are typed T; the 6 statistical inputs and 2 statistical outputs are always
// float (OpDef dtype columns). NDDMA copies therefore carry their own element type.
// ===========================================================================
template <typename T, int64_t RANK>
class INTrainingUpdateV2Kernel {
    static constexpr int64_t MAX_NDDMA_DIMS = 5;
    static constexpr int64_t ND = (RANK <= MAX_NDDMA_DIMS) ? RANK : MAX_NDDMA_DIMS;

    // fp16 path: 16b staging -> fp32 compute -> 16b store; the fp32 result slot differs.
    static constexpr bool NEED_CAST = !std::is_same_v<T, float>;
    static constexpr int B_RESULT = NEED_CAST ? 0 : 7; // t -> y (fp32) slot
    static constexpr int B_XFP32 = NEED_CAST ? 7 : 0;  // fp32 x slot
    static constexpr int B_XSTAGE = 0;                 // x as T (staging on fp16 path)
    static constexpr int B_YOUT = 7;                   // CopyOut always reads B7

    AscendC::TPipe pipe_;
    const INTrainingUpdateV2TilingData<RANK>* td_;

    AscendC::GlobalTensor<T> gmX_;                             // input 0
    AscendC::GlobalTensor<float> gmStat_[MAX_INPUT_SLOTS];     // inputs 1..6 (always fp32)
    AscendC::GlobalTensor<T> gmY_;                             // output 0
    AscendC::GlobalTensor<float> gmStatOut_[MAX_OUTPUT_SLOTS]; // outputs 1..2 (always fp32)

    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[PHYS_NODES];
    AscendC::MultiCopyParams<T, ND> nddmaX_;
    AscendC::MultiCopyParams<float, ND> nddmaStat_[MAX_INPUT_SLOTS];
    int64_t nddmaOuterX_;
    int64_t nddmaOuterStat_[MAX_INPUT_SLOTS];
    int64_t nddmaDims_;

    float numRec_;
    float besselScale_;
    float epsilon_;
    float wNew_;
    float wOld_;
    int64_t hasAffine_;
    bool running_; // mean && variance both present (momentum update active)

public:
    __aicore__ inline void Init(GM_ADDR inputs[MAX_INPUT_SLOTS], GM_ADDR outputs[MAX_OUTPUT_SLOTS],
                                const INTrainingUpdateV2TilingData<RANK>* td)
    {
        td_ = td;
        // Empty tensor (N==0 or C==0): host sets usedCoreNum=0 -> zero compute / zero move.
        if (td_->usedCoreNum == 0) {
            return;
        }

        // --- GM binding: x / y are T; sum..variance / batch_* are fp32 ---
        gmX_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputs[0]));
        gmY_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputs[0]));
        // The kernel entry keeps every optional input in its fixed IR slot (absent
        // ones are nullptr), so the binding must follow the has* flags — binding
        // positions 1..numInputs would leave gmStat_[5]/[6] unbound whenever
        // gamma/beta are absent but mean/variance are present.
        gmStat_[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[1]));
        gmStat_[2].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[2]));
        if (td_->hasGamma) {
            gmStat_[3].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[3]));
        }
        if (td_->hasBeta) {
            gmStat_[4].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[4]));
        }
        if (td_->hasMean) {
            gmStat_[5].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[5]));
        }
        if (td_->hasVariance) {
            gmStat_[6].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputs[6]));
        }
        gmStatOut_[1].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputs[1]));
        gmStatOut_[2].SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputs[2]));

        // --- 8 TBuf slots, evenly split UB (single buffer, depth 1) ---
        for (int64_t i = 0; i < PHYS_NODES; ++i) {
            pipe_.InitBuffer(buf_[i], td_->perBufBytes);
        }

        // --- Host-folded scalars (no floating division inside the kernel) ---
        numRec_ = td_->numRec;
        besselScale_ = td_->besselScale;
        epsilon_ = td_->epsilon;
        const bool running = (td_->hasMean != 0) && (td_->hasVariance != 0);
        running_ = running;
        wNew_ = running ? td_->momentum : 1.0f;
        wOld_ = running ? (1.0f - td_->momentum) : 0.0f;
        hasAffine_ = ((td_->hasGamma != 0) && (td_->hasBeta != 0)) ? 1 : 0;

        // Missing running stats: pre-zero B5/B6 so wOld==0 cannot produce 0*garbage=NaN.
        if (!running) {
            const int32_t fillElems = static_cast<int32_t>(td_->perBufBytes / static_cast<int64_t>(sizeof(float)));
            AscendC::Duplicate(buf_[5].template Get<float>(), 0.0f, fillElems);
            AscendC::Duplicate(buf_[6].template Get<float>(), 0.0f, fillElems);
        }

        // --- NDDMA static parameters (per input slot) ---
        const int64_t k = td_->split.axis;
        nddmaDims_ = (RANK - k <= ND) ? (RANK - k) : ND;
        BuildNddmaParams<T>(nddmaX_, td_->inputStrides[0], nddmaOuterX_);
        for (int64_t i = 1; i < MAX_INPUT_SLOTS; ++i) {
            BuildNddmaParams<float>(nddmaStat_[i], td_->inputStrides[i], nddmaOuterStat_[i]);
        }
    }

    __aicore__ inline void Process()
    {
        if (td_->usedCoreNum == 0) {
            return;
        }

        event_t evMTE2toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        event_t evVtoMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
        event_t evVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        event_t evMTE3toMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));

        int64_t start = 0;
        int64_t end = 0;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tilesMain, td_->multicore.coresTail, start, end);

        int64_t innerCount = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; ++d) {
            innerCount *= td_->maxBroShape[d];
        }
        constexpr uint32_t vlF32 = AscendC::GetVecLen() / sizeof(float);

        int64_t coord[8] = {};
        for (int64_t flat = start; flat < end; ++flat) {
            int64_t aISeg = GetUBSplitRange(flat % td_->split.aO, td_->split.aO, td_->split.aI, td_->split.aITail);
            int64_t count = aISeg * innerCount;
            FlatToEffectiveCoord(flat, td_->maxBroShape, RANK, td_->split.axis, td_->split.aI, td_->split.aO, coord);

            // Cross-tile WAR: previous tile's V reads / CopyOut must be done before
            // this tile's MTE2 overwrites the reused slots.
            if (flat != start) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            }

            // --- stage 1: CopyIn (MTE2, NDDMA with on-the-fly broadcast) ---
            CopyInBrc<T>(coord, 0, B_XSTAGE, aISeg, gmX_, nddmaX_, nddmaOuterX_);
            CopyInBrc<float>(coord, 1, 1, aISeg, gmStat_[1], nddmaStat_[1], nddmaOuterStat_[1]);
            CopyInBrc<float>(coord, 2, 2, aISeg, gmStat_[2], nddmaStat_[2], nddmaOuterStat_[2]);
            if (td_->hasGamma) {
                CopyInBrc<float>(coord, 3, 3, aISeg, gmStat_[3], nddmaStat_[3], nddmaOuterStat_[3]);
            }
            if (td_->hasBeta) {
                CopyInBrc<float>(coord, 4, 4, aISeg, gmStat_[4], nddmaStat_[4], nddmaOuterStat_[4]);
            }
            if (td_->hasMean) {
                CopyInBrc<float>(coord, 5, 5, aISeg, gmStat_[5], nddmaStat_[5], nddmaOuterStat_[5]);
            }
            if (td_->hasVariance) {
                CopyInBrc<float>(coord, 6, 6, aISeg, gmStat_[6], nddmaStat_[6], nddmaOuterStat_[6]);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            // --- stage 2: Compute (V): optional Cast IN, three VF chains, optional Cast OUT ---
            if constexpr (NEED_CAST) {
                // Cast is a VF-chain break point, never in-place (B0 16b -> B7 fp32).
                AscendC::Cast(buf_[B_XFP32].template Get<float>(), buf_[B_XSTAGE].template Get<T>(),
                              AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(count));
            }

            uint16_t repeatTime = AscendC::CeilDivision(static_cast<uint32_t>(count), vlF32);
            __ubuf__ float* bmeanAddr = reinterpret_cast<__ubuf__ float*>(buf_[5].template Get<float>().GetPhyAddr());
            __ubuf__ float* bvarAddr = reinterpret_cast<__ubuf__ float*>(buf_[6].template Get<float>().GetPhyAddr());
            __ubuf__ float* sumAddr = reinterpret_cast<__ubuf__ float*>(buf_[1].template Get<float>().GetPhyAddr());
            __ubuf__ float* ssAddr = reinterpret_cast<__ubuf__ float*>(buf_[2].template Get<float>().GetPhyAddr());
            __ubuf__ float* resultAddr = reinterpret_cast<__ubuf__ float*>(
                buf_[B_RESULT].template Get<float>().GetPhyAddr());
            __ubuf__ float* xFp32Addr = reinterpret_cast<__ubuf__ float*>(
                buf_[B_XFP32].template Get<float>().GetPhyAddr());

            // Precision path (see VF4): valid only when the tile spans a single
            // (N,C) instance, because the fold scalar x0 is pre-computed once per
            // tile from the base coordinate.  Instances vary exactly on the dims
            // where the statistics inputs are NOT broadcast (their GM stride is
            // non-zero); count them over the covered region [axis, RANK).  A
            // canonical 4-D tile split on a spatial dim (axis >= 2) has no such
            // inner dim, so it stays single-instance; a tile split on the channel
            // dim is single-instance only when its segment is one channel.  When
            // the tile packs several instances, fall back to the design's
            // per-element fp32 Norm/Affine chains.
            int64_t instanceCount = (td_->inputStrides[1][td_->split.axis] != 0) ? aISeg : 1;
            for (int64_t d = td_->split.axis + 1; d < RANK; ++d) {
                if (td_->inputStrides[1][d] != 0) {
                    instanceCount *= td_->maxBroShape[d];
                }
            }
            const bool precisePath = (instanceCount == 1);
            bool preciseSafe = false;
            float sumV = 0.0f, ssV = 0.0f, gammaV = 0.0f, betaV = 0.0f;
            float cmh = 0.0f, cml = 0.0f, rh = 0.0f, rl = 0.0f, gPrec = 1.0f, betaPrec = 0.0f;
            int32_t gFirst = 0;
            if (precisePath) {
                sumV = gmStat_[1].GetValue(CalcOffset(coord, td_->inputStrides[1], RANK));
                ssV = gmStat_[2].GetValue(CalcOffset(coord, td_->inputStrides[2], RANK));
                if (hasAffine_) {
                    gammaV = gmStat_[3].GetValue(CalcOffset(coord, td_->inputStrides[3], RANK));
                    betaV = gmStat_[4].GetValue(CalcOffset(coord, td_->inputStrides[4], RANK));
                }
                ComputePreciseNormAffineScalars(sumV, ssV, gammaV, betaV, hasAffine_ != 0, td_->num, td_->epsilon,
                                                td_->epsilonLo, cmh, cml, rh, rl, gPrec, betaPrec, gFirst, preciseSafe);
            }

            // Batch statistics.  A single-(N,C) tile has tile-uniform statistics
            // inputs, so the whole chain can run in the scalar double-float domain
            // (ComputeBatchStatsDD) instead of the fp32 VF1 chain, which loses the
            // bits of cur_var = ss/num - cur_mean^2 whenever that difference
            // cancels.  Non-finite / multi-instance tiles keep the VF1 path.
            bool ddStats = false;
            if (precisePath && preciseSafe) {
                float meanV = 0.0f, varV = 0.0f;
                if (running_) {
                    meanV = gmStat_[5].GetValue(CalcOffset(coord, td_->inputStrides[5], RANK));
                    varV = gmStat_[6].GetValue(CalcOffset(coord, td_->inputStrides[6], RANK));
                }
                float bm = 0.0f, bv = 0.0f;
                ddStats = ComputeBatchStatsDD(sumV, ssV, meanV, varV, running_, td_->momentum, td_->num, bm, bv);
                if (ddStats) {
                    AscendC::Duplicate(buf_[5].template Get<float>(), bm, static_cast<int32_t>(count));
                    AscendC::Duplicate(buf_[6].template Get<float>(), bv, static_cast<int32_t>(count));
                }
            }
            if (!ddStats) {
                // Missing running stats: VF1 reads B5/B6 in place as the "old"
                // mean/variance and stores batch_* back to the same slots.  The Init
                // pre-zero is only valid for the first tile, so a later tile would
                // read the previous tile's (possibly non-finite) batch_* and fold
                // 0 * inf -> NaN.  Re-zero the tile's region here so the absent-stats
                // path keeps batch_mean=cur_mean / batch_variance=bvu (design §5.1).
                // NB: gate on running_ (stats absent), not wOld_==0 — momentum==1
                // with running stats present must keep its real old value so that
                // 0 * (-inf) folds to NaN exactly like the fp64 oracle.
                if (!running_) {
                    AscendC::Duplicate(buf_[5].template Get<float>(), 0.0f, static_cast<int32_t>(count));
                    AscendC::Duplicate(buf_[6].template Get<float>(), 0.0f, static_cast<int32_t>(count));
                }
                asc_vf_call<INTrainingUpdateV2BatchStatsVF<float>>(bmeanAddr, bvarAddr, sumAddr, ssAddr, numRec_,
                                                                   besselScale_, wNew_, wOld_,
                                                                   static_cast<uint32_t>(count), repeatTime);
            }

            if (precisePath && preciseSafe) {
                asc_vf_call<INTrainingUpdateV2PreciseNormVF<float, NEED_CAST>>(
                    resultAddr, xFp32Addr, cmh, cml, rh, rl, gPrec, betaPrec, gFirst, static_cast<uint32_t>(count),
                    repeatTime);
            }
            if (precisePath && !preciseSafe) {
                // Uniform (N,C) tile with non-finite / extreme scalars.  The
                // per-instance cm and rstd are recomputed with plain fp32
                // (inf-propagating) arithmetic; the elementwise chain is chosen so
                // that the fp64 oracle's NaN/Inf category is reproduced:
                //   * gamma non-finite  -> A = rstd*gamma is non-finite; evaluate
                //     y = A*(x-cm) + beta (folding gamma into A stops a subnormal
                //     t=(x-cm)/den from flushing to 0 and then 0*inf -> NaN);
                //   * otherwise (gamma finite) -> evaluate y = A*(x-cm) + beta with
                //     A = rstd*gamma.  This preserves the fp64 category for both
                //     finite and +-inf x when beta is +-inf / NaN (0*(+-inf)=NaN
                //     must NOT be forced, so no aScale=0 shortcut); when rstd*gamma
                //     overflows fp32 the t=(x-cm)/den chain is used instead, which
                //     keeps the sign of the large product.
                float cm = sumV * numRec_;
                float cv = (ssV * numRec_) - cm * cm;
                if (cv < 0.0f) {
                    cv = 0.0f;
                } else if ((cv != cv) && (ssV > FLT_MAX_F) && IsFiniteF(cm)) {
                    cv = ssV; // ss=+inf with finite cm -> +inf (fp64 rule)
                }
                const float den = sqrt(cv + td_->epsilon);
                const float rstd = 1.0f / den;
                const float betaEff = hasAffine_ ? betaV : 0.0f;
                const float gammaUse = hasAffine_ ? gammaV : 1.0f;
                const bool gammaNonFinite = !IsFiniteF(gammaUse);
                const bool betaNonFinite = hasAffine_ && !IsFiniteF(betaEff);
                const float aScale = rstd * gammaUse;
                const bool aZero = (aScale == 0.0f) && IsFiniteF(cm) && IsFiniteF(rstd);
                if ((!gammaNonFinite && betaNonFinite && IsFiniteF(cm) && IsFiniteF(rstd)) || aZero) {
                    // gamma/cm/rstd finite + beta +-inf/NaN, OR A == 0 (rstd == 0
                    // from ss = +inf, or gamma == 0): the fp64 product is finite
                    // (zero) for finite x, so y == beta there; only x = +-inf keeps
                    // 0*(+-inf) = NaN.  Avoids both the fp32 overflow of A*(x-cm)
                    // (finite + -inf = NaN) and the 0 * (overflowed x-cm) = NaN.
                    asc_vf_call<INTrainingUpdateV2BetaInfVF<float>>(resultAddr, xFp32Addr, cm, aScale, betaEff,
                                                                    static_cast<uint32_t>(count), repeatTime);
                } else if (IsFiniteF(aScale)) {
                    // A = rstd*gamma representable: folding gamma into A avoids the
                    // subnormal underflow of t=(x-cm)/den before its *gamma.
                    asc_vf_call<INTrainingUpdateV2DirectNormAffineVF<float>>(resultAddr, xFp32Addr, cm, aScale, betaEff,
                                                                             static_cast<uint32_t>(count), repeatTime);
                } else if (!gammaNonFinite) {
                    // gamma finite but rstd*gamma overflows fp32: the t=(x-cm)/den
                    // chain keeps the (large) product in range for finite gamma.
                    asc_vf_call<INTrainingUpdateV2NormVF<float>>(resultAddr, xFp32Addr, sumAddr, ssAddr, numRec_,
                                                                 epsilon_, static_cast<uint32_t>(count), repeatTime);
                    if (hasAffine_) {
                        __ubuf__ float* gammaAddr = reinterpret_cast<__ubuf__ float*>(
                            buf_[3].template Get<float>().GetPhyAddr());
                        __ubuf__ float* betaAddr = reinterpret_cast<__ubuf__ float*>(
                            buf_[4].template Get<float>().GetPhyAddr());
                        asc_vf_call<INTrainingUpdateV2AffineVF<float>>(resultAddr, gammaAddr, betaAddr,
                                                                       static_cast<uint32_t>(count), repeatTime);
                    }
                } else {
                    // gamma non-finite: A = rstd*gamma is +-inf/NaN; evaluate
                    // y = A*(x-cm) + beta directly so 0*inf -> NaN is preserved.
                    asc_vf_call<INTrainingUpdateV2DirectNormAffineVF<float>>(resultAddr, xFp32Addr, cm, aScale, betaEff,
                                                                             static_cast<uint32_t>(count), repeatTime);
                }
            } else if (!precisePath) {
                // Non-uniform tile (spans several (N,C)): per-element design chain.
                asc_vf_call<INTrainingUpdateV2NormVF<float>>(resultAddr, xFp32Addr, sumAddr, ssAddr, numRec_, epsilon_,
                                                             static_cast<uint32_t>(count), repeatTime);
                if (hasAffine_) {
                    __ubuf__ float* gammaAddr = reinterpret_cast<__ubuf__ float*>(
                        buf_[3].template Get<float>().GetPhyAddr());
                    __ubuf__ float* betaAddr = reinterpret_cast<__ubuf__ float*>(
                        buf_[4].template Get<float>().GetPhyAddr());
                    asc_vf_call<INTrainingUpdateV2AffineVF<float>>(resultAddr, gammaAddr, betaAddr,
                                                                   static_cast<uint32_t>(count), repeatTime);
                }
            }
            if constexpr (NEED_CAST) {
                // fp32 result (B0) -> 16b y (B7), ties-to-even.
                AscendC::Cast(buf_[B_YOUT].template Get<T>(), buf_[B_RESULT].template Get<float>(),
                              AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(count));
            }

            // Input slots are free once the last V reader is done (cross-tile WAR guard).
            if (flat != end - 1) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

            // --- stage 3: CopyOut (MTE3, dense DataCopyPad, tail safe) ---
            CopyOutOne(coord, 0, B_YOUT, aISeg); // y (T)
            // batch_mean / batch_variance are per-(N,C) (shape (N,C,1,...), design §5.4
            // single-path dense DataCopyPad).  The host pins every UB tile to a single
            // (N,C) instance (per-instance split), so CalcTransferCount == 1 for both
            // statistics outputs and the in-place UB values are copied densely.
            CopyOutOne(coord, 1, 5, aISeg); // batch_mean (fp32)
            CopyOutOne(coord, 2, 6, aISeg); // batch_variance (fp32)

            if (flat != end - 1) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            }
        }
    }

private:
    // -----------------------------------------------------------------------
    // BuildNddmaParams: pre-compute the NDDMA loop descriptor for one input.
    //   NDDMA handles dims [split.axis, RANK); dim split.axis gets its length
    //   patched per tile in CopyInBrc. loopSize is the TARGET (broadcast) shape;
    //   broadcast source axes keep loopSrcStride = 0.
    // -----------------------------------------------------------------------
    template <typename U>
    __aicore__ inline void BuildNddmaParams(AscendC::MultiCopyParams<U, ND>& p, const int64_t* strides,
                                            int64_t& outerIters)
    {
        const int64_t* dstShape = td_->maxBroShape;
        const int64_t k = td_->split.axis;
        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; --d) {
            p.loopInfo.loopSize[nd] = (d == k) ? 0u : static_cast<uint32_t>(dstShape[d]);
            p.loopInfo.loopSrcStride[nd] = static_cast<uint64_t>(strides[d]);
            p.loopInfo.loopDstStride[nd] = static_cast<uint32_t>(inner);
            p.loopInfo.loopLpSize[nd] = 0;
            p.loopInfo.loopRpSize[nd] = 0;
            inner *= (d == k) ? td_->split.aI : dstShape[d];
            ++nd;
        }
        for (; nd < ND; ++nd) {
            p.loopInfo.loopSize[nd] = 1u;
            p.loopInfo.loopSrcStride[nd] = 0u;
            p.loopInfo.loopDstStride[nd] = static_cast<uint32_t>(inner);
            p.loopInfo.loopLpSize[nd] = 0;
            p.loopInfo.loopRpSize[nd] = 0;
        }
        p.constantValue = static_cast<U>(0);
        outerIters = 1;
        for (int64_t d = k; d < RANK - nddmaDims_; ++d) {
            outerIters *= (d == k) ? td_->split.aI : dstShape[d];
        }
    }

    // -----------------------------------------------------------------------
    // CopyInBrc: GM -> UB for one input via NDDMA (never flat DataCopyPad, no TQue).
    // RANK <= 5: one DataCopy covers every coordinate dim; RANK > 5: the dims between
    // the flat layer and the NDDMA layer are handled by an explicit outer loop.
    // -----------------------------------------------------------------------
    template <typename U>
    __aicore__ inline void CopyInBrc(const int64_t* coord, int64_t inputIdx, int slot, int64_t aISeg,
                                     const AscendC::GlobalTensor<U>& src,
                                     const AscendC::MultiCopyParams<U, ND>& baseParams, int64_t outerIters)
    {
        const int64_t k = td_->split.axis;
        int64_t off = CalcOffset(coord, td_->inputStrides[inputIdx], RANK);

        auto params = baseParams;
        int64_t kNd = RANK - 1 - k;
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; ++nd) {
            if (nd == kNd) {
                params.loopInfo.loopSize[nd] = static_cast<uint32_t>(aISeg);
            }
            params.loopInfo.loopDstStride[nd] = static_cast<uint32_t>(inner);
            inner *= params.loopInfo.loopSize[nd];
        }

        static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                     AscendC::NdDmaConfig::unsetPad, false};
        if constexpr (RANK <= MAX_NDDMA_DIMS) {
            AscendC::DataCopy<U, ND, cfg>(buf_[slot].template Get<U>(), src[off], params);
        } else {
            AscendC::LocalTensor<U> buf = buf_[slot].template Get<U>();
            int64_t elemBase = off;
            for (int64_t oi = 0; oi < outerIters; ++oi) {
                int64_t elemAdj = 0;
                int64_t tmp = oi;
                for (int64_t d = RANK - nddmaDims_ - 1; d >= k; --d) {
                    int64_t sz = (d == k) ? aISeg : td_->maxBroShape[d];
                    elemAdj += (tmp % sz) * td_->inputStrides[inputIdx][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<U, ND, cfg>(buf[oi * inner], src[elemBase + elemAdj], params);
            }
        }
    }

    // -----------------------------------------------------------------------
    // CopyOutOne: UB -> GM dense DataCopyPad (blockLen = count * sizeof(element)).
    // y follows T; batch_mean/batch_variance are fp32.
    // -----------------------------------------------------------------------
    __aicore__ inline void CopyOutOne(const int64_t* coord, int64_t outputIdx, int slot, int64_t aISeg)
    {
        int64_t off = CalcOffset(coord, td_->outputStrides[outputIdx], RANK);
        int64_t cnt = CalcTransferCount(td_->outputShapes[outputIdx], RANK, td_->split.axis, aISeg);
        const uint32_t elemBytes = (outputIdx == 0) ? static_cast<uint32_t>(sizeof(T)) :
                                                      static_cast<uint32_t>(sizeof(float));
        AscendC::DataCopyExtParams extParams(1, static_cast<uint32_t>(cnt) * elemBytes, 0, 0, 0);
        if (outputIdx == 0) {
            AscendC::DataCopyPad(gmY_[off], buf_[slot].template Get<T>(), extParams);
        } else {
            AscendC::DataCopyPad(gmStatOut_[outputIdx][off], buf_[slot].template Get<float>(), extParams);
        }
    }
};
