/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file smooth_l1_loss_grad_v2_dag.h
 * \brief RegBase custom VF nodes for smooth_l1_loss_grad_v2 (3-way split).
 *        Splits the original single-VF computation into three parallel-friendly VFs:
 *
 *        VF1 (CalcSignOp):   sign = select_pos + select_neg
 *          diff = predict - label
 *          select_pos  = (diff >= sigma)  ? 1.0  : 0.0
 *          select_neg  = (diff <= -sigma) ? -1.0 : 0.0
 *          sign        = select_pos + select_neg
 *          Output type: PromteT (intermediate, no Cast back to T)
 *
 *        VF2 (CalcInnerOp):  select_inner = (|diff| >= sigma) ? 0.0 : (diff * invertSigma)
 *          diff = predict - label  (recomputed — trades Sub+Cast for DAG parallelism)
 *          select_inner = (|diff| >= sigma) ? 0.0 : (diff * invertSigma)
 *          Output type: PromteT (intermediate, no Cast back to T)
 *
 *        VF3 (CalcResultOp): result = (sign + select_inner) * dout * norm
 *          gradient = sign + select_inner
 *          result   = gradient * dout * norm
 *          Output type: T (Cast back from PromteT if needed)
 *
 *        DAG topology (diamond on predict+label):
 *          CopyInBrc(predict) ──┬──→ VF1: CalcSignOp  ──→ sign(PromteT) ──┐
 *                               │                                        ├──→ VF3: CalcResultOp ──→ CopyOut
 *          CopyInBrc(label)   ──┤                                        │
 *                               ├──→ VF2: CalcInnerOp ──→ inner(PromteT) ─┤
 *          CopyInBrc(dout)   ───┼────────────────────────────────────────┘
 *                               └──→ (dout only consumed by VF3)
 *
 *        Benefits over single-VF:
 *          - dout CopyInBrc overlaps with VF1+VF2 computation (~15 instructions)
 *          - VF1 and VF2 run in parallel (both depend only on predict+label)
 *          - Each VF has fewer instructions → lower register pressure
 */

#ifndef CANN_CUSTOM_OPS_SMOOTH_L1_LOSS_GRAD_V2_DAG_H
#define CANN_CUSTOM_OPS_SMOOTH_L1_LOSS_GRAD_V2_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#endif

// ── Scalar indices (must match tiling SetScalar order) ──
constexpr int SCALAR_SIGMA_IDX = 0;
constexpr int SCALAR_NEG_SIGMA_IDX = 1;
constexpr int SCALAR_INVERT_SIGMA_IDX = 2;
constexpr int SCALAR_NORM_IDX = 3;

namespace SmoothL1LossGradV2Op {
using namespace Ops::Base;

#ifdef __CCE_AICORE__
using namespace AscendC;
constexpr static uint32_t SL1_VEC_LEN = AscendC::GetVecLen();

constexpr static MicroAPI::CastTrait SL1_CAST_B16_TO_B32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr static MicroAPI::CastTrait SL1_CAST_B32_TO_B16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// ==========================================================================
// VF1: CalcSignVF — sign = select_pos + select_neg
//   select_pos = (diff >= sigma)  ? 1.0  : 0.0
//   select_neg = (diff <= -sigma) ? -1.0 : 0.0
//   diff = predict - label
// Inputs: predict(T), label(T) + sigma, negSigma (scalars)
// Output: sign(PromteT) — intermediate, stored as PromteT (no Cast back to T)
// ==========================================================================
template <typename T, typename PromteT>
__simd_vf__ inline void CalcSignVF(
    __ubuf__ T *predictAddr,
    __ubuf__ T *labelAddr,
    __ubuf__ PromteT *signAddr,
    PromteT sigma,
    PromteT negSigma,
    uint16_t repeatTimes,
    uint32_t oneRepeat,
    uint32_t totalLen)
{
    constexpr PromteT oneFloat = static_cast<PromteT>(1.0f);
    constexpr PromteT negOneFloat = static_cast<PromteT>(-1.0f);
    constexpr PromteT zeroFloat = static_cast<PromteT>(0.0f);

    MicroAPI::MaskReg pregUp;
    MicroAPI::MaskReg maskPos;
    MicroAPI::MaskReg maskNeg;
    MicroAPI::RegTensor<PromteT> regPredict;
    MicroAPI::RegTensor<PromteT> regLabel;
    MicroAPI::RegTensor<PromteT> regDiff;
    MicroAPI::RegTensor<PromteT> regPos;
    MicroAPI::RegTensor<PromteT> regNeg;
    MicroAPI::RegTensor<PromteT> regSign;
    MicroAPI::RegTensor<PromteT> regOne;
    MicroAPI::RegTensor<PromteT> regNegOne;
    MicroAPI::RegTensor<PromteT> regZero;

    for (uint16_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
        pregUp = MicroAPI::UpdateMask<PromteT>(totalLen);

        // Load predict and label (Cast T→PromteT if needed)
        if constexpr (IsSameType<PromteT, float>::value && !IsSameType<T, PromteT>::value) {
            MicroAPI::RegTensor<T> regCopyIn;
            MicroAPI::RegTensor<T> regUnpack;
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regCopyIn, predictAddr, (int32_t)oneRepeat);
            MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regUnpack,
                             (MicroAPI::RegTensor<int16_t> &)regCopyIn);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regPredict, regUnpack, pregUp);
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regCopyIn, labelAddr, (int32_t)oneRepeat);
            MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regUnpack,
                             (MicroAPI::RegTensor<int16_t> &)regCopyIn);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regLabel, regUnpack, pregUp);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regPredict, predictAddr, (int32_t)oneRepeat);
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regLabel, labelAddr, (int32_t)oneRepeat);
        }

        // diff = predict - label
        MicroAPI::Sub(regDiff, regPredict, regLabel, pregUp);

        // Initialize constants
        MicroAPI::Duplicate(regZero, zeroFloat, pregUp);
        MicroAPI::Duplicate(regOne, oneFloat, pregUp);
        MicroAPI::Duplicate(regNegOne, negOneFloat, pregUp);

        // select_pos = (diff >= sigma) ? 1.0 : 0.0
        MicroAPI::Compares<PromteT, CMPMODE::GE>(maskPos, regDiff, sigma, pregUp);
        MicroAPI::Select<PromteT>(regPos, regOne, regZero, maskPos);

        // select_neg = (diff <= -sigma) ? -1.0 : 0.0
        MicroAPI::Compares<PromteT, CMPMODE::LE>(maskNeg, regDiff, negSigma, pregUp);
        MicroAPI::Select<PromteT>(regNeg, regNegOne, regZero, maskNeg);

        // sign = select_pos + select_neg
        // Using Add (not nested Select) to correctly handle sigma=0 edge case
        // where diff=0 satisfies both >= sigma and <= -sigma: Add gives 1+(-1)=0 (correct),
        // nested Select would give 1 (incorrect).
        MicroAPI::Add(regSign, regPos, regNeg, pregUp);

        // Store sign as PromteT (intermediate, no Cast back to T)
        MicroAPI::DataCopy<PromteT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            signAddr, regSign, (int32_t)oneRepeat, pregUp);
    }
}

// ==========================================================================
// VF2: CalcInnerVF — select_inner = (|diff| >= sigma) ? 0.0 : (diff * invertSigma)
//   diff = predict - label  (recomputed for DAG parallelism)
// Inputs: predict(T), label(T) + sigma, invertSigma (scalars)
// Output: select_inner(PromteT) — intermediate, stored as PromteT (no Cast back to T)
// ==========================================================================
template <typename T, typename PromteT>
__simd_vf__ inline void CalcInnerVF(
    __ubuf__ T *predictAddr,
    __ubuf__ T *labelAddr,
    __ubuf__ PromteT *innerAddr,
    PromteT sigma,
    PromteT invertSigma,
    uint16_t repeatTimes,
    uint32_t oneRepeat,
    uint32_t totalLen)
{
    constexpr PromteT zeroFloat = static_cast<PromteT>(0.0f);

    MicroAPI::MaskReg pregUp;
    MicroAPI::MaskReg maskAbs;
    MicroAPI::RegTensor<PromteT> regPredict;
    MicroAPI::RegTensor<PromteT> regLabel;
    MicroAPI::RegTensor<PromteT> regDiff;
    MicroAPI::RegTensor<PromteT> regAbs;
    MicroAPI::RegTensor<PromteT> regScaled;
    MicroAPI::RegTensor<PromteT> regInner;
    MicroAPI::RegTensor<PromteT> regZero;

    for (uint16_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
        pregUp = MicroAPI::UpdateMask<PromteT>(totalLen);

        // Load predict and label (Cast T→PromteT if needed)
        if constexpr (IsSameType<PromteT, float>::value && !IsSameType<T, PromteT>::value) {
            MicroAPI::RegTensor<T> regCopyIn;
            MicroAPI::RegTensor<T> regUnpack;
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regCopyIn, predictAddr, (int32_t)oneRepeat);
            MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regUnpack,
                             (MicroAPI::RegTensor<int16_t> &)regCopyIn);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regPredict, regUnpack, pregUp);
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regCopyIn, labelAddr, (int32_t)oneRepeat);
            MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regUnpack,
                             (MicroAPI::RegTensor<int16_t> &)regCopyIn);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regLabel, regUnpack, pregUp);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regPredict, predictAddr, (int32_t)oneRepeat);
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regLabel, labelAddr, (int32_t)oneRepeat);
        }

        // diff = predict - label (recomputed)
        MicroAPI::Sub(regDiff, regPredict, regLabel, pregUp);

        // |diff|
        MicroAPI::Abs(regAbs, regDiff, pregUp);

        // diff * invertSigma
        MicroAPI::Muls(regScaled, regDiff, invertSigma, pregUp);

        // Initialize zero constant
        MicroAPI::Duplicate(regZero, zeroFloat, pregUp);

        // mask_abs = (|diff| >= sigma)
        MicroAPI::Compares<PromteT, CMPMODE::GE>(maskAbs, regAbs, sigma, pregUp);

        // select_inner = (|diff| >= sigma) ? 0.0 : (diff * invertSigma)
        MicroAPI::Select<PromteT>(regInner, regZero, regScaled, maskAbs);

        // Store select_inner as PromteT (intermediate, no Cast back to T)
        MicroAPI::DataCopy<PromteT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            innerAddr, regInner, (int32_t)oneRepeat, pregUp);
    }
}

// ==========================================================================
// VF3: CalcResultVF — result = (sign + select_inner) * dout * norm
// Inputs: sign(PromteT), select_inner(PromteT), dout(T) + norm (scalar)
// Output: result(T) — Cast back from PromteT if needed
// ==========================================================================
template <typename T, typename PromteT>
__simd_vf__ inline void CalcResultVF(
    __ubuf__ PromteT *signAddr,
    __ubuf__ PromteT *innerAddr,
    __ubuf__ T *doutAddr,
    __ubuf__ T *outAddr,
    PromteT norm,
    uint16_t repeatTimes,
    uint32_t oneRepeat,
    uint32_t totalLen)
{
    MicroAPI::MaskReg pregUp;
    MicroAPI::RegTensor<PromteT> regSign;
    MicroAPI::RegTensor<PromteT> regInner;
    MicroAPI::RegTensor<PromteT> regGradient;
    MicroAPI::RegTensor<PromteT> regDout;
    MicroAPI::RegTensor<PromteT> regResult;

    for (uint16_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
        pregUp = MicroAPI::UpdateMask<PromteT>(totalLen);

        // Load sign and select_inner (PromteT, no Cast needed)
        MicroAPI::DataCopy<PromteT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            regSign, signAddr, (int32_t)oneRepeat);
        MicroAPI::DataCopy<PromteT, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            regInner, innerAddr, (int32_t)oneRepeat);

        // gradient = sign + select_inner
        MicroAPI::Add(regGradient, regSign, regInner, pregUp);

        // Load dout (Cast T→PromteT if needed)
        if constexpr (IsSameType<PromteT, float>::value && !IsSameType<T, PromteT>::value) {
            MicroAPI::RegTensor<T> regCopyIn;
            MicroAPI::RegTensor<T> regUnpack;
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regCopyIn, doutAddr, (int32_t)oneRepeat);
            MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regUnpack,
                             (MicroAPI::RegTensor<int16_t> &)regCopyIn);
            MicroAPI::Cast<PromteT, T, SL1_CAST_B16_TO_B32>(regDout, regUnpack, pregUp);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                regDout, doutAddr, (int32_t)oneRepeat);
        }

        // result = gradient * dout * norm
        MicroAPI::Mul(regResult, regGradient, regDout, pregUp);
        MicroAPI::Muls(regResult, regResult, norm, pregUp);

        // Store: Cast PromteT→T if needed
        if constexpr (IsSameType<PromteT, float>::value && !IsSameType<T, PromteT>::value) {
            MicroAPI::RegTensor<T> regTmp;
            MicroAPI::RegTensor<T> regCopyOut;
            MicroAPI::MaskReg pregT;
            MicroAPI::Cast<T, PromteT, SL1_CAST_B32_TO_B16>(regTmp, regResult, pregUp);
            MicroAPI::Pack((MicroAPI::RegTensor<uint16_t> &)regCopyOut,
                           (MicroAPI::RegTensor<uint32_t> &)regTmp);
            MicroAPI::MaskPack(pregT, pregUp);
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                outAddr, regCopyOut, (int32_t)oneRepeat, pregT);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                outAddr, regResult, (int32_t)oneRepeat, pregUp);
        }
    }
}
#endif // __CCE_AICORE__

// ==========================================================================
// ElemwiseNOP: CalcSignOp (VF1)
//   Ret=PromteT, In1=T(predict), In2=T(label), In3=PromteT(sigma), In4=PromteT(negSigma)
// ==========================================================================
template <typename T, typename PromteT = float>
struct CalcSignOp : public Vec::ElemwiseQuaternaryOP<PromteT, T, T, PromteT, PromteT> {
    __aicore__ inline CalcSignOp(LocalTensor<PromteT> &result,
                                  LocalTensor<T> &predict,
                                  LocalTensor<T> &label,
                                  PromteT &sigma,
                                  PromteT &negSigma,
                                  int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = SL1_VEC_LEN / sizeof(PromteT);
        uint32_t totalLen = count;
        uint16_t repeatTimes = (uint16_t)CeilDiv<uint32_t>(totalLen, oneRepeat);

        CalcSignVF<T, PromteT>(
            (__ubuf__ T *)predict.GetPhyAddr(),
            (__ubuf__ T *)label.GetPhyAddr(),
            (__ubuf__ PromteT *)result.GetPhyAddr(),
            sigma, negSigma,
            repeatTimes, oneRepeat, totalLen);
#endif
    }
};

// ==========================================================================
// ElemwiseNOP: CalcInnerOp (VF2)
//   Ret=PromteT, In1=T(predict), In2=T(label), In3=PromteT(sigma), In4=PromteT(invertSigma)
// ==========================================================================
template <typename T, typename PromteT = float>
struct CalcInnerOp : public Vec::ElemwiseQuaternaryOP<PromteT, T, T, PromteT, PromteT> {
    __aicore__ inline CalcInnerOp(LocalTensor<PromteT> &result,
                                   LocalTensor<T> &predict,
                                   LocalTensor<T> &label,
                                   PromteT &sigma,
                                   PromteT &invertSigma,
                                   int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = SL1_VEC_LEN / sizeof(PromteT);
        uint32_t totalLen = count;
        uint16_t repeatTimes = (uint16_t)CeilDiv<uint32_t>(totalLen, oneRepeat);

        CalcInnerVF<T, PromteT>(
            (__ubuf__ T *)predict.GetPhyAddr(),
            (__ubuf__ T *)label.GetPhyAddr(),
            (__ubuf__ PromteT *)result.GetPhyAddr(),
            sigma, invertSigma,
            repeatTimes, oneRepeat, totalLen);
#endif
    }
};

// ==========================================================================
// ElemwiseNOP: CalcResultOp (VF3)
//   Ret=T, In1=PromteT(sign), In2=PromteT(select_inner), In3=T(dout), In4=PromteT(norm)
// ==========================================================================
template <typename T, typename PromteT = float>
struct CalcResultOp : public Vec::ElemwiseQuaternaryOP<T, PromteT, PromteT, T, PromteT> {
    __aicore__ inline CalcResultOp(LocalTensor<T> &result,
                                    LocalTensor<PromteT> &sign,
                                    LocalTensor<PromteT> &selectInner,
                                    LocalTensor<T> &dout,
                                    PromteT &norm,
                                    int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = SL1_VEC_LEN / sizeof(PromteT);
        uint32_t totalLen = count;
        uint16_t repeatTimes = (uint16_t)CeilDiv<uint32_t>(totalLen, oneRepeat);

        CalcResultVF<T, PromteT>(
            (__ubuf__ PromteT *)sign.GetPhyAddr(),
            (__ubuf__ PromteT *)selectInner.GetPhyAddr(),
            (__ubuf__ T *)dout.GetPhyAddr(),
            (__ubuf__ T *)result.GetPhyAddr(),
            norm,
            repeatTimes, oneRepeat, totalLen);
#endif
    }
};

// ── Tensor dout DAG ──
// 7 nodes: 3 CopyInBrc + CalcSignOp + CalcInnerOp + CalcResultOp + CopyOut
// Diamond: OpSign and OpInner both consume OpPredict + OpLabel (parallel)
// dout CopyInBrc overlaps with VF1+VF2 computation
template <typename T, typename PromteT = float>
struct SmoothL1LossGradV2OpDag {
    using OpPredict = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using OpLabel = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;
    using OpDout = Bind<Vec::CopyInBrc<T>, Placeholder::In2<T>>;

    using OpSign = Bind<CalcSignOp<T, PromteT>, OpPredict, OpLabel,
                        Placeholder::Var<PromteT, SCALAR_SIGMA_IDX>,
                        Placeholder::Var<PromteT, SCALAR_NEG_SIGMA_IDX>>;

    using OpInner = Bind<CalcInnerOp<T, PromteT>, OpPredict, OpLabel,
                         Placeholder::Var<PromteT, SCALAR_SIGMA_IDX>,
                         Placeholder::Var<PromteT, SCALAR_INVERT_SIGMA_IDX>>;

    using OpResult = Bind<CalcResultOp<T, PromteT>, OpSign, OpInner, OpDout,
                          Placeholder::Var<PromteT, SCALAR_NORM_IDX>>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResult>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// ── Scalar dout DAG ──
// 7 nodes: 2 CopyInBrc + Duplicate + CalcSignOp + CalcInnerOp + CalcResultOp + CopyOut
template <typename T, typename PromteT = float>
struct SmoothL1LossGradV2OpScalarDag {
    using OpPredict = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using OpLabel = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;
    using OpDout = Bind<Vec::Duplicate<T>, Placeholder::In2<T, Placeholder::ScalarAttr<true>>>;

    using OpSign = Bind<CalcSignOp<T, PromteT>, OpPredict, OpLabel,
                        Placeholder::Var<PromteT, SCALAR_SIGMA_IDX>,
                        Placeholder::Var<PromteT, SCALAR_NEG_SIGMA_IDX>>;

    using OpInner = Bind<CalcInnerOp<T, PromteT>, OpPredict, OpLabel,
                         Placeholder::Var<PromteT, SCALAR_SIGMA_IDX>,
                         Placeholder::Var<PromteT, SCALAR_INVERT_SIGMA_IDX>>;

    using OpResult = Bind<CalcResultOp<T, PromteT>, OpSign, OpInner, OpDout,
                          Placeholder::Var<PromteT, SCALAR_NORM_IDX>>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResult>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace SmoothL1LossGradV2Op

#endif // CANN_CUSTOM_OPS_SMOOTH_L1_LOSS_GRAD_V2_DAG_H
