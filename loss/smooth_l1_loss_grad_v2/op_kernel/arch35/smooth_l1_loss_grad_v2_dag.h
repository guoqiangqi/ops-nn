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
 * \brief RegBase custom VF nodes for smooth_l1_loss_grad_v2.
 *        Fuses Sub+Cast and Clamp+Mul into MicroAPI __VEC_SCOPE__ nodes.
 *        Scalar Muls (invertSigma, norm) stay as Vec::Muls with Var placeholders.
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
#endif

// Custom op 1: fused Sub with U→T cast on inputs.
// Replaces predict Cast + label Cast + Sub (3 Vec nodes) → 1 node.
template <typename U, typename T = float>
struct CalcSubOp : public Vec::ElemwiseBinaryOP<T, U, U> {
    __aicore__ inline CalcSubOp(LocalTensor<T> &result,
                                 LocalTensor<U> &predict,
                                 LocalTensor<U> &label,
                                 int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = SL1_VEC_LEN / sizeof(T);
        uint32_t totalLen = count;
        uint16_t repeatTimes = (uint16_t)CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U *predictAddr = (__ubuf__ U *)predict.GetPhyAddr();
        __ubuf__ U *labelAddr = (__ubuf__ U *)label.GetPhyAddr();
        __ubuf__ T *outAddr = (__ubuf__ T *)result.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<T> regPredict;
            MicroAPI::RegTensor<T> regLabel;
            MicroAPI::RegTensor<T> regResult;

            for (uint16_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
                pregUp = MicroAPI::UpdateMask<T>(totalLen);

                if constexpr (IsSameType<T, float>::value && !IsSameType<U, T>::value) {
                    MicroAPI::RegTensor<U> regTmp;
                    MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regTmp, predictAddr, (int32_t)oneRepeat);
                    MicroAPI::Cast<T, U, SL1_CAST_B16_TO_B32>(regPredict, regTmp, pregUp);
                    MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regTmp, labelAddr, (int32_t)oneRepeat);
                    MicroAPI::Cast<T, U, SL1_CAST_B16_TO_B32>(regLabel, regTmp, pregUp);
                } else {
                    MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regPredict, predictAddr, (int32_t)oneRepeat);
                    MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regLabel, labelAddr, (int32_t)oneRepeat);
                }

                MicroAPI::Sub(regResult, regPredict, regLabel, pregUp);

                // Store in compute type T
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(outAddr, regResult, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// Custom op 2: fused clamp(-1,1) * dout with dout U→T cast.
// Replaces Duplicate(1.0) + Min + Duplicate(-1.0) + Max + Mul(dout) + dout Cast (6 Vec nodes) → 1 node.
template <typename U, typename T = float>
struct CalcClampMulDoutOp : public Vec::ElemwiseBinaryOP<T, T, U> {
    __aicore__ inline CalcClampMulDoutOp(LocalTensor<T> &result,
                                          LocalTensor<T> &xOverSigma,
                                          LocalTensor<U> &dout,
                                          int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = SL1_VEC_LEN / sizeof(T);
        uint32_t totalLen = count;
        uint16_t repeatTimes = (uint16_t)CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ T *xAddr = (__ubuf__ T *)xOverSigma.GetPhyAddr();
        __ubuf__ U *doutAddr = (__ubuf__ U *)dout.GetPhyAddr();
        __ubuf__ T *outAddr = (__ubuf__ T *)result.GetPhyAddr();

        constexpr T oneFloat = static_cast<T>(1.0f);
        constexpr T negOneFloat = static_cast<T>(-1.0f);

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<T> regX;
            MicroAPI::RegTensor<T> regDout;
            MicroAPI::RegTensor<T> regOne;
            MicroAPI::RegTensor<T> regNegOne;

            for (uint16_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
                pregUp = MicroAPI::UpdateMask<T>(totalLen);

                // Load x (already in compute type T from Muls output)
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regX, xAddr, (int32_t)oneRepeat);

                // Load dout (raw type U, cast to T)
                if constexpr (IsSameType<T, float>::value && !IsSameType<U, T>::value) {
                    MicroAPI::RegTensor<U> regTmp;
                    MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regTmp, doutAddr, (int32_t)oneRepeat);
                    MicroAPI::Cast<T, U, SL1_CAST_B16_TO_B32>(regDout, regTmp, pregUp);
                } else {
                    MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regDout, doutAddr, (int32_t)oneRepeat);
                }

                // clamp(x, -1.0, 1.0) = max(-1.0, min(1.0, x))
                MicroAPI::Duplicate(regOne, oneFloat, pregUp);
                MicroAPI::Min(regX, regX, regOne, pregUp);
                MicroAPI::Duplicate(regNegOne, negOneFloat, pregUp);
                MicroAPI::Max(regX, regX, regNegOne, pregUp);

                // result = clamped * dout
                MicroAPI::Mul(regX, regX, regDout, pregUp);

                // Store in compute type T
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(outAddr, regX, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// ── Tensor dout DAG ──
// 9 nodes: 3 CopyInBrc + CalcSubOp + Muls(invertSigma) + CalcClampMulDoutOp + Muls(norm) + Cast + CopyOut
template <typename T, typename PromteT = float>
struct SmoothL1LossGradV2OpDag {
    using OpPredict = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using OpLabel = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;
    using OpDout = Bind<Vec::CopyInBrc<T>, Placeholder::In2<T>>;

    using OpCalcSub = Bind<CalcSubOp<T, PromteT>, OpPredict, OpLabel>;
    using OpXInvertSigma = Bind<Vec::Muls<PromteT>, OpCalcSub,
                                 Placeholder::Var<PromteT, SCALAR_INVERT_SIGMA_IDX>>;
    using OpClampMul = Bind<CalcClampMulDoutOp<T, PromteT>, OpXInvertSigma, OpDout>;
    using OpMulNorm = Bind<Vec::Muls<PromteT>, OpClampMul,
                            Placeholder::Var<PromteT, SCALAR_NORM_IDX>>;
    using OpResultCast = Bind<Vec::Cast<T, PromteT, 1>, OpMulNorm>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResultCast>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// ── Scalar dout DAG ──
template <typename T, typename PromteT = float>
struct SmoothL1LossGradV2OpScalarDag {
    using OpPredict = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using OpLabel = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;
    using OpDout = Bind<Vec::Duplicate<T>, Placeholder::In2<T, Placeholder::ScalarAttr<true>>>;

    using OpCalcSub = Bind<CalcSubOp<T, PromteT>, OpPredict, OpLabel>;
    using OpXInvertSigma = Bind<Vec::Muls<PromteT>, OpCalcSub,
                                 Placeholder::Var<PromteT, SCALAR_INVERT_SIGMA_IDX>>;
    using OpClampMul = Bind<CalcClampMulDoutOp<T, PromteT>, OpXInvertSigma, OpDout>;
    using OpMulNorm = Bind<Vec::Muls<PromteT>, OpClampMul,
                            Placeholder::Var<PromteT, SCALAR_NORM_IDX>>;
    using OpResultCast = Bind<Vec::Cast<T, PromteT, 1>, OpMulNorm>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResultCast>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace SmoothL1LossGradV2Op

#endif // CANN_CUSTOM_OPS_SMOOTH_L1_LOSS_GRAD_V2_DAG_H
