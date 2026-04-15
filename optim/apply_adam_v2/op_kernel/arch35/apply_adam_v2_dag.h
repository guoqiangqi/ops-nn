/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file apply_adam_v2_dag.h
 * \brief apply_adam_v2_dag head file
 */

#ifndef CANN_CUSTOM_OPS_APPLY_ADAM_V2_DAG_H
#define CANN_CUSTOM_OPS_APPLY_ADAM_V2_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#endif

namespace AscendC {
namespace Vec {
#ifdef __CCE_AICORE__
using MicroAPI::RegTensor;

constexpr static uint16_t VECTOR_LENGTH = Ops::Base::GetVRegSize();

// ========== GradClip: grad * min(1, max_grad_norm / (global_grad_norm + epsilon)) ==========
template <typename U = float>
__aicore__ inline void CalcGradClip(
    MicroAPI::RegTensor<U>& regGradOut, MicroAPI::RegTensor<U>& regGrad, MicroAPI::MaskReg& pregUp,
    U maxGradNorm, U globalGradNorm, U epsilon)
{
    MicroAPI::RegTensor<U> regGlobalGradNorm;
    MicroAPI::RegTensor<U> regAddEps;
    MicroAPI::RegTensor<U> regMaxGradNorm;
    MicroAPI::RegTensor<U> regDivRes;
    MicroAPI::RegTensor<U> regOne;
    MicroAPI::RegTensor<U> regClipCoeff;

    MicroAPI::Duplicate(regGlobalGradNorm, globalGradNorm, pregUp);
    MicroAPI::Adds(regAddEps, regGlobalGradNorm, epsilon, pregUp);
    MicroAPI::Duplicate(regMaxGradNorm, maxGradNorm, pregUp);
    MicroAPI::Duplicate(regOne, 1.0f, pregUp);
    MicroAPI::Div(regDivRes, regMaxGradNorm, regAddEps, pregUp);
    MicroAPI::Min(regClipCoeff, regOne, regDivRes, pregUp);
    MicroAPI::Mul(regGradOut, regGrad, regClipCoeff, pregUp);
}

// ========== WeightDecay: grad_out = grad + weight_decay * var ==========
template <typename U = float>
__aicore__ inline void CalcWeightDecay(
    MicroAPI::RegTensor<U>& regGradOut, MicroAPI::RegTensor<U>& regGrad, MicroAPI::RegTensor<U>& regVar,
    MicroAPI::MaskReg& pregUp, U weightDecay)
{
    MicroAPI::RegTensor<U> regWd;
    MicroAPI::RegTensor<U> regWdMulVar;

    MicroAPI::Duplicate(regWd, weightDecay, pregUp);
    MicroAPI::Mul(regWdMulVar, regWd, regVar, pregUp);
    MicroAPI::Add(regGradOut, regGrad, regWdMulVar, pregUp);
}

// ========== GradClip + WeightDecay combined ==========
template <typename U = float>
__aicore__ inline void CalcGradClipAndWeightDecay(
    MicroAPI::RegTensor<U>& regGradOut, MicroAPI::RegTensor<U>& regGrad, MicroAPI::RegTensor<U>& regVar,
    MicroAPI::MaskReg& pregUp, U maxGradNorm, U globalGradNorm, U epsilon, U weightDecay)
{
    MicroAPI::RegTensor<U> regGradClipped;
    CalcGradClip<U>(regGradClipped, regGrad, pregUp, maxGradNorm, globalGradNorm, epsilon);
    CalcWeightDecay<U>(regGradOut, regGradClipped, regVar, pregUp, weightDecay);
}

#endif

// ========== CalcMt: m_t = m + (1 - beta1) * (grad - m) ==========
// Base class: ElemwiseTernaryOP (3 inputs: m[tensor], grad[tensor], beta1[scalar])
template <typename T, typename U = float>
struct CalcMt : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcMt(
        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& m, Ops::Base::LocalTensor<U>& grad, float& beta1,
        int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* mAddr = (__ubuf__ U*)m.GetPhyAddr();
        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regM;
            MicroAPI::RegTensor<U> regBeta1;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regSubMGrad;
            MicroAPI::RegTensor<U> regMulM;
            MicroAPI::RegTensor<U> regMt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regM, mAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                MicroAPI::Duplicate(regBeta1, beta1, pregUp);
                MicroAPI::Adds(regBeta1, regBeta1, -1.0f, pregUp);
                MicroAPI::Sub(regSubMGrad, regM, regGrad, pregUp);
                MicroAPI::Mul(regMulM, regBeta1, regSubMGrad, pregUp);
                MicroAPI::Add(regMt, regM, regMulM, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    mTAddr, regMt, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// ========== CalcVt: v_t = v + (1 - beta2) * (grad^2 - v) ==========
// Base class: ElemwiseTernaryOP (3 inputs: v[tensor], grad[tensor], beta2[scalar])
template <typename T, typename U = float>
struct CalcVt : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcVt(
        Ops::Base::LocalTensor<U>& vT, Ops::Base::LocalTensor<U>& v, Ops::Base::LocalTensor<U>& grad, float& beta2,
        int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* vAddr = (__ubuf__ U*)v.GetPhyAddr();
        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regV;
            MicroAPI::RegTensor<U> regBeta2;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regGradSquare;
            MicroAPI::RegTensor<U> regSubVGrad;
            MicroAPI::RegTensor<U> regMulV;
            MicroAPI::RegTensor<U> regVt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regV, vAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                MicroAPI::Duplicate(regBeta2, beta2, pregUp);
                MicroAPI::Adds(regBeta2, regBeta2, -1.0f, pregUp);
                MicroAPI::Mul(regGradSquare, regGrad, regGrad, pregUp);
                MicroAPI::Sub(regSubVGrad, regV, regGradSquare, pregUp);
                MicroAPI::Mul(regMulV, regBeta2, regSubVGrad, pregUp);
                MicroAPI::Add(regVt, regV, regMulV, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    vTAddr, regVt, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// ========== CalcVarT: var_t = var - lr_or_step * m_t / (epsilon + sqrt(v_t)) ==========
// Base class: Elemwise4OP (4 inputs: var[tensor], mT[tensor], vT[tensor], lr_or_step[scalar], epsilon[scalar])
// Wait: Elemwise4OP = 4 inputs. Template = 5 params (1 out + 4 in).
// Constructor: (varT, var, mT, vT, lr, epsilon, count) = 6 params without count.
// That is 4 tensor + 2 scalar = 6 inputs. Should use ElemwiseSenaryOP (6 inputs).
template <typename T, typename U = float>
struct CalcVarT : public Ops::Base::Vec::Elemwise6OP<U, U, U, U, float, float, float> {
    __aicore__ inline CalcVarT(
        Ops::Base::LocalTensor<U>& varT, Ops::Base::LocalTensor<U>& var, Ops::Base::LocalTensor<U>& mT,
        Ops::Base::LocalTensor<U>& vT, float& lrOrStep, float& epsilon, float& unusedPad, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* varTAddr = (__ubuf__ U*)varT.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regMt;
            MicroAPI::RegTensor<U> regVt;
            MicroAPI::RegTensor<U> regVarT;
            MicroAPI::RegTensor<U> regLr;
            MicroAPI::RegTensor<U> regMulLrMt;
            MicroAPI::RegTensor<U> regSqrtVt;
            MicroAPI::RegTensor<U> regAddSqrtV;
            MicroAPI::RegTensor<U> regDivRes;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, (int32_t)oneRepeat);

                MicroAPI::Duplicate(regLr, lrOrStep, pregUp);
                MicroAPI::Mul(regMulLrMt, regLr, regMt, pregUp);
                MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
                MicroAPI::Adds(regAddSqrtV, regSqrtVt, epsilon, pregUp);
                MicroAPI::Div(regDivRes, regMulLrMt, regAddSqrtV, pregUp);
                MicroAPI::Sub(regVarT, regVar, regDivRes, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    varTAddr, regVarT, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// ========== GradClipOp: grad_out = grad * min(1, max_grad_norm / (global_grad_norm + epsilon)) ==========
// Base class: ElemwiseQuaternaryOP (4 inputs: grad[tensor], maxGradNorm[scalar], globalGradNorm[scalar], epsilon[scalar])
template <typename T, typename U = float>
struct GradClipOp : public Ops::Base::Vec::ElemwiseQuaternaryOP<U, U, float, float, float> {
    __aicore__ inline GradClipOp(
        Ops::Base::LocalTensor<U>& gradOut, Ops::Base::LocalTensor<U>& grad, float& maxGradNorm,
        float& globalGradNorm, float& epsilon, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* gradOutAddr = (__ubuf__ U*)gradOut.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regGradOut;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                CalcGradClip<U>(regGradOut, regGrad, pregUp, maxGradNorm, globalGradNorm, epsilon);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    gradOutAddr, regGradOut, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// ========== WeightDecayOp: grad_out = grad + weight_decay * var ==========
// Base class: ElemwiseTernaryOP (3 inputs: grad[tensor], var[tensor], weightDecay[scalar])
template <typename T, typename U = float>
struct WeightDecayOp : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline WeightDecayOp(
        Ops::Base::LocalTensor<U>& gradOut, Ops::Base::LocalTensor<U>& grad, Ops::Base::LocalTensor<U>& var,
        float& weightDecay, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* gradOutAddr = (__ubuf__ U*)gradOut.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regGradOut;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);

                CalcWeightDecay<U>(regGradOut, regGrad, regVar, pregUp, weightDecay);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    gradOutAddr, regGradOut, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// ========== GradClipAndWeightDecayOp: combined ==========
// Base class: ElemwiseSenaryOP (6 inputs: grad[tensor], var[tensor], maxGradNorm[scalar],
//               globalGradNorm[scalar], epsilon[scalar], weightDecay[scalar])
template <typename T, typename U = float>
struct GradClipAndWeightDecayOp : public Ops::Base::Vec::Elemwise6OP<U, U, U, float, float, float, float> {
    __aicore__ inline GradClipAndWeightDecayOp(
        Ops::Base::LocalTensor<U>& gradOut, Ops::Base::LocalTensor<U>& grad, Ops::Base::LocalTensor<U>& var,
        float& maxGradNorm, float& globalGradNorm, float& epsilon, float& weightDecay, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* gradOutAddr = (__ubuf__ U*)gradOut.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regGradOut;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);

                CalcGradClipAndWeightDecay<U>(regGradOut, regGrad, regVar, pregUp,
                    maxGradNorm, globalGradNorm, epsilon, weightDecay);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    gradOutAddr, regGradOut, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

} // namespace Vec
} // namespace AscendC

const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;

// ===========================================================================
// Input placeholder index mapping:
//   In0: var, In1: m, In2: v, In3: beta1, In4: beta2,
//   In5: lr, In6: epsilon, In7: grad,
//   In8: max_grad_norm (optional), In9: global_grad_norm (optional),
//   In10: weight_decay (optional), In11: step_size (optional)
// Output placeholder index mapping:
//   Out0: var_out, Out1: m_out, Out2: v_out
// ===========================================================================

// ===========================================================================
// DAG Variant 1: Base (no grad clip, no weight decay, no mbart_adam)
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusion {
    // copy in
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    // cast to float32
    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // calc m_t: CalcMt(mT, m, grad, beta1) -- 3 inputs
    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpCopyInGrad,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // calc v_t: CalcVt(vT, v, grad, beta2) -- 3 inputs
    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpCopyInGrad,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // calc var_t: CalcVarT(varT, var, mT, vT, lr, epsilon, pad) -- 6 inputs
    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // cast back to original type
    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    // copy out
    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

// ===========================================================================
// DAG Variant 2: Base + mbart_adam
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusionMbart {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpCopyInGrad,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpCopyInGrad,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // mbart_adam: use step_size (In11) instead of lr
    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In11<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

// ===========================================================================
// DAG Variant 3: Base + weight_decay
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusionWd {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // weight decay: WeightDecayOp(gradOut, grad, var, weightDecay) -- 3 inputs
    using OpGradWd = Ops::Base::Bind<
        AscendC::Vec::WeightDecayOp<T, U>, OpCopyInGrad, OpCopyInVar,
        Ops::Base::Placeholder::In10<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpGradWd,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpGradWd,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

// ===========================================================================
// DAG Variant 4: Base + weight_decay + mbart_adam
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusionWdMbart {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    using OpGradWd = Ops::Base::Bind<
        AscendC::Vec::WeightDecayOp<T, U>, OpCopyInGrad, OpCopyInVar,
        Ops::Base::Placeholder::In10<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpGradWd,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpGradWd,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // mbart_adam: use step_size
    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In11<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

// ===========================================================================
// DAG Variant 5: Base + grad_clip
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusionClip {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // grad clip: GradClipOp(gradOut, grad, maxGradNorm, globalGradNorm, epsilon) -- 4 inputs
    using OpGradClipped = Ops::Base::Bind<
        AscendC::Vec::GradClipOp<T, U>, OpCopyInGrad,
        Ops::Base::Placeholder::In8<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In9<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpGradClipped,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpGradClipped,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

// ===========================================================================
// DAG Variant 6: Base + grad_clip + mbart_adam
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusionClipMbart {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    using OpGradClipped = Ops::Base::Bind<
        AscendC::Vec::GradClipOp<T, U>, OpCopyInGrad,
        Ops::Base::Placeholder::In8<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In9<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpGradClipped,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpGradClipped,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In11<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

// ===========================================================================
// DAG Variant 7: Base + grad_clip + weight_decay
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusionClipWd {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // grad clip + weight decay: GradClipAndWeightDecayOp(gradOut, grad, var, maxGN, globalGN, eps, wd) -- 6 inputs
    using OpGradClipWd = Ops::Base::Bind<
        AscendC::Vec::GradClipAndWeightDecayOp<T, U>, OpCopyInGrad, OpCopyInVar,
        Ops::Base::Placeholder::In8<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In9<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In10<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpGradClipWd,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpGradClipWd,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

// ===========================================================================
// DAG Variant 8: Base + grad_clip + weight_decay + mbart_adam
// ===========================================================================
template <typename T, typename U = float>
struct ApplyAdamV2DagFusionClipWdMbart {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    using OpGradClipWd = Ops::Base::Bind<
        AscendC::Vec::GradClipAndWeightDecayOp<T, U>, OpCopyInGrad, OpCopyInVar,
        Ops::Base::Placeholder::In8<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In9<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In10<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpGradClipWd,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpGradClipWd,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In11<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

#endif // CANN_CUSTOM_OPS_APPLY_ADAM_V2_DAG_H
