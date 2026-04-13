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

// Gradient clipping: grad * min(1, max_grad_norm / (global_grad_norm + epsilon))
template <typename U = float>
__aicore__ inline void GradClip(
    MicroAPI::RegTensor<U>& regGradClip, MicroAPI::RegTensor<U>& regGrad,
    MicroAPI::MaskReg& pregUp, U maxGradNorm, U globalGradNorm, U epsilon)
{
    MicroAPI::RegTensor<U> regDiv;
    MicroAPI::RegTensor<U> regAdd;
    MicroAPI::RegTensor<U> regMin;
    MicroAPI::RegTensor<U> regOne;

    MicroAPI::Duplicate(regOne, 1.0f, pregUp);
    MicroAPI::Adds(regAdd, globalGradNorm, epsilon, pregUp);
    MicroAPI::Div(regDiv, maxGradNorm, regAdd, pregUp);
    MicroAPI::Min(regMin, regOne, regDiv, pregUp);
    MicroAPI::Mul(regGradClip, regGrad, regMin, pregUp);
}

// Weight decay: grad + weight_decay * var
template <typename U = float>
__aicore__ inline void WeightDecay(
    MicroAPI::RegTensor<U>& regGradWd, MicroAPI::RegTensor<U>& regGrad,
    MicroAPI::RegTensor<U>& regVar, MicroAPI::MaskReg& pregUp, U weightDecay)
{
    MicroAPI::RegTensor<U> regMul;

    MicroAPI::Muls(regMul, regVar, weightDecay, pregUp);
    MicroAPI::Add(regGradWd, regGrad, regMul, pregUp);
}

#endif

// Gradient clipping Op
template <typename T, typename U = float>
struct GradClipOp : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, float, float> {
    __aicore__ inline GradClipOp(
        Ops::Base::LocalTensor<U>& gradClip, Ops::Base::LocalTensor<U>& grad,
        float& maxGradNorm, float& globalGradNorm, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* gradClipAddr = (__ubuf__ U*)gradClip.GetPhyAddr();
        constexpr float epsilon = 1e-6f;

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regGradClip;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                GradClip<U>(regGradClip, regGrad, pregUp, maxGradNorm, globalGradNorm, epsilon);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    gradClipAddr, regGradClip, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// Weight decay Op
template <typename T, typename U = float>
struct WeightDecayOp : public Ops::Base::Vec::ElemwiseBinaryOP<U, U, float> {
    __aicore__ inline WeightDecayOp(
        Ops::Base::LocalTensor<U>& gradWd, Ops::Base::LocalTensor<U>& grad,
        Ops::Base::LocalTensor<U>& var, float& weightDecay, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* gradWdAddr = (__ubuf__ U*)gradWd.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regGradWd;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);

                WeightDecay<U>(regGradWd, regGrad, regVar, pregUp, weightDecay);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    gradWdAddr, regGradWd, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

// Calc m_t: m_t = m + (1 - beta1) * (grad - m)
template <typename T, typename U = float>
struct CalcMtOp : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcMtOp(
        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& m,
        Ops::Base::LocalTensor<U>& grad, float& beta1, int32_t count)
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

// Calc v_t: v_t = v + (1 - beta2) * (grad^2 - v)
template <typename T, typename U = float>
struct CalcVtOp : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcVtOp(
        Ops::Base::LocalTensor<U>& vT, Ops::Base::LocalTensor<U>& v,
        Ops::Base::LocalTensor<U>& grad, float& beta2, int32_t count)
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

// Calc var_t: var_t = var - lr * m_t / (epsilon + sqrt(v_t))
template <typename T, typename U = float>
struct CalcVarTOp : public Ops::Base::Vec::Elemwise5OP<U, U, U, U, float, float> {
    __aicore__ inline CalcVarTOp(
        Ops::Base::LocalTensor<U>& varT, Ops::Base::LocalTensor<U>& var,
        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& vT,
        float& lr, float& epsilon, int32_t count)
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
            MicroAPI::RegTensor<U> regSqrtVt;
            MicroAPI::RegTensor<U> regAddSqrtV;
            MicroAPI::RegTensor<U> regMulLrMt;
            MicroAPI::RegTensor<U> regDivRes;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, (int32_t)oneRepeat);

                MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
                MicroAPI::Adds(regAddSqrtV, regSqrtVt, epsilon, pregUp);
                MicroAPI::Muls(regMulLrMt, regMt, lr, pregUp);
                MicroAPI::Div(regDivRes, regMulLrMt, regAddSqrtV, pregUp);
                MicroAPI::Sub(regVarT, regVar, regDivRes, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    varTAddr, regVarT, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

} // namespace Vec
} // namespace AscendC

const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;

template <typename T, typename U = float>
struct ApplyAdamV2DagFusion {
    // copy in
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    // cast
    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // gradient clipping (conditional)
    using OpGradClip = Ops::Base::Bind<
        AscendC::Vec::GradClipOp<T, U>, OpCopyInGrad,
        Ops::Base::Placeholder::In8<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In9<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // weight decay (conditional)
    using OpWeightDecay = Ops::Base::Bind<
        AscendC::Vec::WeightDecayOp<T, U>, OpGradClip, OpCopyInVar,
        Ops::Base::Placeholder::In10<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // calc m_t
    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMtOp<T, U>, OpCopyInM, OpWeightDecay,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // calc v_t
    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVtOp<T, U>, OpCopyInV, OpWeightDecay,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // calc var_t
    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarTOp<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    // cast back
    using OpVarTCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    // copy out
    using OpCopyOutVarT = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCast>;

    // sch
    using Outputs = Ops::Base::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

#endif // CANN_CUSTOM_OPS_APPLY_ADAM_V2_DAG_H
