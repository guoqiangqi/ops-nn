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

template <typename U = float>
__aicore__ inline void CalcMtV2(
    MicroAPI::RegTensor<U>& regMt, MicroAPI::RegTensor<U>& regM, MicroAPI::RegTensor<U>& regGrad,
    MicroAPI::MaskReg& pregUp, U beta1Up, U neBeta1Up)
{
    MicroAPI::RegTensor<U> regBeta1;
    MicroAPI::RegTensor<U> regNeBeta1;
    MicroAPI::RegTensor<U> regMulM;
    MicroAPI::RegTensor<U> regMulGrad;

    MicroAPI::Duplicate(regBeta1, beta1Up, pregUp);
    MicroAPI::Mul(regMulM, regBeta1, regM, pregUp);
    MicroAPI::Duplicate(regNeBeta1, neBeta1Up, pregUp);
    MicroAPI::Mul(regMulGrad, regNeBeta1, regGrad, pregUp);
    MicroAPI::Add(regMt, regMulM, regMulGrad, pregUp);
}

template <typename U = float>
__aicore__ inline void CalcVtV2(
    MicroAPI::RegTensor<U>& regVt, MicroAPI::RegTensor<U>& regV, MicroAPI::RegTensor<U>& regGrad,
    MicroAPI::MaskReg& pregUp, U beta2Up, U neBeta2Up)
{
    MicroAPI::RegTensor<U> regBeta2;
    MicroAPI::RegTensor<U> regNeBeta2;
    MicroAPI::RegTensor<U> regGradSquare;
    MicroAPI::RegTensor<U> regMulV;
    MicroAPI::RegTensor<U> regMulGradSq;

    MicroAPI::Duplicate(regBeta2, beta2Up, pregUp);
    MicroAPI::Mul(regMulV, regBeta2, regV, pregUp);
    MicroAPI::Mul(regGradSquare, regGrad, regGrad, pregUp);
    MicroAPI::Duplicate(regNeBeta2, neBeta2Up, pregUp);
    MicroAPI::Mul(regMulGradSq, regNeBeta2, regGradSquare, pregUp);
    MicroAPI::Add(regVt, regMulV, regMulGradSq, pregUp);
}

template <typename U = float>
__aicore__ inline void CalcUpdateV2(
    MicroAPI::RegTensor<U>& regUpdate, MicroAPI::RegTensor<U>& regMt, MicroAPI::RegTensor<U>& regVt,
    MicroAPI::MaskReg& pregUp, U epsilonUp)
{
    MicroAPI::RegTensor<U> regSqrtVt;
    MicroAPI::RegTensor<U> regAddEpsilon;
    MicroAPI::RegTensor<U> regEpsilon;

    MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
    MicroAPI::Duplicate(regEpsilon, epsilonUp, pregUp);
    MicroAPI::Add(regAddEpsilon, regSqrtVt, regEpsilon, pregUp);
    MicroAPI::Div(regUpdate, regMt, regAddEpsilon, pregUp);
}

template <typename U = float>
__aicore__ inline void CalcVarTV2(
    MicroAPI::RegTensor<U>& regVarT, MicroAPI::RegTensor<U>& regVar, MicroAPI::RegTensor<U>& regUpdate,
    MicroAPI::MaskReg& pregUp, U lrUp, U weightDecayUp)
{
    MicroAPI::RegTensor<U> regLr;
    MicroAPI::RegTensor<U> regLrUpdate;
    MicroAPI::RegTensor<U> regWdVar;
    MicroAPI::RegTensor<U> regWd;
    MicroAPI::RegTensor<U> regTotalUpdate;

    MicroAPI::Duplicate(regLr, lrUp, pregUp);
    MicroAPI::Mul(regLrUpdate, regLr, regUpdate, pregUp);
    MicroAPI::Duplicate(regWd, weightDecayUp, pregUp);
    MicroAPI::Mul(regWdVar, regWd, regVar, pregUp);
    MicroAPI::Add(regTotalUpdate, regLrUpdate, regWdVar, pregUp);
    MicroAPI::Sub(regVarT, regVar, regTotalUpdate, pregUp);
}

template <typename U = float>
__aicore__ inline void CalcVarTV2Mbart(
    MicroAPI::RegTensor<U>& regVarT, MicroAPI::RegTensor<U>& regVar, MicroAPI::RegTensor<U>& regUpdate,
    MicroAPI::MaskReg& pregUp, U stepSizeUp, U weightDecayUp, U lrUp)
{
    MicroAPI::RegTensor<U> regStepSize;
    MicroAPI::RegTensor<U> regStUpdate;
    MicroAPI::RegTensor<U> regWd;
    MicroAPI::RegTensor<U> regLr;
    MicroAPI::RegTensor<U> regWdLrVar;
    MicroAPI::RegTensor<U> regWdVar;
    MicroAPI::RegTensor<U> regTotalUpdate;

    MicroAPI::Duplicate(regStepSize, stepSizeUp, pregUp);
    MicroAPI::Mul(regStUpdate, regStepSize, regUpdate, pregUp);
    MicroAPI::Duplicate(regWd, weightDecayUp, pregUp);
    MicroAPI::Duplicate(regLr, lrUp, pregUp);
    MicroAPI::Mul(regWdVar, regWd, regVar, pregUp);
    MicroAPI::Mul(regWdLrVar, regLr, regWdVar, pregUp);
    MicroAPI::Add(regTotalUpdate, regStUpdate, regWdLrVar, pregUp);
    MicroAPI::Sub(regVarT, regVar, regTotalUpdate, pregUp);
}

#endif

template <typename T, typename U = float>
struct CalcMtV2Op : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float, float> {
    __aicore__ inline CalcMtV2Op(
        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& m, Ops::Base::LocalTensor<U>& grad,
        float& beta1, float& neBeta1, int32_t count)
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
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regMt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regM, mAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                CalcMtV2<U>(regMt, regM, regGrad, pregUp, beta1, neBeta1);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    mTAddr, regMt, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVtV2Op : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float, float> {
    __aicore__ inline CalcVtV2Op(
        Ops::Base::LocalTensor<U>& vT, Ops::Base::LocalTensor<U>& v, Ops::Base::LocalTensor<U>& grad,
        float& beta2, float& neBeta2, int32_t count)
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
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regVt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regV, vAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                CalcVtV2<U>(regVt, regV, regGrad, pregUp, beta2, neBeta2);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    vTAddr, regVt, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVarTV2Op : public Ops::Base::Vec::Elemwise5OP<U, U, U, U, float, float, float> {
    __aicore__ inline CalcVarTV2Op(
        Ops::Base::LocalTensor<U>& varT, Ops::Base::LocalTensor<U>& var,
        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& vT,
        float& lr, float& epsilon, float& weightDecay, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();
        __ubuf__ U* varTAddr = (__ubuf__ U*)varT.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regMt;
            MicroAPI::RegTensor<U> regVt;
            MicroAPI::RegTensor<U> regVarT;
            MicroAPI::RegTensor<U> regUpdate;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, (int32_t)oneRepeat);

                CalcUpdateV2<U>(regUpdate, regMt, regVt, pregUp, epsilon);
                CalcVarTV2<U>(regVarT, regVar, regUpdate, pregUp, lr, weightDecay);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    varTAddr, regVarT, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVarTV2MbartOp : public Ops::Base::Vec::Elemwise5OP<U, U, U, U, float, float, float, float> {
    __aicore__ inline CalcVarTV2MbartOp(
        Ops::Base::LocalTensor<U>& varT, Ops::Base::LocalTensor<U>& var,
        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& vT,
        float& stepSize, float& epsilon, float& weightDecay, float& lr, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();
        __ubuf__ U* varTAddr = (__ubuf__ U*)varT.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regMt;
            MicroAPI::RegTensor<U> regVt;
            MicroAPI::RegTensor<U> regVarT;
            MicroAPI::RegTensor<U> regUpdate;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, (int32_t)oneRepeat);

                CalcUpdateV2<U>(regUpdate, regMt, regVt, pregUp, epsilon);
                CalcVarTV2Mbart<U>(regVarT, regVar, regUpdate, pregUp, stepSize, weightDecay, lr);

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
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // m_t = m * beta1 + grad * (1 - beta1)
    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMtV2Op<T, U>, OpCopyInM, OpCopyInGrad,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::Compute<float>>;

    // v_t = v * beta2 + grad^2 * (1 - beta2)
    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVtV2Op<T, U>, OpCopyInV, OpCopyInGrad,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::Compute<float>>;

    // var_t = var - lr * (m_t / (sqrt(v_t) + epsilon) + weight_decay * var)
    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarTV2Op<T, U>, OpCopyInVar, OpMt, OpVt,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In10<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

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

template <typename T, typename U = float>
struct ApplyAdamV2DagFusionMbart {
    using OpCopyInVarOriMb = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOriMb = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOriMb = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOriMb = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVarMb = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOriMb>;
    using OpCopyInMMb = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOriMb>;
    using OpCopyInVMb = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOriMb>;
    using OpCopyInGradMb = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOriMb>;

    using OpMtMb = Ops::Base::Bind<
        AscendC::Vec::CalcMtV2Op<T, U>, OpCopyInMMb, OpCopyInGradMb,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::Compute<float>>;

    using OpVtMb = Ops::Base::Bind<
        AscendC::Vec::CalcVtV2Op<T, U>, OpCopyInVMb, OpCopyInGradMb,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::Compute<float>>;

    // var_t = var - (step_size * update + weight_decay * lr * var)
    using OpVarTMb = Ops::Base::Bind<
        AscendC::Vec::CalcVarTV2MbartOp<T, U>, OpCopyInVarMb, OpMtMb, OpVtMb,
        Ops::Base::Placeholder::In11<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In10<float, Ops::Base::Placeholder::ScalarAttr<true>>,
        Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarTCastMb = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarTMb>;
    using OpMtCastMb = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpMtMb>;
    using OpVtCastMb = Ops::Base::Bind<Ops::Base::Vec::Cast<T, U, CAST_MODE_RINT>, OpVtMb>;

    using OpCopyOutVarTMb =
        Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpVarTCastMb>;
    using OpCopyOutMtMb =
        Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out1<T>, OpMtCastMb>;
    using OpCopyOutVtMb =
        Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out2<T>, OpVtCastMb>;

    using OutputsMb = Ops::Base::Elems<OpCopyOutVarTMb, OpCopyOutMtMb, OpCopyOutVtMb>;
    using MemCfgMb = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<OutputsMb, void, MemCfgMb>;
};

#endif // CANN_CUSTOM_OPS_APPLY_ADAM_V2_DAG_H
