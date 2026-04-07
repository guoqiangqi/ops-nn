/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
__aicore__ inline void CalcGradScaled(
    MicroAPI::RegTensor<U>& regGradScaled, MicroAPI::RegTensor<U>& regGrad, MicroAPI::MaskReg& pregUp,
    float gnormReciprocal)
{
    MicroAPI::RegTensor<U> regGnormRecip;
    MicroAPI::Duplicate(regGnormRecip, gnormReciprocal, pregUp);
    MicroAPI::Mul(regGradScaled, regGnormRecip, regGrad, pregUp);
}

#endif

template <typename T, typename U = float>
struct CalcGradScaledOp : public Ops::Base::Vec::ElemwiseBinaryOP<U, U, float> {
    __aicore__ inline CalcGradScaledOp(
        Ops::Base::LocalTensor<U>& gradScaled, Ops::Base::LocalTensor<U>& grad,
        float& gnormReciprocal, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* gradAddr = (__ubuf__ U*)grad.GetPhyAddr();
        __ubuf__ U* gradScaledAddr = (__ubuf__ U*)gradScaled.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regGradScaled;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                CalcGradScaled<U>(regGradScaled, regGrad, pregUp, gnormReciprocal);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    gradScaledAddr, regGradScaled, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcMt : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcMt(
        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& m, Ops::Base::LocalTensor<U>& gradScaled,
        float& beta1, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* mAddr = (__ubuf__ U*)m.GetPhyAddr();
        __ubuf__ U* gradScaledAddr = (__ubuf__ U*)gradScaled.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regM;
            MicroAPI::RegTensor<U> regBeta1;
            MicroAPI::RegTensor<U> regGradScaled;
            MicroAPI::RegTensor<U> regSubMGrad;
            MicroAPI::RegTensor<U> regMulM;
            MicroAPI::RegTensor<U> regMt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regM, mAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    regGradScaled, gradScaledAddr, (int32_t)oneRepeat);

                MicroAPI::Duplicate(regBeta1, beta1, pregUp);
                MicroAPI::Adds(regBeta1, regBeta1, -1.0f, pregUp);
                MicroAPI::Sub(regSubMGrad, regM, regGradScaled, pregUp);
                MicroAPI::Mul(regMulM, regBeta1, regSubMGrad, pregUp);
                MicroAPI::Add(regMt, regM, regMulM, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    mTAddr, regMt, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVt : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcVt(
        Ops::Base::LocalTensor<U>& vT, Ops::Base::LocalTensor<U>& v, Ops::Base::LocalTensor<U>& gradScaled,
        float& beta2, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* vAddr = (__ubuf__ U*)v.GetPhyAddr();
        __ubuf__ U* gradScaledAddr = (__ubuf__ U*)gradScaled.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regV;
            MicroAPI::RegTensor<U> regBeta2;
            MicroAPI::RegTensor<U> regGradScaled;
            MicroAPI::RegTensor<U> regGradSquare;
            MicroAPI::RegTensor<U> regSubVGrad;
            MicroAPI::RegTensor<U> regMulV;
            MicroAPI::RegTensor<U> regVt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regV, vAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    regGradScaled, gradScaledAddr, (int32_t)oneRepeat);

                MicroAPI::Duplicate(regBeta2, beta2, pregUp);
                MicroAPI::Adds(regBeta2, regBeta2, -1.0f, pregUp);
                MicroAPI::Mul(regGradSquare, regGradScaled, regGradScaled, pregUp);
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

template <typename T, typename U = float>
struct CalcVarT : public Ops::Base::Vec::Elemwise7OP<U, U, U, U, float, float, float, float> {
    __aicore__ inline CalcVarT(
        Ops::Base::LocalTensor<U>& varT, Ops::Base::LocalTensor<U>& var, Ops::Base::LocalTensor<U>& mT,
        Ops::Base::LocalTensor<U>& vT, float& lr, float& epsilon, float& weightDecay, int32_t count)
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
            MicroAPI::RegTensor<U> regEpsilon;
            MicroAPI::RegTensor<U> regWeightDecay;
            MicroAPI::RegTensor<U> regSqrtVt;
            MicroAPI::RegTensor<U> regAddSqrtV;
            MicroAPI::RegTensor<U> regDivRes;
            MicroAPI::RegTensor<U> regWdVar;
            MicroAPI::RegTensor<U> regUpdate;
            MicroAPI::RegTensor<U> regLr;
            MicroAPI::RegTensor<U> regLrMul;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, (int32_t)oneRepeat);

                MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
                MicroAPI::Duplicate(regEpsilon, epsilon, pregUp);
                MicroAPI::Adds(regAddSqrtV, regSqrtVt, regEpsilon, pregUp);
                MicroAPI::Div(regDivRes, regMt, regAddSqrtV, pregUp);

                MicroAPI::Duplicate(regWeightDecay, weightDecay, pregUp);
                MicroAPI::Mul(regWdVar, regWeightDecay, regVar, pregUp);
                MicroAPI::Add(regUpdate, regDivRes, regWdVar, pregUp);

                MicroAPI::Duplicate(regLr, lr, pregUp);
                MicroAPI::Mul(regLrMul, regLr, regUpdate, pregUp);
                MicroAPI::Sub(regVarT, regVar, regLrMul, pregUp);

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
    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpVarCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVar>;
    using OpMCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInM>;
    using OpVCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInV>;
    using OpGradCast = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGrad>;

    using OpGradScaled = Ops::Base::Bind<
        AscendC::Vec::CalcGradScaledOp<T, U>, OpGradCast,
        Ops::Base::Placeholder::Var<float, Ops::Base::Placeholder::ScalarAttr<true>, 0>>;

    using OpMt = Ops::Base::Bind<
        AscendC::Vec::CalcMt<T, U>, OpMCast, OpGradScaled,
        Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<
        AscendC::Vec::CalcVt<T, U>, OpVCast, OpGradScaled,
        Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<
        AscendC::Vec::CalcVarT<T, U>, OpVarCast, OpMt, OpVt,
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

#endif // CANN_CUSTOM_OPS_APPLY_ADAM_V2_DAG_H
