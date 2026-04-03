/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef APPLY_ADAM_V2_DAG_H
#define APPLY_ADAM_V2_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#endif

namespace ApplyAdamV2Op {
using namespace Ops::Base;

template <typename U, typename T = float>
struct CalcMt : public Vec::ElemwiseQuinaryOP<U, U, U, float, float, float> {
#ifdef __CCE_AICORE__
    __aicore__ inline CalcMt(
        LocalTensor<U>& mT, LocalTensor<U>& m, LocalTensor<U>& grad,
        float& beta1, float& maxGradNorm, float& globalGradNorm, int32_t count)
    {
        constexpr uint32_t VECTOR_LENGTH = Ops::Base::GetVRegSize();
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(T);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<T> regM, regGrad, regBeta1, regGradScaled, regDiff, regScaledDiff, regMt;
            MicroAPI::RegTensor<T> regGnormRecip;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<T>(totalLen);

                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regM, (__ubuf__ T*)m.GetPhyAddr(), (int32_t)oneRepeat);
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, (__ubuf__ T*)grad.GetPhyAddr(), (int32_t)oneRepeat);

                float gnormRecip = 1.0f;
                if (maxGradNorm > 0.0f && globalGradNorm > 1.0f) {
                    gnormRecip = 1.0f / globalGradNorm;
                }
                MicroAPI::Duplicate(regGnormRecip, gnormRecip, pregUp);
                MicroAPI::Mul(regGradScaled, regGnormRecip, regGrad, pregUp);

                MicroAPI::Duplicate(regBeta1, beta1, pregUp);
                MicroAPI::Adds(regBeta1, regBeta1, -1.0f, pregUp);
                MicroAPI::Sub(regDiff, regM, regGradScaled, pregUp);
                MicroAPI::Mul(regScaledDiff, regBeta1, regDiff, pregUp);
                MicroAPI::Add(regMt, regM, regScaledDiff, pregUp);

                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    (__ubuf__ T*)mT.GetPhyAddr(), regMt, (int32_t)oneRepeat, pregUp);
            }
        }
    }
#endif
};

template <typename U, typename T = float>
struct CalcVt : public Vec::ElemwiseQuinaryOP<U, U, U, float, float, float> {
#ifdef __CCE_AICORE__
    __aicore__ inline CalcVt(
        LocalTensor<U>& vT, LocalTensor<U>& v, LocalTensor<U>& grad,
        float& beta2, float& maxGradNorm, float& globalGradNorm, int32_t count)
    {
        constexpr uint32_t VECTOR_LENGTH = Ops::Base::GetVRegSize();
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(T);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<T> regV, regGrad, regBeta2, regGradSq, regSubVGradSq, regMulV, regVt;
            MicroAPI::RegTensor<T> regGnormRecip;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<T>(totalLen);

                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regV, (__ubuf__ T*)v.GetPhyAddr(), (int32_t)oneRepeat);
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, (__ubuf__ T*)grad.GetPhyAddr(), (int32_t)oneRepeat);

                MicroAPI::Duplicate(regBeta2, beta2, pregUp);
                MicroAPI::Adds(regBeta2, regBeta2, -1.0f, pregUp);

                float gnormRecip = 1.0f;
                if (maxGradNorm > 0.0f && globalGradNorm > 1.0f) {
                    gnormRecip = 1.0f / globalGradNorm;
                }
                MicroAPI::Duplicate(regGnormRecip, gnormRecip, pregUp);
                MicroAPI::Mul(regGradSq, regGnormRecip, regGrad, pregUp);
                MicroAPI::Mul(regGradSq, regGradSq, regGradSq, pregUp);
                MicroAPI::Sub(regSubVGradSq, regV, regGradSq, pregUp);
                MicroAPI::Mul(regMulV, regBeta2, regSubVGradSq, pregUp);
                MicroAPI::Add(regVt, regV, regMulV, pregUp);

                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    (__ubuf__ T*)vT.GetPhyAddr(), regVt, (int32_t)oneRepeat, pregUp);
            }
        }
    }
#endif
};

template <typename U, typename T = float>
struct CalcVarT : public Vec::ElemwiseSenaryOP<U, U, U, U, float, float, float> {
#ifdef __CCE_AICORE__
    __aicore__ inline CalcVarT(
        LocalTensor<U>& varT, LocalTensor<U>& var, LocalTensor<U>& mT, LocalTensor<U>& vT,
        float& lr, float& epsilon, float& weightDecay, int32_t count)
    {
        constexpr uint32_t VECTOR_LENGTH = Ops::Base::GetVRegSize();
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(T);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<T> regVar, regMt, regVt, regSqrtVt, regAddSqrtV;
            MicroAPI::RegTensor<T> regDivRes, regWdVar, regUpdate, regLrMul, regVarT;
            MicroAPI::RegTensor<T> regEpsilon, regLr, regWd;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<T>(totalLen);

                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, (__ubuf__ T*)var.GetPhyAddr(), (int32_t)oneRepeat);
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, (__ubuf__ T*)mT.GetPhyAddr(), (int32_t)oneRepeat);
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, (__ubuf__ T*)vT.GetPhyAddr(), (int32_t)oneRepeat);

                MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
                MicroAPI::Duplicate(regEpsilon, epsilon, pregUp);
                MicroAPI::Adds(regAddSqrtV, regSqrtVt, regEpsilon, pregUp);
                MicroAPI::Div(regDivRes, regMt, regAddSqrtV, pregUp);

                MicroAPI::Duplicate(regWd, weightDecay, pregUp);
                MicroAPI::Mul(regWdVar, regWd, regVar, pregUp);
                MicroAPI::Add(regUpdate, regDivRes, regWdVar, pregUp);

                MicroAPI::Duplicate(regLr, lr, pregUp);
                MicroAPI::Mul(regLrMul, regLr, regUpdate, pregUp);
                MicroAPI::Sub(regVarT, regVar, regLrMul, pregUp);

                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    (__ubuf__ T*)varT.GetPhyAddr(), regVarT, (int32_t)oneRepeat, pregUp);
            }
        }
    }
#endif
};

template <typename U, typename T = float>
struct ApplyAdamV2Dag {
    using OpCopyInVar = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyInM = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;
    using OpCopyInV = Bind<Vec::CopyIn<U>, Placeholder::In2<U>>;
    using OpCopyInLr = Bind<Vec::Duplicate<U>, Placeholder::In3<U, Placeholder::ScalarAttr<true>>>;
    using OpCopyInBeta1 = Bind<Vec::Duplicate<U>, Placeholder::In4<U, Placeholder::ScalarAttr<true>>>;
    using OpCopyInBeta2 = Bind<Vec::Duplicate<U>, Placeholder::In5<U, Placeholder::ScalarAttr<true>>>;
    using OpCopyInEpsilon = Bind<Vec::Duplicate<U>, Placeholder::In6<U, Placeholder::ScalarAttr<true>>>;
    using OpCopyInGrad = Bind<Vec::CopyIn<U>, Placeholder::In7<U>>;
    using OpCopyInMaxGradNorm = Bind<Vec::Duplicate<U>, Placeholder::In8<U, Placeholder::ScalarAttr<true>>>;
    using OpCopyInGlobalGradNorm = Bind<Vec::Duplicate<U>, Placeholder::In9<U, Placeholder::ScalarAttr<true>>>;
    using OpCopyInWeightDecay = Bind<Vec::Duplicate<U>, Placeholder::In10<U, Placeholder::ScalarAttr<true>>>;

    using OpVarCast = Bind<Vec::Cast<T, U, 0>, OpCopyInVar>;
    using OpMCast = Bind<Vec::Cast<T, U, 0>, OpCopyInM>;
    using OpVCast = Bind<Vec::Cast<T, U, 0>, OpCopyInV>;
    using OpGradCast = Bind<Vec::Cast<T, U, 0>, OpCopyInGrad>;

    using OpMt = Bind<CalcMt<U, T>, OpMCast, OpGradCast,
        Placeholder::In4<T, Placeholder::ScalarAttr<true>>,
        Placeholder::In8<T, Placeholder::ScalarAttr<true>>,
        Placeholder::In9<T, Placeholder::ScalarAttr<true>>>;

    using OpVt = Bind<CalcVt<U, T>, OpVCast, OpGradCast,
        Placeholder::In5<T, Placeholder::ScalarAttr<true>>,
        Placeholder::In8<T, Placeholder::ScalarAttr<true>>,
        Placeholder::In9<T, Placeholder::ScalarAttr<true>>>;

    using OpVarT = Bind<CalcVarT<U, T>, OpVarCast, OpMt, OpVt,
        Placeholder::In3<T, Placeholder::ScalarAttr<true>>,
        Placeholder::In6<T, Placeholder::ScalarAttr<true>>,
        Placeholder::In10<T, Placeholder::ScalarAttr<true>>>;

    using OpVarTCast = Bind<Vec::Cast<U, T, 1>, OpVarT>;
    using OpMtCast = Bind<Vec::Cast<U, T, 1>, OpMt>;
    using OpVtCast = Bind<Vec::Cast<U, T, 1>, OpVt>;

    using OpCopyOutVar = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpVarTCast>;
    using OpCopyOutM = Bind<Vec::CopyOut<U>, Placeholder::Out1<U>, OpMtCast>;
    using OpCopyOutV = Bind<Vec::CopyOut<U>, Placeholder::Out2<U>, OpVtCast>;

    using Outputs = Elems<OpCopyOutVar, OpCopyOutM, OpCopyOutV>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace ApplyAdamV2Op

#endif // APPLY_ADAM_V2_DAG_H
