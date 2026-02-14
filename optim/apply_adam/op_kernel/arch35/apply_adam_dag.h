/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file apply_adam_dag.h
 * \brief apply_adam_dag head file
 */

#ifndef CANN_CUSTOM_OPS_apply_adam_DAG_H
#define CANN_CUSTOM_OPS_apply_adam_DAG_H
#include "op_kernel/atvoss/atp/dag.h"
#include "op_kernel/atvoss/atp/vec.h"
#include "op_kernel/atvoss/atp/placeholder.h"

#ifdef __CCE_AICORE__
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#endif

namespace AscendC {
namespace Vec {
#ifdef __CCE_AICORE__
using AscendC::MicroAPI::RegTensor;

constexpr static uint16_t VECTOR_LENGTH = platform::GetVRegSize();

template <typename U = float>
__aicore__ inline void CalcLr(MicroAPI::RegTensor<U> &regLrT, MicroAPI::MaskReg &pregUp,
                              U beta1PowerUp, U beta2PowerUp, U lrUp)
{
    MicroAPI::RegTensor<U> regBeta1Power;
    MicroAPI::RegTensor<U> regBeta2Power;
    MicroAPI::RegTensor<U> regNegBeta2Power;
    MicroAPI::RegTensor<U> regAddBeta2Power;
    MicroAPI::RegTensor<U> regSqrtBeta2Power;
    MicroAPI::RegTensor<U> regNegBeta1Power;
    MicroAPI::RegTensor<U> regAddBeta1Power;
    MicroAPI::RegTensor<U> regMulLrSqrt;

    MicroAPI::Duplicate(regBeta1Power, beta1PowerUp, pregUp);
    MicroAPI::Duplicate(regBeta2Power, beta2PowerUp, pregUp);
    MicroAPI::Muls(regNegBeta2Power, regBeta2Power, -1.0f, pregUp);
    MicroAPI::Adds(regAddBeta2Power, regNegBeta2Power, 1.0f, pregUp);
    MicroAPI::Sqrt(regSqrtBeta2Power, regAddBeta2Power, pregUp);
    MicroAPI::Muls(regNegBeta1Power, regBeta1Power, -1.0f, pregUp);
    MicroAPI::Adds(regAddBeta1Power, regNegBeta1Power, 1.0f, pregUp);
    MicroAPI::Muls(regMulLrSqrt, regSqrtBeta2Power, lrUp, pregUp);
    MicroAPI::Div(regLrT, regMulLrSqrt, regAddBeta1Power, pregUp);
}

template <typename U = float>
__aicore__ inline void CalcVarTWithLr(MicroAPI::RegTensor<U> &regVarT, MicroAPI::RegTensor<U> &regVar,
                                      MicroAPI::RegTensor<U> &regLrT, MicroAPI::RegTensor<U> &regMt,
                                      MicroAPI::RegTensor<U> &regVt, MicroAPI::MaskReg &pregUp, U epsilonUp) {
    MicroAPI::RegTensor<U> regMulLeft;
    MicroAPI::RegTensor<U> regSqrtVt;
    MicroAPI::RegTensor<U> regAddSqrtV;
    MicroAPI::RegTensor<U> regDivRes;

    MicroAPI::Mul(regMulLeft, regLrT, regMt, pregUp);
    MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
    MicroAPI::Adds(regAddSqrtV, regSqrtVt, epsilonUp, pregUp);
    MicroAPI::Div(regDivRes, regMulLeft, regAddSqrtV, pregUp);
    MicroAPI::Sub(regVarT, regVar, regDivRes, pregUp);
}

template <typename U = float>
__aicore__ inline void CalcMtLookAhead(MicroAPI::RegTensor<U> &regMtAhead, MicroAPI::RegTensor<U> &regMt,
                                       MicroAPI::RegTensor<U> &regGrad, MicroAPI::MaskReg &pregUp, U beta1Up) {
    MicroAPI::RegTensor<U> regBeta1;
    MicroAPI::RegTensor<U> regMulMtBeta1;
    MicroAPI::RegTensor<U> regNegBeta1;
    MicroAPI::RegTensor<U> regSub1Beta1;
    MicroAPI::RegTensor<U> regMulGrad;

    MicroAPI::Duplicate(regBeta1, beta1Up, pregUp);
    MicroAPI::Mul(regMulMtBeta1, regBeta1, regMt, pregUp);
    MicroAPI::Muls(regNegBeta1, regBeta1, -1.0f, pregUp);
    MicroAPI::Adds(regSub1Beta1, regNegBeta1, 1.0f, pregUp);
    MicroAPI::Mul(regMulGrad, regSub1Beta1, regGrad, pregUp);
    MicroAPI::Add(regMtAhead, regMulMtBeta1, regMulGrad, pregUp);
}

#endif

template <typename T, typename U = float>
struct CalcMt : public ElemwiseTernaryOP<U, U, U, T> {
    __aicore__ inline CalcMt(LocalTensor<U>& mT, LocalTensor<U>& m, LocalTensor<U>& grad, T &beta1, int32_t count) {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = ops::CeilDiv<uint32_t>(totalLen, oneRepeat);
        U beta1Up = 0.0f;
        if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<U, float>::value) {
            beta1Up = ToFloat(beta1);
        } else {
            beta1Up = beta1;
        }

        __ubuf__ U * mAddr = (__ubuf__ U *)m.GetPhyAddr();
        __ubuf__ U * gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
        __ubuf__ U * mTAddr = (__ubuf__ U *)mT.GetPhyAddr();

        __VEC_SCOPE__ {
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

                MicroAPI::Duplicate(regBeta1, beta1Up, pregUp);
                MicroAPI::Adds(regBeta1, regBeta1, -1.0f, pregUp);
                MicroAPI::Sub(regSubMGrad, regM, regGrad, pregUp);
                MicroAPI::Mul(regMulM, regBeta1, regSubMGrad, pregUp);
                MicroAPI::Add(regMt, regM, regMulM, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(mTAddr, regMt, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVt : public ElemwiseTernaryOP<U, U, U, T> {
    __aicore__ inline CalcVt(LocalTensor<U>& vT, LocalTensor<U>& v, LocalTensor<U>& grad, T &beta2, int32_t count) {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = ops::CeilDiv<uint32_t>(totalLen, oneRepeat);
        U beta2Up = 0.0f;
        if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<U, float>::value) {
            beta2Up = ToFloat(beta2);
        } else {
            beta2Up = beta2;
        }

        __ubuf__ U * vAddr = (__ubuf__ U *)v.GetPhyAddr();
        __ubuf__ U * gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
        __ubuf__ U * vTAddr = (__ubuf__ U *)vT.GetPhyAddr();

        __VEC_SCOPE__ {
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

                MicroAPI::Duplicate(regBeta2, beta2Up, pregUp);
                MicroAPI::Adds(regBeta2, regBeta2, -1.0f, pregUp);
                MicroAPI::Mul(regGradSquare, regGrad, regGrad, pregUp);
                MicroAPI::Sub(regSubVGrad, regV, regGradSquare, pregUp);
                MicroAPI::Mul(regMulV, regBeta2, regSubVGrad, pregUp);
                MicroAPI::Add(regVt, regV, regMulV, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(vTAddr, regVt, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVarT : public Elemwise7OP<U, U, U, U, T, T, T, T> {
    __aicore__ inline CalcVarT(LocalTensor<U>& varT, LocalTensor<U>& var, LocalTensor<U>& mT, LocalTensor<U>& vT,
                               T &beta1Power, T &beta2Power, T &lr, T &epsilon, int32_t count) {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = ops::CeilDiv<uint32_t>(totalLen, oneRepeat);

        U beta1PowerUp = 0.0f;
        U beta2PowerUp = 0.0f;
        U lrUp = 0.0f;
        U epsilonUp = 0.0f;

        if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<U, float>::value) {
            beta1PowerUp = ToFloat(beta1Power);
            beta2PowerUp = ToFloat(beta2Power);
            lrUp = ToFloat(lr);
            epsilonUp = ToFloat(epsilon);
        } else {
            beta1PowerUp = beta1Power;
            beta2PowerUp = beta2Power;
            lrUp = lr;
            epsilonUp = epsilon;
        }

        __ubuf__ U * varAddr = (__ubuf__ U *)var.GetPhyAddr();
        __ubuf__ U * varTAddr = (__ubuf__ U *)varT.GetPhyAddr();
        __ubuf__ U * mTAddr = (__ubuf__ U *)mT.GetPhyAddr();
        __ubuf__ U * vTAddr = (__ubuf__ U *)vT.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regMt;
            MicroAPI::RegTensor<U> regVt;
            MicroAPI::RegTensor<U> regVarT;
            MicroAPI::RegTensor<U> regEpsilon;
            MicroAPI::RegTensor<U> regLrT;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, (int32_t)oneRepeat);

                CalcLr<U>(regLrT, pregUp, beta1PowerUp, beta2PowerUp, lrUp);
                CalcVarTWithLr<U>(regVarT, regVar, regLrT, regMt, regVt, pregUp, epsilonUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(varTAddr, regVarT, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVarTNesterov : public Elemwise9OP<U, U, U, U, U, T, T, T, T, T> {
    __aicore__ inline CalcVarTNesterov(LocalTensor<U>& varT, LocalTensor<U>& var,
                                       LocalTensor<U>& mT, LocalTensor<U>& vT, LocalTensor<U>& grad,
                                       T &beta1Power, T &beta2Power, T &lr, T &beta1, T &epsilon, int32_t count) {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = ops::CeilDiv<uint32_t>(totalLen, oneRepeat);

        U beta1PowerUp = 0.0f;
        U beta2PowerUp = 0.0f;
        U lrUp = 0.0f;
        U epsilonUp = 0.0f;
        U beta1Up = 0.0f;

        if constexpr (IsSameType<T, bfloat16_t>::value && IsSameType<U, float>::value) {
            beta1PowerUp = ToFloat(beta1Power);
            beta2PowerUp = ToFloat(beta2Power);
            lrUp = ToFloat(lr);
            beta1Up = ToFloat(beta1);
            epsilonUp = ToFloat(epsilon);
        } else {
            beta1PowerUp = beta1Power;
            beta2PowerUp = beta2Power;
            lrUp = lr;
            beta1Up = beta1;
            epsilonUp = epsilon;
        }

        __ubuf__ U * varTAddr = (__ubuf__ U *)varT.GetPhyAddr();
        __ubuf__ U * varAddr = (__ubuf__ U *)var.GetPhyAddr();
        __ubuf__ U * mTAddr = (__ubuf__ U *)mT.GetPhyAddr();
        __ubuf__ U * vTAddr = (__ubuf__ U *)vT.GetPhyAddr();
        __ubuf__ U * gradAddr = (__ubuf__ U *)grad.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regVar;
            MicroAPI::RegTensor<U> regMt;
            MicroAPI::RegTensor<U> regVt;
            MicroAPI::RegTensor<U> regGrad;
            MicroAPI::RegTensor<U> regVarT;
            MicroAPI::RegTensor<U> regLrT;
            MicroAPI::RegTensor<U> regMtAhead;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);

                CalcLr<U>(regLrT, pregUp, beta1PowerUp, beta2PowerUp, lrUp);
                CalcMtLookAhead<U>(regMtAhead, regMt, regGrad, pregUp, beta1Up);
                CalcVarTWithLr<U>(regVarT, regVar, regLrT, regMtAhead, regVt, pregUp, epsilonUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(varTAddr, regVarT, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

}
}


const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;

template <typename T, typename U = float>
struct ApplyAdamDagFusion {
    // copy in
    using OpCopyInVarOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In0<T>>;
    using OpCopyInMOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In1<T>>;
    using OpCopyInVOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In2<T>>;
    using OpCopyInGradOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In9<T>>;

    // cast
    using OpCopyInVar = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // calc m_t
    using OpMt = AscendC::Bind<AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpCopyInGrad, AscendC::Placeholder::In6<T, AscendC::Placeholder::ScalarAttr<true>>>;

    // calc v_t
    using OpVt = AscendC::Bind<AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpCopyInGrad, AscendC::Placeholder::In7<T, AscendC::Placeholder::ScalarAttr<true>>>;

    // calc var_t
    using OpVarT = AscendC::Bind<AscendC::Vec::CalcVarT<T, U>, OpCopyInVar, OpMt, OpVt,\
                        AscendC::Placeholder::In3<T, AscendC::Placeholder::ScalarAttr<true>>,\
                        AscendC::Placeholder::In4<T, AscendC::Placeholder::ScalarAttr<true>>,\
                        AscendC::Placeholder::In5<T, AscendC::Placeholder::ScalarAttr<true>>,\
                        AscendC::Placeholder::In8<T, AscendC::Placeholder::ScalarAttr<true>>>;

    // cast back
    using OpVarTCast = AscendC::Bind<AscendC::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = AscendC::Bind<AscendC::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = AscendC::Bind<AscendC::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    // copy out
    using OpCopyOutVarT = AscendC::Bind<AscendC::Vec::CopyOut<T>, AscendC::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = AscendC::Bind<AscendC::Vec::CopyOut<T>, AscendC::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = AscendC::Bind<AscendC::Vec::CopyOut<T>, AscendC::Placeholder::Out2<T>, OpVtCast>;

    // sch
    using Outputs = AscendC::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = AscendC::MemOptCfg<AscendC::MemLevel::LEVEL_2>;
    using OpDag = AscendC::DAGSch<Outputs, void, MemCfg>;
};

template <typename T, typename U = float>
struct ApplyAdamDagFusionNesterov {
    // copy in
    using OpCopyInVarOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In0<T>>;
    using OpCopyInMOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In1<T>>;
    using OpCopyInVOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In2<T>>;
    using OpCopyInGradOri = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In9<T>>;

    // cast
    using OpCopyInVar = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = AscendC::Bind<AscendC::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    // calc m_t
    using OpMt = AscendC::Bind<AscendC::Vec::CalcMt<T, U>, OpCopyInM, OpCopyInGrad, AscendC::Placeholder::In6<T, AscendC::Placeholder::ScalarAttr<true>>>;

    // calc v_t
    using OpVt = AscendC::Bind<AscendC::Vec::CalcVt<T, U>, OpCopyInV, OpCopyInGrad, AscendC::Placeholder::In7<T, AscendC::Placeholder::ScalarAttr<true>>>;

    // calc var_t
    using OpVarT = AscendC::Bind<AscendC::Vec::CalcVarTNesterov<T, U>, OpCopyInVar, OpMt, OpVt, OpCopyInGrad,\
                        AscendC::Placeholder::In3<T, AscendC::Placeholder::ScalarAttr<true>>,\
                        AscendC::Placeholder::In4<T, AscendC::Placeholder::ScalarAttr<true>>,\
                        AscendC::Placeholder::In5<T, AscendC::Placeholder::ScalarAttr<true>>,\
                        AscendC::Placeholder::In6<T, AscendC::Placeholder::ScalarAttr<true>>,\
                        AscendC::Placeholder::In8<T, AscendC::Placeholder::ScalarAttr<true>>>;

    // cast back
    using OpVarTCast = AscendC::Bind<AscendC::Vec::Cast<T, U, CAST_MODE_RINT>, OpVarT>;
    using OpMtCast = AscendC::Bind<AscendC::Vec::Cast<T, U, CAST_MODE_RINT>, OpMt>;
    using OpVtCast = AscendC::Bind<AscendC::Vec::Cast<T, U, CAST_MODE_RINT>, OpVt>;

    // copy out
    using OpCopyOutVarT = AscendC::Bind<AscendC::Vec::CopyOut<T>, AscendC::Placeholder::Out0<T>, OpVarTCast>;
    using OpCopyOutMt = AscendC::Bind<AscendC::Vec::CopyOut<T>, AscendC::Placeholder::Out1<T>, OpMtCast>;
    using OpCopyOutVt = AscendC::Bind<AscendC::Vec::CopyOut<T>, AscendC::Placeholder::Out2<T>, OpVtCast>;

    // sch
    using Outputs = AscendC::Elems<OpCopyOutVarT, OpCopyOutMt, OpCopyOutVt>;
    using MemCfg = AscendC::MemOptCfg<AscendC::MemLevel::LEVEL_2>;
    using OpDag = AscendC::DAGSch<Outputs, void, MemCfg>;
};

#endif  // CANN_CUSTOM_OPS_apply_adam_DAG_H