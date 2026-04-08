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
__aicore__ inline void LoadOneTensorFp16(RegTensor<U>& dst, __ubuf__ half*& input, MicroAPI::MaskReg& pregUp,
                                          int32_t oneRepeat)
{
    RegTensor<half> regTmp;
    RegTensor<half> regCopyIn;
    MicroAPI::DataCopy<half, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regCopyIn, input, oneRepeat);
    MicroAPI::UnPack((RegTensor<int32_t>&)regTmp, (RegTensor<int16_t>&)regCopyIn);
    MicroAPI::Cast<U, half, MicroAPI::CastTrait{MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                               MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN}>(dst, regTmp, pregUp);
}

template <typename U = float>
__aicore__ inline void StoreOneTensorFp16(__ubuf__ half*& output, RegTensor<U>& src, MicroAPI::MaskReg& pregUp,
                                           int32_t oneRepeat)
{
    RegTensor<U> regTmp;
    RegTensor<half> regCopyOut;
    MicroAPI::MaskReg pregT;
    MicroAPI::Cast<half, U, MicroAPI::CastTrait{MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT}>(regTmp, src, pregUp);
    MicroAPI::Pack((RegTensor<uint16_t>&)regCopyOut, (RegTensor<uint32_t>&)regTmp);
    MicroAPI::MaskPack(pregT, pregUp);
    MicroAPI::DataCopy<half, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output, regCopyOut, oneRepeat, pregT);
}
#endif

template <typename T, typename U = float>
struct CalcMtV2 : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcMtV2(Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& m,
                                Ops::Base::LocalTensor<U>& gPrime, float& beta1, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* mAddr = (__ubuf__ U*)m.GetPhyAddr();
        __ubuf__ U* gPrimeAddr = (__ubuf__ U*)gPrime.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::MaskReg pregUp;
            RegTensor<U> regM;
            RegTensor<U> regBeta1;
            RegTensor<U> regGPrime;
            RegTensor<U> regSubMG;
            RegTensor<U> regMulM;
            RegTensor<U> regMt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regM, mAddr, oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGPrime, gPrimeAddr, oneRepeat);

                MicroAPI::Duplicate(regBeta1, beta1, pregUp);
                MicroAPI::Adds(regBeta1, regBeta1, -1.0f, pregUp);
                MicroAPI::Sub(regSubMG, regM, regGPrime, pregUp);
                MicroAPI::Mul(regMulM, regBeta1, regSubMG, pregUp);
                MicroAPI::Add(regMt, regM, regMulM, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(mTAddr, regMt, oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVtV2 : public Ops::Base::Vec::ElemwiseTernaryOP<U, U, U, float> {
    __aicore__ inline CalcVtV2(Ops::Base::LocalTensor<U>& vT, Ops::Base::LocalTensor<U>& v,
                               Ops::Base::LocalTensor<U>& gPrime, float& beta2, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* vAddr = (__ubuf__ U*)v.GetPhyAddr();
        __ubuf__ U* gPrimeAddr = (__ubuf__ U*)gPrime.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::MaskReg pregUp;
            RegTensor<U> regV;
            RegTensor<U> regBeta2;
            RegTensor<U> regGPrime;
            RegTensor<U> regGradSquare;
            RegTensor<U> regSubVGrad;
            RegTensor<U> regMulV;
            RegTensor<U> regVt;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regV, vAddr, oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGPrime, gPrimeAddr, oneRepeat);

                MicroAPI::Duplicate(regBeta2, beta2, pregUp);
                MicroAPI::Adds(regBeta2, regBeta2, -1.0f, pregUp);
                MicroAPI::Mul(regGradSquare, regGPrime, regGPrime, pregUp);
                MicroAPI::Sub(regSubVGrad, regV, regGradSquare, pregUp);
                MicroAPI::Mul(regMulV, regBeta2, regSubVGrad, pregUp);
                MicroAPI::Add(regVt, regV, regMulV, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(vTAddr, regVt, oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVarTAdamV2 : public Ops::Base::Vec::Elemwise6OP<U, U, U, U, float, float, float> {
    __aicore__ inline CalcVarTAdamV2(Ops::Base::LocalTensor<U>& varT, Ops::Base::LocalTensor<U>& var,
                                      Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& vT,
                                      float& lr, float& epsilon, float& weightDecayTerm, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* varTAddr = (__ubuf__ U*)varT.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::MaskReg pregUp;
            RegTensor<U> regVar;
            RegTensor<U> regMt;
            RegTensor<U> regVt;
            RegTensor<U> regSqrtVt;
            RegTensor<U> regDenom;
            RegTensor<U> regUpdate;
            RegTensor<U> regWdVar;
            RegTensor<U> regUpdateWd;
            RegTensor<U> regLrUpdate;
            RegTensor<U> regVarT;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, oneRepeat);

                MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
                MicroAPI::Adds(regDenom, regSqrtVt, epsilon, pregUp);
                MicroAPI::Div(regUpdate, regMt, regDenom, pregUp);

                MicroAPI::Muls(regWdVar, regVar, weightDecayTerm, pregUp);
                MicroAPI::Add(regUpdateWd, regUpdate, regWdVar, pregUp);

                MicroAPI::Muls(regLrUpdate, regUpdateWd, lr, pregUp);
                MicroAPI::Sub(regVarT, regVar, regLrUpdate, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(varTAddr, regVarT, oneRepeat, pregUp);
            }
        }
#endif
    }
};

template <typename T, typename U = float>
struct CalcVarTMbartV2 : public Ops::Base::Vec::Elemwise6OP<U, U, U, U, float, float, float> {
    __aicore__ inline CalcVarTMbartV2(Ops::Base::LocalTensor<U>& varT, Ops::Base::LocalTensor<U>& var,
                                        Ops::Base::LocalTensor<U>& mT, Ops::Base::LocalTensor<U>& vT,
                                        float& stepSize, float& epsilon, float& weightDecayTerm, int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U* varAddr = (__ubuf__ U*)var.GetPhyAddr();
        __ubuf__ U* varTAddr = (__ubuf__ U*)varT.GetPhyAddr();
        __ubuf__ U* mTAddr = (__ubuf__ U*)mT.GetPhyAddr();
        __ubuf__ U* vTAddr = (__ubuf__ U*)vT.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::MaskReg pregUp;
            RegTensor<U> regVar;
            RegTensor<U> regMt;
            RegTensor<U> regVt;
            RegTensor<U> regSqrtVt;
            RegTensor<U> regDenom;
            RegTensor<U> regRatio;
            RegTensor<U> regUpdate;
            RegTensor<U> regWdVar;
            RegTensor<U> regUpdateWd;
            RegTensor<U> regVarT;

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVar, varAddr, oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regMt, mTAddr, oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regVt, vTAddr, oneRepeat);

                MicroAPI::Sqrt(regSqrtVt, regVt, pregUp);
                MicroAPI::Adds(regDenom, regSqrtVt, epsilon, pregUp);
                MicroAPI::Div(regRatio, regMt, regDenom, pregUp);
                MicroAPI::Muls(regUpdate, regRatio, stepSize, pregUp);

                MicroAPI::Muls(regWdVar, regVar, weightDecayTerm, pregUp);
                MicroAPI::Add(regUpdateWd, regUpdate, regWdVar, pregUp);

                MicroAPI::Sub(regVarT, regVar, regUpdateWd, pregUp);

                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(varTAddr, regVarT, oneRepeat, pregUp);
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
struct ApplyAdamV2DagAdam {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    using OpGradScaled = Ops::Base::Bind<Ops::Base::Vec::Muls<U>, OpCopyInGrad,
                                           Ops::Base::Placeholder::Var<U, 0>>;

    using OpMt = Ops::Base::Bind<AscendC::Vec::CalcMtV2<T, U>, OpCopyInM, OpGradScaled,
                                  Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<AscendC::Vec::CalcVtV2<T, U>, OpCopyInV, OpGradScaled,
                                  Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<AscendC::Vec::CalcVarTAdamV2<T, U>, OpCopyInVar, OpMt, OpVt,
                                    Ops::Base::Placeholder::In3<float, Ops::Base::Placeholder::ScalarAttr<true>>,
                                    Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
                                    Ops::Base::Placeholder::Var<U, 1>>;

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
struct ApplyAdamV2DagMbart {
    using OpCopyInVarOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyInMOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using OpCopyInVOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In2<T>>;
    using OpCopyInGradOri = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In7<T>>;

    using OpCopyInVar = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVarOri>;
    using OpCopyInM = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInMOri>;
    using OpCopyInV = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInVOri>;
    using OpCopyInGrad = Ops::Base::Bind<Ops::Base::Vec::Cast<U, T, CAST_MODE_NONE>, OpCopyInGradOri>;

    using OpMt = Ops::Base::Bind<AscendC::Vec::CalcMtV2<T, U>, OpCopyInM, OpCopyInGrad,
                                  Ops::Base::Placeholder::In4<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVt = Ops::Base::Bind<AscendC::Vec::CalcVtV2<T, U>, OpCopyInV, OpCopyInGrad,
                                  Ops::Base::Placeholder::In5<float, Ops::Base::Placeholder::ScalarAttr<true>>>;

    using OpVarT = Ops::Base::Bind<AscendC::Vec::CalcVarTMbartV2<T, U>, OpCopyInVar, OpMt, OpVt,
                                    Ops::Base::Placeholder::In11<float, Ops::Base::Placeholder::ScalarAttr<true>>,
                                    Ops::Base::Placeholder::In6<float, Ops::Base::Placeholder::ScalarAttr<true>>,
                                    Ops::Base::Placeholder::Var<U, 1>>;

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
