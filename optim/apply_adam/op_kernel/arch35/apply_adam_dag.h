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
 * \file apply_adam_dag.h
 * \brief
 */

#ifndef APPLY_ADAM_DAG_H
#define APPLY_ADAM_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#endif

namespace ApplyAdamCustomCalc {
    #ifdef __CCE_AICORE__
    using namespace Ops::Base;
    using namespace AscendC;

    constexpr static uint32_t VECTOR_LENGTH = AscendC::GetVecLen();
    constexpr static MicroAPI::CastTrait CAST_B16_TO_B32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                    MicroAPI::MaskMergeMode::ZEROING,
                                                    RoundMode::UNKNOWN};  // bf16/fp16 --> float
    constexpr static MicroAPI::CastTrait CAST_B32_TO_B16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                    MicroAPI::MaskMergeMode::ZEROING,
                                                    RoundMode::CAST_RINT};  // float --> bf16/fp16

    template <typename U, typename T>
    __aicore__ inline void LoadOneTensor(MicroAPI::RegTensor<T> &dst, __ubuf__ U *&input, MicroAPI::MaskReg &pregUp,
                                        uint32_t oneRepeat) {
        MicroAPI::RegTensor<U> regTmp;
        MicroAPI::RegTensor<U> regCopyIn;
        if constexpr (IsSameType<T, float>::value && !IsSameType<U, T>::value) {
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regCopyIn, input, oneRepeat);
            MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regTmp, (MicroAPI::RegTensor<int16_t> &)regCopyIn);
            MicroAPI::Cast<T, U, CAST_B16_TO_B32>(dst, regTmp, pregUp);
        } else {
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dst, input, oneRepeat);
        }
    }

    template <typename U, typename T>
    __aicore__ inline void StoreOneTensor(__ubuf__ U *&output, MicroAPI::RegTensor<T> &src, MicroAPI::MaskReg &pregUp,
                                        uint32_t oneRepeat) {
        MicroAPI::RegTensor<U> regTmp;
        MicroAPI::RegTensor<U> regCopyOut;
        MicroAPI::MaskReg pregT;

        if constexpr (IsSameType<T, float>::value && !IsSameType<U, T>::value) {
            MicroAPI::Cast<U, T, CAST_B32_TO_B16>(regTmp, src, pregUp);
            MicroAPI::Pack((MicroAPI::RegTensor<uint16_t> &)regCopyOut, (MicroAPI::RegTensor<uint32_t> &)regTmp);
            MicroAPI::MaskPack(pregT, pregUp);
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output, regCopyOut, oneRepeat, pregT);
        } else {
            MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output, src, oneRepeat, pregUp);
        }
    }

    template <typename U, typename T>
    __aicore__ inline void CalcMt(__ubuf__ U* mAddr, __ubuf__ U* gradAddr, __ubuf__ T* mResAddr, T beta1Up,
                                        uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
        MicroAPI::MaskReg pregUp;
        MicroAPI::RegTensor<T> regM;
        MicroAPI::RegTensor<T> regGrad;
        MicroAPI::RegTensor<T> regGradDiff;
        MicroAPI::RegTensor<T> regBeta1Comp;

        T beta1Comp = 1.0f - beta1Up;

        for (uint32_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
            // m = m + (1 - beta1) * (grad - m)
            pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);
            LoadOneTensor<U, T>(regM, mAddr, pregUp, sizePerRepeat);
            LoadOneTensor<U, T>(regGrad, gradAddr, pregUp, sizePerRepeat);

            MicroAPI::Sub(regGradDiff, regGrad, regM, pregUp);
            MicroAPI::Muls(regGradDiff, regGradDiff, beta1Comp, pregUp);
            MicroAPI::Add(regGrad, regM, regGradDiff, pregUp);

            StoreOneTensor<T, T>(mResAddr, regGrad, pregUp, sizePerRepeat);
        }
    }

    template <typename U, typename T>
    __aicore__ inline void CalcVt(__ubuf__ U* vAddr, __ubuf__ U* gradAddr, __ubuf__ T* vResAddr, T beta2Up,
                                        uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
        MicroAPI::MaskReg pregUp;
        MicroAPI::RegTensor<T> regV;
        MicroAPI::RegTensor<T> regGrad;
        MicroAPI::RegTensor<T> regGradSq;
        MicroAPI::RegTensor<T> regGradSqDiff;
        MicroAPI::RegTensor<T> regBeta2Comp;

        T beta2Comp = 1.0f - beta2Up;

        for (uint32_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
            // v = v + (1 - beta2) * (grad * grad - v)
            pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);
            LoadOneTensor<U, T>(regV, vAddr, pregUp, sizePerRepeat);
            LoadOneTensor<U, T>(regGrad, gradAddr, pregUp, sizePerRepeat);

            MicroAPI::Mul(regGradSq, regGrad, regGrad, pregUp);
            MicroAPI::Sub(regGradSqDiff, regGradSq, regV, pregUp);
            MicroAPI::Muls(regGradSqDiff, regGradSqDiff, beta2Comp, pregUp);
            MicroAPI::Add(regGradSq, regV, regGradSqDiff, pregUp);

            StoreOneTensor<T, T>(vResAddr, regGradSq, pregUp, sizePerRepeat);
        }
    }

    template <typename U, typename T>
    __aicore__ inline void CalcVarT(__ubuf__ U* varAddr, __ubuf__ T* mNewAddr, __ubuf__ T* vNewAddr, __ubuf__ U* varResAddr,
                                   T lrUp, T epsilonUp, uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
        MicroAPI::MaskReg pregUp;
        MicroAPI::RegTensor<T> regVar;
        MicroAPI::RegTensor<T> regMNew;
        MicroAPI::RegTensor<T> regVNew;
        MicroAPI::RegTensor<T> regVarRes;
        MicroAPI::RegTensor<T> regSqrtV;
        MicroAPI::RegTensor<T> regDivisor;
        MicroAPI::RegTensor<T> regUpdate;

        for (uint32_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
            // var = var - lr * m / (epsilon + sqrt(v))
            pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);

            LoadOneTensor<U, T>(regVar, varAddr, pregUp, sizePerRepeat);
            LoadOneTensor<T, T>(regMNew, mNewAddr, pregUp, sizePerRepeat);
            LoadOneTensor<T, T>(regVNew, vNewAddr, pregUp, sizePerRepeat);

            MicroAPI::Sqrt(regSqrtV, regVNew, pregUp);
            MicroAPI::Adds(regDivisor, regSqrtV, epsilonUp, pregUp);
            MicroAPI::Div(regUpdate, regMNew, regDivisor, pregUp);
            MicroAPI::Muls(regUpdate, regUpdate, lrUp, pregUp);
            MicroAPI::Sub(regVarRes, regVar, regUpdate, pregUp);

            StoreOneTensor<U, T>(varResAddr, regVarRes, pregUp, sizePerRepeat);
        }
    }

    template <typename U, typename T>
    __aicore__ inline void CalcVarTNesterov(__ubuf__ U* varAddr, __ubuf__ T* mNewAddr, __ubuf__ T* vNewAddr,
                                           __ubuf__ U* gradAddr, __ubuf__ U* varResAddr,
                                           T lrUp, T beta1Up, T epsilonUp,
                                           uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
        MicroAPI::MaskReg pregUp;
        MicroAPI::RegTensor<T> regVar;
        MicroAPI::RegTensor<T> regMNew;
        MicroAPI::RegTensor<T> regVNew;
        MicroAPI::RegTensor<T> regGrad;
        MicroAPI::RegTensor<T> regVarRes;
        MicroAPI::RegTensor<T> regSqrtV;
        MicroAPI::RegTensor<T> regDivisor;
        MicroAPI::RegTensor<T> regNesterovM;
        MicroAPI::RegTensor<T> regUpdate;

        T beta1Comp = 1.0f - beta1Up;

        for (uint32_t vfRepeat = 0; vfRepeat < repeatTimes; vfRepeat++) {
            // var = var - lr * (m * beta1 + (1 - beta1) * grad) / (epsilon + sqrt(v))
            pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);

            LoadOneTensor<U, T>(regVar, varAddr, pregUp, sizePerRepeat);
            LoadOneTensor<T, T>(regMNew, mNewAddr, pregUp, sizePerRepeat);
            LoadOneTensor<T, T>(regVNew, vNewAddr, pregUp, sizePerRepeat);
            LoadOneTensor<U, T>(regGrad, gradAddr, pregUp, sizePerRepeat);

            MicroAPI::Sqrt(regSqrtV, regVNew, pregUp);
            MicroAPI::Adds(regDivisor, regSqrtV, epsilonUp, pregUp);

            // Nesterov momentum: m * beta1 + (1 - beta1) * grad
            MicroAPI::Muls(regNesterovM, regMNew, beta1Up, pregUp);
            MicroAPI::Muls(regGrad, regGrad, beta1Comp, pregUp);
            MicroAPI::Add(regNesterovM, regNesterovM, regGrad, pregUp);

            MicroAPI::Div(regUpdate, regNesterovM, regDivisor, pregUp);
            MicroAPI::Muls(regUpdate, regUpdate, lrUp, pregUp);
            MicroAPI::Sub(regVarRes, regVar, regUpdate, pregUp);

            StoreOneTensor<U, T>(varResAddr, regVarRes, pregUp, sizePerRepeat);
        }
    }
    #endif

    template <typename U, typename T>
    struct CalcMtOp : public Ops::Base::Vec::ElemwiseTernaryOP<T, U, U, U> {
        __aicore__ inline CalcMtOp(Ops::Base::LocalTensor<T> &mRes, Ops::Base::LocalTensor<U> &m, Ops::Base::LocalTensor<U> &grad, U &beta1, int32_t count) {
        #ifdef __CCE_AICORE__
            uint32_t totalLen = count;
            uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
            uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);
            T beta1Up = 0.0f;
            if constexpr (IsSameType<U, bfloat16_t>::value && IsSameType<T, float>::value) {
                beta1Up = ToFloat(beta1);
            } else if constexpr (IsSameType<U, half>::value && IsSameType<T, float>::value) {
                beta1Up = static_cast<T>(beta1);
            } else {
                beta1Up = beta1;
            }

            __ubuf__ U *mAddr = (__ubuf__ U *)m.GetPhyAddr();
            __ubuf__ U *gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
            __ubuf__ T *mResAddr = (__ubuf__ T *)mRes.GetPhyAddr();

            VF_CALL<CalcMt<U, T>>(mAddr, gradAddr, mResAddr, beta1Up, repeatTimes, sizePerRepeat, totalLen);
        #endif
        }
    };

    template <typename U, typename T>
    struct CalcVtOp : public Ops::Base::Vec::ElemwiseTernaryOP<T, U, U, U> {
        __aicore__ inline CalcVtOp(Ops::Base::LocalTensor<T> &vRes, Ops::Base::LocalTensor<U> &v, Ops::Base::LocalTensor<U> &grad, U &beta2, int32_t count) {
        #ifdef __CCE_AICORE__
            uint32_t totalLen = count;
            uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
            uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);
            T beta2Up = 0.0f;
            if constexpr (IsSameType<U, bfloat16_t>::value && IsSameType<T, float>::value) {
                beta2Up = ToFloat(beta2);
            } else if constexpr (IsSameType<U, half>::value && IsSameType<T, float>::value) {
                beta2Up = static_cast<T>(beta2);
            } else {
                beta2Up = beta2;
            }

            __ubuf__ U *vAddr = (__ubuf__ U *)v.GetPhyAddr();
            __ubuf__ U *gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
            __ubuf__ T *vResAddr = (__ubuf__ T *)vRes.GetPhyAddr();

            VF_CALL<CalcVt<U, T>>(vAddr, gradAddr, vResAddr, beta2Up, repeatTimes, sizePerRepeat, totalLen);
        #endif
        }
    };

    template <typename U, typename T>
    struct CalcVarTOp : public Ops::Base::Vec::ElemwiseQuinaryOP<U, U, T, T, U, U> {
        __aicore__ inline CalcVarTOp(Ops::Base::LocalTensor<U> &varRes, Ops::Base::LocalTensor<U> &var,
                                     Ops::Base::LocalTensor<T> &mNew, Ops::Base::LocalTensor<T> &vNew,
                                     U &lr, U &epsilon, int32_t count) {
        #ifdef __CCE_AICORE__
            uint32_t totalLen = count;
            uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
            uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);
            T lrUp = 0.0f;
            T epsilonUp = 0.0f;
            if constexpr (IsSameType<U, bfloat16_t>::value && IsSameType<T, float>::value) {
                lrUp = ToFloat(lr);
                epsilonUp = ToFloat(epsilon);
            } else if constexpr (IsSameType<U, half>::value && IsSameType<T, float>::value) {
                lrUp = static_cast<T>(lr);
                epsilonUp = static_cast<T>(epsilon);
            } else {
                lrUp = lr;
                epsilonUp = epsilon;
            }

            __ubuf__ U *varAddr = (__ubuf__ U *)var.GetPhyAddr();
            __ubuf__ T *mNewAddr = (__ubuf__ T *)mNew.GetPhyAddr();
            __ubuf__ T *vNewAddr = (__ubuf__ T *)vNew.GetPhyAddr();
            __ubuf__ U *varResAddr = (__ubuf__ U *)varRes.GetPhyAddr();

            VF_CALL<CalcVarT<U, T>>(varAddr, mNewAddr, vNewAddr, varResAddr, lrUp, epsilonUp, repeatTimes, sizePerRepeat, totalLen);
        #endif
        }
    };

    template <typename U, typename T>
    struct CalcVarTNesterovOp : public Ops::Base::Vec::Elemwise7OP<U, U, T, T, U, U, U, U> {
        __aicore__ inline CalcVarTNesterovOp(Ops::Base::LocalTensor<U> &varRes, Ops::Base::LocalTensor<U> &var,
                                            Ops::Base::LocalTensor<T> &mNew, Ops::Base::LocalTensor<T> &vNew,
                                            Ops::Base::LocalTensor<U> &grad, U &lr, U &beta1, U &epsilon, int32_t count) {
        #ifdef __CCE_AICORE__
            uint32_t totalLen = count;
            uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
            uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);
            T lrUp = 0.0f;
            T beta1Up = 0.0f;
            T epsilonUp = 0.0f;
            if constexpr (IsSameType<U, bfloat16_t>::value && IsSameType<T, float>::value) {
                lrUp = ToFloat(lr);
                beta1Up = ToFloat(beta1);
                epsilonUp = ToFloat(epsilon);
            } else if constexpr (IsSameType<U, half>::value && IsSameType<T, float>::value) {
                lrUp = static_cast<T>(lr);
                beta1Up = static_cast<T>(beta1);
                epsilonUp = static_cast<T>(epsilon);
            } else {
                lrUp = lr;
                beta1Up = beta1;
                epsilonUp = epsilon;
            }

            __ubuf__ U *varAddr = (__ubuf__ U *)var.GetPhyAddr();
            __ubuf__ T *mNewAddr = (__ubuf__ T *)mNew.GetPhyAddr();
            __ubuf__ T *vNewAddr = (__ubuf__ T *)vNew.GetPhyAddr();
            __ubuf__ U *gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
            __ubuf__ U *varResAddr = (__ubuf__ U *)varRes.GetPhyAddr();

            VF_CALL<CalcVarTNesterov<U, T>>(varAddr, mNewAddr, vNewAddr, gradAddr, varResAddr, lrUp, beta1Up, epsilonUp, repeatTimes, sizePerRepeat, totalLen);
        #endif
        }
    };
}  // namespace ApplyAdamCustomCalc

namespace ApplyAdamOp {
    using namespace Ops::Base;

    template <typename U, typename T = float>
    struct ApplyAdamDag {
        using OpCopyInVar = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
        using OpCopyInM = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;
        using OpCopyInV = Bind<Vec::CopyIn<U>, Placeholder::In2<U>>;
        using OpCopyInGrad = Bind<Vec::CopyIn<U>, Placeholder::In9<U>>;

        // Calculate lr bias correction:
        // lr = learning_rate * sqrt(1 - beta2_power) / (1 - beta1_power)
        using OpOneMinusBeta1Power = Bind<Vec::SubScalar<U>, Placeholder::In3<U, Placeholder::ScalarAttr<true>>, U, 1.0>;
        using OpOneMinusBeta2Power = Bind<Vec::SubScalar<U>, Placeholder::In4<U, Placeholder::ScalarAttr<true>>, U, 1.0>;
        using OpSqrtOneMinusBeta2Power = Bind<Vec::Sqrt<U>, OpOneMinusBeta2Power>;
        using OpLrBiasCorrection = Bind<Vec::Div<U>, OpSqrtOneMinusBeta2Power, OpOneMinusBeta1Power>;
        using OpLrCorrected = Bind<Vec::Muls<U>, OpLrBiasCorrection, Placeholder::In5<U, Placeholder::ScalarAttr<true>>>;

        // Calculate m = m + (1 - beta1) * (grad - m)
        using OpMNew = Bind<ApplyAdamCustomCalc::CalcMtOp<U, T>, OpCopyInM, OpCopyInGrad,\
                                Placeholder::In6<U, Placeholder::ScalarAttr<true>>>;
        using OpMOutCast = Bind<Vec::Cast<U, T, 1>, OpMNew>;
        using OpCopyOutM = Bind<Vec::CopyOut<U>, Placeholder::Out1<U>, OpMOutCast>; // update input1: m

        // Calculate v = v + (1 - beta2) * (grad * grad - v)
        using OpVNew = Bind<ApplyAdamCustomCalc::CalcVtOp<U, T>, OpCopyInV, OpCopyInGrad,\
                                Placeholder::In7<U, Placeholder::ScalarAttr<true>>>;
        using OpVOutCast = Bind<Vec::Cast<U, T, 1>, OpVNew>;
        using OpCopyOutV = Bind<Vec::CopyOut<U>, Placeholder::Out2<U>, OpVOutCast>; // update input2: v

        // Calculate var = var - lr * m / (epsilon + sqrt(v))
        // Use bias-corrected lr
        using OpVarOutCast = Bind<ApplyAdamCustomCalc::CalcVarTOp<U, T>, OpCopyInVar, OpMNew,\
                                    OpVNew, OpLrCorrected,\
                                    Placeholder::In8<U, Placeholder::ScalarAttr<true>>>;
        using OpCopyOutVar = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpVarOutCast>; // output: var

        using Outputs = Elems<OpCopyOutVar, OpCopyOutM, OpCopyOutV>;
        using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
        using OpDag = DAGSch<Outputs, void, MemCfg>;
    };

    template <typename U, typename T = float>
    struct ApplyNesterovAdamDag {
        using OpCopyInVar = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
        using OpCopyInM = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;
        using OpCopyInV = Bind<Vec::CopyIn<U>, Placeholder::In2<U>>;
        using OpCopyInGrad = Bind<Vec::CopyIn<U>, Placeholder::In9<U>>;

        // Calculate lr bias correction:
        // lr = learning_rate * sqrt(1 - beta2_power) / (1 - beta1_power)
        using OpOneMinusBeta1Power = Bind<Vec::SubScalar<U>, Placeholder::In3<U, Placeholder::ScalarAttr<true>>, U, 1.0>;
        using OpOneMinusBeta2Power = Bind<Vec::SubScalar<U>, Placeholder::In4<U, Placeholder::ScalarAttr<true>>, U, 1.0>;
        using OpSqrtOneMinusBeta2Power = Bind<Vec::Sqrt<U>, OpOneMinusBeta2Power>;
        using OpLrBiasCorrection = Bind<Vec::Div<U>, OpSqrtOneMinusBeta2Power, OpOneMinusBeta1Power>;
        using OpLrCorrected = Bind<Vec::Muls<U>, OpLrBiasCorrection, Placeholder::In5<U, Placeholder::ScalarAttr<true>>>;

        // Calculate m = m + (1 - beta1) * (grad - m)
        using OpMNew = Bind<ApplyAdamCustomCalc::CalcMtOp<U, T>, OpCopyInM, OpCopyInGrad,\
                                Placeholder::In6<U, Placeholder::ScalarAttr<true>>>;
        using OpMOutCast = Bind<Vec::Cast<U, T, 1>, OpMNew>;
        using OpCopyOutM = Bind<Vec::CopyOut<U>, Placeholder::Out1<U>, OpMOutCast>; // update input1: m

        // Calculate v = v + (1 - beta2) * (grad * grad - v)
        using OpVNew = Bind<ApplyAdamCustomCalc::CalcVtOp<U, T>, OpCopyInV, OpCopyInGrad,\
                                Placeholder::In7<U, Placeholder::ScalarAttr<true>>>;
        using OpVOutCast = Bind<Vec::Cast<U, T, 1>, OpVNew>;
        using OpCopyOutV = Bind<Vec::CopyOut<U>, Placeholder::Out2<U>, OpVOutCast>; // update input2: v

        // Calculate var = var - lr * (m * beta1 + (1 - beta1) * grad) / (epsilon + sqrt(v))
        // Use bias-corrected lr
        using OpVarOutCast = Bind<ApplyAdamCustomCalc::CalcVarTNesterovOp<U, T>, OpCopyInVar, OpMNew,\
                                    OpVNew, OpCopyInGrad, OpLrCorrected,\
                                    Placeholder::In6<U, Placeholder::ScalarAttr<true>>,\
                                    Placeholder::In8<U, Placeholder::ScalarAttr<true>>>;
        using OpCopyOutVar = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpVarOutCast>; // output: var

        using Outputs = Elems<OpCopyOutVar, OpCopyOutM, OpCopyOutV>;
        using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
        using OpDag = DAGSch<Outputs, void, MemCfg>;
    };
} // namespace ApplyAdamOp

#endif  // APPLY_ADAM_DAG_H
