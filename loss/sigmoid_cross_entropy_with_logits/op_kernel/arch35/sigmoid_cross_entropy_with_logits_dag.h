/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_dag.h
 * \brief sigmoid_cross_entropy_with_logits_dag head file
 */
#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_DAG_H_
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_DAG_H_

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#endif

namespace SigmoidCrossEntropyWithLogitsCustomCalc {
#ifdef __CCE_AICORE__
using namespace Ops::Base;
using namespace AscendC;

constexpr static uint32_t VECTOR_LENGTH = AscendC::GetVecLen();

template <typename U, typename T>
__aicore__ inline void LoadOneTensor(MicroAPI::RegTensor<T> &dst, __ubuf__ U *&input, MicroAPI::MaskReg &pregUp,
                                    uint32_t oneRepeat) {
    MicroAPI::RegTensor<U> regTmp;
    MicroAPI::RegTensor<U> regCopyIn;
    if constexpr (IsSameType<T, float>::value && !IsSameType<U, T>::value) {
        MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regCopyIn, input, oneRepeat);
        MicroAPI::UnPack((MicroAPI::RegTensor<int32_t> &)regTmp, (MicroAPI::RegTensor<int16_t> &)regCopyIn);
        MicroAPI::Cast<T, U>(dst, regTmp, pregUp);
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
        MicroAPI::Cast<U, T>(regTmp, src, pregUp);
        MicroAPI::Pack((MicroAPI::RegTensor<uint16_t> &)regCopyOut, (MicroAPI::RegTensor<uint32_t> &)regTmp);
        MicroAPI::MaskPack(pregT, pregUp);
        MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output, regCopyOut, oneRepeat, pregT);
    } else {
        MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(output, src, oneRepeat, pregUp);
    }
}

template <typename U, typename T>
__aicore__ inline void CalcSigmoidCrossEntropyWithLogits(
    __ubuf__ U* predictAddr, __ubuf__ U* targetAddr, __ubuf__ U* lossAddr,
    uint32_t repeatTimes, uint32_t sizePerRepeat, uint32_t totalLen) {
    
    MicroAPI::MaskReg pregUp;
    MicroAPI::RegTensor<T> regPredict;
    MicroAPI::RegTensor<T> regTarget;
    MicroAPI::RegTensor<T> regLoss;
    
    MicroAPI::RegTensor<T> regMaxPredict;
    MicroAPI::RegTensor<T> regAbsPredict;
    MicroAPI::RegTensor<T> regNegAbsPredict;
    MicroAPI::RegTensor<T> regExpNegAbs;
    MicroAPI::RegTensor<T> regOneAddExp;
    MicroAPI::RegTensor<T> regLog;
    MicroAPI::RegTensor<T> regMulPredictTarget;
    MicroAPI::RegTensor<T> regOne;

    for (uint32_t loop = 0; loop < repeatTimes; loop++) {
        pregUp = MicroAPI::UpdateMask<uint32_t>(totalLen);
        
        LoadOneTensor<U, T>(regPredict, predictAddr, pregUp, sizePerRepeat);
        LoadOneTensor<U, T>(regTarget, targetAddr, pregUp, sizePerRepeat);
        
        MicroAPI::Duplicate(regOne, (T)1.0f, pregUp);
        
        MicroAPI::Maxs(regMaxPredict, regPredict, (T)0.0f, pregUp);
        
        MicroAPI::Abs(regAbsPredict, regPredict, pregUp);
        
        MicroAPI::Neg(regNegAbsPredict, regAbsPredict, pregUp);
        
        MicroAPI::Exp(regExpNegAbs, regNegAbsPredict, pregUp);
        
        MicroAPI::Add(regOneAddExp, regExpNegAbs, regOne, pregUp);
        
        MicroAPI::Log(regLog, regOneAddExp, pregUp);
        
        MicroAPI::Mul(regMulPredictTarget, regPredict, regTarget, pregUp);
        
        MicroAPI::Sub(regLoss, regMaxPredict, regMulPredictTarget, pregUp);
        MicroAPI::Add(regLoss, regLoss, regLog, pregUp);
        
        StoreOneTensor<U, T>(lossAddr, regLoss, pregUp, sizePerRepeat);
    }
}
#endif

template <typename U, typename T>
struct CalcSigmoidCrossEntropyWithLogitsOp : public Ops::Base::Vec::ElemwiseBinaryOP<T, U, U> {
    __aicore__ inline CalcSigmoidCrossEntropyWithLogitsOp(
        Ops::Base::LocalTensor<T> &loss,
        Ops::Base::LocalTensor<U> &predict,
        Ops::Base::LocalTensor<U> &target,
        int32_t count) {
#ifdef __CCE_AICORE__
        uint32_t totalLen = count;
        uint32_t sizePerRepeat = VECTOR_LENGTH / sizeof(T);
        uint32_t repeatTimes = Ops::Base::CeilDiv<uint32_t>(totalLen, sizePerRepeat);

        __ubuf__ U *predictAddr = (__ubuf__ U *)predict.GetPhyAddr();
        __ubuf__ U *targetAddr = (__ubuf__ U *)target.GetPhyAddr();
        __ubuf__ U *lossAddr = (__ubuf__ U *)loss.GetPhyAddr();

        VF_CALL<CalcSigmoidCrossEntropyWithLogits<U, T>>(
            predictAddr, targetAddr, lossAddr,
            repeatTimes, sizePerRepeat, totalLen);
#endif
    }
};
}  // namespace SigmoidCrossEntropyWithLogitsCustomCalc

namespace SigmoidCrossEntropyWithLogitsOp {
using namespace Ops::Base;

template <typename U, typename T = float>
struct SigmoidCrossEntropyWithLogitsDag {
    using OpCopyInPredict = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyInTarget = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;

    using OpCopyInPredictCast = Bind<Vec::Cast<T, U, 0>, OpCopyInPredict>;
    using OpCopyInTargetCast = Bind<Vec::Cast<T, U, 0>, OpCopyInTarget>;

    using OpLoss = Bind<SigmoidCrossEntropyWithLogitsCustomCalc::CalcSigmoidCrossEntropyWithLogitsOp<U, T>,
                        OpCopyInPredictCast, OpCopyInTargetCast>;

    using OpResCast = Bind<Vec::Cast<U, T, 1>, OpLoss>;

    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpResCast>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
}  // namespace SigmoidCrossEntropyWithLogitsOp

#endif  // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_DAG_H_
