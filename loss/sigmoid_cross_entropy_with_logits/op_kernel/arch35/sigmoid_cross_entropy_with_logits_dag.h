/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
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
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#endif

namespace AscendC {
using namespace Ops::Base;
using namespace AscendC;

#ifdef __CCE_AICORE__
using AscendC::MicroAPI::RegTensor;

constexpr static uint16_t VECTOR_LENGTH = platform::GetVRegSize();

#endif

template <typename T = float>
struct CalcSigmoidCrossEntropyWithLogits : public Vec::ElemwiseTernaryOP<T, T, T, T> {
    __aicore__ inline CalcSigmoidCrossEntropyWithLogits(
        LocalTensor<T>& loss, 
        LocalTensor<T>& predict, 
        LocalTensor<T>& target,
        int32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(T);
        uint32_t totalLen = count;
        uint32_t repeatTimes = ops::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ T* predictAddr = (__ubuf__ T*)predict.GetPhyAddr();
        __ubuf__ T* targetAddr = (__ubuf__ T*)target.GetPhyAddr();
        __ubuf__ T* lossAddr = (__ubuf__ T*)loss.GetPhyAddr();

        __VEC_SCOPE__
        {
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

            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<T>(totalLen);
                
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regPredict, predictAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regTarget, targetAddr, (int32_t)oneRepeat);
                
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
                
                MicroAPI::DataCopy<T, MicroAPI::PostLiteral::POST_MODE_UPDATE>(lossAddr, regLoss, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};

} // namespace AscendC

namespace SigmoidCrossEntropyWithLogitsOp {
using namespace AscendC;
using namespace Ops::Base;

template <typename T>
struct SigmoidCrossEntropyWithLogitsDagNoCast {
    using OpCopyInPredict = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using OpCopyInTarget = Bind<Vec::CopyIn<T>, Placeholder::In1<T>>;

    using OpLoss = Bind<CalcSigmoidCrossEntropyWithLogits<T>, OpCopyInPredict, OpCopyInTarget>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpLoss>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename U, typename R, typename T = float>
struct SigmoidCrossEntropyWithLogitsDagWithCast {
    constexpr static int CAST_MODE_RINT = 1;
    
    using OpCopyInPredict = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyInTarget = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;

    using OpCopyInPredictCast = Bind<Vec::Cast<T, U, 0>, OpCopyInPredict>;
    using OpCopyInTargetCast = Bind<Vec::Cast<T, U, 0>, OpCopyInTarget>;

    using OpLoss = Bind<CalcSigmoidCrossEntropyWithLogits<T>, OpCopyInPredictCast, OpCopyInTargetCast>;

    using OpResCast = Bind<Vec::Cast<R, T, CAST_MODE_RINT>, OpLoss>;

    using OpCopyOut = Bind<Vec::CopyOut<R>, Placeholder::Out0<R>, OpResCast>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

}  // namespace SigmoidCrossEntropyWithLogitsOp

#endif  // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_DAG_H_