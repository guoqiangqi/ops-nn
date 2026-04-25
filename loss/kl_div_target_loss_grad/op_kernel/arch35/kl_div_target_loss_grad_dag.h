/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kl_div_target_loss_grad_dag.h
 * \brief kl_div_target_loss_grad_dag def
 */
#ifndef ASCENDC_KL_DIV_TARGET_LOSS_GRAD_DAG_H
#define ASCENDC_KL_DIV_TARGET_LOSS_GRAD_DAG_H
#include <cmath>
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "../inc/platform.h"
#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#endif

namespace AscendC {
namespace KlDivTargetLossGradVec {
using namespace Ops::Base;
using namespace Ops::Base::Vec;

#ifdef __CCE_AICORE__
using AscendC::MicroAPI::RegTensor;
constexpr static uint16_t VECTOR_LENGTH = platform::GetVRegSize();
#endif

template <typename T, typename U = float>
struct CalcInput : public ElemwiseBinaryOP<U, U, T> {
    __aicore__ inline CalcInput(LocalTensor<U> &gradOut, LocalTensor<U> &grad, T &inputScalar, int32_t count) {
#ifdef __CCE_AICORE__
        uint32_t oneRepeat = VECTOR_LENGTH / sizeof(U);
        uint32_t totalLen = count;
        uint32_t repeatTimes = ops::CeilDiv<uint32_t>(totalLen, oneRepeat);

        __ubuf__ U *gradAddr = (__ubuf__ U *)grad.GetPhyAddr();
        __ubuf__ U *gradOutAddr = (__ubuf__ U *)gradOut.GetPhyAddr();

        __VEC_SCOPE__ {
            MicroAPI::MaskReg pregUp;
            MicroAPI::RegTensor<U> regGrad;

            // gt = maximizeFactor * gt
            for (uint16_t loop = 0; loop < (uint16_t)repeatTimes; loop++) {
                pregUp = MicroAPI::UpdateMask<U>(totalLen);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(regGrad, gradAddr, (int32_t)oneRepeat);
                MicroAPI::DataCopy<U, MicroAPI::PostLiteral::POST_MODE_UPDATE>(gradOutAddr, regGrad, (int32_t)oneRepeat, pregUp);
            }
        }
#endif
    }
};
}   // namespace KlDivTargetLossGradVec
}   // namespace AscendC
namespace KlDivTargetLossGrad {
using namespace AscendC;
using namespace Ops::Base;

template <typename U, typename T = float>
struct KDLGLogTargetTrue {
    constexpr static int CAST_MODE_RINT = 1;
    using OpCopyGrad = Bind<Vec::CopyInBrc<U>, Placeholder::In0<U>>;  // gradOutput
    using OpCopySelf = Bind<Vec::CopyInBrc<U>, Placeholder::In1<U>>;   // self
    using OpCopyTarget = Bind<Vec::CopyInBrc<U>, Placeholder::In2<U>>; // target

    // 转换为内部计算类型T
    using OpCopyGradCast = Bind<Vec::Cast<T, U, 0>, OpCopyGrad>;
    using OpCopySelfCast = Bind<Vec::Cast<T, U, 0>, OpCopySelf>;
    using OpCopyTargetCast = Bind<Vec::Cast<T, U, 0>, OpCopyTarget>;

    // 计算常量
    using OpOne = MAKE_CONST(T, 1);

    // 提前应用reduction缩放因子（防溢出）
    using OpGradWithReduction = Bind<Vec::Muls<T>, OpCopyGradCast, Placeholder::Var<T,0>>;  // gradOutput * reduction_factor

    // log_target=True时: gradTarget = gradOutput * reduction_factor * exp(target) * (target - self + 1)
    using OpTargetExp = Bind<Vec::Exp<T>, OpCopyTargetCast>;           // exp(target)
    using OpTargetSubSelf = Bind<Vec::Sub<T>, OpCopyTargetCast, OpCopySelfCast>;  // target - self
    using OpTargetSubSelfPlusOne = Bind<Vec::Add<T>, OpTargetSubSelf, OpOne>;     // target - self + 1
    using OpExpMulTerm = Bind<Vec::Mul<T>, OpTargetExp, OpTargetSubSelfPlusOne>;  // exp(target) * (target - self + 1)
    using OpGradMulExpTerm = Bind<Vec::Mul<T>, OpGradWithReduction, OpExpMulTerm>;     // gradOutput * reduction_factor * exp(target) * (target - self + 1)
    
    // 使用CalcInput结构体处理搬出逻辑
    using OpCustom = Bind<KlDivTargetLossGradVec::CalcInput<U, T>, OpGradMulExpTerm, Placeholder::In1<U, Placeholder::ScalarAttr<true>>>;

    // 转换回输出类型
    using OpRes = Bind<Vec::Cast<U, T, CAST_MODE_RINT>, OpCustom>;
    
    using OpCopyYOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpRes>;
    
    using Outputs = Elems<OpCopyYOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename U, typename T = float>
struct  KDLGLogTargetFalse {
    constexpr static int CAST_MODE_RINT = 1;
    using OpCopyGrad = Bind<Vec::CopyInBrc<U>, Placeholder::In0<U>>;  // gradOutput
    using OpCopySelf = Bind<Vec::CopyInBrc<U>, Placeholder::In1<U>>;   // self
    using OpCopyTarget = Bind<Vec::CopyInBrc<U>, Placeholder::In2<U>>; // target

    // 转换为内部计算类型T
    using OpCopyGradCast = Bind<Vec::Cast<T, U, 0>, OpCopyGrad>;
    using OpCopySelfCast = Bind<Vec::Cast<T, U, 0>, OpCopySelf>;
    using OpCopyTargetCast = Bind<Vec::Cast<T, U, 0>, OpCopyTarget>;

    // 计算常量
    using OpOne = MAKE_CONST(T, 1);

    // 提前应用reduction缩放因子（防溢出）
    using OpGradWithReduction = Bind<Vec::Muls<T>, OpCopyGradCast, Placeholder::Var<T,0>>;  // gradOutput * reduction_factor

    // log_target=False时: gradTarget = gradOutput * reduction_factor * (log(target) - self + 1)
    using OpTargetLog = Bind<Vec::Log<T>, OpCopyTargetCast>;           // log(target)
    using OpLogSubSelf = Bind<Vec::Sub<T>, OpTargetLog, OpCopySelfCast>;  // log(target) - self
    using OpLogSubSelfPlusOne = Bind<Vec::Add<T>, OpLogSubSelf, OpOne>;     // log(target) - self + 1
    using OpGradMulTerm = Bind<Vec::Mul<T>, OpGradWithReduction, OpLogSubSelfPlusOne>;  // gradOutput * reduction_factor * (log(target) - self + 1)

    using OpCustom = Bind<KlDivTargetLossGradVec::CalcInput<U, T>, OpGradMulTerm, Placeholder::In1<U, Placeholder::ScalarAttr<true>>>;

    // 转换回输出类型
    using OpRes = Bind<Vec::Cast<U, T, CAST_MODE_RINT>, OpCustom>;
    
    // 使用CalcInput结构体处理搬出逻辑
    using OpCopyYOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpRes>;
    
    using Outputs = Elems<OpCopyYOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace KlDivTargetLossGrad
#endif //ASCENDC_KL_DIV_TARGET_LOSS_GRAD_DAG_H