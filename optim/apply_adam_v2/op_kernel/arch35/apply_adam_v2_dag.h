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

namespace ApplyAdamV2Op {
using namespace Ops::Base;

constexpr int CAST_NONE_MODE = 0;
constexpr int CAST_RINT_MODE = 1;

template <typename U, typename T = float>
struct ApplyAdamV2Dag {
    using OpOneT = MAKE_CONST(T, 1);

    using OpCopyInVar = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyInM = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;
    using OpCopyInV = Bind<Vec::CopyIn<U>, Placeholder::In2<U>>;
    using OpCopyInGrad = Bind<Vec::CopyIn<U>, Placeholder::In7<U>>;

    using OpVarCast = Bind<Vec::Cast<T, U, CAST_NONE_MODE>, OpCopyInVar>;
    using OpMCast = Bind<Vec::Cast<T, U, CAST_NONE_MODE>, OpCopyInM>;
    using OpVCast = Bind<Vec::Cast<T, U, CAST_NONE_MODE>, OpCopyInV>;
    using OpGradCast = Bind<Vec::Cast<T, U, CAST_NONE_MODE>, OpCopyInGrad>;

    using OpLrVec = Bind<Vec::Duplicate<T>, Placeholder::In3<T, Placeholder::ScalarAttr<true>>>;
    using OpBeta1Vec = Bind<Vec::Duplicate<T>, Placeholder::In4<T, Placeholder::ScalarAttr<true>>>;
    using OpBeta2Vec = Bind<Vec::Duplicate<T>, Placeholder::In5<T, Placeholder::ScalarAttr<true>>>;
    using OpEpsilonVec = Bind<Vec::Duplicate<T>, Placeholder::In6<T, Placeholder::ScalarAttr<true>>>;
    using OpWeightDecayVec = Bind<Vec::Duplicate<T>, Placeholder::In10<T, Placeholder::ScalarAttr<true>>>;

    using OpGnormRecipVec = Bind<Vec::Duplicate<T>, Placeholder::Var<T, 0>>;

    using OpGradScaled = Bind<Vec::Mul<T>, OpGradCast, OpGnormRecipVec>;

    using OpBeta1Sub1 = Bind<Vec::Subs<T>, OpBeta1Vec, OpOneT>;
    using OpMBeta1 = Bind<Vec::Mul<T>, OpMCast, OpBeta1Vec>;
    using OpGradBeta1 = Bind<Vec::Mul<T>, OpGradScaled, OpBeta1Sub1>;
    using OpMt = Bind<Vec::Sub<T>, OpMBeta1, OpGradBeta1>;

    using OpGradSq = Bind<Vec::Mul<T>, OpGradScaled, OpGradScaled>;
    using OpBeta2Sub1 = Bind<Vec::Subs<T>, OpBeta2Vec, OpOneT>;
    using OpVBeta2 = Bind<Vec::Mul<T>, OpVCast, OpBeta2Vec>;
    using OpGradSqBeta2 = Bind<Vec::Mul<T>, OpGradSq, OpBeta2Sub1>;
    using OpVt = Bind<Vec::Sub<T>, OpVBeta2, OpGradSqBeta2>;

    using OpSqrtVt = Bind<Vec::Sqrt<T>, OpVt>;
    using OpDenom = Bind<Vec::Adds<T>, OpSqrtVt, OpEpsilonVec>;
    using OpUpdate = Bind<Vec::Div<T>, OpMt, OpDenom>;

    using OpWdVar = Bind<Vec::Mul<T>, OpVarCast, OpWeightDecayVec>;
    using OpUpdateWd = Bind<Vec::Add<T>, OpUpdate, OpWdVar>;
    using OpLrUpdate = Bind<Vec::Mul<T>, OpLrVec, OpUpdateWd>;
    using OpVarNew = Bind<Vec::Sub<T>, OpVarCast, OpLrUpdate>;

    using OpVarTCast = Bind<Vec::Cast<U, T, CAST_RINT_MODE>, OpVarNew>;
    using OpMtCast = Bind<Vec::Cast<U, T, CAST_RINT_MODE>, OpMt>;
    using OpVtCast = Bind<Vec::Cast<U, T, CAST_RINT_MODE>, OpVt>;

    using OpCopyOutVar = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpVarTCast>;
    using OpCopyOutM = Bind<Vec::CopyOut<U>, Placeholder::Out1<U>, OpMtCast>;
    using OpCopyOutV = Bind<Vec::CopyOut<U>, Placeholder::Out2<U>, OpVtCast>;

    using Outputs = Elems<OpCopyOutVar, OpCopyOutM, OpCopyOutV>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace ApplyAdamV2Op

#endif // APPLY_ADAM_V2_DAG_H
