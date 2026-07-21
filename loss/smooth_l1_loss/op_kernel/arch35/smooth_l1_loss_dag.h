/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file smooth_l1_loss_dag.h
 * \brief SmoothL1Loss element-wise DAG
 */

#ifndef SMOOTH_L1_LOSS_DAG_H
#define SMOOTH_L1_LOSS_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace SmoothL1Loss {

using namespace AscendC;
using namespace Ops::Base;

constexpr int COMPARE_MODE_LT = 0;
constexpr int SELECT_TENSOR = 2;
constexpr int SCALAR_INDEX_2 = 2;

template <typename T, typename PromteT = float>
struct SmoothL1LossOpDag {
    // |xi - yi| < sigma ? (xi - yi) ** 2 * 0.5 / sigma : |xi - yi| - 0.5 * sigma
    using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using OpCopyIn1 = Bind<Vec::CopyIn<T>, Placeholder::In1<T>>;
    using OpCopyIn0Cast = Bind<Vec::Cast<PromteT, T, 0>, OpCopyIn0>;
    using OpCopyIn1Cast = Bind<Vec::Cast<PromteT, T, 0>, OpCopyIn1>;
    using OpSub = Bind<Vec::Sub<PromteT>, OpCopyIn0Cast, OpCopyIn1Cast>;
    using OpAbs = Bind<Vec::Abs<PromteT>, OpSub>;
    using ConstValueHalf = MAKE_CONST(PromteT, 0.5);
    using OpMuls = Bind<Vec::Muls<PromteT>, OpSub, ConstValueHalf>;
    using OpMul = Bind<Vec::Mul<PromteT>, OpSub, OpMuls>;
    using OpMuls1 = Bind<Vec::Muls<PromteT>, OpMul, Placeholder::Var<PromteT, 1>>;
    using OpAdds = Bind<Vec::Adds<PromteT>, OpAbs, Placeholder::Var<PromteT, SCALAR_INDEX_2>>;
    using OpCompare = Bind<Vec::Compare<uint8_t, PromteT, COMPARE_MODE_LT>, OpAbs, Placeholder::Var<PromteT, 0>>;
    using OpSelect = Bind<Vec::Select<uint8_t, PromteT, SELECT_TENSOR>, OpCompare, OpMuls1, OpAdds>;
    using OpResultCast = Bind<Vec::Cast<T, PromteT, 1>, OpSelect>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResultCast>;
    using Outputs = Elems<OpCopyOut>;
    using OpDag = DAGSch<Outputs>;
};
} // namespace SmoothL1Loss

#endif // SMOOTH_L1_LOSS_DAG_H
