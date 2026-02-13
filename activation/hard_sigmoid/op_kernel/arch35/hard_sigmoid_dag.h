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
 * \file hard_sigmoid_dag.h
 * \brief hard_sigmoid_dag
 */

#ifndef HARD_SIGMOID_DAG_H
#define HARD_SIGMOID_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace Ops::Base;

template <typename T, typename PromoteT>
struct HardSigmoidDag{
    using OpInput= Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ConstValueZero = MAKE_CONST(PromoteT, 0);
    using ConstValueOne = MAKE_CONST(PromoteT, 1);
    using OpInputCast = Bind<Vec::Cast<PromoteT, T, 0>, OpInput>;

    using OpMuls = Bind<Vec::Muls<PromoteT>, OpInputCast, Placeholder::Var<float, 0>>;
    using OpAdds = Bind<Vec::Adds<PromoteT>, OpMuls, Placeholder::Var<float, 1>>;
    using OpMaxs= Bind<Vec::Maxs<PromoteT>, OpAdds, ConstValueZero>;
    using OpMins= Bind<Vec::Mins<PromoteT>, OpMaxs, ConstValueOne>;
    using OpCastOut = Bind<Vec::Cast<T, PromoteT, 1>, OpMins>;
     
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpCastOut >;
     
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

#endif // HARD_SIGMOID_DAG_H