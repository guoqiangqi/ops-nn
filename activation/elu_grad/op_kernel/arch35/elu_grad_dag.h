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
 * \file elu_grad_dag.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_ELU_GRAD_DAG_H
#define CANN_CUSTOM_OPS_ELU_GRAD_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

template <typename T>
struct EluGradDag {
    // 通过Compute构造计算图
    // y = (min(activation, 0) + 1) * grads
    using ConstValue = MAKE_CONST(float, 0.0);
    using ConstValue1 = MAKE_CONST(float, 1.0);

    using OpCopyIn0 = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In0<T>>;
    using OpCopyIn1 = Ops::Base::Bind<Ops::Base::Vec::CopyIn<T>, Ops::Base::Placeholder::In1<T>>;
    using Cast0 = Ops::Base::Bind<Ops::Base::Vec::Cast<float, T, 0>, OpCopyIn0>;
    using Cast1 = Ops::Base::Bind<Ops::Base::Vec::Cast<float, T, 0>, OpCopyIn1>;
    using OpMins = Ops::Base::Bind<Ops::Base::Vec::Mins<float>, Cast1, ConstValue>;
    using OpAdds = Ops::Base::Bind<Ops::Base::Vec::Adds<float>, OpMins, ConstValue1>;
    using OpMuls = Ops::Base::Bind<Ops::Base::Vec::Mul<float>, Cast0, OpAdds>;
    using OpResultCast = Ops::Base::Bind<Ops::Base::Vec::Cast<T, float, 1>, OpMuls>;

    using OpCopyOut = Ops::Base::Bind<Ops::Base::Vec::CopyOut<T>, Ops::Base::Placeholder::Out0<T>, OpResultCast>;

    using Outputs = Ops::Base::Elems<OpCopyOut>; // 设置输出
    using MemCfg = Ops::Base::MemOptCfg<Ops::Base::MemLevel::LEVEL_2>;
    using OpDag = Ops::Base::DAGSch<Outputs, void, MemCfg>;
};

#endif // CANN_CUSTOM_OPS_ELU_GRAD_DAG_H
