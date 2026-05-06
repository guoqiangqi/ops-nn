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
 * \file threshold_dag.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_THRESHOLD_DAG_H
#define CANN_CUSTOM_OPS_THRESHOLD_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace ThresholdOp {
using namespace Ops::Base;

constexpr int CMPMODE_NE = 5;
constexpr int CMPMODE_GT = 1;
constexpr int VSEL_TENSOR_TENSOR_MODE = 2;

template <typename T>
struct ThresholdDag {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;
    using ValueScalarHolder = Placeholder::In2<T, Placeholder::ScalarAttr<1>>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, T, CMPMODE_NE>, OpCopyInX, OpCopyInX>;
    using OpCompare = Bind<Vec::Compare<uint8_t, T, CMPMODE_GT>, OpCopyInX, ThresholdScalarHolder>;
    using OpSelectThreshold = Bind<Vec::Select<uint8_t, T, VSEL_TENSOR_TENSOR_MODE>, OpCompare, OpCopyInX, ValueScalarHolder>;
    using OpSelectResult = Bind<Vec::Select<uint8_t, T, VSEL_TENSOR_TENSOR_MODE>, OpCompareNaN, OpCopyInX, OpSelectThreshold>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
}

#endif // CANN_CUSTOM_OPS_THRESHOLD_DAG_H