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
 * \file threshold_cast_dag.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_THRESHOLD_CAST_DAG_H
#define CANN_CUSTOM_OPS_THRESHOLD_CAST_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace ThresholdOp {
using namespace Ops::Base;

constexpr int CMPMODE_NE = 5;
constexpr int CAST_NONE = 0;
constexpr int CAST_RINT = 1;

template <typename U, typename T, int roundMode = CAST_NONE>
struct CastScalarDuplicate : public Vec::ElemwiseBinaryOP<U, T, U> {
    __aicore__ inline CastScalarDuplicate(LocalTensor<U>& dst, T scalar, LocalTensor<U>&, uint64_t count)
    {
#ifdef __CCE_AICORE__
        LocalTensor<T> tempBuf = dst.template ReinterpretCast<T>();
        AscendC::Duplicate(tempBuf, scalar, 1);
        AscendC::Cast(dst, tempBuf, static_cast<AscendC::RoundMode>(roundMode), 1);
        AscendC::Duplicate(dst, dst.GetValue(0), static_cast<uint32_t>(count));
#endif
    }
};

template <typename T, typename U>
struct ThresholdCastDag {
    using OpCopyInX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using ThresholdScalarHolder = Placeholder::In1<T, Placeholder::ScalarAttr<1>>;
    using ValueScalarHolder = Placeholder::In2<T, Placeholder::ScalarAttr<1>>;

    using OpCopyInXCast = Bind<Vec::Cast<U, T, CAST_NONE>, OpCopyInX>;
    using OpThresholdScalarCast = Bind<CastScalarDuplicate<U, T, CAST_NONE>, ThresholdScalarHolder, OpCopyInXCast>;
    using OpValueScalarCast = Bind<CastScalarDuplicate<U, T, CAST_NONE>, ValueScalarHolder, OpCopyInXCast>;

    using OpCompareNaN = Bind<Vec::Compare<uint8_t, U, CMPMODE_NE>, OpCopyInXCast, OpCopyInXCast>;
    using OpCompare = Bind<Vec::Compare<uint8_t, U, CMPMODE_GT>, OpCopyInXCast, OpThresholdScalarCast>;
    using OpSelectThreshold = Bind<Vec::Select<uint8_t, U, VSEL_TENSOR_TENSOR_MODE>, OpCompare, OpCopyInXCast, OpValueScalarCast>;
    using OpSelect = Bind<Vec::Select<uint8_t, U, VSEL_TENSOR_TENSOR_MODE>, OpCompareNaN, OpCopyInXCast, OpSelectThreshold>;

    using OpSelectResult = Bind<Vec::Cast<T, U, CAST_RINT>, OpSelect>;

    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpSelectResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
}

#endif // CANN_CUSTOM_OPS_THRESHOLD_CAST_DAG_H