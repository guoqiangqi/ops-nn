/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sync_batch_norm_backward_elemt_dag.h
 * \brief
 */

#ifndef SYNC_BATCH_NORM_BACKWARD_ELEMT_DAG_H
#define SYNC_BATCH_NORM_BACKWARD_ELEMT_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace AscendC;

constexpr int CAST_NONE = 0;
constexpr int CAST_RINT = 1;

template <typename U, typename T>
struct SyncBatchNormBackwardElemtDag {
    using OpCopyInGradOut = AscendC::Bind<AscendC::Vec::CopyIn<U>, AscendC::Placeholder::In0<U>>;
    using OpCopyInInput = AscendC::Bind<AscendC::Vec::CopyIn<U>, AscendC::Placeholder::In1<U>>;
    using OpCopyInMean = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In2<T>>;
    using OpCopyInInvstd = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In3<T>>;
    using OpCopyInWeight = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In4<T>>;
    using OpCopyInMeanDy = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In5<T>>;
    using OpCopyInMeanDyXmu = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In6<T>>;
    
    using OpCopyInGradOutCast = AscendC::Bind<AscendC::Vec::Cast<float, U, CAST_NONE>, OpCopyInGradOut>;
    using OpCopyInInputCast = AscendC::Bind<AscendC::Vec::Cast<float, U, CAST_NONE>, OpCopyInInput>;
    using OpCopyInMeanCast = AscendC::Bind<AscendC::Vec::Cast<float, T, CAST_NONE>, OpCopyInMean>;
    using OpCopyInInvstdCast = AscendC::Bind<AscendC::Vec::Cast<float, T, CAST_NONE>, OpCopyInInvstd>;
    using OpCopyInWeightCast = AscendC::Bind<AscendC::Vec::Cast<float, T, CAST_NONE>, OpCopyInWeight>;
    using OpCopyInMeanDyCast = AscendC::Bind<AscendC::Vec::Cast<float, T, CAST_NONE>, OpCopyInMeanDy>;
    using OpCopyInMeanDyXmuCast = AscendC::Bind<AscendC::Vec::Cast<float, T, CAST_NONE>, OpCopyInMeanDyXmu>;

    using OpResultSub1 = AscendC::Bind<AscendC::Vec::Sub<float>, OpCopyInGradOutCast, OpCopyInMeanDyCast>;
    using OpResultSub2 = AscendC::Bind<AscendC::Vec::Sub<float>, OpCopyInInputCast, OpCopyInMeanCast>;
    using OpResultMul1 = AscendC::Bind<AscendC::Vec::Mul<float>, OpCopyInInvstdCast, OpCopyInInvstdCast>;
    using OpResultMul2 = AscendC::Bind<AscendC::Vec::Mul<float>, OpCopyInMeanDyXmuCast, OpResultMul1>;
    using OpResultMul3 = AscendC::Bind<AscendC::Vec::Mul<float>, OpResultSub2, OpResultMul2>;
    using OpResultSub3 = AscendC::Bind<AscendC::Vec::Sub<float>, OpResultSub1, OpResultMul3>;
    using OpResultMulWeight = AscendC::Bind<AscendC::Vec::Mul<float>, OpCopyInInvstdCast, OpCopyInWeightCast>;
    
    using OpResultMulGradInput = AscendC::Bind<AscendC::Vec::Mul<float>, OpResultSub3, OpResultMulWeight>;
    using OpResultMulGradInputCast = AscendC::Bind<AscendC::Vec::Cast<U, float, CAST_RINT>, OpResultMulGradInput>;
    using OpCopyOutGradInput = AscendC::Bind<AscendC::Vec::CopyOut<U>, AscendC::Placeholder::Out0<U>, OpResultMulGradInputCast>;
    using Outputs = AscendC::Elems<OpCopyOutGradInput>;

    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = AscendC::DAGSch<Outputs, void, MemCfg>;
};

#endif  // CANN_CUSTOM_OPS_SYNC_BATCH_NORM_BACKWARD_ELEMT_DAG_H