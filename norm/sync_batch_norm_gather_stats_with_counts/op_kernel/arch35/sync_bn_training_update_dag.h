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
 * \file sync_bn_training_update_dag.h
 * \brief
 */

#ifndef SYNC_BN_TRAINING_UPDATE_DAG_H
#define SYNC_BN_TRAINING_UPDATE_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace AscendC;

template <typename T>
struct SyncBNTrainingUpdateDag {
    using inputMean = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In0<T>>;
    using inputRunningMean = AscendC::Bind<AscendC::Vec::CopyIn<T>, AscendC::Placeholder::In1<T>>;

    using castMean = AscendC::Bind<AscendC::Vec::Cast<float, T, 0>, inputMean>;
    using castRunningMean = AscendC::Bind<AscendC::Vec::Cast<float, T, 0>, inputRunningMean>;
    using mulPart1 = AscendC::Bind<AscendC::Vec::Muls<float>, castMean, AscendC::Placeholder::Var<float, 0>>;
    using mulPart2 = AscendC::Bind<AscendC::Vec::Muls<float>, castRunningMean, AscendC::Placeholder::Var<float, 0>>;
    using mulPart2Sub = AscendC::Bind<AscendC::Vec::Sub<float>, castRunningMean, mulPart2>;
    using res = AscendC::Bind<AscendC::Vec::Add<float>, mulPart1, mulPart2Sub>;
    using resCast = AscendC::Bind<AscendC::Vec::Cast<T, float, 1>, res>;
    using opCopyOut= AscendC::Bind<AscendC::Vec::CopyOut<T>, AscendC::Placeholder::Out0<T>, resCast>;
    using Output = AscendC::Elems<opCopyOut>;

    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = AscendC::DAGSch<Output, void, MemCfg>;
};

#endif // SYNC_BN_TRAINING_UPDATE_DAG_H
