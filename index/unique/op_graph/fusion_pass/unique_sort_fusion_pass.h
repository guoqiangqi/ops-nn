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
 * \file unique_sort_fusion_pass.h
 * \brief UniqueSortFusionPass (Unique|UniqueWithCounts --> Sort + AdjacentDifference + Cumsum +
 * ScatterElements + UniqueConsecutive)
 *
 * 使用 FusionBasePass + 手动构建 SubgraphBoundary 方式处理多输出替换。
 */

#ifndef NN_UNIQUE_SORT_FUSION_PASS_H
#define NN_UNIQUE_SORT_FUSION_PASS_H

#include "ge/fusion/pass/fusion_base_pass.h"

namespace ops {
using namespace ge;
using namespace fusion;

class __attribute__((visibility("default"))) UniqueSortFusionPass : public FusionBasePass {
public:
    Status Run(GraphPtr& graph, CustomPassContext& passContext) override;
};

} // namespace ops

#endif // NN_UNIQUE_SORT_FUSION_PASS_H
