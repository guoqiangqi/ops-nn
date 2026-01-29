/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
     * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
     * CANN Open Software License Agreement Version 2.0 (the "License").
     * Please refer to the License for details. You may not use this file except in compliance with the License.
     * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
     * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
     * See LICENSE in the root of the software repository for the full text of the License.
     */

#ifndef NN_ADD_LAYER_NORM_FUSION_UTILS_H
#define NN_ADD_LAYER_NORM_FUSION_UTILS_H
#include "ge/ge_utils.h"
namespace ops {
static bool IsScaler(const Shape& shape)
{
    return shape.GetShapeSize() == 0;
}

static bool IsDynamicShape(const Shape& shape)
{
    return shape.GetShapeSize() == -1;
}

static Status InferShape(GraphUniqPtr& replaceGraph, const std::vector<SubgraphInput>& subgraph_inputs) {
    OPS_LOG_I(pass_name.c_str(), "Begin infershape for replacements.");
    std::vector<Shape> input_shapes;
    for (const auto& subgraph_input : subgraph_inputs) {
        auto match_node = subgraph_input.GetAllInputs().at(0);
        TensorDesc tensor_desc;
        match_node.node.GetInputDesc(match_node.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, input_shapes);
}
} // namespace ops

#endif // NN_ADD_LAYER_NORM_FUSION_UTILS_H
