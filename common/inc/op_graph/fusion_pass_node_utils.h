/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_COMMON_INC_OP_GRAPH_FUSION_PASS_NODE_UTILS_H_
#define OPS_BUILT_IN_COMMON_INC_OP_GRAPH_FUSION_PASS_NODE_UTILS_H_

#include <string>

#include "ge/ge_utils.h"
#include "common/inc/error_util.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "compliant_node_builder.h"

namespace ops {

inline ge::es::EsTensorHolder BuildConstNode(ge::es::EsGraphBuilder& builder)
{
    static int counter = 0;
    std::string name = "Const_" + std::to_string(counter++);
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    ge::GNode node = ge::es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name(name.c_str())
        .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    return ge::es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

inline ge::es::EsTensorHolder BuildReshapeNode(
    ge::es::EsGraphBuilder& builder, const ge::es::EsTensorHolder& x, const ge::es::EsTensorHolder& shape)
{
    static int counter = 0;
    std::string name = "Reshape_" + std::to_string(counter++);
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    ge::GNode node = ge::es::CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), node, 1);
    return ge::es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

} // namespace ops

#endif // OPS_BUILT_IN_COMMON_INC_OP_GRAPH_FUSION_PASS_NODE_UTILS_H_
