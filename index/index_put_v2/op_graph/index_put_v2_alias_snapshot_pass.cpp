/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <set>
#include <string>
#include <utility>
#include "ge/compliant_node_builder.h"
#include "ge/ge_api_types.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"

namespace ge {
namespace {
constexpr const char* PASS_NAME = "IndexPutV2AliasSnapshotPass";
using Producer = std::pair<GNodePtr, int32_t>;

// Follow descriptor-only views. Independent graph inputs must obey the GE input
// storage contract; their runtime addresses are not available to a graph pass.
Producer StorageProducer(Producer producer)
{
    static const std::set<std::string> views = {"Identity",  "Reshape",    "Squeeze", "SqueezeV2",
                                                "Unsqueeze", "ExpandDims", "Flatten", "FlattenV2"};
    std::set<std::string> visited;
    while (producer.first != nullptr && producer.second == 0) {
        AscendString type;
        AscendString name;
        if (producer.first->GetType(type) != GRAPH_SUCCESS || producer.first->GetName(name) != GRAPH_SUCCESS ||
            !visited.insert(name.GetString()).second || views.count(type.GetString()) == 0) {
            break;
        }
        producer = producer.first->GetInDataNodesAndPortIndexs(0);
    }
    return producer;
}

bool SameStorage(const Producer& left, const Producer& right)
{
    if (left.first == nullptr || right.first == nullptr || left.second != right.second) {
        return false;
    }
    AscendString leftName;
    AscendString rightName;
    return left.first->GetName(leftName) == GRAPH_SUCCESS && right.first->GetName(rightName) == GRAPH_SUCCESS &&
           leftName == rightName;
}

bool IsTarget(const GNode& node)
{
    AscendString type;
    TensorDesc self;
    TensorDesc value;
    bool accumulate = false;
    if (node.GetType(type) != GRAPH_SUCCESS || type != "IndexPutV2" || node.GetInputDesc(0, self) != GRAPH_SUCCESS ||
        node.GetInputDesc(1, value) != GRAPH_SUCCESS || self.GetDataType() != value.GetDataType()) {
        return false;
    }
    (void)node.GetAttr("accumulate", accumulate);
    const auto dtype = self.GetDataType();
    if (dtype == DT_FLOAT || dtype == DT_FLOAT16 || dtype == DT_BF16) {
        return true;
    }
    return !accumulate &&
           (dtype == DT_INT64 || dtype == DT_INT32 || dtype == DT_INT8 || dtype == DT_UINT8 || dtype == DT_BOOL);
}

Status SnapshotAliases(GraphPtr& graph, CustomPassContext& context)
{
    AscendString deterministic;
    AscendString level;
    fe::PlatformInfo platform;
    fe::OptionalInfo optional;
    const bool enabled = (context.GetOptionValue(configure_option::DETERMINISTIC, deterministic) == GRAPH_SUCCESS &&
                          deterministic == "1") ||
                         (context.GetOptionValue(configure_option::DETERMINISTIC_LEVEL, level) == GRAPH_SUCCESS &&
                          level == "1");
    if (!enabled ||
        fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform, optional) != GRAPH_SUCCESS ||
        platform.str_info.short_soc_version != "Ascend950") {
        return SUCCESS;
    }
    for (auto node : graph->GetDirectNode()) {
        if (!IsTarget(node)) {
            continue;
        }
        const auto self = StorageProducer(node.GetInDataNodesAndPortIndexs(0));
        auto value = node.GetInDataNodesAndPortIndexs(1);
        if (!SameStorage(self, StorageProducer(value))) {
            continue;
        }
        TensorDesc desc;
        AscendString name;
        if (node.GetInputDesc(1, desc) != GRAPH_SUCCESS || node.GetName(name) != GRAPH_SUCCESS) {
            return FAILED;
        }
        const std::string snapshotName = std::string(name.GetString()) + "_values_snapshot";
        auto snapshot = es::CompliantNodeBuilder(graph.get())
                            .Name(snapshotName.c_str())
                            .OpType("TensorMove")
                            .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                            .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                            .InstanceOutputShape("y", desc.GetShape().GetDims())
                            .InstanceOutputDataType("y", desc.GetDataType())
                            .InstanceOutputFormat("y", desc.GetFormat())
                            .Build();
        // A data dependency ensures that the copy completes before the in-place
        // update. Contiguous/Identity would not provide an independent snapshot.
        if (snapshot.UpdateInputDesc(0, desc) != GRAPH_SUCCESS || snapshot.UpdateOutputDesc(0, desc) != GRAPH_SUCCESS ||
            graph->AddDataEdge(*value.first, value.second, snapshot, 0) != GRAPH_SUCCESS ||
            graph->RemoveEdge(*value.first, value.second, node, 1) != GRAPH_SUCCESS ||
            graph->AddDataEdge(snapshot, 0, node, 1) != GRAPH_SUCCESS) {
            context.SetErrorMessage("IndexPutV2 could not materialize aliased values");
            return FAILED;
        }
        OP_LOGI(PASS_NAME, "Materialized values snapshot for %s", name.GetString());
    }
    // REGISTER_CUSTOM_PASS requires SUCCESS even when no graph change is needed.
    // GRAPH_NOT_CHANGED is only accepted through the fusion-pass adapter.
    return SUCCESS;
}
} // namespace

// This is input normalization, not the legacy Sort/IndexPutWithSortV2 rewrite.
REGISTER_CUSTOM_PASS(PASS_NAME).CustomPassFn(SnapshotAliases).Stage(CustomPassStage::kAfterInferShape);
} // namespace ge
