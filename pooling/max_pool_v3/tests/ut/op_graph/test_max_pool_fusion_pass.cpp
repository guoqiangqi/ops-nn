/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "../../../op_graph/fusion_pass/max_pool_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

namespace {
void SetPlatform(const std::string &soc)
{
    fe::PlatformInfo platform_info;
    fe::OptionalInfo optional_info;
    platform_info.soc_info.ai_core_cnt = 64;
    platform_info.str_info.short_soc_version = soc;
    optional_info.soc_version = soc;
    fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platform_info;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optional_info);
}

es::EsTensorHolder CreatePoolNode(es::EsGraphBuilder &graph_builder, const char *op_type,
    const es::EsTensorHolder &x, const std::vector<int64_t> &ksize,
    const std::vector<int64_t> &strides, const std::string &padding,
    const std::string &data_format)
{
    auto CheckGraphSuccess = [](graphStatus status, const char *expr)
    {
        if (status != GRAPH_SUCCESS) {
            ADD_FAILURE() << expr << " failed, status=" << status;
            return false;
        }
        return true;
    };

    auto *graph = graph_builder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph)
                    .OpType(op_type)
                    .Name(op_type)
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({
                        {"ksize", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"padding", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()},
                        {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()}})
                    .InstanceOutputDataType("y", DT_FLOAT)
                    .InstanceOutputShape("y", {1, 4, 4, 3})
                    .InstanceOutputFormat("y", FORMAT_NHWC)
                    .Build();

    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0),
            "AddEdgeAndUpdatePeerDesc x")) {
        return {};
    }

    if (!ksize.empty()) {
        std::vector<int64_t> ksize_attr = ksize;
        if (!CheckGraphSuccess(node.SetAttr("ksize", ksize_attr), "node.SetAttr(\"ksize\", ksize_attr)")) {
            return {};
        }
    }
    if (!strides.empty()) {
        std::vector<int64_t> strides_attr = strides;
        if (!CheckGraphSuccess(node.SetAttr("strides", strides_attr), "node.SetAttr(\"strides\", strides_attr)")) {
            return {};
        }
    }
    if (!padding.empty()) {
        AscendString padding_attr = padding.c_str();
        if (!CheckGraphSuccess(node.SetAttr("padding", padding_attr), "node.SetAttr(\"padding\", padding_attr)")) {
            return {};
        }
    }
    if (!data_format.empty()) {
        AscendString data_format_attr = data_format.c_str();
        if (!CheckGraphSuccess(node.SetAttr("data_format", data_format_attr), "node.SetAttr(\"data_format\", data_format_attr)")) {
            return {};
        }
    }

    auto *y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return es::EsTensorHolder(y_holder);
}

GNode FindNodeByType(const std::shared_ptr<Graph> &graph, const char *type)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString node_type;
        node.GetType(node_type);
        if (node_type == type) {
            return node;
        }
    }
    return GNode();
}

void ExpectNodeTypeNotFound(const std::shared_ptr<Graph> &graph, const char *type)
{
    GNode node = FindNodeByType(graph, type);
    AscendString node_type;
    EXPECT_NE(node.GetType(node_type), GRAPH_SUCCESS);
}

void CheckFusedNodeExists(const std::shared_ptr<Graph> &graph, bool expect_found)
{
    bool found = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString node_type;
        node.GetType(node_type);
        if (node_type == "MaxPoolV3") {
            found = true;
            break;
        }
    }
    EXPECT_EQ(found, expect_found);
}
} // namespace

class MaxPoolFusionPassTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetPlatform("Ascend910_93");
    }
};

// ========== 旧版7个测试用例 ==========

// test1: MaxPool NHWC SAME -> 融合成功
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_test1)
{
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_test1");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

// test2: MaxPool missing ksize -> 融合失败
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_missing_ksize)
{
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_missing_ksize");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test3: MaxPool missing strides -> 融合失败
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_missing_strides)
{
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_missing_strides");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {1, 2, 2, 1}, {}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test4: MaxPool missing padding -> 融合失败
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_missing_padding)
{
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_missing_padding");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {1, 2, 2, 1}, {1, 2, 2, 1}, "", "NHWC");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test5: MaxPool NCHW SAME -> 融合成功
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_test_nchw)
{
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_test_nchw");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {1, 3, 8, 8});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {1, 1, 2, 2}, {1, 1, 2, 2}, "SAME", "NCHW");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

// test6: unsupported soc Ascend310 -> 融合失败
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_unsupported_soc)
{
    SetPlatform("Ascend310");
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_unsupported_soc");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test7: unsupported dtype DT_BOOL -> 融合失败
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_unsupported_dtype)
{
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_unsupported_dtype");
    auto x = graph_builder.CreateInput(0, "x", DT_BOOL, FORMAT_NHWC, {1, 8, 8, 3});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test8: invalid ksize size=3 -> 融合失败
TEST_F(MaxPoolFusionPassTest, max_pool_fusion_pass_invalid_ksize)
{
    auto graph_builder = es::EsGraphBuilder("max_pool_fusion_pass_invalid_ksize");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto y = CreatePoolNode(graph_builder, "MaxPool", x,
        {1, 2, 2}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolFusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}
