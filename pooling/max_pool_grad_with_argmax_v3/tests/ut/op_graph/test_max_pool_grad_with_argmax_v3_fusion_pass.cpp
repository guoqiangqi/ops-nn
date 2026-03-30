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
#include "../../../op_graph/fusion_pass/max_pool_grad_with_argmax_v3_fusion_pass.h"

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

es::EsTensorHolder CreatePoolGradNode(es::EsGraphBuilder &graph_builder, const char *op_type,
    const es::EsTensorHolder &x, const es::EsTensorHolder &grad, const es::EsTensorHolder &argmax,
    const std::vector<int64_t> &ksize, const std::vector<int64_t> &strides,
    const std::vector<int64_t> &pads, const std::vector<int64_t> &dilation,
    const bool set_invalid_dilation = false)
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
                    .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                        {"grad", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                        {"argmax", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({
                        {"ksize", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"padding", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()},
                        {"pads", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"dilation", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                        {"ceil_mode", es::CompliantNodeBuilder::kEsAttrOptional, "VT_BOOL", AttrValue()},
                        {"dtype", es::CompliantNodeBuilder::kEsAttrOptional, "VT_INT", AttrValue()}})
                    .InstanceOutputDataType("y", DT_FLOAT)
                    .InstanceOutputShape("y", {64, 32, 32, 32})
                    .InstanceOutputFormat("y", FORMAT_NCHW)
                    .Build();

    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0),
            "AddEdgeAndUpdatePeerDesc x")) {
        return {};
    }
    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *grad.GetProducer(), grad.GetProducerOutIndex(), node, 1),
            "AddEdgeAndUpdatePeerDesc grad")) {
        return {};
    }
    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *argmax.GetProducer(), argmax.GetProducerOutIndex(), node, 2),
            "AddEdgeAndUpdatePeerDesc argmax")) {
        return {};
    }

    std::vector<int64_t> ksize_attr = ksize;
    std::vector<int64_t> strides_attr = strides;
    std::vector<int64_t> pads_attr = pads;
    std::vector<int64_t> dilation_attr = set_invalid_dilation ? std::vector<int64_t>{1, 1, 1} : dilation;
    bool ceil_mode = false;
    int64_t dtype = 3;

    if (std::string(op_type) == "MaxPoolGradWithArgmax") {
        AscendString padding = "VALID";
        if (!CheckGraphSuccess(node.SetAttr("padding", padding), "node.SetAttr(\"padding\", padding)")) {
            return {};
        }
    } else {
        if (!CheckGraphSuccess(node.SetAttr("pads", pads_attr), "node.SetAttr(\"pads\", pads_attr)")) {
            return {};
        }
        if (!CheckGraphSuccess(node.SetAttr("dtype", dtype), "node.SetAttr(\"dtype\", dtype)")) {
            return {};
        }
        if (!CheckGraphSuccess(node.SetAttr("ceil_mode", ceil_mode), "node.SetAttr(\"ceil_mode\", ceil_mode)")) {
            return {};
        }
        if (!CheckGraphSuccess(node.SetAttr("dilation", dilation_attr), "node.SetAttr(\"dilation\", dilation_attr)")) {
            return {};
        }
    }
    if (!CheckGraphSuccess(node.SetAttr("ksize", ksize_attr), "node.SetAttr(\"ksize\", ksize_attr)")) {
        return {};
    }
    if (!CheckGraphSuccess(node.SetAttr("strides", strides_attr), "node.SetAttr(\"strides\", strides_attr)")) {
        return {};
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

void ExpectFusedNodeAttrs(const GNode &fused_node, const std::vector<int64_t> &expect_ksize,
    const std::vector<int64_t> &expect_strides, const std::vector<int64_t> &expect_pads,
    const std::vector<int64_t> &expect_dilation, const char *expect_data_format)
{
    std::vector<int64_t> ksize;
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilation;
    AscendString data_format;
    EXPECT_EQ(fused_node.GetAttr("ksize", ksize), GRAPH_SUCCESS);
    EXPECT_EQ(fused_node.GetAttr("strides", strides), GRAPH_SUCCESS);
    EXPECT_EQ(fused_node.GetAttr("pads", pads), GRAPH_SUCCESS);
    EXPECT_EQ(fused_node.GetAttr("data_format", data_format), GRAPH_SUCCESS);
    if (expect_dilation.empty()) {
        EXPECT_NE(fused_node.GetAttr("dilation", dilation), GRAPH_SUCCESS);
    } else {
        EXPECT_EQ(fused_node.GetAttr("dilation", dilation), GRAPH_SUCCESS);
        EXPECT_EQ(dilation, expect_dilation);
    }
    EXPECT_EQ(ksize, expect_ksize);
    EXPECT_EQ(strides, expect_strides);
    EXPECT_EQ(pads, expect_pads);
    EXPECT_EQ(data_format, expect_data_format);
}

void CheckFusedNodeExists(const std::shared_ptr<Graph> &graph, bool expect_found)
{
    bool found = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString node_type;
        node.GetType(node_type);
        if (node_type == "MaxPoolGradWithArgmaxV3") {
            found = true;
            break;
        }
    }
    EXPECT_EQ(found, expect_found);
}
} // namespace

class MaxPoolGradWithArgmaxV3FusionPassTest : public testing::Test {
protected:
    void SetUp() override
    {
        SetPlatform("Ascend910_93");
    }
};

// ========== 旧版4个测试用例 ==========

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmaxv3_fusion_pass_test_1)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmaxv3_fusion_pass_test_1");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {1, 16, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {1, 16, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmax", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmaxv3_fusion_pass_test_2)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmaxv3_fusion_pass_test_2");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {1, 16, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {1, 16, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmaxv3_fusion_pass_test_3)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmaxv3_fusion_pass_test_3");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {1, 16, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {1, 16, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, true);
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmaxv3_fusion_pass_test_4)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmaxv3_fusion_pass_test_4");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NHWC, {1, 16, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NHWC, {1, 16, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);
    CheckFusedNodeExists(graph, true);
}

// ========== 扩展测试用例 ==========

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v0_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v0_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmax", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    AscendString fused_type;
    EXPECT_EQ(fused_node.GetType(fused_type), GRAPH_SUCCESS);
    EXPECT_EQ(fused_type, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {2, 2}, {2, 2}, {0, 0}, {}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v1_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v1_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    AscendString fused_type;
    EXPECT_EQ(fused_node.GetType(fused_type), GRAPH_SUCCESS);
    ExpectFusedNodeAttrs(fused_node, {2, 2}, {2, 2}, {1, 1}, {1, 1}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v1_invalid_dilation_not_fused)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v1_invalid_dilation_not_fused");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, true);
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    ExpectNodeTypeNotFound(graph, "MaxPoolGradWithArgmaxV3");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v1_nhwc_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v1_nhwc_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NHWC, {64, 16, 16, 32});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NHWC, {64, 16, 16, 32});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    AscendString fused_type;
    EXPECT_EQ(fused_node.GetType(fused_type), GRAPH_SUCCESS);
    ExpectFusedNodeAttrs(fused_node, {2, 2}, {2, 2}, {1, 1}, {1, 1}, "NHWC");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v2_nchw_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v2_nchw_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV2", x, grad, argmax,
        {1, 1, 2, 3}, {1, 1, 2, 3}, {0, 2, 1, 0}, {1, 1, 2, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    AscendString fused_type;
    EXPECT_EQ(fused_node.GetType(fused_type), GRAPH_SUCCESS);
    ExpectFusedNodeAttrs(fused_node, {2, 3}, {2, 3}, {2, 1}, {2, 1}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v2_nhwc_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v2_nhwc_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NHWC, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT16, FORMAT_NHWC, {64, 16, 16, 32});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NHWC, {64, 16, 16, 32});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV2", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    AscendString fused_type;
    EXPECT_EQ(fused_node.GetType(fused_type), GRAPH_SUCCESS);
    ExpectFusedNodeAttrs(fused_node, {2, 2}, {2, 2}, {1, 1}, {1, 1}, "NHWC");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_unsupported_soc_not_fused)
{
    SetPlatform("Ascend910_95");
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_unsupported_soc_not_fused");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    ExpectNodeTypeNotFound(graph, "MaxPoolGradWithArgmaxV3");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_unsupported_dtype_not_fused)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_unsupported_dtype_not_fused");
    auto x = graph_builder.CreateInput(0, "x", DT_INT32, FORMAT_NCHW, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_INT32, FORMAT_NCHW, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    ExpectNodeTypeNotFound(graph, "MaxPoolGradWithArgmaxV3");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v1_bf16_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v1_bf16_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_BF16, FORMAT_NCHW, {32, 16, 28, 28});
    auto grad = graph_builder.CreateInput(1, "grad", DT_BF16, FORMAT_NCHW, {32, 16, 14, 14});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {32, 16, 14, 14});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 3, 4, 1}, {1, 2, 5, 1}, {0, 2, 1, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {3, 4}, {2, 5}, {2, 1}, {1, 1}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v2_bf16_nhwc_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v2_bf16_nhwc_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_BF16, FORMAT_NHWC, {4, 20, 20, 64});
    auto grad = graph_builder.CreateInput(1, "grad", DT_BF16, FORMAT_NHWC, {4, 10, 10, 64});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NHWC, {4, 10, 10, 64});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV2", x, grad, argmax,
        {1, 4, 2, 1}, {1, 3, 2, 1}, {0, 0, 1, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {4, 2}, {3, 2}, {0, 1}, {1, 1}, "NHWC");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v1_zero_pad_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v1_zero_pad_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, {16, 64, 14, 14});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT16, FORMAT_NCHW, {16, 64, 7, 7});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {16, 64, 7, 7});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 2, 3, 1}, {1, 2, 3, 1}, {0, 0, 0, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {2, 3}, {2, 3}, {0, 0}, {1, 1}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v2_nchw_identity_dilation_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v2_nchw_identity_dilation_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, {2, 8, 18, 18});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT16, FORMAT_NCHW, {2, 8, 9, 9});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {2, 8, 9, 9});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV2", x, grad, argmax,
        {1, 1, 3, 3}, {1, 1, 2, 2}, {0, 1, 1, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {3, 3}, {2, 2}, {1, 1}, {1, 1}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v0_float16_to_v3_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v0_float16_to_v3_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NCHW, {1, 64, 112, 112});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT16, FORMAT_NCHW, {1, 64, 56, 56});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {1, 64, 56, 56});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmax", x, grad, argmax,
        {1, 4, 4, 1}, {1, 4, 4, 1}, {0, 0, 0, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {4, 4}, {4, 4}, {0, 0}, {}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v1_large_window_success)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v1_large_window_success");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_NCHW, {8, 8, 64, 64});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_NCHW, {8, 8, 32, 32});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NCHW, {8, 8, 32, 32});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV1", x, grad, argmax,
        {1, 7, 5, 1}, {1, 3, 2, 1}, {0, 4, 2, 0}, {1, 1, 3, 2});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {7, 5}, {3, 2}, {4, 2}, {1, 3}, "NCHW");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v2_soc_950_fused)
{
    SetPlatform("Ascend950");
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v2_soc_950_fused");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_NHWC, {2, 24, 24, 16});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT16, FORMAT_NHWC, {2, 12, 12, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_NHWC, {2, 12, 12, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV2", x, grad, argmax,
        {1, 3, 3, 1}, {1, 2, 2, 1}, {0, 1, 1, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), SUCCESS);

    GNode fused_node = FindNodeByType(graph, "MaxPoolGradWithArgmaxV3");
    ExpectFusedNodeAttrs(fused_node, {3, 3}, {2, 2}, {1, 1}, {1, 1}, "NHWC");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v0_invalid_format_not_fused)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v0_invalid_format_not_fused");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT, FORMAT_ND, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_ND, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmax", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {0, 0, 0, 0}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    ExpectNodeTypeNotFound(graph, "MaxPoolGradWithArgmaxV3");
}

TEST_F(MaxPoolGradWithArgmaxV3FusionPassTest, maxpoolgradwithargmax_v2_invalid_format_not_fused)
{
    auto graph_builder = es::EsGraphBuilder("maxpoolgradwithargmax_v2_invalid_format_not_fused");
    auto x = graph_builder.CreateInput(0, "x", DT_FLOAT16, FORMAT_ND, {64, 32, 32, 32});
    auto grad = graph_builder.CreateInput(1, "grad", DT_FLOAT16, FORMAT_ND, {64, 32, 16, 16});
    auto argmax = graph_builder.CreateInput(2, "argmax", DT_INT64, FORMAT_ND, {64, 32, 16, 16});
    auto y = CreatePoolGradNode(graph_builder, "MaxPoolGradWithArgmaxV2", x, grad, argmax,
        {1, 2, 2, 1}, {1, 2, 2, 1}, {1, 1, 1, 1}, {1, 1, 1, 1});
    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({y});

    CustomPassContext pass_context;
    MaxPoolGradWithArgmaxV3FusionPass pass;
    EXPECT_EQ(pass.Run(graph, pass_context), GRAPH_NOT_CHANGED);
    ExpectNodeTypeNotFound(graph, "MaxPoolGradWithArgmaxV3");
}
