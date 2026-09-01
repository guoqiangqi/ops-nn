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
#include "../../../op_graph/fusion_pass/max_pool_v3_grad_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;
using namespace ops;

namespace {
void SetPlatform(const std::string& soc)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = soc;
    optionalInfo.soc_version = soc;
    fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

es::EsTensorHolder CreatePoolGradNode(es::EsGraphBuilder& graphBuilder, const char* opType,
                                      const es::EsTensorHolder& x1, const es::EsTensorHolder& x2,
                                      const es::EsTensorHolder& grad, const std::vector<int64_t>& ksize,
                                      const std::vector<int64_t>& strides, const std::string& padding,
                                      const std::string& dataFormat)
{
    auto CheckGraphSuccess = [](graphStatus status, const char* expr) {
        if (status != GRAPH_SUCCESS) {
            ADD_FAILURE() << expr << " failed, status=" << status;
            return false;
        }
        return true;
    };

    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    auto node = es::CompliantNodeBuilder(graph)
                    .OpType(opType)
                    .Name(opType)
                    .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                  {"grad", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                    .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .IrDefAttrs({{"ksize", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                                 {"strides", es::CompliantNodeBuilder::kEsAttrOptional, "VT_LIST_INT", AttrValue()},
                                 {"padding", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()},
                                 {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "VT_STRING", AttrValue()}})
                    .InstanceOutputDataType("y", DT_FLOAT)
                    .InstanceOutputShape("y", {1, 8, 8, 3})
                    .InstanceOutputFormat("y", FORMAT_NHWC)
                    .Build();

    if (!CheckGraphSuccess(es::AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), node, 0),
                           "AddEdgeAndUpdatePeerDesc x1")) {
        return {};
    }
    if (!CheckGraphSuccess(es::AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), node, 1),
                           "AddEdgeAndUpdatePeerDesc x2")) {
        return {};
    }
    if (!CheckGraphSuccess(
            es::AddEdgeAndUpdatePeerDesc(*graph, *grad.GetProducer(), grad.GetProducerOutIndex(), node, 2),
            "AddEdgeAndUpdatePeerDesc grad")) {
        return {};
    }

    if (!ksize.empty()) {
        std::vector<int64_t> ksizeAttr = ksize;
        if (!CheckGraphSuccess(node.SetAttr("ksize", ksizeAttr), "node.SetAttr(\"ksize\", ksizeAttr)")) {
            return {};
        }
    }
    if (!strides.empty()) {
        std::vector<int64_t> stridesAttr = strides;
        if (!CheckGraphSuccess(node.SetAttr("strides", stridesAttr), "node.SetAttr(\"strides\", stridesAttr)")) {
            return {};
        }
    }
    if (!padding.empty()) {
        AscendString paddingAttr = padding.c_str();
        if (!CheckGraphSuccess(node.SetAttr("padding", paddingAttr), "node.SetAttr(\"padding\", paddingAttr)")) {
            return {};
        }
    }
    if (!dataFormat.empty()) {
        AscendString dataFormatAttr = dataFormat.c_str();
        if (!CheckGraphSuccess(node.SetAttr("data_format", dataFormatAttr),
                               "node.SetAttr(\"data_format\", dataFormatAttr)")) {
            return {};
        }
    }

    auto* yHolder = graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0);
    return es::EsTensorHolder(yHolder);
}

GNode FindNodeByType(const std::shared_ptr<Graph>& graph, const char* type)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (nodeType == type) {
            return node;
        }
    }
    return GNode();
}

void CheckFusedNodeExists(const std::shared_ptr<Graph>& graph, bool expectFound)
{
    bool found = false;
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        if (nodeType == "MaxPoolV3Grad") {
            found = true;
            break;
        }
    }
    EXPECT_EQ(found, expectFound);
}

// 融合后源算子必须已从图中摘除，避免出现 MaxPoolGrad 与 MaxPoolV3Grad 并存
void CheckSourceNodeRemoved(const std::shared_ptr<Graph>& graph)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        node.GetType(nodeType);
        EXPECT_NE(std::string(nodeType.GetString()), std::string("MaxPoolGrad"));
    }
}

// ES 图构建器会省略取值与 IR 默认值相同的属性，落图后由 GE 按 IR 定义补齐。
// 因此下面这组断言的语义是：属性要么显式落在节点上且等于期望值，要么缺省（此时期望值必须就是 IR 默认值）。
// 这样既能捕获"映射成了错误取值"，也不会误判框架的默认值省略行为。
template <typename T>
void ExpectAttrEqOrDefaulted(const GNode& node, const char* attrName, const T& expect, const T& irDefault)
{
    T value{};
    if (node.GetAttr(attrName, value) == GRAPH_SUCCESS) {
        EXPECT_EQ(value, expect) << "attr " << attrName << " 落图取值与期望不符";
    } else {
        EXPECT_EQ(expect, irDefault) << "attr " << attrName << " 未落图，隐含取 IR 默认值，但期望值并非默认值";
    }
}

void ExpectStringAttrEqOrDefaulted(const GNode& node, const char* attrName, const std::string& expect,
                                   const std::string& irDefault)
{
    AscendString value;
    if (node.GetAttr(attrName, value) == GRAPH_SUCCESS) {
        EXPECT_EQ(std::string(value.GetString()), expect) << "attr " << attrName << " 落图取值与期望不符";
    } else {
        EXPECT_EQ(expect, irDefault) << "attr " << attrName << " 未落图，隐含取 IR 默认值，但期望值并非默认值";
    }
}

// 校验 MaxPoolGrad -> MaxPoolV3Grad 的属性映射与输入连边
void CheckFusedNodeAttrs(const std::shared_ptr<Graph>& graph, const std::vector<int64_t>& expectKsize,
                         const std::vector<int64_t>& expectStrides, const std::string& expectPaddingMode,
                         const std::string& expectDataFormat)
{
    GNode node = FindNodeByType(graph, "MaxPoolV3Grad");
    AscendString nodeType;
    ASSERT_EQ(node.GetType(nodeType), GRAPH_SUCCESS);

    // MaxPoolV3Grad 的 IR 输入为 orig_input / orig_output / grad，与 MaxPoolGrad 的 x1 / x2 / grad 一一对应
    EXPECT_EQ(node.GetInputsSize(), 3U);

    // ksize / strides 是 REQUIRED_ATTR，必定落图
    std::vector<int64_t> ksize;
    EXPECT_EQ(node.GetAttr("ksize", ksize), GRAPH_SUCCESS);
    EXPECT_EQ(ksize, expectKsize);

    std::vector<int64_t> strides;
    EXPECT_EQ(node.GetAttr("strides", strides), GRAPH_SUCCESS);
    EXPECT_EQ(strides, expectStrides);

    // MaxPoolGrad 的 padding(SAME/VALID) 透传为 MaxPoolV3Grad 的 padding_mode，
    // 二者都不等于 IR 默认值 CALCULATED，因此必定落图
    AscendString paddingMode;
    EXPECT_EQ(node.GetAttr("padding_mode", paddingMode), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(paddingMode.GetString()), expectPaddingMode);

    // padding_mode 为 SAME/VALID 时 pad 由算子内部推导，融合时固定填 0
    ExpectAttrEqOrDefaulted<std::vector<int64_t>>(node, "pads", {0, 0, 0, 0}, {0, 0, 0, 0});
    ExpectStringAttrEqOrDefaulted(node, "data_format", expectDataFormat, "NCHW");
    ExpectAttrEqOrDefaulted<bool>(node, "global_pooling", false, false);
    ExpectAttrEqOrDefaulted<bool>(node, "ceil_mode", false, false);
}
} // namespace

class MaxPoolV3GradFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetPlatform("Ascend950"); }
};

// test1: MaxPoolGrad NHWC SAME -> 融合成功
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_test_nhwc_same)
{
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_test_nhwc_same");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    CheckFusedNodeExists(graph, true);
    CheckSourceNodeRemoved(graph);
    CheckFusedNodeAttrs(graph, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
}

// test2: MaxPoolGrad NCHW VALID -> 融合成功
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_test_nchw_valid)
{
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_test_nchw_valid");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NCHW, {1, 3, 8, 8});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NCHW, {1, 3, 4, 4});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NCHW, {1, 3, 4, 4});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 1, 2, 2}, {1, 1, 2, 2}, "VALID", "NCHW");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    CheckFusedNodeExists(graph, true);
    CheckSourceNodeRemoved(graph);
    CheckFusedNodeAttrs(graph, {1, 1, 2, 2}, {1, 1, 2, 2}, "VALID", "NCHW");
}

// test3: MaxPoolGrad missing ksize -> 融合失败
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_missing_ksize)
{
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_missing_ksize");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test4: MaxPoolGrad missing strides -> 融合失败
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_missing_strides)
{
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_missing_strides");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 2, 2, 1}, {}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test5: MaxPoolGrad missing padding -> 融合失败
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_missing_padding)
{
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_missing_padding");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 2, 2, 1}, {1, 2, 2, 1}, "", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test6: unsupported soc Ascend310 -> 融合失败
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_unsupported_soc)
{
    SetPlatform("Ascend310");
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_unsupported_soc");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test6.1: MC62 -> 融合失败
// MaxPoolV3Grad 当前仅在 ascend950 上有 kernel 实现，MC62 上必须不融合，
// 否则会产出无法编译的算子。此用例用于锁定该行为。
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_mc62_not_fused)
{
    SetPlatform("MC62");
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_mc62_not_fused");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test7: unsupported dtype DT_BOOL -> 融合失败
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_unsupported_dtype)
{
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_unsupported_dtype");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_BOOL, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_BOOL, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_BOOL, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}

// test8: invalid ksize size=3 -> 融合失败
TEST_F(MaxPoolV3GradFusionPassTest, max_pool_v3_grad_fusion_pass_invalid_ksize)
{
    auto graphBuilder = es::EsGraphBuilder("max_pool_v3_grad_fusion_pass_invalid_ksize");
    auto x1 = graphBuilder.CreateInput(0, "x1", DT_FLOAT, FORMAT_NHWC, {1, 8, 8, 3});
    auto x2 = graphBuilder.CreateInput(1, "x2", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto grad = graphBuilder.CreateInput(2, "grad", DT_FLOAT, FORMAT_NHWC, {1, 4, 4, 3});
    auto y = CreatePoolGradNode(graphBuilder, "MaxPoolGrad", x1, x2, grad, {1, 2, 2}, {1, 2, 2, 1}, "SAME", "NHWC");
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({y});

    CustomPassContext passContext;
    MaxPoolV3GradFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
    CheckFusedNodeExists(graph, false);
}
