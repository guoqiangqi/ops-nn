/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fusion_pass/quant_bias_optimize_switch_fusion_pass.h"

#include <gtest/gtest.h>

#include <map>
#include <string>

#include "ge/es_graph_builder.h"
#include "register/register_custom_pass.h"

using namespace ge;

// libgraph_base.so 导出符号的最小声明（安装包未公开 ge_local_context.h，
// 仅用于 UT 注入/清理 graph option，签名与导出符号一致）
namespace ge {
class GEThreadLocalContext {
public:
    void SetGraphOption(std::map<std::string, std::string> optionsMap);
};
GEThreadLocalContext& GetThreadLocalContext();
} // namespace ge

namespace {

// RAII：用例结束清空注入的 option，恢复全进程"未设置"默认态
struct GraphOptionGuard {
    ~GraphOptionGuard() { ge::GetThreadLocalContext().SetGraphOption({}); }
};

void SetQuantBiasOptimizeOption(const std::string& value)
{
    ge::GetThreadLocalContext().SetGraphOption({{"ge.experiment.quant_bias_optimize", value}});
}

constexpr const char* const kSwitchAttr = "quant_bias_optimize_switch";

GNode BuildQuantBiasOptimizationNode(Graph& graph, const std::string& name)
{
    std::vector<ge::es::CompliantNodeBuilder::IrInputDef> inputDefs = {
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""},
        {"filter", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}};
    std::vector<ge::es::CompliantNodeBuilder::IrOutputDef> outputDefs = {
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    GNode node = ge::es::CompliantNodeBuilder(&graph)
                     .OpType("QuantBiasOptimization")
                     .Name(name.c_str())
                     .IrDefInputs(inputDefs)
                     .IrDefOutputs(outputDefs)
                     .Build();
    return node;
}

GNode BuildReluNode(Graph& graph, const std::string& name)
{
    std::vector<ge::es::CompliantNodeBuilder::IrInputDef> inputDefs = {
        {"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}};
    std::vector<ge::es::CompliantNodeBuilder::IrOutputDef> outputDefs = {
        {"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    GNode node = ge::es::CompliantNodeBuilder(&graph)
                     .OpType("Relu")
                     .Name(name.c_str())
                     .IrDefInputs(inputDefs)
                     .IrDefOutputs(outputDefs)
                     .Build();
    return node;
}

bool HasSwitchAttr(const GNode& node, bool& value)
{
    bool attrValue = true;
    if (const_cast<GNode&>(node).GetAttr(AscendString(kSwitchAttr), attrValue) != GRAPH_SUCCESS) {
        return false;
    }
    value = attrValue;
    return true;
}

GNode* FindNodeByName(GraphPtr& graph, const std::string& name)
{
    static GNode cached;
    for (const auto& node : graph->GetDirectNode()) {
        AscendString nodeName;
        if (node.GetName(nodeName) == GRAPH_SUCCESS && nodeName.GetString() != nullptr &&
            std::string(nodeName.GetString()) == name) {
            cached = node;
            return &cached;
        }
    }
    return nullptr;
}
} // namespace

class ZQuantBiasOptimizeSwitchFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}

    GraphPtr BuildGraphWithOptimizationNodes(const std::string& graphName, int32_t optimizationNodeNum,
                                             int32_t otherNodeNum)
    {
        auto graph = std::make_shared<Graph>(graphName.c_str());
        for (int32_t i = 0; i < optimizationNodeNum; ++i) {
            (void)BuildQuantBiasOptimizationNode(*graph, "qbo_" + std::to_string(i));
        }
        for (int32_t i = 0; i < otherNodeNum; ++i) {
            (void)BuildReluNode(*graph, "relu_" + std::to_string(i));
        }
        return graph;
    }

    Status RunPass(GraphPtr& graph)
    {
        ops::ZQuantBiasOptimizeSwitchFusionPass pass;
        CustomPassContext passContext;
        passContext.SetPassName("ZQuantBiasOptimizeSwitchFusionPass");
        return pass.Run(graph, passContext);
    }
};

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, SwitchOffSetsAttrOnOptimizationNode)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("false");
    auto graph = BuildGraphWithOptimizationNodes("switch_off", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    GNode* node = FindNodeByName(graph, "qbo_0");
    ASSERT_NE(node, nullptr);
    bool attrValue = true;
    ASSERT_TRUE(HasSwitchAttr(*node, attrValue));
    EXPECT_FALSE(attrValue);
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, SwitchOnNotChanged)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("true");
    auto graph = BuildGraphWithOptimizationNodes("switch_on", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    GNode* node = FindNodeByName(graph, "qbo_0");
    ASSERT_NE(node, nullptr);
    bool attrValue = true;
    EXPECT_FALSE(HasSwitchAttr(*node, attrValue));
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, OptionNotSetNotChanged)
{
    GraphOptionGuard guard;
    auto graph = BuildGraphWithOptimizationNodes("option_not_set", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    GNode* node = FindNodeByName(graph, "qbo_0");
    ASSERT_NE(node, nullptr);
    bool attrValue = true;
    EXPECT_FALSE(HasSwitchAttr(*node, attrValue));
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, OptionValueOneTreatedAsOn)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("1");
    auto graph = BuildGraphWithOptimizationNodes("value_one", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, OptionValueCaseInsensitive)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("TRUE");
    auto graph = BuildGraphWithOptimizationNodes("value_upper", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    SetQuantBiasOptimizeOption("False");
    auto graph2 = BuildGraphWithOptimizationNodes("value_mixed", 1, 0);
    EXPECT_EQ(RunPass(graph2), SUCCESS);
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, OptionValueZeroTreatedAsOff)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("0");
    auto graph = BuildGraphWithOptimizationNodes("value_zero", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    GNode* node = FindNodeByName(graph, "qbo_0");
    ASSERT_NE(node, nullptr);
    bool attrValue = true;
    ASSERT_TRUE(HasSwitchAttr(*node, attrValue));
    EXPECT_FALSE(attrValue);
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, OptionValueInvalidTreatedAsOn)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("yes");
    auto graph = BuildGraphWithOptimizationNodes("value_invalid", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    GNode* node = FindNodeByName(graph, "qbo_0");
    ASSERT_NE(node, nullptr);
    bool attrValue = true;
    EXPECT_FALSE(HasSwitchAttr(*node, attrValue));
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, SwitchOffNoMatchNodeNotChanged)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("false");
    auto graph = BuildGraphWithOptimizationNodes("no_match", 0, 2);
    EXPECT_EQ(RunPass(graph), SUCCESS);
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, SwitchOffMultipleNodesAndTypeFilter)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("false");
    auto graph = BuildGraphWithOptimizationNodes("multi_nodes", 2, 2);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    for (const std::string& name : {"qbo_0", "qbo_1"}) {
        GNode* node = FindNodeByName(graph, name);
        ASSERT_NE(node, nullptr) << name;
        bool attrValue = true;
        ASSERT_TRUE(HasSwitchAttr(*node, attrValue)) << name;
        EXPECT_FALSE(attrValue) << name;
    }
    for (const std::string& name : {"relu_0", "relu_1"}) {
        GNode* node = FindNodeByName(graph, name);
        ASSERT_NE(node, nullptr) << name;
        bool attrValue = true;
        EXPECT_FALSE(HasSwitchAttr(*node, attrValue)) << name;
    }
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, ReentrantRunTwice)
{
    GraphOptionGuard guard;
    SetQuantBiasOptimizeOption("false");
    auto graph = BuildGraphWithOptimizationNodes("reentrant", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    EXPECT_EQ(RunPass(graph), SUCCESS);
    GNode* node = FindNodeByName(graph, "qbo_0");
    ASSERT_NE(node, nullptr);
    bool attrValue = true;
    ASSERT_TRUE(HasSwitchAttr(*node, attrValue));
    EXPECT_FALSE(attrValue);
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, NullGraphFailed)
{
    GraphPtr nullGraph = nullptr;
    EXPECT_EQ(RunPass(nullGraph), GRAPH_FAILED);
}

TEST_F(ZQuantBiasOptimizeSwitchFusionPassTest, OptionRestoreAfterGuard)
{
    {
        GraphOptionGuard guard;
        SetQuantBiasOptimizeOption("false");
        auto graph = BuildGraphWithOptimizationNodes("guard_scope", 1, 0);
        EXPECT_EQ(RunPass(graph), SUCCESS);
    }
    auto graph = BuildGraphWithOptimizationNodes("after_guard", 1, 0);
    EXPECT_EQ(RunPass(graph), SUCCESS);
}
