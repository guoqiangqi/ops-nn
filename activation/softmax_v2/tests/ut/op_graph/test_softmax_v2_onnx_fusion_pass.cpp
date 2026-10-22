/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use it in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT ANY KIND OF EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/softmax_v2_onnx_fusion_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace es;
using namespace ops;

#if defined(CANN_MAJOR) && defined(CANN_MINOR)
#define NN_UT_HAS_V2_IR_API ((CANN_MAJOR > 9) || (CANN_MAJOR == 9 && CANN_MINOR >= 1))
#else
#define NN_UT_HAS_V2_IR_API 0
#endif

void SetPlatform(const string& soc, int32_t npu_arch = 3510)
{
    PlatformInfoManager::Instance().platform_infos_map_.clear();
    PlatformInfoManager::Instance().platform_infos_map_[soc] = PlatformInfo();

    PlatFormInfos platform_infos;
    (void)platform_infos.Init();
    std::map<std::string, std::string> version_res;
    version_res["NpuArch"] = std::to_string(npu_arch);
    version_res["Short_SoC_version"] = soc;
    platform_infos.SetPlatformRes("version", version_res);
    OptionalInfos optional_infos;
    (void)optional_infos.Init();
    optional_infos.SetSocVersion(soc);
    PlatformInfoManager::Instance().platform_infos_map_[soc] = platform_infos;
}

class ASoftmaxFusionPassTest : public testing::Test {
protected:
    // 独立设置平台，避免依赖其他测试留下的全局状态
    void SetUp() override { SetPlatform("Ascend950", 3510); }

    std::shared_ptr<Graph> BuildSoftmaxV2Graph(DataType dtype, const vector<int64_t>& dims, int64_t axis,
                                               int32_t need_fusion)
    {
        EsGraphBuilder graph_builder("asoftmax_fusion_test");
        auto x = graph_builder.CreateInput(0, "x", dtype, FORMAT_ND, dims);
        auto* graph = graph_builder.GetCGraphBuilder()->GetGraph();

        TensorDesc x_out_desc;
        x.GetProducer()->GetOutputDesc(0, x_out_desc);
        x_out_desc.SetDataType(dtype);
        x_out_desc.SetShape(Shape(dims));
        x.GetProducer()->UpdateOutputDesc(0, x_out_desc);

#if NN_UT_HAS_V2_IR_API
        GNode softmax_node = CompliantNodeBuilder(graph)
                                 .OpType("SoftmaxV2")
                                 .Name("SoftmaxV2")
                                 .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                 .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                 .IrDefAttrs({{"axes", CompliantNodeBuilder::kEsAttrOptional, "ListInt",
                                                 CreateFrom(vector<int64_t>{axis})},
                                                {"half_to_float", CompliantNodeBuilder::kEsAttrOptional, "Bool",
                                                 CreateFrom(false)},
                                                {"need_fusion", CompliantNodeBuilder::kEsAttrOptional, "Int64",
                                                 CreateFrom(static_cast<int64_t>(need_fusion))}})
                                 .Build();
#else
        GNode softmax_node = CompliantNodeBuilder(graph)
                                 .OpType("SoftmaxV2")
                                 .Name("SoftmaxV2")
                                 .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                                 .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                                 .IrDefAttrs({{"axes", CompliantNodeBuilder::kEsAttrOptional, "ListInt",
                                               CreateFrom(vector<int64_t>{axis})},
                                              {"half_to_float", CompliantNodeBuilder::kEsAttrOptional, "Bool",
                                               CreateFrom(false)},
                                               {"need_fusion", CompliantNodeBuilder::kEsAttrOptional, "Int64",
                                                CreateFrom(static_cast<int64_t>(need_fusion))}})
                                 .Build();
#endif
        AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), softmax_node, 0);

        TensorDesc softmax_input_desc;
        softmax_input_desc.SetDataType(dtype);
        softmax_input_desc.SetShape(Shape(dims));
        softmax_node.UpdateInputDesc(0, softmax_input_desc);

        TensorDesc y_desc;
        y_desc.SetDataType(dtype);
        y_desc.SetShape(Shape(dims));
        softmax_node.UpdateOutputDesc(0, y_desc);

        auto* y_holder = graph_builder.GetCGraphBuilder()->GetTensorHolderFromNode(softmax_node, 0);
        return graph_builder.BuildAndReset({EsTensorHolder(y_holder)});
    }

    bool HasReshapeNode(const std::shared_ptr<Graph>& graph)
    {
        for (auto node : graph->GetAllNodes()) {
            AscendString type;
            node.GetType(type);
            if (type == "Reshape") {
                return true;
            }
        }
        return false;
    }
};

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_pattern_test)
{
    ops::ASoftmaxFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0);
}

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_float_success)
{
    auto graph = BuildSoftmaxV2Graph(DT_FLOAT, {2, 3, 4}, 1, 1);
    CustomPassContext pass_context;
    ops::ASoftmaxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(HasReshapeNode(graph), true);
}

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_float16_success)
{
    auto graph = BuildSoftmaxV2Graph(DT_FLOAT16, {2, 3, 4, 5}, 1, 1);
    CustomPassContext pass_context;
    ops::ASoftmaxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(HasReshapeNode(graph), true);
}

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_whitelist_skip)
{
    auto graph = BuildSoftmaxV2Graph(DT_FLOAT, {1000, 5, 64, 64}, 1, 1);
    CustomPassContext pass_context;
    ops::ASoftmaxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(HasReshapeNode(graph), false);
}

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_last_axis_skip)
{
    auto graph = BuildSoftmaxV2Graph(DT_FLOAT, {2, 3, 4}, 2, 1);
    CustomPassContext pass_context;
    ops::ASoftmaxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(HasReshapeNode(graph), false);
}

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_no_need_fusion_skip)
{
    auto graph = BuildSoftmaxV2Graph(DT_FLOAT, {2, 3, 4}, 1, 0);
    CustomPassContext pass_context;
    ops::ASoftmaxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(HasReshapeNode(graph), false);
}

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_2d_skip)
{
    auto graph = BuildSoftmaxV2Graph(DT_FLOAT, {2, 3}, 0, 1);
    CustomPassContext pass_context;
    ops::ASoftmaxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(HasReshapeNode(graph), false);
}

TEST_F(ASoftmaxFusionPassTest, asoftmax_fusion_negative_axis_success)
{
    auto graph = BuildSoftmaxV2Graph(DT_FLOAT, {2, 3, 4, 5}, -2, 1);
    CustomPassContext pass_context;
    ops::ASoftmaxFusionPass pass;
    Status status = pass.Run(graph, pass_context);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_EQ(HasReshapeNode(graph), true);
}
