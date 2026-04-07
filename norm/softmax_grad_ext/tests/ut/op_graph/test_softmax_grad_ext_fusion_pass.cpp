/*
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "../../../../op_graph/fusion_pass/softmax_grad_ext_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

class SoftmaxGradExtFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiCompilationInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiCompilationInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    }

    bool IsSoftmaxGradExtInputRight(GNode& node, Shape& shape, DataType dtype)
    {
        TensorDesc input0_desc;
        TensorDesc input1_desc;
        TensorDesc input2_desc;

        node.GetInputDesc(0, input0_desc);
        node.GetInputDesc(1, input1_desc);
        node.GetInputDesc(2, input2_desc);

        if (input0_desc.GetDataType() != dtype ||
            input1_desc.GetDataType() != dtype ||
            input2_desc.GetDataType() != dtype) {
            return false;
        }

        if (input0_desc.GetShape().GetShapeSize() != shape.GetShapeSize() ||
            input1_desc.GetShape().GetShapeSize() != shape.GetShapeSize() ||
            input2_desc.GetShape().GetShapeSize() != shape.GetShapeSize()) {
            return false;
        }
        return true;
    }
};

// Test SoftmaxGradExtFusionPass
TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_fusion_fp16_OK)
{
    std::vector<int64_t> dims{2, 32, 128};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT16, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(input2, input1);
    auto mulGrad = es::Mul(mul1, sub);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_test1");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_test1");

    bool findSoftmaxGradExt = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "SoftmaxGradExt" && IsSoftmaxGradExtInputRight(node, shape, DT_FLOAT16)) {
            findSoftmaxGradExt = true;
        }
    }
    EXPECT_EQ(findSoftmaxGradExt, true);
    EXPECT_EQ(node_count, 4); // 3 inputs + 1 SoftmaxGradExt
}

TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_fusion_fp32_OK)
{
    std::vector<int64_t> dims{1, 64, 256};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(input2, input1);
    auto mulGrad = es::Mul(mul1, sub);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_test2");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_test2");

    bool findSoftmaxGradExt = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "SoftmaxGradExt" && IsSoftmaxGradExtInputRight(node, shape, DT_FLOAT)) {
            findSoftmaxGradExt = true;
        }
    }
    EXPECT_EQ(findSoftmaxGradExt, true);
    EXPECT_EQ(node_count, 4);
}

TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_fusion_unknown_shape_Fail)
{
    std::vector<int64_t> dims{-1, 32, 128};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT16, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(input2, input1);
    auto mulGrad = es::Mul(mul1, sub);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_test3");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtFusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// Test SoftmaxGradExtV2FusionPass
TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_v2_fusion_variant0_OK)
{
    std::vector<int64_t> dims{2, 32, 128};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_v2_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT16, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(input1, sub);
    auto mulGrad = es::Mul(mul1, input2);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test1");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtV2FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test1");

    bool findSoftmaxGradExt = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "SoftmaxGradExt" && IsSoftmaxGradExtInputRight(node, shape, DT_FLOAT16)) {
            findSoftmaxGradExt = true;
        }
    }
    EXPECT_EQ(findSoftmaxGradExt, true);
    EXPECT_EQ(node_count, 4);
}

TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_v2_fusion_variant1_OK)
{
    std::vector<int64_t> dims{1, 64, 256};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_v2_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT16, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(sub, input1);
    auto mulGrad = es::Mul(mul1, input2);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test2");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtV2FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test2");

    bool findSoftmaxGradExt = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "SoftmaxGradExt" && IsSoftmaxGradExtInputRight(node, shape, DT_FLOAT16)) {
            findSoftmaxGradExt = true;
        }
    }
    EXPECT_EQ(findSoftmaxGradExt, true);
    EXPECT_EQ(node_count, 4);
}

TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_v2_fusion_variant2_OK)
{
    std::vector<int64_t> dims{2, 32, 128};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_v2_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT16, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(input1, sub);
    auto mulGrad = es::Mul(input2, mul1);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test3");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtV2FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test3");

    bool findSoftmaxGradExt = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "SoftmaxGradExt" && IsSoftmaxGradExtInputRight(node, shape, DT_FLOAT16)) {
            findSoftmaxGradExt = true;
        }
    }
    EXPECT_EQ(findSoftmaxGradExt, true);
    EXPECT_EQ(node_count, 4);
}

TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_v2_fusion_variant3_OK)
{
    std::vector<int64_t> dims{1, 64, 256};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_v2_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT16, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(sub, input1);
    auto mulGrad = es::Mul(input2, mul1);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test4");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtV2FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, SUCCESS);
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test4");

    bool findSoftmaxGradExt = false;
    int node_count = 0;
    for (auto node : graph->GetAllNodes()) {
        node_count++;
        AscendString type;
        node.GetType(type);
        if (type == "SoftmaxGradExt" && IsSoftmaxGradExtInputRight(node, shape, DT_FLOAT16)) {
            findSoftmaxGradExt = true;
        }
    }
    EXPECT_EQ(findSoftmaxGradExt, true);
    EXPECT_EQ(node_count, 4);
}

TEST_F(SoftmaxGradExtFusionPassTest, softmax_grad_ext_v2_fusion_unknown_shape_Fail)
{
    std::vector<int64_t> dims{-1, 32, 128};
    Shape shape(dims);

    auto graph_builder = es::EsGraphBuilder("softmax_grad_ext_v2_fusion_test");
    auto input0 = graph_builder.CreateInput(0, "input0", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input1 = graph_builder.CreateInput(1, "input1", DT_FLOAT16, FORMAT_ND, shape.GetDims());
    auto input2 = graph_builder.CreateInput(2, "input2", DT_FLOAT16, FORMAT_ND, shape.GetDims());

    auto mul = es::Mul(input0, input1);
    auto sum = es::ReduceSum(mul, {-1}, true);
    auto sub = es::Sub(input0, sum);
    auto mul1 = es::Mul(input1, sub);
    auto mulGrad = es::Mul(mul1, input2);

    std::shared_ptr<Graph> graph = graph_builder.BuildAndReset({mulGrad});
    graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test5");
    CustomPassContext pass_contex;
    ops::SoftmaxGradExtV2FusionPass pass;
    Status status = pass.Run(graph, pass_contex);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}
