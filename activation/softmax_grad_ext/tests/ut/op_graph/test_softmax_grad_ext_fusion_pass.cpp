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
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "../../../op_graph/fusion_pass/softmax_grad_ext_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace es;
using namespace ops;

namespace {
const int32_t kVariantV1 = -1;
const int32_t kExpectedNodeCount = 6; // 3 Data + 1 Const(axes) + 1 SoftmaxGradExt + 1 NetOutput

void SetOutDesc(const EsTensorHolder& holder, DataType dtype, const vector<int64_t>& dims)
{
    TensorDesc desc;
    holder.GetProducer()->GetOutputDesc(0, desc);
    desc.SetDataType(dtype);
    desc.SetShape(ge::Shape(dims));
    holder.GetProducer()->UpdateOutputDesc(0, desc);
}

void SetInDesc(const GNode& node, int32_t idx, DataType dtype, const vector<int64_t>& dims)
{
    TensorDesc desc;
    node.GetInputDesc(idx, desc);
    desc.SetDataType(dtype);
    desc.SetShape(ge::Shape(dims));
    const_cast<GNode&>(node).UpdateInputDesc(idx, desc);
}

vector<int64_t> ReduceShape(const vector<int64_t>& dims, int64_t axis, bool keepDims)
{
    int64_t rank = static_cast<int64_t>(dims.size());
    int64_t a = axis < 0 ? axis + rank : axis;
    vector<int64_t> out;
    for (int64_t i = 0; i < rank; ++i) {
        if (i == a) {
            if (keepDims) {
                out.push_back(1);
            }
        } else {
            out.push_back(dims[i]);
        }
    }
    return out;
}

EsTensorHolder BuildBinaryNode(EsGraphBuilder& builder, const EsTensorHolder& in0, const EsTensorHolder& in1,
                               const char* opType)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(opType)
                     .IrDefInputsV2({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                     {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *in0.GetProducer(), in0.GetProducerOutIndex(), node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *in1.GetProducer(), in1.GetProducerOutIndex(), node, 1);
    return EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

EsTensorHolder BuildReduceSum(EsGraphBuilder& builder, const EsTensorHolder& in0, const EsTensorHolder& axes,
                              bool keepDims)
{
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = CompliantNodeBuilder(graph)
                     .OpType("ReduceSum")
                     .Name("ReduceSum")
                     .IrDefInputsV2({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                     {"axes", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .IrDefAttrsV2({{"keep_dims", CompliantNodeBuilder::kEsAttrOptional, "Bool", CreateFrom(keepDims)},
                                    {"noop_with_empty_axes", CompliantNodeBuilder::kEsAttrOptional, "Bool",
                                     CreateFrom(true)}})
                     .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *in0.GetProducer(), in0.GetProducerOutIndex(), node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *axes.GetProducer(), axes.GetProducerOutIndex(), node, 1);
    return EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

struct BuiltGraph {
    shared_ptr<Graph> graph;
};

// Build the softmax backward graph and manually set all tensor descs (InferShapeForTest equivalent).
// The op_graph UT environment does not invoke IMPL_OP_INFERSHAPE, so descs must be set manually before
// running the pass. variant == kVariantV1 builds the v1 pattern, otherwise one of the 4 v2 variants.
BuiltGraph BuildSoftmaxGradGraph(DataType dtype, const vector<int64_t>& dims, int64_t axis, bool keepDims,
                                 int32_t variant)
{
    EsGraphBuilder builder("softmax_grad_ext_fusion_test");
    auto grad = builder.CreateInput(0, "grad", dtype, FORMAT_ND, dims);
    auto x1 = builder.CreateInput(1, "x1", dtype, FORMAT_ND, dims);
    auto x2 = builder.CreateInput(2, "x2", dtype, FORMAT_ND, dims);
    SetOutDesc(grad, dtype, dims);
    SetOutDesc(x1, dtype, dims);
    SetOutDesc(x2, dtype, dims);

    auto mul = BuildBinaryNode(builder, grad, x1, "Mul");
    auto axes = builder.CreateConst(std::vector<int64_t>{axis}, {1});
    auto sum = BuildReduceSum(builder, mul, axes, keepDims);
    auto sub = BuildBinaryNode(builder, grad, sum, "Sub");

    EsTensorHolder mul1;
    EsTensorHolder mulGrad;
    if (variant == kVariantV1) {
        mul1 = BuildBinaryNode(builder, x2, x1, "Mul");
        mulGrad = BuildBinaryNode(builder, mul1, sub, "Mul");
    } else {
        switch (variant) {
            case 0:
                mul1 = BuildBinaryNode(builder, x1, sub, "Mul");
                mulGrad = BuildBinaryNode(builder, mul1, x2, "Mul");
                break;
            case 1:
                mul1 = BuildBinaryNode(builder, sub, x1, "Mul");
                mulGrad = BuildBinaryNode(builder, mul1, x2, "Mul");
                break;
            case 2:
                mul1 = BuildBinaryNode(builder, x1, sub, "Mul");
                mulGrad = BuildBinaryNode(builder, x2, mul1, "Mul");
                break;
            default:
                mul1 = BuildBinaryNode(builder, sub, x1, "Mul");
                mulGrad = BuildBinaryNode(builder, x2, mul1, "Mul");
                break;
        }
    }

    // InferShapeForTest: manually set all node descs so the pattern matcher and fusion can proceed.
    const vector<int64_t> reduced = ReduceShape(dims, axis, keepDims);
    SetInDesc(*mul.GetProducer(), 0, dtype, dims);
    SetInDesc(*mul.GetProducer(), 1, dtype, dims);
    SetOutDesc(mul, dtype, dims);
    SetInDesc(*sum.GetProducer(), 0, dtype, dims);
    SetInDesc(*sum.GetProducer(), 1, DT_INT64, {1});
    SetOutDesc(sum, dtype, reduced);
    SetInDesc(*sub.GetProducer(), 0, dtype, dims);
    SetInDesc(*sub.GetProducer(), 1, dtype, reduced);
    SetOutDesc(sub, dtype, dims);
    SetInDesc(*mul1.GetProducer(), 0, dtype, dims);
    SetInDesc(*mul1.GetProducer(), 1, dtype, dims);
    SetOutDesc(mul1, dtype, dims);
    SetInDesc(*mulGrad.GetProducer(), 0, dtype, dims);
    SetInDesc(*mulGrad.GetProducer(), 1, dtype, dims);
    SetOutDesc(mulGrad, dtype, dims);

    BuiltGraph ret;
    ret.graph = builder.BuildAndReset({mulGrad});
    return ret;
}

void SetPlatform(const string& soc)
{
    PlatformInfo platformInfo;
    OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = soc;
    optiCompilationInfo.soc_version = soc;
    PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}
} // namespace

class SoftmaxGradExtFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() { SetPlatform("Ascend950"); }
    void SetUp() override { SetPlatform("Ascend950"); }

    // Check SoftmaxGradExt input dtype and shape size match expectations (from PR).
    bool IsSoftmaxGradExtInputRight(GNode& node, const vector<int64_t>& dims, DataType dtype)
    {
        TensorDesc input0Desc;
        TensorDesc input1Desc;
        TensorDesc input2Desc;
        node.GetInputDesc(0, input0Desc);
        node.GetInputDesc(1, input1Desc);
        node.GetInputDesc(2, input2Desc);
        if (input0Desc.GetDataType() != dtype || input1Desc.GetDataType() != dtype ||
            input2Desc.GetDataType() != dtype) {
            return false;
        }
        int64_t expectedSize = 1;
        for (auto d : dims) { expectedSize *= d; }
        if (input0Desc.GetShape().GetShapeSize() != expectedSize ||
            input1Desc.GetShape().GetShapeSize() != expectedSize ||
            input2Desc.GetShape().GetShapeSize() != expectedSize) {
            return false;
        }
        return true;
    }

    // Verify the graph contains one SoftmaxGradExt node with correct attrs, input mapping, input
    // dtype/shape, node_count == 5 (3 Data + 1 SoftmaxGradExt + 1 NetOutput), and no residual ops.
    void ExpectFused(const shared_ptr<Graph>& graph, int64_t axis, bool keepDims, DataType dtype,
                     const vector<int64_t>& dims)
    {
        bool found = false;
        int32_t nodeCount = 0;
        int32_t mulSubReduceCount = 0;
        for (auto node : graph->GetAllNodes()) {
            nodeCount++;
            AscendString type;
            node.GetType(type);
            if (type == "Mul" || type == "Sub" || type == "ReduceSum") {
                mulSubReduceCount++;
            }
            if (type == "SoftmaxGradExt") {
                found = true;
                int64_t axesAttr = 1;
                bool keepDimsAttr = true;
                if (node.GetAttr(AscendString("axes"), axesAttr) != GRAPH_SUCCESS) {
                    axesAttr = 1; // IR default
                }
                if (node.GetAttr(AscendString("keep_dims"), keepDimsAttr) != GRAPH_SUCCESS) {
                    keepDimsAttr = true; // IR default
                }
                EXPECT_EQ(axesAttr, axis);
                EXPECT_EQ(keepDimsAttr, keepDims);
                // Verify input mapping: input0=grad, input1=x1, input2=x2.
                for (int32_t i = 0; i < 3; ++i) {
                    auto src = node.GetInDataNodesAndPortIndexs(i);
                    AscendString srcName;
                    src.first->GetName(srcName);
                    std::string expected = (i == 0) ? "grad" : (i == 1) ? "x1" : "x2";
                    std::string actual = srcName.GetString();
                    EXPECT_NE(actual.find(expected), std::string::npos)
                        << "input " << i << " expected " << expected << " got " << actual;
                }
                EXPECT_TRUE(IsSoftmaxGradExtInputRight(node, dims, dtype));
            }
        }
        EXPECT_TRUE(found);
        EXPECT_EQ(mulSubReduceCount, 0);
        EXPECT_EQ(nodeCount, kExpectedNodeCount); // 3 Data + 1 SoftmaxGradExt + 1 NetOutput
    }
};

// ---------------- SoftmaxGradExtFusionPass (v1) ----------------

TEST_F(SoftmaxGradExtFusionPassTest, v1_fp16_axis_neg1_keepdims_true_success)
{
    vector<int64_t> dims{2, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, kVariantV1);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v1_test1");
    CustomPassContext ctx;
    SoftmaxGradExtFusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), SUCCESS);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v1_test1");
    ExpectFused(built.graph, -1, true, DT_FLOAT16, dims);
}

TEST_F(SoftmaxGradExtFusionPassTest, v1_fp32_axis1_keepdims_false_success)
{
    vector<int64_t> dims{1, 64, 256};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT, dims, 1, false, kVariantV1);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v1_test2");
    CustomPassContext ctx;
    SoftmaxGradExtFusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), SUCCESS);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v1_test2");
    ExpectFused(built.graph, 1, false, DT_FLOAT, dims);
}

TEST_F(SoftmaxGradExtFusionPassTest, v1_unknown_shape_not_changed)
{
    vector<int64_t> dims{-1, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, kVariantV1);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v1_test3");
    CustomPassContext ctx;
    SoftmaxGradExtFusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), GRAPH_NOT_CHANGED);
}

TEST_F(SoftmaxGradExtFusionPassTest, v1_unsupported_platform_not_changed)
{
    SetPlatform("Ascend910_93");
    vector<int64_t> dims{2, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, kVariantV1);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v1_test4");
    CustomPassContext ctx;
    SoftmaxGradExtFusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), GRAPH_NOT_CHANGED);
}

// ---------------- SoftmaxGradExtV2FusionPass (4 variants) ----------------

TEST_F(SoftmaxGradExtFusionPassTest, v2_variant0_success)
{
    vector<int64_t> dims{2, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, 0);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test1");
    CustomPassContext ctx;
    SoftmaxGradExtV2FusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), SUCCESS);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test1");
    ExpectFused(built.graph, -1, true, DT_FLOAT16, dims);
}

TEST_F(SoftmaxGradExtFusionPassTest, v2_variant1_success)
{
    vector<int64_t> dims{1, 64, 256};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, 1, true, 1);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test2");
    CustomPassContext ctx;
    SoftmaxGradExtV2FusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), SUCCESS);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test2");
    ExpectFused(built.graph, 1, true, DT_FLOAT16, dims);
}

TEST_F(SoftmaxGradExtFusionPassTest, v2_variant2_success)
{
    vector<int64_t> dims{2, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT, dims, -1, false, 2);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test3");
    CustomPassContext ctx;
    SoftmaxGradExtV2FusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), SUCCESS);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test3");
    ExpectFused(built.graph, -1, false, DT_FLOAT, dims);
}

TEST_F(SoftmaxGradExtFusionPassTest, v2_variant3_success)
{
    vector<int64_t> dims{1, 64, 256};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, 2, true, 3);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test4");
    CustomPassContext ctx;
    SoftmaxGradExtV2FusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), SUCCESS);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_afterpass_graph_for_softmax_grad_ext_v2_test4");
    ExpectFused(built.graph, 2, true, DT_FLOAT16, dims);
}

TEST_F(SoftmaxGradExtFusionPassTest, v2_unknown_shape_not_changed)
{
    vector<int64_t> dims{-1, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, 0);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test5");
    CustomPassContext ctx;
    SoftmaxGradExtV2FusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), GRAPH_NOT_CHANGED);
}

TEST_F(SoftmaxGradExtFusionPassTest, v2_unsupported_platform_not_changed)
{
    SetPlatform("Ascend910_93");
    vector<int64_t> dims{2, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, 0);
    built.graph->DumpToFile(Graph::DumpFormat::kOnnx, "dump_graph_for_softmax_grad_ext_v2_test6");
    CustomPassContext ctx;
    SoftmaxGradExtV2FusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), GRAPH_NOT_CHANGED);
}

// v1 pattern must not match a v2 graph (mul1 = Mul(x1, sub)) and vice versa.
TEST_F(SoftmaxGradExtFusionPassTest, v1_pass_does_not_match_v2_graph)
{
    vector<int64_t> dims{2, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, 0);
    CustomPassContext ctx;
    SoftmaxGradExtFusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), GRAPH_NOT_CHANGED);
}

// v2 patterns must not match a v1 graph (mul1 = Mul(x2, x1), mulGrad = Mul(mul1, sub)).
TEST_F(SoftmaxGradExtFusionPassTest, v2_pass_does_not_match_v1_graph)
{
    vector<int64_t> dims{2, 32, 128};
    auto built = BuildSoftmaxGradGraph(DT_FLOAT16, dims, -1, true, kVariantV1);
    CustomPassContext ctx;
    SoftmaxGradExtV2FusionPass pass;
    EXPECT_EQ(pass.Run(built.graph, ctx), GRAPH_NOT_CHANGED);
}
