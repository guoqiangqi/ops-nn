/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <functional>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/dwconv2d_quant_process_fusion_pass.h"

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90000000U

using namespace ge;
using namespace es;
using namespace Ops;
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace test_conv_fusion_framework;

#define CONV_DEBUG false

namespace {
// 9.3.0 下 ge::GRAPH_NOT_CHANGED=1343242304，基类头 CONV_NOT_CHANGED(53608649) 为旧值，勿用
const Status kConvNotChanged = ge::GRAPH_NOT_CHANGED;

// NCHW：C 为第 2 维；C0 边界 16 分别覆盖 bias optimize 与 quant rollback
const std::vector<int64_t> FMAP_SHAPE_BIAS_OPTIMIZE = {1, 20, 8, 8};
const std::vector<int64_t> FMAP_SHAPE_ROLLBACK = {1, 16, 8, 8};
// HWCN：N 轴为末轴，co = 末轴值 × groups
const std::vector<int64_t> FILTER_SHAPE_BIAS_OPTIMIZE = {1, 1, 8, 20};
const std::vector<int64_t> FILTER_SHAPE_ROLLBACK = {1, 1, 8, 16};
// NCDHW 5D：不在 AXIS map 且不可补维（DepthwiseConv2D 自构 config 注入）
const std::vector<int64_t> FILTER_SHAPE_5D = {3, 1, 8, 16, 16};

struct PadConfig : public NodeConfig {
    PadConfig()
    {
        name = "Pad";
        opType = "Pad";
        inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    }

    static PadConfig Basic(const std::string& nodeName, DataType dataType, Format format,
                           const std::vector<int64_t>& shape)
    {
        PadConfig config;
        config.SetName(nodeName)
            .AddInput(dataType, format, shape, nodeName + "_x")
            .AddOutput(dataType, format, shape, nodeName + "_y");
        return config;
    }
};

struct ConstConfig : public NodeConfig {
    ConstConfig()
    {
        name = "Const";
        opType = "Const";
        inputDefs = {};
        outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    }

    static ConstConfig Basic(const std::string& nodeName, DataType dataType, Format format,
                             const std::vector<int64_t>& shape)
    {
        ConstConfig config;
        config.SetName(nodeName).AddOutput(dataType, format, shape, nodeName + "_y");
        return config;
    }
};
} // namespace

// deq_scale 源规范化：框架 autoScale 默认建 Data 源，而基类 JudgeDeqscaleShape 依赖
// GetInputConstData（要求对端为带 value 的 Const，对齐真实网络的 Const 权重，同事 UT 的 CreateConst 同款做法）。
// 统一在 Run 前将 AscendDequant 的 deq_scale 源替换为带数据 Const；图中无 AscendDequant 时跳过。
void NormalizeDeqScaleSource(GraphPtr& graph)
{
    GNode dequantNode;
    bool found = false;
    for (auto& n : graph->GetDirectNode()) {
        AscendString type;
        if (n.GetType(type) == GRAPH_SUCCESS && type == "AscendDequant") {
            dequantNode = n;
            found = true;
            break;
        }
    }
    if (!found) {
        return;
    }
    auto scalePair = dequantNode.GetInDataNodesAndPortIndexs(1);
    if (scalePair.first != nullptr) {
        AscendString srcType;
        if (scalePair.first->GetType(srcType) != GRAPH_SUCCESS ||
            (srcType != "Data" && srcType != "RefData")) {
            return;  // 已是 Const 等合法源
        }
        FUSION_PASS_CHECK(graph->RemoveEdge(*scalePair.first, scalePair.second, dequantNode, 1) != GRAPH_SUCCESS,
                          OP_LOGW("NormalizeDeqScaleSource", "Remove auto scale edge failed."), return);
        if (scalePair.first->GetOutDataNodesAndPortIndexs(0).empty()) {
            FUSION_PASS_CHECK(graph->RemoveNode(*scalePair.first) != GRAPH_SUCCESS,
                              OP_LOGW("NormalizeDeqScaleSource", "Remove auto scale node failed."), return);
        }
    }
    ge::TensorDesc desc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_UINT64);
    ge::Tensor tensor(desc);
    uint64_t deqVal = 1;
    tensor.SetData(reinterpret_cast<const uint8_t*>(&deqVal), sizeof(deqVal));
    ge::AttrValue attrValue;
    (void)attrValue.SetAttrValue(tensor);
    ge::GNode constNode = es::CompliantNodeBuilder(graph.get())
                              .OpType("Const")
                              .Name("deq_scale_const")
                              .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .IrDefAttrs({{"value", es::CompliantNodeBuilder::kEsAttrOptional, "VT_TENSOR", attrValue}})
                              .InstanceOutputShape("y", std::vector<int64_t>{1})
                              .InstanceOutputDataType("y", ge::DT_UINT64)
                              .InstanceOutputFormat("y", ge::FORMAT_ND)
                              .Build();
    FUSION_PASS_CHECK(graph->AddDataEdge(constNode, 0, dequantNode, 1) != GRAPH_SUCCESS,
                      OP_LOGW("NormalizeDeqScaleSource", "Add deq_scale const edge failed."), return);
}

// 结构UT固定能力查询成功，不依赖真实AI Core算子库初始化。
// 生产pass仍使用功能基类的真实能力检查。
class DWConv2DQuantProcessFusionPassForUT : public DWConv2DQuantProcessFusionPass {
protected:
    bool CheckOpSupported(const ge::GNode&) const override
    {
        return true;
    }
};

class DWConv2DQuantProcessFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void TestTotalPass(const std::string& passName, GraphPtr& graph, Status expectRes)
    {
        CustomPassContext passContext;
        passContext.SetPassName(passName.c_str());
        DWConv2DQuantProcessFusionPassForUT pass;

        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_before").c_str()));
        }
        NormalizeDeqScaleSource(graph);
        auto res = pass.Run(graph, passContext);
        if (CONV_DEBUG) {
            graph->DumpToFile(Graph::DumpFormat::kOnnx, AscendString((passName + "_after").c_str()));
        }
        EXPECT_EQ(res, expectRes);
    }

    GNode GetFirstNodeByType(GraphPtr& graph, const std::string& opType)
    {
        GNode node;
        EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, opType, node));
        return node;
    }

    GNode GetDepthwiseNode(GraphPtr& graph)
    {
        GNode dwNode;
        EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "DepthwiseConv2D", dwNode));
        return dwNode;
    }
};

// ==========================================================================================
// Bias optimize: AscendQuant -> DepthwiseConv2D -> AscendDequant, C > 16, 无 bias 输入
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_bias_optimize_no_bias_success)
{
    TestGraph builder("dwconv2d_quant_bias_optimize_no_bias_success");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(
                         AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE),
                         true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_BIAS_OPTIMIZE,
                                                                      FILTER_SHAPE_BIAS_OPTIMIZE,
                                                                      FMAP_SHAPE_BIAS_OPTIMIZE),
                                         false, false, false)
                     .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN,
                                                             FILTER_SHAPE_BIAS_OPTIMIZE),
                              {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_BIAS_OPTIMIZE), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW,
                                                                  FMAP_SHAPE_BIAS_OPTIMIZE))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    EXPECT_TRUE(GraphChecker::HasNode(graph, "DepthwiseConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendDequant"));

    TestTotalPass("dwconv2d_quant_bias_optimize_no_bias_success", graph, SUCCESS);

    // bias optimize 保留量化链，插入 QuantBiasOptimization，无 bias 时补零 Const bias（co = HWCN N 轴 = 20）
    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantBiasOptimization"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 1);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 1);
    GNode biasConst;
    EXPECT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, "_quant_bias", biasConst));
    TensorDesc biasDesc;
    ASSERT_EQ(biasConst.GetOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), DT_INT32);
    EXPECT_EQ(biasDesc.GetShape().GetDim(0), 20);
    GNode fused = GetFirstNodeByType(graph, "QuantBiasOptimization");
    int64_t dstType = -1;
    EXPECT_EQ(fused.GetAttr(AscendString("dst_type"), dstType), GRAPH_SUCCESS);
    EXPECT_EQ(dstType, static_cast<int64_t>(DT_INT8));
    int64_t groups = 0;
    EXPECT_EQ(fused.GetAttr(AscendString("groups"), groups), GRAPH_SUCCESS);
    EXPECT_EQ(groups, 1);
    AscendString cubeOpType;
    EXPECT_EQ(fused.GetAttr(AscendString("cube_op_type"), cubeOpType), GRAPH_SUCCESS);
    EXPECT_EQ(std::string(cubeOpType.GetString()), "DepthwiseConv2D");
    bool comeFromConst = false;
    EXPECT_TRUE(GraphChecker::GetNodeBoolAttr(fused, "_is_come_from_const_op", comeFromConst));
    EXPECT_TRUE(comeFromConst);
    float offsetAttr = -1.0F;
    EXPECT_EQ(fused.GetAttr(AscendString("offset"), offsetAttr), GRAPH_SUCCESS);
    EXPECT_EQ(offsetAttr, 0.0F);
    AscendString socVersion;
    EXPECT_EQ(fused.GetAttr(AscendString("soc_version"), socVersion), GRAPH_SUCCESS);
    // quant offset 写入 conv offset_x
    GNode dwNode = GetDepthwiseNode(graph);
    int64_t offsetX = -1;
    EXPECT_EQ(dwNode.GetAttr(AscendString("offset_x"), offsetX), GRAPH_SUCCESS);
    EXPECT_EQ(offsetX, 0);
}

// ==========================================================================================
// Bias optimize: dw 已有 bias 输入，不创建 _quant_bias 常量
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_bias_optimize_with_bias_success)
{
    TestGraph builder("dwconv2d_quant_bias_optimize_with_bias_success");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(
                         AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE),
                         true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_BIAS_OPTIMIZE,
                                                                      FILTER_SHAPE_BIAS_OPTIMIZE,
                                                                      FMAP_SHAPE_BIAS_OPTIMIZE)
                                             .WithBias(DT_INT32, {20}),
                                         false, false, true)
                     .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN,
                                                             FILTER_SHAPE_BIAS_OPTIMIZE),
                              {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_BIAS_OPTIMIZE), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW,
                                                                  FMAP_SHAPE_BIAS_OPTIMIZE))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .SetOutput("AscendDequant")
                     .Build();

    TestTotalPass("dwconv2d_quant_bias_optimize_with_bias_success", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantBiasOptimization"));
    GNode biasConst;
    EXPECT_FALSE(GraphChecker::FindNodeByNameSuffix(graph, "_quant_bias", biasConst));

    GNode dwNode = GetDepthwiseNode(graph);
    std::string biasProducer;
    EXPECT_TRUE(GraphChecker::GetInputProducerType(dwNode, 2, biasProducer));
    EXPECT_EQ(biasProducer, "QuantBiasOptimization");
}

// ==========================================================================================
// Quant rollback: C <= 16, 无 bias 输入
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_rollback_no_bias_success)
{
    TestGraph builder("dwconv2d_quant_rollback_no_bias_success");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW,
                                                              FMAP_SHAPE_ROLLBACK),
                                     true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                      FMAP_SHAPE_ROLLBACK),
                                         false, false, false)
                     .AddNode(
                         AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                         {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    TestTotalPass("dwconv2d_quant_rollback_no_bias_success", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantWeightRollBack"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "QuantBiasRollBack"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 0);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 0);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendWeightQuant"), 0);

    GNode dwNode = GetDepthwiseNode(graph);
    std::string fmapProducer;
    EXPECT_TRUE(GraphChecker::GetInputProducerType(dwNode, 0, fmapProducer));
    EXPECT_EQ(fmapProducer, "Data");
    std::string filterProducer;
    EXPECT_TRUE(GraphChecker::GetInputProducerType(dwNode, 1, filterProducer));
    EXPECT_EQ(filterProducer, "QuantWeightRollBack");
    TensorDesc inDesc;
    ASSERT_EQ(dwNode.GetInputDesc(0, inDesc), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc.GetDataType(), DT_FLOAT16);
    ASSERT_EQ(dwNode.GetInputDesc(1, inDesc), GRAPH_SUCCESS);
    EXPECT_EQ(inDesc.GetDataType(), DT_FLOAT16);
    TensorDesc outDesc;
    ASSERT_EQ(dwNode.GetOutputDesc(0, outDesc), GRAPH_SUCCESS);
    EXPECT_EQ(outDesc.GetDataType(), DT_FLOAT16);

    GNode rollback = GetFirstNodeByType(graph, "QuantWeightRollBack");
    float scaleAttr = -1.0F;
    EXPECT_EQ(rollback.GetAttr(AscendString("scale"), scaleAttr), GRAPH_SUCCESS);
    EXPECT_EQ(scaleAttr, 1.0F);
    EXPECT_TRUE(GraphChecker::HasOutEdgeTo(rollback, 0, dwNode, 1));
}

// ==========================================================================================
// Quant rollback: 有 bias 输入，额外插入 QuantBiasRollBack
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_rollback_with_bias_success)
{
    TestGraph builder("dwconv2d_quant_rollback_with_bias_success");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW,
                                                              FMAP_SHAPE_ROLLBACK),
                                     true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                      FMAP_SHAPE_ROLLBACK)
                                             .WithBias(DT_INT32, {16}),
                                         false, false, true)
                     .AddNode(
                         AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                         {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    TestTotalPass("dwconv2d_quant_rollback_with_bias_success", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantWeightRollBack"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantBiasRollBack"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 0);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 0);

    GNode dwNode = GetDepthwiseNode(graph);
    std::string biasProducer;
    EXPECT_TRUE(GraphChecker::GetInputProducerType(dwNode, 2, biasProducer));
    EXPECT_EQ(biasProducer, "QuantBiasRollBack");
    GNode biasRollback = GetFirstNodeByType(graph, "QuantBiasRollBack");
    float scaleAttr = -1.0F;
    EXPECT_EQ(biasRollback.GetAttr(AscendString("scale"), scaleAttr), GRAPH_SUCCESS);
    EXPECT_EQ(scaleAttr, 1.0F);
}

// ==========================================================================================
// Quant rollback: AscendQuant -> Pad -> DepthwiseConv2D，Pad dtype 刷新为 FP16
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_rollback_with_pad_success)
{
    TestGraph builder("dwconv2d_quant_rollback_with_pad_success");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW,
                                                              FMAP_SHAPE_ROLLBACK),
                                     true)
                     .AddNode(PadConfig::Basic("Pad", DT_INT8, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK), {})
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                      FMAP_SHAPE_ROLLBACK),
                                         false, false, false)
                     .AddNode(
                         AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                         {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .Connect("AscendQuant", 0, "Pad", 0)
                     .Connect("Pad", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    TestTotalPass("dwconv2d_quant_rollback_with_pad_success", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantWeightRollBack"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 0);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 0);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Pad"));

    GNode pad = GetFirstNodeByType(graph, "Pad");
    TensorDesc padInDesc;
    ASSERT_EQ(pad.GetInputDesc(0, padInDesc), GRAPH_SUCCESS);
    EXPECT_EQ(padInDesc.GetDataType(), DT_FLOAT16);
    TensorDesc padOutDesc;
    ASSERT_EQ(pad.GetOutputDesc(0, padOutDesc), GRAPH_SUCCESS);
    EXPECT_EQ(padOutDesc.GetDataType(), DT_FLOAT16);
}

// ==========================================================================================
// Bias optimize with Pad: pattern1（Quant -> Pad -> DepthwiseConv2D -> Dequant）命中 bias optimize 分支
// 主干不触碰 Pad：Pad dtype 保持原样（对照 rollback_with_pad 的 FP16 回退）
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_bias_optimize_with_pad_success)
{
    TestGraph builder("dwconv2d_quant_bias_optimize_with_pad_success");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(
                         AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE),
                         true)
                     .AddNode(PadConfig::Basic("Pad", DT_INT8, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE), {})
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_BIAS_OPTIMIZE,
                                                                      FILTER_SHAPE_BIAS_OPTIMIZE,
                                                                      FMAP_SHAPE_BIAS_OPTIMIZE),
                                         false, false, false)
                     .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN,
                                                             FILTER_SHAPE_BIAS_OPTIMIZE),
                              {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_BIAS_OPTIMIZE), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW,
                                                                  FMAP_SHAPE_BIAS_OPTIMIZE))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE))
                     .Connect("AscendQuant", 0, "Pad", 0)
                     .Connect("Pad", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    TestTotalPass("dwconv2d_quant_bias_optimize_with_pad_success", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantBiasOptimization"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 1);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 1);
    GNode biasConst;
    EXPECT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, "_quant_bias", biasConst));
    TensorDesc biasDesc;
    ASSERT_EQ(biasConst.GetOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetShape().GetDim(0), 20);
    // bias optimize 不回退 dtype：Pad 保持 INT8 原样
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Pad"));
    GNode padNode = GetFirstNodeByType(graph, "Pad");
    TensorDesc padOutDesc;
    ASSERT_EQ(padNode.GetOutputDesc(0, padOutDesc), GRAPH_SUCCESS);
    EXPECT_EQ(padOutDesc.GetDataType(), DT_INT8);
}

// ==========================================================================================
// Bias optimize: NHWC 覆盖（filter HWCN 的 N 轴取值，co = 1 × groups）
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_bias_optimize_nhwc_success)
{
    std::vector<int64_t> fmapShape = {1, 8, 8, 20};
    std::vector<int64_t> filterShape = {8, 8, 20, 1};
    TestGraph builder("dwconv2d_quant_bias_optimize_nhwc_success");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NHWC, fmapShape), true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NHWC, fmapShape,
                                                                      filterShape, fmapShape),
                                         false, false, false)
                     .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, filterShape), {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, filterShape), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NHWC, fmapShape))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NHWC, fmapShape))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    TestTotalPass("dwconv2d_quant_bias_optimize_nhwc_success", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantBiasOptimization"));
    GNode biasConst;
    EXPECT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, "_quant_bias", biasConst));
    TensorDesc biasDesc;
    ASSERT_EQ(biasConst.GetOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetShape().GetDim(0), 1);
}

// ==========================================================================================
// Bias optimize: ND filter，GetCoValue 的 ND 分支直接返回，co 取调用方默认 1
// （自构 config 指定 filter format=ND——框架 Basic 便捷构造器写死 HWCN，无法注入其他 format）
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_bias_optimize_nd_filter_no_bias_success)
{
    TestGraph builder("dwconv2d_quant_bias_optimize_nd_filter_no_bias_success");
    DepthwiseConv2DConfig dwConfig;
    dwConfig.SetName("DepthwiseConv2D")
        .AddInput(DT_INT8, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE, "DepthwiseConv2D_x")
        .AddInput(DT_INT8, FORMAT_ND, FILTER_SHAPE_ROLLBACK, "DepthwiseConv2D_filter")
        .AddOutput(DT_INT8, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE, "y");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(
                         AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE),
                         true)
                     .AddDepthwiseConv2D(dwConfig, false, false, false)
                     .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_ND,
                                                             FILTER_SHAPE_ROLLBACK),
                              {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_ND, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW,
                                                                  FMAP_SHAPE_BIAS_OPTIMIZE))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    TestTotalPass("dwconv2d_quant_bias_optimize_nd_filter_no_bias_success", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantBiasOptimization"));
    GNode biasConst;
    EXPECT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, "_quant_bias", biasConst));
    TensorDesc biasDesc;
    ASSERT_EQ(biasConst.GetOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetShape().GetDim(0), 1);
}

// ==========================================================================================
// 老行为保持: filter 格式不可补维（NCDHW 5D 不在 AXIS map 且 PadShapeTo4Dim 拒绝），
// bias optimize 且无 bias 时保持老码 FAILED 行为（fmap 保持 NCHW 使 mode 判定可解析）
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_bias_optimize_unsupported_filter_legacy_failed)
{
    TestGraph builder("dwconv2d_quant_bias_optimize_unsupported_filter_legacy_failed");
    DepthwiseConv2DConfig dwConfig;
    dwConfig.SetName("DepthwiseConv2D")
        .AddInput(DT_INT8, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE, "DepthwiseConv2D_x")
        .AddInput(DT_INT8, FORMAT_NCDHW, FILTER_SHAPE_5D, "DepthwiseConv2D_filter")
        .AddOutput(DT_INT8, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE, "y");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(
                         AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE),
                         true)
                     .AddDepthwiseConv2D(dwConfig, false, false, false)
                     .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_NCDHW,
                                                             FILTER_SHAPE_5D),
                              {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_NCDHW, FILTER_SHAPE_5D), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW,
                                                                  FMAP_SHAPE_BIAS_OPTIMIZE))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_BIAS_OPTIMIZE))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();

    TestTotalPass("dwconv2d_quant_bias_optimize_unsupported_filter_legacy_failed", graph, FAILED);
}

// ==========================================================================================
// No fusion: C 维未知 shape / 结构不匹配 / Pad 上游非 Quant
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_no_fusion)
{
    struct Point {
        const char* pointName;
        std::function<GraphPtr()> build;
    } const points[] = {
        {"unknown_shape",
         [this]() {
             std::vector<int64_t> unknownFmap = {1, -1, 8, 8};
             TestGraph builder("dwconv2d_quant_no_fusion_unknown_shape");
             return builder.SetSocAscend950()
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, unknownFmap), true)
                 .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW, unknownFmap,
                                                                  FILTER_SHAPE_ROLLBACK, unknownFmap),
                                     false, false, false)
                 .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN,
                                                         FILTER_SHAPE_ROLLBACK),
                          {})
                 .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, unknownFmap))
                 .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                 .Connect("weight_const", 0, "AscendWeightQuant", 0)
                 .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                 .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         }},
        {"no_dequant_consumer",
         [this]() {
             TestGraph builder("dwconv2d_quant_no_fusion_no_dequant_consumer");
             return builder.SetSocAscend950()
                 .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW,
                                                          FMAP_SHAPE_ROLLBACK),
                                 true)
                 .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                  FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                  FMAP_SHAPE_ROLLBACK),
                                     false, false, false)
                 .AddNode(
                     AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                     {})
                 .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                 .AddRelu(ReluConfig::Basic("Relu", DT_INT32, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                 .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                 .Connect("weight_const", 0, "AscendWeightQuant", 0)
                 .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                 .Connect("DepthwiseConv2D", 0, "Relu", 0)
                 .SetOutput("Relu")
                 .Build();
         }},
        {"input_not_quant",
         [this]() {
             TestGraph builder("dwconv2d_quant_no_fusion_input_not_quant");
             return builder.SetSocAscend950()
                 .AddData(DataConfig::Basic("Data", DT_INT8, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK), true)
                 .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                  FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                  FMAP_SHAPE_ROLLBACK),
                                     false, false, false)
                 .AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN,
                                                         FILTER_SHAPE_ROLLBACK),
                          {})
                 .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                 .AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW,
                                                              FMAP_SHAPE_ROLLBACK))
                 .Connect("Data", 0, "DepthwiseConv2D", 0)
                 .Connect("weight_const", 0, "AscendWeightQuant", 0)
                 .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                 .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                 .SetOutput("AscendDequant")
                 .Build();
         }},
        {"pad_not_quant",
         [this]() {
             TestGraph builder("dwconv2d_quant_no_fusion_pad_not_quant");
             return builder.SetSocAscend950()
                 .AddNode(ConstConfig::Basic("input_const", DT_INT8, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK), {})
                 .AddNode(PadConfig::Basic("Pad", DT_INT8, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK), {})
                 .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                  FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                  FMAP_SHAPE_ROLLBACK),
                                     false, false, false)
                 .AddNode(
                     AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                     {})
                 .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                 .AddAscendDequant(
                     AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                 .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                 .Connect("input_const", 0, "Pad", 0)
                 .Connect("Pad", 0, "DepthwiseConv2D", 0)
                 .Connect("weight_const", 0, "AscendWeightQuant", 0)
                 .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                 .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                 .Connect("AscendDequant", 0, "Relu", 0)
                 .SetOutput("Relu")
                 .Build();
         }},
    };

    for (const auto& p : points) {
        SCOPED_TRACE(p.pointName);
        auto graph = p.build();
        EXPECT_TRUE(GraphChecker::HasNode(graph, "DepthwiseConv2D"));
        TestTotalPass(std::string("dwconv2d_quant_no_fusion_") + p.pointName, graph, kConvNotChanged);
        EXPECT_FALSE(GraphChecker::HasNode(graph, "QuantWeightRollBack"));
        EXPECT_FALSE(GraphChecker::HasNode(graph, "QuantBiasOptimization"));
    }
}

// ==========================================================================================
// Quant 多消费者：仅断开 quant->dw 边，quant 保留供其他消费者使用
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_rollback_multi_consumer_quant)
{
    TestGraph builder("dwconv2d_quant_rollback_multi_consumer_quant");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(
                         AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK), true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                      FMAP_SHAPE_ROLLBACK),
                                         false, false, false)
                     .AddNode(
                         AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                         {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu1", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu2", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("AscendQuant", 0, "Relu1", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu2", 0)
                     .SetOutput("Relu1")
                     .SetOutput("Relu2")
                     .Build();

    TestTotalPass("dwconv2d_quant_rollback_multi_consumer_quant", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantWeightRollBack"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 1);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 0);

    GNode dwNode = GetDepthwiseNode(graph);
    std::string fmapProducer;
    EXPECT_TRUE(GraphChecker::GetInputProducerType(dwNode, 0, fmapProducer));
    EXPECT_EQ(fmapProducer, "Data");
    GNode quant = GetFirstNodeByType(graph, "AscendQuant");
    GNode relu1;
    EXPECT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, "Relu1", relu1));
    EXPECT_TRUE(GraphChecker::HasOutEdgeTo(quant, 0, relu1, 0));
}

// ==========================================================================================
// Dequant 多消费者：dequant 摘除后多消费边全量重连到 dw 输出
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_rollback_multi_consumer_dequant)
{
    TestGraph builder("dwconv2d_quant_rollback_multi_consumer_dequant");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW,
                                                              FMAP_SHAPE_ROLLBACK),
                                     true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                      FMAP_SHAPE_ROLLBACK),
                                         false, false, false)
                     .AddNode(
                         AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                         {})
                     .AddNode(ConstConfig::Basic("weight_const", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu1", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu2", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .Connect("AscendQuant", 0, "DepthwiseConv2D", 0)
                     .Connect("weight_const", 0, "AscendWeightQuant", 0)
                     .Connect("offset_const", 0, "AscendWeightQuant", 1)
                     .Connect("AscendWeightQuant", 0, "DepthwiseConv2D", 1)
                     .Connect("DepthwiseConv2D", 0, "AscendDequant", 0)
                     .Connect("AscendDequant", 0, "Relu1", 0)
                     .Connect("AscendDequant", 0, "Relu2", 0)
                     .SetOutput("Relu1")
                     .SetOutput("Relu2")
                     .Build();

    TestTotalPass("dwconv2d_quant_rollback_multi_consumer_dequant", graph, SUCCESS);

    EXPECT_TRUE(GraphChecker::HasNode(graph, "QuantWeightRollBack"));
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 0);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 0);
    // dequant 摘除后，两个消费者均直连 DepthwiseConv2D 输出
    GNode dwNode = GetDepthwiseNode(graph);
    GNode relu1;
    EXPECT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, "Relu1", relu1));
    GNode relu2;
    EXPECT_TRUE(GraphChecker::FindNodeByNameSuffix(graph, "Relu2", relu2));
    EXPECT_TRUE(GraphChecker::HasOutEdgeTo(dwNode, 0, relu1, 0));
    EXPECT_TRUE(GraphChecker::HasOutEdgeTo(dwNode, 0, relu2, 0));
}

// ==========================================================================================
// 可重入：同图两条链均被处理
// ==========================================================================================
TEST_F(DWConv2DQuantProcessFusionPassTest, dwconv2d_quant_rollback_reentrant)
{
    TestGraph builder("dwconv2d_quant_rollback_reentrant");
    auto graph = builder.SetSocAscend950()
                     .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant1", DT_FLOAT16, FORMAT_NCHW,
                                                              FMAP_SHAPE_ROLLBACK),
                                     true)
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D1", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                      FMAP_SHAPE_ROLLBACK),
                                         false, false, false)
                     .AddNode(
                         AscendWeightQuantConfig::Basic("AscendWeightQuant1", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                         {})
                     .AddNode(ConstConfig::Basic("weight_const_1", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const_1", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant1", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddDepthwiseConv2D(DepthwiseConv2DConfig::Basic("DepthwiseConv2D2", DT_INT8, FORMAT_NCHW,
                                                                      FMAP_SHAPE_ROLLBACK, FILTER_SHAPE_ROLLBACK,
                                                                      FMAP_SHAPE_ROLLBACK),
                                         false, false, false)
                     .AddNode(
                         AscendWeightQuantConfig::Basic("AscendWeightQuant2", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK),
                         {})
                     .AddNode(ConstConfig::Basic("weight_const_2", DT_INT8, FORMAT_HWCN, FILTER_SHAPE_ROLLBACK), {})
                     .AddNode(ConstConfig::Basic("offset_const_2", DT_INT8, FORMAT_ND, {1}), {})
                     .AddAscendQuant(AscendQuantConfig::Basic("AscendQuant2", DT_FLOAT16, FORMAT_NCHW,
                                                              FMAP_SHAPE_ROLLBACK),
                                     true)
                     .AddAscendDequant(
                         AscendDequantConfig::Basic("AscendDequant2", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu1", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .AddRelu(ReluConfig::Basic("Relu2", DT_FLOAT16, FORMAT_NCHW, FMAP_SHAPE_ROLLBACK))
                     .Connect("AscendQuant1", 0, "DepthwiseConv2D1", 0)
                     .Connect("weight_const_1", 0, "AscendWeightQuant1", 0)
                     .Connect("offset_const_1", 0, "AscendWeightQuant1", 1)
                     .Connect("AscendWeightQuant1", 0, "DepthwiseConv2D1", 1)
                     .Connect("DepthwiseConv2D1", 0, "AscendDequant1", 0)
                     .Connect("AscendDequant1", 0, "Relu1", 0)
                     .Connect("AscendQuant2", 0, "DepthwiseConv2D2", 0)
                     .Connect("weight_const_2", 0, "AscendWeightQuant2", 0)
                     .Connect("offset_const_2", 0, "AscendWeightQuant2", 1)
                     .Connect("AscendWeightQuant2", 0, "DepthwiseConv2D2", 1)
                     .Connect("DepthwiseConv2D2", 0, "AscendDequant2", 0)
                     .Connect("AscendDequant2", 0, "Relu2", 0)
                     .SetOutput("Relu1")
                     .SetOutput("Relu2")
                     .Build();

    TestTotalPass("dwconv2d_quant_rollback_reentrant", graph, SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "QuantWeightRollBack"), 2);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendQuant"), 0);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "AscendDequant"), 0);
}

#endif