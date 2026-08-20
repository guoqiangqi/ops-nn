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
#include "version/cann_version.h"
#include "cube_utils/cube_fp16_t.h"
#include "../../../op_graph/fusion_pass/gelu_onnx_fusion_pass.h"
#include "../../../op_graph/gelu_v2_proto.h"
#include "register/register_custom_pass.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace fe;
using namespace ops;

#if defined(CANN_MAJOR) && defined(CANN_MINOR)
#define NN_HAS_V2_IR_API ((CANN_MAJOR > 9) || (CANN_MAJOR == 9 && CANN_MINOR >= 1))
#else
#define NN_HAS_V2_IR_API 0
#endif

namespace {

constexpr const char* kErfOpType = "Erf";
constexpr const char* kTanhOpType = "Tanh";
constexpr const char* kGeluV2OpType = "GeluV2";
constexpr const char* kApproximateAttr = "approximate";
constexpr const char* kApproximateNone = "none";
constexpr const char* kApproximateTanh = "tanh";

uint16_t FloatToFp16(float f)
{
    fp16_t v = f;
    return v.val;
}

void SetOutputDesc(const es::EsTensorHolder& tensor, DataType dtype, const vector<int64_t>& dims, Format format)
{
    TensorDesc desc;
    tensor.GetProducer()->GetOutputDesc(0, desc);
    desc.SetDataType(dtype);
    desc.SetShape(Shape(dims));
    desc.SetFormat(format);
    tensor.GetProducer()->UpdateOutputDesc(0, desc);
}

void SetInputDesc(const es::EsTensorHolder& tensor, int32_t idx, DataType dtype, const vector<int64_t>& dims, Format format)
{
    TensorDesc desc;
    tensor.GetProducer()->GetInputDesc(idx, desc);
    desc.SetDataType(dtype);
    desc.SetShape(Shape(dims));
    desc.SetFormat(format);
    tensor.GetProducer()->UpdateInputDesc(idx, desc);
}

es::EsTensorHolder BuildBinary(es::EsGraphBuilder& builder, const es::EsTensorHolder& in0,
                               const es::EsTensorHolder& in1, const char* opType)
{
    auto* cBuilder = builder.GetCGraphBuilder();
    auto* graph = cBuilder->GetGraph();
#if NN_HAS_V2_IR_API
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputsV2({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                     {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#else
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputs({{"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                   {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#endif
    es::AddEdgeAndUpdatePeerDesc(*graph, *in0.GetProducer(), in0.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *in1.GetProducer(), in1.GetProducerOutIndex(), node, 1);
    return es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, 0));
}

es::EsTensorHolder BuildUnary(es::EsGraphBuilder& builder, const es::EsTensorHolder& in0, const char* opType)
{
    auto* cBuilder = builder.GetCGraphBuilder();
    auto* graph = cBuilder->GetGraph();
#if NN_HAS_V2_IR_API
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputsV2({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputsV2({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#else
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
#endif
    es::AddEdgeAndUpdatePeerDesc(*graph, *in0.GetProducer(), in0.GetProducerOutIndex(), node, 0);
    return es::EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, 0));
}

es::EsTensorHolder CreateFp32Const(es::EsGraphBuilder& builder, float value)
{
    auto c = builder.CreateConst(std::vector<float>{value}, std::vector<int64_t>{1});
    SetOutputDesc(c, DT_FLOAT, {1}, FORMAT_ND);
    return c;
}

es::EsTensorHolder CreateFp16Const(es::EsGraphBuilder& builder, float value)
{
    auto c = builder.CreateConstV2<uint16_t>(
        std::vector<uint16_t>{FloatToFp16(value)}, std::vector<int64_t>{1}, DT_FLOAT16, FORMAT_ND);
    SetOutputDesc(c, DT_FLOAT16, {1}, FORMAT_ND);
    return c;
}

struct GraphParams {
    DataType dtype;
    Format format;
    vector<int64_t> dims;
    bool isTrueDiv;
    bool isTanh;
    bool case1Mul0HasConst;
    bool addConstFirst;
    bool mulConstFirst;
    float divConst;
    float addConst;
    float mulConst;
};

struct BuiltGraph {
    shared_ptr<Graph> graph;
    es::EsTensorHolder mul1;
};

BuiltGraph BuildSourceGraph(const string& name, const GraphParams& p)
{
    auto builder = es::EsGraphBuilder(name.c_str());
    auto x = builder.CreateInput(0, "x", p.dtype, p.format, p.dims);
    SetOutputDesc(x, p.dtype, p.dims, p.format);

    es::EsTensorHolder constDiv;
    es::EsTensorHolder constAdd;
    es::EsTensorHolder constMul;
    if (p.dtype == DT_FLOAT16) {
        constDiv = CreateFp16Const(builder, p.divConst);
        constAdd = CreateFp16Const(builder, p.addConst);
        constMul = CreateFp16Const(builder, p.mulConst);
    } else {
        constDiv = CreateFp32Const(builder, p.divConst);
        constAdd = CreateFp32Const(builder, p.addConst);
        constMul = CreateFp32Const(builder, p.mulConst);
    }

    es::EsTensorHolder div0;
    if (p.isTrueDiv) {
        div0 = BuildBinary(builder, x, constDiv, "Mul");
    } else {
        div0 = BuildBinary(builder, x, constDiv, "RealDiv");
    }
    SetInputDesc(div0, 0, p.dtype, p.dims, p.format);
    SetInputDesc(div0, 1, p.dtype, {1}, FORMAT_ND);
    SetOutputDesc(div0, p.dtype, p.dims, p.format);

    const char* actOpType = p.isTanh ? kTanhOpType : kErfOpType;
    auto actNode = BuildUnary(builder, div0, actOpType);
    SetInputDesc(actNode, 0, p.dtype, p.dims, p.format);
    SetOutputDesc(actNode, p.dtype, p.dims, p.format);

    auto add0 = p.addConstFirst ? BuildBinary(builder, constAdd, actNode, "Add")
                                : BuildBinary(builder, actNode, constAdd, "Add");
    if (p.addConstFirst) {
        SetInputDesc(add0, 0, p.dtype, {1}, FORMAT_ND);
        SetInputDesc(add0, 1, p.dtype, p.dims, p.format);
    } else {
        SetInputDesc(add0, 0, p.dtype, p.dims, p.format);
        SetInputDesc(add0, 1, p.dtype, {1}, FORMAT_ND);
    }
    SetOutputDesc(add0, p.dtype, p.dims, p.format);

    es::EsTensorHolder mul0;
    es::EsTensorHolder mul1;
    if (p.case1Mul0HasConst) {
        mul0 = p.mulConstFirst ? BuildBinary(builder, constMul, x, "Mul")
                               : BuildBinary(builder, x, constMul, "Mul");
        if (p.mulConstFirst) {
            SetInputDesc(mul0, 0, p.dtype, {1}, FORMAT_ND);
            SetInputDesc(mul0, 1, p.dtype, p.dims, p.format);
        } else {
            SetInputDesc(mul0, 0, p.dtype, p.dims, p.format);
            SetInputDesc(mul0, 1, p.dtype, {1}, FORMAT_ND);
        }
        SetOutputDesc(mul0, p.dtype, p.dims, p.format);

        mul1 = BuildBinary(builder, mul0, add0, "Mul");
        SetInputDesc(mul1, 0, p.dtype, p.dims, p.format);
        SetInputDesc(mul1, 1, p.dtype, p.dims, p.format);
        SetOutputDesc(mul1, p.dtype, p.dims, p.format);
    } else {
        mul0 = BuildBinary(builder, x, add0, "Mul");
        SetInputDesc(mul0, 0, p.dtype, p.dims, p.format);
        SetInputDesc(mul0, 1, p.dtype, p.dims, p.format);
        SetOutputDesc(mul0, p.dtype, p.dims, p.format);

        mul1 = p.mulConstFirst ? BuildBinary(builder, constMul, mul0, "Mul")
                               : BuildBinary(builder, mul0, constMul, "Mul");
        if (p.mulConstFirst) {
            SetInputDesc(mul1, 0, p.dtype, {1}, FORMAT_ND);
            SetInputDesc(mul1, 1, p.dtype, p.dims, p.format);
        } else {
            SetInputDesc(mul1, 0, p.dtype, p.dims, p.format);
            SetInputDesc(mul1, 1, p.dtype, {1}, FORMAT_ND);
        }
        SetOutputDesc(mul1, p.dtype, p.dims, p.format);
    }

    BuiltGraph result;
    result.graph = builder.BuildAndReset({mul1});
    result.mul1 = mul1;
    return result;
}

bool FindGeluNode(const shared_ptr<Graph>& graph, const vector<int64_t>& expectShape,
                  const string& expectApproximate = "")
{
    bool findOp = false;
    bool shapeMatch = false;
    bool attrMatch = expectApproximate.empty();
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == kGeluV2OpType) {
            findOp = true;
            TensorDesc inputDesc;
            node.GetInputDesc(0, inputDesc);
            auto dims = inputDesc.GetShape().GetDims();
            if (dims == expectShape) {
                shapeMatch = true;
            }
            if (!expectApproximate.empty()) {
                AscendString attrName(kApproximateAttr);
                AscendString attrVal;
                node.GetAttr(attrName, attrVal);
                if (string(attrVal.GetString()) == expectApproximate) {
                    attrMatch = true;
                }
            }
        }
    }
    return findOp && shapeMatch && attrMatch;
}

} // namespace

class GeluOnnxFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optiInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910_93";
        optiInfo.soc_version = "Ascend910_93";
        fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910_93"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiInfo);
    }
};

TEST_F(GeluOnnxFusionPassTest, patternTest)
{
    ops::GeluONNXFusionPass pass;
    std::vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_GT(patterns.size(), 0u);
}

// ===== Erf 模式测试 =====

TEST_F(GeluOnnxFusionPassTest, erfRealdivMul0ConstFp32Success)
{
    GraphParams p;
    p.dtype = DT_FLOAT;
    p.format = FORMAT_ND;
    p.dims = {1, 512, 3072};
    p.isTrueDiv = false;
    p.isTanh = false;
    p.case1Mul0HasConst = true;
    p.addConstFirst = false;
    p.mulConstFirst = false;
    p.divConst = 1.41421f;
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("erf_realdiv_mul0_const_fp32", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_TRUE(FindGeluNode(built.graph, p.dims, kApproximateNone));
}

TEST_F(GeluOnnxFusionPassTest, erfRealdivMul1ConstFp32Success)
{
    GraphParams p;
    p.dtype = DT_FLOAT;
    p.format = FORMAT_NCHW;
    p.dims = {1, 3, 224, 224};
    p.isTrueDiv = false;
    p.isTanh = false;
    p.case1Mul0HasConst = false;
    p.addConstFirst = false;
    p.mulConstFirst = false;
    p.divConst = 1.41421f;
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("erf_realdiv_mul1_const_fp32", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_TRUE(FindGeluNode(built.graph, p.dims, kApproximateNone));
}

TEST_F(GeluOnnxFusionPassTest, erfRealdivWrongConstNotChanged)
{
    GraphParams p;
    p.dtype = DT_FLOAT;
    p.format = FORMAT_NCHW;
    p.dims = {1, 3, 224, 224};
    p.isTrueDiv = false;
    p.isTanh = false;
    p.case1Mul0HasConst = false;
    p.addConstFirst = false;
    p.mulConstFirst = false;
    p.divConst = 1.41456f;
    p.addConst = 2.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("erf_realdiv_wrong_const", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

TEST_F(GeluOnnxFusionPassTest, erfTruedivMul0ConstFp16Success)
{
    GraphParams p;
    p.dtype = DT_FLOAT16;
    p.format = FORMAT_ND;
    p.dims = {1, 512, 3072};
    p.isTrueDiv = true;
    p.isTanh = false;
    p.case1Mul0HasConst = true;
    p.addConstFirst = true;
    p.mulConstFirst = true;
    p.divConst = 0.70710678f;
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("erf_truediv_mul0_const_fp16", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_TRUE(FindGeluNode(built.graph, p.dims, kApproximateNone));
}

TEST_F(GeluOnnxFusionPassTest, erfTruedivMul0ConstFp32Success)
{
    GraphParams p;
    p.dtype = DT_FLOAT;
    p.format = FORMAT_ND;
    p.dims = {1, 512, 3072};
    p.isTrueDiv = true;
    p.isTanh = false;
    p.case1Mul0HasConst = true;
    p.addConstFirst = true;
    p.mulConstFirst = true;
    p.divConst = 0.70710678f;
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("erf_truediv_mul0_const_fp32", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_TRUE(FindGeluNode(built.graph, p.dims, kApproximateNone));
}

TEST_F(GeluOnnxFusionPassTest, erfTruedivScalarInputNotChanged)
{
    auto builder = es::EsGraphBuilder("erf_truediv_scalar_input");
    auto data0 = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, {1, 512, 3072});
    SetOutputDesc(data0, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);

    auto constDiv = CreateFp32Const(builder, 0.70710678f);
    auto constAdd = CreateFp32Const(builder, 1.0f);
    auto constMul = CreateFp32Const(builder, 0.5f);

    auto div0 = BuildBinary(builder, constDiv, data0, "Mul");
    SetInputDesc(div0, 0, DT_FLOAT, {1}, FORMAT_ND);
    SetInputDesc(div0, 1, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);
    SetOutputDesc(div0, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);

    auto erf0 = BuildUnary(builder, div0, kErfOpType);
    SetInputDesc(erf0, 0, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);
    SetOutputDesc(erf0, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);

    auto add0 = BuildBinary(builder, constAdd, erf0, "Add");
    SetInputDesc(add0, 0, DT_FLOAT, {1}, FORMAT_ND);
    SetInputDesc(add0, 1, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);
    SetOutputDesc(add0, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);

    auto mul0 = BuildBinary(builder, constMul, data0, "Mul");
    SetInputDesc(mul0, 0, DT_FLOAT, {1}, FORMAT_ND);
    SetInputDesc(mul0, 1, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);
    SetOutputDesc(mul0, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);

    auto mul1 = BuildBinary(builder, mul0, add0, "Mul");
    SetInputDesc(mul1, 0, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);
    SetInputDesc(mul1, 1, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);
    SetOutputDesc(mul1, DT_FLOAT, {1, 512, 3072}, FORMAT_ND);

    std::shared_ptr<Graph> graph = builder.BuildAndReset({mul1});
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(graph, ctx);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}

// ===== Tanh 模式测试 =====

TEST_F(GeluOnnxFusionPassTest, tanhRealdivMul0ConstFp32Success)
{
    GraphParams p;
    p.dtype = DT_FLOAT;
    p.format = FORMAT_ND;
    p.dims = {1, 512, 3072};
    p.isTrueDiv = false;
    p.isTanh = true;
    p.case1Mul0HasConst = true;
    p.addConstFirst = false;
    p.mulConstFirst = false;
    p.divConst = 1.2533141f;
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("tanh_realdiv_mul0_const_fp32", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_TRUE(FindGeluNode(built.graph, p.dims, kApproximateTanh));
}

TEST_F(GeluOnnxFusionPassTest, tanhTruedivMul0ConstFp16Success)
{
    GraphParams p;
    p.dtype = DT_FLOAT16;
    p.format = FORMAT_ND;
    p.dims = {1, 512, 3072};
    p.isTrueDiv = true;
    p.isTanh = true;
    p.case1Mul0HasConst = true;
    p.addConstFirst = true;
    p.mulConstFirst = true;
    p.divConst = 0.79788456f;
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("tanh_truediv_mul0_const_fp16", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_TRUE(FindGeluNode(built.graph, p.dims, kApproximateTanh));
}

TEST_F(GeluOnnxFusionPassTest, tanhRealdivMul1ConstFp32Success)
{
    GraphParams p;
    p.dtype = DT_FLOAT;
    p.format = FORMAT_NCHW;
    p.dims = {1, 3, 224, 224};
    p.isTrueDiv = false;
    p.isTanh = true;
    p.case1Mul0HasConst = false;
    p.addConstFirst = false;
    p.mulConstFirst = false;
    p.divConst = 1.2533141f;
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("tanh_realdiv_mul1_const_fp32", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, SUCCESS);
    EXPECT_TRUE(FindGeluNode(built.graph, p.dims, kApproximateTanh));
}

TEST_F(GeluOnnxFusionPassTest, tanhWrongConstNotChanged)
{
    GraphParams p;
    p.dtype = DT_FLOAT;
    p.format = FORMAT_ND;
    p.dims = {1, 512, 3072};
    p.isTrueDiv = false;
    p.isTanh = true;
    p.case1Mul0HasConst = true;
    p.addConstFirst = false;
    p.mulConstFirst = false;
    p.divConst = 1.41421f;  // erf 常量，tanh 模式应不匹配
    p.addConst = 1.0f;
    p.mulConst = 0.5f;

    auto built = BuildSourceGraph("tanh_wrong_const", p);
    CustomPassContext ctx;
    ops::GeluONNXFusionPass pass;
    Status status = pass.Run(built.graph, ctx);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
}
