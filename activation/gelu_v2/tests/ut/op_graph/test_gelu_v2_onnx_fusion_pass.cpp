/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "platform/platform_info.h"
#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "cube_utils/cube_fp16_t.h"
#include "../../../op_graph/fusion_pass/gelu_v2_onnx_fusion_pass.h"
#include "register/register_custom_pass.h"

using namespace std;
using namespace ge;
using namespace fe;
using namespace fusion;
using namespace es;
using namespace ops;

namespace {
// erf: 3 topologies times 8 input-order variants = 24; tanh: full formula with kappa/beta/one const
// positions, the 0.5 family and the outer mul orders = 64, see Patterns()
constexpr size_t kExpectedPatternCount = 88;
constexpr int32_t kArch950 = 3510;
constexpr int32_t kArch910_93 = 2201; // real NpuArch of the Ascend910_93 family (platform_config ini)

struct GeluGraphParam {
    bool useTanh = false;          // full tanh formula or erf
    bool useTrueDiv = false;       // erf only: div = Mul(inputX, cDiv) or RealDiv(inputX, cDiv)
    float divConst = 1.41421F;     // erf div const
    float kappaConst = 0.044715F;  // tanh kappa cubic coefficient
    float betaConst = 0.79788456F; // tanh beta factor, sqrt(2 / pi)
    bool kappaConstFirst = true;   // tanh: Mul(kappa, cubeMul) or Mul(cubeMul, kappa)
    bool betaConstFirst = true;    // tanh: Mul(beta, innerAdd) or Mul(innerAdd, beta)
    bool fp16Const = false;        // const dtype fp16 or fp32
    bool mul1ConstFamily = false;  // 0.5 const on mul1 (family 2) or mul0 (family 1/3)
    bool addConstFirst = false;    // Add(const, activation) or Add(activation, const)
    bool mul0First = false;        // family 1/3: Mul(const, inputX); family 2: Mul(add, inputX)
    bool mul1First = false;        // family 1/3: Mul(add, mul0); family 2: Mul(const, mul0)
    DataType xDtype = DT_FLOAT;
    vector<int64_t> dims = {1, 512, 3072};
};

// convert a float value to fp16 bits with the shared cube_utils fp16_t
uint16_t FloatToFp16Bits(const float value)
{
    fp16_t fp16Value = value;
    return fp16Value.val;
}

void SetOutDesc(const EsTensorHolder& holder, DataType dtype, const vector<int64_t>& dims)
{
    TensorDesc desc;
    holder.GetProducer()->GetOutputDesc(0, desc);
    desc.SetDataType(dtype);
    desc.SetShape(ge::Shape(dims));
    holder.GetProducer()->UpdateOutputDesc(0, desc);
}

void SetInDesc(GNode& node, int32_t idx, DataType dtype, const vector<int64_t>& dims)
{
    TensorDesc desc;
    node.GetInputDesc(idx, desc);
    desc.SetDataType(dtype);
    desc.SetShape(ge::Shape(dims));
    node.UpdateInputDesc(idx, desc);
}

EsTensorHolder MakeScalarConst(EsGraphBuilder& builder, const float value, const bool fp16)
{
    if (fp16) {
        return builder.CreateConst(vector<uint16_t>{FloatToFp16Bits(value)}, vector<int64_t>{1}, DT_FLOAT16);
    }
    return builder.CreateConst(vector<float>{value}, vector<int64_t>{1});
}

// RealDiv/Mul/Erf/Tanh have no ES API here, build source nodes with CompliantNodeBuilder
EsTensorHolder BuildBinaryNode(EsGraphBuilder& builder, const EsTensorHolder& in0, const EsTensorHolder& in1,
                               const char* opType)
{
    auto* cBuilder = builder.GetCGraphBuilder();
    auto* graph = cBuilder->GetGraph();
    GNode node = CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                   {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *in0.GetProducer(), in0.GetProducerOutIndex(), node, 0);
    AddEdgeAndUpdatePeerDesc(*graph, *in1.GetProducer(), in1.GetProducerOutIndex(), node, 1);
    return EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, 0));
}

EsTensorHolder BuildUnaryNode(EsGraphBuilder& builder, const EsTensorHolder& in0, const char* opType)
{
    auto* cBuilder = builder.GetCGraphBuilder();
    auto* graph = cBuilder->GetGraph();
    GNode node = CompliantNodeBuilder(graph)
                     .OpType(opType)
                     .Name(cBuilder->GenerateNodeName(opType).GetString())
                     .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
    AddEdgeAndUpdatePeerDesc(*graph, *in0.GetProducer(), in0.GetProducerOutIndex(), node, 0);
    return EsTensorHolder(cBuilder->GetTensorHolderFromNode(node, 0));
}

void SetElementwiseDescs(const EsTensorHolder& node, DataType dtype, const vector<int64_t>& dims,
                         const DataType constDtype, const bool secondInputIsConst)
{
    SetInDesc(*node.GetProducer(), 0, dtype, dims);
    SetInDesc(*node.GetProducer(), 1, secondInputIsConst ? constDtype : dtype,
              secondInputIsConst ? vector<int64_t>{1} : dims);
    SetOutDesc(node, dtype, dims);
}

void SetUnaryDescs(const EsTensorHolder& node, DataType dtype, const vector<int64_t>& dims)
{
    SetInDesc(*node.GetProducer(), 0, dtype, dims);
    SetOutDesc(node, dtype, dims);
}

// build the 5-node erf-shaped source graph, all tensor descs are set manually for the pattern
// matcher; actOpType allows reusing the shape for the legacy simplified tanh graph in
// rejection tests
shared_ptr<Graph> BuildErfShapedGraph(const GeluGraphParam& param, const char* actOpType)
{
    const DataType constDtype = param.fp16Const ? DT_FLOAT16 : DT_FLOAT;
    EsGraphBuilder builder("gelu_v2_fusion_test");
    auto inputX = builder.CreateInput(0, "x", param.xDtype, FORMAT_ND, param.dims);
    SetOutDesc(inputX, param.xDtype, param.dims);

    auto divConst = MakeScalarConst(builder, param.divConst, param.fp16Const);
    auto addConst = MakeScalarConst(builder, 1.0F, param.fp16Const);
    auto mulConst = MakeScalarConst(builder, 0.5F, param.fp16Const);

    const char* divOpType = param.useTrueDiv ? "Mul" : "RealDiv";
    auto div = BuildBinaryNode(builder, inputX, divConst, divOpType);
    auto activation = BuildUnaryNode(builder, div, actOpType);
    auto add = param.addConstFirst ? BuildBinaryNode(builder, addConst, activation, "Add") :
                                     BuildBinaryNode(builder, activation, addConst, "Add");
    EsTensorHolder mul0;
    EsTensorHolder mul1;
    if (param.mul1ConstFamily) {
        mul0 = param.mul0First ? BuildBinaryNode(builder, add, inputX, "Mul") :
                                 BuildBinaryNode(builder, inputX, add, "Mul");
        mul1 = param.mul1First ? BuildBinaryNode(builder, mulConst, mul0, "Mul") :
                                 BuildBinaryNode(builder, mul0, mulConst, "Mul");
    } else {
        mul0 = param.mul0First ? BuildBinaryNode(builder, mulConst, inputX, "Mul") :
                                 BuildBinaryNode(builder, inputX, mulConst, "Mul");
        mul1 = param.mul1First ? BuildBinaryNode(builder, add, mul0, "Mul") :
                                 BuildBinaryNode(builder, mul0, add, "Mul");
    }

    // set descs manually, the op_graph UT environment does not invoke infershape
    SetElementwiseDescs(div, param.xDtype, param.dims, constDtype, true);
    SetUnaryDescs(activation, param.xDtype, param.dims);
    SetElementwiseDescs(add, param.xDtype, param.dims, constDtype, true);
    if (param.mul1ConstFamily) {
        SetElementwiseDescs(mul0, param.xDtype, param.dims, constDtype, false);
        SetElementwiseDescs(mul1, param.xDtype, param.dims, constDtype, true);
    } else {
        SetElementwiseDescs(mul0, param.xDtype, param.dims, constDtype, true);
        SetElementwiseDescs(mul1, param.xDtype, param.dims, constDtype, false);
    }
    return builder.BuildAndReset({mul1});
}

// build the full tanh gelu source graph: 0.5*inputX*(1+tanh(beta*(inputX+kappa*inputX^3)))
shared_ptr<Graph> BuildGeluTanhFullGraph(const GeluGraphParam& param)
{
    const DataType constDtype = param.fp16Const ? DT_FLOAT16 : DT_FLOAT;
    EsGraphBuilder builder("gelu_v2_tanh_full_test");
    auto inputX = builder.CreateInput(0, "x", param.xDtype, FORMAT_ND, param.dims);
    SetOutDesc(inputX, param.xDtype, param.dims);

    auto kappaConst = MakeScalarConst(builder, param.kappaConst, param.fp16Const);
    auto betaConst = MakeScalarConst(builder, param.betaConst, param.fp16Const);
    auto addConst = MakeScalarConst(builder, 1.0F, param.fp16Const);
    auto mulConst = MakeScalarConst(builder, 0.5F, param.fp16Const);

    auto squareMul = BuildBinaryNode(builder, inputX, inputX, "Mul");
    auto cubeMul = BuildBinaryNode(builder, squareMul, inputX, "Mul");
    auto kappaMul = param.kappaConstFirst ? BuildBinaryNode(builder, kappaConst, cubeMul, "Mul") :
                                            BuildBinaryNode(builder, cubeMul, kappaConst, "Mul");
    auto innerAdd = BuildBinaryNode(builder, inputX, kappaMul, "Add");
    auto betaMul = param.betaConstFirst ? BuildBinaryNode(builder, betaConst, innerAdd, "Mul") :
                                          BuildBinaryNode(builder, innerAdd, betaConst, "Mul");
    auto activation = BuildUnaryNode(builder, betaMul, "Tanh");
    auto add = param.addConstFirst ? BuildBinaryNode(builder, addConst, activation, "Add") :
                                     BuildBinaryNode(builder, activation, addConst, "Add");
    EsTensorHolder mul0;
    EsTensorHolder mul1;
    if (param.mul1ConstFamily) {
        mul0 = param.mul0First ? BuildBinaryNode(builder, add, inputX, "Mul") :
                                 BuildBinaryNode(builder, inputX, add, "Mul");
        mul1 = param.mul1First ? BuildBinaryNode(builder, mulConst, mul0, "Mul") :
                                 BuildBinaryNode(builder, mul0, mulConst, "Mul");
    } else {
        mul0 = param.mul0First ? BuildBinaryNode(builder, mulConst, inputX, "Mul") :
                                 BuildBinaryNode(builder, inputX, mulConst, "Mul");
        mul1 = param.mul1First ? BuildBinaryNode(builder, add, mul0, "Mul") :
                                 BuildBinaryNode(builder, mul0, add, "Mul");
    }

    SetElementwiseDescs(squareMul, param.xDtype, param.dims, constDtype, false);
    SetElementwiseDescs(cubeMul, param.xDtype, param.dims, constDtype, false);
    SetElementwiseDescs(kappaMul, param.xDtype, param.dims, constDtype, true);
    SetElementwiseDescs(innerAdd, param.xDtype, param.dims, constDtype, false);
    SetElementwiseDescs(betaMul, param.xDtype, param.dims, constDtype, true);
    SetUnaryDescs(activation, param.xDtype, param.dims);
    SetElementwiseDescs(add, param.xDtype, param.dims, constDtype, true);
    if (param.mul1ConstFamily) {
        SetElementwiseDescs(mul0, param.xDtype, param.dims, constDtype, false);
        SetElementwiseDescs(mul1, param.xDtype, param.dims, constDtype, true);
    } else {
        SetElementwiseDescs(mul0, param.xDtype, param.dims, constDtype, true);
        SetElementwiseDescs(mul1, param.xDtype, param.dims, constDtype, false);
    }
    return builder.BuildAndReset({mul1});
}

// the legacy simplified tanh formula 0.5*inputX*(1+tanh(inputX*sqrt(2/pi))) without the cubic term:
// no longer matched by any pattern, kept to lock the deletion decision
shared_ptr<Graph> BuildLegacySimplifiedTanhGraph()
{
    GeluGraphParam param;
    param.useTrueDiv = true;
    param.divConst = 0.79788456F; // sqrt(2 / pi)
    return BuildErfShapedGraph(param, "Tanh");
}

shared_ptr<Graph> BuildGeluGraph(const GeluGraphParam& param)
{
    if (param.useTanh) {
        return BuildGeluTanhFullGraph(param);
    }
    return BuildErfShapedGraph(param, "Erf");
}

// build a gelu graph where div = Mul(const, inputX), the const sits on div input 0
shared_ptr<Graph> BuildTrueDivConstFirstGraph(const float divConst)
{
    GeluGraphParam param;
    param.useTrueDiv = true;
    EsGraphBuilder builder("gelu_v2_truediv_const_first_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto divConstNode = builder.CreateConst(vector<float>{divConst}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{0.5F}, vector<int64_t>{1});
    auto div = BuildBinaryNode(builder, divConstNode, inputX, "Mul");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, addConst, erf0, "Add");
    auto mul0 = BuildBinaryNode(builder, mulConst, inputX, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetElementwiseDescs(div, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetInDesc(*div.GetProducer(), 0, DT_FLOAT, {1});
    SetInDesc(*div.GetProducer(), 1, DT_FLOAT, param.dims);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// build a gelu graph with an invalid add const value
shared_ptr<Graph> BuildInvalidAddConstGraph()
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_add_const_invalid_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto divConst = builder.CreateConst(vector<float>{1.41421F}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{2.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{0.5F}, vector<int64_t>{1});
    auto div = BuildBinaryNode(builder, inputX, divConst, "RealDiv");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, erf0, addConst, "Add");
    auto mul0 = BuildBinaryNode(builder, inputX, mulConst, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetElementwiseDescs(div, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// build a gelu graph where the div const is not a scalar (dims {2})
shared_ptr<Graph> BuildNonScalarDivConstGraph()
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_non_scalar_const_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto divConst = builder.CreateConst(vector<float>{1.41421F, 1.41421F}, vector<int64_t>{2});
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{0.5F}, vector<int64_t>{1});
    auto div = BuildBinaryNode(builder, inputX, divConst, "RealDiv");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, erf0, addConst, "Add");
    auto mul0 = BuildBinaryNode(builder, inputX, mulConst, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetInDesc(*div.GetProducer(), 0, DT_FLOAT, param.dims);
    SetInDesc(*div.GetProducer(), 1, DT_FLOAT, {2});
    SetOutDesc(div, DT_FLOAT, param.dims);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// build a gelu graph where the boundary input itself is a Const node holding xValue, and the
// 0.5 const slot on mul0 holds mulConstValue. mul0 = Mul(mulConst, inputX) so inputX sits on input x2,
// the exact input the legacy const-read logic reads first
shared_ptr<Graph> BuildBoundaryConstXGraph(const float xValue, const float mulConstValue)
{
    GeluGraphParam param;
    param.mul0First = true;
    EsGraphBuilder builder("gelu_v2_boundary_const_x_test");
    auto inputX = builder.CreateConst(vector<float>{xValue}, vector<int64_t>{1});
    auto divConst = builder.CreateConst(vector<float>{1.41421F}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{mulConstValue}, vector<int64_t>{1});
    auto div = BuildBinaryNode(builder, inputX, divConst, "RealDiv");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, erf0, addConst, "Add");
    auto mul0 = BuildBinaryNode(builder, mulConst, inputX, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetElementwiseDescs(div, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// build a gelu graph where the Erf output is also consumed by an Abs node outside the pattern:
// removing the matched subgraph would break the extra consumer, so the fusion must be skipped
shared_ptr<Graph> BuildMultiConsumerGraph()
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_multi_consumer_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto divConst = builder.CreateConst(vector<float>{1.41421F}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{0.5F}, vector<int64_t>{1});
    auto div = BuildBinaryNode(builder, inputX, divConst, "RealDiv");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, erf0, addConst, "Add");
    auto mul0 = BuildBinaryNode(builder, inputX, mulConst, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    auto sink = BuildUnaryNode(builder, erf0, "Abs");
    SetElementwiseDescs(div, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetUnaryDescs(sink, DT_FLOAT, param.dims);
    return builder.BuildAndReset({mul1, sink});
}

// build a full tanh gelu graph where the cubeMul output is also consumed by an Abs node outside
// the pattern, exercising the tanh branch of the 8-node single-consumer chain
shared_ptr<Graph> BuildTanhMultiConsumerGraph()
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_tanh_multi_consumer_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto kappaConst = builder.CreateConst(vector<float>{0.044715F}, vector<int64_t>{1});
    auto betaConst = builder.CreateConst(vector<float>{0.79788456F}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{0.5F}, vector<int64_t>{1});
    auto squareMul = BuildBinaryNode(builder, inputX, inputX, "Mul");
    auto cubeMul = BuildBinaryNode(builder, squareMul, inputX, "Mul");
    auto kappaMul = BuildBinaryNode(builder, kappaConst, cubeMul, "Mul");
    auto innerAdd = BuildBinaryNode(builder, inputX, kappaMul, "Add");
    auto betaMul = BuildBinaryNode(builder, betaConst, innerAdd, "Mul");
    auto act = BuildUnaryNode(builder, betaMul, "Tanh");
    auto add = BuildBinaryNode(builder, addConst, act, "Add");
    auto mul0 = BuildBinaryNode(builder, inputX, mulConst, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    auto sink = BuildUnaryNode(builder, cubeMul, "Abs");
    SetElementwiseDescs(squareMul, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetElementwiseDescs(cubeMul, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetElementwiseDescs(kappaMul, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(innerAdd, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetElementwiseDescs(betaMul, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetUnaryDescs(act, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetUnaryDescs(sink, DT_FLOAT, param.dims);
    return builder.BuildAndReset({mul1, sink});
}

// build a full tanh gelu graph where the boundary input itself is a Const node holding xValue,
// and the 0.5 const slot on mul0 holds mulConstValue. mul0 = Mul(mulConst, inputX) so inputX sits
// on input x2, the exact input the const-read logic reads first: the tanh boundary exclusion via
// the squareMul carrier must keep x's value from being mistaken for the 0.5 const
shared_ptr<Graph> BuildTanhBoundaryConstXGraph(const float xValue, const float mulConstValue)
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_tanh_boundary_const_x_test");
    auto inputX = builder.CreateConst(vector<float>{xValue}, vector<int64_t>{1});
    auto kappaConst = builder.CreateConst(vector<float>{0.044715F}, vector<int64_t>{1});
    auto betaConst = builder.CreateConst(vector<float>{0.79788456F}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{mulConstValue}, vector<int64_t>{1});
    auto squareMul = BuildBinaryNode(builder, inputX, inputX, "Mul");
    auto cubeMul = BuildBinaryNode(builder, squareMul, inputX, "Mul");
    auto kappaMul = BuildBinaryNode(builder, kappaConst, cubeMul, "Mul");
    auto innerAdd = BuildBinaryNode(builder, inputX, kappaMul, "Add");
    auto betaMul = BuildBinaryNode(builder, betaConst, innerAdd, "Mul");
    auto act = BuildUnaryNode(builder, betaMul, "Tanh");
    auto add = BuildBinaryNode(builder, addConst, act, "Add");
    auto mul0 = BuildBinaryNode(builder, mulConst, inputX, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetElementwiseDescs(squareMul, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetElementwiseDescs(cubeMul, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetElementwiseDescs(kappaMul, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(innerAdd, DT_FLOAT, param.dims, DT_FLOAT, false);
    SetElementwiseDescs(betaMul, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetUnaryDescs(act, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// build a gelu graph where the 0.5 const on mul0 is not a scalar (dims {2}): neither mul0 nor
// mul1 provides a parseable const, the "cannot get 0.5 const" branch must reject the fusion
shared_ptr<Graph> BuildNonScalarMulConstGraph()
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_non_scalar_mul_const_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto divConst = builder.CreateConst(vector<float>{1.41421F}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{0.5F, 0.5F}, vector<int64_t>{2});
    auto div = BuildBinaryNode(builder, inputX, divConst, "RealDiv");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, erf0, addConst, "Add");
    auto mul0 = BuildBinaryNode(builder, inputX, mulConst, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetElementwiseDescs(div, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetInDesc(*mul0.GetProducer(), 0, DT_FLOAT, param.dims);
    SetInDesc(*mul0.GetProducer(), 1, DT_FLOAT, {2});
    SetOutDesc(mul0, DT_FLOAT, param.dims);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// build an erf graph whose div const is a bf16 scalar: the const dtype whitelist only accepts
// fp32/fp16, so the fusion must be skipped even though the value is the nearest of sqrt(2)
shared_ptr<Graph> BuildBf16ConstGraph()
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_bf16_const_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto divConst = builder.CreateConst(vector<uint16_t>{0x3FB5}, vector<int64_t>{1}, DT_BF16); // bf16 bits of sqrt(2)
    auto addConst = builder.CreateConst(vector<float>{1.0F}, vector<int64_t>{1});
    auto mulConst = builder.CreateConst(vector<float>{0.5F}, vector<int64_t>{1});
    auto div = BuildBinaryNode(builder, inputX, divConst, "RealDiv");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, erf0, addConst, "Add");
    auto mul0 = BuildBinaryNode(builder, inputX, mulConst, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetInDesc(*div.GetProducer(), 0, DT_FLOAT, param.dims);
    SetInDesc(*div.GetProducer(), 1, DT_BF16, {1});
    SetOutDesc(div, DT_FLOAT, param.dims);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetElementwiseDescs(add, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// build an erf graph where the add const is not a scalar (dims {2}): the shared scalar
// validation in ParseScalarValue must reject the fusion
shared_ptr<Graph> BuildNonScalarAddConstGraph()
{
    GeluGraphParam param;
    EsGraphBuilder builder("gelu_v2_non_scalar_add_const_test");
    auto inputX = builder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, param.dims);
    SetOutDesc(inputX, DT_FLOAT, param.dims);
    auto divConst = builder.CreateConst(vector<float>{1.41421F}, vector<int64_t>{1});
    auto addConst = builder.CreateConst(vector<float>{1.0F, 1.0F}, vector<int64_t>{2});
    auto mulConst = builder.CreateConst(vector<float>{0.5F}, vector<int64_t>{1});
    auto div = BuildBinaryNode(builder, inputX, divConst, "RealDiv");
    auto erf0 = BuildUnaryNode(builder, div, "Erf");
    auto add = BuildBinaryNode(builder, erf0, addConst, "Add");
    auto mul0 = BuildBinaryNode(builder, inputX, mulConst, "Mul");
    auto mul1 = BuildBinaryNode(builder, mul0, add, "Mul");
    SetElementwiseDescs(div, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetUnaryDescs(erf0, DT_FLOAT, param.dims);
    SetInDesc(*add.GetProducer(), 0, DT_FLOAT, param.dims);
    SetInDesc(*add.GetProducer(), 1, DT_FLOAT, {2});
    SetOutDesc(add, DT_FLOAT, param.dims);
    SetElementwiseDescs(mul0, DT_FLOAT, param.dims, DT_FLOAT, true);
    SetElementwiseDescs(mul1, DT_FLOAT, param.dims, DT_FLOAT, false);
    return builder.BuildAndReset({mul1});
}

// UT stub for rtGetSocSpec: the pass gates on NpuArch via this API and the UT must control the
// arch per test case. The weak definition is effective because the UT executable does not link
// the runtime lib, feeding the arch from the ASCEND_NPU_ARCH env variable (same convention as
// the opbase runtime_stub.cpp).
extern "C" {
typedef int32_t rtError_t;
static const int32_t RT_ERROR_NONE = 0;
rtError_t rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen);
}

__attribute__((weak)) rtError_t rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen)
{
    const char* arch = std::getenv("ASCEND_NPU_ARCH");
    if (arch == nullptr || std::strcmp(label, "version") != 0 || std::strcmp(key, "NpuArch") != 0) {
        return static_cast<rtError_t>(1);
    }
    (void)std::snprintf(val, maxLen, "%s", arch);
    return RT_ERROR_NONE;
}

static void SetNpuArch(const char* arch) { (void)setenv("ASCEND_NPU_ARCH", arch, 1); }

static void SetPlatform(const string& soc, const int32_t npuArch)
{
    PlatformInfo platformInfo;
    OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = soc;
    optiCompilationInfo.soc_version = soc;
    PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
    SetNpuArch(std::to_string(npuArch).c_str());
}
} // namespace

class GeluV2ONNXFusionPassTest : public testing::Test {
protected:
    void SetUp() override { SetPlatform("Ascend950", kArch950); }

    // verify the graph contains exactly one GeluV2 node with the expected approximate attr,
    // input/output desc and input mapping, and no residual source ops
    void ExpectGeluV2Fused(const shared_ptr<Graph>& graph, const string& expectedApproximate, DataType expectedDtype,
                           const vector<int64_t>& expectedDims)
    {
        int32_t geluCount = 0;
        int32_t residualCount = 0;
        for (auto node : graph->GetAllNodes()) {
            AscendString type;
            node.GetType(type);
            if ((type == "RealDiv") || (type == "Erf") || (type == "Tanh") || (type == "Add") || (type == "Mul")) {
                residualCount++;
            }
            if (type == "GeluV2") {
                geluCount++;
                // the ES api omits attrs equal to the IR default, a missing attr means "none"
                AscendString approximate;
                string approximateStr = "none";
                if (node.GetAttr(AscendString("approximate"), approximate) == GRAPH_SUCCESS) {
                    approximateStr = string(approximate.GetString());
                }
                EXPECT_EQ(approximateStr, expectedApproximate);
                TensorDesc inputDesc;
                node.GetInputDesc(0, inputDesc);
                EXPECT_EQ(inputDesc.GetDataType(), expectedDtype);
                EXPECT_EQ(inputDesc.GetShape().GetDims(), expectedDims);
                TensorDesc outputDesc;
                node.GetOutputDesc(0, outputDesc);
                EXPECT_EQ(outputDesc.GetDataType(), expectedDtype);
                EXPECT_EQ(outputDesc.GetShape().GetDims(), expectedDims);
                // verify the input comes from the source inputX node
                auto src = node.GetInDataNodesAndPortIndexs(0);
                ASSERT_NE(src.first, nullptr);
                AscendString srcName;
                src.first->GetName(srcName);
                EXPECT_NE(string(srcName.GetString()).find("x"), string::npos);
            }
        }
        EXPECT_EQ(geluCount, 1);
        EXPECT_EQ(residualCount, 0);
    }
};

TEST_F(GeluV2ONNXFusionPassTest, patternTest)
{
    ops::GeluV2ONNXFusionPass pass;
    vector<PatternUniqPtr> patterns = pass.Patterns();
    EXPECT_EQ(patterns.size(), kExpectedPatternCount);
}

TEST_F(GeluV2ONNXFusionPassTest, erfRealDivMul0ConstFp32Success)
{
    GeluGraphParam param;
    param.divConst = 1.41421F;
    param.dims = {1, 512, 3072};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, erfRealDivMul1ConstFp32Success)
{
    GeluGraphParam param;
    param.mul1ConstFamily = true;
    param.divConst = 1.41421F;
    param.dims = {1, 3, 224, 224};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, erfRealDivMul0ConstFp16XSuccess)
{
    GeluGraphParam param;
    param.xDtype = DT_FLOAT16;
    param.divConst = 1.41421F;
    param.dims = {2, 32, 128};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_FLOAT16, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, erfRealDivInvalidDivConstNotChanged)
{
    GeluGraphParam param;
    param.divConst = 1.41456F; // tolerance is 1e-5 for fp32, this must not fuse
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, erfTrueDivFp16ConstOrderSwappedSuccess)
{
    GeluGraphParam param;
    param.xDtype = DT_FLOAT16;
    param.useTrueDiv = true;
    param.fp16Const = true;
    param.divConst = 0.70703125F; // fp16 nearest value of 1/sqrt(2)
    param.addConstFirst = true;   // Add(const, erf)
    param.mul0First = true;       // Mul(const, inputX)
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_FLOAT16, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, erfTrueDivFp32Success)
{
    GeluGraphParam param;
    param.useTrueDiv = true;
    param.divConst = 0.70710677F;
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, erfTrueDivConstAtDivInput0NotChanged)
{
    // div = Mul(const, inputX), the legacy pass does not support const on div input 0
    shared_ptr<Graph> graph = BuildTrueDivConstFirstGraph(0.70710677F);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhFullCanonicalSuccess)
{
    // the exact PyTorch onnx export shape: const-first kappa/beta/one, 0.5 on mul0, reading orders
    GeluGraphParam param;
    param.useTanh = true;
    param.addConstFirst = true;
    param.dims = {1, 512, 3072};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "tanh", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhFullMul1ConstSuccess)
{
    GeluGraphParam param;
    param.useTanh = true;
    param.mul1ConstFamily = true;
    param.addConstFirst = true;
    param.mul1First = true;
    param.dims = {1, 3, 224, 224};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "tanh", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhFullConstSecondOrderSwappedSuccess)
{
    // kappa/beta consts on the second input and the outer muls swapped
    GeluGraphParam param;
    param.useTanh = true;
    param.kappaConstFirst = false;
    param.betaConstFirst = false;
    param.mul0First = true;
    param.mul1First = true;
    param.dims = {4, 64};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "tanh", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhFullInvalidBetaNotChanged)
{
    // a beta of sqrt(2) belongs to the erf formula, the tanh formula must reject it
    GeluGraphParam param;
    param.useTanh = true;
    param.betaConst = 1.41421356F;
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhFullInvalidKappaNotChanged)
{
    GeluGraphParam param;
    param.useTanh = true;
    param.kappaConst = 0.1F;
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, simplifiedTanhNotChanged)
{
    // the legacy simplified tanh formula (no cubic term) is no longer matched: the kernel
    // computes the full approximation, fusing the simplified shape would change the numerics
    shared_ptr<Graph> graph = BuildLegacySimplifiedTanhGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, erfWithTanhConstNotChanged)
{
    // erf graph with the tanh div const must not fuse
    GeluGraphParam param;
    param.divConst = 1.25331413731550F;
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, addConstNotOneNotChanged)
{
    shared_ptr<Graph> graph = BuildInvalidAddConstGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, nonScalarDivConstNotChanged)
{
    shared_ptr<Graph> graph = BuildNonScalarDivConstGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, boundaryConstXWithInvalidMulConstNotChanged)
{
    // inputX is a Const(0.5) node but the real mul const is 2.0: the graph computes 2.0*inputX*(1+erf(inputX/sqrt(2)))
    // instead of gelu(inputX), the const value on inputX must not be mistaken for the 0.5 const
    shared_ptr<Graph> graph = BuildBoundaryConstXGraph(0.5F, 2.0F);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, boundaryConstXValidMulConstFused)
{
    // inputX is a Const(0.5) node and the real mul const is 0.5: the graph still computes gelu(inputX),
    // the boundary const must not be rejected by the inputX-exclusion logic.
    // no ExpectGeluV2Fused here: the gelu input producer is the boundary Const node whose
    // auto-generated name does not contain "x", unlike the named input in the other tests
    shared_ptr<Graph> graph = BuildBoundaryConstXGraph(0.5F, 0.5F);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
}

TEST_F(GeluV2ONNXFusionPassTest, unsupportedDtypeNotChanged)
{
    GeluGraphParam param;
    param.xDtype = DT_INT32;
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, unsupportedPlatformNotChanged)
{
    // the Ascend910_93 family reports NpuArch 2201, the arch guard must reject it; SetUp
    // restores the Ascend950 platform for the next test
    SetPlatform("Ascend910_93", kArch910_93);
    GeluGraphParam param;
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, archQueryFailedNotChanged)
{
    // rtGetSocSpec fails (env unset in the stub): IsDav3510Arch falls back to false with a
    // warning, the fusion must be skipped
    (void)unsetenv("ASCEND_NPU_ARCH");
    GeluGraphParam param;
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, bf16InputSuccess)
{
    GeluGraphParam param;
    param.xDtype = DT_BF16;
    param.divConst = 1.41421F;
    param.dims = {2, 32, 128};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_BF16, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, multiConsumerIntermediateNotChanged)
{
    // the Erf output is also consumed by an Abs node outside the pattern, removing the matched
    // subgraph would break that consumer, so the fusion must be skipped
    shared_ptr<Graph> graph = BuildMultiConsumerGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhMultiConsumerIntermediateNotChanged)
{
    // the cubeMul output is also consumed by an Abs node outside the pattern, exercising the
    // tanh branch of the 8-node single-consumer chain
    shared_ptr<Graph> graph = BuildTanhMultiConsumerGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhBoundaryConstXWithInvalidMulConstNotChanged)
{
    // the boundary input is a Const(0.5) node but the real mul const is 2.0: the graph computes
    // 2.0*x*(1+tanh(...)) instead of gelu(x), the const value on inputX must not be mistaken
    // for the 0.5 const via the squareMul carrier path
    shared_ptr<Graph> graph = BuildTanhBoundaryConstXGraph(0.5F, 2.0F);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhBoundaryConstXValidMulConstFused)
{
    // the boundary input is a Const(0.5) node and the real mul const is 0.5: the graph still
    // computes gelu(x), the boundary const must not be rejected by the x-exclusion logic.
    // no ExpectGeluV2Fused here: the gelu input producer is the boundary Const node whose
    // auto-generated name does not contain "x", unlike the named input in the other tests
    shared_ptr<Graph> graph = BuildTanhBoundaryConstXGraph(0.5F, 0.5F);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
}

TEST_F(GeluV2ONNXFusionPassTest, trueDivScalarXNotChanged)
{
    // legacy restriction: for the TrueDiv(Mul) div node, the boundary input must not be a scalar
    GeluGraphParam param;
    param.useTrueDiv = true;
    param.divConst = 0.70710677F;
    param.dims = {1};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, realDivScalarXFused)
{
    // the scalar-inputX restriction is TrueDiv-only: RealDiv with a scalar inputX still fuses
    GeluGraphParam param;
    param.divConst = 1.41421F;
    param.dims = {1};
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, nonScalarMulConstNotChanged)
{
    // the 0.5 const on mul0 is not a scalar, neither mul0 nor mul1 provides a parseable const
    shared_ptr<Graph> graph = BuildNonScalarMulConstGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, unsupportedConstDtypeNotChanged)
{
    // the div const is a bf16 scalar: the const dtype whitelist only accepts fp32/fp16, the
    // fusion must be skipped even though the bf16 value is the nearest of sqrt(2)
    shared_ptr<Graph> graph = BuildBf16ConstGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, nonScalarAddConstNotChanged)
{
    // the add const is not a scalar (dims {2}), the shared scalar validation must reject it
    shared_ptr<Graph> graph = BuildNonScalarAddConstGraph();
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), GRAPH_NOT_CHANGED);
}

TEST_F(GeluV2ONNXFusionPassTest, erfRealDivFp16ConstSuccess)
{
    // fp16 consts are quantized to the nearest fp16 value, covered by the fp16 tolerance
    GeluGraphParam param;
    param.fp16Const = true;
    param.divConst = 1.4140625F; // fp16 nearest value of sqrt(2)
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "none", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhFullFp16ConstSuccess)
{
    // fp16 consts are quantized to the nearest fp16 value, covered by the kappa/beta tolerances
    GeluGraphParam param;
    param.useTanh = true;
    param.fp16Const = true;
    param.kappaConst = 0.044708251953125F; // fp16 nearest value of 0.044715
    param.betaConst = 0.7978515625F;       // fp16 nearest value of sqrt(2 / pi)
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "tanh", DT_FLOAT, param.dims);
}

TEST_F(GeluV2ONNXFusionPassTest, tanhFullFp16ConstSecondOrderSwappedSuccess)
{
    GeluGraphParam param;
    param.useTanh = true;
    param.fp16Const = true;
    param.kappaConstFirst = false;
    param.betaConstFirst = false;
    param.mul0First = true;
    param.kappaConst = 0.044708251953125F; // fp16 nearest value of 0.044715
    param.betaConst = 0.7978515625F;       // fp16 nearest value of sqrt(2 / pi)
    shared_ptr<Graph> graph = BuildGeluGraph(param);
    CustomPassContext passContext;
    ops::GeluV2ONNXFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    ExpectGeluV2Fused(graph, "tanh", DT_FLOAT, param.dims);
}
