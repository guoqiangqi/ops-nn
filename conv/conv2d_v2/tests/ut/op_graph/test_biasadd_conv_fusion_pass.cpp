/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <string>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "compliant_node_builder.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../op_graph/fusion_pass/biasadd_conv_fusion_pass.h"

using namespace ge;
using namespace fe;
using namespace fusion;
using namespace Ops::NN::Conv;
using namespace BiasaddConvFusion;

namespace {

//
//

static void SetOutputDesc(GNode& node, int32_t outIndex, const std::vector<int64_t>& dims,
                          Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    node.UpdateOutputDesc(outIndex, desc);
}

static void SetInputDesc(GNode& node, int32_t inIndex, const std::vector<int64_t>& dims,
                         Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    node.UpdateInputDesc(inIndex, desc);
}

static es::EsTensorHolder BuildConstNode(es::EsGraphBuilder& builder, const std::string& name,
                                         const std::vector<int64_t>& dims, Format format, DataType dtype)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name(name.c_str())
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    SetOutputDesc(node, 0, dims, format, dtype);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildConstNodeWithValue(es::EsGraphBuilder& builder, const std::string& name,
                                                  const std::vector<int64_t>& dims, Format format,
                                                  DataType dtype)
{
    auto holder = BuildConstNode(builder, name, dims, format, dtype);
    auto node = holder.GetProducer();
    TensorDesc desc;
    if (node == nullptr || node->GetOutputDesc(0, desc) != GRAPH_SUCCESS) {
        return holder;
    }

    size_t elementCount = 1U;
    for (const int64_t dim : dims) {
        if (dim <= 0) {
            elementCount = 0U;
            break;
        }
        elementCount *= static_cast<size_t>(dim);
    }
    const size_t elementBytes = (dtype == DT_FLOAT16) ? 2U : 4U;
    std::vector<uint8_t> bytes(elementCount * elementBytes, 0U);
    Tensor value(desc, bytes);
    node->SetAttr("value", value);
    return holder;
}

static es::EsTensorHolder BuildConstNodeWithValueMissingDesc(es::EsGraphBuilder& builder,
                                                             const std::string& name,
                                                             const std::vector<int64_t>& valueDims,
                                                             Format valueFormat, DataType valueDtype)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name(name.c_str())
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    TensorDesc valueDesc(Shape(valueDims), valueFormat, valueDtype);
    valueDesc.SetOriginShape(Shape(valueDims));
    valueDesc.SetOriginFormat(valueFormat);
    size_t elementCount = 1U;
    for (const int64_t dim : valueDims) {
        if (dim <= 0) {
            elementCount = 0U;
            break;
        }
        elementCount *= static_cast<size_t>(dim);
    }
    const size_t elementBytes = (valueDtype == DT_FLOAT16) ? 2U : 4U;
    std::vector<uint8_t> bytes(elementCount * elementBytes, 0U);
    Tensor value(valueDesc, bytes);
    node.SetAttr("value", value);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildConstNodeWithForcedPayload(es::EsGraphBuilder& builder,
                                                          const std::string& name,
                                                          const std::vector<int64_t>& dims,
                                                          Format format, DataType dtype,
                                                          size_t elementCount)
{
    auto holder = BuildConstNode(builder, name, dims, format, dtype);
    auto node = holder.GetProducer();
    TensorDesc desc;
    if (node == nullptr || node->GetOutputDesc(0, desc) != GRAPH_SUCCESS) {
        return holder;
    }
    const size_t elementBytes = dtype == DT_FLOAT16 ? 2U : 4U;
    std::vector<uint8_t> bytes(elementCount * elementBytes, 0U);
    Tensor value(desc, bytes);
    node->SetAttr("value", value);
    return holder;
}

static es::EsTensorHolder BuildConstNodeWithOutputAndValueDescs(es::EsGraphBuilder& builder,
                                                                 const std::string& name,
                                                                 const TensorDesc& outputDesc,
                                                                 const TensorDesc& valueDesc,
                                                                 size_t elementCount)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name(name.c_str())
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    if (node.UpdateOutputDesc(0, outputDesc) != GRAPH_SUCCESS) {
        return es::EsTensorHolder();
    }
    const size_t elementBytes = valueDesc.GetDataType() == DT_FLOAT16 ? 2U : 4U;
    Tensor value(valueDesc, std::vector<uint8_t>(elementCount * elementBytes, 0U));
    if (node.SetAttr("value", value) != GRAPH_SUCCESS) {
        return es::EsTensorHolder();
    }
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildVariableNode(es::EsGraphBuilder& builder, const std::string& name,
                                            const std::vector<int64_t>& dims, Format format, DataType dtype)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Variable")
        .Name(name.c_str())
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    SetOutputDesc(node, 0, dims, format, dtype);
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildConvNode(es::EsGraphBuilder& builder, const std::string& name,
                                        const std::string& convType, const es::EsTensorHolder& x,
                                        const es::EsTensorHolder& filter,
                                        std::vector<int64_t> strides,
                                        std::vector<int64_t> pads,
                                        const std::string& dataFormat)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType(convType.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 1);

    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    AscendString fmtStr(dataFormat.c_str());
    node.SetAttr("data_format", fmtStr);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildConvNodeWithBias(es::EsGraphBuilder& builder, const std::string& name,
                                                const std::string& convType, const es::EsTensorHolder& x,
                                                const es::EsTensorHolder& filter,
                                                const es::EsTensorHolder& bias,
                                                std::vector<int64_t> strides,
                                                std::vector<int64_t> pads,
                                                const std::string& dataFormat)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType(convType.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), node, 1);
    es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), node, 2);

    node.SetAttr("strides", strides);
    node.SetAttr("pads", pads);
    AscendString fmtStr(dataFormat.c_str());
    node.SetAttr("data_format", fmtStr);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildAddNode(es::EsGraphBuilder& builder, const std::string& name,
                                       const es::EsTensorHolder& x1, const es::EsTensorHolder& x2)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *x2.GetProducer(), x2.GetProducerOutIndex(), node, 1);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildBiasAddNode(es::EsGraphBuilder& builder, const std::string& name,
                                           const es::EsTensorHolder& x, const es::EsTensorHolder& bias)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), node, 1);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildReshapeNode(es::EsGraphBuilder& builder, const std::string& name,
                                           const es::EsTensorHolder& x, const es::EsTensorHolder& shape)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();

    es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), node, 0);
    es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), node, 1);

    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static es::EsTensorHolder BuildIdentityNode(es::EsGraphBuilder& builder, const std::string& name,
                                             const es::EsTensorHolder& input)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("Identity")
        .Name(name.c_str())
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    if (es::AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0) !=
        GRAPH_SUCCESS) {
        return es::EsTensorHolder();
    }
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

static GNode BuildStreamSwitchNode(es::EsGraphBuilder& builder, const std::string& name,
                                   const es::EsTensorHolder& input)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
        .OpType("StreamSwitch")
        .Name(name.c_str())
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*graph, *input.GetProducer(), input.GetProducerOutIndex(), node, 0);
    return node;
}

static TensorDesc MakeP0TensorDesc(const std::vector<int64_t>& dims, Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    return desc;
}

static Tensor MakeP0ConstTensor(const TensorDesc& desc, size_t elementCount)
{
    std::vector<float> values(elementCount, 1.0F);
    std::vector<uint8_t> bytes(values.size() * sizeof(float));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return Tensor(desc, bytes);
}

static GNode AddP0SourceNode(Graph& graph, const std::string& name, const std::string& type,
                             const TensorDesc& desc, const Tensor* constValue = nullptr)
{
    es::CompliantNodeBuilder::AnyTypeOperator sourceOp(name.c_str(), type.c_str());
    sourceOp.OutputRegister("y");
    sourceOp.UpdateOutputDesc(static_cast<uint32_t>(0), desc);
    if (constValue != nullptr) {
        Tensor value = *constValue;
        sourceOp.SetAttr("value", value);
    }
    return graph.AddNodeByOp(sourceOp);
}

struct P0ParentGraphCase {
    std::shared_ptr<Graph> parentGraph;
    std::shared_ptr<Graph> childGraph;
};

static P0ParentGraphCase BuildP0ParentConstMappedConvAddGraph(const std::vector<int64_t>& biasDims,
                                                              const std::string& parentSourceType = "Const",
                                                              bool parentHasValue = true)
{
    const TensorDesc inputDesc = MakeP0TensorDesc({1, 56, 56, 64}, FORMAT_NHWC, DT_FLOAT);
    const TensorDesc filterDesc = MakeP0TensorDesc({64, 1, 1, 64}, FORMAT_NHWC, DT_FLOAT);
    const TensorDesc biasDesc = MakeP0TensorDesc(biasDims, FORMAT_NHWC, DT_FLOAT);
    const TensorDesc outputDesc = MakeP0TensorDesc({1, 28, 28, 64}, FORMAT_NHWC, DT_FLOAT);

    auto parentGraph = std::make_shared<Graph>("p0_parent_const_graph");
    const Tensor parentConstTensor = MakeP0ConstTensor(biasDesc,
        biasDims.empty() ? 0U : static_cast<size_t>(biasDims.back() > 0 ? biasDims.back() : 0));
    GNode parentSource = AddP0SourceNode(*parentGraph, "parent_bias_source", parentSourceType,
                                         biasDesc,
                                         parentSourceType == "Const" && parentHasValue ? &parentConstTensor : nullptr);

    es::CompliantNodeBuilder::AnyTypeOperator parentOp("parent_call", "PartitionedCall");
    parentOp.DynamicInputRegister("args", 1);
    parentOp.DynamicOutputRegister("output", 1);
    parentOp.SubgraphRegister("f", false);
    parentOp.SubgraphCountRegister("f", 1);
    parentOp.UpdateInputDesc(static_cast<uint32_t>(0), biasDesc);
    parentOp.UpdateOutputDesc(static_cast<uint32_t>(0), biasDesc);
    parentOp.SetSubgraphInstanceName(0, "p0_child_graph");
    GNode parentNode = parentGraph->AddNodeByOp(parentOp);
    if (parentGraph->AddDataEdge(parentSource, 0, parentNode, 0) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }

    Graph childGraph("p0_child_graph");
    GNode xNode = AddP0SourceNode(childGraph, "x", "Data", inputDesc);
    GNode filterNode = AddP0SourceNode(childGraph, "filter", "Data", filterDesc);
    GNode biasNode = AddP0SourceNode(childGraph, "bias_data", "Data", biasDesc);
    int64_t parentIndex = 0;
    biasNode.SetAttr("_parent_node_index", parentIndex);

    es::CompliantNodeBuilder::AnyTypeOperator convOp("conv", "Conv2D");
    convOp.InputRegister("x");
    convOp.InputRegister("filter");
    convOp.OptionalInputRegister("bias");
    convOp.OptionalInputRegister("offset_w");
    convOp.OutputRegister("y");
    convOp.UpdateInputDesc(static_cast<uint32_t>(0), inputDesc);
    convOp.UpdateInputDesc(static_cast<uint32_t>(1), filterDesc);
    convOp.UpdateOutputDesc(static_cast<uint32_t>(0), outputDesc);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    convOp.SetAttr("strides", strides);
    convOp.SetAttr("pads", pads);
    AscendString dataFormat("NHWC");
    convOp.SetAttr("data_format", dataFormat);
    GNode convNode = childGraph.AddNodeByOp(convOp);
    if (childGraph.AddDataEdge(xNode, 0, convNode, 0) != GRAPH_SUCCESS ||
        childGraph.AddDataEdge(filterNode, 0, convNode, 1) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }

    es::CompliantNodeBuilder::AnyTypeOperator addOp("add", "Add");
    addOp.InputRegister("x1");
    addOp.InputRegister("x2");
    addOp.OutputRegister("y");
    addOp.UpdateInputDesc(static_cast<uint32_t>(0), outputDesc);
    addOp.UpdateInputDesc(static_cast<uint32_t>(1), biasDesc);
    addOp.UpdateOutputDesc(static_cast<uint32_t>(0), outputDesc);
    GNode addNode = childGraph.AddNodeByOp(addOp);
    if (childGraph.AddDataEdge(convNode, 0, addNode, 0) != GRAPH_SUCCESS ||
        childGraph.AddDataEdge(biasNode, 0, addNode, 1) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }
    if (childGraph.SetOutputs({{addNode, 0}}) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }

    if (parentNode.SetSubgraph("f", childGraph) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }
    std::shared_ptr<Graph> attachedChild;
    if (parentNode.GetSubgraph(0, attachedChild) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }
    return {parentGraph, attachedChild};
}

static Tensor MakeP0Int64ConstTensor(const TensorDesc& desc, size_t elementCount)
{
    std::vector<int64_t> values(elementCount, 1);
    std::vector<uint8_t> bytes(values.size() * sizeof(int64_t));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return Tensor(desc, bytes);
}

static P0ParentGraphCase BuildP0ParentConstMappedConv3DReshapeGraph(bool biasMapped = true,
                                                                    bool shapeMapped = true)
{
    const TensorDesc inputDesc = MakeP0TensorDesc({1, 4, 8, 8, 8}, FORMAT_ND, DT_FLOAT);
    const TensorDesc filterDesc = MakeP0TensorDesc({4, 4, 1, 1, 1}, FORMAT_NCDHW, DT_FLOAT);
    const TensorDesc biasDesc = MakeP0TensorDesc({4}, FORMAT_ND, DT_FLOAT);
    const TensorDesc shapeDesc = MakeP0TensorDesc({5}, FORMAT_ND, DT_INT64);
    const TensorDesc outputDesc = MakeP0TensorDesc({1, 4, 8, 8, 8}, FORMAT_ND, DT_FLOAT);

    auto parentGraph = std::make_shared<Graph>("p0_parent_r_shape_graph");
    const Tensor parentBiasTensor = MakeP0ConstTensor(biasDesc, 4U);
    const Tensor parentShapeTensor = MakeP0Int64ConstTensor(shapeDesc, 5U);
    GNode parentBias;
    GNode parentShape;
    if (biasMapped) {
        parentBias = AddP0SourceNode(*parentGraph, "parent_bias_const", "Const",
                                     biasDesc, &parentBiasTensor);
    }
    if (shapeMapped) {
        parentShape = AddP0SourceNode(*parentGraph, "parent_shape_const", "Const",
                                      shapeDesc, &parentShapeTensor);
    }

    es::CompliantNodeBuilder::AnyTypeOperator parentOp("parent_call", "PartitionedCall");
    const int32_t parentInputCount = static_cast<int32_t>(biasMapped) + static_cast<int32_t>(shapeMapped);
    parentOp.DynamicInputRegister("args", parentInputCount);
    parentOp.DynamicOutputRegister("output", 1);
    parentOp.SubgraphRegister("f", false);
    parentOp.SubgraphCountRegister("f", 1);
    int32_t parentInputIndex = 0;
    if (biasMapped) {
        parentOp.UpdateInputDesc(static_cast<uint32_t>(parentInputIndex++), biasDesc);
    }
    if (shapeMapped) {
        parentOp.UpdateInputDesc(static_cast<uint32_t>(parentInputIndex++), shapeDesc);
    }
    parentOp.UpdateOutputDesc(static_cast<uint32_t>(0), biasDesc);
    parentOp.SetSubgraphInstanceName(0, "p0_r_child_graph");
    GNode parentNode = parentGraph->AddNodeByOp(parentOp);
    parentInputIndex = 0;
    if (biasMapped && parentGraph->AddDataEdge(parentBias, 0, parentNode, parentInputIndex++) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }
    if (shapeMapped && parentGraph->AddDataEdge(parentShape, 0, parentNode, parentInputIndex++) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }

    Graph childGraph("p0_r_child_graph");
    GNode xNode = AddP0SourceNode(childGraph, "x", "Data", inputDesc);
    GNode filterNode = AddP0SourceNode(childGraph, "filter", "Data", filterDesc);
    GNode biasNode;
    GNode shapeNode;
    if (biasMapped) {
        biasNode = AddP0SourceNode(childGraph, "bias_data", "Data", biasDesc);
        int64_t biasParentIndex = 0;
        biasNode.SetAttr("_parent_node_index", biasParentIndex);
    } else {
        biasNode = AddP0SourceNode(childGraph, "bias_const", "Const", biasDesc, &parentBiasTensor);
    }
    if (shapeMapped) {
        shapeNode = AddP0SourceNode(childGraph, "shape_data", "Data", shapeDesc);
        int64_t shapeParentIndex = biasMapped ? 1 : 0;
        shapeNode.SetAttr("_parent_node_index", shapeParentIndex);
    } else {
        shapeNode = AddP0SourceNode(childGraph, "shape_const", "Const", shapeDesc, &parentShapeTensor);
    }

    es::CompliantNodeBuilder::AnyTypeOperator convOp("conv3d", "Conv3D");
    convOp.InputRegister("x");
    convOp.InputRegister("filter");
    convOp.OptionalInputRegister("bias");
    convOp.OutputRegister("y");
    convOp.UpdateInputDesc(static_cast<uint32_t>(0), inputDesc);
    convOp.UpdateInputDesc(static_cast<uint32_t>(1), filterDesc);
    convOp.UpdateOutputDesc(static_cast<uint32_t>(0), outputDesc);
    convOp.SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1, 1});
    convOp.SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0, 0, 0});
    AscendString dataFormat("NCDHW");
    convOp.SetAttr("data_format", dataFormat);
    GNode convNode = childGraph.AddNodeByOp(convOp);
    if (childGraph.AddDataEdge(xNode, 0, convNode, 0) != GRAPH_SUCCESS ||
        childGraph.AddDataEdge(filterNode, 0, convNode, 1) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }

    es::CompliantNodeBuilder::AnyTypeOperator reshapeOp("reshape", "Reshape");
    reshapeOp.InputRegister("x");
    reshapeOp.InputRegister("shape");
    reshapeOp.OutputRegister("y");
    reshapeOp.UpdateInputDesc(static_cast<uint32_t>(0), biasDesc);
    reshapeOp.UpdateInputDesc(static_cast<uint32_t>(1), shapeDesc);
    reshapeOp.UpdateOutputDesc(static_cast<uint32_t>(0), biasDesc);
    GNode reshapeNode = childGraph.AddNodeByOp(reshapeOp);
    if (childGraph.AddDataEdge(biasNode, 0, reshapeNode, 0) != GRAPH_SUCCESS ||
        childGraph.AddDataEdge(shapeNode, 0, reshapeNode, 1) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }

    es::CompliantNodeBuilder::AnyTypeOperator addOp("add", "Add");
    addOp.InputRegister("x1");
    addOp.InputRegister("x2");
    addOp.OutputRegister("y");
    addOp.UpdateInputDesc(static_cast<uint32_t>(0), outputDesc);
    addOp.UpdateInputDesc(static_cast<uint32_t>(1), biasDesc);
    addOp.UpdateOutputDesc(static_cast<uint32_t>(0), outputDesc);
    GNode addNode = childGraph.AddNodeByOp(addOp);
    if (childGraph.AddDataEdge(convNode, 0, addNode, 0) != GRAPH_SUCCESS ||
        childGraph.AddDataEdge(reshapeNode, 0, addNode, 1) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }
    if (childGraph.SetOutputs({{addNode, 0}}) != GRAPH_SUCCESS ||
        parentNode.SetSubgraph("f", childGraph) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }
    std::shared_ptr<Graph> attachedChild;
    if (parentNode.GetSubgraph(0, attachedChild) != GRAPH_SUCCESS) {
        return {nullptr, nullptr};
    }
    return {parentGraph, attachedChild};
}

static std::shared_ptr<Graph> BuildP0DirectDataConvAddGraph(const std::string& convType,
                                                             const std::string& addType,
                                                             const std::vector<int64_t>& biasDims)
{
    const bool isConv3D = convType == "Conv3D";
    const std::vector<int64_t> dimsX = isConv3D ? std::vector<int64_t>{1, 4, 8, 8, 8}
                                                : std::vector<int64_t>{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter = isConv3D ? std::vector<int64_t>{4, 4, 1, 1, 1}
                                                      : std::vector<int64_t>{64, 1, 1, 64};
    const std::vector<int64_t> dimsOut = isConv3D ? std::vector<int64_t>{1, 4, 8, 8, 8}
                                                   : std::vector<int64_t>{1, 4, 4, 64};
    const Format dataFormat = isConv3D ? FORMAT_NCDHW : FORMAT_NHWC;
    const std::string dataFormatName = isConv3D ? "NCDHW" : "NHWC";
    auto graphBuilder = es::EsGraphBuilder("p0_direct_data_conv_add");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, dataFormat, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, dataFormat, DT_FLOAT);
    auto bias = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_ND, biasDims);
    auto convOutput = BuildConvNode(graphBuilder, "conv", convType, x, filter,
                                    isConv3D ? std::vector<int64_t>{1, 1, 1, 1, 1}
                                             : std::vector<int64_t>{1, 2, 2, 1},
                                    isConv3D ? std::vector<int64_t>{0, 0, 0, 0, 0, 0}
                                             : std::vector<int64_t>{1, 1, 1, 1},
                                    dataFormatName);
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, dataFormat, DT_FLOAT);
    auto addOutput = (addType == "BiasAdd") ? BuildBiasAddNode(graphBuilder, "add", convOutput, bias)
                                              : BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, dataFormat, DT_FLOAT);
    return graphBuilder.BuildAndReset({addOutput});
}

static std::shared_ptr<Graph> BuildP0DirectVariableConvBiasAddGraph(const std::string& convType,
                                                                     const std::vector<int64_t>& biasDims)
{
    const bool isConv3D = convType == "Conv3D";
    const std::vector<int64_t> dimsX = isConv3D ? std::vector<int64_t>{1, 4, 8, 8, 8}
                                                : std::vector<int64_t>{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter = isConv3D ? std::vector<int64_t>{4, 4, 1, 1, 1}
                                                      : std::vector<int64_t>{64, 1, 1, 64};
    const std::vector<int64_t> dimsOut = isConv3D ? std::vector<int64_t>{1, 4, 8, 8, 8}
                                                   : std::vector<int64_t>{1, 4, 4, 64};
    const Format dataFormat = isConv3D ? FORMAT_NCDHW : FORMAT_NHWC;
    const std::string dataFormatName = isConv3D ? "NCDHW" : "NHWC";
    auto graphBuilder = es::EsGraphBuilder("p0_direct_variable_conv_biasadd");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, dataFormat, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, dataFormat, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_variable", biasDims, FORMAT_ND, DT_FLOAT);
    auto convOutput = BuildConvNode(graphBuilder, "conv", convType, x, filter,
                                    isConv3D ? std::vector<int64_t>{1, 1, 1, 1, 1}
                                             : std::vector<int64_t>{1, 2, 2, 1},
                                    isConv3D ? std::vector<int64_t>{0, 0, 0, 0, 0, 0}
                                             : std::vector<int64_t>{1, 1, 1, 1},
                                    dataFormatName);
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, dataFormat, DT_FLOAT);
    auto addOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, dataFormat, DT_FLOAT);
    return graphBuilder.BuildAndReset({addOutput});
}

static std::shared_ptr<Graph> BuildP0DirectConstRGraph(const std::vector<int64_t>& biasDims,
                                                        DataType biasDtype = DT_FLOAT,
                                                        bool connectShape = true)
{
    const std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    const std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    const std::vector<int64_t> dimsShape{5};
    const std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};
    auto graphBuilder = es::EsGraphBuilder("p0_direct_const_r_graph");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithForcedPayload(graphBuilder, "bias_const", biasDims, FORMAT_ND,
                                                biasDtype, 4U);
    auto shape = graphBuilder.CreateInput(1, "shape_data", DT_INT64, FORMAT_ND, dimsShape);
    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    SetOutputDesc(*reshapeOutput.GetProducer(), 0, dimsOut, FORMAT_ND, biasDtype);
    if (!connectShape) {
        auto rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
        if (rawGraph->RemoveEdge(*shape.GetProducer(), shape.GetProducerOutIndex(),
                                 *reshapeOutput.GetProducer(), 1) != GRAPH_SUCCESS) {
            return nullptr;
        }
    }
    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    return graphBuilder.BuildAndReset({addOutput});
}

static std::shared_ptr<Graph> BuildP0DirectConstConvAddGraph(const std::string& convType,
                                                              const std::string& addType,
                                                              const std::vector<int64_t>& biasDims,
                                                              const std::vector<int64_t>& outputDims,
                                                              Format outputFormat,
                                                              const std::string& dataFormatName)
{
    const bool isConv3D = convType == "Conv3D";
    const std::vector<int64_t> dimsFilter = isConv3D ? std::vector<int64_t>{64, 1, 1, 1, 1}
                                                      : std::vector<int64_t>{64, 1, 1, 64};
    auto graphBuilder = es::EsGraphBuilder("p0_direct_const_conv_add_graph");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, outputFormat, outputDims);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, outputFormat, DT_FLOAT);
    auto bias = BuildConstNodeWithForcedPayload(graphBuilder, "bias_const", biasDims, FORMAT_ND,
                                                DT_FLOAT, 64U);
    auto convOutput = BuildConvNode(graphBuilder, "conv", convType, x, filter,
                                    isConv3D ? std::vector<int64_t>{1, 1, 1, 1, 1}
                                             : std::vector<int64_t>{1, 1, 1, 1},
                                    isConv3D ? std::vector<int64_t>{0, 0, 0, 0, 0, 0}
                                             : std::vector<int64_t>{0, 0, 0, 0},
                                    dataFormatName);
    SetOutputDesc(*convOutput.GetProducer(), 0, outputDims, outputFormat, DT_FLOAT);
    auto addOutput = addType == "BiasAdd" ? BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias)
                                            : BuildAddNode(graphBuilder, "add", convOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, outputDims, outputFormat, DT_FLOAT);
    return graphBuilder.BuildAndReset({addOutput});
}

struct DescSnapshot {
    bool readable = false;
    std::vector<int64_t> shape;
    std::vector<int64_t> originShape;
    int64_t dataType = 0;
    int64_t format = 0;
    int64_t originFormat = 0;
};

struct EdgeSnapshot {
    bool connected = false;
    std::string sourceName;
    std::string sourceType;
    int32_t sourceOutputIndex = -1;
};

struct NodeSnapshot {
    std::string name;
    std::string type;
    std::vector<EdgeSnapshot> inputs;
    std::vector<DescSnapshot> inputDescs;
    std::vector<DescSnapshot> outputDescs;
    std::vector<std::string> outputConsumers;
    std::vector<std::string> controlInputs;
    std::vector<std::string> controlOutputs;
    std::vector<std::pair<std::string, std::string>> attrs;
};

struct GraphSnapshot {
    bool valid = false;
    std::vector<NodeSnapshot> nodes;
    std::vector<std::string> leafOutputs;
};

static std::string GetNodeNameForSnapshot(const GNodePtr& node)
{
    if (node == nullptr) {
        return "<null>";
    }
    AscendString name;
    return node->GetName(name) == GRAPH_SUCCESS ? name.GetString() : "<unnamed>";
}

static std::string GetNodeTypeForSnapshot(const GNodePtr& node)
{
    if (node == nullptr) {
        return "<null>";
    }
    AscendString type;
    return node->GetType(type) == GRAPH_SUCCESS ? type.GetString() : "<unknown>";
}

static std::string GetNodeNameForSnapshot(const GNode& node)
{
    AscendString name;
    return node.GetName(name) == GRAPH_SUCCESS ? name.GetString() : "<unnamed>";
}

static std::string GetNodeTypeForSnapshot(const GNode& node)
{
    AscendString type;
    return node.GetType(type) == GRAPH_SUCCESS ? type.GetString() : "<unknown>";
}

static DescSnapshot CaptureDescSnapshot(const GNode& node, bool isInput, int32_t index)
{
    DescSnapshot result;
    TensorDesc desc;
    const auto status = isInput ? node.GetInputDesc(index, desc) : node.GetOutputDesc(index, desc);
    if (status != GRAPH_SUCCESS) {
        return result;
    }
    result.readable = true;
    result.shape = desc.GetShape().GetDims();
    result.originShape = desc.GetOriginShape().GetDims();
    result.dataType = static_cast<int64_t>(desc.GetDataType());
    result.format = static_cast<int64_t>(desc.GetFormat());
    result.originFormat = static_cast<int64_t>(desc.GetOriginFormat());
    return result;
}

static bool EqualDescSnapshot(const DescSnapshot& lhs, const DescSnapshot& rhs)
{
    return lhs.readable == rhs.readable && lhs.shape == rhs.shape && lhs.originShape == rhs.originShape &&
        lhs.dataType == rhs.dataType && lhs.format == rhs.format && lhs.originFormat == rhs.originFormat;
}

static std::string DescSnapshotText(const TensorDesc& desc)
{
    std::string text = "shape=";
    for (const auto dim : desc.GetShape().GetDims()) {
        text += std::to_string(dim) + ",";
    }
    text += ";origin=";
    for (const auto dim : desc.GetOriginShape().GetDims()) {
        text += std::to_string(dim) + ",";
    }
    text += ";dtype=" + std::to_string(static_cast<int64_t>(desc.GetDataType()));
    text += ";format=" + std::to_string(static_cast<int64_t>(desc.GetFormat()));
    text += ";originFormat=" + std::to_string(static_cast<int64_t>(desc.GetOriginFormat()));
    return text;
}

static std::string TensorSnapshotText(const Tensor& tensor)
{
    std::string text = DescSnapshotText(tensor.GetTensorDesc());
    text += ";size=" + std::to_string(tensor.GetSize()) + ";data=";
    const auto* data = static_cast<const uint8_t*>(tensor.GetData());
    for (size_t index = 0; data != nullptr && index < tensor.GetSize(); ++index) {
        text += std::to_string(static_cast<uint32_t>(data[index])) + ",";
    }
    return text;
}

static bool CaptureAttrSnapshot(const GNode& node, const std::string& name, std::string& value)
{
    const AscendString attrName(name.c_str());

    std::vector<int64_t> intValues;
    if (node.GetAttr(attrName, intValues) == GRAPH_SUCCESS) {
        value.clear();
        for (const auto item : intValues) {
            value += std::to_string(item) + ",";
        }
        return true;
    }
    int64_t intValue = 0;
    if (node.GetAttr(attrName, intValue) == GRAPH_SUCCESS) {
        value = std::to_string(intValue);
        return true;
    }
    bool boolValue = false;
    if (node.GetAttr(attrName, boolValue) == GRAPH_SUCCESS) {
        value = boolValue ? "true" : "false";
        return true;
    }
    AscendString stringValue;
    if (node.GetAttr(attrName, stringValue) == GRAPH_SUCCESS) {
        value = stringValue.GetString();
        return true;
    }
    Tensor tensorValue;
    if (node.GetAttr(attrName, tensorValue) == GRAPH_SUCCESS) {
        value = TensorSnapshotText(tensorValue);
        return true;
    }
    return false;
}

static NodeSnapshot CaptureNodeSnapshot(const GNode& node)
{
    NodeSnapshot result;
    result.name = GetNodeNameForSnapshot(node);
    result.type = GetNodeTypeForSnapshot(node);

    for (size_t index = 0; index < node.GetInputsSize(); ++index) {
        const auto source = node.GetInDataNodesAndPortIndexs(static_cast<int32_t>(index));
        EdgeSnapshot edge;
        edge.connected = source.first != nullptr;
        edge.sourceName = GetNodeNameForSnapshot(source.first);
        edge.sourceType = GetNodeTypeForSnapshot(source.first);
        edge.sourceOutputIndex = source.second;
        result.inputs.emplace_back(edge);
        result.inputDescs.emplace_back(CaptureDescSnapshot(node, true, static_cast<int32_t>(index)));
    }

    for (size_t index = 0; index < node.GetOutputsSize(); ++index) {
        const int32_t outputIndex = static_cast<int32_t>(index);
        result.outputDescs.emplace_back(CaptureDescSnapshot(node, false, outputIndex));
        const auto consumers = node.GetOutDataNodesAndPortIndexs(outputIndex);
        for (const auto& consumer : consumers) {
            result.outputConsumers.emplace_back(GetNodeNameForSnapshot(consumer.first) + ":" +
                GetNodeTypeForSnapshot(consumer.first) + ":" + std::to_string(consumer.second));
        }
    }
    std::sort(result.outputConsumers.begin(), result.outputConsumers.end());

    for (const auto& controlInput : node.GetInControlNodes()) {
        result.controlInputs.emplace_back(GetNodeNameForSnapshot(controlInput) + ":" +
            GetNodeTypeForSnapshot(controlInput));
    }
    for (const auto& controlOutput : node.GetOutControlNodes()) {
        result.controlOutputs.emplace_back(GetNodeNameForSnapshot(controlOutput) + ":" +
            GetNodeTypeForSnapshot(controlOutput));
    }
    std::sort(result.controlInputs.begin(), result.controlInputs.end());
    std::sort(result.controlOutputs.begin(), result.controlOutputs.end());

    const std::vector<std::string> attrNames = {
        "strides", "pads", "dilations", "groups", "data_format", "offset_x",
        "_op_impl_mode_enum", "padding", "auto_pad", "value"
    };
    for (const auto& attrName : attrNames) {
        std::string value;
        if (CaptureAttrSnapshot(node, attrName, value)) {
            result.attrs.emplace_back(attrName, value);
        }
    }
    return result;
}

static bool EqualNodeSnapshot(const NodeSnapshot& lhs, const NodeSnapshot& rhs)
{
    if (lhs.name != rhs.name || lhs.type != rhs.type || lhs.inputs.size() != rhs.inputs.size() ||
        lhs.inputDescs.size() != rhs.inputDescs.size() || lhs.outputDescs.size() != rhs.outputDescs.size() ||
        lhs.outputConsumers != rhs.outputConsumers || lhs.controlInputs != rhs.controlInputs ||
        lhs.controlOutputs != rhs.controlOutputs || lhs.attrs != rhs.attrs) {
        return false;
    }
    for (size_t index = 0; index < lhs.inputs.size(); ++index) {
        const auto& left = lhs.inputs[index];
        const auto& right = rhs.inputs[index];
        if (left.connected != right.connected || left.sourceName != right.sourceName ||
            left.sourceType != right.sourceType || left.sourceOutputIndex != right.sourceOutputIndex ||
            !EqualDescSnapshot(lhs.inputDescs[index], rhs.inputDescs[index])) {
            return false;
        }
    }
    for (size_t index = 0; index < lhs.outputDescs.size(); ++index) {
        if (!EqualDescSnapshot(lhs.outputDescs[index], rhs.outputDescs[index])) {
            return false;
        }
    }
    return true;
}

static GraphSnapshot CaptureGraphSnapshot(const std::shared_ptr<Graph>& graph)
{
    GraphSnapshot result;
    if (graph == nullptr) {
        return result;
    }
    result.valid = true;

    for (const auto& node : graph->GetAllNodes()) {
        result.nodes.emplace_back(CaptureNodeSnapshot(node));
        for (size_t outputIndex = 0; outputIndex < node.GetOutputsSize(); ++outputIndex) {
            if (node.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(outputIndex)).empty()) {
                result.leafOutputs.emplace_back(GetNodeNameForSnapshot(node) + ":" +
                    std::to_string(outputIndex));
            }
        }
    }
    std::sort(result.nodes.begin(), result.nodes.end(), [](const NodeSnapshot& lhs, const NodeSnapshot& rhs) {
        return lhs.name < rhs.name;
    });
    std::sort(result.leafOutputs.begin(), result.leafOutputs.end());
    return result;
}

static bool EqualGraphSnapshot(const GraphSnapshot& lhs, const GraphSnapshot& rhs)
{
    if (lhs.valid != rhs.valid || lhs.nodes.size() != rhs.nodes.size() ||
        lhs.leafOutputs != rhs.leafOutputs) {
        return false;
    }
    for (size_t index = 0; index < lhs.nodes.size(); ++index) {
        if (!EqualNodeSnapshot(lhs.nodes[index], rhs.nodes[index])) {
            return false;
        }
    }
    return true;
}

static void ExpectGraphUnchanged(const GraphSnapshot& before, const std::shared_ptr<Graph>& graph)
{
    const auto after = CaptureGraphSnapshot(graph);
    EXPECT_TRUE(EqualGraphSnapshot(before, after));
}

static bool IsSupportedConvTypeForTest(const std::string& type)
{
    return type == "Conv2D" || type == "DepthwiseConv2D" || type == "Conv3D";
}

static void ExpectFusionTargetGraph(const std::shared_ptr<Graph>& graph)
{
    ASSERT_NE(graph, nullptr);
    bool foundTarget = false;

    for (const auto& node : graph->GetAllNodes()) {
        AscendString type;
        if (node.GetType(type) != GRAPH_SUCCESS || !IsSupportedConvTypeForTest(type.GetString())) {
            continue;
        }
        const auto xSource = node.GetInDataNodesAndPortIndexs(0);
        const auto filterSource = node.GetInDataNodesAndPortIndexs(1);
        const auto biasSource = node.GetInDataNodesAndPortIndexs(2);
        if (xSource.first == nullptr || filterSource.first == nullptr || biasSource.first == nullptr) {
            continue;
        }
        foundTarget = true;
        EXPECT_NE(xSource.first, nullptr);
        EXPECT_NE(filterSource.first, nullptr);
        EXPECT_NE(biasSource.first, nullptr);
        TensorDesc biasDesc;
        EXPECT_EQ(node.GetInputDesc(2, biasDesc), GRAPH_SUCCESS);
        EXPECT_FALSE(biasDesc.GetShape().GetDims().empty());
    }
    EXPECT_TRUE(foundTarget);
}

static void ExpectTensorDescEqual(const TensorDesc& actual, const TensorDesc& expected)
{
    EXPECT_EQ(actual.GetShape().GetDims(), expected.GetShape().GetDims());
    EXPECT_EQ(actual.GetOriginShape().GetDims(), expected.GetOriginShape().GetDims());
    EXPECT_EQ(actual.GetDataType(), expected.GetDataType());
    EXPECT_EQ(actual.GetFormat(), expected.GetFormat());
    EXPECT_EQ(actual.GetOriginFormat(), expected.GetOriginFormat());
}

static int CountNodes(const std::shared_ptr<Graph>& graph, const std::string& nodeType)
{
    int count = 0;
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == nodeType.c_str()) {
            count++;
        }
    }
    return count;
}

static bool FindFirstNodeByType(const std::shared_ptr<Graph>& graph, const std::string& nodeType, GNode& result)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString type;
        node.GetType(type);
        if (type == nodeType.c_str()) {
            result = node;
            return true;
        }
    }
    return false;
}

static bool HasControlPathWithinTwoHops(const GNode& source, const GNode& target)
{
    const std::string targetName = GetNodeNameForSnapshot(target);
    for (const auto& firstHop : source.GetOutControlNodes()) {
        if (GetNodeNameForSnapshot(firstHop) == targetName) {
            return true;
        }
        for (const auto& secondHop : firstHop->GetOutControlNodes()) {
            if (GetNodeNameForSnapshot(secondHop) == targetName) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

class BiasaddConvFusionPassTest : public testing::Test {
protected:
        static void SetUpTestCase()
    {
        std::cout << "BiasaddConvFusionPassTest SetUp" << std::endl;
    }

        static void TearDownTestCase()
    {
        std::cout << "BiasaddConvFusionPassTest TearDown" << std::endl;
    }

        void SetUpFixpipePlatform()
    {
        PlatformInfo platformInfo;
        OptionalInfo optiInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910B";
        platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
        optiInfo.soc_version = "Ascend910B";
        PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiInfo);
    }

        void SetUpNonFixpipePlatform()
    {
        PlatformInfo platformInfo;
        OptionalInfo optiInfo;
        platformInfo.soc_info.ai_core_cnt = 32;
        platformInfo.str_info.short_soc_version = "Ascend910A";
        optiInfo.soc_version = "Ascend910A";
        PlatformInfoManager::Instance().platform_info_map_["Ascend910A"] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiInfo);
    }

        void ClearPlatform()
    {
        PlatformInfoManager::Instance().platform_info_map_.clear();
    }

        void TearDown() override
    {
        PlatformInfoManager::Instance().platform_info_map_.clear();
    }

        void RunPass(std::shared_ptr<Graph>& graph, Status expectedStatus)
    {
        const GraphSnapshot before = expectedStatus == GRAPH_NOT_CHANGED ? CaptureGraphSnapshot(graph) :
            GraphSnapshot();

        CustomPassContext passContext;
        passContext.SetPassName(FUSION_NAME.c_str());
        BiasaddConvFusionPass pass;
        Status status = pass.Run(graph, passContext);

        EXPECT_EQ(status, expectedStatus);
        if (expectedStatus == GRAPH_NOT_CHANGED) {
            ExpectGraphUnchanged(before, graph);
        } else if (expectedStatus == SUCCESS) {
            ExpectFusionTargetGraph(graph);
        }
    }
};

// ============================================================================
// Test: Conv2D + BiasAdd with Const bias on fixpipe platform -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    // Verify Conv input 2 (bias) is connected
    auto biasSrc = fusedConv.GetInDataNodesAndPortIndexs(2);
    EXPECT_NE(biasSrc.first, nullptr);

    // Verify strides attr preserved
    std::vector<int64_t> strides;
    fusedConv.GetAttr("strides", strides);
    EXPECT_EQ(strides, (std::vector<int64_t>{1, 2, 2, 1}));

    // Verify pads attr preserved
    std::vector<int64_t> pads;
    fusedConv.GetAttr("pads", pads);
    EXPECT_EQ(pads, (std::vector<int64_t>{1, 1, 1, 1}));

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + BiasAdd with Const bias on non-fixpipe platform -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddConstSuccessNoFixpipe)
{
    SetUpNonFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_const_nofixpipe");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + Add with Variable bias -> no fusion (Add + Variable not supported)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dAddVariableFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_add_variable_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildVariableNode(graphBuilder, "filter_var", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_var", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D (already has bias) + BiasAdd -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dWithBiasFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_with_bias_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto convBias = BuildConstNode(graphBuilder, "conv_bias", dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto addBias = BuildConstNode(graphBuilder, "add_bias", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNodeWithBias(graphBuilder, "conv", "Conv2D", x, filter, convBias,
                                            {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, addBias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    // Verify Conv still has its original bias (input 2 connected)
    GNode convNode2;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", convNode2));
    auto existingBias = convNode2.GetInDataNodesAndPortIndexs(2);
    EXPECT_NE(existingBias.first, nullptr);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + BiasAdd with Data bias on non-fixpipe platform -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddDataNoFixpipeFail)
{
    SetUpNonFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_data_nofixpipe_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_ND, dimsBias);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + BiasAdd with Data bias on fixpipe platform -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddDataFixpipeSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_data_fixpipe_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_ND, dimsBias);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + Add with Const bias of wrong shape -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dAddWrongShapeFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{1};  // Wrong shape: should be 64
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_add_wrong_shape_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_ND, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv3D + Add + Reshape with Data bias source -> no fusion
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv3dAddReshapeDataFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBiasData{4, 4, 64, 4096};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("conv3d_add_reshape_data_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto biasData = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_NCHW, dimsBiasData);
    auto shape = BuildConstNode(graphBuilder, "shape", dimsShape, FORMAT_ND, DT_INT64);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", biasData, shape);
    auto reshapeNode = reshapeOutput.GetProducer();
    SetOutputDesc(*reshapeNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + Add with Const bias (correct shape) -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_add_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    ClearPlatform();
}

// ============================================================================
// Test: DepthwiseConv2D + BiasAdd with Const bias -> fusion success
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, depthwiseConv2dBiasAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 1};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 56, 56, 64};

    auto graphBuilder = es::EsGraphBuilder("depthwise_conv2d_biasadd_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "depthwise_conv", "DepthwiseConv2D", x, filter,
                                    {1, 1, 1, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "DepthwiseConv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv3D + BiasAdd with Const bias -> fusion success (verify Conv3D patterns work)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv3dBiasAddConstSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("conv3d_biasadd_const_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_ND, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv3D", fusedConv));
    ClearPlatform();
}

// ============================================================================
// Test: Multi-dim bias with insufficient 1-dims -> no fusion (Issue B)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dMultiDimBiasInsufficientOnesFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBadBias{1, 1, 64};  // Only 2 ones, need >= 4
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_multi_dim_bias_insufficient_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_bad", dimsBadBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 decision probe: Conv3D + Add + Reshape with Data bias must not fuse.
// The frozen R whitelist requires Reshape.input[0] to be a readable Const
// bias; a direct Data bias is not a valid R candidate.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0Conv3dAddReshapeDataBiasMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("conv3d_add_reshape_framework_limitation");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT, FORMAT_NCDHW, dimsFilter);
    auto bias = graphBuilder.CreateInput(2, "bias", DT_FLOAT16, FORMAT_ND, dimsBias);
    auto shape = graphBuilder.CreateInput(3, "shape", DT_INT64, FORMAT_ND, dimsShape);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    auto reshapeNode = reshapeOutput.GetProducer();
    SetOutputDesc(*reshapeNode, 0, dimsOut, FORMAT_ND, DT_FLOAT16);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 decision probe: Conv3D + Add + Reshape with Const bias and Const shape
// must not fuse.  The frozen requirement deliberately keeps this case out of
// the R whitelist.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0Conv3dAddReshapeBothConstMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_conv3d_add_reshape_both_const");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_ND, DT_FLOAT16);
    auto shape = BuildConstNode(graphBuilder, "shape_const", dimsShape, FORMAT_ND, DT_INT64);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    auto reshapeNode = reshapeOutput.GetProducer();
    SetOutputDesc(*reshapeNode, 0, dimsOut, FORMAT_ND, DT_FLOAT16);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv3D + Add + Reshape + Variable bias -> no fusion (Issue D)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv3dAddReshapeVariableFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("conv3d_add_reshape_variable_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_var", dimsBias, FORMAT_ND, DT_FLOAT16);
    auto shape = BuildConstNode(graphBuilder, "shape", dimsShape, FORMAT_ND, DT_INT64);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    auto reshapeNode = reshapeOutput.GetProducer();
    SetOutputDesc(*reshapeNode, 0, dimsOut, FORMAT_ND, DT_FLOAT16);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Conv3D + Add + Reshape with wrong dtype (INT32) -> no fusion (Issue D)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv3dAddReshapeWrongDtypeFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("conv3d_add_reshape_wrong_dtype_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_ND, DT_INT32);  // Wrong dtype
    auto shape = BuildConstNode(graphBuilder, "shape", dimsShape, FORMAT_ND, DT_INT64);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    auto reshapeNode = reshapeOutput.GetProducer();
    SetOutputDesc(*reshapeNode, 0, dimsOut, FORMAT_ND, DT_INT32);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// Test: Platform query failure -> no fusion (Issue J)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, platformQueryFailureFail)
{
    // Don't set up any platform - simulate query failure
    PlatformInfoManager::Instance().platform_info_map_.clear();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("platform_query_failure_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);
}

// ============================================================================
// Test: Platform query failure also blocks the training Variable path
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, platformQueryFailureVariableFail)
{
    PlatformInfoManager::Instance().platform_info_map_.clear();

    auto graph = BuildP0DirectVariableConvBiasAddGraph("Conv2D", {64});
    ASSERT_NE(graph, nullptr);
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);
}

// ============================================================================
// Test: Platform query failure also blocks the Conv3D + Add + Reshape path
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, platformQueryFailureReshapeFail)
{
    PlatformInfoManager::Instance().platform_info_map_.clear();

    auto graph = BuildP0DirectConstRGraph({4}, DT_FLOAT16, true);
    ASSERT_NE(graph, nullptr);
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 1);
}

// ============================================================================
// Test: BiasAdd + Variable -> fusion success (training mode)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddVariableSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_variable_success");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_var", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    ClearPlatform();
}

// ============================================================================
// Test: Verify Conv attribute and name preservation.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, convAttrAndNamePreservation)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv_attr_name_preservation");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "my_conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));

    // Check strides attr preserved
    std::vector<int64_t> strides;
    fusedConv.GetAttr("strides", strides);
    EXPECT_EQ(strides, (std::vector<int64_t>{1, 2, 2, 1}));

    // Check pads attr preserved
    std::vector<int64_t> pads;
    fusedConv.GetAttr("pads", pads);
    EXPECT_EQ(pads, (std::vector<int64_t>{1, 1, 1, 1}));

    // Check data_format attr preserved
    AscendString dataFormat;
    fusedConv.GetAttr("data_format", dataFormat);
    EXPECT_STREQ(dataFormat.GetString(), "NHWC");

    // Check node name contains original name (framework may append suffix)
    AscendString convName;
    ASSERT_EQ(fusedConv.GetName(convName), GRAPH_SUCCESS);
    std::string nameStr = convName.GetString();
    EXPECT_TRUE(nameStr.find("my_conv") != std::string::npos);

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D + BiasAdd with multiple downstream consumers -> fusion success
// Verifies BiasAdd output consumers are correctly reconnected to Conv output
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dBiasAddMultiConsumersSuccess)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_biasadd_multi_consumers");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode squareNode = es::CompliantNodeBuilder(graph)
        .OpType("Square")
        .Name("square")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*graph, *biasaddNode, 0, squareNode, 0);
    SetOutputDesc(squareNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto squareOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(squareNode, 0));

    GNode asinNode = es::CompliantNodeBuilder(graph)
        .OpType("Asin")
        .Name("asin")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*graph, *biasaddNode, 0, asinNode, 0);
    SetOutputDesc(asinNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto asinOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(asinNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({squareOutput, asinOutput});
    RunPass(graphPtr, SUCCESS);

    EXPECT_EQ(CountNodes(graphPtr, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graphPtr, "Conv2D"), 1);
    EXPECT_EQ(CountNodes(graphPtr, "Square"), 1);
    EXPECT_EQ(CountNodes(graphPtr, "Asin"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graphPtr, "Conv2D", fusedConv));
    auto squareInput = squareNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(squareInput.first, nullptr);
    AscendString squareSrcType;
    squareInput.first->GetType(squareSrcType);
    EXPECT_STREQ(squareSrcType.GetString(), "Conv2D");

    auto asinInput = asinNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(asinInput.first, nullptr);
    AscendString asinSrcType;
    asinInput.first->GetType(asinSrcType);
    EXPECT_STREQ(asinSrcType.GetString(), "Conv2D");

    ClearPlatform();
}

// ============================================================================
// Test: Conv2D output has multiple consumers -> no fusion (Conv output must only feed Add/BiasAdd)
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, conv2dMultiConsumersFail)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("conv2d_multi_consumers_fail");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    // Add an extra consumer of Conv output (besides BiasAdd)
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode extraNode = es::CompliantNodeBuilder(graph)
        .OpType("Square")
        .Name("extra_consumer")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*graph, *convNode, 0, extraNode, 0);
    SetOutputDesc(extraNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto extraOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(extraNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({biasaddOutput, extraOutput});
    RunPass(graphPtr, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graphPtr, "BiasAdd"), 1);
    EXPECT_EQ(CountNodes(graphPtr, "Conv2D"), 1);

    ClearPlatform();
}

// A stale or transformed BiasAdd input descriptor must not add a fusion
// condition that the old pass did not have.  The replacement keeps the
// original Conv output descriptor and remains constructible.
TEST_F(BiasaddConvFusionPassTest, conv2dAddInputDescMismatchMustFuse)
{
    SetUpFixpipePlatform();

    auto graph = BuildP0DirectConstConvAddGraph("Conv2D", "BiasAdd", {64},
        {1, 4, 4, 64}, FORMAT_NHWC, "NHWC");
    ASSERT_NE(graph, nullptr);

    GNode addNode;
    GNode convNode;
    for (const auto &node : graph->GetAllNodes()) {
        AscendString name;
        ASSERT_EQ(node.GetName(name), GRAPH_SUCCESS);
        if (name == "biasadd") {
            addNode = node;
        } else if (name == "conv") {
            convNode = node;
        }
    }
    TensorDesc convOutputDesc;
    ASSERT_EQ(convNode.GetOutputDesc(0, convOutputDesc), GRAPH_SUCCESS);
    SetInputDesc(addNode, 0, {1, 4, 4, 64}, FORMAT_NCHW, DT_FLOAT);

    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    BiasaddConvFusionPass pass;
    EXPECT_EQ(pass.Run(graph, passContext), SUCCESS);
    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    TensorDesc fusedOutputDesc;
    ASSERT_EQ(fusedConv.GetOutputDesc(0, fusedOutputDesc), GRAPH_SUCCESS);
    EXPECT_EQ(fusedOutputDesc.GetFormat(), convOutputDesc.GetFormat());
    EXPECT_EQ(fusedOutputDesc.GetShape().GetDims(), convOutputDesc.GetShape().GetDims());

    ClearPlatform();
}

// ============================================================================
// P0 safety probe: the frozen graph contract fixes BiasAdd input order.  An
// exchanged BiasAdd input is outside the whitelist and must remain unchanged.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0AddInputOrderBiasAddConstMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_add_input_order_biasadd_const");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    // Exchanged order is deliberately not a supported pattern.
    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", bias, convOutput);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 safety probe: the same fixed-order rule applies to Add + Const.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0AddInputOrderAddConstMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_add_input_order_add_const");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    // Exchanged order is deliberately not a supported pattern.
    auto addOutput = BuildAddNode(graphBuilder, "add", bias, convOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 positive probe: a rank-4 all-one Const bias is normalized to [1].
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstRank4AllOnesMustFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{1, 1, 1, 1};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_const_rank4_all_ones");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_rank4", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    TensorDesc fusedBiasDesc;
    ASSERT_EQ(fusedConv.GetInputDesc(2, fusedBiasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(fusedBiasDesc.GetShape().GetDims(), (std::vector<int64_t>{1}));
    EXPECT_EQ(fusedBiasDesc.GetOriginShape().GetDims(), (std::vector<int64_t>{1}));

    ClearPlatform();
}

// ============================================================================
// P0 safety probe: a Const node with only a TensorDesc and no readable value
// does not satisfy the frozen C-mode requirement for complete bias data.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstMissingPayloadMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_const_missing_payload");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    // BuildConstNode intentionally supplies no Const value attribute.
    auto bias = BuildConstNode(graphBuilder, "bias_without_payload", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    Tensor biasTensor;
    ASSERT_NE(addNode->GetInputConstData(1, biasTensor), GRAPH_SUCCESS);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 regression: the old Pass did not apply a global static-dimension gate to
// Variable bias.  The new path must retain that behavior while preserving the
// descriptor for the target Conv input2.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0VariableDynamicShapeMustFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsDynamicBias{-1};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_variable_dynamic_shape");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_dynamic", dimsDynamicBias, FORMAT_ND, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto biasaddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    auto biasaddNode = biasaddOutput.GetProducer();
    SetOutputDesc(*biasaddNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasaddOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    TensorDesc fusedBiasDesc;
    ASSERT_EQ(fusedConv.GetInputDesc(2, fusedBiasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(fusedBiasDesc.GetShape().GetDims(), dimsDynamicBias);

    ClearPlatform();
}

// ============================================================================
// P0 boundary: the target Conv output descriptor remains required because the
// old C path uses it to determine Cout for a rank-one bias.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConvDynamicInputShapeMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsDynamicX{-1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_conv_dynamic_input_shape");
    auto x = graphBuilder.CreateInput(0, "x_dynamic", DT_FLOAT, FORMAT_NHWC, dimsDynamicX);
    auto filter = BuildConstNode(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNode(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 classification: Data mapped to a parent Const is C-mode.  A rank-one
// NHWC channel bias remains a legal positive case.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ParentConstDataRankOneMustFuseAsConst)
{
    SetUpFixpipePlatform();

    auto graphCase = BuildP0ParentConstMappedConvAddGraph({64});
    ASSERT_NE(graphCase.parentGraph, nullptr);
    auto graph = graphCase.childGraph;
    ASSERT_NE(graph, nullptr);
    ASSERT_NE(graph->GetParentNode(), nullptr);

    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    ExpectFusionTargetGraph(graph);

    ClearPlatform();
}

// ============================================================================
// P0 decision probe: the same parent-Const classification must apply the
// one-dimensional C==Cout rule.  A mapped Const [32] cannot bias Cout=64.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ParentConstDataCoutMismatchMustNotFuse)
{
    SetUpFixpipePlatform();

    auto graphCase = BuildP0ParentConstMappedConvAddGraph({32});
    ASSERT_NE(graphCase.parentGraph, nullptr);
    auto graph = graphCase.childGraph;
    ASSERT_NE(graph, nullptr);
    ASSERT_NE(graph->GetParentNode(), nullptr);

    GNode addNode;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Add", addNode));
    Tensor parentConstTensor;
    ASSERT_EQ(addNode.GetInputConstData(1, parentConstTensor), GRAPH_SUCCESS);
    EXPECT_EQ(parentConstTensor.GetTensorDesc().GetShape().GetDims(),
              (std::vector<int64_t>{32}));

    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 decision probe: a legal R-mode Reshape may have an additional consumer.
// The Add must still fuse while the other consumer keeps the Reshape path.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RModeReshapeMultiConsumerMustFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_r_mode_reshape_multi_consumer");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = graphBuilder.CreateInput(1, "filter", DT_FLOAT, FORMAT_NCDHW, dimsFilter);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_ND, DT_FLOAT16);
    auto shape = graphBuilder.CreateInput(2, "shape_data", DT_INT64, FORMAT_ND, dimsShape);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    auto reshapeNode = reshapeOutput.GetProducer();
    SetOutputDesc(*reshapeNode, 0, dimsOut, FORMAT_ND, DT_FLOAT16);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_ND, DT_FLOAT);

    auto rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode identityNode = es::CompliantNodeBuilder(rawGraph)
        .OpType("Identity")
        .Name("reshape_other_consumer")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *reshapeNode, 0, identityNode, 0);
    SetOutputDesc(identityNode, 0, dimsOut, FORMAT_ND, DT_FLOAT16);
    auto identityOutput = es::EsTensorHolder(
        graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(identityNode, 0));

    GNode biasOtherConsumer = es::CompliantNodeBuilder(rawGraph)
        .OpType("Identity")
        .Name("bias_other_consumer")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *bias.GetProducer(), bias.GetProducerOutIndex(),
                                 biasOtherConsumer, 0);
    SetOutputDesc(biasOtherConsumer, 0, dimsBias, FORMAT_ND, DT_FLOAT16);
    auto biasOtherOutput = es::EsTensorHolder(
        graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasOtherConsumer, 0));

    GNode shapeOtherConsumer = es::CompliantNodeBuilder(rawGraph)
        .OpType("Identity")
        .Name("shape_other_consumer")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *shape.GetProducer(), shape.GetProducerOutIndex(),
                                 shapeOtherConsumer, 0);
    SetOutputDesc(shapeOtherConsumer, 0, dimsShape, FORMAT_ND, DT_INT64);
    auto shapeOtherOutput = es::EsTensorHolder(
        graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(shapeOtherConsumer, 0));

    Tensor biasTensor;
    ASSERT_EQ(reshapeNode->GetInputConstData(0, biasTensor), GRAPH_SUCCESS);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset(
        {addOutput, identityOutput, biasOtherOutput, shapeOtherOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 1);
    auto identityInput = identityNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(identityInput.first, nullptr);
    AscendString identitySourceType;
    ASSERT_EQ(identityInput.first->GetType(identitySourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(identitySourceType.GetString(), "Reshape");

    const auto biasOtherInput = biasOtherConsumer.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(biasOtherInput.first, nullptr);
    AscendString biasOtherSourceType;
    ASSERT_EQ(biasOtherInput.first->GetType(biasOtherSourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(biasOtherSourceType.GetString(), "Const");

    const auto shapeOtherInput = shapeOtherConsumer.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(shapeOtherInput.first, nullptr);
    AscendString shapeOtherSourceType;
    ASSERT_EQ(shapeOtherInput.first->GetType(shapeOtherSourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(shapeOtherSourceType.GetString(), "Data");

    ClearPlatform();
}

// ============================================================================
// Old behavior: a StreamSwitch control input of Add is migrated to the fused
// Conv.  The new framework may materialize an equivalent NoOp control bridge.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0StreamSwitchAddControlEdgeMustFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_conv_control_edge");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode streamSwitch = BuildStreamSwitchNode(graphBuilder, "stream_switch", x);
    SetInputDesc(streamSwitch, 0, dimsX, FORMAT_NHWC, DT_FLOAT);
    SetOutputDesc(streamSwitch, 0, dimsX, FORMAT_NHWC, DT_FLOAT);
    ASSERT_EQ(rawGraph->AddControlEdge(streamSwitch, *addNode), GRAPH_SUCCESS);
    ASSERT_EQ(addNode->GetInControlNodes().size(), 1U);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    EXPECT_EQ(CountNodes(graph, "StreamSwitch"), 1);

    GNode targetConv;
    GNode finalStreamSwitch;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", targetConv));
    ASSERT_TRUE(FindFirstNodeByType(graph, "StreamSwitch", finalStreamSwitch));
    EXPECT_TRUE(HasControlPathWithinTwoHops(finalStreamSwitch, targetConv));

    ClearPlatform();
}

// ============================================================================
// P0 safety probe: an empty Conv output TensorDesc is insufficient information
// for a safe replacement and must be rejected without changing the graph.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConvOutputDescMissingMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_conv_output_desc_missing");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    TensorDesc convOutputDesc;
    ASSERT_EQ(convNode->GetOutputDesc(0, convOutputDesc), GRAPH_SUCCESS);
    ASSERT_TRUE(convOutputDesc.GetShape().GetDims().empty());

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto beforeConvX = convNode->GetInDataNodesAndPortIndexs(0);
    auto beforeConvFilter = convNode->GetInDataNodesAndPortIndexs(1);
    auto beforeAddConv = addNode->GetInDataNodesAndPortIndexs(0);
    auto beforeAddBias = addNode->GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(beforeConvX.first, nullptr);
    ASSERT_NE(beforeConvFilter.first, nullptr);
    ASSERT_NE(beforeAddConv.first, nullptr);
    ASSERT_NE(beforeAddBias.first, nullptr);
    AscendString beforeConvXName;
    AscendString beforeConvFilterName;
    AscendString beforeAddConvName;
    AscendString beforeAddBiasName;
    ASSERT_EQ(beforeConvX.first->GetName(beforeConvXName), GRAPH_SUCCESS);
    ASSERT_EQ(beforeConvFilter.first->GetName(beforeConvFilterName), GRAPH_SUCCESS);
    ASSERT_EQ(beforeAddConv.first->GetName(beforeAddConvName), GRAPH_SUCCESS);
    ASSERT_EQ(beforeAddBias.first->GetName(beforeAddBiasName), GRAPH_SUCCESS);
    std::vector<int64_t> beforeStrides;
    std::vector<int64_t> beforePads;
    ASSERT_EQ(convNode->GetAttr("strides", beforeStrides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode->GetAttr("pads", beforePads), GRAPH_SUCCESS);
    TensorDesc beforeAddOutputDesc;
    ASSERT_EQ(addNode->GetOutputDesc(0, beforeAddOutputDesc), GRAPH_SUCCESS);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    GNode afterConv;
    GNode afterAdd;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", afterConv));
    ASSERT_TRUE(FindFirstNodeByType(graph, "Add", afterAdd));
    auto afterConvX = afterConv.GetInDataNodesAndPortIndexs(0);
    auto afterConvFilter = afterConv.GetInDataNodesAndPortIndexs(1);
    auto afterAddConv = afterAdd.GetInDataNodesAndPortIndexs(0);
    auto afterAddBias = afterAdd.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(afterConvX.first, nullptr);
    ASSERT_NE(afterConvFilter.first, nullptr);
    ASSERT_NE(afterAddConv.first, nullptr);
    ASSERT_NE(afterAddBias.first, nullptr);
    AscendString afterConvXName;
    AscendString afterConvFilterName;
    AscendString afterAddConvName;
    AscendString afterAddBiasName;
    ASSERT_EQ(afterConvX.first->GetName(afterConvXName), GRAPH_SUCCESS);
    ASSERT_EQ(afterConvFilter.first->GetName(afterConvFilterName), GRAPH_SUCCESS);
    ASSERT_EQ(afterAddConv.first->GetName(afterAddConvName), GRAPH_SUCCESS);
    ASSERT_EQ(afterAddBias.first->GetName(afterAddBiasName), GRAPH_SUCCESS);
    EXPECT_EQ(afterConvXName, beforeConvXName);
    EXPECT_EQ(afterConvFilterName, beforeConvFilterName);
    EXPECT_EQ(afterAddConvName, beforeAddConvName);
    EXPECT_EQ(afterAddBiasName, beforeAddBiasName);
    std::vector<int64_t> afterStrides;
    std::vector<int64_t> afterPads;
    ASSERT_EQ(afterConv.GetAttr("strides", afterStrides), GRAPH_SUCCESS);
    ASSERT_EQ(afterConv.GetAttr("pads", afterPads), GRAPH_SUCCESS);
    EXPECT_EQ(afterStrides, beforeStrides);
    EXPECT_EQ(afterPads, beforePads);
    TensorDesc afterAddOutputDesc;
    ASSERT_EQ(afterAdd.GetOutputDesc(0, afterAddOutputDesc), GRAPH_SUCCESS);
    EXPECT_EQ(afterAddOutputDesc.GetShape().GetDims(), beforeAddOutputDesc.GetShape().GetDims());
    EXPECT_EQ(afterAddOutputDesc.GetDataType(), beforeAddOutputDesc.GetDataType());
    EXPECT_EQ(afterAddOutputDesc.GetFormat(), beforeAddOutputDesc.GetFormat());

    ClearPlatform();
}

// ============================================================================
// P0 topology probe: Conv2DV2 is not one of the frozen Conv input types.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0UnsupportedConvTypeMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_unsupported_conv_type");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv_v2", "Conv2DV2", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2DV2"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 topology probe: a node type outside BiasAdd/Add is not a fusion target.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0UnsupportedAddTypeMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_unsupported_add_type");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode subNode = es::CompliantNodeBuilder(rawGraph)
        .OpType("Sub")
        .Name("sub_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *convNode, 0, subNode, 0);
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *bias.GetProducer(), 0, subNode, 1);
    SetOutputDesc(subNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto subOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(subNode, 0));

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({subOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Sub"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 topology probe: Conv without its filter data edge is not a legal static
// Conv candidate and must not be fused.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConvMissingFilterMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_conv_missing_filter");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_const", dimsBias, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    auto rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    ASSERT_EQ(rawGraph->RemoveEdge(*filter.GetProducer(), filter.GetProducerOutIndex(), *convNode, 1),
              GRAPH_SUCCESS);
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    auto addNode = addOutput.GetProducer();
    SetOutputDesc(*addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 topology probe: an Add node with only one valid data input is not a candidate.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0AddMissingInputMustNotFuse)
{
    SetUpFixpipePlatform();

    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_add_missing_input");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);

    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    auto rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode addNode = es::CompliantNodeBuilder(rawGraph)
        .OpType("Add")
        .Name("add_missing_input")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *convNode, 0, addNode, 0);
    SetOutputDesc(addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 safety probe: FixPipe Data is only a static rank-one placeholder.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0DirectDataRankOrDynamicMustNotFuse)
{
    SetUpFixpipePlatform();
    for (const auto& biasDims : std::vector<std::vector<int64_t>>{{2, 32}, {-1}}) {
        auto graph = BuildP0DirectDataConvAddGraph("Conv2D", "BiasAdd", biasDims);
        ASSERT_NE(graph, nullptr);
        RunPass(graph, GRAPH_NOT_CHANGED);
        EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);
        EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    }
    ClearPlatform();
}

// ============================================================================
// P0 decision probe: Conv3D is excluded from the ordinary Data-placeholder
// branch, even when FixPipe and a static rank-one Data bias are available.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0Conv3dDirectDataMustNotFuse)
{
    SetUpFixpipePlatform();
    auto graph = BuildP0DirectDataConvAddGraph("Conv3D", "BiasAdd", {4});
    ASSERT_NE(graph, nullptr);
    RunPass(graph, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    ClearPlatform();
}

// ============================================================================
// P0 decision probe: FixPipe also permits Add with a direct static Data bias;
// the training-only Add + Variable restriction must not be over-applied.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0FixpipeAddDataMustFuse)
{
    SetUpFixpipePlatform();
    auto graph = BuildP0DirectDataConvAddGraph("Conv2D", "Add", {64});
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString biasType;
    ASSERT_EQ(biasSource.first->GetType(biasType), GRAPH_SUCCESS);
    EXPECT_STREQ(biasType.GetString(), "Data");
    ClearPlatform();
}

// ============================================================================
// P0 topology probe: an Add with an extra data input is not a two-input
// BiasAdd/Add candidate and must be rejected without guessing an input.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0AddExtraInputMustNotFuse)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};
    auto graphBuilder = es::EsGraphBuilder("p0_add_extra_input");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias", dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto extra = BuildConstNodeWithValue(graphBuilder, "extra", dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode addNode = es::CompliantNodeBuilder(rawGraph)
        .OpType("Add")
        .Name("add_extra_input")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x3", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *convNode, 0, addNode, 0);
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *bias.GetProducer(), 0, addNode, 1);
    es::AddEdgeAndUpdatePeerDesc(*rawGraph, *extra.GetProducer(), 0, addNode, 2);
    SetOutputDesc(addNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    ClearPlatform();
}

// ============================================================================
// P0 topology probe: two Conv outputs cannot uniquely classify the Add node's
// second input as a bias source.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0AddAmbiguousConvInputsMustNotFuse)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 56, 56, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsOut{1, 28, 28, 64};
    auto graphBuilder = es::EsGraphBuilder("p0_add_ambiguous_conv_inputs");
    auto x0 = graphBuilder.CreateInput(0, "x0", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto x1 = graphBuilder.CreateInput(1, "x1", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter0 = BuildConstNodeWithValue(graphBuilder, "filter0", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto filter1 = BuildConstNodeWithValue(graphBuilder, "filter1", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto conv0 = BuildConvNode(graphBuilder, "conv0", "Conv2D", x0, filter0,
                               {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto conv1 = BuildConvNode(graphBuilder, "conv1", "Conv2D", x1, filter1,
                               {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    SetOutputDesc(*conv0.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    SetOutputDesc(*conv1.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", conv0, conv1);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 2);
    ClearPlatform();
}

// ============================================================================
// P0 decision probe: a valid R candidate uses Const bias data and a direct
// non-Const-mapped Data shape input.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RModeDirectConstBiasDataShapeMustFuse)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};
    auto graphBuilder = es::EsGraphBuilder("p0_r_direct_const_data_shape");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias", dimsBias, FORMAT_ND, DT_FLOAT);
    auto shape = graphBuilder.CreateInput(1, "shape", DT_INT64, FORMAT_ND, dimsShape);
    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    SetOutputDesc(*reshapeOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv3D", fusedConv));
    auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString biasType;
    ASSERT_EQ(biasSource.first->GetType(biasType), GRAPH_SUCCESS);
    EXPECT_STREQ(biasType.GetString(), "Const");
    ClearPlatform();
}

// Old behavior probe: the legacy R path did not require Reshape.input[1] to
// be a Data node.  With one Const bias candidate and a non-Const shape source,
// the old weight-candidate checks proceed to fusion.  The migrated pass used
// to reject this graph solely because the shape source type was Variable.
TEST_F(BiasaddConvFusionPassTest, p0RModeConstBiasVariableShapeMustFuse)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};

    auto graphBuilder = es::EsGraphBuilder("p0_r_const_bias_variable_shape");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias", dimsBias, FORMAT_ND, DT_FLOAT);
    auto shape = BuildVariableNode(graphBuilder, "shape_variable", dimsShape, FORMAT_ND, DT_INT64);

    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    SetOutputDesc(*reshapeOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv3D", fusedConv));
    EXPECT_NE(fusedConv.GetInDataNodesAndPortIndexs(2).first, nullptr);

    ClearPlatform();
}

// ============================================================================
// Old R behavior does not inspect whether the runtime shape descriptor is
// static. The shape input remains a boundary input, while the single-output
// replacement removes the internal Reshape.
TEST_F(BiasaddConvFusionPassTest, p0RModeDynamicShapeDescMustFuse)
{
    SetUpFixpipePlatform();
    auto graph = BuildP0DirectConstRGraph({4}, DT_FLOAT, true);
    ASSERT_NE(graph, nullptr);

    GNode shapeNode;
    GNode reshapeNode;
    for (const auto &node : graph->GetAllNodes()) {
        AscendString name;
        ASSERT_EQ(node.GetName(name), GRAPH_SUCCESS);
        if (name == "shape_data") {
            shapeNode = node;
        } else if (name == "reshape") {
            reshapeNode = node;
        }
    }
    SetOutputDesc(shapeNode, 0, {-1}, FORMAT_ND, DT_INT64);
    SetInputDesc(reshapeNode, 1, {-1}, FORMAT_ND, DT_INT64);

    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    ClearPlatform();
}

// The old R path does not read Reshape output0. For the single-output form,
// the Add input1 descriptor is sufficient for target bias/rank mapping.
TEST_F(BiasaddConvFusionPassTest, p0RModeMissingReshapeOutputDescMustFuse)
{
    SetUpFixpipePlatform();
    auto graph = BuildP0DirectConstRGraph({4}, DT_FLOAT, true);
    ASSERT_NE(graph, nullptr);

    GNode reshapeNode;
    GNode addNode;
    for (const auto &node : graph->GetAllNodes()) {
        AscendString name;
        ASSERT_EQ(node.GetName(name), GRAPH_SUCCESS);
        if (name == "reshape") {
            reshapeNode = node;
        } else if (name == "add") {
            addNode = node;
        }
    }
    ASSERT_EQ(reshapeNode.UpdateOutputDesc(0, TensorDesc()), GRAPH_SUCCESS);
    SetInputDesc(addNode, 1, {1, 4, 8, 8, 8}, FORMAT_ND, DT_FLOAT);

    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    ClearPlatform();
}

// P0 safety probe: R also fixes Add input order; exchanged inputs are rejected.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RModeReshapeAddInputOrderMustNotFuse)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    std::vector<int64_t> dimsBias{4};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};
    auto graphBuilder = es::EsGraphBuilder("p0_r_swapped_add_inputs");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias", dimsBias, FORMAT_ND, DT_FLOAT);
    auto shape = graphBuilder.CreateInput(1, "shape", DT_INT64, FORMAT_ND, dimsShape);
    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    SetOutputDesc(*reshapeOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", reshapeOutput, convOutput);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    ClearPlatform();
}

// ============================================================================
// P0 safety probe: the R shape Data must not be mapped from a parent Const.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RModeParentConstShapeMustNotFuse)
{
    SetUpFixpipePlatform();
    auto graphCase = BuildP0ParentConstMappedConv3DReshapeGraph(false, true);
    ASSERT_NE(graphCase.parentGraph, nullptr);
    auto graph = graphCase.childGraph;
    ASSERT_NE(graph, nullptr);
    ASSERT_NE(graph->GetParentNode(), nullptr);
    GNode reshapeNode;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Reshape", reshapeNode));
    Tensor shapeTensor;
    ASSERT_EQ(reshapeNode.GetInputConstData(1, shapeTensor), GRAPH_SUCCESS);
    RunPass(graph, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv3D"), 1);
    ClearPlatform();
}

// ============================================================================
// P0 safety probe: R accepts only rank-one bias, not the C-mode high-rank
// normalization rules.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RModeRank4BiasMustNotFuse)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    std::vector<int64_t> dimsBias{1, 1, 1, 1};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};
    auto graphBuilder = es::EsGraphBuilder("p0_r_rank4_bias");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_rank4", dimsBias, FORMAT_ND, DT_FLOAT);
    auto shape = graphBuilder.CreateInput(1, "shape", DT_INT64, FORMAT_ND, dimsShape);
    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    SetOutputDesc(*reshapeOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 1);
    ClearPlatform();
}

// ============================================================================
// Legacy compatibility: the old R path checks the bias rank and dtype, but does
// not reject -1/-2 for a rank-one Conv3D bias.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RModeDynamicBiasMustFuse)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    std::vector<int64_t> dimsBias{-1};
    std::vector<int64_t> dimsShape{5};
    std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};
    auto graphBuilder = es::EsGraphBuilder("p0_r_dynamic_bias");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_ND, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NCDHW, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias_dynamic", dimsBias, FORMAT_ND, DT_FLOAT);
    auto shape = graphBuilder.CreateInput(1, "shape", DT_INT64, FORMAT_ND, dimsShape);
    auto convOutput = BuildConvNode(graphBuilder, "conv3d", "Conv3D", x, filter,
                                    {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, "NCDHW");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto reshapeOutput = BuildReshapeNode(graphBuilder, "reshape", bias, shape);
    SetOutputDesc(*reshapeOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, reshapeOutput);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_ND, DT_FLOAT);
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 0);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv3D", fusedConv));
    EXPECT_NE(fusedConv.GetInDataNodesAndPortIndexs(2).first, nullptr);
    ClearPlatform();
}

// ============================================================================
// P0 target-graph probe: a legal C high-rank bias must remain normalized to
// [C] after Replacement.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstHighRankBiasShapeMustBeNormalized)
{
    SetUpFixpipePlatform();
    auto graph = BuildP0DirectConstConvAddGraph("Conv3D", "Add", {1, 1, 1, 1, 64},
        {1, 4, 4, 4, 64}, FORMAT_NDHWC, "NDHWC");
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv3D", fusedConv));
    TensorDesc fusedBiasDesc;
    ASSERT_EQ(fusedConv.GetInputDesc(2, fusedBiasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(fusedBiasDesc.GetShape().GetDims(), (std::vector<int64_t>{64}));
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    ClearPlatform();
}

// ============================================================================
// P0 target-graph probe: known Conv implementation-mode attributes are part of
// the externally observable computation configuration and must be preserved.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConvImplModeAttrMustBePreserved)
{
    SetUpFixpipePlatform();
    std::vector<int64_t> dimsX{1, 8, 8, 64};
    std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    std::vector<int64_t> dimsBias{64};
    std::vector<int64_t> dimsOut{1, 4, 4, 64};
    auto graphBuilder = es::EsGraphBuilder("p0_conv_impl_mode_attr");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias", dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {1, 1, 1, 1}, "NHWC");
    auto convNode = convOutput.GetProducer();
    int64_t implMode = 64;
    ASSERT_EQ(convNode->SetAttr("_op_impl_mode_enum", implMode), GRAPH_SUCCESS);
    SetOutputDesc(*convNode, 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, SUCCESS);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    int64_t fusedImplMode = 0;
    ASSERT_EQ(fusedConv.GetAttr("_op_impl_mode_enum", fusedImplMode), GRAPH_SUCCESS);
    EXPECT_EQ(fusedImplMode, implMode);
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: Variable is a valid training bias for all supported
// Conv types when the Add/BiasAdd node is BiasAdd.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0VariableSupportedConvTypesMustFuse)
{
    SetUpFixpipePlatform();
    for (const auto& convType : std::vector<std::string>{"DepthwiseConv2D", "Conv3D"}) {
        auto graph = BuildP0DirectVariableConvBiasAddGraph(convType, {4});
        ASSERT_NE(graph, nullptr);
        RunPass(graph, SUCCESS);
        EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
        EXPECT_EQ(CountNodes(graph, convType), 1);
    }
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: a Variable bias with exchanged BiasAdd inputs is not
// a supported fixed-order candidate.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0VariableAddInputOrderMustNotFuse)
{
    SetUpFixpipePlatform();
    const std::vector<int64_t> dimsX{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsOut{1, 4, 4, 64};
    auto graphBuilder = es::EsGraphBuilder("p0_variable_swapped_add");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_variable", {64}, FORMAT_ND, DT_FLOAT);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {0, 0, 0, 0}, "NHWC");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto swappedOutput = BuildBiasAddNode(graphBuilder, "biasadd", bias, convOutput);
    SetOutputDesc(*swappedOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({swappedOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: complete Const payloads with rank0/2/3 shapes are
// rejected for the C high-rank normalization path.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstRankMatrixMustNotFuse)
{
    SetUpFixpipePlatform();
    for (const auto& biasDims : std::vector<std::vector<int64_t>>{{}, {1, 64}, {1, 1, 64}}) {
        auto graph = BuildP0DirectConstConvAddGraph("Conv2D", "Add", biasDims,
            {1, 4, 4, 64}, FORMAT_NHWC, "NHWC");
        ASSERT_NE(graph, nullptr);
        RunPass(graph, GRAPH_NOT_CHANGED);
        EXPECT_EQ(CountNodes(graph, "Add"), 1);
    }
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: negative dimensions are rejected only after a complete
// payload is available, avoiding a payload-missing false positive.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstNegativeShapeMustNotFuse)
{
    SetUpFixpipePlatform();
    for (const auto& biasDims : std::vector<std::vector<int64_t>>{{-1}, {-2}, {-3}}) {
        auto graph = BuildP0DirectConstConvAddGraph("Conv2D", "Add", biasDims,
            {1, 4, 4, 64}, FORMAT_NHWC, "NHWC");
        ASSERT_NE(graph, nullptr);
        RunPass(graph, GRAPH_NOT_CHANGED);
        EXPECT_EQ(CountNodes(graph, "Add"), 1);
    }
    ClearPlatform();
}

// ============================================================================
// Old C-mode behavior: when a high-rank Const bias has at least four dimensions
// equal to 1, the last non-one dimension becomes the Conv bias shape.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstMultipleNonOneDimensionsUseLastDimension)
{
    SetUpFixpipePlatform();
    auto graph = BuildP0DirectConstConvAddGraph("Conv2D", "BiasAdd", {1, 1, 1, 1, 4, 64},
        {1, 4, 4, 64}, FORMAT_NHWC, "NHWC");
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);

    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    TensorDesc fusedBiasDesc;
    ASSERT_EQ(fusedConv.GetInputDesc(2, fusedBiasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(fusedBiasDesc.GetShape().GetDims(), (std::vector<int64_t>{64}));
    EXPECT_EQ(fusedBiasDesc.GetOriginShape().GetDims(), (std::vector<int64_t>{64}));
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: the three supported 2D origin formats can determine
// Cout; an unrelated origin format is rejected with a complete Const payload.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstCoutFormatMatrix)
{
    SetUpFixpipePlatform();
    struct FormatCase {
        Format format;
        std::string name;
        std::vector<int64_t> outputDims;
        bool shouldFuse;
    };
    const std::vector<FormatCase> cases = {
        {FORMAT_NCHW, "NCHW", {1, 64, 4, 4}, true},
        {FORMAT_NHWC, "NHWC", {1, 4, 4, 64}, true},
        {FORMAT_HWCN, "HWCN", {4, 4, 64, 1}, true},
        {FORMAT_ND, "ND", {1, 4, 4, 64}, false}
    };
    for (const auto& formatCase : cases) {
        auto graph = BuildP0DirectConstConvAddGraph("Conv2D", "BiasAdd", {64},
            formatCase.outputDims, formatCase.format, formatCase.name);
        ASSERT_NE(graph, nullptr);
        RunPass(graph, formatCase.shouldFuse ? SUCCESS : GRAPH_NOT_CHANGED);
        EXPECT_EQ(CountNodes(graph, "BiasAdd"), formatCase.shouldFuse ? 0 : 1);
    }
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: a Data node with a non-Const parent is P, not C, on
// FixPipe and must fuse as a direct placeholder.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0DataNonConstParentMustFuseAsPlaceholder)
{
    SetUpFixpipePlatform();
    auto graphCase = BuildP0ParentConstMappedConvAddGraph({64}, "Identity");
    ASSERT_NE(graphCase.parentGraph, nullptr);
    auto graph = graphCase.childGraph;
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString biasType;
    ASSERT_EQ(biasSource.first->GetType(biasType), GRAPH_SUCCESS);
    EXPECT_STREQ(biasType.GetString(), "Data");
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: a parent Const Data with complete but invalid C shape
// must be rejected and must not fall back to P.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ParentConstInvalidShapeMustNotFuse)
{
    SetUpFixpipePlatform();
    for (const auto& biasDims : std::vector<std::vector<int64_t>>{{-1}, {1, 1, 64}}) {
        auto graphCase = BuildP0ParentConstMappedConvAddGraph(biasDims);
        ASSERT_NE(graphCase.parentGraph, nullptr);
        auto graph = graphCase.childGraph;
        ASSERT_NE(graph, nullptr);
        RunPass(graph, GRAPH_NOT_CHANGED);
        EXPECT_EQ(CountNodes(graph, "Add"), 1);
    }
    ClearPlatform();
}

// ============================================================================
// P0 safety probe: a parent Const that cannot provide a readable payload is
// not a valid C source.  It must be rejected rather than falling back to the
// FixPipe direct-Data placeholder path.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ParentConstPayloadMissingMustNotFallbackToPlaceholder)
{
    SetUpFixpipePlatform();

    auto graphCase = BuildP0ParentConstMappedConvAddGraph({64}, "Const", false);
    ASSERT_NE(graphCase.parentGraph, nullptr);
    auto graph = graphCase.childGraph;
    ASSERT_NE(graph, nullptr);

    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 safety probe: isolate the direct-Const Cout mismatch with a complete
// payload, so rejection is proved by the Cout rule rather than payload
// absence.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0DirectConstCoutMismatchWithPayloadMustNotFuse)
{
    SetUpFixpipePlatform();

    auto graph = BuildP0DirectConstConvAddGraph("Conv2D", "Add", {32},
        {1, 4, 4, 64}, FORMAT_NHWC, "NHWC");
    ASSERT_NE(graph, nullptr);

    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: both remaining Const/Const-backed R source combinations
// are rejected independently of the direct-Const/Const case.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RParentConstSourceCombinationsMustNotFuse)
{
    SetUpFixpipePlatform();
    for (const auto& sourceCase : std::vector<std::pair<bool, bool>>{{true, false}, {true, true}}) {
        auto graphCase = BuildP0ParentConstMappedConv3DReshapeGraph(sourceCase.first, sourceCase.second);
        ASSERT_NE(graphCase.parentGraph, nullptr);
        auto graph = graphCase.childGraph;
        ASSERT_NE(graph, nullptr);
        RunPass(graph, GRAPH_NOT_CHANGED);
        EXPECT_EQ(CountNodes(graph, "Add"), 1);
        EXPECT_EQ(CountNodes(graph, "Reshape"), 1);
    }
    ClearPlatform();
}

// ============================================================================
// P0 safety probe: a missing Reshape shape input is rejected before any
// replacement attempt and must leave the graph unchanged.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0RShapeInputMissingMustNotFuse)
{
    SetUpFixpipePlatform();

    auto graph = BuildP0DirectConstRGraph({4}, DT_FLOAT16, false);
    ASSERT_NE(graph, nullptr);

    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Add"), 1);
    EXPECT_EQ(CountNodes(graph, "Reshape"), 1);

    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: when Add is the graph output, the fused Conv becomes
// the output producer and no Add remains in the path.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0AddGraphOutputMustFuse)
{
    SetUpFixpipePlatform();
    auto graph = BuildP0DirectConstConvAddGraph("Conv2D", "Add", {64},
        {1, 4, 4, 64}, FORMAT_NHWC, "NHWC");
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    const auto consumers = fusedConv.GetOutDataNodesAndPortIndexs(0);
    ASSERT_EQ(consumers.size(), 1U);
    ASSERT_NE(consumers[0].first, nullptr);
    AscendString consumerType;
    ASSERT_EQ(consumers[0].first->GetType(consumerType), GRAPH_SUCCESS);
    EXPECT_STREQ(consumerType.GetString(), "NetOutput");
    EXPECT_EQ(consumers[0].second, 0);
    ClearPlatform();
}

// ============================================================================
// P0 missing coverage: input/output/bias TensorDesc fields remain observable
// after replacement for an in-domain graph without offset_w.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0TensorDescFieldsMustBePreserved)
{
    SetUpFixpipePlatform();
    const TensorDesc xDesc = MakeP0TensorDesc({1, 8, 8, 64}, FORMAT_NHWC, DT_FLOAT);
    const TensorDesc filterDesc = MakeP0TensorDesc({64, 1, 1, 64}, FORMAT_NHWC, DT_FLOAT);
    const TensorDesc biasDesc = MakeP0TensorDesc({64}, FORMAT_NHWC, DT_FLOAT);
    const TensorDesc outputDesc = MakeP0TensorDesc({1, 4, 4, 64}, FORMAT_NHWC, DT_FLOAT);
    auto graphBuilder = es::EsGraphBuilder("p0_tensor_desc_fields");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, xDesc.GetShape().GetDims());
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", filterDesc.GetShape().GetDims(),
                                          FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithForcedPayload(graphBuilder, "bias", biasDesc.GetShape().GetDims(),
                                                FORMAT_NHWC, DT_FLOAT, 64U);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();
    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D")
        .Name("conv_desc")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), convNode, 1),
        GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateInputDesc(0, xDesc), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateInputDesc(1, filterDesc), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{0, 0, 0, 0};
    AscendString dataFormat("NHWC");
    convNode.SetAttr("strides", strides);
    convNode.SetAttr("pads", pads);
    convNode.SetAttr("data_format", dataFormat);
    SetOutputDesc(convNode, 0, outputDesc.GetShape().GetDims(), FORMAT_NHWC, DT_FLOAT);
    auto convOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(convNode, 0));
    auto addOutput = BuildAddNode(graphBuilder, "add_desc", convOutput, bias);
    ASSERT_EQ(addOutput.GetProducer()->UpdateInputDesc(0, outputDesc), GRAPH_SUCCESS);
    SetOutputDesc(*addOutput.GetProducer(), 0, outputDesc.GetShape().GetDims(), FORMAT_NHWC, DT_FLOAT);
    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    RunPass(graphPtr, SUCCESS);
    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graphPtr, "Conv2D", fusedConv));
    TensorDesc actual;
    ASSERT_EQ(fusedConv.GetInputDesc(0, actual), GRAPH_SUCCESS);
    ExpectTensorDescEqual(actual, xDesc);
    ASSERT_EQ(fusedConv.GetInputDesc(1, actual), GRAPH_SUCCESS);
    ExpectTensorDescEqual(actual, filterDesc);
    ASSERT_EQ(fusedConv.GetInputDesc(2, actual), GRAPH_SUCCESS);
    ExpectTensorDescEqual(actual, biasDesc);
    ASSERT_EQ(fusedConv.GetOutputDesc(0, actual), GRAPH_SUCCESS);
    ExpectTensorDescEqual(actual, outputDesc);
    ClearPlatform();
}

// ============================================================================
// NF-005: Conv and Add must be directly connected.  An intermediate node on
// the Conv output path is outside the fusion pattern and must be rejected.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0NonDirectConvAddMustNotFuse)
{
    SetUpFixpipePlatform();
    const std::vector<int64_t> dimsX{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 4, 4, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_non_direct_conv_add");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias", dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {0, 0, 0, 0}, "NHWC");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto intermediateOutput = BuildIdentityNode(graphBuilder, "conv_intermediate", convOutput);
    ASSERT_NE(intermediateOutput.GetProducer(), nullptr);
    SetOutputDesc(*intermediateOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", intermediateOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    EXPECT_EQ(CountNodes(graph, "Identity"), 1);
    EXPECT_EQ(CountNodes(graph, "Add"), 1);

    ClearPlatform();
}

// ============================================================================
// NF-028: a bias source through an unlisted intermediate node is not in the
// fusion whitelist.  The ordinary Pattern may match the Conv/Add shell, but
// MeetRequirements must reject the unknown bias source without changing the
// graph.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0UnsupportedBiasIntermediateMustNotFuse)
{
    SetUpFixpipePlatform();
    const std::vector<int64_t> dimsX{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 4, 4, 64};

    auto graphBuilder = es::EsGraphBuilder("p0_unsupported_bias_intermediate");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithValue(graphBuilder, "bias", dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto biasIntermediate = BuildIdentityNode(graphBuilder, "bias_intermediate", bias);
    ASSERT_NE(biasIntermediate.GetProducer(), nullptr);
    SetOutputDesc(*biasIntermediate.GetProducer(), 0, dimsBias, FORMAT_NHWC, DT_FLOAT);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {0, 0, 0, 0}, "NHWC");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto biasAddOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, biasIntermediate);
    SetOutputDesc(*biasAddOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({biasAddOutput});
    RunPass(graph, GRAPH_NOT_CHANGED);

    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    EXPECT_EQ(CountNodes(graph, "Identity"), 1);
    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 1);

    ClearPlatform();
}

// ============================================================================
// Legacy compatibility: C mode must use the Tensor Shape(), matching the old
// AdjustShapeOfBiasWeight() behavior even when OriginShape() has another rank.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0ConstShapeMismatchUsesShapeForLegacyCompatibility)
{
    SetUpFixpipePlatform();
    const std::vector<int64_t> dimsX{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsOut{1, 4, 4, 64};
    const TensorDesc biasDesc = [&]() {
        TensorDesc desc(Shape({64}), FORMAT_ND, DT_FLOAT);
        desc.SetOriginShape(Shape({1, 64}));
        desc.SetOriginFormat(FORMAT_ND);
        return desc;
    }();

    es::EsGraphBuilder graphBuilder("p0_const_shape_origin_shape_mismatch");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithOutputAndValueDescs(graphBuilder, "bias", biasDesc, biasDesc, 64U);
    ASSERT_NE(bias.GetProducer(), nullptr);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {0, 0, 0, 0}, "NHWC");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graph, nullptr);
    TensorDesc encodedBiasDesc;
    ASSERT_EQ(bias.GetProducer()->GetOutputDesc(0, encodedBiasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(encodedBiasDesc.GetShape().GetDims(), (std::vector<int64_t>{64}));
    EXPECT_EQ(encodedBiasDesc.GetOriginShape().GetDims(), (std::vector<int64_t>{1, 64}));
    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "BiasAdd"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    ClearPlatform();
}

// ============================================================================
// Legacy compatibility: P mode must use the Data output Shape(), matching the
// old GetWeightNode() placeholder branch even when OriginShape() has another rank.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0PlaceholderShapeMismatchUsesShapeForLegacyCompatibility)
{
    SetUpFixpipePlatform();
    const std::vector<int64_t> dimsX{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsOut{1, 4, 4, 64};
    const TensorDesc biasDesc = [&]() {
        TensorDesc desc(Shape({64}), FORMAT_ND, DT_FLOAT);
        desc.SetOriginShape(Shape({1, 64}));
        desc.SetOriginFormat(FORMAT_ND);
        return desc;
    }();

    es::EsGraphBuilder graphBuilder("p0_placeholder_shape_origin_shape_mismatch");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = graphBuilder.CreateInput(1, "bias_data", DT_FLOAT, FORMAT_ND, {64});
    ASSERT_NE(bias.GetProducer(), nullptr);
    ASSERT_EQ(bias.GetProducer()->UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {0, 0, 0, 0}, "NHWC");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = BuildAddNode(graphBuilder, "add", convOutput, bias);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graph, nullptr);
    TensorDesc encodedBiasDesc;
    ASSERT_EQ(bias.GetProducer()->GetOutputDesc(0, encodedBiasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(encodedBiasDesc.GetShape().GetDims(), (std::vector<int64_t>{64}));
    EXPECT_EQ(encodedBiasDesc.GetOriginShape().GetDims(), (std::vector<int64_t>{1, 64}));
    RunPass(graph, SUCCESS);
    EXPECT_EQ(CountNodes(graph, "Add"), 0);
    EXPECT_EQ(CountNodes(graph, "Conv2D"), 1);
    ClearPlatform();
}

// ============================================================================
// Migration evidence experiment: the old Fusion mutates a shared Const bias
// output descriptor before linking it to the fused Conv input2.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0SharedConstSourceDescriptorMutationIsObservable)
{
    SetUpFixpipePlatform();
    const std::vector<int64_t> dimsX{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{1, 1, 1, 1, 64};
    const std::vector<int64_t> dimsOut{1, 4, 4, 64};
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_ND);

    es::EsGraphBuilder graphBuilder("p0_shared_const_source_descriptor");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildConstNodeWithOutputAndValueDescs(graphBuilder, "shared_bias", biasDesc, biasDesc, 64U);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {0, 0, 0, 0}, "NHWC");
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    const TensorDesc addInputDesc = MakeP0TensorDesc(dimsOut, FORMAT_NHWC, DT_FLOAT);
    ASSERT_EQ(addOutput.GetProducer()->UpdateInputDesc(0, addInputDesc), GRAPH_SUCCESS);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto bypassOutput = BuildIdentityNode(graphBuilder, "bias_bypass", bias);
    ASSERT_NE(bypassOutput.GetProducer(), nullptr);
    SetOutputDesc(*bypassOutput.GetProducer(), 0, dimsBias, FORMAT_ND, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput, bypassOutput});
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    TensorDesc targetBiasDesc;
    ASSERT_EQ(fusedConv.GetInputDesc(2, targetBiasDesc), GRAPH_SUCCESS);
    EXPECT_EQ(targetBiasDesc.GetShape().GetDims(), (std::vector<int64_t>{64}));

    const auto source = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(source.first, nullptr);
    TensorDesc sourceDesc;
    ASSERT_EQ(source.first->GetOutputDesc(source.second, sourceDesc), GRAPH_SUCCESS);
    const std::vector<int64_t> normalizedBiasShape{64};
    EXPECT_EQ(sourceDesc.GetShape().GetDims(), normalizedBiasShape);
    EXPECT_EQ(sourceDesc.GetOriginShape().GetDims(), normalizedBiasShape);
    EXPECT_EQ(sourceDesc.GetFormat(), FORMAT_NHWC);
    EXPECT_EQ(sourceDesc.GetOriginFormat(), FORMAT_NHWC);
    ClearPlatform();
}

// ============================================================================
// Migration evidence experiment: the old Fusion rewrites both the source
// Variable descriptor and the fused Conv input2 descriptor.
// ============================================================================
TEST_F(BiasaddConvFusionPassTest, p0VariableBiasOriginMetadataIsObservable)
{
    SetUpFixpipePlatform();
    const std::vector<int64_t> dimsX{1, 8, 8, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsOut{1, 4, 4, 64};
    TensorDesc biasDesc(Shape({64}), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape({1, 64}));
    biasDesc.SetOriginFormat(FORMAT_NCHW);

    es::EsGraphBuilder graphBuilder("p0_variable_bias_origin_metadata");
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto filter = BuildConstNodeWithValue(graphBuilder, "filter", dimsFilter, FORMAT_NHWC, DT_FLOAT);
    auto bias = BuildVariableNode(graphBuilder, "bias_variable", {64}, FORMAT_ND, DT_FLOAT);
    ASSERT_NE(bias.GetProducer(), nullptr);
    ASSERT_EQ(bias.GetProducer()->UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    auto convOutput = BuildConvNode(graphBuilder, "conv", "Conv2D", x, filter,
                                    {1, 2, 2, 1}, {0, 0, 0, 0}, "NHWC");
    const TensorDesc xDesc = MakeP0TensorDesc(dimsX, FORMAT_NHWC, DT_FLOAT);
    const TensorDesc filterDesc = MakeP0TensorDesc(dimsFilter, FORMAT_NHWC, DT_FLOAT);
    ASSERT_EQ(convOutput.GetProducer()->UpdateInputDesc(0, xDesc), GRAPH_SUCCESS);
    ASSERT_EQ(convOutput.GetProducer()->UpdateInputDesc(1, filterDesc), GRAPH_SUCCESS);
    SetOutputDesc(*convOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);
    auto addOutput = BuildBiasAddNode(graphBuilder, "biasadd", convOutput, bias);
    const TensorDesc addInputDesc = MakeP0TensorDesc(dimsOut, FORMAT_NHWC, DT_FLOAT);
    ASSERT_EQ(addOutput.GetProducer()->UpdateInputDesc(0, addInputDesc), GRAPH_SUCCESS);
    SetOutputDesc(*addOutput.GetProducer(), 0, dimsOut, FORMAT_NHWC, DT_FLOAT);

    std::shared_ptr<Graph> graph = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graph, nullptr);
    RunPass(graph, SUCCESS);

    GNode fusedConv;
    ASSERT_TRUE(FindFirstNodeByType(graph, "Conv2D", fusedConv));
    TensorDesc targetBiasDesc;
    ASSERT_EQ(fusedConv.GetInputDesc(2, targetBiasDesc), GRAPH_SUCCESS);
    const std::vector<int64_t> normalizedBiasShape{64};
    EXPECT_EQ(targetBiasDesc.GetShape().GetDims(), normalizedBiasShape);
    EXPECT_EQ(targetBiasDesc.GetOriginShape().GetDims(), normalizedBiasShape);
    EXPECT_EQ(targetBiasDesc.GetOriginFormat(), FORMAT_NHWC);
    const auto source = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(source.first, nullptr);
    TensorDesc sourceDesc;
    ASSERT_EQ(source.first->GetOutputDesc(source.second, sourceDesc), GRAPH_SUCCESS);
    EXPECT_EQ(sourceDesc.GetShape().GetDims(), normalizedBiasShape);
    EXPECT_EQ(sourceDesc.GetOriginShape().GetDims(), normalizedBiasShape);
    EXPECT_EQ(sourceDesc.GetFormat(), FORMAT_NHWC);
    EXPECT_EQ(sourceDesc.GetOriginFormat(), FORMAT_NHWC);
    ClearPlatform();
}

// ============================================================================
// ============================================================================

class BiasaddConvFusionAcceptanceTest : public testing::Test {
protected:
    void SetUp() override
    {
        PlatformInfoManager::Instance().platform_info_map_.clear();
        PlatformInfo platformInfo;
        OptionalInfo optionalInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend910B";
        platformInfo.ai_core_intrinsic_dtype_map["Intrinsic_fix_pipe_l0c2out"] = {"float16"};
        optionalInfo.soc_version = "Ascend910B";
        PlatformInfoManager::Instance().platform_info_map_["Ascend910B"] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    }

    void TearDown() override
    {
        PlatformInfoManager::Instance().platform_info_map_.clear();
    }
};

class BiasaddConvFusionAcceptanceNonFixpipeTest : public testing::Test {
protected:
    void SetUp() override
    {
        PlatformInfoManager::Instance().platform_info_map_.clear();
        PlatformInfo platformInfo;
        OptionalInfo optionalInfo;
        platformInfo.soc_info.ai_core_cnt = 32;
        platformInfo.str_info.short_soc_version = "Ascend910A";
        optionalInfo.soc_version = "Ascend910A";
        PlatformInfoManager::Instance().platform_info_map_["Ascend910A"] = platformInfo;
        PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    }

    void TearDown() override
    {
        PlatformInfoManager::Instance().platform_info_map_.clear();
    }
};

TEST_F(BiasaddConvFusionAcceptanceNonFixpipeTest, acceptanceLegacyConstBiasNonFixpipeFuses)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l01_const_nonfixpipe");
    auto x = graphBuilder.CreateInput(0, "acceptance_l01_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name("acceptance_l01_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    auto filter = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(filterNode, 0));

    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name("acceptance_l01_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(64U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);
    auto bias = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasNode, 0));

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D")
        .Name("acceptance_l01_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto convOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(convNode, 0));

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd")
        .Name("acceptance_l01_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, biasAddNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode squareNode = es::CompliantNodeBuilder(graph)
        .OpType("Square")
        .Name("acceptance_l01_square")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    GNode asinNode = es::CompliantNodeBuilder(graph)
        .OpType("Asin")
        .Name("acceptance_l01_asin")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasAddNode, 0, squareNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasAddNode, 0, asinNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(squareNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    ASSERT_EQ(asinNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto squareOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(squareNode, 0));
    auto asinOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(asinNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({squareOutput, asinOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t biasAddCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv2D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "BiasAdd") {
            ++biasAddCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(biasAddCount, 0);

    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l01_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l01_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l01_bias");
    const auto squareSource = squareNode.GetInDataNodesAndPortIndexs(0);
    const auto asinSource = asinNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(squareSource.first, nullptr);
    ASSERT_NE(asinSource.first, nullptr);
    AscendString sourceType;
    ASSERT_EQ(squareSource.first->GetType(sourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceType.GetString(), "Conv2D");
    ASSERT_EQ(asinSource.first->GetType(sourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceType.GetString(), "Conv2D");

    std::vector<int64_t> actualStrides;
    std::vector<int64_t> actualPads;
    ASSERT_EQ(fusedConv.GetAttr("strides", actualStrides), GRAPH_SUCCESS);
    ASSERT_EQ(fusedConv.GetAttr("pads", actualPads), GRAPH_SUCCESS);
    EXPECT_EQ(actualStrides, strides);
    EXPECT_EQ(actualPads, pads);
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptanceLegacyConstBiasFixpipeFuses)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l02_const_fixpipe");
    auto x = graphBuilder.CreateInput(0, "acceptance_l02_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name("acceptance_l02_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);

    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name("acceptance_l02_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(64U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D")
        .Name("acceptance_l02_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd")
        .Name("acceptance_l02_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, biasAddNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode squareNode = es::CompliantNodeBuilder(graph)
        .OpType("Square")
        .Name("acceptance_l02_square")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    GNode asinNode = es::CompliantNodeBuilder(graph)
        .OpType("Asin")
        .Name("acceptance_l02_asin")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasAddNode, 0, squareNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasAddNode, 0, asinNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(squareNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    ASSERT_EQ(asinNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto squareOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(squareNode, 0));
    auto asinOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(asinNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({squareOutput, asinOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t biasAddCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv2D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "BiasAdd") {
            ++biasAddCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(biasAddCount, 0);

    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l02_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l02_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l02_bias");
    const auto squareSource = squareNode.GetInDataNodesAndPortIndexs(0);
    const auto asinSource = asinNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(squareSource.first, nullptr);
    ASSERT_NE(asinSource.first, nullptr);
    AscendString sourceType;
    ASSERT_EQ(squareSource.first->GetType(sourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceType.GetString(), "Conv2D");
    ASSERT_EQ(asinSource.first->GetType(sourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceType.GetString(), "Conv2D");

    std::vector<int64_t> actualStrides;
    std::vector<int64_t> actualPads;
    ASSERT_EQ(fusedConv.GetAttr("strides", actualStrides), GRAPH_SUCCESS);
    ASSERT_EQ(fusedConv.GetAttr("pads", actualPads), GRAPH_SUCCESS);
    EXPECT_EQ(actualStrides, strides);
    EXPECT_EQ(actualPads, pads);
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptanceLegacyVariableAddDoesNotFuse)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l03_variable_add");
    auto x = graphBuilder.CreateInput(0, "acceptance_l03_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Variable")
        .Name("acceptance_l03_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Variable")
        .Name("acceptance_l03_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D")
        .Name("acceptance_l03_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name("acceptance_l03_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv2D") {
            ++convCount;
        } else if (type == "Add") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 1);
    EXPECT_EQ(convNode.GetInDataNodesAndPortIndexs(2).first, nullptr);

    const auto addInput0 = addNode.GetInDataNodesAndPortIndexs(0);
    const auto addInput1 = addNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(addInput0.first, nullptr);
    ASSERT_NE(addInput1.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(addInput0.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l03_conv");
    ASSERT_EQ(addInput1.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l03_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptanceLegacyConvWithBiasDoesNotFuse)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l04_conv_with_bias");
    auto x = graphBuilder.CreateInput(0, "acceptance_l04_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l04_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode convBiasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l04_conv_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(convBiasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(64U * sizeof(float), 0U);
    Tensor convBiasValue(biasDesc, biasBytes);
    ASSERT_EQ(convBiasNode.SetAttr("value", convBiasValue), GRAPH_SUCCESS);
    GNode addBiasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l04_add_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(addBiasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    Tensor addBiasValue(biasDesc, biasBytes);
    ASSERT_EQ(addBiasNode.SetAttr("value", addBiasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D").Name("acceptance_l04_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convBiasNode, 0, convNode, 2), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd").Name("acceptance_l04_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, addBiasNode, 0, biasAddNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        convCount += (type == "Conv2D");
        addCount += (type == "BiasAdd");
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 1);
    const auto convBiasSource = convNode.GetInDataNodesAndPortIndexs(2);
    const auto addConvSource = biasAddNode.GetInDataNodesAndPortIndexs(0);
    const auto addBiasSource = biasAddNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(convBiasSource.first, nullptr);
    ASSERT_NE(addConvSource.first, nullptr);
    ASSERT_NE(addBiasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(convBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l04_conv_bias");
    ASSERT_EQ(addConvSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l04_conv");
    ASSERT_EQ(addBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l04_add_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptanceLegacyReshapeDataBiasDoesNotFuse)
{
    const std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    const std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    const std::vector<int64_t> dimsBiasData{4, 4, 64, 4096};
    const std::vector<int64_t> dimsShape{5};
    const std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NCDHW, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NCDHW);
    TensorDesc shapeDesc(Shape(dimsShape), FORMAT_ND, DT_INT64);
    shapeDesc.SetOriginShape(Shape(dimsShape));
    shapeDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_ND, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_ND);
    es::EsGraphBuilder graphBuilder("acceptance_l05_r_data_bias");
    auto x = graphBuilder.CreateInput(0, "acceptance_l05_x", DT_FLOAT, FORMAT_ND, dimsX);
    auto biasData = graphBuilder.CreateInput(1, "acceptance_l05_bias_data", DT_FLOAT, FORMAT_NCHW, dimsBiasData);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l05_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(4U * 16U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);

    GNode shapeNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l05_shape")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(shapeNode.UpdateOutputDesc(0, shapeDesc), GRAPH_SUCCESS);
    const std::vector<int64_t> shapeValues{4, 4, 64, 64, 64};
    std::vector<uint8_t> shapeBytes(shapeValues.size() * sizeof(int64_t), 0U);
    std::memcpy(shapeBytes.data(), shapeValues.data(), shapeBytes.size());
    Tensor shapeValue(shapeDesc, shapeBytes);
    ASSERT_EQ(shapeNode.SetAttr("value", shapeValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv3D").Name("acceptance_l05_conv3d")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0, 0, 0};
    AscendString dataFormat("NCDHW");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode reshapeNode = es::CompliantNodeBuilder(graph)
        .OpType("Reshape").Name("acceptance_l05_reshape")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *biasData.GetProducer(), biasData.GetProducerOutIndex(),
        reshapeNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, shapeNode, 0, reshapeNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(reshapeNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_l05_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, reshapeNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t reshapeCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        convCount += (type == "Conv3D");
        reshapeCount += (type == "Reshape");
        addCount += (type == "Add");
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(reshapeCount, 1);
    EXPECT_EQ(addCount, 1);
    const auto reshapeBiasSource = reshapeNode.GetInDataNodesAndPortIndexs(0);
    const auto reshapeShapeSource = reshapeNode.GetInDataNodesAndPortIndexs(1);
    const auto addConvSource = addNode.GetInDataNodesAndPortIndexs(0);
    const auto addReshapeSource = addNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(reshapeBiasSource.first, nullptr);
    ASSERT_NE(reshapeShapeSource.first, nullptr);
    ASSERT_NE(addConvSource.first, nullptr);
    ASSERT_NE(addReshapeSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(reshapeBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l05_bias_data");
    ASSERT_EQ(reshapeShapeSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l05_shape");
    ASSERT_EQ(addConvSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l05_conv3d");
    ASSERT_EQ(addReshapeSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l05_reshape");
}

TEST_F(BiasaddConvFusionAcceptanceNonFixpipeTest, acceptanceLegacyDirectDataNonFixpipeDoesNotFuse)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l06_data_nonfixpipe");
    auto x = graphBuilder.CreateInput(0, "acceptance_l06_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto bias = graphBuilder.CreateInput(1, "acceptance_l06_bias_data", DT_FLOAT, FORMAT_ND, dimsBias);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l06_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D").Name("acceptance_l06_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd").Name("acceptance_l06_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), biasAddNode, 1),
        GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        convCount += (type == "Conv2D");
        addCount += (type == "BiasAdd");
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 1);
    EXPECT_EQ(convNode.GetInDataNodesAndPortIndexs(2).first, nullptr);
    const auto addConvSource = biasAddNode.GetInDataNodesAndPortIndexs(0);
    const auto addBiasSource = biasAddNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(addConvSource.first, nullptr);
    ASSERT_NE(addBiasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(addConvSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l06_conv");
    ASSERT_EQ(addBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l06_bias_data");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptanceLegacyDirectDataFixpipeFuses)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l07_data_fixpipe");
    auto x = graphBuilder.CreateInput(0, "acceptance_l07_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto bias = graphBuilder.CreateInput(1, "acceptance_l07_bias_data", DT_FLOAT, FORMAT_ND, dimsBias);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l07_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D").Name("acceptance_l07_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd").Name("acceptance_l07_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), biasAddNode, 1),
        GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv2D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "BiasAdd") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l07_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l07_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l07_bias_data");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptanceLegacyConstCoutMismatchDoesNotFuse)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{1};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l08_cout_mismatch");
    auto x = graphBuilder.CreateInput(0, "acceptance_l08_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l08_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l08_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D").Name("acceptance_l08_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_l08_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        convCount += (type == "Conv2D");
        addCount += (type == "Add");
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 1);
    EXPECT_EQ(convNode.GetInDataNodesAndPortIndexs(2).first, nullptr);
    const auto addConvSource = addNode.GetInDataNodesAndPortIndexs(0);
    const auto addBiasSource = addNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(addConvSource.first, nullptr);
    ASSERT_NE(addBiasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(addConvSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l08_conv");
    ASSERT_EQ(addBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l08_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptancePatternConv2dAddConstFuses)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_p01_conv2d_add");
    auto x = graphBuilder.CreateInput(0, "acceptance_p01_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p01_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p01_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(64U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D").Name("acceptance_p01_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_p01_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv2D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "Add") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p01_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p01_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p01_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptancePatternDepthwiseAddConstFuses)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 1};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 56, 56, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_p02_depthwise_add");
    auto x = graphBuilder.CreateInput(0, "acceptance_p02_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p02_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p02_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(64U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("DepthwiseConv2D").Name("acceptance_p02_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_p02_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "DepthwiseConv2D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "Add") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p02_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p02_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p02_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptancePatternDepthwiseBiasAddVariableFuses)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 1};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 56, 56, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_p03_depthwise_biasadd_variable");
    auto x = graphBuilder.CreateInput(0, "acceptance_p03_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p03_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Variable").Name("acceptance_p03_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("DepthwiseConv2D").Name("acceptance_p03_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd").Name("acceptance_p03_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, biasAddNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "DepthwiseConv2D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "BiasAdd") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p03_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p03_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p03_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptancePatternConv3dAddConstFuses)
{
    const std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    const std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    const std::vector<int64_t> dimsBias{4};
    const std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NCDHW, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NCDHW);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_ND, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_ND);
    es::EsGraphBuilder graphBuilder("acceptance_p04_conv3d_add");
    auto x = graphBuilder.CreateInput(0, "acceptance_p04_x", DT_FLOAT, FORMAT_ND, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p04_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(4U * 16U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p04_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(4U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv3D").Name("acceptance_p04_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0, 0, 0};
    AscendString dataFormat("NCDHW");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_p04_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv3D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "Add") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p04_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p04_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p04_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptancePatternConv3dBiasAddConstFuses)
{
    const std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    const std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    const std::vector<int64_t> dimsBias{4};
    const std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NCDHW, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NCDHW);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_ND, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_ND);
    es::EsGraphBuilder graphBuilder("acceptance_p05_conv3d_biasadd");
    auto x = graphBuilder.CreateInput(0, "acceptance_p05_x", DT_FLOAT, FORMAT_ND, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p05_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(4U * 16U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p05_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(4U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv3D").Name("acceptance_p05_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0, 0, 0};
    AscendString dataFormat("NCDHW");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd").Name("acceptance_p05_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, biasAddNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv3D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "BiasAdd") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p05_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p05_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p05_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptancePatternRSingleFuses)
{
    const std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    const std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    const std::vector<int64_t> dimsBias{4};
    const std::vector<int64_t> dimsShape{5};
    const std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NCDHW, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NCDHW);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_ND, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_ND);
    es::EsGraphBuilder graphBuilder("acceptance_p06_r_single_output");
    auto x = graphBuilder.CreateInput(0, "acceptance_p06_x", DT_FLOAT, FORMAT_ND, dimsX);
    auto shape = graphBuilder.CreateInput(1, "acceptance_p06_shape", DT_INT64, FORMAT_ND, dimsShape);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p06_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(16U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p06_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(4U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv3D").Name("acceptance_p06_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0, 0, 0};
    AscendString dataFormat("NCDHW");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode reshapeNode = es::CompliantNodeBuilder(graph)
        .OpType("Reshape").Name("acceptance_p06_reshape")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, reshapeNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshapeNode, 1),
        GRAPH_SUCCESS);
    ASSERT_EQ(reshapeNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_p06_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, reshapeNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    int32_t reshapeCount = 0;
    GNode fusedConv;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv3D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "Add") {
            ++addCount;
        } else if (type == "Reshape") {
            ++reshapeCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    EXPECT_EQ(reshapeCount, 0);
    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    ASSERT_NE(xSource.first, nullptr);
    ASSERT_NE(filterSource.first, nullptr);
    ASSERT_NE(biasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(xSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p06_x");
    ASSERT_EQ(filterSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p06_filter");
    ASSERT_EQ(biasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p06_bias");
}

TEST_F(BiasaddConvFusionAcceptanceTest, acceptancePatternRDoubleFusesAndKeepsBypass)
{
    const std::vector<int64_t> dimsX{1, 4, 8, 8, 8};
    const std::vector<int64_t> dimsFilter{4, 4, 1, 1, 1};
    const std::vector<int64_t> dimsBias{4};
    const std::vector<int64_t> dimsShape{5};
    const std::vector<int64_t> dimsOut{1, 4, 8, 8, 8};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NCDHW, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NCDHW);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_ND, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_ND, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_ND);
    es::EsGraphBuilder graphBuilder("acceptance_p07_r_dual_output");
    auto x = graphBuilder.CreateInput(0, "acceptance_p07_x", DT_FLOAT, FORMAT_ND, dimsX);
    auto shape = graphBuilder.CreateInput(1, "acceptance_p07_shape", DT_INT64, FORMAT_ND, dimsShape);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p07_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(16U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_p07_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(4U * sizeof(float), 0U);
    Tensor biasValue(biasDesc, biasBytes);
    ASSERT_EQ(biasNode.SetAttr("value", biasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv3D").Name("acceptance_p07_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0, 0, 0};
    AscendString dataFormat("NCDHW");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode reshapeNode = es::CompliantNodeBuilder(graph)
        .OpType("Reshape").Name("acceptance_p07_reshape")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, reshapeNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshapeNode, 1),
        GRAPH_SUCCESS);
    ASSERT_EQ(reshapeNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_p07_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, reshapeNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    GNode identityNode = es::CompliantNodeBuilder(graph)
        .OpType("Identity").Name("acceptance_p07_identity")
        .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, reshapeNode, 0, identityNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(identityNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto identityOutput = es::EsTensorHolder(
        graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(identityNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput, identityOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), SUCCESS);

    int32_t convCount = 0;
    int32_t addCount = 0;
    int32_t reshapeCount = 0;
    GNode fusedConv;
    GNode targetReshape;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv3D") {
            ++convCount;
            fusedConv = node;
        } else if (type == "Add") {
            ++addCount;
        } else if (type == "Reshape") {
            ++reshapeCount;
            targetReshape = node;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 0);
    EXPECT_EQ(reshapeCount, 1);

    const auto convBiasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    const auto reshapeBiasSource = targetReshape.GetInDataNodesAndPortIndexs(0);
    const auto reshapeShapeSource = targetReshape.GetInDataNodesAndPortIndexs(1);
    const auto identitySource = identityNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(convBiasSource.first, nullptr);
    ASSERT_NE(reshapeBiasSource.first, nullptr);
    ASSERT_NE(reshapeShapeSource.first, nullptr);
    ASSERT_NE(identitySource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(convBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p07_bias");
    ASSERT_EQ(reshapeBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p07_bias");
    ASSERT_EQ(reshapeShapeSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_p07_shape");
    AscendString sourceType;
    ASSERT_EQ(identitySource.first->GetType(sourceType), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceType.GetString(), "Reshape");
}

TEST_F(BiasaddConvFusionAcceptanceNonFixpipeTest, acceptanceLegacyVariableAddNonFixpipeDoesNotFuse)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l09_variable_add");
    auto x = graphBuilder.CreateInput(0, "acceptance_l09_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Variable")
        .Name("acceptance_l09_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    GNode biasNode = es::CompliantNodeBuilder(graph)
        .OpType("Variable")
        .Name("acceptance_l09_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(biasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D")
        .Name("acceptance_l09_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name("acceptance_l09_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, biasNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        if (type == "Conv2D") {
            ++convCount;
        } else if (type == "Add") {
            ++addCount;
        }
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 1);
    EXPECT_EQ(convNode.GetInDataNodesAndPortIndexs(2).first, nullptr);

    const auto addInput0 = addNode.GetInDataNodesAndPortIndexs(0);
    const auto addInput1 = addNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(addInput0.first, nullptr);
    ASSERT_NE(addInput1.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(addInput0.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l09_conv");
    ASSERT_EQ(addInput1.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l09_bias");
}

TEST_F(BiasaddConvFusionAcceptanceNonFixpipeTest, acceptanceLegacyConvWithBiasNonFixpipeDoesNotFuse)
{
    const std::vector<int64_t> dimsX{1, 56, 56, 64};
    const std::vector<int64_t> dimsFilter{64, 1, 1, 64};
    const std::vector<int64_t> dimsBias{64};
    const std::vector<int64_t> dimsOut{1, 28, 28, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NHWC, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc biasDesc(Shape(dimsBias), FORMAT_NHWC, DT_FLOAT);
    biasDesc.SetOriginShape(Shape(dimsBias));
    biasDesc.SetOriginFormat(FORMAT_NHWC);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_NHWC, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_NHWC);
    es::EsGraphBuilder graphBuilder("acceptance_l10_conv_with_bias");
    auto x = graphBuilder.CreateInput(0, "acceptance_l10_x", DT_FLOAT, FORMAT_NHWC, dimsX);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l10_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(64U * 64U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);
    GNode convBiasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l10_conv_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(convBiasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> biasBytes(64U * sizeof(float), 0U);
    Tensor convBiasValue(biasDesc, biasBytes);
    ASSERT_EQ(convBiasNode.SetAttr("value", convBiasValue), GRAPH_SUCCESS);
    GNode addBiasNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l10_add_bias")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(addBiasNode.UpdateOutputDesc(0, biasDesc), GRAPH_SUCCESS);
    Tensor addBiasValue(biasDesc, biasBytes);
    ASSERT_EQ(addBiasNode.SetAttr("value", addBiasValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv2D").Name("acceptance_l10_conv")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convBiasNode, 0, convNode, 2), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode biasAddNode = es::CompliantNodeBuilder(graph)
        .OpType("BiasAdd").Name("acceptance_l10_biasadd")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, biasAddNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, addBiasNode, 0, biasAddNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(biasAddNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        convCount += (type == "Conv2D");
        addCount += (type == "BiasAdd");
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(addCount, 1);
    const auto convBiasSource = convNode.GetInDataNodesAndPortIndexs(2);
    const auto addConvSource = biasAddNode.GetInDataNodesAndPortIndexs(0);
    const auto addBiasSource = biasAddNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(convBiasSource.first, nullptr);
    ASSERT_NE(addConvSource.first, nullptr);
    ASSERT_NE(addBiasSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(convBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l10_conv_bias");
    ASSERT_EQ(addConvSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l10_conv");
    ASSERT_EQ(addBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l10_add_bias");
}

TEST_F(BiasaddConvFusionAcceptanceNonFixpipeTest, acceptanceLegacyReshapeDataBiasNonFixpipeDoesNotFuse)
{
    const std::vector<int64_t> dimsX{4, 16, 64, 64, 64};
    const std::vector<int64_t> dimsFilter{4, 16, 1, 1, 1};
    const std::vector<int64_t> dimsBiasData{4, 4, 64, 4096};
    const std::vector<int64_t> dimsShape{5};
    const std::vector<int64_t> dimsOut{4, 4, 64, 64, 64};
    TensorDesc filterDesc(Shape(dimsFilter), FORMAT_NCDHW, DT_FLOAT);
    filterDesc.SetOriginShape(Shape(dimsFilter));
    filterDesc.SetOriginFormat(FORMAT_NCDHW);
    TensorDesc shapeDesc(Shape(dimsShape), FORMAT_ND, DT_INT64);
    shapeDesc.SetOriginShape(Shape(dimsShape));
    shapeDesc.SetOriginFormat(FORMAT_ND);
    TensorDesc outputDesc(Shape(dimsOut), FORMAT_ND, DT_FLOAT);
    outputDesc.SetOriginShape(Shape(dimsOut));
    outputDesc.SetOriginFormat(FORMAT_ND);
    es::EsGraphBuilder graphBuilder("acceptance_l11_r_data_bias");
    auto x = graphBuilder.CreateInput(0, "acceptance_l11_x", DT_FLOAT, FORMAT_ND, dimsX);
    auto biasData = graphBuilder.CreateInput(1, "acceptance_l11_bias_data", DT_FLOAT, FORMAT_NCHW, dimsBiasData);
    auto graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    GNode filterNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l11_filter")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(filterNode.UpdateOutputDesc(0, filterDesc), GRAPH_SUCCESS);
    std::vector<uint8_t> filterBytes(4U * 16U * sizeof(float), 0U);
    Tensor filterValue(filterDesc, filterBytes);
    ASSERT_EQ(filterNode.SetAttr("value", filterValue), GRAPH_SUCCESS);

    GNode shapeNode = es::CompliantNodeBuilder(graph)
        .OpType("Const").Name("acceptance_l11_shape")
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(shapeNode.UpdateOutputDesc(0, shapeDesc), GRAPH_SUCCESS);
    const std::vector<int64_t> shapeValues{4, 4, 64, 64, 64};
    std::vector<uint8_t> shapeBytes(shapeValues.size() * sizeof(int64_t), 0U);
    std::memcpy(shapeBytes.data(), shapeValues.data(), shapeBytes.size());
    Tensor shapeValue(shapeDesc, shapeBytes);
    ASSERT_EQ(shapeNode.SetAttr("value", shapeValue), GRAPH_SUCCESS);

    GNode convNode = es::CompliantNodeBuilder(graph)
        .OpType("Conv3D").Name("acceptance_l11_conv3d")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0),
        GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, filterNode, 0, convNode, 1), GRAPH_SUCCESS);
    std::vector<int64_t> strides{1, 1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0, 0, 0};
    AscendString dataFormat("NCDHW");
    ASSERT_EQ(convNode.SetAttr("strides", strides), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("pads", pads), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    ASSERT_EQ(convNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode reshapeNode = es::CompliantNodeBuilder(graph)
        .OpType("Reshape").Name("acceptance_l11_reshape")
        .IrDefInputs({
            {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, *biasData.GetProducer(), biasData.GetProducerOutIndex(),
        reshapeNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, shapeNode, 0, reshapeNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(reshapeNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);

    GNode addNode = es::CompliantNodeBuilder(graph)
        .OpType("Add").Name("acceptance_l11_add")
        .IrDefInputs({
            {"x1", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", es::CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, convNode, 0, addNode, 0), GRAPH_SUCCESS);
    ASSERT_EQ(es::AddEdgeAndUpdatePeerDesc(*graph, reshapeNode, 0, addNode, 1), GRAPH_SUCCESS);
    ASSERT_EQ(addNode.UpdateOutputDesc(0, outputDesc), GRAPH_SUCCESS);
    auto addOutput = es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(addNode, 0));

    std::shared_ptr<Graph> graphPtr = graphBuilder.BuildAndReset({addOutput});
    ASSERT_NE(graphPtr, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName("BiasaddConvFusionPass");
    BiasaddConvFusionPass pass;
    ASSERT_EQ(pass.Run(graphPtr, passContext), GRAPH_NOT_CHANGED);

    int32_t convCount = 0;
    int32_t reshapeCount = 0;
    int32_t addCount = 0;
    for (const auto &node : graphPtr->GetAllNodes()) {
        AscendString type;
        ASSERT_EQ(node.GetType(type), GRAPH_SUCCESS);
        convCount += (type == "Conv3D");
        reshapeCount += (type == "Reshape");
        addCount += (type == "Add");
    }
    EXPECT_EQ(convCount, 1);
    EXPECT_EQ(reshapeCount, 1);
    EXPECT_EQ(addCount, 1);
    const auto reshapeBiasSource = reshapeNode.GetInDataNodesAndPortIndexs(0);
    const auto reshapeShapeSource = reshapeNode.GetInDataNodesAndPortIndexs(1);
    const auto addConvSource = addNode.GetInDataNodesAndPortIndexs(0);
    const auto addReshapeSource = addNode.GetInDataNodesAndPortIndexs(1);
    ASSERT_NE(reshapeBiasSource.first, nullptr);
    ASSERT_NE(reshapeShapeSource.first, nullptr);
    ASSERT_NE(addConvSource.first, nullptr);
    ASSERT_NE(addReshapeSource.first, nullptr);
    AscendString sourceName;
    ASSERT_EQ(reshapeBiasSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l11_bias_data");
    ASSERT_EQ(reshapeShapeSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l11_shape");
    ASSERT_EQ(addConvSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l11_conv3d");
    ASSERT_EQ(addReshapeSource.first->GetName(sourceName), GRAPH_SUCCESS);
    EXPECT_STREQ(sourceName.GetString(), "acceptance_l11_reshape");
}
