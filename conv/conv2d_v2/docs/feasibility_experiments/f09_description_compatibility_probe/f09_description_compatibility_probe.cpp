#include <iostream>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "graph/graph.h"

namespace {
using ge::AscendString;
using ge::AttrValue;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Graph;
using ge::GraphPtr;
using ge::Shape;
using ge::TensorDesc;
using ge::es::CompliantNodeBuilder;
using ge::es::EsGraphBuilder;
using ge::es::EsTensorHolder;

TensorDesc MakeDesc(const std::vector<int64_t> &dims, Format format)
{
    TensorDesc desc(Shape(dims), format, DataType::DT_FLOAT);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    return desc;
}

GNode BuildConv2D(Graph *graph, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Conv2D")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({
            {"strides", CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"pads", CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
            {"dilations", CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()},
            {"groups", CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()},
            {"data_format", CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()},
            {"offset_x", CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()}
        })
        .Build();
}

GNode BuildAdd(Graph *graph, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

template <typename T>
bool SetTypedAttr(GNode &node, const char *name, T value)
{
    return node.SetAttr(AscendString(name), value) == ge::GRAPH_SUCCESS;
}

bool SetConvAttrs(GNode &node)
{
    return SetTypedAttr(node, "strides", std::vector<int64_t>{1, 1, 1, 1}) &&
        SetTypedAttr(node, "pads", std::vector<int64_t>{0, 0, 0, 0}) &&
        SetTypedAttr(node, "dilations", std::vector<int64_t>{1, 1, 1, 1}) &&
        SetTypedAttr(node, "groups", int64_t(1)) &&
        SetTypedAttr(node, "data_format", AscendString("NHWC")) &&
        SetTypedAttr(node, "offset_x", int64_t(0));
}

bool IsValidNode(const GNode &node)
{
    AscendString type;
    return node.GetType(type) == ge::GRAPH_SUCCESS && !(type == "");
}

bool SameDesc(const TensorDesc &lhs, const TensorDesc &rhs)
{
    return lhs.GetShape().GetDims() == rhs.GetShape().GetDims() &&
        lhs.GetOriginShape().GetDims() == rhs.GetOriginShape().GetDims() &&
        lhs.GetDataType() == rhs.GetDataType() && lhs.GetFormat() == rhs.GetFormat() &&
        lhs.GetOriginFormat() == rhs.GetOriginFormat();
}

struct SourceGraph {
    GraphPtr graph;
    TensorDesc convOutputDesc;
    TensorDesc tailInputDesc;
};

SourceGraph BuildSourceGraph()
{
    EsGraphBuilder builder("f09DescriptionMismatchSource");
    const TensorDesc xDesc = MakeDesc({1, 4, 4, 4}, Format::FORMAT_NHWC);
    const TensorDesc filterDesc = MakeDesc({1, 1, 4, 4}, Format::FORMAT_HWCN);
    const TensorDesc biasDesc = MakeDesc({4}, Format::FORMAT_ND);
    const TensorDesc mismatchedTailInputDesc = MakeDesc({1, 4, 4, 4}, Format::FORMAT_NCHW);

    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", filterDesc.GetDataType(), filterDesc.GetFormat(),
                                      filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(),
                                    biasDesc.GetShape().GetDims());

    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv2D(graph, "sourceConv");
    GNode add = BuildAdd(graph, "sourceAdd");
    if (!IsValidNode(conv) || !IsValidNode(add) ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) !=
            ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) !=
            ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, add, 0) != ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), add, 1) !=
            ge::GRAPH_SUCCESS || !SetConvAttrs(conv) ||
        conv.UpdateInputDesc(0, xDesc) != ge::GRAPH_SUCCESS ||
        conv.UpdateInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS ||
        conv.UpdateOutputDesc(0, xDesc) != ge::GRAPH_SUCCESS ||
        add.UpdateInputDesc(0, mismatchedTailInputDesc) != ge::GRAPH_SUCCESS ||
        add.UpdateInputDesc(1, biasDesc) != ge::GRAPH_SUCCESS ||
        add.UpdateOutputDesc(0, mismatchedTailInputDesc) != ge::GRAPH_SUCCESS) {
        return {};
    }

    EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
    auto uniqueGraph = builder.BuildAndReset({output});
    return {GraphPtr(std::move(uniqueGraph)), xDesc, mismatchedTailInputDesc};
}

bool BuildReplacement(const SourceGraph &source)
{
    EsGraphBuilder builder("f09DescriptionMismatchReplacement");
    const TensorDesc xDesc = MakeDesc({1, 4, 4, 4}, Format::FORMAT_NHWC);
    const TensorDesc filterDesc = MakeDesc({1, 1, 4, 4}, Format::FORMAT_HWCN);
    const TensorDesc biasDesc = MakeDesc({4}, Format::FORMAT_ND);
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", filterDesc.GetDataType(), filterDesc.GetFormat(),
                                      filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(),
                                    biasDesc.GetShape().GetDims());
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv2D(graph, "replacementConv");
    if (!IsValidNode(conv) || !SetConvAttrs(conv) ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) !=
            ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) !=
            ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), conv, 2) !=
            ge::GRAPH_SUCCESS || conv.UpdateInputDesc(0, xDesc) != ge::GRAPH_SUCCESS ||
        conv.UpdateInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS ||
        conv.UpdateInputDesc(2, biasDesc) != ge::GRAPH_SUCCESS ||
        conv.UpdateOutputDesc(0, source.convOutputDesc) != ge::GRAPH_SUCCESS) {
        return false;
    }
    EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
    auto replacement = builder.BuildAndReset({output});
    if (replacement == nullptr) {
        return false;
    }
    TensorDesc outputDesc;
    const auto outputNode = replacement->FindNodeByName(AscendString("replacementConv"));
    return outputNode != nullptr && outputNode->GetOutputDesc(0, outputDesc) == ge::GRAPH_SUCCESS &&
        SameDesc(outputDesc, source.convOutputDesc);
}
}  // namespace

int main()
{
    const SourceGraph source = BuildSourceGraph();
    const bool sourceValid = source.graph != nullptr && !SameDesc(source.convOutputDesc, source.tailInputDesc);
    const bool replacementValid = sourceValid && BuildReplacement(source);
    std::cout << "sourceValid=" << (sourceValid ? "true" : "false")
              << ", replacementValid=" << (replacementValid ? "true" : "false") << std::endl;
    return !sourceValid ? 2 : (replacementValid ? 0 : 3);
}
