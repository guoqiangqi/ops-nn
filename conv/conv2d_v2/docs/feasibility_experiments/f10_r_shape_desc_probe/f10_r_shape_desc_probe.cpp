#include <iostream>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/ge_utils.h"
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

TensorDesc Desc(const std::vector<int64_t> &dims, Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    return desc;
}

GNode BuildConv3D(Graph *graph, const char *name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Conv3D")
        .Name(name)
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
            {"data_format", CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}
        })
        .Build();
}

GNode BuildReshape(Graph *graph, const char *name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name)
        .IrDefInputs({
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

bool SetAttr(GNode &node, const char *name, const std::vector<int64_t> &value)
{
    auto mutableValue = value;
    return node.SetAttr(AscendString(name), mutableValue) == ge::GRAPH_SUCCESS;
}

bool SetAttr(GNode &node, const char *name, const AscendString &value)
{
    auto mutableValue = value;
    return node.SetAttr(AscendString(name), mutableValue) == ge::GRAPH_SUCCESS;
}

bool IsValidNode(const GNode &node)
{
    AscendString type;
    return node.GetType(type) == ge::GRAPH_SUCCESS && !(type == "");
}

struct Source {
    GraphPtr graph;
    TensorDesc xDesc;
    TensorDesc filterDesc;
    TensorDesc biasDesc;
    TensorDesc shapeDesc;
    TensorDesc convOutputDesc;
    TensorDesc reshapeOutputDesc;
};

Source BuildSource(const TensorDesc &shapeDesc, bool setReshapeOutputDesc)
{
    EsGraphBuilder builder("f10_r_shape_desc_source");
    const auto xDesc = Desc({1, 4, 8, 8, 8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto filterDesc = Desc({4, 4, 1, 1, 1}, Format::FORMAT_NCDHW, DataType::DT_FLOAT);
    const auto biasDesc = Desc({4}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto convOutputDesc = Desc({1, 4, 8, 8, 8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    const auto reshapeOutputDesc = Desc({1, 4, 8, 8, 8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", filterDesc.GetDataType(), filterDesc.GetFormat(),
                                      filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(),
                                    biasDesc.GetShape().GetDims());
    auto shape = builder.CreateInput(3, "shape", shapeDesc.GetDataType(), shapeDesc.GetFormat(),
                                    shapeDesc.GetShape().GetDims());
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv3D(graph, "conv3d");
    GNode reshape = BuildReshape(graph, "reshape");
    auto add = CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name("add")
        .IrDefInputs({{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                      {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    const bool connected = IsValidNode(conv) && IsValidNode(reshape) && IsValidNode(add) &&
        SetAttr(conv, "strides", {1, 1, 1, 1, 1}) && SetAttr(conv, "pads", {0, 0, 0, 0, 0, 0}) &&
        SetAttr(conv, "data_format", AscendString("NCDHW")) &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), reshape, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, add, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, add, 1) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(0, xDesc) == ge::GRAPH_SUCCESS && conv.UpdateInputDesc(1, filterDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateOutputDesc(0, convOutputDesc) == ge::GRAPH_SUCCESS && reshape.UpdateInputDesc(0, biasDesc) == ge::GRAPH_SUCCESS &&
        reshape.UpdateInputDesc(1, shapeDesc) == ge::GRAPH_SUCCESS &&
        (!setReshapeOutputDesc || reshape.UpdateOutputDesc(0, reshapeOutputDesc) == ge::GRAPH_SUCCESS) &&
        add.UpdateInputDesc(0, convOutputDesc) == ge::GRAPH_SUCCESS && add.UpdateInputDesc(1, reshapeOutputDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateOutputDesc(0, convOutputDesc) == ge::GRAPH_SUCCESS;
    if (!connected) {
        return {};
    }
    const auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
    auto built = builder.BuildAndReset({output});
    return {GraphPtr(std::move(built)), xDesc, filterDesc, biasDesc, shapeDesc, convOutputDesc,
            setReshapeOutputDesc ? reshapeOutputDesc : TensorDesc()};
}

bool BuildSingleReplacement(const Source &source)
{
    EsGraphBuilder builder("f10_r_single_replacement");
    auto x = builder.CreateInput(0, "x", source.xDesc.GetDataType(), source.xDesc.GetFormat(), source.xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", source.filterDesc.GetDataType(), source.filterDesc.GetFormat(),
                                      source.filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", source.biasDesc.GetDataType(), source.biasDesc.GetFormat(),
                                    source.biasDesc.GetShape().GetDims());
    auto shape = builder.CreateInput(3, "shape", source.shapeDesc.GetDataType(), source.shapeDesc.GetFormat(),
                                    source.shapeDesc.GetShape().GetDims());
    (void)shape;
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv3D(graph, "replacement_conv3d");
    if (!IsValidNode(conv) || !SetAttr(conv, "strides", std::vector<int64_t>{1, 1, 1, 1, 1}) ||
        !SetAttr(conv, "pads", std::vector<int64_t>{0, 0, 0, 0, 0, 0}) ||
        !SetAttr(conv, "data_format", AscendString("NCDHW")) ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) != ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) != ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), conv, 2) != ge::GRAPH_SUCCESS ||
        conv.UpdateInputDesc(0, source.xDesc) != ge::GRAPH_SUCCESS || conv.UpdateInputDesc(1, source.filterDesc) != ge::GRAPH_SUCCESS ||
        conv.UpdateInputDesc(2, source.biasDesc) != ge::GRAPH_SUCCESS || conv.UpdateOutputDesc(0, source.convOutputDesc) != ge::GRAPH_SUCCESS) {
        return false;
    }
    const auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
    return builder.BuildAndReset({output}) != nullptr;
}

bool BuildDoubleReplacement(const Source &source)
{
    if (source.reshapeOutputDesc.GetDataType() == DataType::DT_UNDEFINED) {
        return false;
    }
    EsGraphBuilder builder("f10_r_double_replacement");
    auto x = builder.CreateInput(0, "x", source.xDesc.GetDataType(), source.xDesc.GetFormat(), source.xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", source.filterDesc.GetDataType(), source.filterDesc.GetFormat(),
                                      source.filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", source.biasDesc.GetDataType(), source.biasDesc.GetFormat(),
                                    source.biasDesc.GetShape().GetDims());
    auto shape = builder.CreateInput(3, "shape", source.shapeDesc.GetDataType(), source.shapeDesc.GetFormat(),
                                    source.shapeDesc.GetShape().GetDims());
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv3D(graph, "replacement_conv3d");
    GNode reshape = BuildReshape(graph, "replacement_reshape");
    if (!IsValidNode(conv) || !IsValidNode(reshape) ||
        !SetAttr(conv, "strides", std::vector<int64_t>{1, 1, 1, 1, 1}) ||
        !SetAttr(conv, "pads", std::vector<int64_t>{0, 0, 0, 0, 0, 0}) ||
        !SetAttr(conv, "data_format", AscendString("NCDHW")) ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) != ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) != ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), conv, 2) != ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), reshape, 0) != ge::GRAPH_SUCCESS ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1) != ge::GRAPH_SUCCESS ||
        conv.UpdateInputDesc(0, source.xDesc) != ge::GRAPH_SUCCESS || conv.UpdateInputDesc(1, source.filterDesc) != ge::GRAPH_SUCCESS ||
        conv.UpdateInputDesc(2, source.biasDesc) != ge::GRAPH_SUCCESS || conv.UpdateOutputDesc(0, source.convOutputDesc) != ge::GRAPH_SUCCESS ||
        reshape.UpdateInputDesc(0, source.biasDesc) != ge::GRAPH_SUCCESS || reshape.UpdateInputDesc(1, source.shapeDesc) != ge::GRAPH_SUCCESS ||
        reshape.UpdateOutputDesc(0, source.reshapeOutputDesc) != ge::GRAPH_SUCCESS) {
        return false;
    }
    const auto convOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, 0));
    const auto reshapeOutput = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(reshape, 0));
    auto built = builder.BuildAndReset({convOutput, reshapeOutput});
    if (built == nullptr) {
        return false;
    }
    const std::vector<Shape> inputShapes = {
        source.xDesc.GetShape(), source.filterDesc.GetShape(), source.biasDesc.GetShape(), source.shapeDesc.GetShape()
    };
    return ge::GeUtils::InferShape(*built, inputShapes) == ge::SUCCESS;
}
}  // namespace

int main()
{
    const auto dynamicShape = Desc({-1}, Format::FORMAT_ND, DataType::DT_INT64);
    const auto staticShape = Desc({5}, Format::FORMAT_ND, DataType::DT_INT64);
    const auto dynamicSource = BuildSource(dynamicShape, true);
    const auto noOutputSource = BuildSource(staticShape, false);
    const bool dynamicSingle = dynamicSource.graph != nullptr && BuildSingleReplacement(dynamicSource);
    const bool dynamicDouble = dynamicSource.graph != nullptr && BuildDoubleReplacement(dynamicSource);
    const bool noOutputSingle = noOutputSource.graph != nullptr && BuildSingleReplacement(noOutputSource);
    std::cout << "dynamicShapeSource=" << (dynamicSource.graph != nullptr ? "true" : "false")
              << ", dynamicShapeSingle=" << (dynamicSingle ? "true" : "false")
              << ", dynamicShapeDouble=" << (dynamicDouble ? "true" : "false")
              << ", missingReshapeOutputSource=" << (noOutputSource.graph != nullptr ? "true" : "false")
              << ", missingReshapeOutputSingle=" << (noOutputSingle ? "true" : "false") << std::endl;
    return (dynamicSingle && dynamicDouble && noOutputSingle) ? 0 : 3;
}
