#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "register/register_custom_pass.h"

namespace {
using ge::AscendString;
using ge::AttrValue;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::GNodePtr;
using ge::Graph;
using ge::GraphPtr;
using ge::Shape;
using ge::Tensor;
using ge::TensorDesc;
using ge::es::CompliantNodeBuilder;
using ge::es::EsGraphBuilder;
using ge::es::EsTensorHolder;
using ge::fusion::GraphUniqPtr;
using ge::fusion::MatchResult;
using ge::fusion::NodeIo;
using ge::fusion::Pattern;
using ge::fusion::PatternFusionPass;
using ge::fusion::PatternUniqPtr;
using ge::fusion::SubgraphInput;
using ge::fusion::SubgraphOutput;

constexpr char kImplModeAttr[] = "_op_impl_mode_enum";
constexpr char kMatmulHasBiasAttr[] = "matmul_has_bias";
constexpr int32_t kConvCaptureIndex = 0;
constexpr int32_t kTailCaptureIndex = 1;
constexpr int32_t kReshapeCaptureIndex = 2;
constexpr int32_t kBiasInputIndex = 2;
constexpr int64_t kBiasChannel = 8;

const std::vector<float> kBiasValues = {
    0.25F, -0.5F, 0.75F, -1.0F, 1.25F, -1.5F, 1.75F, -2.0F
};

TensorDesc MakeDesc(const std::vector<int64_t> &dims, Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    return desc;
}

TensorDesc MakeXDesc()
{
    return MakeDesc({1, 6, 8, 8, 4}, Format::FORMAT_NDHWC, DataType::DT_FLOAT);
}

TensorDesc MakeFilterDesc()
{
    return MakeDesc({3, 3, 3, 4, kBiasChannel}, Format::FORMAT_DHWCN, DataType::DT_FLOAT);
}

TensorDesc MakeConvOutputDesc()
{
    return MakeDesc({1, 4, 6, 6, kBiasChannel}, Format::FORMAT_NDHWC, DataType::DT_FLOAT);
}

TensorDesc MakeBiasDesc()
{
    return MakeDesc({kBiasChannel}, Format::FORMAT_ND, DataType::DT_FLOAT);
}

TensorDesc MakeShapeDataDesc()
{
    return MakeDesc({5}, Format::FORMAT_ND, DataType::DT_INT64);
}

TensorDesc MakeReshapeOutputDesc()
{
    return MakeDesc({1, 1, 1, 1, kBiasChannel}, Format::FORMAT_NDHWC, DataType::DT_FLOAT);
}

bool DescMatches(const TensorDesc &actual, const TensorDesc &expected)
{
    return (actual.GetShape().GetDims() == expected.GetShape().GetDims()) &&
        (actual.GetOriginShape().GetDims() == expected.GetOriginShape().GetDims()) &&
        (actual.GetDataType() == expected.GetDataType()) &&
        (actual.GetFormat() == expected.GetFormat()) &&
        (actual.GetOriginFormat() == expected.GetOriginFormat());
}

bool ReadDescMatches(const GNode &node, bool isInput, int32_t index, const TensorDesc &expected)
{
    TensorDesc actual;
    const auto status = isInput ? node.GetInputDesc(index, actual) : node.GetOutputDesc(index, actual);
    return (status == ge::GRAPH_SUCCESS) && DescMatches(actual, expected);
}

GNode BuildConv3D(Graph *graph, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Conv3D")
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

GNode BuildBinaryNode(Graph *graph, const std::string &type, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType(type.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

GNode BuildReshape(Graph *graph, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Reshape")
        .Name(name.c_str())
        .IrDefInputs({
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"shape", CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

GNode BuildUnaryNode(Graph *graph, const std::string &type, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType(type.c_str())
        .Name(name.c_str())
        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

template <typename T>
bool SetTypedAttr(GNode &node, const char *name, T value)
{
    return node.SetAttr(AscendString(name), value) == ge::GRAPH_SUCCESS;
}

bool SetConvAttrs(GNode &node, bool hasBias)
{
    return SetTypedAttr(node, "strides", std::vector<int64_t>{1, 1, 1, 1, 1}) &&
        SetTypedAttr(node, "pads", std::vector<int64_t>{0, 0, 0, 0, 0, 0}) &&
        SetTypedAttr(node, "dilations", std::vector<int64_t>{1, 1, 1, 1, 1}) &&
        SetTypedAttr(node, "groups", int64_t(1)) &&
        SetTypedAttr(node, "data_format", AscendString("NDHWC")) &&
        SetTypedAttr(node, "offset_x", int64_t(0)) &&
        SetTypedAttr(node, kImplModeAttr, int64_t(64)) &&
        (!hasBias || SetTypedAttr(node, kMatmulHasBiasAttr, true));
}

bool CopyConvAttrs(const GNode &source, GNode &target)
{
    const std::vector<AscendString> attrNames = {
        AscendString("strides"), AscendString("pads"), AscendString("dilations"),
        AscendString("groups"), AscendString("data_format"), AscendString("offset_x"),
        AscendString(kImplModeAttr)
    };
    for (const auto &name : attrNames) {
        AttrValue value;
        if ((source.GetAttr(name, value) != ge::GRAPH_SUCCESS) ||
            (target.SetAttr(name, value) != ge::GRAPH_SUCCESS)) {
            return false;
        }
    }
    return SetTypedAttr(target, kMatmulHasBiasAttr, true);
}

bool TensorMatchesBias(const Tensor &tensor)
{
    if ((tensor.GetData() == nullptr) || (tensor.GetSize() != sizeof(float) * kBiasValues.size())) {
        return false;
    }
    return (std::memcmp(tensor.GetData(), kBiasValues.data(), tensor.GetSize()) == 0) &&
        DescMatches(tensor.GetTensorDesc(), MakeBiasDesc());
}

bool NodeNameEquals(const GNodePtr &node, const AscendString &expected)
{
    if (node == nullptr) {
        return false;
    }
    AscendString actual;
    return (node->GetName(actual) == ge::GRAPH_SUCCESS) && (actual == expected);
}

bool HasConsumerNamed(const GNode &node, int32_t outputIndex, const std::string &name)
{
    const auto consumers = node.GetOutDataNodesAndPortIndexs(outputIndex);
    return std::any_of(consumers.begin(), consumers.end(), [&name](const auto &consumer) {
        AscendString actual;
        return (consumer.first != nullptr) &&
            (consumer.first->GetName(actual) == ge::GRAPH_SUCCESS) &&
            (actual == name.c_str());
    });
}

bool HasConsumerTypeAtInput(const GNode &node, int32_t outputIndex,
                            const char *type, int32_t inputIndex)
{
    const auto consumers = node.GetOutDataNodesAndPortIndexs(outputIndex);
    return std::any_of(consumers.begin(), consumers.end(), [type, inputIndex](const auto &consumer) {
        AscendString actualType;
        return (consumer.first != nullptr) &&
            (consumer.first->GetType(actualType) == ge::GRAPH_SUCCESS) &&
            (actualType == type) && (consumer.second == inputIndex);
    });
}

void PrintConsumers(const GNode &node, int32_t outputIndex, const char *label)
{
    std::cout << "  " << label << "Consumers=";
    const auto consumers = node.GetOutDataNodesAndPortIndexs(outputIndex);
    for (size_t index = 0; index < consumers.size(); ++index) {
        AscendString name;
        AscendString type;
        if (consumers[index].first != nullptr) {
            consumers[index].first->GetName(name);
            consumers[index].first->GetType(type);
        }
        if (index != 0U) {
            std::cout << ",";
        }
        std::cout << name.GetString() << "(" << type.GetString()
                  << ").input" << consumers[index].second;
    }
    std::cout << std::endl;
}

GNode FindSingleNodeByType(const Graph &graph, const char *type, bool &foundExactlyOne)
{
    GNode result;
    int32_t count = 0;
    for (const auto &node : graph.GetAllNodes()) {
        AscendString nodeType;
        if ((node.GetType(nodeType) == ge::GRAPH_SUCCESS) && (nodeType == type)) {
            result = node;
            ++count;
        }
    }
    foundExactlyOne = count == 1;
    return result;
}

class RModeMultiConsumerPass : public PatternFusionPass {
public:
    explicit RModeMultiConsumerPass(bool exposeReshape) : exposeReshapeBoundary(exposeReshape) {}

    int32_t GetMeetCount() const
    {
        return meetCount;
    }

    int32_t GetReplacementCount() const
    {
        return replacementCount;
    }

    size_t GetBoundaryOutputCount() const
    {
        return boundaryOutputCount;
    }

protected:
    std::vector<PatternUniqPtr> Patterns() override
    {
        EsGraphBuilder builder(exposeReshapeBoundary ?
            "f06MultiOutputPattern" : "f06SingleOutputControlPattern");
        auto inputs = builder.CreateInputs<4>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();

        GNode conv = BuildConv3D(graph, "patternConv");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[0].GetProducer(),
                                        inputs[0].GetProducerOutIndex(), conv, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[1].GetProducer(),
                                        inputs[1].GetProducerOutIndex(), conv, 1);

        GNode reshape = BuildReshape(graph, "patternReshape");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[2].GetProducer(),
                                        inputs[2].GetProducerOutIndex(), reshape, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[3].GetProducer(),
                                        inputs[3].GetProducerOutIndex(), reshape, 1);

        GNode tail = BuildBinaryNode(graph, "Add", "patternTail");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, tail, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, tail, 1);

        EsTensorHolder tailOutput(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
        EsTensorHolder reshapeOutput(builder.GetCGraphBuilder()->GetTensorHolderFromNode(reshape, 0));
        std::vector<EsTensorHolder> outputs = {tailOutput};
        if (exposeReshapeBoundary) {
            outputs.emplace_back(reshapeOutput);
        }
        GraphUniqPtr patternGraph = builder.BuildAndReset(outputs);
        auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
        pattern->CaptureTensor({conv, 0});
        pattern->CaptureTensor({tail, 0});
        pattern->CaptureTensor({reshape, 0});
        std::vector<PatternUniqPtr> patterns;
        patterns.emplace_back(std::move(pattern));
        return patterns;
    }

    bool MeetRequirements(const std::unique_ptr<MatchResult> &matchResult) override
    {
        ++meetCount;
        NodeIo convOutput;
        NodeIo tailOutput;
        NodeIo reshapeOutput;
        if ((matchResult->GetCapturedTensor(kConvCaptureIndex, convOutput) != ge::SUCCESS) ||
            (matchResult->GetCapturedTensor(kTailCaptureIndex, tailOutput) != ge::SUCCESS) ||
            (matchResult->GetCapturedTensor(kReshapeCaptureIndex, reshapeOutput) != ge::SUCCESS)) {
            return false;
        }
        Tensor biasTensor;
        TensorDesc biasDesc;
        return (convOutput.node.GetInDataNodesAndPortIndexs(kBiasInputIndex).first == nullptr) &&
            (reshapeOutput.node.GetInputConstData(0, biasTensor) == ge::GRAPH_SUCCESS) &&
            TensorMatchesBias(biasTensor) &&
            (reshapeOutput.node.GetInputDesc(0, biasDesc) == ge::GRAPH_SUCCESS) &&
            DescMatches(biasDesc, MakeBiasDesc());
    }

    GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &matchResult) override
    {
        ++replacementCount;
        NodeIo convOutput;
        NodeIo reshapeOutput;
        if ((matchResult->GetCapturedTensor(kConvCaptureIndex, convOutput) != ge::SUCCESS) ||
            (matchResult->GetCapturedTensor(kReshapeCaptureIndex, reshapeOutput) != ge::SUCCESS)) {
            return nullptr;
        }

        std::vector<SubgraphOutput> subgraphOutputs;
        if (matchResult->ToSubgraphBoundary()->GetAllOutputs(subgraphOutputs) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        boundaryOutputCount = subgraphOutputs.size();
        const size_t expectedOutputCount = exposeReshapeBoundary ? 2U : 1U;
        if (boundaryOutputCount != expectedOutputCount) {
            return nullptr;
        }

        std::vector<SubgraphInput> subgraphInputs;
        if (matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        if (subgraphInputs.size() != 4U) {
            return nullptr;
        }
        int32_t xBoundaryIndex = -1;
        int32_t filterBoundaryIndex = -1;
        int32_t biasBoundaryIndex = -1;
        int32_t shapeBoundaryIndex = -1;
        for (size_t boundaryIndex = 0; boundaryIndex < subgraphInputs.size(); ++boundaryIndex) {
            const auto matchedInputs = subgraphInputs[boundaryIndex].GetAllInputs();
            if (matchedInputs.size() != 1U) {
                return nullptr;
            }
            AscendString targetType;
            if (matchedInputs[0].node.GetType(targetType) != ge::GRAPH_SUCCESS) {
                return nullptr;
            }
            std::cout << "  boundaryInput[" << boundaryIndex << "]="
                      << targetType.GetString() << ".input" << matchedInputs[0].index << std::endl;
            if ((targetType == "Conv3D") && (matchedInputs[0].index == 0)) {
                xBoundaryIndex = static_cast<int32_t>(boundaryIndex);
            } else if ((targetType == "Conv3D") && (matchedInputs[0].index == 1)) {
                filterBoundaryIndex = static_cast<int32_t>(boundaryIndex);
            } else if ((targetType == "Reshape") && (matchedInputs[0].index == 0)) {
                biasBoundaryIndex = static_cast<int32_t>(boundaryIndex);
            } else if ((targetType == "Reshape") && (matchedInputs[0].index == 1)) {
                shapeBoundaryIndex = static_cast<int32_t>(boundaryIndex);
            } else {
                return nullptr;
            }
        }
        if ((xBoundaryIndex < 0) || (filterBoundaryIndex < 0) ||
            (biasBoundaryIndex < 0) || (shapeBoundaryIndex < 0)) {
            return nullptr;
        }

        TensorDesc xDesc;
        TensorDesc filterDesc;
        TensorDesc convOutputDesc;
        TensorDesc biasDesc;
        TensorDesc shapeDesc;
        TensorDesc reshapeOutputDesc;
        if ((convOutput.node.GetInputDesc(0, xDesc) != ge::GRAPH_SUCCESS) ||
            (convOutput.node.GetInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS) ||
            (convOutput.node.GetOutputDesc(0, convOutputDesc) != ge::GRAPH_SUCCESS) ||
            (reshapeOutput.node.GetInputDesc(0, biasDesc) != ge::GRAPH_SUCCESS) ||
            (reshapeOutput.node.GetInputDesc(1, shapeDesc) != ge::GRAPH_SUCCESS) ||
            (reshapeOutput.node.GetOutputDesc(0, reshapeOutputDesc) != ge::GRAPH_SUCCESS)) {
            return nullptr;
        }

        EsGraphBuilder builder("f06MultiConsumerReplacement");
        auto inputs = builder.CreateInputs<4>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();

        GNode targetConv = BuildConv3D(graph, "replacementConv");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[xBoundaryIndex].GetProducer(),
                                        inputs[xBoundaryIndex].GetProducerOutIndex(), targetConv, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[filterBoundaryIndex].GetProducer(),
                                        inputs[filterBoundaryIndex].GetProducerOutIndex(), targetConv, 1);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[biasBoundaryIndex].GetProducer(),
                                        inputs[biasBoundaryIndex].GetProducerOutIndex(), targetConv, kBiasInputIndex);

        GNode targetReshape = BuildReshape(graph, "replacementReshape");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[biasBoundaryIndex].GetProducer(),
                                        inputs[biasBoundaryIndex].GetProducerOutIndex(), targetReshape, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[shapeBoundaryIndex].GetProducer(),
                                        inputs[shapeBoundaryIndex].GetProducerOutIndex(), targetReshape, 1);

        if (!CopyConvAttrs(convOutput.node, targetConv) ||
            (targetConv.UpdateInputDesc(0, xDesc) != ge::GRAPH_SUCCESS) ||
            (targetConv.UpdateInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS) ||
            (targetConv.UpdateInputDesc(kBiasInputIndex, biasDesc) != ge::GRAPH_SUCCESS) ||
            (targetConv.UpdateOutputDesc(0, convOutputDesc) != ge::GRAPH_SUCCESS) ||
            (targetReshape.UpdateInputDesc(0, biasDesc) != ge::GRAPH_SUCCESS) ||
            (targetReshape.UpdateInputDesc(1, shapeDesc) != ge::GRAPH_SUCCESS) ||
            (targetReshape.UpdateOutputDesc(0, reshapeOutputDesc) != ge::GRAPH_SUCCESS)) {
            return nullptr;
        }

        EsTensorHolder convResult(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetConv, 0));
        EsTensorHolder reshapeResult(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetReshape, 0));
        std::vector<EsTensorHolder> outputs = {convResult};
        if (exposeReshapeBoundary) {
            outputs.emplace_back(reshapeResult);
        }
        return builder.BuildAndReset(outputs);
    }

private:
    bool exposeReshapeBoundary;
    int32_t meetCount = 0;
    int32_t replacementCount = 0;
    size_t boundaryOutputCount = 0U;
};

struct SourceGraph {
    GraphPtr graph;
    AscendString biasName;
    AscendString shapeName;
};

SourceGraph BuildSourceGraph()
{
    EsGraphBuilder builder("f06RModeMultiConsumerSource");
    const TensorDesc xDesc = MakeXDesc();
    const TensorDesc filterDesc = MakeFilterDesc();
    const TensorDesc biasDesc = MakeBiasDesc();
    const TensorDesc shapeDesc = MakeShapeDataDesc();
    const TensorDesc convOutputDesc = MakeConvOutputDesc();
    const TensorDesc reshapeOutputDesc = MakeReshapeOutputDesc();

    auto x = builder.CreateInput(0, "sourceX", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "sourceFilter", filterDesc.GetDataType(), filterDesc.GetFormat(),
                                      filterDesc.GetShape().GetDims());
    auto shape = builder.CreateInput(2, "sourceShapeData", shapeDesc.GetDataType(), shapeDesc.GetFormat(),
                                     shapeDesc.GetShape().GetDims());
    auto bias = builder.CreateConst(kBiasValues, std::vector<int64_t>{kBiasChannel});
    x.GetProducer()->UpdateOutputDesc(x.GetProducerOutIndex(), xDesc);
    filter.GetProducer()->UpdateOutputDesc(filter.GetProducerOutIndex(), filterDesc);
    shape.GetProducer()->UpdateOutputDesc(shape.GetProducerOutIndex(), shapeDesc);
    bias.GetProducer()->UpdateOutputDesc(bias.GetProducerOutIndex(), biasDesc);

    AscendString biasName;
    AscendString shapeName;
    bias.GetProducer()->GetName(biasName);
    shape.GetProducer()->GetName(shapeName);

    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv3D(graph, "sourceConv");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1);
    SetConvAttrs(conv, false);
    conv.UpdateInputDesc(0, xDesc);
    conv.UpdateInputDesc(1, filterDesc);
    conv.UpdateOutputDesc(0, convOutputDesc);

    GNode reshape = BuildReshape(graph, "sourceReshape");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), reshape, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *shape.GetProducer(), shape.GetProducerOutIndex(), reshape, 1);
    reshape.UpdateInputDesc(0, biasDesc);
    reshape.UpdateInputDesc(1, shapeDesc);
    reshape.UpdateOutputDesc(0, reshapeOutputDesc);

    GNode tail = BuildBinaryNode(graph, "Add", "sourceTail");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, tail, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, tail, 1);
    tail.UpdateInputDesc(0, convOutputDesc);
    tail.UpdateInputDesc(1, reshapeOutputDesc);
    tail.UpdateOutputDesc(0, convOutputDesc);

    GNode sharedConsumer = BuildUnaryNode(graph, "Identity", "sharedReshapeConsumer");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, reshape, 0, sharedConsumer, 0);
    sharedConsumer.UpdateInputDesc(0, reshapeOutputDesc);
    sharedConsumer.UpdateOutputDesc(0, reshapeOutputDesc);

    EsTensorHolder fusedPathOutput(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
    EsTensorHolder sharedPathOutput(builder.GetCGraphBuilder()->GetTensorHolderFromNode(sharedConsumer, 0));
    GraphUniqPtr uniqueGraph = builder.BuildAndReset({fusedPathOutput, sharedPathOutput});
    return {GraphPtr(std::move(uniqueGraph)), biasName, shapeName};
}

bool VerifyBeforePass(const SourceGraph &source)
{
    auto conv = source.graph->FindNodeByName(AscendString("sourceConv"));
    auto reshape = source.graph->FindNodeByName(AscendString("sourceReshape"));
    auto tail = source.graph->FindNodeByName(AscendString("sourceTail"));
    auto sharedConsumer = source.graph->FindNodeByName(AscendString("sharedReshapeConsumer"));
    auto bias = source.graph->FindNodeByName(source.biasName);
    auto shape = source.graph->FindNodeByName(source.shapeName);
    if ((conv == nullptr) || (reshape == nullptr) || (tail == nullptr) ||
        (sharedConsumer == nullptr) || (bias == nullptr) || (shape == nullptr)) {
        return false;
    }
    Tensor biasTensor;
    const auto reshapeConsumers = reshape->GetOutDataNodesAndPortIndexs(0);
    return (conv->GetInDataNodesAndPortIndexs(kBiasInputIndex).first == nullptr) &&
        (reshapeConsumers.size() == 2U) &&
        HasConsumerNamed(*reshape, 0, "sourceTail") &&
        HasConsumerNamed(*reshape, 0, "sharedReshapeConsumer") &&
        ReadDescMatches(*reshape, true, 0, MakeBiasDesc()) &&
        ReadDescMatches(*reshape, true, 1, MakeShapeDataDesc()) &&
        ReadDescMatches(*reshape, false, 0, MakeReshapeOutputDesc()) &&
        ReadDescMatches(*sharedConsumer, true, 0, MakeReshapeOutputDesc()) &&
        ReadDescMatches(*sharedConsumer, false, 0, MakeReshapeOutputDesc()) &&
        (reshape->GetInputConstData(0, biasTensor) == ge::GRAPH_SUCCESS) &&
        TensorMatchesBias(biasTensor);
}

bool VerifySingleOutputControl(const SourceGraph &source, ge::Status runStatus,
                               const RModeMultiConsumerPass &pass)
{
    auto conv = source.graph->FindNodeByName(AscendString("sourceConv"));
    auto reshape = source.graph->FindNodeByName(AscendString("sourceReshape"));
    auto tail = source.graph->FindNodeByName(AscendString("sourceTail"));
    auto sharedConsumer = source.graph->FindNodeByName(AscendString("sharedReshapeConsumer"));
    const bool graphUnchanged = (conv != nullptr) && (reshape != nullptr) && (tail != nullptr) &&
        (sharedConsumer != nullptr) &&
        (reshape->GetOutDataNodesAndPortIndexs(0).size() == 2U) &&
        HasConsumerNamed(*reshape, 0, "sourceTail") &&
        HasConsumerNamed(*reshape, 0, "sharedReshapeConsumer");
    const bool rejectedBeforeMatch = (runStatus == ge::GRAPH_NOT_CHANGED) &&
        (pass.GetMeetCount() == 0) && (pass.GetReplacementCount() == 0);
    const bool passed = graphUnchanged && rejectedBeforeMatch;
    std::cout << "singleOutputControl: run="
              << (runStatus == ge::GRAPH_NOT_CHANGED ? "notChanged" : "unexpected")
              << "(" << runStatus << ")"
              << ", match=" << (rejectedBeforeMatch ? "rejectedAsNonSelfContained" : "unexpected")
              << ", graph=" << (graphUnchanged ? "unchanged" : "changed")
              << std::endl;
    return passed;
}

bool VerifyMultiOutputResult(const SourceGraph &source, ge::Status runStatus,
                             const RModeMultiConsumerPass &pass)
{
    bool convFound = false;
    bool reshapeFound = false;
    GNode conv = FindSingleNodeByType(*source.graph, "Conv3D", convFound);
    GNode reshape = FindSingleNodeByType(*source.graph, "Reshape", reshapeFound);
    auto oldTail = source.graph->FindNodeByName(AscendString("sourceTail"));
    auto sharedConsumer = source.graph->FindNodeByName(AscendString("sharedReshapeConsumer"));
    auto bias = source.graph->FindNodeByName(source.biasName);
    auto shape = source.graph->FindNodeByName(source.shapeName);
    if (!convFound || !reshapeFound || (sharedConsumer == nullptr) ||
        (bias == nullptr) || (shape == nullptr)) {
        return false;
    }

    Tensor convBiasTensor;
    Tensor reshapeBiasTensor;
    const auto convBiasSource = conv.GetInDataNodesAndPortIndexs(kBiasInputIndex);
    const auto reshapeBiasSource = reshape.GetInDataNodesAndPortIndexs(0);
    const auto reshapeShapeSource = reshape.GetInDataNodesAndPortIndexs(1);
    const auto sharedSource = sharedConsumer->GetInDataNodesAndPortIndexs(0);
    AscendString convName;
    AscendString reshapeName;
    const bool replacementNamesAvailable =
        (conv.GetName(convName) == ge::GRAPH_SUCCESS) &&
        (reshape.GetName(reshapeName) == ge::GRAPH_SUCCESS);
    const bool replacementApplied = (runStatus == ge::SUCCESS) &&
        (pass.GetMeetCount() == 1) && (pass.GetReplacementCount() == 1) &&
        (pass.GetBoundaryOutputCount() == 2U) &&
        (oldTail == nullptr) && replacementNamesAvailable;
    const bool convPathCorrect = NodeNameEquals(convBiasSource.first, source.biasName) &&
        ReadDescMatches(conv, true, kBiasInputIndex, MakeBiasDesc()) &&
        ReadDescMatches(conv, false, 0, MakeConvOutputDesc()) &&
        !HasConsumerNamed(conv, 0, "sharedReshapeConsumer") &&
        HasConsumerTypeAtInput(conv, 0, "NetOutput", 0);
    const bool reshapePathCorrect = NodeNameEquals(reshapeBiasSource.first, source.biasName) &&
        NodeNameEquals(reshapeShapeSource.first, source.shapeName) &&
        NodeNameEquals(sharedSource.first, reshapeName) &&
        HasConsumerNamed(reshape, 0, "sharedReshapeConsumer") &&
        ReadDescMatches(reshape, true, 0, MakeBiasDesc()) &&
        ReadDescMatches(reshape, true, 1, MakeShapeDataDesc()) &&
        ReadDescMatches(reshape, false, 0, MakeReshapeOutputDesc()) &&
        ReadDescMatches(*sharedConsumer, true, 0, MakeReshapeOutputDesc()) &&
        ReadDescMatches(*sharedConsumer, false, 0, MakeReshapeOutputDesc()) &&
        HasConsumerTypeAtInput(*sharedConsumer, 0, "NetOutput", 1);
    const bool valuesPreserved =
        (conv.GetInputConstData(kBiasInputIndex, convBiasTensor) == ge::GRAPH_SUCCESS) &&
        TensorMatchesBias(convBiasTensor) &&
        (reshape.GetInputConstData(0, reshapeBiasTensor) == ge::GRAPH_SUCCESS) &&
        TensorMatchesBias(reshapeBiasTensor);
    const bool sharedSourcesPreserved = (bias->GetOutDataNodesAndPortIndexs(0).size() == 2U) &&
        HasConsumerNamed(*bias, 0, convName.GetString()) &&
        HasConsumerNamed(*bias, 0, reshapeName.GetString()) &&
        (shape->GetOutDataNodesAndPortIndexs(0).size() == 1U) &&
        HasConsumerNamed(*shape, 0, reshapeName.GetString());

    PrintConsumers(conv, 0, "convOutput");
    PrintConsumers(*sharedConsumer, 0, "identityOutput");

    std::cout << "multiOutputPattern: run=" << (runStatus == ge::SUCCESS ? "success" : "failed")
              << ", boundaryOutputs=" << pass.GetBoundaryOutputCount()
              << ", tail=" << (oldTail == nullptr ? "removed" : "present")
              << ", convName=" << convName.GetString()
              << ", reshapeName=" << reshapeName.GetString()
              << ", convPath=" << (convPathCorrect ? "correct" : "wrong")
              << ", reshapePath=" << (reshapePathCorrect ? "preserved" : "changed")
              << ", values=" << (valuesPreserved ? "preserved" : "changed")
              << ", sources=" << (sharedSourcesPreserved ? "preserved" : "changed")
              << std::endl;

    return replacementApplied && convPathCorrect && reshapePathCorrect &&
        valuesPreserved && sharedSourcesPreserved;
}

bool RunSingleOutputControl()
{
    SourceGraph source = BuildSourceGraph();
    const bool apparatusValid = VerifyBeforePass(source);
    ge::CustomPassContext context;
    context.SetPassName("F06SingleOutputControlPass");
    RModeMultiConsumerPass pass(false);
    const ge::Status runStatus = apparatusValid ? pass.Run(source.graph, context) : ge::GRAPH_FAILED;
    return apparatusValid && VerifySingleOutputControl(source, runStatus, pass);
}

bool RunMultiOutputProbe()
{
    SourceGraph source = BuildSourceGraph();
    const bool apparatusValid = VerifyBeforePass(source);
    ge::CustomPassContext context;
    context.SetPassName("F06MultiOutputProbePass");
    RModeMultiConsumerPass pass(true);
    const ge::Status runStatus = apparatusValid ? pass.Run(source.graph, context) : ge::GRAPH_FAILED;
    return apparatusValid && VerifyMultiOutputResult(source, runStatus, pass);
}
}  // namespace

int main()
{
    const bool singleOutputControlPassed = RunSingleOutputControl();
    const bool multiOutputProbePassed = RunMultiOutputProbe();
    const bool frameworkPathAvailable = singleOutputControlPassed && multiOutputProbePassed;
    std::cout << "singleOutputControlPassed="
              << (singleOutputControlPassed ? "true" : "false") << std::endl;
    std::cout << "multiOutputProbePassed="
              << (multiOutputProbePassed ? "true" : "false") << std::endl;
    std::cout << "frameworkPathAvailable=" << (frameworkPathAvailable ? "true" : "false") << std::endl;
    return frameworkPathAvailable ? 0 : 2;
}
