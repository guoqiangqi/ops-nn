#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/graph.h"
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

constexpr char kMatmulHasBiasAttr[] = "matmul_has_bias";
constexpr int32_t kConvCaptureIndex = 0;
constexpr int32_t kTailCaptureIndex = 1;
constexpr int32_t kBiasInputIndex = 2;
constexpr int64_t kChannelCount = 4;

TensorDesc MakeDesc(const std::vector<int64_t> &dims, Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    return desc;
}

TensorDesc MakeXDesc()
{
    return MakeDesc({1, 4, 4, kChannelCount}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
}

TensorDesc MakeFilterDesc()
{
    return MakeDesc({1, 1, kChannelCount, kChannelCount}, Format::FORMAT_HWCN, DataType::DT_FLOAT);
}

TensorDesc MakeBiasDesc()
{
    return MakeDesc({kChannelCount}, Format::FORMAT_ND, DataType::DT_FLOAT);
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

GNode BuildStreamSwitch(Graph *graph, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType("StreamSwitch")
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
    return SetTypedAttr(node, "strides", std::vector<int64_t>{1, 1, 1, 1}) &&
        SetTypedAttr(node, "pads", std::vector<int64_t>{0, 0, 0, 0}) &&
        SetTypedAttr(node, "dilations", std::vector<int64_t>{1, 1, 1, 1}) &&
        SetTypedAttr(node, "groups", int64_t(1)) &&
        SetTypedAttr(node, "data_format", AscendString("NHWC")) &&
        SetTypedAttr(node, "offset_x", int64_t(0)) &&
        (!hasBias || SetTypedAttr(node, kMatmulHasBiasAttr, true));
}

bool CopyConvAttrs(const GNode &source, GNode &target)
{
    const std::vector<AscendString> names = {
        AscendString("strides"), AscendString("pads"), AscendString("dilations"),
        AscendString("groups"), AscendString("data_format"), AscendString("offset_x")
    };
    for (const auto &name : names) {
        AttrValue value;
        if ((source.GetAttr(name, value) != ge::GRAPH_SUCCESS) ||
            (target.SetAttr(name, value) != ge::GRAPH_SUCCESS)) {
            return false;
        }
    }
    return SetTypedAttr(target, kMatmulHasBiasAttr, true);
}

bool NodeNameEquals(const GNodePtr &node, const char *expected)
{
    if (node == nullptr) {
        return false;
    }
    AscendString name;
    return (node->GetName(name) == ge::GRAPH_SUCCESS) && (name == expected);
}

bool HasControlNodeNamed(const std::vector<GNodePtr> &nodes, const char *expected)
{
    return std::any_of(nodes.begin(), nodes.end(), [expected](const GNodePtr &node) {
        return NodeNameEquals(node, expected);
    });
}

bool NodeTypeEquals(const GNodePtr &node, const char *expected)
{
    if (node == nullptr) {
        return false;
    }
    AscendString type;
    return (node->GetType(type) == ge::GRAPH_SUCCESS) && (type == expected);
}

void PrintControlNodes(const char *label, const std::vector<GNodePtr> &nodes)
{
    std::cout << "  " << label << "=";
    for (size_t index = 0; index < nodes.size(); ++index) {
        AscendString name;
        AscendString type;
        if (nodes[index] != nullptr) {
            nodes[index]->GetName(name);
            nodes[index]->GetType(type);
        }
        if (index != 0U) {
            std::cout << ",";
        }
        std::cout << name.GetString() << "(" << type.GetString() << ")";
    }
    std::cout << std::endl;
}

bool HasDataConsumerTypeAtInput(const GNode &node, const char *type, int32_t inputIndex)
{
    const auto consumers = node.GetOutDataNodesAndPortIndexs(0);
    return std::any_of(consumers.begin(), consumers.end(), [type, inputIndex](const auto &consumer) {
        AscendString actualType;
        return (consumer.first != nullptr) &&
            (consumer.first->GetType(actualType) == ge::GRAPH_SUCCESS) &&
            (actualType == type) && (consumer.second == inputIndex);
    });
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

class ControlEdgeMigrationPass : public PatternFusionPass {
public:
    int32_t GetMeetCount() const
    {
        return meetCount;
    }

    int32_t GetReplacementCount() const
    {
        return replacementCount;
    }

protected:
    std::vector<PatternUniqPtr> Patterns() override
    {
        EsGraphBuilder builder("f08ControlEdgePattern");
        auto inputs = builder.CreateInputs<3>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();

        GNode conv = BuildConv2D(graph, "patternConv");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[0].GetProducer(),
                                        inputs[0].GetProducerOutIndex(), conv, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[1].GetProducer(),
                                        inputs[1].GetProducerOutIndex(), conv, 1);

        GNode tail = BuildAdd(graph, "patternTail");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, tail, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[2].GetProducer(),
                                        inputs[2].GetProducerOutIndex(), tail, 1);

        EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
        GraphUniqPtr graphPattern = builder.BuildAndReset({output});
        auto pattern = std::make_unique<Pattern>(std::move(*graphPattern));
        pattern->CaptureTensor({conv, 0});
        pattern->CaptureTensor({tail, 0});
        std::vector<PatternUniqPtr> patterns;
        patterns.emplace_back(std::move(pattern));
        return patterns;
    }

    bool MeetRequirements(const std::unique_ptr<MatchResult> &matchResult) override
    {
        ++meetCount;
        NodeIo convOutput;
        NodeIo tailOutput;
        return (matchResult->GetCapturedTensor(kConvCaptureIndex, convOutput) == ge::SUCCESS) &&
            (matchResult->GetCapturedTensor(kTailCaptureIndex, tailOutput) == ge::SUCCESS);
    }

    GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &matchResult) override
    {
        ++replacementCount;
        NodeIo convOutput;
        if (matchResult->GetCapturedTensor(kConvCaptureIndex, convOutput) != ge::SUCCESS) {
            return nullptr;
        }

        std::vector<SubgraphInput> subgraphInputs;
        if (matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        int32_t xBoundaryIndex = -1;
        int32_t filterBoundaryIndex = -1;
        int32_t biasBoundaryIndex = -1;
        for (size_t boundaryIndex = 0; boundaryIndex < subgraphInputs.size(); ++boundaryIndex) {
            const auto matchedInputs = subgraphInputs[boundaryIndex].GetAllInputs();
            for (const auto &matchedInput : matchedInputs) {
                AscendString targetType;
                if (matchedInput.node.GetType(targetType) != ge::GRAPH_SUCCESS) {
                    return nullptr;
                }
                if ((targetType == "Conv2D") && (matchedInput.index == 0)) {
                    xBoundaryIndex = static_cast<int32_t>(boundaryIndex);
                } else if ((targetType == "Conv2D") && (matchedInput.index == 1)) {
                    filterBoundaryIndex = static_cast<int32_t>(boundaryIndex);
                } else if ((targetType == "Add") && (matchedInput.index == 1)) {
                    biasBoundaryIndex = static_cast<int32_t>(boundaryIndex);
                }
            }
        }
        if ((xBoundaryIndex < 0) || (filterBoundaryIndex < 0) || (biasBoundaryIndex < 0)) {
            return nullptr;
        }

        TensorDesc xDesc;
        TensorDesc filterDesc;
        TensorDesc outputDesc;
        TensorDesc biasDesc;
        if ((convOutput.node.GetInputDesc(0, xDesc) != ge::GRAPH_SUCCESS) ||
            (convOutput.node.GetInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS) ||
            (convOutput.node.GetOutputDesc(0, outputDesc) != ge::GRAPH_SUCCESS) ||
            (subgraphInputs[biasBoundaryIndex].GetAllInputs()[0].node.GetInputDesc(
                subgraphInputs[biasBoundaryIndex].GetAllInputs()[0].index, biasDesc) != ge::GRAPH_SUCCESS)) {
            return nullptr;
        }

        EsGraphBuilder builder("f08ControlEdgeReplacement");
        auto inputs = builder.CreateInputs<3>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();
        GNode targetConv = BuildConv2D(graph, "replacementConv");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[xBoundaryIndex].GetProducer(),
                                        inputs[xBoundaryIndex].GetProducerOutIndex(), targetConv, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[filterBoundaryIndex].GetProducer(),
                                        inputs[filterBoundaryIndex].GetProducerOutIndex(), targetConv, 1);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[biasBoundaryIndex].GetProducer(),
                                        inputs[biasBoundaryIndex].GetProducerOutIndex(), targetConv,
                                        kBiasInputIndex);
        if (!CopyConvAttrs(convOutput.node, targetConv) ||
            (targetConv.UpdateInputDesc(0, xDesc) != ge::GRAPH_SUCCESS) ||
            (targetConv.UpdateInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS) ||
            (targetConv.UpdateInputDesc(kBiasInputIndex, biasDesc) != ge::GRAPH_SUCCESS) ||
            (targetConv.UpdateOutputDesc(0, outputDesc) != ge::GRAPH_SUCCESS)) {
            return nullptr;
        }

        EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(targetConv, 0));
        return builder.BuildAndReset({output});
    }

private:
    int32_t meetCount = 0;
    int32_t replacementCount = 0;
};

struct SourceGraph {
    GraphPtr graph;
    bool hasControlEdge;
};

SourceGraph BuildSourceGraph(bool withControlEdge)
{
    EsGraphBuilder builder(withControlEdge ? "f08ControlSource" : "f08BaselineSource");
    const TensorDesc xDesc = MakeXDesc();
    const TensorDesc filterDesc = MakeFilterDesc();
    const TensorDesc biasDesc = MakeBiasDesc();

    auto x = builder.CreateInput(0, "sourceX", xDesc.GetDataType(), xDesc.GetFormat(),
                                 xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "sourceFilter", filterDesc.GetDataType(), filterDesc.GetFormat(),
                                      filterDesc.GetShape().GetDims());
    auto bias = builder.CreateConst(std::vector<float>{0.25F, -0.5F, 0.75F, -1.0F},
                                    std::vector<int64_t>{kChannelCount});
    x.GetProducer()->UpdateOutputDesc(x.GetProducerOutIndex(), xDesc);
    filter.GetProducer()->UpdateOutputDesc(filter.GetProducerOutIndex(), filterDesc);
    bias.GetProducer()->UpdateOutputDesc(bias.GetProducerOutIndex(), biasDesc);

    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv2D(graph, "sourceConv");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1);
    SetConvAttrs(conv, false);
    conv.UpdateInputDesc(0, xDesc);
    conv.UpdateInputDesc(1, filterDesc);
    conv.UpdateOutputDesc(0, xDesc);

    GNode tail = BuildAdd(graph, "sourceTail");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, tail, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), tail, 1);
    tail.UpdateInputDesc(0, xDesc);
    tail.UpdateInputDesc(1, biasDesc);
    tail.UpdateOutputDesc(0, xDesc);

    if (withControlEdge) {
        GNode streamSwitch = BuildStreamSwitch(graph, "sourceStreamSwitch");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), streamSwitch, 0);
        streamSwitch.UpdateInputDesc(0, xDesc);
        streamSwitch.UpdateOutputDesc(0, xDesc);
        graph->AddControlEdge(streamSwitch, tail);
    }

    EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
    GraphUniqPtr uniqueGraph = builder.BuildAndReset({output});
    return {GraphPtr(std::move(uniqueGraph)), withControlEdge};
}

bool VerifySourceGraph(const SourceGraph &source)
{
    auto conv = source.graph->FindNodeByName(AscendString("sourceConv"));
    auto tail = source.graph->FindNodeByName(AscendString("sourceTail"));
    if ((conv == nullptr) || (tail == nullptr)) {
        return false;
    }
    if (!source.hasControlEdge) {
        return tail->GetInControlNodes().empty();
    }
    auto streamSwitch = source.graph->FindNodeByName(AscendString("sourceStreamSwitch"));
    return (streamSwitch != nullptr) &&
        HasControlNodeNamed(tail->GetInControlNodes(), "sourceStreamSwitch") &&
        HasControlNodeNamed(streamSwitch->GetOutControlNodes(), "sourceTail");
}

struct RunResult {
    bool apparatusValid;
    ge::Status runStatus;
    int32_t meetCount;
    int32_t replacementCount;
    bool tailRemoved;
    bool targetFound;
    bool dataPathCorrect;
    bool controlEdgePreserved;
    bool sourceGraphUnchanged;
    size_t targetControlInputCount;
    size_t controlSourceOutputCount;
};

RunResult RunProbe(bool withControlEdge)
{
    SourceGraph source = BuildSourceGraph(withControlEdge);
    RunResult result{};
    result.apparatusValid = VerifySourceGraph(source);
    result.runStatus = ge::GRAPH_FAILED;
    if (!result.apparatusValid) {
        return result;
    }

    ge::CustomPassContext context;
    context.SetPassName(withControlEdge ? "F08ControlEdgeProbePass" : "F08BaselineProbePass");
    ControlEdgeMigrationPass pass;
    result.runStatus = pass.Run(source.graph, context);
    result.meetCount = pass.GetMeetCount();
    result.replacementCount = pass.GetReplacementCount();

    auto oldTail = source.graph->FindNodeByName(AscendString("sourceTail"));
    result.tailRemoved = oldTail == nullptr;
    bool foundExactlyOne = false;
    GNode targetConv = FindSingleNodeByType(*source.graph, "Conv2D", foundExactlyOne);
    result.targetFound = foundExactlyOne;
    if (result.targetFound) {
        const auto biasSource = targetConv.GetInDataNodesAndPortIndexs(kBiasInputIndex).first;
        result.dataPathCorrect = (biasSource != nullptr) &&
            HasDataConsumerTypeAtInput(targetConv, "NetOutput", 0);
        result.targetControlInputCount = targetConv.GetInControlNodes().size();
        PrintControlNodes(withControlEdge ? "control.targetInControl" : "baseline.targetInControl",
                          targetConv.GetInControlNodes());
        result.controlEdgePreserved =
            HasControlNodeNamed(targetConv.GetInControlNodes(), "sourceStreamSwitch");
    }

    auto streamSwitch = source.graph->FindNodeByName(AscendString("sourceStreamSwitch"));
    if (streamSwitch != nullptr) {
        AscendString targetName;
        if (result.targetFound) {
            targetConv.GetName(targetName);
        }
        result.controlSourceOutputCount = streamSwitch->GetOutControlNodes().size();
        PrintControlNodes("control.streamSwitchOutControl", streamSwitch->GetOutControlNodes());
        const bool directControlEdge = result.controlEdgePreserved &&
            HasControlNodeNamed(streamSwitch->GetOutControlNodes(), targetName.GetString());
        bool noOpBridge = false;
        const auto targetControlInputs = targetConv.GetInControlNodes();
        if ((targetControlInputs.size() == 1U) && NodeTypeEquals(targetControlInputs[0], "NoOp")) {
            AscendString bridgeName;
            targetControlInputs[0]->GetName(bridgeName);
            PrintControlNodes("control.bridgeInControl", targetControlInputs[0]->GetInControlNodes());
            PrintControlNodes("control.bridgeOutControl", targetControlInputs[0]->GetOutControlNodes());
            noOpBridge = HasControlNodeNamed(targetControlInputs[0]->GetInControlNodes(),
                                             "sourceStreamSwitch") &&
                HasControlNodeNamed(targetControlInputs[0]->GetOutControlNodes(), targetName.GetString()) &&
                HasControlNodeNamed(streamSwitch->GetOutControlNodes(), bridgeName.GetString());
        }
        result.controlEdgePreserved = directControlEdge || noOpBridge;
    }
    result.sourceGraphUnchanged = (result.runStatus == ge::GRAPH_NOT_CHANGED) &&
        (oldTail != nullptr) && (!withControlEdge || VerifySourceGraph(source));
    return result;
}

void PrintResult(const char *label, const RunResult &result)
{
    std::cout << label
              << ": apparatus=" << (result.apparatusValid ? "valid" : "invalid")
              << ", runStatus=" << result.runStatus
              << ", meet=" << result.meetCount
              << ", replacement=" << result.replacementCount
              << ", tail=" << (result.tailRemoved ? "removed" : "present")
              << ", target=" << (result.targetFound ? "found" : "missing")
              << ", dataPath=" << (result.dataPathCorrect ? "correct" : "notVerified")
              << ", controlEdge=" << (result.controlEdgePreserved ? "preserved" : "notPreserved")
              << ", targetControlInputs=" << result.targetControlInputCount
              << ", controlSourceOutputs=" << result.controlSourceOutputCount
              << ", originalGraph=" << (result.sourceGraphUnchanged ? "unchanged" : "changedOrUnknown")
              << std::endl;
}
}  // namespace

int main()
{
    const RunResult baseline = RunProbe(false);
    const RunResult control = RunProbe(true);
    PrintResult("baseline", baseline);
    PrintResult("control", control);

    const bool baselinePassed = baseline.apparatusValid &&
        (baseline.runStatus == ge::SUCCESS) && (baseline.meetCount == 1) &&
        (baseline.replacementCount == 1) && baseline.tailRemoved &&
        baseline.targetFound && baseline.dataPathCorrect;
    const bool frameworkPathAvailable = baselinePassed && control.apparatusValid &&
        (control.runStatus == ge::SUCCESS) && (control.meetCount == 1) &&
        (control.replacementCount == 1) && control.tailRemoved &&
        control.targetFound && control.dataPathCorrect && control.controlEdgePreserved;
    const bool safeRejectionObserved = baselinePassed && control.apparatusValid &&
        control.sourceGraphUnchanged;

    std::cout << "baselinePassed=" << (baselinePassed ? "true" : "false") << std::endl;
    std::cout << "safeRejectionObserved=" << (safeRejectionObserved ? "true" : "false") << std::endl;
    std::cout << "frameworkPathAvailable=" << (frameworkPathAvailable ? "true" : "false") << std::endl;
    if (!baselinePassed || !control.apparatusValid) {
        return 3;
    }
    return frameworkPathAvailable ? 0 : 2;
}
