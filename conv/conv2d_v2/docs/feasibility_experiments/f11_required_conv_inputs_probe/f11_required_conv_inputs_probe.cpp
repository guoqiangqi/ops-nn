#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/ge_utils.h"
#include "fusion/pass/pattern_fusion_pass.h"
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
using ge::fusion::GraphUniqPtr;
using ge::fusion::MatchResult;
using ge::fusion::Pattern;
using ge::fusion::PatternFusionPass;
using ge::fusion::PatternUniqPtr;

TensorDesc Desc(const std::vector<int64_t> &dims, Format format, DataType dtype)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(dims));
    desc.SetOriginFormat(format);
    return desc;
}

GNode BuildConv2D(Graph *graph, const char *name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Conv2D")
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

GNode BuildAdd(Graph *graph, const char *name)
{
    return CompliantNodeBuilder(graph)
        .OpType("Add")
        .Name(name)
        .IrDefInputs({
            {"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

bool SetConvAttrs(GNode &node)
{
    auto strides = std::vector<int64_t>{1, 1, 1, 1};
    auto pads = std::vector<int64_t>{0, 0, 0, 0};
    auto format = AscendString("NHWC");
    return node.SetAttr(AscendString("strides"), strides) == ge::GRAPH_SUCCESS &&
        node.SetAttr(AscendString("pads"), pads) == ge::GRAPH_SUCCESS &&
        node.SetAttr(AscendString("data_format"), format) == ge::GRAPH_SUCCESS;
}

struct Source {
    GraphPtr graph;
    bool sourceBuilt {false};
    int32_t missingInput {-1};
};

Source BuildSource(int32_t missingInput)
{
    EsGraphBuilder builder("f11_required_conv_inputs_source");
    const auto xDesc = Desc({1, 8, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto filterDesc = Desc({8, 1, 1, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto biasDesc = Desc({8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", filterDesc.GetDataType(), filterDesc.GetFormat(), filterDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(), biasDesc.GetShape().GetDims());
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv2D(graph, "conv");
    GNode add = BuildAdd(graph, "add");
    bool ok = SetConvAttrs(conv) &&
        (missingInput == 0 || ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0) == ge::GRAPH_SUCCESS) &&
        (missingInput == 1 || ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1) == ge::GRAPH_SUCCESS) &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, add, 0) == ge::GRAPH_SUCCESS &&
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), add, 1) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(0, xDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateInputDesc(1, filterDesc) == ge::GRAPH_SUCCESS &&
        conv.UpdateOutputDesc(0, xDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateInputDesc(0, xDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateInputDesc(1, biasDesc) == ge::GRAPH_SUCCESS &&
        add.UpdateOutputDesc(0, xDesc) == ge::GRAPH_SUCCESS;
    if (!ok) {
        return {{}, false, missingInput};
    }
    auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
    auto built = builder.BuildAndReset({output});
    const bool builtOk = built != nullptr;
    return {GraphPtr(std::move(built)), builtOk, missingInput};
}

class RequiredConvInputPatternPass : public PatternFusionPass {
public:
    int32_t meetCount {0};
    int32_t replacementCount {0};

protected:
    std::vector<PatternUniqPtr> Patterns() override
    {
        EsGraphBuilder builder("f11_required_conv_inputs_pattern");
        auto inputs = builder.CreateInputs<3>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();
        GNode conv = BuildConv2D(graph, "pattern_conv");
        GNode add = BuildAdd(graph, "pattern_add");
        if (ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[0].GetProducer(), inputs[0].GetProducerOutIndex(), conv, 0) != ge::GRAPH_SUCCESS ||
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[1].GetProducer(), inputs[1].GetProducerOutIndex(), conv, 1) != ge::GRAPH_SUCCESS ||
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, add, 0) != ge::GRAPH_SUCCESS ||
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[2].GetProducer(), inputs[2].GetProducerOutIndex(), add, 1) != ge::GRAPH_SUCCESS) {
            return {};
        }
        auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(add, 0));
        auto patternGraph = builder.BuildAndReset({output});
        if (patternGraph == nullptr) {
            return {};
        }
        auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
        pattern->CaptureTensor({conv, 0});
        pattern->CaptureTensor({add, 0});
        std::vector<PatternUniqPtr> patterns;
        patterns.emplace_back(std::move(pattern));
        return patterns;
    }

    bool MeetRequirements(const std::unique_ptr<MatchResult> &) override
    {
        ++meetCount;
        return true;
    }

    GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &) override
    {
        ++replacementCount;
        return nullptr;
    }
};

bool ProbePatternMatch(GraphPtr &graph, int32_t &meet, int32_t &replace, ge::Status &status)
{
    RequiredConvInputPatternPass pass;
    ge::CustomPassContext context;
    context.SetPassName("F11RequiredConvInputPatternPass");
    status = pass.Run(graph, context);
    meet = pass.meetCount;
    replace = pass.replacementCount;
    return meet == 0 && replace == 0 && status == ge::GRAPH_NOT_CHANGED;
}

struct TargetResult {
    bool graphBuilt {false};
    bool filterConnected {false};
    ge::Status inferStatus {ge::GRAPH_FAILED};
};

TargetResult BuildTargetWithoutInput(int32_t missingInput)
{
    EsGraphBuilder builder("f11_required_conv_inputs_target");
    const auto xDesc = Desc({1, 8, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
    const auto biasDesc = Desc({8}, Format::FORMAT_ND, DataType::DT_FLOAT);
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "filter", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto bias = builder.CreateInput(2, "bias", biasDesc.GetDataType(), biasDesc.GetFormat(), biasDesc.GetShape().GetDims());
    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode target = BuildConv2D(graph, "target_conv");
    if (SetConvAttrs(target) == false ||
        (missingInput != 0 && ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), target, 0) != ge::GRAPH_SUCCESS) ||
        (missingInput != 1 && ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), target, 1) != ge::GRAPH_SUCCESS) ||
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), target, 2) != ge::GRAPH_SUCCESS ||
        target.UpdateInputDesc(0, xDesc) != ge::GRAPH_SUCCESS ||
        target.UpdateInputDesc(2, biasDesc) != ge::GRAPH_SUCCESS ||
        target.UpdateOutputDesc(0, xDesc) != ge::GRAPH_SUCCESS) {
        return {};
    }
    auto output = EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
    auto built = builder.BuildAndReset({output});
    if (built == nullptr) {
        return {false, false, ge::GRAPH_FAILED};
    }
    GNode rebuilt;
    for (const auto &node : built->GetAllNodes()) {
        AscendString type;
        if (node.GetType(type) == ge::GRAPH_SUCCESS && type == "Conv2D") {
            rebuilt = node;
            break;
        }
    }
    const bool filterConnected = rebuilt.GetInDataNodesAndPortIndexs(1).first != nullptr;
    const bool xConnected = rebuilt.GetInDataNodesAndPortIndexs(0).first != nullptr;
    const auto inferStatus = ge::GeUtils::InferShape(*built, {xDesc.GetShape(), biasDesc.GetShape()});
    return {true, xConnected && filterConnected, inferStatus};
}
}  // namespace

int main()
{
    bool allPassed = true;
    for (const int32_t missingInput : {0, 1}) {
        auto source = BuildSource(missingInput);
        int32_t meet = 0;
        int32_t replacement = 0;
        ge::Status patternStatus = ge::GRAPH_FAILED;
        const bool patternRejected = source.graph != nullptr && ProbePatternMatch(source.graph, meet, replacement, patternStatus);
        const auto target = BuildTargetWithoutInput(missingInput);
        const bool targetCannotBeLegal = target.graphBuilt && !target.filterConnected && target.inferStatus != ge::SUCCESS;
        std::cout << "missingInput" << missingInput
                  << ": sourceBuilt=" << (source.graph != nullptr ? "true" : "false")
                  << ", patternRejectedBeforeMeet=" << (patternRejected ? "true" : "false")
                  << ", meetCount=" << meet << ", replacementCount=" << replacement
                  << ", patternStatus=" << patternStatus
                  << ", targetGraphBuilt=" << (target.graphBuilt ? "true" : "false")
                  << ", targetBothRequiredInputsConnected=" << (target.filterConnected ? "true" : "false")
                  << ", targetInferStatus=" << target.inferStatus
                  << std::endl;
        allPassed = allPassed && patternRejected && targetCannotBeLegal;
    }
    return allPassed ? 0 : 2;
}
