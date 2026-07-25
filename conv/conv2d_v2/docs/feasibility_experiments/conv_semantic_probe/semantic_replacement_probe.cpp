#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "ge/ge_utils.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/graph.h"
#include "register/register_custom_pass.h"

namespace {
using ge::AscendString;
using ge::AttrValue;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Graph;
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

constexpr char kImplModeAttr[] = "_op_impl_mode_enum";
constexpr char kMatmulHasBiasAttr[] = "matmul_has_bias";
constexpr char kPaddingAttr[] = "padding";
constexpr char kAutoPadAttr[] = "auto_pad";

enum class RestoreMode {
    kBeforeBuildNoInfer,
    kAfterBuildNoInfer,
    kInferNoRestore,
    kInferThenRestore
};

struct ScenarioConfig {
    std::string opType;
    std::array<TensorDesc, 4> inputDescs;
    TensorDesc outputDesc;
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = 1;
    bool hasGroups = true;
    AscendString dataFormat;
    int64_t offsetX = 0;
};

TensorDesc MakeDesc(const std::vector<int64_t> &dims, Format format, DataType dtype,
                    const std::vector<int64_t> &originDims, Format originFormat)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(originDims));
    desc.SetOriginFormat(originFormat);
    return desc;
}

ScenarioConfig MakeScenario(const std::string &opType)
{
    ScenarioConfig config;
    config.opType = opType;
    config.offsetX = 7;
    config.inputDescs[2] = MakeDesc({8}, Format::FORMAT_ND, DataType::DT_FLOAT16,
                                    {8}, Format::FORMAT_ND);
    config.inputDescs[3] = MakeDesc({1}, Format::FORMAT_ND, DataType::DT_INT8,
                                    {1}, Format::FORMAT_ND);

    if (opType == "Conv3D") {
        config.inputDescs[0] = MakeDesc({1, 6, 8, 8, 4}, Format::FORMAT_NDHWC, DataType::DT_FLOAT16,
                                        {1, 6, 8, 8, 4}, Format::FORMAT_NDHWC);
        config.inputDescs[1] = MakeDesc({3, 3, 3, 2, 8}, Format::FORMAT_DHWCN, DataType::DT_FLOAT16,
                                        {3, 3, 3, 2, 8}, Format::FORMAT_DHWCN);
        config.outputDesc = MakeDesc({1, 4, 6, 6, 8}, Format::FORMAT_NDHWC, DataType::DT_FLOAT16,
                                     {1, 4, 6, 6, 8}, Format::FORMAT_NDHWC);
        config.strides = {1, 1, 1, 1, 1};
        config.pads = {0, 0, 0, 0, 0, 0};
        config.dilations = {1, 1, 1, 1, 1};
        config.groups = 2;
        config.dataFormat = "NDHWC";
        return config;
    }

    config.inputDescs[0] = MakeDesc({1, 8, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT16,
                                    {1, 8, 8, 4}, Format::FORMAT_NHWC);
    config.strides = {1, 1, 1, 1};
    config.pads = {0, 0, 0, 0};
    config.dilations = {1, 1, 1, 1};
    config.dataFormat = "NHWC";
    if (opType == "DepthwiseConv2D") {
        config.inputDescs[1] = MakeDesc({3, 3, 4, 1}, Format::FORMAT_HWCN, DataType::DT_FLOAT16,
                                        {3, 3, 4, 1}, Format::FORMAT_HWCN);
        config.inputDescs[2] = MakeDesc({4}, Format::FORMAT_ND, DataType::DT_FLOAT16,
                                        {4}, Format::FORMAT_ND);
        config.outputDesc = MakeDesc({1, 6, 6, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT16,
                                     {1, 6, 6, 4}, Format::FORMAT_NHWC);
        config.hasGroups = false;
    } else {
        config.inputDescs[1] = MakeDesc({3, 3, 2, 8}, Format::FORMAT_HWCN, DataType::DT_FLOAT16,
                                        {3, 3, 2, 8}, Format::FORMAT_HWCN);
        config.outputDesc = MakeDesc({1, 6, 6, 8}, Format::FORMAT_NHWC, DataType::DT_FLOAT16,
                                     {1, 6, 6, 8}, Format::FORMAT_NHWC);
        config.groups = 2;
    }
    return config;
}

std::vector<CompliantNodeBuilder::IrAttrDef> MakeIrAttrs(bool hasGroups)
{
    std::vector<CompliantNodeBuilder::IrAttrDef> attrs = {
        {"strides", CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"pads", CompliantNodeBuilder::kEsAttrRequired, "ListInt", AttrValue()},
        {"dilations", CompliantNodeBuilder::kEsAttrOptional, "ListInt", AttrValue()}
    };
    if (hasGroups) {
        attrs.push_back({"groups", CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()});
    }
    attrs.push_back({"data_format", CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()});
    attrs.push_back({"offset_x", CompliantNodeBuilder::kEsAttrOptional, "Int", AttrValue()});
    return attrs;
}

GNode BuildConvSchema(Graph *graph, const ScenarioConfig &config, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType(config.opType.c_str())
        .Name(name.c_str())
        .IrDefInputs({
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
            {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs(MakeIrAttrs(config.hasGroups))
        .Build();
}

template <typename T>
bool SetTypedAttr(GNode &node, const char *name, T value)
{
    return node.SetAttr(AscendString(name), value) == ge::GRAPH_SUCCESS;
}

bool SetSourceAttrs(GNode &source, const ScenarioConfig &config)
{
    bool success = SetTypedAttr(source, "strides", config.strides) &&
        SetTypedAttr(source, "pads", config.pads) &&
        SetTypedAttr(source, "dilations", config.dilations) &&
        SetTypedAttr(source, "data_format", config.dataFormat) &&
        SetTypedAttr(source, "offset_x", config.offsetX) &&
        SetTypedAttr(source, kImplModeAttr, int64_t(64)) &&
        SetTypedAttr(source, kPaddingAttr, AscendString("EXPLICIT")) &&
        SetTypedAttr(source, kAutoPadAttr, AscendString("NOTSET"));
    if (config.hasGroups) {
        success = success && SetTypedAttr(source, "groups", config.groups);
    }
    return success;
}

std::vector<AscendString> SemanticAttrNames(const ScenarioConfig &config)
{
    std::vector<AscendString> names = {
        AscendString("strides"), AscendString("pads"), AscendString("dilations"),
        AscendString("data_format"), AscendString("offset_x"), AscendString(kImplModeAttr),
        AscendString(kPaddingAttr), AscendString(kAutoPadAttr)
    };
    if (config.hasGroups) {
        names.emplace_back("groups");
    }
    return names;
}

bool CopySemanticAttrs(const GNode &source, GNode &target, const ScenarioConfig &config)
{
    for (const auto &name : SemanticAttrNames(config)) {
        AttrValue value;
        if ((source.GetAttr(name, value) != ge::GRAPH_SUCCESS) ||
            (target.SetAttr(name, value) != ge::GRAPH_SUCCESS)) {
            return false;
        }
    }
    return SetTypedAttr(target, kMatmulHasBiasAttr, true);
}

bool DescMatches(const TensorDesc &actual, const TensorDesc &expected)
{
    return (actual.GetShape().GetDims() == expected.GetShape().GetDims()) &&
        (actual.GetOriginShape().GetDims() == expected.GetOriginShape().GetDims()) &&
        (actual.GetDataType() == expected.GetDataType()) &&
        (actual.GetFormat() == expected.GetFormat()) &&
        (actual.GetOriginFormat() == expected.GetOriginFormat());
}

void PrintDims(const std::vector<int64_t> &dims)
{
    std::cout << "[";
    for (size_t index = 0; index < dims.size(); ++index) {
        if (index != 0U) {
            std::cout << ",";
        }
        std::cout << dims[index];
    }
    std::cout << "]";
}

void PrintDescMismatch(const std::string &label, const TensorDesc &actual, const TensorDesc &expected)
{
    if (DescMatches(actual, expected)) {
        return;
    }
    std::cout << "  " << label << " actualShape=";
    PrintDims(actual.GetShape().GetDims());
    std::cout << " expectedShape=";
    PrintDims(expected.GetShape().GetDims());
    std::cout << " actualOriginShape=";
    PrintDims(actual.GetOriginShape().GetDims());
    std::cout << " expectedOriginShape=";
    PrintDims(expected.GetOriginShape().GetDims());
    std::cout << " actualDtype=" << static_cast<int32_t>(actual.GetDataType())
              << " expectedDtype=" << static_cast<int32_t>(expected.GetDataType())
              << " actualFormat=" << static_cast<int32_t>(actual.GetFormat())
              << " expectedFormat=" << static_cast<int32_t>(expected.GetFormat())
              << " actualOriginFormat=" << static_cast<int32_t>(actual.GetOriginFormat())
              << " expectedOriginFormat=" << static_cast<int32_t>(expected.GetOriginFormat())
              << std::endl;
}

bool RestoreDescs(GNode &node, const ScenarioConfig &config)
{
    for (int32_t index = 0; index < 4; ++index) {
        if (node.UpdateInputDesc(index, config.inputDescs[index]) != ge::GRAPH_SUCCESS) {
            return false;
        }
    }
    return node.UpdateOutputDesc(0, config.outputDesc) == ge::GRAPH_SUCCESS;
}

bool VerifyDescs(const GNode &node, const ScenarioConfig &config)
{
    bool success = true;
    for (int32_t index = 0; index < 4; ++index) {
        TensorDesc actual;
        const bool matches = (node.GetInputDesc(index, actual) == ge::GRAPH_SUCCESS) &&
            DescMatches(actual, config.inputDescs[index]);
        if (!matches) {
            PrintDescMismatch("input" + std::to_string(index), actual, config.inputDescs[index]);
        }
        success = success && matches;
    }
    TensorDesc actualOutput;
    const bool outputMatches = (node.GetOutputDesc(0, actualOutput) == ge::GRAPH_SUCCESS) &&
        DescMatches(actualOutput, config.outputDesc);
    if (!outputMatches) {
        PrintDescMismatch("output0", actualOutput, config.outputDesc);
    }
    return success && outputMatches;
}

bool VerifyAttrs(const GNode &node, const ScenarioConfig &config)
{
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    AscendString dataFormat;
    AscendString padding;
    AscendString autoPad;
    int64_t offsetX = 0;
    int64_t implMode = 0;
    int64_t groups = 0;
    bool hasBias = false;
    const bool commonAttrsMatch =
        (node.GetAttr(AscendString("strides"), strides) == ge::GRAPH_SUCCESS) &&
        (strides == config.strides) &&
        (node.GetAttr(AscendString("pads"), pads) == ge::GRAPH_SUCCESS) && (pads == config.pads) &&
        (node.GetAttr(AscendString("dilations"), dilations) == ge::GRAPH_SUCCESS) &&
        (dilations == config.dilations) &&
        (node.GetAttr(AscendString("data_format"), dataFormat) == ge::GRAPH_SUCCESS) &&
        (dataFormat == config.dataFormat) &&
        (node.GetAttr(AscendString("offset_x"), offsetX) == ge::GRAPH_SUCCESS) &&
        (offsetX == config.offsetX) &&
        (node.GetAttr(AscendString(kImplModeAttr), implMode) == ge::GRAPH_SUCCESS) && (implMode == 64) &&
        (node.GetAttr(AscendString(kPaddingAttr), padding) == ge::GRAPH_SUCCESS) &&
        (padding == "EXPLICIT") &&
        (node.GetAttr(AscendString(kAutoPadAttr), autoPad) == ge::GRAPH_SUCCESS) &&
        (autoPad == "NOTSET") &&
        (node.GetAttr(AscendString(kMatmulHasBiasAttr), hasBias) == ge::GRAPH_SUCCESS) && hasBias;
    const bool groupsMatch = config.hasGroups ?
        ((node.GetAttr(AscendString("groups"), groups) == ge::GRAPH_SUCCESS) && (groups == config.groups)) :
        (node.GetAttr(AscendString("groups"), groups) != ge::GRAPH_SUCCESS);
    return commonAttrsMatch && groupsMatch;
}

const char *ModeName(RestoreMode mode)
{
    switch (mode) {
        case RestoreMode::kBeforeBuildNoInfer:
            return "beforeBuildNoInfer";
        case RestoreMode::kAfterBuildNoInfer:
            return "afterBuildNoInfer";
        case RestoreMode::kInferNoRestore:
            return "inferNoRestore";
        case RestoreMode::kInferThenRestore:
            return "inferThenRestore";
        default:
            return "unknown";
    }
}

bool RunVariant(const ScenarioConfig &config, RestoreMode mode)
{
    Graph sourceGraph((config.opType + "Source").c_str());
    GNode source = BuildConvSchema(&sourceGraph, config, "sourceConv");
    if (!SetSourceAttrs(source, config)) {
        std::cout << config.opType << "." << ModeName(mode) << ": sourceAttrs=false" << std::endl;
        return false;
    }

    EsGraphBuilder builder((config.opType + ModeName(mode)).c_str());
    std::array<EsTensorHolder, 4> inputs;
    for (int32_t index = 0; index < 4; ++index) {
        const auto &desc = config.inputDescs[index];
        inputs[index] = builder.CreateInput(index, ("input" + std::to_string(index)).c_str(),
            desc.GetDataType(), desc.GetFormat(), desc.GetShape().GetDims());
        inputs[index].GetProducer()->UpdateOutputDesc(inputs[index].GetProducerOutIndex(), desc);
    }

    Graph *replacementGraph = builder.GetCGraphBuilder()->GetGraph();
    GNode target = BuildConvSchema(replacementGraph, config, "targetConv");
    for (int32_t index = 0; index < 4; ++index) {
        ge::es::AddEdgeAndUpdatePeerDesc(*replacementGraph, *inputs[index].GetProducer(),
                                        inputs[index].GetProducerOutIndex(), target, index);
    }
    if (!CopySemanticAttrs(source, target, config) || !RestoreDescs(target, config)) {
        std::cout << config.opType << "." << ModeName(mode) << ": preBuildSetup=false" << std::endl;
        return false;
    }

    EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
    std::unique_ptr<Graph> graph = builder.BuildAndReset({output});
    auto targetPtr = graph->FindNodeByName(AscendString("targetConv"));
    if (targetPtr == nullptr) {
        std::cout << config.opType << "." << ModeName(mode) << ": targetMissing=true" << std::endl;
        return false;
    }

    bool inferSucceeded = true;
    if ((mode == RestoreMode::kInferNoRestore) || (mode == RestoreMode::kInferThenRestore)) {
        std::vector<Shape> inputShapes;
        for (const auto &desc : config.inputDescs) {
            inputShapes.emplace_back(desc.GetShape());
        }
        inferSucceeded = ge::GeUtils::InferShape(*graph, inputShapes) == ge::SUCCESS;
    }
    if ((mode == RestoreMode::kAfterBuildNoInfer) || (mode == RestoreMode::kInferThenRestore)) {
        if (!RestoreDescs(*targetPtr, config)) {
            std::cout << config.opType << "." << ModeName(mode) << ": postBuildRestore=false" << std::endl;
            return false;
        }
    }

    const bool attrsPreserved = VerifyAttrs(*targetPtr, config);
    const bool descsPreserved = VerifyDescs(*targetPtr, config);
    std::cout << config.opType << "." << ModeName(mode)
              << ": infer=" << (inferSucceeded ? "success" : "failed")
              << ", attrs=" << (attrsPreserved ? "preserved" : "lost")
              << ", descs=" << (descsPreserved ? "preserved" : "changed")
              << std::endl;

    if ((mode == RestoreMode::kAfterBuildNoInfer) || (mode == RestoreMode::kInferThenRestore)) {
        return inferSucceeded && attrsPreserved && descsPreserved;
    }
    return inferSucceeded && attrsPreserved;
}

GNode BuildProbeTail(Graph *graph, const std::string &name)
{
    return CompliantNodeBuilder(graph)
        .OpType("SemanticProbeTail")
        .Name(name.c_str())
        .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
}

class SemanticReplacementPass : public PatternFusionPass {
protected:
    std::vector<PatternUniqPtr> Patterns() override
    {
        std::vector<PatternUniqPtr> patterns;
        for (const auto &opType : std::vector<std::string>{"Conv2D", "DepthwiseConv2D", "Conv3D"}) {
            const auto config = MakeScenario(opType);
            EsGraphBuilder builder((opType + "Pattern").c_str());
            auto inputs = builder.CreateInputs<4>();
            Graph *graph = builder.GetCGraphBuilder()->GetGraph();
            GNode conv = BuildConvSchema(graph, config, "patternConv");
            for (int32_t index = 0; index < 4; ++index) {
                ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[index].GetProducer(),
                                                inputs[index].GetProducerOutIndex(), conv, index);
            }
            GNode tail = BuildProbeTail(graph, "patternTail");
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, tail, 0);
            EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
            GraphUniqPtr patternGraph = builder.BuildAndReset({output});
            auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
            pattern->CaptureTensor({conv, 0});
            patterns.emplace_back(std::move(pattern));
        }
        return patterns;
    }

    bool MeetRequirements(const std::unique_ptr<MatchResult> &matchResult) override
    {
        NodeIo captured;
        return matchResult->GetCapturedTensor(0, captured) == ge::SUCCESS;
    }

    GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &matchResult) override
    {
        NodeIo captured;
        if (matchResult->GetCapturedTensor(0, captured) != ge::SUCCESS) {
            return nullptr;
        }
        AscendString type;
        if (captured.node.GetType(type) != ge::GRAPH_SUCCESS) {
            return nullptr;
        }
        const auto config = MakeScenario(type.GetString());
        EsGraphBuilder builder("semanticPatternReplacement");
        auto inputs = builder.CreateInputs<4>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();
        GNode target = BuildConvSchema(graph, config, "replacementConv");
        for (int32_t index = 0; index < 4; ++index) {
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[index].GetProducer(),
                                            inputs[index].GetProducerOutIndex(), target, index);
        }
        if (!CopySemanticAttrs(captured.node, target, config) || !RestoreDescs(target, config)) {
            return nullptr;
        }
        EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
        return builder.BuildAndReset({output});
    }
};

bool RunPatternReplacementVariant(const ScenarioConfig &config)
{
    EsGraphBuilder builder((config.opType + "PatternSource").c_str());
    std::array<EsTensorHolder, 4> inputs;
    for (int32_t index = 0; index < 4; ++index) {
        const auto &desc = config.inputDescs[index];
        inputs[index] = builder.CreateInput(index, ("sourceInput" + std::to_string(index)).c_str(),
            desc.GetDataType(), desc.GetFormat(), desc.GetShape().GetDims());
        inputs[index].GetProducer()->UpdateOutputDesc(inputs[index].GetProducerOutIndex(), desc);
    }
    Graph *sourceGraph = builder.GetCGraphBuilder()->GetGraph();
    GNode sourceConv = BuildConvSchema(sourceGraph, config, "sourceConv");
    for (int32_t index = 0; index < 4; ++index) {
        ge::es::AddEdgeAndUpdatePeerDesc(*sourceGraph, *inputs[index].GetProducer(),
                                        inputs[index].GetProducerOutIndex(), sourceConv, index);
    }
    if (!SetSourceAttrs(sourceConv, config) || !RestoreDescs(sourceConv, config)) {
        return false;
    }
    GNode sourceTail = BuildProbeTail(sourceGraph, "sourceTail");
    ge::es::AddEdgeAndUpdatePeerDesc(*sourceGraph, sourceConv, 0, sourceTail, 0);
    sourceTail.UpdateInputDesc(0, config.outputDesc);
    sourceTail.UpdateOutputDesc(0, config.outputDesc);
    EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(sourceTail, 0));
    GraphUniqPtr uniqueGraph = builder.BuildAndReset({output});
    ge::GraphPtr graph(std::move(uniqueGraph));

    ge::CustomPassContext context;
    context.SetPassName("SemanticReplacementPass");
    SemanticReplacementPass pass;
    const bool runSucceeded = pass.Run(graph, context) == ge::SUCCESS;
    GNode replacement;
    bool replacementFound = false;
    for (const auto &node : graph->GetAllNodes()) {
        AscendString nodeName;
        AscendString nodeType;
        node.GetName(nodeName);
        node.GetType(nodeType);
        std::cout << "  finalNode name=" << nodeName.GetString()
                  << ", type=" << nodeType.GetString() << std::endl;
        if (nodeType == config.opType.c_str()) {
            replacement = node;
            replacementFound = true;
        }
    }
    const bool tailRemoved = graph->FindNodeByName(AscendString("sourceTail")) == nullptr;
    const bool attrsPreserved = replacementFound && VerifyAttrs(replacement, config);
    const bool descsPreserved = replacementFound && VerifyDescs(replacement, config);
    std::cout << config.opType << ".actualPatternReplacement"
              << ": run=" << (runSucceeded ? "success" : "failed")
              << ", tail=" << (tailRemoved ? "removed" : "present")
              << ", attrs=" << (attrsPreserved ? "preserved" : "lost")
              << ", descs=" << (descsPreserved ? "preserved" : "changed")
              << std::endl;
    return runSucceeded && tailRemoved && attrsPreserved && descsPreserved;
}
}  // namespace

int main()
{
    const std::vector<std::string> opTypes = {"Conv2D", "DepthwiseConv2D", "Conv3D"};
    const std::vector<RestoreMode> modes = {
        RestoreMode::kBeforeBuildNoInfer,
        RestoreMode::kAfterBuildNoInfer,
        RestoreMode::kInferNoRestore,
        RestoreMode::kInferThenRestore
    };
    bool allRequiredPathsPassed = true;
    for (const auto &opType : opTypes) {
        const auto config = MakeScenario(opType);
        for (const auto mode : modes) {
            allRequiredPathsPassed = RunVariant(config, mode) && allRequiredPathsPassed;
        }
        allRequiredPathsPassed = RunPatternReplacementVariant(config) && allRequiredPathsPassed;
    }
    std::cout << "allRequiredPathsPassed=" << (allRequiredPathsPassed ? "true" : "false") << std::endl;
    return allRequiredPathsPassed ? 0 : 2;
}
