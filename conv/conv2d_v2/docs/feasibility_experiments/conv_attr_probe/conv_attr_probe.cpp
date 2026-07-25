#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/es_tensor_holder.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"

namespace {
using ge::AscendString;
using ge::AttrValue;
using ge::DataType;
using ge::Format;
using ge::GNode;
using ge::Graph;
using ge::GraphPtr;
using ge::Shape;
using ge::Status;
using ge::TensorDesc;
using ge::es::CompliantNodeBuilder;
using ge::es::EsGraphBuilder;
using ge::es::EsTensorHolder;

constexpr char kPassName[] = "BiasaddConvFusionPass";
constexpr char kImplModeAttr[] = "_op_impl_mode_enum";
constexpr char kSplitWAttr[] = "probe_split_w";
constexpr char kInnerBatchAttr[] = "probe_inner_batch";
constexpr char kFeatureListAttr[] = "fusion_op_list";
constexpr char kUnknownSentinelAttr[] = "probe_unknown_sentinel";

struct ScenarioResult {
    bool sourceValid = false;
    bool fused = false;
    bool standardAttrsPreserved = false;
    bool inputsPreserved = false;
    bool tensorDescsPreserved = false;
    bool customAttrsPreserved = false;
};

TensorDesc MakeDesc(const std::vector<int64_t> &dims, Format format, DataType dtype,
                    const std::vector<int64_t> &originDims, Format originFormat)
{
    TensorDesc desc(Shape(dims), format, dtype);
    desc.SetOriginShape(Shape(originDims));
    desc.SetOriginFormat(originFormat);
    return desc;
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

void PrintDescComparison(const char *scenarioName, const char *descName,
                         const TensorDesc &actual, const TensorDesc &expected)
{
    std::cout << scenarioName << "." << descName << ": match="
              << (DescMatches(actual, expected) ? "true" : "false")
              << ", actualShape=";
    PrintDims(actual.GetShape().GetDims());
    std::cout << ", expectedShape=";
    PrintDims(expected.GetShape().GetDims());
    std::cout << ", actualOriginShape=";
    PrintDims(actual.GetOriginShape().GetDims());
    std::cout << ", expectedOriginShape=";
    PrintDims(expected.GetOriginShape().GetDims());
    std::cout << ", actualDtype=" << static_cast<int32_t>(actual.GetDataType())
              << ", expectedDtype=" << static_cast<int32_t>(expected.GetDataType())
              << ", actualFormat=" << static_cast<int32_t>(actual.GetFormat())
              << ", expectedFormat=" << static_cast<int32_t>(expected.GetFormat())
              << ", actualOriginFormat=" << static_cast<int32_t>(actual.GetOriginFormat())
              << ", expectedOriginFormat=" << static_cast<int32_t>(expected.GetOriginFormat())
              << std::endl;
}

void SetOutputDesc(GNode &node, int32_t index, const TensorDesc &desc)
{
    if (node.UpdateOutputDesc(index, desc) != ge::GRAPH_SUCCESS) {
        std::cerr << "UpdateOutputDesc failed at index " << index << std::endl;
    }
}

void SetInputDesc(GNode &node, int32_t index, const TensorDesc &desc)
{
    if (node.UpdateInputDesc(index, desc) != ge::GRAPH_SUCCESS) {
        std::cerr << "UpdateInputDesc failed at index " << index << std::endl;
    }
}

EsTensorHolder BuildConstNode(EsGraphBuilder &builder, const std::string &name, const TensorDesc &desc)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = CompliantNodeBuilder(graph)
        .OpType("Const")
        .Name(name.c_str())
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .Build();
    SetOutputDesc(node, 0, desc);
    return EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

EsTensorHolder BuildConvNode(EsGraphBuilder &builder, const EsTensorHolder &x, const EsTensorHolder &filter,
                             const EsTensorHolder *offsetW, int64_t groups, GNode &convNode)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    convNode = CompliantNodeBuilder(graph)
        .OpType("Conv2D")
        .Name("conv")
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

    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), convNode, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), convNode, 1);
    if (offsetW != nullptr) {
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *offsetW->GetProducer(),
                                         offsetW->GetProducerOutIndex(), convNode, 3);
    }

    std::vector<int64_t> strides{1, 2, 2, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    std::vector<int64_t> dilations{1, 1, 1, 1};
    AscendString dataFormat("NHWC");
    int64_t offsetX = 13;
    convNode.SetAttr("strides", strides);
    convNode.SetAttr("pads", pads);
    convNode.SetAttr("dilations", dilations);
    convNode.SetAttr("groups", groups);
    convNode.SetAttr("data_format", dataFormat);
    convNode.SetAttr("offset_x", offsetX);

    int64_t implMode = 64;
    bool splitW = true;
    int64_t innerBatch = 7;
    std::vector<AscendString> featureList{AscendString("SplitW"), AscendString("Load2D")};
    bool unknownSentinel = true;
    convNode.SetAttr(AscendString(kImplModeAttr), implMode);
    convNode.SetAttr(AscendString(kSplitWAttr), splitW);
    convNode.SetAttr(AscendString(kInnerBatchAttr), innerBatch);
    convNode.SetAttr(AscendString(kFeatureListAttr), featureList);
    convNode.SetAttr(AscendString(kUnknownSentinelAttr), unknownSentinel);

    return EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(convNode, 0));
}

EsTensorHolder BuildBiasAddNode(EsGraphBuilder &builder, const EsTensorHolder &x, const EsTensorHolder &bias,
                                GNode &biasAddNode)
{
    auto graph = builder.GetCGraphBuilder()->GetGraph();
    biasAddNode = CompliantNodeBuilder(graph)
        .OpType("BiasAdd")
        .Name("biasAdd")
        .IrDefInputs({
            {"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
            {"bias", CompliantNodeBuilder::kEsIrInputRequired, ""}
        })
        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
        .IrDefAttrs({{"data_format", CompliantNodeBuilder::kEsAttrOptional, "String", AttrValue()}})
        .Build();
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), biasAddNode, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), biasAddNode, 1);
    return EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(biasAddNode, 0));
}

bool FindNodeByType(const GraphPtr &graph, const char *type, GNode &found)
{
    for (auto node : graph->GetAllNodes()) {
        AscendString nodeType;
        if ((node.GetType(nodeType) == ge::GRAPH_SUCCESS) && (nodeType == type)) {
            found = node;
            return true;
        }
    }
    return false;
}

bool ReadStandardAttrs(const GNode &node, int64_t expectedGroups)
{
    std::vector<int64_t> strides;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = 0;
    AscendString dataFormat;
    int64_t offsetX = 0;
    return (node.GetAttr("strides", strides) == ge::GRAPH_SUCCESS) &&
        (strides == std::vector<int64_t>({1, 2, 2, 1})) &&
        (node.GetAttr("pads", pads) == ge::GRAPH_SUCCESS) &&
        (pads == std::vector<int64_t>({1, 1, 1, 1})) &&
        (node.GetAttr("dilations", dilations) == ge::GRAPH_SUCCESS) &&
        (dilations == std::vector<int64_t>({1, 1, 1, 1})) &&
        (node.GetAttr("groups", groups) == ge::GRAPH_SUCCESS) && (groups == expectedGroups) &&
        (node.GetAttr("data_format", dataFormat) == ge::GRAPH_SUCCESS) && (dataFormat == "NHWC") &&
        (node.GetAttr("offset_x", offsetX) == ge::GRAPH_SUCCESS) && (offsetX == 13);
}

bool ReadCustomAttrs(const GNode &node)
{
    int64_t implMode = 0;
    bool splitW = false;
    int64_t innerBatch = 0;
    std::vector<AscendString> featureList;
    bool unknownSentinel = false;
    return (node.GetAttr(AscendString(kImplModeAttr), implMode) == ge::GRAPH_SUCCESS) && (implMode == 64) &&
        (node.GetAttr(AscendString(kSplitWAttr), splitW) == ge::GRAPH_SUCCESS) && splitW &&
        (node.GetAttr(AscendString(kInnerBatchAttr), innerBatch) == ge::GRAPH_SUCCESS) && (innerBatch == 7) &&
        (node.GetAttr(AscendString(kFeatureListAttr), featureList) == ge::GRAPH_SUCCESS) &&
        (featureList.size() == 2U) && (featureList[0] == "SplitW") && (featureList[1] == "Load2D") &&
        (node.GetAttr(AscendString(kUnknownSentinelAttr), unknownSentinel) == ge::GRAPH_SUCCESS) && unknownSentinel;
}

ScenarioResult RunPassScenario(const char *scenarioName, int64_t groups, bool withOffsetW)
{
    const TensorDesc xDesc = MakeDesc({1, 17, 19, 8}, Format::FORMAT_NHWC, DataType::DT_FLOAT16,
                                      {1, 17, 19, 8}, Format::FORMAT_NHWC);
    const std::vector<int64_t> filterDims{16, 3, 3, 8 / groups};
    const TensorDesc filterDesc = MakeDesc(filterDims, Format::FORMAT_HWCN, DataType::DT_FLOAT16,
                                           filterDims, Format::FORMAT_HWCN);
    const TensorDesc biasDesc = MakeDesc({16}, Format::FORMAT_ND, DataType::DT_FLOAT16,
                                         {16}, Format::FORMAT_ND);
    const TensorDesc offsetDesc = MakeDesc({16}, Format::FORMAT_ND, DataType::DT_INT8,
                                           {1, 1, 1, 16}, Format::FORMAT_NCHW);
    const TensorDesc outputDesc = MakeDesc({1, 9, 10, 16}, Format::FORMAT_NHWC, DataType::DT_FLOAT16,
                                           {1, 9, 10, 16}, Format::FORMAT_NHWC);

    EsGraphBuilder builder(scenarioName);
    auto x = builder.CreateInput(0, "x", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    x.GetProducer()->UpdateOutputDesc(x.GetProducerOutIndex(), xDesc);
    auto filter = BuildConstNode(builder, "filter", filterDesc);
    auto bias = BuildConstNode(builder, "bias", biasDesc);
    EsTensorHolder offsetW;
    if (withOffsetW) {
        offsetW = BuildConstNode(builder, "offsetW", offsetDesc);
    }

    GNode sourceConv;
    auto convOutput = BuildConvNode(builder, x, filter, withOffsetW ? &offsetW : nullptr, groups, sourceConv);
    SetOutputDesc(sourceConv, 0, outputDesc);
    GNode biasAddNode;
    auto output = BuildBiasAddNode(builder, convOutput, bias, biasAddNode);
    SetOutputDesc(biasAddNode, 0, outputDesc);
    GraphPtr graph = builder.BuildAndReset({output});
    const auto graphConv = graph->FindNodeByName(AscendString("conv"));
    if (graphConv == nullptr) {
        std::cout << scenarioName << ".sourceNodeMissing=true" << std::endl;
        return {};
    }
    sourceConv = *graphConv;

    const auto graphX = graph->FindNodeByName(AscendString("x"));
    const auto graphFilter = graph->FindNodeByName(AscendString("filter"));
    const auto graphBias = graph->FindNodeByName(AscendString("bias"));
    const auto graphBiasAdd = graph->FindNodeByName(AscendString("biasAdd"));
    const auto graphOffset = withOffsetW ? graph->FindNodeByName(AscendString("offsetW")) : nullptr;
    if ((graphX == nullptr) || (graphFilter == nullptr) || (graphBias == nullptr) ||
        (graphBiasAdd == nullptr) || (withOffsetW && (graphOffset == nullptr))) {
        std::cout << scenarioName << ".sourcePeerMissing=true" << std::endl;
        return {};
    }

    SetOutputDesc(*graphX, 0, xDesc);
    SetOutputDesc(*graphFilter, 0, filterDesc);
    SetOutputDesc(*graphBias, 0, biasDesc);
    if (withOffsetW) {
        SetOutputDesc(*graphOffset, 0, offsetDesc);
    }
    SetInputDesc(sourceConv, 0, xDesc);
    SetInputDesc(sourceConv, 1, filterDesc);
    if (withOffsetW) {
        SetInputDesc(sourceConv, 3, offsetDesc);
    }
    SetOutputDesc(sourceConv, 0, outputDesc);
    SetInputDesc(*graphBiasAdd, 0, outputDesc);
    SetInputDesc(*graphBiasAdd, 1, biasDesc);
    SetOutputDesc(*graphBiasAdd, 0, outputDesc);

    TensorDesc sourceXDesc;
    TensorDesc sourceFilterDesc;
    TensorDesc sourceOffsetDesc;
    TensorDesc sourceOutputDesc;
    ScenarioResult result;
    const bool sourceRequiredDescsReady =
        (sourceConv.GetInputDesc(0, sourceXDesc) == ge::GRAPH_SUCCESS) && DescMatches(sourceXDesc, xDesc) &&
        (sourceConv.GetInputDesc(1, sourceFilterDesc) == ge::GRAPH_SUCCESS) &&
        DescMatches(sourceFilterDesc, filterDesc) &&
        (sourceConv.GetOutputDesc(0, sourceOutputDesc) == ge::GRAPH_SUCCESS) &&
        DescMatches(sourceOutputDesc, outputDesc);
    const bool sourceOffsetDescReady = !withOffsetW ||
        ((sourceConv.GetInputDesc(3, sourceOffsetDesc) == ge::GRAPH_SUCCESS) &&
         DescMatches(sourceOffsetDesc, offsetDesc));
    const bool sourceStandardAttrsReady = ReadStandardAttrs(sourceConv, groups);
    const bool sourceCustomAttrsReady = ReadCustomAttrs(sourceConv);
    result.sourceValid = sourceRequiredDescsReady && sourceOffsetDescReady &&
        sourceStandardAttrsReady && sourceCustomAttrsReady;
    PrintDescComparison(scenarioName, "sourceInput0", sourceXDesc, xDesc);
    PrintDescComparison(scenarioName, "sourceInput1", sourceFilterDesc, filterDesc);
    PrintDescComparison(scenarioName, "sourceOutput0", sourceOutputDesc, outputDesc);
    if (withOffsetW) {
        PrintDescComparison(scenarioName, "sourceInput3", sourceOffsetDesc, offsetDesc);
    }
    std::cout << scenarioName << ".sourceValid=" << (result.sourceValid ? "true" : "false")
              << ", sourceStandardAttrs=" << (sourceStandardAttrsReady ? "ready" : "invalid")
              << ", sourceCustomAttrs=" << (sourceCustomAttrsReady ? "ready" : "invalid")
              << std::endl;

    ge::CustomPassContext context;
    context.SetPassName(AscendString(kPassName));
    ops::BiasaddConvFusionPass pass;
    const Status status = pass.Run(graph, context);

    GNode fusedConv;
    result.fused = (status == ge::SUCCESS) && FindNodeByType(graph, "Conv2D", fusedConv) &&
        (graph->FindNodeByName(AscendString("biasAdd")) == nullptr);
    if (!result.fused) {
        std::cout << scenarioName << ": fused=false, status=" << status << std::endl;
        return result;
    }

    result.standardAttrsPreserved = ReadStandardAttrs(fusedConv, groups);
    result.customAttrsPreserved = ReadCustomAttrs(fusedConv);
    int64_t fusedImplMode = 0;
    std::vector<AscendString> fusedFeatureList;
    const bool implModePreserved =
        (fusedConv.GetAttr(AscendString(kImplModeAttr), fusedImplMode) == ge::GRAPH_SUCCESS) &&
        (fusedImplMode == 64);
    const bool featureListPreserved =
        (fusedConv.GetAttr(AscendString(kFeatureListAttr), fusedFeatureList) == ge::GRAPH_SUCCESS) &&
        (fusedFeatureList == std::vector<AscendString>({AscendString("SplitW"), AscendString("Load2D")}));
    std::cout << scenarioName << ".namedFeatureAttrs: _op_impl_mode_enum="
              << (implModePreserved ? "preserved" : "lost")
              << ", fusion_op_list=" << (featureListPreserved ? "preserved" : "lost")
              << std::endl;

    const auto xSource = fusedConv.GetInDataNodesAndPortIndexs(0);
    const auto filterSource = fusedConv.GetInDataNodesAndPortIndexs(1);
    const auto biasSource = fusedConv.GetInDataNodesAndPortIndexs(2);
    const auto offsetSource = fusedConv.GetInDataNodesAndPortIndexs(3);
    const auto sourceMatches = [](const auto &source, const char *expectedName) {
        if ((source.first == nullptr) || (source.second != 0)) {
            return false;
        }
        AscendString actualName;
        return (source.first->GetName(actualName) == ge::GRAPH_SUCCESS) && (actualName == expectedName);
    };
    result.inputsPreserved = sourceMatches(xSource, "x") && sourceMatches(filterSource, "filter") &&
        sourceMatches(biasSource, "bias") &&
        (withOffsetW ? sourceMatches(offsetSource, "offsetW") : (offsetSource.first == nullptr));

    TensorDesc fusedXDesc;
    TensorDesc fusedFilterDesc;
    TensorDesc fusedOffsetDesc;
    TensorDesc fusedOutputDesc;
    const bool requiredDescsMatch =
        (fusedConv.GetInputDesc(0, fusedXDesc) == ge::GRAPH_SUCCESS) && DescMatches(fusedXDesc, xDesc) &&
        (fusedConv.GetInputDesc(1, fusedFilterDesc) == ge::GRAPH_SUCCESS) &&
        DescMatches(fusedFilterDesc, filterDesc) &&
        (fusedConv.GetOutputDesc(0, fusedOutputDesc) == ge::GRAPH_SUCCESS) &&
        DescMatches(fusedOutputDesc, outputDesc);
    const bool offsetDescMatches = !withOffsetW ||
        ((fusedConv.GetInputDesc(3, fusedOffsetDesc) == ge::GRAPH_SUCCESS) &&
         DescMatches(fusedOffsetDesc, offsetDesc));
    result.tensorDescsPreserved = requiredDescsMatch && offsetDescMatches;

    PrintDescComparison(scenarioName, "input0", fusedXDesc, xDesc);
    PrintDescComparison(scenarioName, "input1", fusedFilterDesc, filterDesc);
    PrintDescComparison(scenarioName, "output0", fusedOutputDesc, outputDesc);
    if (withOffsetW) {
        PrintDescComparison(scenarioName, "input3", fusedOffsetDesc, offsetDesc);
    }

    std::cout << scenarioName
              << ": fused=" << (result.fused ? "true" : "false")
              << ", standardAttrs=" << (result.standardAttrsPreserved ? "preserved" : "lost")
              << ", inputs=" << (result.inputsPreserved ? "preserved" : "lost")
              << ", tensorDescs=" << (result.tensorDescsPreserved ? "preserved" : "lost")
              << ", customAttrs=" << (result.customAttrsPreserved ? "preserved" : "lost")
              << std::endl;
    return result;
}

bool RunKnownNameGenericCopyProbe()
{
    Graph graph("genericAttrCopy");
    CompliantNodeBuilder::AnyTypeOperator sourceOp("source", "Conv2D");
    sourceOp.OutputRegister("y");
    GNode source = graph.AddNodeByOp(sourceOp);
    CompliantNodeBuilder::AnyTypeOperator targetOp("target", "Conv2D");
    targetOp.OutputRegister("y");
    GNode target = graph.AddNodeByOp(targetOp);

    int64_t implMode = 64;
    bool splitW = true;
    std::vector<AscendString> featureList{AscendString("SplitW"), AscendString("Load2D")};
    int64_t unknownSentinel = 2026;
    source.SetAttr(AscendString(kImplModeAttr), implMode);
    source.SetAttr(AscendString(kSplitWAttr), splitW);
    source.SetAttr(AscendString(kFeatureListAttr), featureList);
    source.SetAttr(AscendString(kUnknownSentinelAttr), unknownSentinel);

    const std::vector<AscendString> knownNames = {
        AscendString(kImplModeAttr), AscendString(kSplitWAttr), AscendString(kFeatureListAttr)
    };
    bool copySucceeded = true;
    for (const auto &name : knownNames) {
        AttrValue value;
        copySucceeded = copySucceeded && (source.GetAttr(name, value) == ge::GRAPH_SUCCESS) &&
            (target.SetAttr(name, value) == ge::GRAPH_SUCCESS);
    }

    int64_t copiedImplMode = 0;
    bool copiedSplitW = false;
    std::vector<AscendString> copiedFeatureList;
    int64_t copiedUnknownSentinel = 0;
    const bool knownValuesPreserved =
        (target.GetAttr(AscendString(kImplModeAttr), copiedImplMode) == ge::GRAPH_SUCCESS) &&
        (copiedImplMode == 64) &&
        (target.GetAttr(AscendString(kSplitWAttr), copiedSplitW) == ge::GRAPH_SUCCESS) && copiedSplitW &&
        (target.GetAttr(AscendString(kFeatureListAttr), copiedFeatureList) == ge::GRAPH_SUCCESS) &&
        (copiedFeatureList == featureList);
    const bool omittedUnknownNotCopied =
        target.GetAttr(AscendString(kUnknownSentinelAttr), copiedUnknownSentinel) != ge::GRAPH_SUCCESS;

    std::cout << "genericKnownNameCopy: knownValues="
              << ((copySucceeded && knownValuesPreserved) ? "preserved" : "lost")
              << ", omittedUnknown=" << (omittedUnknownNotCopied ? "notCopied" : "unexpectedlyCopied")
              << std::endl;
    return copySucceeded && knownValuesPreserved && omittedUnknownNotCopied;
}

void ConfigurePlatform()
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.soc_info.ai_core_cnt = 32;
    platformInfo.str_info.short_soc_version = "Ascend910A";
    optionalInfo.soc_version = "Ascend910A";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend910A"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}
}  // namespace

int main()
{
    ConfigurePlatform();
    const ScenarioResult baseline = RunPassScenario("baselineConv2D", 1, false);
    const ScenarioResult featureRich = RunPassScenario("groupOffsetFeatureConv2D", 2, true);
    const bool genericCopyPassed = RunKnownNameGenericCopyProbe();
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();

    const bool apparatusAndObservedResultsValid =
        baseline.sourceValid && baseline.fused && baseline.standardAttrsPreserved && baseline.inputsPreserved &&
        baseline.tensorDescsPreserved && !baseline.customAttrsPreserved &&
        featureRich.sourceValid && featureRich.fused && featureRich.standardAttrsPreserved && featureRich.inputsPreserved &&
        !featureRich.tensorDescsPreserved && !featureRich.customAttrsPreserved && genericCopyPassed;

    std::cout << "apparatusAndObservedResultsValid="
              << (apparatusAndObservedResultsValid ? "true" : "false") << std::endl;
    std::cout << "fullAutomaticAttributePreservation=false" << std::endl;
    return apparatusAndObservedResultsValid ? 0 : 2;
}
