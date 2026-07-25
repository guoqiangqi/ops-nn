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
#include "ge/ge_utils.h"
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

constexpr char kImplModeAttr[] = "_op_impl_mode_enum";
constexpr char kMatmulHasBiasAttr[] = "matmul_has_bias";
constexpr int32_t kConvCaptureIndex = 0;
constexpr int32_t kTailCaptureIndex = 1;
constexpr int32_t kBiasInputIndex = 2;
constexpr int64_t kBiasChannel = 8;

const std::vector<int64_t> kHighRankBiasShape = {1, 1, 1, 1, kBiasChannel};
const std::vector<int64_t> kNormalizedBiasShape = {kBiasChannel};
const std::vector<float> kBiasValues = {0.25F, -0.5F, 0.75F, -1.0F, 1.25F, -1.5F, 1.75F, -2.0F};

enum class NormalizeMode {
    kPreInferNormalizeOnly,
    kAfterInferRestore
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
    return MakeDesc({1, 8, 8, 4}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
}

TensorDesc MakeFilterDesc()
{
    return MakeDesc({3, 3, 4, kBiasChannel}, Format::FORMAT_HWCN, DataType::DT_FLOAT);
}

TensorDesc MakeConvOutputDesc()
{
    return MakeDesc({1, 6, 6, kBiasChannel}, Format::FORMAT_NHWC, DataType::DT_FLOAT);
}

TensorDesc MakeHighRankBiasDesc()
{
    return MakeDesc(kHighRankBiasShape, Format::FORMAT_ND, DataType::DT_FLOAT);
}

TensorDesc MakeNormalizedBiasDesc()
{
    return MakeDesc(kNormalizedBiasShape, Format::FORMAT_ND, DataType::DT_FLOAT);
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
    return SetTypedAttr(node, "strides", std::vector<int64_t>{1, 1, 1, 1}) &&
        SetTypedAttr(node, "pads", std::vector<int64_t>{0, 0, 0, 0}) &&
        SetTypedAttr(node, "dilations", std::vector<int64_t>{1, 1, 1, 1}) &&
        SetTypedAttr(node, "groups", int64_t(1)) &&
        SetTypedAttr(node, "data_format", AscendString("NHWC")) &&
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
    const bool valuesMatch = std::memcmp(tensor.GetData(), kBiasValues.data(), tensor.GetSize()) == 0;
    return valuesMatch && DescMatches(tensor.GetTensorDesc(), MakeHighRankBiasDesc());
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

bool NodeNameEquals(const GNodePtr &node, const AscendString &expected)
{
    if (node == nullptr) {
        return false;
    }
    AscendString actual;
    return (node->GetName(actual) == ge::GRAPH_SUCCESS) && (actual == expected);
}

bool InferReplacement(GraphUniqPtr &graph, const std::unique_ptr<MatchResult> &matchResult)
{
    std::vector<SubgraphInput> subgraphInputs;
    if (matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs) != ge::GRAPH_SUCCESS) {
        return false;
    }
    std::vector<Shape> inputShapes;
    for (const auto &subgraphInput : subgraphInputs) {
        const auto allInputs = subgraphInput.GetAllInputs();
        if (allInputs.size() != 1U) {
            return false;
        }
        TensorDesc desc;
        if (allInputs[0].node.GetInputDesc(allInputs[0].index, desc) != ge::GRAPH_SUCCESS) {
            return false;
        }
        inputShapes.emplace_back(desc.GetShape());
    }
    return ge::GeUtils::InferShape(*graph, inputShapes) == ge::SUCCESS;
}

class HighRankBiasReplacementPass : public PatternFusionPass {
public:
    explicit HighRankBiasReplacementPass(NormalizeMode mode) : mode_(mode) {}

protected:
    std::vector<PatternUniqPtr> Patterns() override
    {
        EsGraphBuilder builder("f05HighRankBiasPattern");
        auto inputs = builder.CreateInputs<3>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();
        GNode conv = BuildConv2D(graph, "patternConv");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[0].GetProducer(),
                                        inputs[0].GetProducerOutIndex(), conv, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[1].GetProducer(),
                                        inputs[1].GetProducerOutIndex(), conv, 1);
        GNode tail = BuildBinaryNode(graph, "Add", "patternTail");
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, tail, 0);
        ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[2].GetProducer(),
                                        inputs[2].GetProducerOutIndex(), tail, 1);
        EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
        GraphUniqPtr patternGraph = builder.BuildAndReset({output});
        auto pattern = std::make_unique<Pattern>(std::move(*patternGraph));
        pattern->CaptureTensor({conv, 0});
        pattern->CaptureTensor({tail, 0});
        std::vector<PatternUniqPtr> patterns;
        patterns.emplace_back(std::move(pattern));
        return patterns;
    }

    bool MeetRequirements(const std::unique_ptr<MatchResult> &matchResult) override
    {
        NodeIo convOutput;
        NodeIo tailOutput;
        if ((matchResult->GetCapturedTensor(kConvCaptureIndex, convOutput) != ge::SUCCESS) ||
            (matchResult->GetCapturedTensor(kTailCaptureIndex, tailOutput) != ge::SUCCESS)) {
            return false;
        }
        const auto existingBias = convOutput.node.GetInDataNodesAndPortIndexs(kBiasInputIndex);
        if (existingBias.first != nullptr) {
            return false;
        }
        Tensor biasTensor;
        TensorDesc biasDesc;
        return (tailOutput.node.GetInputConstData(1, biasTensor) == ge::GRAPH_SUCCESS) &&
            TensorMatchesBias(biasTensor) &&
            (tailOutput.node.GetInputDesc(1, biasDesc) == ge::GRAPH_SUCCESS) &&
            DescMatches(biasDesc, MakeHighRankBiasDesc());
    }

    GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &matchResult) override
    {
        NodeIo convOutput;
        if (matchResult->GetCapturedTensor(kConvCaptureIndex, convOutput) != ge::SUCCESS) {
            return nullptr;
        }
        TensorDesc xDesc;
        TensorDesc filterDesc;
        TensorDesc outputDesc;
        if ((convOutput.node.GetInputDesc(0, xDesc) != ge::GRAPH_SUCCESS) ||
            (convOutput.node.GetInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS) ||
            (convOutput.node.GetOutputDesc(0, outputDesc) != ge::GRAPH_SUCCESS)) {
            return nullptr;
        }

        EsGraphBuilder builder("f05HighRankBiasReplacement");
        auto inputs = builder.CreateInputs<3>();
        Graph *graph = builder.GetCGraphBuilder()->GetGraph();
        GNode target = BuildConv2D(graph, "replacementConv");
        for (int32_t index = 0; index < 3; ++index) {
            ge::es::AddEdgeAndUpdatePeerDesc(*graph, *inputs[index].GetProducer(),
                                            inputs[index].GetProducerOutIndex(), target, index);
        }
        if (!CopyConvAttrs(convOutput.node, target) ||
            (target.UpdateInputDesc(0, xDesc) != ge::GRAPH_SUCCESS) ||
            (target.UpdateInputDesc(1, filterDesc) != ge::GRAPH_SUCCESS) ||
            (target.UpdateInputDesc(kBiasInputIndex, MakeNormalizedBiasDesc()) != ge::GRAPH_SUCCESS) ||
            (target.UpdateOutputDesc(0, outputDesc) != ge::GRAPH_SUCCESS)) {
            return nullptr;
        }
        EsTensorHolder output(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
        GraphUniqPtr replacementGraph = builder.BuildAndReset({output});
        if (!InferReplacement(replacementGraph, matchResult)) {
            return nullptr;
        }
        if (mode_ == NormalizeMode::kAfterInferRestore) {
            bool foundExactlyOne = false;
            GNode finalTarget = FindSingleNodeByType(*replacementGraph, "Conv2D", foundExactlyOne);
            if (!foundExactlyOne ||
                (finalTarget.UpdateInputDesc(kBiasInputIndex, MakeNormalizedBiasDesc()) != ge::GRAPH_SUCCESS)) {
                return nullptr;
            }
        }
        return replacementGraph;
    }

private:
    NormalizeMode mode_;
};

struct SourceGraph {
    GraphPtr graph;
    AscendString biasName;
};

SourceGraph BuildSourceGraph()
{
    EsGraphBuilder builder("f05HighRankBiasSource");
    const TensorDesc xDesc = MakeXDesc();
    const TensorDesc filterDesc = MakeFilterDesc();
    const TensorDesc biasDesc = MakeHighRankBiasDesc();
    const TensorDesc outputDesc = MakeConvOutputDesc();

    auto x = builder.CreateInput(0, "sourceX", xDesc.GetDataType(), xDesc.GetFormat(), xDesc.GetShape().GetDims());
    auto filter = builder.CreateInput(1, "sourceFilter", filterDesc.GetDataType(), filterDesc.GetFormat(),
                                      filterDesc.GetShape().GetDims());
    auto bias = builder.CreateConst(kBiasValues, kHighRankBiasShape);
    x.GetProducer()->UpdateOutputDesc(x.GetProducerOutIndex(), xDesc);
    filter.GetProducer()->UpdateOutputDesc(filter.GetProducerOutIndex(), filterDesc);
    bias.GetProducer()->UpdateOutputDesc(bias.GetProducerOutIndex(), biasDesc);
    AscendString biasName;
    bias.GetProducer()->GetName(biasName);

    Graph *graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = BuildConv2D(graph, "sourceConv");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), conv, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *filter.GetProducer(), filter.GetProducerOutIndex(), conv, 1);
    SetConvAttrs(conv, false);
    conv.UpdateInputDesc(0, xDesc);
    conv.UpdateInputDesc(1, filterDesc);
    conv.UpdateOutputDesc(0, outputDesc);

    GNode tail = BuildBinaryNode(graph, "Add", "sourceTail");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, conv, 0, tail, 0);
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), tail, 1);
    tail.UpdateInputDesc(0, outputDesc);
    tail.UpdateInputDesc(1, biasDesc);
    tail.UpdateOutputDesc(0, outputDesc);

    GNode sharedConsumer = BuildUnaryNode(graph, "Identity", "sharedBiasConsumer");
    ge::es::AddEdgeAndUpdatePeerDesc(*graph, *bias.GetProducer(), bias.GetProducerOutIndex(), sharedConsumer, 0);
    sharedConsumer.UpdateInputDesc(0, biasDesc);
    sharedConsumer.UpdateOutputDesc(0, biasDesc);

    EsTensorHolder fusedPathOutput(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
    EsTensorHolder sharedPathOutput(builder.GetCGraphBuilder()->GetTensorHolderFromNode(sharedConsumer, 0));
    GraphUniqPtr uniqueGraph = builder.BuildAndReset({fusedPathOutput, sharedPathOutput});
    return {GraphPtr(std::move(uniqueGraph)), biasName};
}

bool VerifyBeforePass(const SourceGraph &source)
{
    auto conv = source.graph->FindNodeByName(AscendString("sourceConv"));
    auto tail = source.graph->FindNodeByName(AscendString("sourceTail"));
    auto sharedConsumer = source.graph->FindNodeByName(AscendString("sharedBiasConsumer"));
    auto bias = source.graph->FindNodeByName(source.biasName);
    if ((conv == nullptr) || (tail == nullptr) || (sharedConsumer == nullptr) || (bias == nullptr)) {
        return false;
    }
    Tensor biasTensor;
    return (conv->GetInDataNodesAndPortIndexs(kBiasInputIndex).first == nullptr) &&
        ReadDescMatches(*bias, false, 0, MakeHighRankBiasDesc()) &&
        ReadDescMatches(*tail, true, 1, MakeHighRankBiasDesc()) &&
        ReadDescMatches(*sharedConsumer, true, 0, MakeHighRankBiasDesc()) &&
        ReadDescMatches(*sharedConsumer, false, 0, MakeHighRankBiasDesc()) &&
        (sharedConsumer->GetInputConstData(0, biasTensor) == ge::GRAPH_SUCCESS) &&
        TensorMatchesBias(biasTensor);
}

bool VerifyAfterPass(const SourceGraph &source, ge::Status runStatus, NormalizeMode mode)
{
    bool convFound = false;
    GNode conv = FindSingleNodeByType(*source.graph, "Conv2D", convFound);
    auto tail = source.graph->FindNodeByName(AscendString("sourceTail"));
    auto sharedConsumer = source.graph->FindNodeByName(AscendString("sharedBiasConsumer"));
    auto bias = source.graph->FindNodeByName(source.biasName);
    if (!convFound || (sharedConsumer == nullptr) || (bias == nullptr)) {
        return false;
    }

    Tensor sharedBiasTensor;
    Tensor convBiasTensor;
    const auto convBiasSource = conv.GetInDataNodesAndPortIndexs(kBiasInputIndex);
    const auto sharedBiasSource = sharedConsumer->GetInDataNodesAndPortIndexs(0);
    const bool normalized = ReadDescMatches(conv, true, kBiasInputIndex, MakeNormalizedBiasDesc());
    const bool sourcePreserved = ReadDescMatches(*bias, false, 0, MakeHighRankBiasDesc());
    const bool sharedDescsPreserved =
        ReadDescMatches(*sharedConsumer, true, 0, MakeHighRankBiasDesc()) &&
        ReadDescMatches(*sharedConsumer, false, 0, MakeHighRankBiasDesc());
    const bool valuesPreserved =
        (sharedConsumer->GetInputConstData(0, sharedBiasTensor) == ge::GRAPH_SUCCESS) &&
        TensorMatchesBias(sharedBiasTensor) &&
        (conv.GetInputConstData(kBiasInputIndex, convBiasTensor) == ge::GRAPH_SUCCESS) &&
        (convBiasTensor.GetData() != nullptr) &&
        (convBiasTensor.GetSize() == sizeof(float) * kBiasValues.size()) &&
        (std::memcmp(convBiasTensor.GetData(), kBiasValues.data(), convBiasTensor.GetSize()) == 0);
    const bool connectionsPreserved = NodeNameEquals(convBiasSource.first, source.biasName) &&
        NodeNameEquals(sharedBiasSource.first, source.biasName) &&
        (bias->GetOutDataNodesAndPortIndexs(0).size() == 2U);
    const bool outputsPreserved = ReadDescMatches(conv, false, 0, MakeConvOutputDesc()) &&
        !conv.GetOutDataNodesAndPortIndexs(0).empty() &&
        !sharedConsumer->GetOutDataNodesAndPortIndexs(0).empty();
    const bool tailRemoved = tail == nullptr;
    const bool passSucceeded = runStatus == ge::SUCCESS;

    std::cout << (mode == NormalizeMode::kPreInferNormalizeOnly ?
        "preInferNormalizeOnly" : "postInferNormalizeRestore")
              << ": run=" << (passSucceeded ? "success" : "failed")
              << ", tail=" << (tailRemoved ? "removed" : "present")
              << ", convBias=" << (normalized ? "[C]" : "not[C]")
              << ", constSource=" << (sourcePreserved ? "preserved" : "changed")
              << ", sharedBranch=" << (sharedDescsPreserved ? "preserved" : "changed")
              << ", values=" << (valuesPreserved ? "preserved" : "changed")
              << ", connections=" << (connectionsPreserved ? "preserved" : "changed")
              << ", outputs=" << (outputsPreserved ? "preserved" : "changed")
              << std::endl;

    return passSucceeded && tailRemoved && normalized && sourcePreserved && sharedDescsPreserved &&
        valuesPreserved && connectionsPreserved && outputsPreserved;
}

bool RunVariant(NormalizeMode mode)
{
    SourceGraph source = BuildSourceGraph();
    const bool apparatusValid = VerifyBeforePass(source);
    ge::CustomPassContext context;
    context.SetPassName(mode == NormalizeMode::kPreInferNormalizeOnly ?
        "F05PreInferNormalizeOnlyPass" : "F05PostInferNormalizeRestorePass");
    HighRankBiasReplacementPass pass(mode);
    const ge::Status runStatus = apparatusValid ? pass.Run(source.graph, context) : ge::GRAPH_FAILED;
    const bool resultValid = apparatusValid && VerifyAfterPass(source, runStatus, mode);
    std::cout << (mode == NormalizeMode::kPreInferNormalizeOnly ?
        "preInferNormalizeOnlyApparatusAndResult=" : "postInferNormalizeRestoreApparatusAndResult=")
              << (resultValid ? "true" : "false") << std::endl;
    return resultValid;
}
}  // namespace

int main()
{
    const bool preInferNormalizeOnlyPassed = RunVariant(NormalizeMode::kPreInferNormalizeOnly);
    const bool postInferNormalizeRestorePassed = RunVariant(NormalizeMode::kAfterInferRestore);
    const bool frameworkPathAvailable = postInferNormalizeRestorePassed;
    std::cout << "preInferNormalizeOnlyPassed="
              << (preInferNormalizeOnlyPassed ? "true" : "false") << std::endl;
    std::cout << "postInferNormalizeRestorePassed="
              << (postInferNormalizeRestorePassed ? "true" : "false") << std::endl;
    std::cout << "frameworkPathAvailable=" << (frameworkPathAvailable ? "true" : "false") << std::endl;
    return frameworkPathAvailable ? 0 : 2;
}
